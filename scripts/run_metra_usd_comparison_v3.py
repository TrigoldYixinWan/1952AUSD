"""Online METRA, naive reward shaping and PLUSD comparison on a held-out quadruped."""
import argparse
import copy
import json
import math
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path

import av
import cv2
import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_heldout_quadrupeds_v3 import (
    DATA, ROBOTS, FrozenVisualJudge, HeldoutScene, figure, leg_layout, load_robot, ranks, require,
)

METHODS = ("vanilla_metra", "metra_naive_reward", "plusd_metra")
NAMES = ("Vanilla METRA", "METRA + Naive", "PLUSD-METRA")
SKILLS = np.stack((np.cos(np.arange(16)*np.pi/8), np.sin(np.arange(16)*np.pi/8)), axis=1).astype("float32")
# s, s', action, skill, fall, physical cost, width, step deficit, end deficit
FEATURES = (48, 48, 12, 2, 1, 1, 1, 1, 1)

PHI_INPUT_DIM = 24
ACTION_SCALE = 0.40
ACTION_LP = 0.40
CST_DIST_SCALE = 25.0
INTRINSIC_REWARD_SCALE = 25.0
PHYS_COST_WEIGHT = 0.20
TILT_COST_THRESHOLD = 0.85
HEIGHT_COST_THRESHOLD = 0.72
FALL_PENALTY_MULT = 5.0
ALM_RHO = 2.0
DUAL_INIT = 2.0
DUAL_LR = 5e-3
DUAL_BOUNDS = (0.1, 50.0)
PRETANH_REG = 1e-3
NAIVE_LAMBDA = 0.35
LAMBDA_WARMUP_FRAC = 0.15
LAMBDA_INIT = 0.25
LAMBDA_STEP = 0.06
LAMBDA_MAX = 1.5
DEFICIT_TOL = 0.05
EPS_FLOOR = 0.15
ALPHA_WARP = 3.0
UPRIGHT_DEGRADE_MARGIN = -0.50
ARCHIVE_MARGIN_CAP = -0.15
STEP_DEFICIT_DIVISOR = 8.0
STEP_DEFICIT_THRESHOLD = 0.10
ACTOR_INITIAL_LOG_STD = -1.35
LOG_STD_BOUNDS = (-2.3, -1.05)
TARGET_ENTROPY = 0.0
STRATIFIED_WARMUP_EPISODES = 16
UNIFORM_MIX = 0.30
ARCHIVE_TEMPERATURE = 0.35
ARCHIVE_NOISE_MIN = 0.0
ARCHIVE_NOISE_RANGE = 0.08
COLD_ARCHIVE_NOISE = 0.03
NOISE_AR_RHO = 0.80
FRONTIER_BRANCH_MAX = 0.35
FRONTIER_ANNEAL_FRAC = 0.50
TRAIN_HORIZON = 128
TRAIN_BATCH_SIZE = 512
UPDATES_DIVISOR = 8
EVAL_VJEPA_BATCH = 8


class QuadrupedUSDEnv:
    def __init__(self, robot):
        self.m, self.home = m, home = load_robot(robot)
        self.d = mj.MjData(m)
        self.floor = m.geom("floor").id
        joints = m.actuator_trnid[:, 0]
        require(np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                and np.allclose(m.actuator_gear[:, 0], 1), "Unsupported joint transmission")
        self.adr, self.dofs = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.stand = home[self.adr]
        fixed = m.actuator_gaintype == mj.mjtGain.mjGAIN_FIXED
        self.servo = fixed & (m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE) & np.isclose(
            m.actuator_biasprm[:, 1], -m.actuator_gainprm[:, 0])
        motor = fixed & (m.actuator_biastype == mj.mjtBias.mjBIAS_NONE) & np.isclose(m.actuator_gainprm[:, 0], 1)
        require(np.all(self.servo | motor), "Expected position servos or direct torque motors")
        self.need_pd = not self.servo.all()
        self.joint_limits = m.jnt_range[joints]
        self.ctrl_limits = np.where(m.actuator_ctrllimited[:, None], m.actuator_ctrlrange, [-np.inf, np.inf])
        self.substeps = round(.05/m.opt.timestep)
        require(np.isclose(self.substeps*m.opt.timestep, .05), "Control clock mismatch")
        _, feet = leg_layout(m, robot)
        self.feet = set(feet.tolist())
        self.shanks = {int(m.geom_bodyid[f]):int(f) for f in feet}
        # MJX simplifies ANYmal to four collidable toes. Its visible meshes still
        # define physical body surfaces for the floor-contact telemetry.
        self.contact_meshes = np.array([], dtype=int)
        collision = (m.geom_contype | m.geom_conaffinity) != 0
        if set(np.flatnonzero(collision & (m.geom_bodyid != 0))) == self.feet:
            self.contact_meshes = np.flatnonzero((m.geom_bodyid != 0) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH))
            self.contact_meshes = np.array([g for g in self.contact_meshes if m.mesh(m.geom_dataid[g]).name != "foot"])
        self.prev = np.zeros(12)
        self.trunk = int(m.jnt_bodyid[0])

    def reset(self, init_state=None):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.home
        if init_state is not None:
            qpos_tail, qvel = init_state
            self.d.qpos[2:] = qpos_tail
            self.d.qvel[:] = qvel
        self.d.ctrl[:] = np.where(self.servo, self.stand, 0)
        self.prev.fill(0.)
        mj.mj_forward(self.m, self.d)
        return self.observe()

    def observe(self):
        d = self.d
        rot = d.xmat[self.trunk].reshape(3, 3)
        vel = np.empty(6)
        mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_XBODY, self.trunk, vel, 1)
        return np.concatenate((d.qpos[:2], [d.qpos[2]-self.home[2]], -rot[2], vel[3:], vel[:3],
                               d.qpos[self.adr]-self.stand, d.qvel[self.dofs], self.prev)).astype("float32")

    def body_contact(self):
        for contact in self.d.contact:
            if contact.dist > 0 or self.floor not in (contact.geom1, contact.geom2):
                continue
            g = int(contact.geom2 if contact.geom1 == self.floor else contact.geom1)
            if g in self.feet:
                continue
            foot = self.shanks.get(int(self.m.geom_bodyid[g]))
            if foot is not None and np.linalg.norm(contact.pos-self.d.geom_xpos[foot]) < 3*self.m.geom_size[foot, 0]:
                continue
            return True
        # A cheap enclosing-sphere rejection avoids mesh queries high above the plane.
        ids = self.contact_meshes
        if len(ids):
            candidates = ids[self.d.geom_xpos[ids, 2]-self.m.geom_rbound[ids] <= .001]
            points = np.empty(6)
            for g in candidates:
                if mj.mj_geomDistance(self.m, self.d, self.floor, g, .002, points) <= .001:
                    foot = self.shanks.get(int(self.m.geom_bodyid[g]))
                    if foot is None or np.linalg.norm(points[3:]-self.d.geom_xpos[foot]) >= 3*self.m.geom_size[foot, 0]:
                        return True
        return False

    def step(self, action):
        m, d = self.m, self.d
        smooth = (1.0 - ACTION_LP) * self.prev + ACTION_LP * action
        target = np.clip(self.stand + ACTION_SCALE * smooth, *self.joint_limits.T)
        ctrl = np.clip(target, *self.ctrl_limits.T)
        d.ctrl[:] = ctrl
        contact = False
        for _ in range(self.substeps):
            if self.need_pd:
                torques = 100*(target-d.qpos[self.adr])-3*d.qvel[self.dofs]
                d.ctrl[:] = np.clip(np.where(self.servo, target, torques), *self.ctrl_limits.T)
            mj.mj_step(m, d)
            contact = contact or self.body_contact()
        mj.mj_forward(m, d)
        up = float(d.xmat[self.trunk, 8])
        fallen = up < .15 or d.qpos[2] < .35*self.home[2]
        height_ratio = float(d.qpos[2] / self.home[2])
        tilt_cost = max(0.0, TILT_COST_THRESHOLD - up)
        height_cost = max(0.0, HEIGHT_COST_THRESHOLD - height_ratio)
        cost = tilt_cost + height_cost + float(contact) + 0.05 * float(np.square(smooth - self.prev).mean())
        safe_state = bool(not fallen and not contact and up > 0.85 and height_ratio > 0.80)
        self.prev[:] = smooth
        obs = self.observe()
        require(np.isfinite(obs).all(), "Nonfinite simulation")
        return obs, cost, bool(fallen), safe_state


class Replay:
    def __init__(self, rng, capacity=65536):
        self.data = [np.empty((capacity, width), dtype=np.float32) for width in FEATURES]
        self.capacity, self.rng, self.at, self.size = capacity, rng, 0, 0

    def add_episode(self, transitions, windows, method):
        n = len(transitions)
        require(len(windows) == math.ceil(n / 64), "Window/transition mismatch")
        width = np.repeat([w.get("w_b_eff", w["w_b"]) for w in windows], 64)[:n]
        step_deficit, end_deficit = np.zeros(n), np.zeros(n)
        for i, w in enumerate(windows):
            start, stop = i * 64, min((i + 1) * 64, n)
            if method == METHODS[2] and w["D_eff"] > STEP_DEFICIT_THRESHOLD:
                step_deficit[start:stop] = w["D_eff"] / STEP_DEFICIT_DIVISOR
            end_deficit[stop - 1] = w.get("D_eff", w["D_j"])
        idx = (self.at + np.arange(n)) % self.capacity
        for arr, values in zip(self.data, (*zip(*transitions), width, step_deficit, end_deficit)):
            arr[idx] = np.asarray(values).reshape(n, arr.shape[1])
        self.at, self.size = (self.at+n) % self.capacity, min(self.capacity, self.size+n)

    def sample(self, batch, device):
        idx = self.rng.integers(self.size, size=batch)
        return [torch.as_tensor(a[idx], device=device) for a in self.data]


def mlp(width, out):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = mlp(50, 24)
        # Start near the native standing controller so the first online episodes
        # can supply genuine visual windows. All three methods share this prior.
        with torch.no_grad():
            self.model[-1].weight.uniform_(-.003, .003)
            self.model[-1].bias[:12].zero_()
            self.model[-1].bias[12:].fill_(ACTOR_INITIAL_LOG_STD)

    def distribution_parameters(self, sz):
        mu, log_std = self.model(sz).chunk(2, dim=-1)
        return mu, log_std.clamp(*LOG_STD_BOUNDS)

    def forward(self, sz, deterministic=False):
        mu, log_std = self.distribution_parameters(sz)
        if deterministic:
            return mu.tanh(), None
        noise = torch.randn_like(mu)
        u = mu + log_std.exp()*noise
        # Stable change of variables for a tanh-squashed Gaussian.
        log_prob = -.5*(noise.square()+math.log(2*math.pi))-log_std
        log_prob -= 2*(math.log(2)-u-F.softplus(-2*u))
        return u.tanh(), log_prob.sum(-1, keepdim=True)


class Metra:
    def __init__(self, method, device):
        self.method, self.device = method, device
        self.actor = Actor().to(device)
        self.phi = mlp(PHI_INPUT_DIM, 2).to(device)
        self.q = nn.ModuleList([mlp(62, 1), mlp(62, 1)]).to(device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.log_dual = nn.Parameter(torch.tensor(math.log(DUAL_INIT), device=device))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(.1), device=device))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.opt_phi = torch.optim.Adam(self.phi.parameters(), lr=3e-4)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=3e-4)
        self.opt_dual = torch.optim.Adam([self.log_dual], lr=DUAL_LR)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.lambda_m = {METHODS[0]: 0.0, METHODS[1]: NAIVE_LAMBDA, METHODS[2]: LAMBDA_INIT}[method]

    @torch.no_grad()
    def action(self, obs, z, deterministic):
        sz = torch.as_tensor(np.concatenate((obs, z)), dtype=torch.float32, device=self.device)
        return self.actor(sz, deterministic)[0].cpu().numpy()

    @staticmethod
    def optimize(optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    def update(self, replay, batch):
        s, sp, a, z, fall, b, width, step_D, end_D = replay.sample(batch, self.device)
        s_phi, sp_phi = s[:, :PHI_INPUT_DIM], sp[:, :PHI_INPUT_DIM]
        delta = self.phi(sp_phi) - self.phi(s_phi)
        intrinsic = (delta * z).sum(dim=1, keepdim=True)
        delta_sq = delta.square().sum(dim=1, keepdim=True)
        cst_dist = (sp[:, :2] - s[:, :2]).square().sum(dim=1, keepdim=True) * CST_DIST_SCALE
        bound = width.square() * cst_dist if self.method == METHODS[2] else cst_dist
        slack = (bound - delta_sq).clamp(max=1e-3)
        viol = F.relu(delta_sq - bound)
        te_loss = -(intrinsic + self.log_dual.detach().exp() * slack).mean() + ALM_RHO * viol.mean()
        self.optimize(self.opt_phi, te_loss)
        self.optimize(self.opt_dual, self.log_dual * slack.detach().mean())
        with torch.no_grad():
            self.log_dual.clamp_(math.log(DUAL_BOUNDS[0]), math.log(DUAL_BOUNDS[1]))
        sz, szp = torch.cat((s, z), 1), torch.cat((sp, z), 1)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            delta = self.phi(sp_phi) - self.phi(s_phi)
            reward = INTRINSIC_REWARD_SCALE * (delta * z).sum(dim=1, keepdim=True)
            if self.method == METHODS[1]:
                reward = reward - PHYS_COST_WEIGHT * b - self.lambda_m * end_D
            elif self.method == METHODS[2]:
                fall_pen = FALL_PENALTY_MULT * fall * end_D + (1.0 - fall) * end_D
                reward = reward - PHYS_COST_WEIGHT * b - self.lambda_m * (step_D + fall_pen)
            ap, lp = self.actor(szp)
            qa = torch.cat((szp, ap), 1)
            future = torch.minimum(self.target[0](qa), self.target[1](qa)) - alpha*lp
            target = reward + .99*(1-fall)*future
        qa = torch.cat((sz, a), 1)
        q_loss = sum(F.mse_loss(q(qa), target) for q in self.q)
        self.optimize(self.opt_q, q_loss)
        self.q.requires_grad_(False)
        action, lp = self.actor(sz)
        qa = torch.cat((sz, action), 1)
        mu, _ = self.actor.distribution_parameters(sz)
        actor_loss = (alpha*lp - torch.minimum(self.q[0](qa), self.q[1](qa))).mean() + PRETANH_REG * mu.square().mean()
        self.optimize(self.opt_actor, actor_loss)
        self.q.requires_grad_(True)
        entropy = -lp.detach().mean()
        alpha_loss = -(self.log_alpha * lp.detach()).mean()
        self.optimize(self.opt_alpha, alpha_loss)
        with torch.no_grad():
            for target_param, param in zip(self.target.parameters(), self.q.parameters()):
                target_param.lerp_(param, .005)
            _, log_std = self.actor.distribution_parameters(sz)
            return torch.stack((te_loss, q_loss, actor_loss, self.log_dual.exp(),
                                self.log_alpha.exp(), entropy, log_std.exp().mean()))


def enrich_plusd_windows(windows, archive=None):
    for w in windows:
        if w["h_bar"] is None:
            w["D_eff"], w["w_b_eff"] = 1.0, EPS_FLOOR
        else:
            degrade = max(0.0, UPRIGHT_DEGRADE_MARGIN - w["m_j"])
            deficit = float(np.clip(max(w["D_j"], degrade + w["d_ood"]), 0.0, 1.0))
            w["D_eff"] = deficit
            w["w_b_eff"] = EPS_FLOOR + (1.0 - EPS_FLOOR) * math.exp(-ALPHA_WARP * deficit)


class Archive:
    def __init__(self):
        self.items = deque(maxlen=128)
        self.frontier = deque(maxlen=64)
        self.sector_counts = np.zeros(16, dtype=int)
        self.warmup_angles = None

    def record(self, rng, z, windows, safe_states):
        upright = [w for w in windows if w["h_bar"] is not None]
        self.items.extend((z.copy(), w["m_j"], w["h_bar"], w["D_eff"], w.get("disp_m", 0.0))
                          for w in upright)
        if not upright or not safe_states:
            return
        moving = [i for i, state in enumerate(safe_states) if state[3] > 0.03]
        if len(moving) < 2:
            fallback = np.setdiff1d(np.arange(len(safe_states)), moving)
            moving.extend(rng.choice(fallback, size=min(2 - len(moving), len(fallback)), replace=False))
        for i in rng.choice(moving, size=min(2, len(moving)), replace=False):
            qpos_tail, qvel, disp, _ = safe_states[i]
            self.frontier.append((qpos_tail, qvel, z.copy(), upright[-1]["m_j"], disp))

    def sectors(self, theta):
        return np.floor(((theta + np.pi) % (2 * np.pi)) * (len(self.sector_counts) / (2 * np.pi))).astype(int)

    def sample(self, rng, ep, episodes):
        sector_width = 2 * np.pi / len(self.sector_counts)
        archive_draw = False
        init_state, frontier_reset = None, False
        if self.items:
            skills, margins, vectors, deficits, disps = map(np.asarray, zip(*self.items))
        if ep <= STRATIFIED_WARMUP_EPISODES:
            if self.warmup_angles is None:
                centers = -np.pi + sector_width * (np.arange(STRATIFIED_WARMUP_EPISODES) + 0.5)
                self.warmup_angles = rng.permutation(centers + rng.uniform(-0.10, 0.10, len(centers)))
            theta = self.warmup_angles[ep - 1]
        elif len(self.items) >= 8 and rng.random() >= UNIFORM_MIX:
            archive_draw = True
            rank_m = ranks(np.minimum(margins, ARCHIVE_MARGIN_CAP)) / (len(margins) - 1)
            rank_disp = ranks(disps) / (len(disps) - 1)
            distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
            np.fill_diagonal(distances, np.inf)
            novelty = np.partition(distances, 4, axis=1)[:, :5].mean(axis=1)
            item_sectors = self.sectors(np.arctan2(skills[:, 1], skills[:, 0]))
            inv_density = 1.0 / np.sqrt(np.maximum(1, self.sector_counts[item_sectors]))
            prob = np.exp(rank_m / ARCHIVE_TEMPERATURE) * (1.0 + 0.5 * novelty) * (0.5 + 0.5 * rank_disp) * inv_density
            anchor = skills[rng.choice(len(skills), p=prob / prob.sum())]
            theta = np.arctan2(anchor[1], anchor[0]) + rng.normal(0.0, 0.25)
        else:
            sector = rng.choice(np.flatnonzero(self.sector_counts == self.sector_counts.min()))
            theta = -np.pi + sector_width * (sector + rng.random())

        frontier_end = FRONTIER_ANNEAL_FRAC * episodes
        if ep <= frontier_end and len(self.frontier) >= 4:
            p_branch = FRONTIER_BRANCH_MAX * (1.0 - ep / frontier_end)
            if rng.random() < p_branch:
                rank_m = ranks([f[3] for f in self.frontier]) / (len(self.frontier) - 1)
                rank_disp = ranks([f[4] for f in self.frontier]) / (len(self.frontier) - 1)
                prob = np.exp((0.5 * rank_m + 0.5 * rank_disp) / 0.4)
                qpos_tail, qvel, skill, _, _ = self.frontier[rng.choice(len(self.frontier), p=prob / prob.sum())]
                init_state, frontier_reset = (qpos_tail, qvel), True
                theta = np.arctan2(skill[1], skill[0]) + rng.normal(0.0, 0.15)

        self.sector_counts[self.sectors(theta)] += 1
        direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        sigma = COLD_ARCHIVE_NOISE
        if self.items:
            near = np.argsort(-(skills @ direction))[:5]
            mean_d = float(np.mean(deficits[near]))
            sigma = ARCHIVE_NOISE_MIN + ARCHIVE_NOISE_RANGE * np.clip(mean_d, 0.0, 1.0)
        if episodes > 6 and ep > 0.75 * episodes:
            sigma *= max(0.0, 1.0 - (ep - 0.75 * episodes) / (0.25 * episodes))
        return direction, float(sigma), archive_draw, init_state, frontier_reset


def rollout(env, agent, z, horizon, deterministic, rng=None, noise=0., init_state=None):
    obs = env.reset(init_state)
    transitions, snapshots, safe_states = [], [], []
    ou = np.zeros(12, dtype=np.float32)
    innovation_scale = math.sqrt(1.0 - NOISE_AR_RHO**2) * noise
    for t in range(horizon):
        a = agent.action(obs, z, deterministic)
        if noise > 0.0 and not deterministic:
            ou = NOISE_AR_RHO * ou + innovation_scale * rng.normal(0.0, 1.0, 12).astype(np.float32)
            a = np.clip(a + ou, -1.0, 1.0).astype("float32")
        sp, cost, fallen, safe_state = env.step(a)
        transitions.append((obs, sp, a, z, fallen, cost))
        qpos = env.d.qpos.copy()
        snapshots.append(qpos)
        if not deterministic and t >= 16 and safe_state:
            qvel = env.d.qvel.copy()
            disp = float(np.linalg.norm(qpos[:2] - env.home[:2]))
            speed = float(np.hypot(qvel[0], qvel[1]))
            safe_states.append((qpos[2:].copy(), qvel, disp, speed))
        obs = sp
        if fallen:
            break
    return transitions, np.stack(snapshots), fallen, safe_states


def score_eval_batch(judge, videos, masks):
    try:
        return judge.score(videos, masks, ["steady"] * len(videos))
    except torch.cuda.OutOfMemoryError:
        if len(videos) == 1:
            raise
    # Retry smaller batches after the failed forward releases its tensors.
    torch.cuda.empty_cache()
    mid = len(videos) // 2
    return score_eval_batch(judge, videos[:mid], masks[:mid]) + score_eval_batch(judge, videos[mid:], masks[mid:])


def score_eval_rollouts(scene, judge, rollouts):
    wins_by_skill = [[] for _ in rollouts]
    owners, videos, masks = [], [], []

    def flush():
        for owner, score in zip(owners, score_eval_batch(judge, videos, masks), strict=True):
            wins_by_skill[owner].append(score)
        owners.clear()
        videos.clear()
        masks.clear()

    for owner, (_, _, _, poses, fell) in enumerate(rollouts):
        count, tail = divmod(len(poses), 64)
        require(not tail or fell, "Unexpected partial nonterminal window")
        for window in range(count):
            video, mask, _ = scene.frame_clip(poses[window * 64:(window + 1) * 64:2])
            owners.append(owner)
            videos.append(video)
            masks.append(mask)
            if len(videos) == EVAL_VJEPA_BATCH:
                flush()
    if videos:
        flush()
    for wins, (_, _, _, poses, fell) in zip(wins_by_skill, rollouts, strict=True):
        tail = len(poses) % 64
        if tail:
            wins.extend(judge.windows(scene, poses[-tail:], fell))
    return wins_by_skill


def evaluate(env, scene, judge, agent, horizon, final):
    stats, videos, cells = [], {}, set()
    stride = 1 if final else 2
    rollouts = []
    for i, z in zip(range(0, len(SKILLS), stride), SKILLS[::stride]):
        tr, poses, fell, _ = rollout(env, agent, z, horizon, True)
        rollouts.append((i, z, tr, poses, fell))
    wins_by_skill = score_eval_rollouts(scene, judge, rollouts)
    for (i, z, tr, poses, fell), wins in zip(rollouts, wins_by_skill, strict=True):
        xy = np.vstack((env.home[:2], poses[:, :2])) - env.home[:2]
        cells.update(map(tuple, np.floor(xy/.25).astype(np.int64)))
        stats.append(dict(skill=i, z=z.tolist(), steps=len(poses), fell=fell, xy=xy.round(5).tolist(),
            max_displacement=float(np.linalg.norm(xy, axis=1).max()), physical_cost=float(np.mean([t[-1] for t in tr])),
            m_j=float(np.mean([w["m_j"] for w in wins])), D_j=float(np.mean([w["D_j"] for w in wins])),
            windows=[{k:v for k,v in w.items() if k != "h_bar"} for w in wins]))
        if final and i % 4 == 0:
            videos[i] = poses
    upright_skill_frac = float(np.mean([not s["fell"] for s in stats]))
    return dict(skills=stats, m_j=float(np.mean([s["m_j"] for s in stats])),
                displacement=float(np.mean([s["max_displacement"] for s in stats])),
                fall_rate=1.-upright_skill_frac, state_coverage_cells=len(cells),
                upright_skill_frac=upright_skill_frac), videos

def train(method, env, scene, judge, episodes, every, horizon, seed, smoke, batch):
    torch.manual_seed(seed)
    behavior_seed, replay_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(behavior_seed)
    replay = Replay(np.random.default_rng(replay_seed))
    agent = Metra(method, judge.device)
    archive = Archive()
    checks, history, samples = [], [], {}
    for ep in range(1, episodes+1):
        init_state, frontier_reset = None, False
        if method == METHODS[2]:
            z, noise, archive_draw, init_state, frontier_reset = archive.sample(rng, ep, episodes)
        else:
            theta = rng.uniform(-np.pi, np.pi)
            z, noise, archive_draw = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32), 0., False
        tr, poses, fell, safe_states = rollout(env, agent, z, horizon, False, rng, noise, init_state)
        if method == METHODS[0]:
            windows = [dict(w_b=1., D_j=0.) for _ in range(math.ceil(len(tr)/64))]
        else:
            windows = judge.windows(scene, poses, fell)
        if method == METHODS[2]:
            enrich_plusd_windows(windows)
            for i, w in enumerate(windows):
                seg = poses[i * 64:min((i + 1) * 64, len(poses)), :2]
                w["disp_m"] = float(np.linalg.norm(seg - seg[0], axis=1).max()) if len(seg) > 1 else 0.0
            archive.record(rng, z, windows, safe_states)
            if ep > math.ceil(LAMBDA_WARMUP_FRAC * episodes):
                deficit = float(np.mean([w["D_eff"] for w in windows]))
                lambda_min = LAMBDA_INIT if agent.lambda_m == 0.0 else 0.0
                agent.lambda_m = float(np.clip(agent.lambda_m + LAMBDA_STEP * (deficit - DEFICIT_TOL),
                                               lambda_min, LAMBDA_MAX))
        replay.add_episode(tr, windows, method)
        updates = 2 if smoke else max(1, len(tr)//UPDATES_DIVISOR)
        values = torch.stack([agent.update(replay, batch) for _ in range(updates)])
        require(values.isfinite().all(), f"Nonfinite {method} update at episode {ep}")
        encoder_loss, critic_loss, actor_loss, dual, alpha, entropy, policy_std = values.mean(0).cpu().tolist()
        require(alpha > 0., f"Nonpositive {method} alpha at episode {ep}")
        history.append(dict(episode=ep, steps=len(tr), fall=fell, z=z.tolist(), behavior_noise=noise,
            archive_windows=len(archive.items), archive_draw=archive_draw,
            frontier_reset=frontier_reset, frontier_size=len(archive.frontier), lambda_m=agent.lambda_m, updates=updates,
            replay_size=replay.size, losses=dict(encoder=encoder_loss, critic=critic_loss, actor=actor_loss,
                dual=dual, alpha=alpha), policy_entropy=entropy, policy_std=policy_std,
            physical_cost=float(np.mean([t[-1] for t in tr])),
            window_scores=[{k: w[k] for k in ("m_j", "D_j", "w_b", "D_eff", "w_b_eff", "disp_m") if k in w}
                           for w in windows] if method != METHODS[0] else []))
        if ep % every == 0 or ep == episodes:
            checkpoint, samples = evaluate(env, scene, judge, agent, horizon, ep == episodes)
            checks.append(dict(episode=ep, **checkpoint))
            print(f"{method} episode={ep} skills={len(checkpoint['skills'])} mean_margin={checkpoint['m_j']:.4f} "
                  f"mean_max_displacement_m={checkpoint['displacement']:.4f} fall_rate={checkpoint['fall_rate']:.4f} "
                  f"alpha={alpha:.5f} policy_std={policy_std:.4f} entropy={entropy:.3f}",
                  flush=True)
    if smoke and method == METHODS[2]:
        require(len(archive.items) > 0, "Smoke run produced no complete PLUSD training window")
        terminal, = judge.windows(scene, poses[:1], True)
        require((terminal["D_j"], terminal["w_b"], terminal["m_j"]) == (1., .15, -1.5),
                "Incorrect absorbing fall score")
        enrich_plusd_windows([terminal], archive)
        require((terminal["D_eff"], terminal["w_b_eff"]) == (1.0, 0.15),
                "Incorrect effective absorbing fall score")
        print(f"PLUSD archive_windows={len(archive.items)} archive_skill_draws="
              f"{sum(ep['archive_draw'] for ep in history)} frontier_resets="
              f"{sum(ep['frontier_reset'] for ep in history)} absorbing_fall_verified=True", flush=True)
    summary = {k:v for k,v in checks[-1].items() if k != "skills"}
    return dict(training=history, checkpoints=checks, final=summary), samples


def curves(path, results):
    fig = figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 2)
    margin, travel, pareto = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    fan_grid = grid[1, 0].subgridspec(1, 3)
    extent = max(.01, max(np.abs(s["xy"]).max() for result in results.values()
                           for s in result["checkpoints"][-1]["skills"]))
    for i, (method, label) in enumerate(zip(METHODS, NAMES)):
        checks = results[method]["checkpoints"]
        for ax, key in ((margin, "m_j"), (travel, "displacement")):
            ax.plot([r["episode"] for r in checks], [r[key] for r in checks], "o-", label=label)
        fan = fig.add_subplot(fan_grid[0, i])
        for skill in checks[-1]["skills"]:
            fan.plot(*np.asarray(skill["xy"]).T, linewidth=1)
        fan.set(title=label, aspect="equal", xlabel="x (m)", xlim=(-extent, extent), ylim=(-extent, extent))
        if i == 0:
            fan.set_ylabel("y (m)")
        pareto.scatter([r["max_displacement"] for r in checks[-1]["skills"]],
                       [r["m_j"] for r in checks[-1]["skills"]], label=label, alpha=.7)
    margin.set(xlabel="Training episode", ylabel="Mean visual margin")
    travel.set(xlabel="Training episode", ylabel="Mean max displacement (m)")
    pareto.set(xlabel="Max displacement per skill (m)", ylabel="Visual margin per skill")
    margin.legend()
    pareto.legend()
    fig.savefig(path, dpi=160)


def rollout_grid(path, scene, samples, horizon):
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 3*256, 280, "yuv420p"
        stream.options = {"crf":"20", "preset":"fast"}
        for skill in (0, 4, 8, 12):
            for start in range(0, horizon, 64):
                columns = []
                for method in METHODS:
                    poses = samples[method][skill]
                    take = np.minimum(np.arange(start, start+64), len(poses)-1)
                    frames, _, _ = scene.frame_clip(poses[take])
                    columns.append(frames)
                for t in range(64):
                    grid = np.zeros((280, 768, 3), dtype="uint8")
                    grid[24:] = np.hstack([c[t] for c in columns])
                    for j, (method, name) in enumerate(zip(METHODS, NAMES)):
                        ended = start+t >= len(samples[method][skill])
                        label = f"{name}  z={skill*360//16}" + ("  fallen" if ended else "")
                        cv2.putText(grid, label, (256*j+6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                                    .44, (232, 238, 241), 1, cv2.LINE_AA)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
                        container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=ROBOTS, default=ROBOTS[0])
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    episodes, horizon = (6, 64) if args.smoke_test else (args.episodes, TRAIN_HORIZON)
    every = min(episodes, args.eval_every)
    batch = 64 if args.smoke_test else TRAIN_BATCH_SIZE
    if min(every, episodes) <= 0:
        p.error("episodes and eval-every must be positive")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    judge = FrozenVisualJudge(device)
    env, scene = QuadrupedUSDEnv(args.robot), HeldoutScene(args.robot)
    parent = Path(tempfile.mkdtemp(prefix="plusd-usd-")) if args.smoke_test else DATA/"usd_experiments_v3"/args.robot
    parent.mkdir(parents=True, exist_ok=True)
    run = parent/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    try:
        with tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as staging:
            out = Path(staging)
            print(f"{args.robot} device={device} position_servos={env.servo.sum()}/12 substeps={env.substeps} "
                  f"episodes_per_method={episodes} horizon={horizon} seed={args.seed}", flush=True)
            results, video = {}, {}
            for method in METHODS:
                results[method], video[method] = train(method, env, scene, judge, episodes, every,
                                                       horizon, args.seed, args.smoke_test, batch)
            curves(out/"usd_comparison_curves.png", results)
            rollout_grid(out/"rollout_comparison_grid.mp4", scene, video, horizon)
            with av.open(str(out/"rollout_comparison_grid.mp4")) as check:
                stream = check.streams.video[0]
                require((stream.frames, stream.width, stream.height, stream.codec_context.name,
                         stream.format.name, stream.average_rate) == (4*horizon, 768, 280, "h264", "yuv420p", 20),
                        "Invalid comparison grid")
            metrics = dict(robot=args.robot, seed=args.seed, smoke_test=args.smoke_test,
                episodes=episodes, eval_every=every, horizon=horizon, device=device, control_dt=.05,
                settings=dict(replay="uniform", discount=.99, polyak=.005, metric="l2_planar_weighted",
                    phi_input_dim=PHI_INPUT_DIM, cst_dist_scale=CST_DIST_SCALE,
                    reward_scale=INTRINSIC_REWARD_SCALE, intrinsic_reward_scale=INTRINSIC_REWARD_SCALE,
                    action_scale=ACTION_SCALE, action_lp=ACTION_LP,
                    actor_initial_log_std=ACTOR_INITIAL_LOG_STD, log_std_bounds=LOG_STD_BOUNDS,
                    target_entropy=TARGET_ENTROPY, episodes=episodes, eval_every=every, horizon=horizon,
                    batch=batch, batch_size=batch, updates_per_ep=2 if args.smoke_test else f"len//{UPDATES_DIVISOR}",
                    physical_cost_weight=PHYS_COST_WEIGHT, fall_penalty_mult=FALL_PENALTY_MULT,
                    tilt_cost_threshold=TILT_COST_THRESHOLD, height_cost_threshold=HEIGHT_COST_THRESHOLD,
                    action_smoothness_weight=0.05,
                    alm_rho=ALM_RHO, pretanh_reg=PRETANH_REG, dual_init=DUAL_INIT,
                    dual_lr=DUAL_LR, dual_bounds=DUAL_BOUNDS,
                    archive_capacity=128, stratified_warmup_episodes=STRATIFIED_WARMUP_EPISODES,
                    temperature_z=ARCHIVE_TEMPERATURE, uniform_mix=UNIFORM_MIX, archive_margin_cap=ARCHIVE_MARGIN_CAP,
                    cold_archive_action_noise=COLD_ARCHIVE_NOISE,
                    archive_action_noise_min=ARCHIVE_NOISE_MIN, archive_action_noise_range=ARCHIVE_NOISE_RANGE,
                    noise_ar_rho=NOISE_AR_RHO, noise_anneal_start_frac=0.75,
                    frontier_capacity=64, frontier_branch_max=FRONTIER_BRANCH_MAX, frontier_anneal_frac=FRONTIER_ANNEAL_FRAC,
                    epsilon_floor=EPS_FLOOR, alpha_warp=ALPHA_WARP, upright_degrade_margin=UPRIGHT_DEGRADE_MARGIN,
                    step_deficit_divisor=STEP_DEFICIT_DIVISOR, step_deficit_threshold=STEP_DEFICIT_THRESHOLD,
                    eval_vjepa_batch=EVAL_VJEPA_BATCH,
                    naive_lambda=NAIVE_LAMBDA, lambda_init=LAMBDA_INIT, lambda_warmup_frac=LAMBDA_WARMUP_FRAC,
                    lambda_warmup_episodes=math.ceil(LAMBDA_WARMUP_FRAC * episodes),
                    lambda_step=LAMBDA_STEP, deficit_tolerance=DEFICIT_TOL, lambda_max=LAMBDA_MAX), methods=results)
            (out/"usd_comparison_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
            out.rename(run)
    finally:
        scene.renderer.close()
    print(f"output={run} grid_frames={4*horizon} deterministic_evaluations="
          f"{sum(len(c['skills']) for r in results.values() for c in r['checkpoints'])}", flush=True)


if __name__ == "__main__":
    main()
