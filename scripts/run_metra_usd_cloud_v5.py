"""Compare three METRA methods with fixed observation statistics and a frozen visual judge."""

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import av
import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_heldout_quadrupeds_v3 import DATA, ROBOTS, FrozenVisualJudge, HeldoutScene, figure, ranks, require
from run_metra_usd_comparison_v3 import QuadrupedUSDEnv, rollout_grid, score_eval_batch


METHODS = ("vanilla_metra", "metra_naive_reward", "plusd_metra")
NAMES = ("Vanilla METRA", "METRA + Naive", "PLUSD-METRA")
SKILL_ANGLES = np.arange(16) * np.pi / 8
SKILLS = np.stack((np.cos(SKILL_ANGLES), np.sin(SKILL_ANGLES)), axis=1).astype(np.float32)
# Raw s, raw sp, action, skill, fall, physical cost, constraint width, visual preference.
FEATURES = (64, 64, 12, 2, 1, 1, 1, 1)
PHI_INPUT_DIM = 24
REPLAY_CAPACITY = 262144
TRAIN_HORIZON = 128
TRAIN_BATCH_SIZE = 512
WINDOW = 64

ACTION_SCALE = 0.55
ACTION_LP = 0.60
ACTOR_INITIAL_LOG_STD = -1.20
LOG_STD_BOUNDS = (-2.5, -0.70)
TARGET_ENTROPY = -4.0
ALPHA_MIN = 0.005
PRETANH_REG = 1e-3
CST_DIST_SCALE = 10.0
DUAL_INIT = 5.0
DUAL_LR = 5e-3
DUAL_BOUNDS = (0.5, 100.0)
INTRINSIC_REWARD_SCALE = 5.0
PHYS_COST_WEIGHT = 0.15
FALL_PENALTY_MULT = 2.0
REWARD_RHO = dict(zip(METHODS, (0.0, 0.25, 0.30), strict=True))
EMA_MOMENTUM = 0.005
PATHWAY_B_WARMUP_FRAC = 0.15
ABSORBING_FALL_WIDTH = 0.35
ARCHIVE_MARGIN_CAP = 0.60
STRATIFIED_WARMUP_EPISODES = 16
UNIFORM_MIX = 0.50
NOISE_AR_RHO = 0.80
ARCHIVE_NOISE_RANGE = 0.06
NOISE_ANNEAL_START = 0.70
FRONTIER_BRANCH_MAX = 0.25
FRONTIER_ANNEAL_FRAC = 0.40
SCORE_CACHE_CAPACITY = 128
OBS_STD_MIN = 0.05
OBS_CLIP = 5.0

_PHASE = np.arange(32) * (2 * np.pi / 32)
PHASE_CLOCK = np.column_stack((np.sin(2 * _PHASE), np.cos(2 * _PHASE),
                               np.sin(_PHASE), np.cos(_PHASE))).astype(np.float32)


class QuadrupedUSDEnvV5(QuadrupedUSDEnv):
    def __init__(self, robot):
        super().__init__(robot)
        self.prev2 = np.zeros_like(self.prev)
        self.t = 0

    def reset(self, init_state=None):
        self.t = 0
        self.prev2.fill(0.0)
        if init_state is not None:
            qpos_tail, qvel, step_t = init_state
            self.t = int(step_t)
            return super().reset((qpos_tail, qvel))
        return super().reset()

    def observe(self):
        obs = np.empty(FEATURES[0], dtype=np.float32)
        obs[:48] = super().observe()
        obs[48:52] = PHASE_CLOCK[self.t % len(PHASE_CLOCK)]
        obs[52:] = self.prev - self.prev2
        return obs

    def step(self, action):
        m, d = self.m, self.d
        smooth = (1.0 - ACTION_LP) * self.prev + ACTION_LP * action
        target = np.clip(self.stand + ACTION_SCALE * smooth, *self.joint_limits.T)
        d.ctrl[:] = np.clip(target, *self.ctrl_limits.T)
        contact = False
        for _ in range(self.substeps):
            if self.need_pd:
                torques = 100 * (target - d.qpos[self.adr]) - 3 * d.qvel[self.dofs]
                d.ctrl[:] = np.clip(np.where(self.servo, target, torques), *self.ctrl_limits.T)
            mj.mj_step(m, d)
            contact = contact or self.body_contact()
        mj.mj_forward(m, d)
        up = float(d.xmat[self.trunk, 8])
        fallen = up < 0.15 or d.qpos[2] < 0.35 * self.home[2]
        height_ratio = float(d.qpos[2] / self.home[2])
        cost = (max(0.0, 0.85 - up) + max(0.0, 0.72 - height_ratio) + float(contact)
                + 0.05 * float(np.square(smooth - self.prev).mean()))
        safe_state = bool(not fallen and not contact and up > 0.85 and height_ratio > 0.80)
        self.prev2[:] = self.prev
        self.prev[:] = smooth
        self.t += 1
        obs = self.observe()
        require(np.isfinite(obs).all(), "Nonfinite simulation")
        return obs, cost, bool(fallen), safe_state


class Episode(NamedTuple):
    transitions: list
    snapshots: np.ndarray
    fallen: bool
    safe_states: list
    up_steps: np.ndarray


def rollout(env, policy, z, horizon, init_state=None, rng=None, noise=0.0):
    obs = env.reset(init_state)
    transitions, snapshots, safe_states = [], [], []
    ar = np.zeros(12, dtype=np.float32)
    innovation = math.sqrt(1.0 - NOISE_AR_RHO**2) * noise
    for t in range(horizon):
        a = policy(obs, z)
        if noise > 0.0:
            ar = NOISE_AR_RHO * ar + innovation * rng.normal(size=12).astype(np.float32)
            a = np.clip(a + ar, -1.0, 1.0)
        sp, cost, fallen, safe_state = env.step(a)
        transitions.append((obs, sp, a, z, fallen, cost))
        qpos = env.d.qpos.copy()
        snapshots.append(qpos)
        if rng is not None and t >= 16 and safe_state:
            qvel = env.d.qvel.copy()
            disp = float(np.linalg.norm(qpos[:2] - env.home[:2]))
            speed = float(np.hypot(qvel[0], qvel[1]))
            safe_states.append((qpos[2:].copy(), qvel, env.t, disp, speed))
        obs = sp
        if fallen:
            break
    up_steps = np.fromiter((-tr[1][5] for tr in transitions), dtype=np.float32, count=len(transitions))
    return Episode(transitions, np.stack(snapshots), fallen, safe_states, up_steps)


def numpy_actor_output(x, weights):
    w1, b1, w2, b2, w3, b3 = weights
    x = np.maximum(x @ w1.T + b1, 0.0)
    x = np.maximum(x @ w2.T + b2, 0.0)
    return x @ w3.T + b3


def numpy_actor_parameters(obs, z, layers, obs_mean, obs_std):
    normalized = np.clip((obs - obs_mean) / obs_std, -OBS_CLIP, OBS_CLIP)
    out = numpy_actor_output(np.concatenate((normalized, z)), layers)
    return out[:12], np.clip(out[12:], *LOG_STD_BOUNDS)


def random_action(rng):
    return np.tanh(rng.normal(0.0, 0.35, size=12).astype(np.float32))


def _collect_worker(connection, robot, horizon):
    try:
        env = QuadrupedUSDEnvV5(robot)
        while True:
            weights, obs_stats, (z, noise, init_state, episode_seed) = connection.recv()
            rng = np.random.default_rng(episode_seed)

            if weights is None:
                def policy(obs, skill):
                    return random_action(rng)
            else:
                layers = tuple(weights[name] for name in ("W1", "b1", "W2", "b2", "W3", "b3"))
                obs_mean, obs_std = obs_stats

                def policy(obs, skill):
                    mu, log_std = numpy_actor_parameters(obs, skill, layers, obs_mean, obs_std)
                    u = mu + np.exp(log_std) * rng.normal(size=12).astype(np.float32)
                    return np.tanh(u)

            connection.send((rollout(env, policy, z, horizon, init_state, rng, noise), None))
    except EOFError:
        pass
    except Exception:
        try:
            connection.send((None, traceback.format_exc()))
        except OSError:
            pass
    finally:
        connection.close()


class WorkerPool:
    def __init__(self, robot, n_envs, horizon):
        self.workers = []
        context = mp.get_context("spawn")
        # Each worker runs small matrix-vector products. Inherit one BLAS thread
        # per child at import time without changing the learner's thread settings.
        variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
        previous = {name: os.environ.get(name) for name in variables}
        try:
            os.environ.update(dict.fromkeys(variables, "1"))
            for i in range(n_envs):
                parent, child = context.Pipe()
                worker = context.Process(target=_collect_worker, args=(child, robot, horizon),
                                         name=f"metra-env-{i}", daemon=True)
                try:
                    worker.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.workers.append((worker, parent))
        except BaseException:
            self.close()
            raise
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def collect(self, weights, episode_specs, obs_stats=None):
        workers = self.workers[:len(episode_specs)]
        for (worker, connection), spec in zip(workers, episode_specs, strict=True):
            try:
                connection.send((weights, obs_stats, spec))
            except OSError as error:
                raise RuntimeError(f"Could not send rollout to {worker.name}") from error
        episodes = []
        for worker, connection in workers:
            try:
                episode, failure = connection.recv()
            except (EOFError, OSError) as error:
                raise RuntimeError(f"{worker.name} exited during rollout") from error
            if failure is not None:
                raise RuntimeError(f"{worker.name} failed\n{failure}")
            episodes.append(episode)
        return episodes

    def close(self):
        for _, connection in self.workers:
            connection.close()
        for worker, _ in self.workers:
            worker.join(timeout=2.0)
            if worker.is_alive():
                worker.terminate()
                worker.join()
            worker.close()
        self.workers.clear()


def uniform_skill(rng):
    theta = rng.uniform(-np.pi, np.pi)
    return np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)


def observation_stats(observations):
    mean = observations.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = observations.std(axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, OBS_STD_MIN)


def collect_observation_stats(pool, args):
    calibration_seed = np.random.SeedSequence(args.seed).spawn(4)[3]
    rng = np.random.default_rng(calibration_seed)
    count = 8 if args.smoke_test else 32
    specs = [(uniform_skill(rng), 0.0, None, int(rng.integers(2**63))) for _ in range(count)]
    observations = []
    for start in range(0, count, args.n_envs):
        for episode in pool.collect(None, specs[start:start + args.n_envs]):
            observations.extend(tr[0] for tr in episode.transitions)
            observations.append(episode.transitions[-1][1])
    return observation_stats(np.stack(observations))


class ObsNormalizer(nn.Module):
    def __init__(self, obs_mean, obs_std):
        super().__init__()
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32).clone())
        self.register_buffer("obs_std", torch.as_tensor(obs_std, dtype=torch.float32).clone())

    def forward(self, s):
        return ((s - self.obs_mean) / self.obs_std).clamp(-OBS_CLIP, OBS_CLIP)


def visual_preferences(obs_arr, windows):
    s_vis = np.empty(len(obs_arr), dtype=np.float32)
    for i, w in enumerate(windows):
        start, stop = i * WINDOW, min((i + 1) * WINDOW, len(obs_arr))
        u_vis = w["u_vis"]
        if u_vis <= 0.0:
            s_vis[start:stop] = max(-1.0, u_vis)
        else:
            up_slice = np.clip((-obs_arr[start:stop, 5] - 0.50) / 0.40, -1.0, 1.0)
            s_vis[start:stop] = np.clip(1.0 + up_slice, 0.0, 1.0) * u_vis
    return s_vis


class Replay:
    def __init__(self, rng, capacity=REPLAY_CAPACITY):
        self.data = np.empty((capacity, sum(FEATURES)), dtype=np.float32)
        self.columns = np.split(self.data, np.cumsum(FEATURES)[:-1], axis=1)
        self.capacity, self.rng, self.at, self.size = capacity, rng, 0, 0

    def add_episode(self, transitions, windows):
        n = len(transitions)
        require(0 < n <= self.capacity, "Episode exceeds replay capacity")
        require(len(windows) == math.ceil(n / WINDOW), "Window/transition mismatch")
        s, sp, a, z, fall, cost = zip(*transitions)
        obs_arr = np.stack(s)
        width = np.repeat([w.get("w_b_eff", 1.0) for w in windows], WINDOW)[:n]
        s_vis = visual_preferences(obs_arr, windows)
        idx = (self.at + np.arange(n)) % self.capacity
        for arr, values in zip(self.columns, (obs_arr, sp, a, z, fall, cost, width, s_vis), strict=True):
            arr[idx] = np.asarray(values, dtype=np.float32).reshape(n, arr.shape[1])
        self.at, self.size = (self.at + n) % self.capacity, min(self.capacity, self.size + n)

    def sample(self, batch, device):
        idx = self.rng.integers(self.size, size=batch)
        return torch.as_tensor(self.data[idx], device=device).split(FEATURES, dim=1)


def mlp(width, out):
    return nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = mlp(66, 24)
        with torch.no_grad():
            self.model[-1].weight.uniform_(-0.003, 0.003)
            self.model[-1].bias[:12].zero_()
            self.model[-1].bias[12:].fill_(ACTOR_INITIAL_LOG_STD)

    def numpy_weights(self):
        weights = {}
        for i, layer in enumerate(self.model[::2], start=1):
            weights[f"W{i}"] = layer.weight.detach().cpu().numpy().copy()
            weights[f"b{i}"] = layer.bias.detach().cpu().numpy().copy()
        return weights

    def distribution_parameters(self, sz):
        mu, log_std = self.model(sz).chunk(2, dim=-1)
        return mu, log_std.clamp(*LOG_STD_BOUNDS)

    @staticmethod
    def sample(mu, log_std):
        noise = torch.randn_like(mu)
        u = mu + log_std.exp() * noise
        log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        log_prob -= 2 * (math.log(2) - u - F.softplus(-2 * u))
        return u.tanh(), log_prob.sum(-1, keepdim=True)

    def forward(self, sz, deterministic=False):
        mu, log_std = self.distribution_parameters(sz)
        if deterministic:
            return mu.tanh(), None
        return self.sample(mu, log_std)


class MetraV5:
    def __init__(self, method, device, obs_mean, obs_std):
        self.method, self.device = method, device
        self.normalize_obs = ObsNormalizer(obs_mean, obs_std).to(device)
        self.actor = Actor().to(device)
        self.phi = mlp(PHI_INPUT_DIM, 2).to(device)
        self.q = nn.ModuleList([mlp(78, 1), mlp(78, 1)]).to(device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.log_dual = nn.Parameter(torch.tensor(math.log(DUAL_INIT), device=device))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.1), device=device))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.opt_phi = torch.optim.Adam(self.phi.parameters(), lr=3e-4)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=3e-4)
        self.opt_dual = torch.optim.Adam([self.log_dual], lr=DUAL_LR)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.rho = REWARD_RHO[method]
        self.ema_std_m = self.ema_std_v = self.lambda_eff = 0.0
        self.ema_step = 0

    @torch.no_grad()
    def action(self, obs, z):
        s = self.normalize_obs(torch.as_tensor(obs, device=self.device))
        sz = torch.cat((s, torch.as_tensor(z, device=self.device)))
        return self.actor(sz, deterministic=True)[0].cpu().numpy()

    @staticmethod
    def optimize(optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    def update_reward_scale(self, r_metra, s_vis):
        std_metra = r_metra.std(unbiased=False).item()
        std_vis = s_vis.std(unbiased=False).item()
        decay = 1.0 - EMA_MOMENTUM
        self.ema_std_m = decay * self.ema_std_m + EMA_MOMENTUM * std_metra
        self.ema_std_v = decay * self.ema_std_v + EMA_MOMENTUM * std_vis
        self.ema_step += 1
        corr = 1.0 - decay ** self.ema_step
        self.lambda_eff = (min(self.rho * (self.ema_std_m / corr) / max(self.ema_std_v / corr, 1e-4), 5.0)
                           if self.rho > 0.0 else 0.0)

    def update(self, replay, batch):
        s, sp, a, z, fall, b, width, s_vis = replay.sample(batch, self.device)
        sn, spn = self.normalize_obs(s), self.normalize_obs(sp)
        s_phi, sp_phi = sn[:, :PHI_INPUT_DIM], spn[:, :PHI_INPUT_DIM]
        delta = self.phi(sp_phi) - self.phi(s_phi)
        intrinsic = (delta * z).sum(dim=1, keepdim=True)
        cst_dist = torch.sqrt((sp[:, :2] - s[:, :2]).square().sum(dim=1, keepdim=True) + 1e-12) * CST_DIST_SCALE
        delta_norm = torch.sqrt(delta.square().sum(dim=1, keepdim=True) + 1e-8)
        bound = width * cst_dist if self.method == METHODS[2] else cst_dist
        slack = (bound - delta_norm).clamp(max=1e-3)
        te_loss = -(intrinsic + self.log_dual.detach().exp() * slack).mean()
        self.optimize(self.opt_phi, te_loss)
        self.optimize(self.opt_dual, self.log_dual * slack.detach().mean())
        with torch.no_grad():
            self.log_dual.clamp_(*map(math.log, DUAL_BOUNDS))

        sz, szp = torch.cat((sn, z), dim=1), torch.cat((spn, z), dim=1)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            delta = self.phi(sp_phi) - self.phi(s_phi)
            r_metra = INTRINSIC_REWARD_SCALE * (delta * z).sum(dim=1, keepdim=True)
            self.update_reward_scale(r_metra, s_vis)
            reward = r_metra
            if self.method == METHODS[1]:
                reward = r_metra + self.lambda_eff * s_vis - PHYS_COST_WEIGHT * b
            elif self.method == METHODS[2]:
                reward = (r_metra + self.lambda_eff * s_vis - PHYS_COST_WEIGHT * b
                          - FALL_PENALTY_MULT * self.lambda_eff * fall)
            ap, lp = self.actor(szp)
            qa = torch.cat((szp, ap), dim=1)
            future = torch.minimum(self.target[0](qa), self.target[1](qa)) - alpha * lp
            target = reward + 0.99 * (1.0 - fall) * future
        qa = torch.cat((sz, a), dim=1)
        q_loss = sum(F.mse_loss(q(qa), target) for q in self.q)
        self.optimize(self.opt_q, q_loss)

        self.q.requires_grad_(False)
        mu, log_std = self.actor.distribution_parameters(sz)
        action, lp = self.actor.sample(mu, log_std)
        qa = torch.cat((sz, action), dim=1)
        actor_loss = (alpha * lp - torch.minimum(self.q[0](qa), self.q[1](qa))).mean()
        actor_loss = actor_loss + PRETANH_REG * mu.square().mean()
        self.optimize(self.opt_actor, actor_loss)
        self.q.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (lp.detach() + TARGET_ENTROPY)).mean()
        self.optimize(self.opt_alpha, alpha_loss)
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(ALPHA_MIN), math.log(1.0))
            for target_param, param in zip(self.target.parameters(), self.q.parameters(), strict=True):
                target_param.lerp_(param, 0.005)
            return torch.stack((te_loss, q_loss, actor_loss, self.log_dual.exp(), self.log_alpha.exp(),
                                -lp.mean(), log_std.exp().mean()))


def neutral_window():
    return dict(m_j=0.0, D_j=0.0, d_ood=0.0, w_b=1.0, u_vis=0.0)


def absorbing_fall_window():
    return dict(m_j=-1.5, D_j=1.0, d_ood=0.0, w_b=ABSORBING_FALL_WIDTH, h_bar=None, u_vis=-1.0)


def cached_rollout_scores(episodes, score_cache):
    cached_skills = np.stack([skill for skill, _ in score_cache]) if score_cache else None
    windows = []
    for episode in episodes:
        z = episode.transitions[0][3]
        inherited = score_cache[int(np.argmax(cached_skills @ z))][1] if score_cache else neutral_window()
        full, tail = divmod(len(episode.transitions), WINDOW)
        require(not tail or episode.fallen, "Unexpected partial nonterminal window")
        count = full - int(episode.fallen and tail == 0)
        scores = [inherited.copy() for _ in range(count)]
        if episode.fallen:
            scores.append(absorbing_fall_window())
        windows.append(scores)
    return windows


def score_rollouts(scene, judge, episodes, vjepa_batch, *, judged=True, score_cache=None):
    if not judged:
        return cached_rollout_scores(episodes, score_cache)

    windows = [[] for _ in episodes]
    pending, videos, masks = [], [], []

    def flush():
        for (owner, upright), score in zip(pending, score_eval_batch(judge, videos, masks), strict=True):
            if score["h_bar"] is None:
                u_vis = -1.0
            else:
                utility = math.tanh(score["m_j"] / 0.50) - min(0.5, score["d_ood"])
                u_vis = min(1.0, max(-1.0, utility))
            window = dict(score, upright=upright, u_vis=u_vis)
            windows[owner].append(window)
            if score_cache is not None and score["h_bar"] is not None:
                z = episodes[owner].transitions[0][3]
                fields = ("m_j", "D_j", "d_ood", "w_b", "h_bar", "u_vis")
                score_cache.append((z.copy(), {k: window[k] for k in fields}))
        pending.clear()
        videos.clear()
        masks.clear()

    for owner, episode in enumerate(episodes):
        poses = episode.snapshots
        full, tail = divmod(len(poses), WINDOW)
        require(not tail or episode.fallen, "Unexpected partial nonterminal window")
        for start in range(0, full * WINDOW, WINDOW):
            stop = start + WINDOW
            video, mask, _ = scene.frame_clip(poses[start:stop:2])
            upright = bool(np.all(episode.up_steps[start:stop] > 0.85))
            pending.append((owner, upright and not (episode.fallen and stop == len(poses))))
            videos.append(video)
            masks.append(mask)
            if len(videos) == vjepa_batch:
                flush()
    if pending:
        flush()
    for episode, scores in zip(episodes, windows, strict=True):
        tail = len(episode.snapshots) % WINDOW
        if tail:
            # The frozen judge constructs this absorbing score without rendering or encoding.
            scores.extend(dict(w, d_ood=0.0, u_vis=-1.0)
                          for w in judge.windows(scene, episode.snapshots[-tail:], episode.fallen))
    return windows


def enrich_plusd_windows(windows, total_env_steps, total_steps):
    for w in windows:
        if total_env_steps <= PATHWAY_B_WARMUP_FRAC * total_steps:
            width = 1.0
        elif "h_bar" in w and w["h_bar"] is None:
            width = ABSORBING_FALL_WIDTH
        else:
            degrade = max(0.0, -0.50 - w["m_j"]) + max(0.0, w["d_ood"] - 0.05)
            width = 0.50 + 0.50 * math.exp(-2.0 * degrade)
        w["w_b_eff"] = width


class Archive:
    def __init__(self):
        self.items = deque(maxlen=128)
        self.frontier = deque(maxlen=64)
        self.sector_counts = np.zeros(len(SKILLS), dtype=int)
        self.warmup_angles = None

    def record(self, rng, z, windows, safe_states):
        embedded = [w for w in windows if w.get("h_bar") is not None]
        self.items.extend((z.copy(), w["m_j"], w["h_bar"], 1.0 - w["w_b_eff"], w["disp_m"])
                          for w in embedded)
        if not embedded or not safe_states:
            return
        moving = [i for i, state in enumerate(safe_states) if state[3] > 0.03]
        if len(moving) < 2:
            fallback = np.setdiff1d(np.arange(len(safe_states)), moving)
            moving.extend(rng.choice(fallback, size=min(2 - len(moving), len(fallback)), replace=False))
        for i in rng.choice(moving, size=min(2, len(moving)), replace=False):
            qpos_tail, qvel, step_t, disp, _ = safe_states[i]
            self.frontier.append(((qpos_tail, qvel, step_t), embedded[-1]["m_j"], disp))

    def sectors(self, theta):
        return np.floor(((theta + np.pi) % (2 * np.pi)) * (len(self.sector_counts) / (2 * np.pi))).astype(int)

    def sample(self, rng, episode, progress):
        warmup = episode <= STRATIFIED_WARMUP_EPISODES
        archive_draw = False
        init_state = None
        if self.items:
            skills, margins, vectors, deficits, disps = map(np.asarray, zip(*self.items))
        if warmup:
            if self.warmup_angles is None:
                sector_width = 2 * np.pi / STRATIFIED_WARMUP_EPISODES
                centers = -np.pi + sector_width * (np.arange(STRATIFIED_WARMUP_EPISODES) + 0.5)
                self.warmup_angles = rng.permutation(centers + rng.uniform(-0.10, 0.10, len(centers)))
            theta = self.warmup_angles[episode - 1]
        elif len(self.items) >= 8 and rng.random() >= UNIFORM_MIX:
            archive_draw = True
            rank_m = (ranks(np.minimum(margins, ARCHIVE_MARGIN_CAP)) + 1) / len(margins)
            rank_disp = (ranks(disps) + 1) / len(disps)
            distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
            np.fill_diagonal(distances, np.inf)
            novelty = np.maximum(1e-6, np.partition(distances, 4, axis=1)[:, :5].mean(axis=1))
            item_sectors = self.sectors(np.arctan2(skills[:, 1], skills[:, 0]))
            inv_density = 1.0 / np.sqrt(np.maximum(1, self.sector_counts[item_sectors]))
            prob = rank_m * novelty * rank_disp * inv_density
            anchor = skills[rng.choice(len(skills), p=prob / prob.sum())]
            theta = np.arctan2(anchor[1], anchor[0]) + rng.normal(0.0, 0.25)
        else:
            theta = rng.uniform(-np.pi, np.pi)

        if not warmup and progress < FRONTIER_ANNEAL_FRAC and len(self.frontier) >= 4:
            p_branch = FRONTIER_BRANCH_MAX * (1.0 - progress / FRONTIER_ANNEAL_FRAC)
            if rng.random() < p_branch:
                rank_m = ranks([f[1] for f in self.frontier]) / (len(self.frontier) - 1)
                rank_disp = ranks([f[2] for f in self.frontier]) / (len(self.frontier) - 1)
                prob = np.exp((0.5 * rank_m + 0.5 * rank_disp) / 0.4)
                init_state, _, _ = self.frontier[rng.choice(len(self.frontier), p=prob / prob.sum())]

        self.sector_counts[self.sectors(theta)] += 1
        z = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        sigma = 0.0
        if self.items:
            near = np.argsort(-(skills @ z))[:5]
            sigma = ARCHIVE_NOISE_RANGE * float(np.clip(np.mean(deficits[near]), 0.0, 1.0))
        if progress > NOISE_ANNEAL_START:
            sigma *= max(0.0, (1.0 - progress) / (1.0 - NOISE_ANNEAL_START))
        return z, sigma, archive_draw, init_state


def mean(values):
    return float(np.mean(values))


def upright_fractions(up_steps, fallen_steps):
    upright_step_frac = np.count_nonzero((up_steps[:TRAIN_HORIZON] > 0.70)
                                        & ~fallen_steps[:TRAIN_HORIZON]) / TRAIN_HORIZON
    half = TRAIN_HORIZON // 2
    final_half_upright = np.count_nonzero(up_steps[half:TRAIN_HORIZON] > 0.70) / half
    return upright_step_frac, final_half_upright


def endpoint_spreads(endpoints):
    if len(endpoints) < 2:
        return np.zeros(len(endpoints))
    distances = np.linalg.norm(endpoints[:, None, :] - endpoints[None, :, :], axis=-1)
    return distances.sum(axis=1) / (len(endpoints) - 1)


def evaluate(env, scene, judge, agent, horizon, final, vjepa_batch):
    stride = 1 if final else 2
    skill_ids = range(0, len(SKILLS), stride)
    episodes = [rollout(env, agent.action, SKILLS[i], horizon, init_state=None) for i in skill_ids]
    windows = score_rollouts(scene, judge, episodes, vjepa_batch)
    stats, videos, all_cells = [], {}, set()
    spreads = endpoint_spreads(np.stack([episode.snapshots[-1, :2] for episode in episodes]))
    for i, episode, wins, spread in zip(skill_ids, episodes, windows, spreads, strict=True):
        poses = episode.snapshots
        xy = np.vstack((env.home[:2], poses[:, :2])) - env.home[:2]
        distance = np.linalg.norm(xy, axis=1)
        displacement = float(distance.max())
        cells = set(map(tuple, np.floor(xy / 0.25).astype(np.int64)))
        all_cells.update(cells)
        upright = not episode.fallen
        fallen_steps = np.fromiter((tr[4] for tr in episode.transitions), dtype=bool, count=len(poses))
        upright_step_frac, final_half_upright = upright_fractions(episode.up_steps, fallen_steps)
        stats.append(dict(
            skill=i, z=SKILLS[i].tolist(), steps=len(poses), fell=episode.fallen, xy=xy.round(5).tolist(),
            disp_at_t20=float(distance[min(20, len(poses))]), disp_at_t128=float(distance[min(128, len(poses))]),
            displacement=displacement, max_displacement=displacement,
            upright_mean_displacement=displacement if upright else 0.0,
            upright_step_frac=upright_step_frac, upright_disp_score=displacement * upright_step_frac,
            final_half_upright=final_half_upright, endpoint_spread_m=float(spread),
            fall_rate=float(episode.fallen), upright_skill_frac=float(upright), state_coverage_cells=len(cells),
            physical_cost=mean([tr[-1] for tr in episode.transitions]),
            m_j=mean([w["m_j"] for w in wins]), D_j=mean([w["D_j"] for w in wins]),
            windows=[{k: v for k, v in w.items() if k != "h_bar"} for w in wins],
        ))
        if final and i % 4 == 0:
            videos[i] = poses
    upright_disps = [s["displacement"] for s in stats if not s["fell"]]
    summary = {field: mean([s[field] for s in stats]) for field in (
        "disp_at_t20", "disp_at_t128", "m_j", "displacement", "fall_rate", "upright_skill_frac",
        "upright_step_frac", "upright_disp_score", "final_half_upright", "endpoint_spread_m",
    )}
    summary.update(skills=stats, upright_mean_displacement=mean(upright_disps) if upright_disps else 0.0,
                   state_coverage_cells=len(all_cells))
    return summary, videos


def train_method(method, pool, env, scene, judge, args, horizon, batch_size, obs_stats):
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    behavior_seed, replay_seed, episode_seed = np.random.SeedSequence(args.seed).spawn(3)
    rng = np.random.default_rng(behavior_seed)
    episode_rng = np.random.default_rng(episode_seed)
    replay = Replay(np.random.default_rng(replay_seed))
    agent = MetraV5(method, judge.device, *obs_stats)
    archive = Archive()
    score_cache = deque(maxlen=SCORE_CACHE_CAPACITY)
    checks, history, samples = [], [], {}
    total_env_steps = total_grad_updates = batch_index = 0
    next_eval_step = args.eval_every_steps
    batch_budget = args.n_envs * horizon
    eval_wall_sec = 0.0
    while True:
        batch_index += 1
        progress = total_env_steps / args.total_steps
        specs, archive_draws = [], []
        for slot in range(args.n_envs):
            episode_num = (batch_index - 1) * args.n_envs + slot + 1
            if method == METHODS[2]:
                z, noise, archive_draw, init_state = archive.sample(rng, episode_num, progress)
            else:
                z = uniform_skill(rng)
                noise, archive_draw, init_state = 0.0, False, None
            specs.append((z, noise, init_state, int(episode_rng.integers(2**63))))
            archive_draws.append(archive_draw)
        episodes = pool.collect(agent.actor.numpy_weights(), specs, obs_stats)
        batch_env_steps = sum(len(ep.transitions) for ep in episodes)
        total_env_steps += batch_env_steps
        judged = method != METHODS[0] and (batch_index - 1) % args.judge_stride == 0
        if method == METHODS[0]:
            windows = [[neutral_window() for _ in range(math.ceil(len(ep.transitions) / WINDOW))]
                       for ep in episodes]
        else:
            windows = score_rollouts(scene, judge, episodes, args.vjepa_batch, judged=judged, score_cache=score_cache)

        batch_deficit = None
        if method == METHODS[2]:
            for (z, _, _, _), ep, wins in zip(specs, episodes, windows, strict=True):
                enrich_plusd_windows(wins, total_env_steps, args.total_steps)
                for i, w in enumerate(wins):
                    xy = ep.snapshots[i * WINDOW:(i + 1) * WINDOW, :2]
                    w["disp_m"] = float(np.linalg.norm(xy - xy[0], axis=1).max())
                archive.record(rng, z, wins, ep.safe_states)
            batch_deficit = mean([1.0 - w["w_b_eff"] for wins in windows for w in wins])
        for ep, wins in zip(episodes, windows, strict=True):
            replay.add_episode(ep.transitions, wins)

        updates = args.updates_per_batch if args.smoke_test else min(
            args.updates_per_batch, max(16, round(args.updates_per_batch * batch_env_steps / batch_budget)),
        )
        values = torch.stack([agent.update(replay, batch_size) for _ in range(updates)])
        require(values.isfinite().all(), f"Nonfinite {method} update at batch {batch_index}")
        encoder, critic, actor, dual, alpha, entropy, policy_std = values.mean(0).cpu().tolist()
        require(alpha > 0.0, f"Nonpositive {method} alpha at batch {batch_index}")
        total_grad_updates += updates
        window_fields = ("m_j", "D_j", "d_ood", "w_b", "w_b_eff", "u_vis", "disp_m")
        episode_stats = [dict(
            z=z.tolist(), behavior_noise=noise, frontier_reset=init_state is not None, archive_draw=draw,
            fall=ep.fallen, steps=len(ep.transitions), physical_cost=mean([tr[-1] for tr in ep.transitions]),
            window_scores=[{k: w[k] for k in window_fields if k in w} for w in wins]
            if method != METHODS[0] else [],
        ) for (z, noise, init_state, _), ep, wins, draw in zip(specs, episodes, windows, archive_draws, strict=True)]
        history.append(dict(
            batch=batch_index, batch_env_steps=batch_env_steps, total_env_steps=total_env_steps,
            updates=updates, replay_size=replay.size, judge_batch=judged,
            lambda_eff=agent.lambda_eff, batch_deficit=batch_deficit, archive_windows=len(archive.items),
            frontier_size=len(archive.frontier), episodes=episode_stats, policy_entropy=entropy,
            policy_std=policy_std, losses=dict(encoder=encoder, critic=critic, actor=actor, dual=dual, alpha=alpha),
        ))

        final = total_env_steps >= args.total_steps
        if final or total_env_steps >= next_eval_step:
            eval_started = time.perf_counter()
            checkpoint, samples = evaluate(env, scene, judge, agent, horizon, final, args.vjepa_batch)
            eval_wall_sec += time.perf_counter() - eval_started
            checkpoint.update(lambda_eff=agent.lambda_eff, dual=agent.log_dual.detach().exp().item(),
                              alpha=agent.log_alpha.detach().exp().item())
            checks.append(dict(batch=batch_index, total_env_steps=total_env_steps,
                               total_grad_updates=total_grad_updates, **checkpoint))
            next_eval_step = (total_env_steps // args.eval_every_steps + 1) * args.eval_every_steps
            print(f"{method} steps={total_env_steps} updates={total_grad_updates} skills={len(checkpoint['skills'])} "
                  f"displacement_m={checkpoint['displacement']:.4f} "
                  f"upright_disp={checkpoint['upright_disp_score']:.4f} "
                  f"final_half_up={checkpoint['final_half_upright']:.4f} "
                  f"spread_m={checkpoint['endpoint_spread_m']:.4f} margin={checkpoint['m_j']:.4f} "
                  f"fall_rate={checkpoint['fall_rate']:.4f} lambda_eff={checkpoint['lambda_eff']:.4f} "
                  f"dual={checkpoint['dual']:.4f} alpha={checkpoint['alpha']:.5f}", flush=True)
        if final:
            break
    wall_sec = time.perf_counter() - started
    summary = {k: v for k, v in checks[-1].items() if k != "skills"}
    summary.update(wall_sec=wall_sec, steps_per_sec=total_env_steps / wall_sec, eval_wall_sec=eval_wall_sec)
    return dict(training=history, checkpoints=checks, final=summary, total_env_steps=total_env_steps,
                total_grad_updates=total_grad_updates, wall_sec=wall_sec, steps_per_sec=summary["steps_per_sec"]), samples


def train(pool, env, scene, judge, args, horizon, batch_size):
    obs_stats = collect_observation_stats(pool, args)
    results, video = {}, {}
    for method in METHODS:
        results[method], video[method] = train_method(
            method, pool, env, scene, judge, args, horizon, batch_size, obs_stats,
        )
    return results, video, obs_stats


def curves(path, results):
    fig = figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 2)
    margin, travel = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    fan_grid = grid[1, 0].subgridspec(1, len(METHODS))
    pareto = fig.add_subplot(grid[1, 1])
    extent = max(0.01, max(np.abs(s["xy"]).max() for result in results.values()
                           for s in result["checkpoints"][-1]["skills"]))
    for i, (method, label) in enumerate(zip(METHODS, NAMES, strict=True)):
        checks = results[method]["checkpoints"]
        for ax, field in ((margin, "m_j"), (travel, "displacement")):
            ax.plot([c["total_env_steps"] for c in checks], [c[field] for c in checks], "o-", label=label)
        skills = checks[-1]["skills"]
        fan = fig.add_subplot(fan_grid[0, i])
        for skill in skills:
            fan.plot(*np.asarray(skill["xy"]).T, linewidth=1)
        fan.set(title=label, aspect="equal", xlabel="x (m)", xlim=(-extent, extent), ylim=(-extent, extent))
        if i == 0:
            fan.set_ylabel("y (m)")
        pareto.scatter([s["displacement"] for s in skills], [s["m_j"] for s in skills], label=label, alpha=0.7)
    margin.set(xlabel="Training environment steps", ylabel="Mean visual margin")
    travel.set(xlabel="Training environment steps", ylabel="Mean max displacement (m)")
    pareto.set(xlabel="Max displacement per skill (m)", ylabel="Visual margin per skill")
    margin.legend()
    pareto.legend()
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=ROBOTS, default=ROBOTS[0])
    parser.add_argument("--total-steps", type=int, default=250000)
    parser.add_argument("--eval-every-steps", type=int, default=50000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--vjepa-batch", type=int, default=16)
    parser.add_argument("--updates-per-batch", type=int, default=128)
    parser.add_argument("--judge-stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    horizon, batch_size = TRAIN_HORIZON, TRAIN_BATCH_SIZE
    if args.smoke_test:
        args.total_steps = args.eval_every_steps = 1024
        args.n_envs, horizon, batch_size, args.updates_per_batch, args.judge_stride = 8, 64, 128, 16, 1
    for arg in ("total_steps", "eval_every_steps", "n_envs", "vjepa_batch", "updates_per_batch", "judge_stride"):
        if getattr(args, arg) < 1:
            parser.error(f"--{arg.replace('_', '-')} must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    parent = DATA / "usd_experiments_v5" / args.robot
    parent.mkdir(parents=True, exist_ok=True)
    run = parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    pool = WorkerPool(args.robot, args.n_envs, horizon)
    try:
        env, scene = QuadrupedUSDEnvV5(args.robot), HeldoutScene(args.robot)
        try:
            judge = FrozenVisualJudge(device)
            with tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as staging:
                out = Path(staging)
                print(f"{args.robot} device={device} workers={args.n_envs} horizon={horizon} "
                      f"target_steps_per_method={args.total_steps} seed={args.seed}", flush=True)
                results, video, (obs_mean, obs_std) = train(pool, env, scene, judge, args, horizon, batch_size)
                curves(out / "usd_comparison_curves.png", results)
                grid_path = out / "rollout_comparison_grid.mp4"
                rollout_grid(grid_path, scene, video, horizon)
                with av.open(str(grid_path)) as check:
                    stream = check.streams.video[0]
                    require((stream.frames, stream.width, stream.height, stream.codec_context.name,
                             stream.format.name, stream.average_rate) == (4 * horizon, 768, 280, "h264", "yuv420p", 20),
                            "Invalid comparison grid")
                metrics = dict(
                    **vars(args), horizon=horizon, batch_size=batch_size, device=device, control_dt=0.05,
                    obs_normalizer=dict(obs_mean=obs_mean.tolist(), obs_std=obs_std.tolist(),
                                        clip=OBS_CLIP, std_min=OBS_STD_MIN,
                                        unlabeled_rollouts=8 if args.smoke_test else 32),
                    settings=dict(
                        obs_dim=FEATURES[0], phi_input_dim=PHI_INPUT_DIM, replay_capacity=REPLAY_CAPACITY,
                        metric="linear_l2_planar", cst_dist_scale=CST_DIST_SCALE,
                        action_scale=ACTION_SCALE, action_lp=ACTION_LP, log_std_bounds=LOG_STD_BOUNDS,
                        target_entropy=TARGET_ENTROPY, alpha_min=ALPHA_MIN,
                        intrinsic_reward_scale=INTRINSIC_REWARD_SCALE, reward_rho=REWARD_RHO,
                        dual_init=DUAL_INIT, dual_lr=DUAL_LR, dual_bounds=DUAL_BOUNDS,
                        displacement="Maximum distance from reset in the horizontal plane",
                        displacement_at_t="Distance from reset at min(t, last observed step)",
                        upright_mean_displacement="Mean max displacement over skills that did not fall",
                        upright_disp_score="Mean displacement weighted by upright steps out of 128",
                        final_half_upright="Mean upright steps with indices 64 through 127, divided by 64",
                        endpoint_spread_m="Mean pairwise distance between final horizontal endpoints",
                        steps_per_sec="Training environment steps divided by method wall time, including evaluation",
                    ),
                    methods=results,
                )
                (out / "usd_comparison_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                                                 encoding="utf-8")
                out.rename(run)
        finally:
            scene.renderer.close()
    finally:
        pool.close()
    print(f"output={run}", flush=True)


if __name__ == "__main__":
    main()
