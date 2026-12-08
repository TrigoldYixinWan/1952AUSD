"""Build the PLUSD v3 training-embodiment videos, aligned masks and source manifest.

Run without arguments for the full dataset. --dry-run exercises all six models
and three quality tiers in a temporary directory. All source selection is allowlisted.
"""
import argparse
import hashlib
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import av
import cv2
import mujoco as mj
import numpy as np
import torch
from filelock import FileLock

from render_100style_dualview import compute_fk_subset, parse_bvh
from organize_and_catalog import load_frame_cuts

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ASSETS = DATA / "assets/mujoco_menagerie"
RENDERS = DATA / "renders/v3_multi_embodiment"
MANIFEST = DATA / "manifests/v3_multi_embodiment_clips.jsonl"
PIPELINE_LOCK = Path(tempfile.gettempdir()) / (
    "plusd-v3-" + hashlib.sha256(str(ROOT).lower().encode()).hexdigest()[:16] + ".lock")
KINE = DATA / "organized/quadruped/source/transitional/go2_kine2go_perturbed"
DOG = DATA / "raw/a2perf_dog_motions"
HUM = DATA / "organized/humanoid/source"
ROBOTS = {"quadruped": ("unitree_go2", "google_barkour_vb", "unitree_go1"),
          "humanoid": ("unitree_h1", "booster_t1", "berkeley_humanoid")}
TIERS = ("clean", "perturbed", "collapse")
# Columns are clean, perturbed and failure counts in each regime.
QUOTAS = {"train": ((21, 15, 7), (11, 10, 8)),
          "reference": ((4, 2, 1), (2, 2, 1)),
          "calib": ((3, 3, 1), (2, 2, 1)),
          "test": ((7, 5, 3), (4, 3, 2))}
# Keep reversed motions and related imitation rollouts on the same split.
DOG_SPLITS = {"train": ("dog_trot", "dog_backwards_trot", "sidesteps", "hopturn"),
              "reference": ("runningman", "turn"), "calib": ("inplace_steps",),
              "test": ("dog_pace", "dog_backwards_pace", "dog_spin")}
KINE_SPLITS = {"train": ("ai4_dog_trot_00", "ai4_dog_canter", "ai4_dog_synth_circle_walk"),
               "reference": ("ai4_dog_run_00",), "calib": ("vhdc_horse1_s1_trot_01",),
               "test": ("ai4_dog_pace", "ai4_dog_left_turn")}
GO_HOME = np.tile([0., .9, -1.8], 4)
H1_HOME = np.r_[np.tile([0., 0., -.4, .8, -.4], 2), np.zeros(9)]
VIDEO_FPS = 20
NUM_FRAMES = 64
VJEPA_FRAME_INDICES = list(range(0, NUM_FRAMES, 2))
T = np.arange(NUM_FRAMES) / VIDEO_FPS
frame_cuts = lru_cache(maxsize=1)(load_frame_cuts)


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rotation_matrices(quats):
    matrices = np.empty((len(quats), 9))
    for mat, quat in zip(matrices, quats):
        mj.mju_quat2Mat(mat, quat / np.linalg.norm(quat))
    return matrices.reshape(-1, 3, 3)


def quaternions(matrices):
    result = np.empty((len(matrices), 4))
    for q, mat in zip(result, matrices):
        mj.mju_mat2Quat(q, np.ascontiguousarray(mat).ravel())
    return result


def seed_for(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def partition(paths):
    paths = sorted(paths)
    random.Random(300).shuffle(paths)
    n = len(paths)
    cuts = [0, round(.6*n), round(.7*n), round(.8*n), n]
    return {s: paths[a:b] for s, a, b in zip(QUOTAS, cuts, cuts[1:])}


def make_plan():
    csv = partition(p for p in (HUM / "steady/lafan1_h1_h1_2/h1").glob("*.csv")
                    if not p.stem.startswith("jumps"))
    bvh = {}
    for regime, folder in (("steady", "steady/100style"), ("transitional", "transitional/100style_tr")):
        paths = sorted((HUM / folder).glob("*/*/*.bvh"))
        # Group all transition fragments from a style if additional TR files arrive.
        groups = defaultdict(list)
        for p in paths:
            if not p.stem.endswith("_ID"):
                groups[p.parent.name if regime == "transitional" else p.stem].append(p)
        bvh[regime] = {s: [] for s in QUOTAS}
        for impaired in (False, True):
            cohort = [k for k, files in groups.items()
                      if (files[0].parents[1].name == "suboptimal_or_asymmetric") == impaired]
            for split, keys in partition(cohort).items():
                bvh[regime][split].extend(p for k in keys for p in groups[k])
    result = []
    for morph, robots in ROBOTS.items():
        for robot in robots:
            for split, quotas in QUOTAS.items():
                for regime, counts in zip(("steady", "transitional"), quotas):
                    dog = [DOG / (name + ".txt") for name in DOG_SPLITS[split]]
                    kine = [p for name in KINE_SPLITS[split] for p in sorted((KINE / name).glob("*/traj.pkl"))]
                    random.Random(seed_for(split + regime)).shuffle(kine)
                    for tier, count in zip(TIERS, counts):
                        for i in range(count):
                            clip = f"{robot}_{split}_{regime}_{tier}_{i:02}"
                            if tier == "collapse":
                                source, take, dataset = None, f"sim/{clip}", "MuJoCo"
                            elif morph == "quadruped":
                                pool = kine if tier == "perturbed" else dog
                                if tier == "clean" and regime == "steady":
                                    pool = [p for p in dog if p.stem not in ("turn", "hopturn", "dog_spin")]
                                source = pool[i % len(pool)]
                                dataset = "kine2go_perturbed" if tier == "perturbed" else "a2perf"
                                take = str(source.relative_to(KINE).parent.as_posix()) if tier == "perturbed" else source.stem
                            else:
                                use_csv = regime == "steady" and i % 3 == 0
                                pool = csv[split] if use_csv else bvh[regime][split]
                                if not use_csv and tier == "clean":
                                    pool = [p for p in pool if p.parents[1].name != "suboptimal_or_asymmetric"]
                                elif not use_csv and i % 2:
                                    impaired = [p for p in pool if p.parents[1].name == "suboptimal_or_asymmetric"]
                                    pool = impaired or pool
                                source = pool[(i//3 if use_csv else i) % len(pool)]
                                dataset = "LAFAN1_h1" if use_csv else "100STYLE"
                                take = source.parent.name + "_TR" if regime == "transitional" else source.stem
                            result.append(dict(clip_id=clip, embodiment=robot, morphology_family=morph,
                                split=split, regime=regime, quality_tier=tier, source_dataset=dataset,
                                source_take=dataset + "/" + take, source_path=str(source) if source else None,
                                seed=seed_for(clip), variant=i))
    validate_plan(result)
    return result


def validate_plan(rows):
    if len(rows) != 720 or len({r["clip_id"] for r in rows}) != 720:
        raise ValueError("Expected 720 unique clips")
    owners = defaultdict(set)
    for r in rows:
        if r["embodiment"] not in ROBOTS[r["morphology_family"]]:
            raise ValueError("Unexpected embodiment")
        owners[r["source_take"]].add(r["split"])
    if any(len(s) != 1 for s in owners.values()):
        raise ValueError("A source take crosses splits")
    for robots in ROBOTS.values():
        for robot in robots:
            sub = [r for r in rows if r["embodiment"] == robot]
            if len({r["source_take"] for r in sub if r["source_path"]}) < 20:
                raise ValueError(f"Too few independent motion trajectories for {robot}")
            counts = Counter((r["split"], r["regime"], r["quality_tier"]) for r in sub)
            for split, quotas in QUOTAS.items():
                for regime, quota in zip(("steady", "transitional"), quotas):
                    if tuple(counts[split, regime, q] for q in TIERS) != quota:
                        raise ValueError(f"Incorrect clip counts for {robot}/{split}/{regime}")


@lru_cache(maxsize=6)
def read_motion(path):
    if path.suffix == ".bvh":
        joints, a, dt = parse_bvh(path)
        return a, dt, joints
    if path.suffix == ".csv":
        a = np.loadtxt(path, delimiter=",")
        if a.shape[1] != 26:
            raise ValueError(path)
        return a, 1/30, None
    if path.suffix == ".txt":
        doc = json.loads(path.read_text())
        return np.asarray(doc["Frames"]), doc["FrameDuration"], doc
    records = torch.load(path, map_location="cpu", weights_only=False)
    return np.stack([np.concatenate([np.asarray(r[k]).ravel() for k in
                     ("base_pos", "base_quat", "dof_pos")]) for r in records]), 1/60, None


def bvh_pose(joints, a, ix):
    xyz, rot = compute_fk_subset(joints, a, ix)
    # BVH +Z forward, +X left, +Y up -> Menagerie +X forward, +Y left, +Z up.
    basis = np.eye(3)[[2, 0, 1]]
    orient = basis @ rot @ basis.T
    local = np.einsum("tji,tkj->tki", rot, xyz - xyz[:, :1]) @ basis.T
    parts = {j["name"]: local[:, i] for i, j in enumerate(joints)}
    angles = np.zeros((len(ix), 19))
    for side, leg, arm in (("Left", 0, 11), ("Right", 5, 15)):
        def bone(start, end):
            v = parts[side+end] - parts[side+start]
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        thigh, shin, foot = bone("Hip", "Knee"), bone("Knee", "Ankle"), bone("Ankle", "Toe")
        upper, fore = bone("Shoulder", "Elbow"), bone("Elbow", "Wrist")
        pitch = lambda v: np.arctan2(-v[:, 0], -v[:, 2])
        bend = lambda u, v: np.arccos(np.clip((u*v).sum(1), -1, 1))
        angles[:, leg+1] = np.arcsin(thigh[:, 1])
        angles[:, leg+2] = pitch(thigh)
        angles[:, leg+3] = bend(thigh, shin)
        angles[:, leg+4] = -np.arctan2(foot[:, 2], foot[:, 0]) - pitch(shin) - .47
        angles[:, arm] = pitch(upper)
        angles[:, arm+1] = np.arcsin(upper[:, 1])
        angles[:, arm+3] = bend(upper, fore)
    shoulders = parts["LeftShoulder"] - parts["RightShoulder"]
    angles[:, 10] = np.arctan2(-shoulders[:, 0], shoulders[:, 1])
    return xyz[:, 0] @ basis.T, orient, angles


def retarget_joints(robot, home, angles):
    if robot == "unitree_h1":
        return angles
    if robot in ROBOTS["quadruped"]:
        d = (angles - GO_HOME).reshape(len(angles), 4, 3)
        if robot == "unitree_go1":
            d = d[:, [1, 0, 3, 2]]
        if robot == "google_barkour_vb":
            # FK about home: hip axis -Y, knee axis +Y, left abduction -X.
            # Both knees lower the foot with increasing angle at their own home.
            d = d[:, [0, 2, 1, 3]].copy()
            d[:, :, 1] *= -1
            d[:, :2, 0] *= -1
        return home[7:] + d.reshape(len(angles), 12)
    d = angles - H1_HOME
    out = np.tile(home[7:], (len(angles), 1))
    if robot == "booster_t1":
        out[:, 10] += d[:, 10]
        for leg, arm, dst, arm_dst, sign in ((0, 11, 11, 2, 1), (5, 15, 17, 6, -1)):
            out[:, dst:dst+5] += d[:, [leg+2, leg+1, leg, leg+3, leg+4]]
            out[:, arm_dst:arm_dst+2] += d[:, arm:arm+2]
            out[:, arm_dst+3] += sign * d[:, arm+3]
    else:
        for leg, dst in ((0, 0), (5, 6)):
            # HR/HAA axes lie on opposite diagonals of the sagittal plane.
            out[:, dst] += (d[:, leg] + d[:, leg+1]) / math.sqrt(2)
            out[:, dst+1] += (d[:, leg] - d[:, leg+1]) / math.sqrt(2)
            out[:, dst+2:dst+5] += d[:, leg+2:leg+5]
            out[:, dst+5] -= .5*d[:, leg+1]
    return out


def reference_pose(row, home, rng):
    path = Path(row["source_path"])
    a, dt, aux = read_motion(path)
    rate = rng.uniform(.78, 1.15)
    walk = (row["regime"] == "steady" and path.stem in ("dog_trot", "dog_pace")
            and row["variant"] >= 3 and row["variant"] % 2 == 0)
    if walk:
        rate *= .55
    times = T * rate
    style = path.stem if path.suffix != ".pkl" else path.parent.parent.name
    if row["regime"] == "transitional" and path.suffix == ".txt":
        variant = row["variant"] % 3
        s = T / T[-1]
        times = (T[-1] * (s ** 1.6), T[-1] * (1.0 - (1.0 - s) ** 1.6), T)[variant] * rate
        style += ("_start", "_stop", "_turn")[variant]
    span = int(np.ceil(times[-1]/dt)) + 1
    loop = path.suffix == ".txt"
    low, high = 0, len(a)-1
    if path.suffix == ".bvh":
        style_name, code = path.stem.rsplit("_", 1)
        limits = frame_cuts(DATA/"raw/humanoid/100style/100STYLE/Frame_Cuts.csv")
        low, high = limits.get(style_name, {}).get(code, (low, high))
        high = min(high, len(a)-1)
    start = int(rng.integers(low, len(a) if loop else max(low+1, high-span+2)))
    tick = start + np.rint(times/dt).astype(int)
    ix = tick % len(a) if loop else np.minimum(tick, len(a)-1)
    if path.suffix == ".bvh":
        pos, orient, angles = bvh_pose(aux, a, ix)
    else:
        pos = a[ix, :3].copy()
        quat = a[ix, 3:7]
        angles = a[ix, 7:].copy()
        if path.suffix == ".csv":
            orient = rotation_matrices(quat[:, [3, 0, 1, 2]])
        elif loop:
            # Laikago URDF rest base orientation is xyzw=(.5,.5,.5,.5).
            rest = rotation_matrices(np.full((1, 4), .5))[0]
            orient = rotation_matrices(quat[:, [3, 0, 1, 2]]) @ rest.T
            if aux["EnableCycleOffsetPosition"]:
                delta = a[-1, :3] - a[0, :3]
                pos[:, :2] += (tick//len(a))[:, None] * delta[:2]
            if aux["EnableCycleOffsetRotation"]:
                # Accumulate each cycle's planar rigid transform, including translation.
                cycle_rot = rotation_matrices(a[:, [6, 3, 4, 5]]) @ rest.T
                yaws = np.arctan2(cycle_rot[:, 1, 0], cycle_rot[:, 0, 0])
                cycle = np.unwrap(yaws)[-1]-np.unwrap(yaws)[0]
                for k in np.unique(tick//len(a)):
                    mask = tick//len(a) == k
                    spin = rotation_z(int(k)*cycle)
                    orient[mask] = spin @ orient[mask]
            legs = angles.reshape(len(ix), 4, 3)[:, [1, 0, 3, 2]].copy()
            if walk:
                # Offset the hind pair by a quarter-cycle for a slower four-beat walk.
                hind = a[(ix+len(a)//4) % len(a), 7:].reshape(len(ix), 4, 3)
                legs[:, 2:] = hind[:, [3, 2]]
                style += "_slow_walk"
            legs[:, [1, 3], 0] *= -1
            angles = (legs - np.array([0., .27, -.86])).reshape(len(ix), 12) + GO_HOME
        else:
            orient = rotation_matrices(quat)
            angles = angles.reshape(len(ix), 4, 3)[:, [1, 0, 3, 2]].reshape(len(ix), 12)
    heading = rng.uniform(-np.pi, np.pi)
    yaw = rotation_z(heading)
    if loop and (row["variant"] % 4 == 2 or style.endswith("_turn")):
        # Bend a source stride into a continuous arc without introducing a root discontinuity.
        turn_rate = rng.choice([-.75, .75])
        arc = np.stack([rotation_z(t*turn_rate) for t in T])
        pos = np.cumsum(np.einsum("tij,tj->ti", arc, np.diff(pos, axis=0, prepend=pos[:1])), axis=0)
        orient = arc @ orient
        style += "_circle"
    pos = (pos-pos[0]) @ yaw.T * (home[2]/(.98 if row["morphology_family"] == "humanoid" else .27))
    orient = yaw @ orient
    out = np.tile(home, (len(ix), 1))
    out[:, :2] = pos[:, :2]
    out[:, 3:7] = quaternions(orient)
    out[:, 7:] = retarget_joints(row["embodiment"], home, angles)
    row.update(movement_code=style, source_frame_indices=ix.tolist(), source_fps=1/dt,
               heading_offset_rad=heading, playback_rate=rate,
               source_bvh_sampled_frames=ix[::2].tolist() if path.suffix == ".bvh" else None)
    return out


class RobotScene:
    def __init__(self, robot):
        self.robot = robot
        self.m = m = mj.MjModel.from_xml_path(str(ASSETS / robot / "scene.xml"))
        self.d = d = mj.MjData(m)
        self.home = m.key("home").qpos.copy()
        self.robot_geom = m.geom_bodyid != 0
        floor = m.geom("floor").id
        m.geom_matid[floor] = -1
        m.geom_rgba[floor] = [.64, .68, .72, 1]
        # The scene XMLs add different numbers of world/robot lights. Use one
        # directional key and one camera fill so lighting cannot identify a robot.
        m.light_active[:] = False
        m.light_active[-1] = True
        m.light_diffuse[-1] = .65
        m.light_ambient[:] = 0
        m.light_specular[:] = 0
        m.light_dir[-1] = [.2, .15, -.968]
        m.light_castshadow[-1] = True
        m.vis.quality.shadowsize = 512
        m.vis.headlight.ambient[:] = .50
        m.vis.headlight.diffuse[:] = .32
        m.vis.headlight.specular[:] = 0
        sky = int(np.flatnonzero(m.tex_type == mj.mjtTexture.mjTEXTURE_SKYBOX)[0])
        start = m.tex_adr[sky]
        size = m.tex_width[sky]*m.tex_height[sky]*m.tex_nchannel[sky]
        m.tex_data[start:start+size].reshape(-1, m.tex_nchannel[sky])[:, :3] = [180, 187, 197]
        m.vis.rgba.haze[:] = [.66, .7, .75, 1]
        m.vis.quality.offsamples = 0
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        d.qpos[:] = self.home
        mj.mj_forward(m, d)
        collision = np.flatnonzero(self.robot_geom & ((m.geom_contype | m.geom_conaffinity) != 0))
        # The plane distance uses the true convex support point, including mesh feet.
        self.support = [int(i) for i in collision]
        box = m.geom_aabb[self.robot_geom]
        rot = d.geom_xmat[self.robot_geom].reshape(-1, 3, 3)
        centers = d.geom_xpos[self.robot_geom] + np.einsum("nij,nj->ni", rot, box[:, :3])
        half = np.einsum("nij,nj->ni", np.abs(rot), box[:, 3:])
        self.height = (centers+half)[:, 2].max() - (centers-half)[:, 2].min()
        self.floor = floor
        self.mass = m.body_mass.sum()
        # Convert installed position servos and motors to the same torque interface.
        self.act_joints = m.actuator_trnid[:, 0]
        self.dofs = m.jnt_dofadr[self.act_joints]
        if not np.allclose(m.actuator_gear[:, 0], 1):
            raise ValueError("Unexpected actuator transmission")
        m.actuator_gaintype[:] = mj.mjtGain.mjGAIN_FIXED
        m.actuator_biastype[:] = mj.mjtBias.mjBIAS_NONE
        m.actuator_gainprm[:, 0] = 1
        m.actuator_ctrllimited[:] = False
        self.opt.sitegroup[:] = 0
        m.opt.timestep = min(.001, m.opt.timestep)
        self.renderer = mj.Renderer(m, height=128, width=256)

    def ground(self):
        return min(mj.mj_geomDistance(self.m, self.d, self.floor, i, 5., None) for i in self.support)

    def aligned(self, q):
        d, m = self.d, self.m
        d.qpos[:] = q
        d.qpos[7:] = np.clip(d.qpos[7:], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        mj.mj_forward(m, d)
        d.qpos[2] += .001 - self.ground()
        return d.qpos.copy()

    def simulate(self, row, target, rng):
        d, m = self.d, self.m
        medium = row["quality_tier"] == "perturbed"
        mode = "pd_recovery" if medium else row["movement_code"]
        mj.mj_resetData(m, d)
        d.qpos[:] = target[0]
        if mode == "freeze_stand":
            return np.repeat(target[:1], NUM_FRAMES, axis=0)
        if not medium:
            if mode != "gravity_fall":
                d.qvel[3] = rng.uniform(5., 8.)
        mj.mj_forward(m, d)
        error = np.zeros(m.nv)
        torque = np.empty(m.nv)
        frames = []
        frame_dt = 1.0 / VIDEO_FPS
        count = round(frame_dt / m.opt.timestep)
        impulse = rng.choice([-1, 1]) * self.mass * rng.uniform(2., 5.)
        for t in range(NUM_FRAMES):
            frames.append(d.qpos.copy())
            if t == NUM_FRAMES - 1:
                break
            delta = np.empty(m.nv)
            mj.mj_differentiatePos(m, delta, frame_dt, target[t], target[t+1])
            for k in range(count):
                if medium:
                    desired = target[t].copy()
                    mj.mj_integratePos(m, desired, delta, k*m.opt.timestep)
                    mj.mj_differentiatePos(m, error, 1., d.qpos, desired)
                    vel = delta - d.qvel
                    # Mass-matrix PD accounts for the large trunk/limb inertia difference.
                    accel = 230*error + 28*vel
                    mj.mj_mulM(m, d, torque, np.clip(accel, -160., 160.))
                    torque += d.qfrc_bias
                    d.qfrc_applied[:6] = torque[:6]
                    d.qfrc_applied[1] += impulse if 12 <= t <= 15 else 0.
                    d.ctrl[:] = np.clip(torque[self.dofs], -3*self.mass, 3*self.mass)
                elif mode == "floor_flail" and k % max(1, count//4) == 0:
                    d.ctrl[:] = rng.uniform(-.55, .55, m.nu)*self.mass
                mj.mj_step(m, d)
        if any(d.warning[i].number for i in (mj.mjtWarning.mjWARN_BADQPOS,
                    mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQACC)):
            raise ValueError(f"Unstable simulation for {row['clip_id']}")
        if mode == "freeze_lie":
            return np.repeat(d.qpos[None, :], NUM_FRAMES, axis=0)
        return np.stack(frames)

    def poses(self, row):
        rng = np.random.default_rng(row["seed"])
        if row["source_path"]:
            for _ in range(48):
                target = reference_pose(row, self.home, rng)
                if rotation_matrices(target[:, 3:7])[:, 2, 2].min() > .72:
                    break
            else:
                raise ValueError(f"No upright source window for {row['clip_id']}")
        else:
            modes = ("side_tip", "floor_flail", "gravity_fall")
            if row["regime"] == "transitional":
                modes += ("freeze_lie", "freeze_stand")
            mode = modes[row["variant"] % len(modes)]
            row.update(movement_code=mode, source_frame_indices=None, source_bvh_sampled_frames=None)
            target = np.tile(self.home, (NUM_FRAMES, 1))
            roll = rng.uniform(.65, .85) if mode in ("side_tip", "freeze_lie", "floor_flail") else 0.
            c, s = math.cos(roll), math.sin(roll)
            tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            target[:, 3:7] = quaternions([rotation_z(rng.uniform(-3, 3)) @ tilt])[0]
            target[:, 7:] += rng.normal(0, .065, self.m.nq-7)
        target = np.stack([self.aligned(q) for q in target])
        if row["quality_tier"] == "clean":
            return target
        if row["quality_tier"] == "perturbed":
            # A single delayed leg adds a measurable asymmetry to the tracking task.
            leg = {"booster_t1": slice(18, 24), "unitree_h1": slice(7, 12),
                   "berkeley_humanoid": slice(7, 13)}.get(self.robot, slice(7, 10))
            target[2:, leg] = target[:-2, leg].copy()
        return self.simulate(row, target, rng)

    def render(self, poses, zoom=1.):
        frames, masks, ups, floors, lifts, heights = [], [], [], [], [], []
        clipped = False
        d, m, renderer = self.d, self.m, self.renderer
        for q in poses:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            rot = d.xmat[1].reshape(3, 3)
            ups.append(rot[2, 2])
            floors.append(self.ground())
            if self.robot == "google_barkour_vb":
                foot = [mj.mj_geomDistance(m, d, self.floor, i, 5., None) for i in self.foot_ids]
                lifts.append(max(foot)-min(foot))
            yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
            box = m.geom_aabb[self.robot_geom]
            zaxis = d.geom_xmat[self.robot_geom, 6:9]
            z = d.geom_xpos[self.robot_geom, 2] + (zaxis*box[:, :3]).sum(1)
            ext = (np.abs(zaxis)*box[:, 3:]).sum(1)
            self.cam.lookat[:] = [q[0], q[1], .5*((z+ext).max()+(z-ext).min())]
            # Keep a fallen robot in frame, retaining comparable scale through a fall.
            self.cam.distance = self.height * zoom
            panels, segments = [], []
            for angle, elevation in ((90, -8), (45, -22)):
                self.cam.azimuth, self.cam.elevation = yaw + angle, elevation
                renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = True
                renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                renderer.disable_segmentation_rendering()
                panels.append(renderer.render())
                renderer.enable_segmentation_rendering()
                seg = renderer.render()
                ids = seg[:, :, 0]
                segments.append((seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) &
                                (ids > 0) & self.robot_geom[np.clip(ids, 0, m.ngeom-1)])
                yy, xx = np.nonzero(segments[-1])
                if not len(yy):
                    raise ValueError("Robot outside the camera view")
                heights.append((np.ptp(yy)+1)/128)
                clipped |= yy.min() <= 1 or yy.max() >= 126 or xx.min() <= 1 or xx.max() >= 254
            rgb, mask = np.vstack(panels), np.vstack(segments)
            rgb[127:129], mask[127:129] = [38, 43, 49], False
            frames.append(rgb)
            masks.append(mask)
        # Pool exact visible pixels over each token receptive field. Keep blur within a view.
        # The zoom preview already consists entirely of sampled poses.
        sampled = np.stack(masks[::2] if len(poses) == NUM_FRAMES else masks)
        tubelets = len(sampled) // 2
        pixels = sampled.reshape(tubelets, 2, 256, 256).max(axis=1)
        patches = pixels.reshape(tubelets, 16, 16, 16, 16)
        # Mixed max/area pooling preserves thin limbs on the 16-pixel lattice.
        pooled = (.55*patches.max(axis=(2, 4)) + .45*patches.mean(axis=(2, 4))).astype(np.float32)
        for grid in pooled:
            for view in (grid[:8], grid[8:]):
                view[:] = cv2.GaussianBlur(view, (3, 3), .42, borderType=cv2.BORDER_REPLICATE)
        stats = dict(fg_mean=float(pooled.mean()), min_trunk_up_z=float(min(ups)),
                     max_abs_ground_m=float(np.abs(floors).max()), panel_height_fraction=float(np.median(heights)),
                     clipped=bool(clipped))
        if lifts:
            stats["max_foot_lift_m"] = max(lifts)
        return np.stack(frames), pooled.astype(np.float16), stats

    @property
    def foot_ids(self):
        mesh_id = self.m.mesh("foot").id
        return np.flatnonzero((self.m.geom_type == mj.mjtGeom.mjGEOM_MESH) &
                              (self.m.geom_dataid == mesh_id))


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as c:
        stream = c.add_stream("libx264", rate=VIDEO_FPS)
        stream.width = stream.height = 256
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for rgb in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                c.mux(packet)
        for packet in stream.encode():
            c.mux(packet)


def contact_sheet(rows, masks, path):
    sheet = np.full((36 + 6*284, 1024, 3), 238, np.uint8)
    def label(s, x, y):
        cv2.putText(sheet, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .65, (35, 38, 42), 1, cv2.LINE_AA)
    for col, title in enumerate(("Clean", "Perturbed", "Collapse", "Clean / token mask")):
        label(title, col*256+10, 26)
    for ri, robot in enumerate(sum(ROBOTS.values(), ())):
        y = 36 + ri*284
        label(robot, 10, y+21)
        for ci, tier in enumerate(TIERS):
            idx = next(i for i, r in enumerate(rows) if r["embodiment"] == robot and r["quality_tier"] == tier)
            with av.open(rows[idx]["mp4_path"]) as c:
                stream = c.streams.video[0]
                if stream.frames != NUM_FRAMES or stream.average_rate != VIDEO_FPS:
                    raise ValueError(f"Unexpected MP4 frame count or rate for {rows[idx]['clip_id']}")
                frame = next(f for i, f in enumerate(c.decode(video=0)) if i == NUM_FRAMES // 2).to_ndarray(format="bgr24")
            sheet[y+28:y+284, ci*256:(ci+1)*256] = frame
            if ci == 0:
                alpha = cv2.resize(masks[idx][NUM_FRAMES // 8].astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)[:, :, None]*.7
                sheet[y+28:y+284, 768:] = frame*(1-alpha) + np.array([65, 215, 245])*alpha
    if not cv2.imwrite(str(path), sheet):
        raise OSError(path)


def render_robot(robot, rows, root, receipts, dry):
    masks = []
    scene = RobotScene(robot)
    try:
        for n, row in enumerate(rows):
            path = root / row["morphology_family"] / robot / (row["clip_id"]+".mp4")
            receipt = receipts / (row["clip_id"]+".npz")
            if receipt.exists() and path.is_file():
                with np.load(receipt, allow_pickle=False) as saved:
                    row.update(json.loads(saved["meta"].item()))
                    masks.append(saved["mask"])
                continue
            poses = scene.poses(row)
            if not np.isfinite(poses).all():
                raise ValueError(f"Nonfinite trajectory: {row['clip_id']}")
            # Slender bipeds need closer framing to resolve the silhouette.
            distance = 2.75 if row["morphology_family"] == "quadruped" else 1.95
            for window in (poses[::4], poses):
                for attempt in range(8):
                    frames, mask, stats = scene.render(window, distance)
                    if not stats["clipped"] and .05 <= stats["fg_mean"] <= .65:
                        break
                    if attempt < 7:
                        distance *= 1.1 if stats["clipped"] or stats["fg_mean"] > .65 else .94
            if stats["clipped"] or not .05 <= stats["fg_mean"] <= .65 or not mask.max() <= 1:
                raise ValueError(f"Invalid mask for {row['clip_id']}: {stats}")
            if len(frames) != NUM_FRAMES or mask.shape != (len(VJEPA_FRAME_INDICES) // 2, 16, 16):
                raise ValueError(f"Unexpected video or mask shape for {row['clip_id']}: {frames.shape}, {mask.shape}")
            if row["quality_tier"] == "clean" and (stats["min_trunk_up_z"] <= .7 or stats["max_abs_ground_m"] > .005):
                raise ValueError(f"Invalid clean pose for {row['clip_id']}: {stats}")
            row.update(stats, mp4_path=str(path), num_mp4_frames=NUM_FRAMES, video_fps=VIDEO_FPS,
                       sampled_frame_indices=VJEPA_FRAME_INDICES, camera_distance_m=distance*scene.height)
            tmp = path.with_suffix(".tmp.mp4")
            write_video(tmp, frames)
            tmp.replace(path)
            with receipt.with_suffix(".tmp").open("wb") as f:
                np.savez(f, mask=mask, meta=json.dumps(row))
            receipt.with_suffix(".tmp").replace(receipt)
            masks.append(mask)
            if dry or (n+1) % 12 == 0:
                print(robot, n+1, row["clip_id"], stats, flush=True)
    finally:
        scene.renderer.close()
    return rows, masks


def build(root, manifest, dry=False, workers=1, published_root=None):
    rows = make_plan()
    if dry:
        rows = [r for r in rows if r["split"] == "train" and r["regime"] == "steady" and r["variant"] == 0]
    root.mkdir(parents=True, exist_ok=True)
    # A receipt is committed only after both the encoded video and mask are available.
    # Key it to this implementation so interrupted runs cannot reuse obsolete renders.
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    receipts = root / ".pending" / version
    receipts.mkdir(parents=True, exist_ok=True)
    jobs = [(robot, [r for r in rows if r["embodiment"] == robot], root, receipts, dry)
            for robot in sum(ROBOTS.values(), ())]
    if workers == 1:
        results = [render_robot(*args) for args in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(render_robot, *args) for args in jobs]
            results = [f.result() for f in futures]
    rows = [r for group, _ in results for r in group]
    masks = [mask for _, group in results for mask in group]
    barkour = [r["max_foot_lift_m"] for r in rows if r["embodiment"] == "google_barkour_vb" and r["quality_tier"] == "clean"]
    if max(barkour) < .02:
        raise ValueError("Barkour clean motions did not lift the feet")
    with (root / "masks_v3.tmp").open("wb") as f:
        np.savez_compressed(f, clip_ids=[r["clip_id"] for r in rows], masks=np.stack(masks))
    (root / "masks_v3.tmp").replace(root / "masks_v3.npz")
    contact_sheet(rows, masks, root / "preview_6_robots.png")
    if published_root is not None:
        for row in rows:
            row["mp4_path"] = str(published_root / Path(row["mp4_path"]).relative_to(root))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.with_suffix(".tmp").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    manifest.with_suffix(".tmp").replace(manifest)
    for receipt in receipts.glob("*.npz"):
        receipt.unlink()
    receipts.rmdir()
    if not any(receipts.parent.iterdir()):
        receipts.parent.rmdir()
    print(f"Validated {len(rows)} clips, mask shape {np.shape(masks)}, Barkour peak lift {max(barkour):.3f} m", flush=True)


def build_production(workers):
    # Interrupted renders resume in staging. Published videos and their manifest
    # continue to refer to one generation if a subsequent render fails.
    stage = RENDERS.with_name(".v3-render-pending")
    parent = (DATA/"renders").resolve()
    if stage.resolve().parent != parent or RENDERS.resolve().parent != parent:
        raise ValueError("Unexpected render output directory")
    with FileLock(PIPELINE_LOCK):
        build(stage, stage/"clips.jsonl", workers=workers, published_root=RENDERS)
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".v3-previous-", dir=parent) as tmp:
            backup = Path(tmp)/"renders"
            if RENDERS.exists():
                RENDERS.rename(backup)
            try:
                stage.rename(RENDERS)
                (RENDERS/"clips.jsonl").replace(MANIFEST)
            except BaseException:
                if RENDERS.exists():
                    RENDERS.rename(stage)
                if backup.exists():
                    backup.rename(RENDERS)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="plusd-v3-") as folder:
            build(Path(folder), Path(folder)/"clips.jsonl", dry=True)
    else:
        build_production(args.workers)
