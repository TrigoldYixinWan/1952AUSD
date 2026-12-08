"""Blind evaluation of the frozen quadruped ensemble on A1 and ANYmal C."""
import argparse
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from build_multi_embodiment_dataset_v3 import (
    RobotScene, T, TIERS, quaternions, rotation_matrices, rotation_z, seed_for, write_video,
)
from prepare_quadruped_dataset_v3 import DATA, DOGS, INDEX, REGIMES, ROOT, read_jsonl, require
from train_quadruped_reward_v3 import QuadrupedM4v2Member, detection_values, normalized_fg_pool

ROBOTS = ("unitree_a1", "anybotics_anymal_c")
ASSETS = DATA / "assets/held_out_menagerie"
RAW = DATA / "raw/quadruped"
AMP = RAW / "amp_for_hardware"
LOCO = (RAW / "loco_mujoco_v041/quadruped_datasets_perfect_v0.4.1"
        / "unitreea1_simple/perfect_expert_dataset_det.npz")
MODELS = DATA / "models/quadruped_reward_v3"
AUDIT_FIELDS = ("m_j", "q_lcb", "D_j", "std_e", "d_ood")
EPS_FLOOR = .15


def figure(**kwargs):
    import site
    import sysconfig
    from importlib.util import find_spec
    if find_spec("matplotlib") is None:
        base = sysconfig.get_path("purelib", vars={"base": sys.base_prefix, "platbase": sys.base_prefix})
        sys.path.extend(p for p in (base, site.getusersitepackages()) if Path(p).is_dir() and p not in sys.path)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(layout="constrained", **kwargs)
    FigureCanvasAgg(fig)
    return fig


def load_robot(robot, studio_falls=False):
    scene, key = ("scene.xml", "home") if robot == ROBOTS[0] else ("scene_mjx.xml", "standing")
    path = ASSETS / robot / scene
    if robot == ROBOTS[1] and studio_falls:
        # The MJX model has only four foot colliders. Retain its kinematics, mass,
        # keyframe and servos. Restore Menagerie's native floor-contact primitives
        # only in the studio simulator so a fallen trunk cannot sink through the set.
        spec = mj.MjSpec.from_file(str(path))
        spec.geom("floor").conaffinity |= 2
        geometry = ET.parse(path.with_name("anymal_c.xml"))
        for body in geometry.findall(".//worldbody//body"):
            for g in body.findall("geom[@class='collision']"):
                kind = {"cylinder":mj.mjtGeom.mjGEOM_CYLINDER, "box":mj.mjtGeom.mjGEOM_BOX}[g.get("type", "cylinder")]
                spec.body(body.attrib["name"]).add_geom(type=kind, group=3, contype=2, conaffinity=0,
                    mass=0., pos=np.fromstring(g.get("pos", "0 0 0"), sep=" "),
                    quat=np.fromstring(g.get("quat", "1 0 0 0"), sep=" "),
                    size=np.fromstring(g.attrib["size"], sep=" "))
        model = spec.compile()
    else:
        model = mj.MjModel.from_xml_path(str(path))
    require((model.nq, model.nv, model.nu) == (19, 18, 12), f"Unexpected dimensions in {scene}")
    return model, model.key(key).qpos.copy()


def leg_layout(m, robot):
    # Entries always correspond to AMP front-right, front-left, rear-right, rear-left.
    prefixes = ("FR", "FL", "RR", "RL") if robot == ROBOTS[0] else ("RF", "LF", "RH", "LH")
    suffixes = ("hip", "thigh", "calf") if robot == ROBOTS[0] else ("HAA", "HFE", "KFE")
    acts = np.array([[m.actuator(f"{p}_{s}").id for s in suffixes] for p in prefixes])
    joints = m.actuator_trnid[acts, 0]
    feet = []
    for knee in joints[:, 2]:
        ids = np.flatnonzero((m.geom_bodyid == m.jnt_bodyid[knee]) &
                             (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE) &
                             ((m.geom_contype | m.geom_conaffinity) != 0))
        require(len(ids) == 1, f"Ambiguous collision foot for {m.joint(knee).name}")
        feet.append(ids[0])
    return joints, np.array(feet)


class HeldoutScene(RobotScene):
    """Use the dataset renderer, mask pooling, grounding and perturbed-motion integrator."""
    def __init__(self, robot, studio_falls=False):
        self.robot = robot
        self.m, self.home = m, home = load_robot(robot, studio_falls)
        self.d = d = mj.MjData(m)
        self.joints, self.feet = leg_layout(m, robot)
        self.adr = m.jnt_qposadr[self.joints]
        self.robot_geom = m.geom_bodyid != 0
        self.floor = m.geom("floor").id
        self.support = np.flatnonzero(self.robot_geom & ((m.geom_contype | m.geom_conaffinity) != 0)).tolist()
        m.geom_matid[self.floor] = -1
        m.geom_rgba[self.floor] = [.64, .68, .72, 1]
        m.light_active[:] = False
        m.light_active[-1] = True
        m.light_diffuse[-1] = .65
        m.light_ambient[:] = 0
        m.light_specular[:] = 0
        m.light_dir[-1] = [.2, .15, -.968]
        m.light_castshadow[-1] = True
        m.vis.quality.shadowsize = 512
        m.vis.quality.offsamples = 0
        m.vis.headlight.ambient[:] = .50
        m.vis.headlight.diffuse[:] = .32
        m.vis.headlight.specular[:] = 0
        sky = np.flatnonzero(m.tex_type == mj.mjtTexture.mjTEXTURE_SKYBOX)[0]
        start, channels = m.tex_adr[sky], m.tex_nchannel[sky]
        size = m.tex_width[sky] * m.tex_height[sky] * channels
        m.tex_data[start:start+size].reshape(-1, channels)[:, :3] = [180, 187, 197]
        m.vis.rgba.haze[:] = [.66, .7, .75, 1]
        self.opt, self.cam = mj.MjvOption(), mj.MjvCamera()
        self.opt.sitegroup[:] = 0
        d.qpos[:] = home
        mj.mj_forward(m, d)
        box = m.geom_aabb[self.robot_geom]
        rz = d.geom_xmat[self.robot_geom, 6:9]
        centers = d.geom_xpos[self.robot_geom, 2] + (rz * box[:, :3]).sum(1)
        half = (np.abs(rz) * box[:, 3:]).sum(1)
        self.height = (centers + half).max() - (centers - half).min()
        self.stand_feet = d.geom_xpos[self.feet].copy()
        self.mass = float(m.body_mass.sum())
        self.dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        # This private scene runs the dataset's mass-matrix PD only. USD owns a native model.
        require(np.allclose(m.actuator_gear[:, 0], 1), "Expected direct transmissions")
        m.actuator_gaintype[:] = mj.mjtGain.mjGAIN_FIXED
        m.actuator_biastype[:] = mj.mjtBias.mjBIAS_NONE
        m.actuator_gainprm[:, 0] = 1
        m.actuator_ctrllimited[:] = False
        m.opt.timestep = .001
        self.renderer = mj.Renderer(m, height=128, width=256)

    def frame_clip(self, poses):
        zoom = 2.75
        for _ in range(12):
            frames, mask, stats = self.render(poses, zoom)
            if not stats["clipped"] and .05 <= stats["fg_mean"] <= .65:
                require(mask.shape == (16, 16, 16), "Incorrect mask lattice")
                return frames, mask, stats
            zoom *= 1.1 if stats["clipped"] or stats["fg_mean"] > .65 else .94
        raise ValueError(f"Invalid {self.robot} framing: {stats}")

    def fk_probe(self):
        # Actual +0.01 rad displacement in the world frame with the root fixed at home.
        result = {}
        for joints, adr, foot in zip(self.joints, self.adr, self.feet):
            shifts = []
            for j, a in zip(joints, adr):
                self.d.qpos[:] = self.home
                mj.mj_forward(self.m, self.d)
                before = self.d.geom_xpos[foot].copy()
                self.d.qpos[a] += .01
                mj.mj_forward(self.m, self.d)
                delta = self.d.geom_xpos[foot] - before
                shifts.append(delta)
                result[self.m.joint(j).name] = dict(axis=self.m.jnt_axis[j].tolist(),
                    foot_delta_mm=np.round(delta * 1000, 3).tolist())
            sagittal = np.asarray(shifts[1:])
            require(np.all(np.abs(sagittal[:, 1]) < .1 * np.linalg.norm(sagittal, axis=1)),
                    "Thigh/knee probe moved laterally")
        return result

    def retarget_feet(self, offsets):
        # Track measured AMP toe paths in the standing body frame. Starting each clip at
        # the standing branch preserves the X-leg knee configuration on all four limbs.
        m, d = self.m, self.d
        # AMP contains longer extensions than the standing ANYmal workspace. A 5 cm
        # crouch leaves reach for these strides; floor alignment restores stance contact.
        target = self.stand_feet + offsets + [0., 0., .05]
        q = self.home.copy()
        jac = np.zeros((3, m.nv))
        lo, hi = m.jnt_range[self.joints].transpose(2, 0, 1)
        result, residual = [], 0.
        for goals in target:
            for _ in range(20):
                d.qpos[:] = q
                mj.mj_forward(m, d)
                err = goals - d.geom_xpos[self.feet]
                if np.linalg.norm(err, axis=1).max() < .001:
                    break
                for i, foot in enumerate(self.feet):
                    mj.mj_jacGeom(m, d, jac, None, foot)
                    J = jac[:, m.jnt_dofadr[self.joints[i]]]
                    step = J.T @ np.linalg.solve(J @ J.T + .0004*np.eye(3), err[i])
                    q[self.adr[i]] = np.clip(q[self.adr[i]] + np.clip(step, -.15, .15), lo[i], hi[i])
            d.qpos[:] = q
            mj.mj_forward(m, d)
            residual = max(residual, float(np.linalg.norm(goals - d.geom_xpos[self.feet], axis=1).max()))
            result.append(q[self.adr].copy())
        require(residual < .025, f"ANYmal toe tracking residual {residual:.4f} m")
        return np.stack(result), residual


@lru_cache(maxsize=4)
def motion(path):
    if path == LOCO:
        with np.load(path, allow_pickle=False) as raw:
            states, last = raw["states"], raw["last"].ravel()
        require(states.shape == (len(last), 37), "Expected 37-dimensional A1 expert states")
        return states, last
    doc = json.loads(path.read_text())
    a = np.asarray(doc["Frames"])
    require(a.shape[1] == 61, "Expected AMP root, joint, toe and velocity channels")
    return a, doc


def reference(scene, path, regime, variant, rng):
    a, meta = motion(path)
    t = T * rng.uniform(.85, 1.08)
    if regime == "transitional":
        u = T / T[-1]
        t = t[-1] * (u**1.6 if variant % 2 == 0 else 1 - (1-u)**1.6)
    out = np.tile(scene.home, (64, 1))
    info = dict(source=str(path.relative_to(ROOT)), ik_max_error_m=None)
    if path == LOCO:
        # v0.4.1 simple observations omit absolute XY. Integrate the recorded world
        # velocity within one episode at 100 Hz, then sample the same clock as the joints.
        ends = np.unique(np.r_[np.flatnonzero(meta) + 1, len(a)])
        starts = np.r_[0, ends[:-1]]
        span = math.ceil(t[-1] * 100) + 2
        e = rng.choice(np.flatnonzero(ends - starts >= span))
        start = rng.integers(starts[e], ends[e]-span+1)
        part = a[start:start+span]
        ix = np.rint(t*100).astype(int)
        xyz = np.vstack((np.zeros(2), np.cumsum(part[:-1, 16:18]*.01, axis=0)))[ix]
        out[:, :2] = xyz
        for q, angles in zip(out, part[ix, 1:4]):
            mj.mju_euler2Quat(q[3:7], angles.copy(), "xyz")
        out[:, scene.adr.ravel()] = part[ix, 4:16]
        info["first_source_frame"] = int(start)
    else:
        dt = meta["FrameDuration"]
        n = len(a)-1
        start = int(rng.integers(n))
        tick = start + t / dt
        loops, phase = np.divmod(tick, n)
        i = phase.astype(int)
        f = (phase-i)[:, None]
        samples = (1-f)*a[i] + f*a[i+1]
        quat = a[:, [6, 3, 4, 5]]
        sign = np.where((quat[i]*quat[i+1]).sum(1) >= 0, 1, -1)
        orient = rotation_matrices((1-f)*quat[i] + f*quat[i+1]*sign[:, None])
        mats = rotation_matrices(quat)
        yaw = np.unwrap(np.arctan2(mats[:, 1, 0], mats[:, 0, 0]))
        cycle = rotation_z(yaw[-1]-yaw[0]) if meta["EnableCycleOffsetRotation"] else np.eye(3)
        shift = a[-1, :3]-a[0, :3] if meta["EnableCycleOffsetPosition"] else np.zeros(3)
        pos = samples[:, :3] - a[0, :3]
        offset, rot = np.zeros(3), np.eye(3)
        for k in range(int(loops.max())+1):
            take = loops == k
            pos[take] = pos[take] @ rot.T + offset
            orient[take] = rot @ orient[take]
            offset, rot = offset + rot @ shift, rot @ cycle
        out[:, :2] = (pos-pos[0])[:, :2] * scene.home[2]/.27
        out[:, 3:7] = quaternions(orient)
        if scene.robot == ROBOTS[0]:
            out[:, scene.adr.ravel()] = samples[:, 7:19]
        else:
            feet = a[:, 19:31].reshape(-1, 4, 3)
            center = np.median(feet, axis=0)
            center[:, 2] = np.quantile(feet[:, :, 2], .15, axis=0)
            offsets = (samples[:, 19:31].reshape(-1, 4, 3) - center) * 1.35
            joints, info["ik_max_error_m"] = scene.retarget_feet(offsets)
            out[:, scene.adr.ravel()] = joints.reshape(-1, 12)
        info["first_source_frame"] = start
    heading = rotation_z(rng.uniform(-np.pi, np.pi))
    out[:, :2] = out[:, :2] @ heading[:2, :2].T
    out[:, 3:7] = quaternions(heading @ rotation_matrices(out[:, 3:7]))
    return np.stack([scene.aligned(q) for q in out]), info


def make_clip(scene, tier, regime, variant):
    cid = f"{scene.robot}_{regime}_{tier}_{variant:02d}"
    rng = np.random.default_rng(seed_for(cid))
    info = dict(clip_id=cid, robot=scene.robot, tier=tier, regime=regime)
    if tier == "collapse":
        # Start tipped and let Euler integration, gravity and contact produce the fall.
        mode = ("side_tip", "floor_flail", "freeze_lie")[variant % (3 if regime == "steady" else 2)]
        q = scene.home.copy()
        mj.mju_euler2Quat(q[3:7], np.array([rng.uniform(.7, 1.05), 0, rng.uniform(-2, 2)]), "xyz")
        target = np.tile(scene.aligned(q), (64, 1))
        info.update(movement_code=mode, source=None)
    else:
        sources = [AMP/"trot0.txt", AMP/"pace1.txt"]
        if regime == "transitional":
            sources.insert(0, AMP/"hopturn.txt")
        if scene.robot == ROBOTS[0]:
            sources.append(LOCO)
        path = sources[variant % len(sources)]
        target, source = reference(scene, path, regime, variant, rng)
        info.update(source, movement_code=path.stem)
    if tier == "clean":
        clears = []
        for q in target:
            scene.d.qpos[:] = q
            mj.mj_forward(scene.m, scene.d)
            clears.append(scene.d.geom_xpos[scene.feet, 2] - scene.m.geom_size[scene.feet, 0])
        info["peak_foot_clearance_m"] = np.max(clears, axis=0).round(5).tolist()
        require(np.max(clears) > .02, f"No swing clearance in {cid}")
    else:
        if tier == "perturbed":
            leg = scene.adr[variant % 4]
            target[2:, leg] = target[:-2, leg].copy()
        target = scene.simulate(dict(info, quality_tier=tier), target, rng)
    frames, mask, stats = scene.frame_clip(target)
    if tier == "clean":
        require(stats["min_trunk_up_z"] > .75 and stats["max_abs_ground_m"] < .005,
                f"Invalid clean motion in {cid}: {stats}")
    return frames, mask, dict(info, **stats)


class FrozenVisualJudge:
    def __init__(self, device):
        from transformers import AutoVideoProcessor, VJEPA2Model, logging
        logging.disable_progress_bar()
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        path = ROOT / "models/vjepa2-vitl-fpc64-256"
        self.processor = AutoVideoProcessor.from_pretrained(path, local_files_only=True)
        self.encoder = VJEPA2Model.from_pretrained(path, local_files_only=True, dtype=self.dtype,
            attn_implementation="sdpa").to(device).eval().requires_grad_(False)
        b = torch.load(MODELS/"quadruped_m4v2_ensemble_v3.pt", map_location="cpu", weights_only=True)
        require(b["format_version"] == 3 and len(b["members"]) == 5 and not b["smoke_test"]
                and tuple(b["regimes"]) == REGIMES and set(b["robots"]) == set(DOGS)
                and b["pre_normed_input"] and (b["gamma_p"], b["beta_unc"], b["eta_ood"], b["support_knn"])
                == (.5, 1., 1., 5), "Incompatible frozen bundle")
        self.members = []
        for weights in b["members"]:
            member = QuadrupedM4v2Member(seed=0)
            member.load_state_dict(weights, strict=True)
            self.members.append(member.to(device).eval().requires_grad_(False))
        self.cal = {i:{k:v.numpy() if torch.is_tensor(v) else v for k,v in b["calibration"][reg].items()}
                    for i,reg in enumerate(REGIMES)}

    @torch.inference_mode()
    def score(self, videos, masks, regimes):
        n = len(videos)
        pixels = self.processor(videos, do_resize=False, do_center_crop=False,
            do_sample_frames=False, return_tensors="pt").pixel_values_videos.to(self.device, self.dtype)
        require(pixels.shape == (n, 32, 3, 256, 256), "Invalid encoder input")
        hidden = self.encoder.get_vision_features(pixels)
        require(hidden.shape == (n, 4096, 1024) and hidden.isfinite().all(), "Invalid V-JEPA output")
        raw = hidden.reshape(n, 16, 16, 16, 1024).half()
        m = torch.from_numpy(np.stack(masks)).to(self.device)
        k = torch.tensor([REGIMES.index(r) for r in regimes], device=self.device)
        prior_input = normalized_fg_pool(raw, m)
        tokens = F.layer_norm(raw.float(), (1024,)).half()
        outputs = [member(tokens, m, k, zbar=prior_input, pre_normed=True) for member in self.members]
        us = torch.stack([o[0] for o in outputs], dim=1).double().cpu().numpy()
        hs = F.normalize(torch.stack([o[1] for o in outputs]).mean(0), dim=-1).cpu().numpy()
        context = SimpleNamespace(regime=k.tolist())
        scores = []
        for i in range(n):
            v = detection_values(i, context, us, hs, self.cal)
            v.update(U_mean=float(us[i].mean()), m_cap=v["m_capped"], h_bar=hs[i].tolist(),
                     w_b=EPS_FLOOR + (1-EPS_FLOOR)*math.exp(-3*v["D_j"]))
            require(np.isfinite(list(v[k] for k in AUDIT_FIELDS)).all(), "Nonfinite preference score")
            scores.append(v)
        return scores

    def windows(self, scene, snapshots, fallen):
        """Score all complete 20 Hz windows together. A partial fall has no visual embedding."""
        n, tail = divmod(len(snapshots), 64)
        require(not tail or fallen, "Unexpected partial nonterminal window")
        rendered = [scene.frame_clip(snapshots[i*64:(i+1)*64:2]) for i in range(n)]
        scores = self.score([r[0] for r in rendered], [r[1] for r in rendered], ["steady"]*n) if n else []
        if tail:
            scores.append(dict(m_j=-1.5, m_cap=min(-1.5, self.cal[0]["m_cap_k"]), w_b=EPS_FLOOR,
                D_j=1., q_lcb=None, h_bar=None, std_e=None, support_distance=None))
        return scores

def ranks(values):
    _, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1)/2)[inv]


def association(rows):
    tier = ranks([2 - TIERS.index(r["tier"]) for r in rows])
    result = {}
    for field, sign in (("m_j", 1), ("U_mean", 1), ("D_j", -1)):
        value = lambda r: sign*r[field]
        rank = ranks([value(r) for r in rows])
        corr = float(np.corrcoef(tier, rank)[0, 1]) if len(rank) and rank.std() and tier.std() else None
        pairs, all_hits, all_n = {}, 0., 0
        for high, low in (("clean", "collapse"), ("clean", "perturbed"), ("perturbed", "collapse")):
            hits, n = 0., 0
            for robot in ROBOTS:
                group = [r for r in rows if r["robot"] == robot]
                diff = np.subtract.outer([value(r) for r in group if r["tier"] == high],
                                         [value(r) for r in group if r["tier"] == low])
                hits += float((diff > 0).sum() + .5*(diff == 0).sum())
                n += diff.size
            pairs[f"{high}_vs_{low}"] = dict(pairs=n, accuracy=hits/n if n else None)
            all_hits += hits
            all_n += n
        pairs["all"] = dict(pairs=all_n, accuracy=all_hits/all_n if all_n else None)
        pooled = np.subtract.outer([value(r) for r in rows if r["tier"] == "clean"],
                                   [value(r) for r in rows if r["tier"] == "collapse"])
        auc = float(((pooled > 0) + .5*(pooled == 0)).mean()) if pooled.size else None
        result["-D_j" if sign < 0 else field] = dict(pairwise=pairs, spearman=corr,
            auroc_clean_vs_collapse=auc, within_robot_auroc=pairs["clean_vs_collapse"]["accuracy"])
    return result


def summarize(rows, source_rows):
    clean = [r for r in rows if r["tier"] == "clean"]
    def means(group):
        return {k:float(np.mean([r[k] for r in group])) for k in AUDIT_FIELDS} if group else {}
    target, source = means(clean), means(source_rows)
    return dict(count=len(rows), ranking=association(rows),
        per_regime={k:association([r for r in rows if r["regime"] == k]) for k in REGIMES},
        delta_morph=dict(target_clean_count=len(clean), source_test_clean_count=len(source_rows),
            target=target, source=source, delta={k:target[k]-source[k] for k in AUDIT_FIELDS}))


def save_figures(out, preview, groups):
    fig = figure(figsize=(6, 10))
    axes = fig.subplots(4, 2)
    for col, robot in enumerate(ROBOTS):
        for row, key in enumerate((*TIERS, "clean + mask")):
            ax = axes[row, col]
            ax.imshow(preview[robot, key])
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(robot)
            if col == 0:
                ax.set_ylabel(key.capitalize())
    fig.savefig(out/"preview_heldout_2_robots.png", dpi=120)
    fig = figure(figsize=(10, 7))
    axes = fig.subplots(2, 2)
    for robot, marker in zip(ROBOTS, ("o", "^")):
        rows = groups[robot]
        for ax, field in zip(axes.flat[:3], ("m_j", "q_lcb", "D_j")):
            means = [np.mean([r[field] for r in rows if r["tier"] == tier]) for tier in TIERS]
            ax.plot(TIERS, means, marker=marker, label=robot)
            ax.set_ylabel(field)
        axes[1, 1].scatter([r["std_e"] for r in rows], [r["d_ood"] for r in rows], marker=marker, label=robot)
    axes[1, 1].set(xlabel="Ensemble standard deviation", ylabel="Excess support distance")
    axes[0, 0].legend()
    fig.savefig(out/"heldout_zeroshot_diagnostics_v3.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    out = Path(tempfile.mkdtemp(prefix="plusd-heldout-")) if args.smoke_test else DATA/"eval_heldout_v3"
    out.mkdir(exist_ok=True, parents=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    judge = FrozenVisualJudge(device)
    index = read_jsonl(INDEX)
    require(all(r["embodiment"] in DOGS for r in index), "Unexpected source index embodiment")
    from prepare_quadruped_dataset_v3 import sha256
    heldout_paths = [AMP/name for name in ("trot0.txt", "pace1.txt", "hopturn.txt")] + [LOCO]
    fingerprints = {str(p.relative_to(ROOT)):sha256(p) for p in heldout_paths}
    training_sources = {Path(r["source_path"]) for r in index if r.get("source_path")}
    require(not any(sha256(p) in fingerprints.values() for p in training_sources
                    if p.suffix.lower() in {".txt", ".npz"}), "Motion file reused across the holdout")
    scores = json.loads((MODELS/"training_metrics_v3.json").read_text())["ood"]["scores"]
    baseline = [scores[r["clip_id"]] for r in index if r["split"] == "test" and r["quality_tier"] == "clean"]
    require(bool(baseline), "Missing source-test clean scores")
    groups, probes, preview, masks, ids = {}, {}, {}, [], []
    for robot in ROBOTS:
        scene = HeldoutScene(robot, studio_falls=True)
        rows = groups[robot] = []
        try:
            probes[robot] = scene.fk_probe()
            if args.smoke_test:
                # Exercise both source schemas on A1 and the AMP IK path on ANYmal.
                plan = [("clean", "steady", 2 if robot == ROBOTS[0] else 0),
                        ("perturbed", "transitional", 0), ("collapse", "steady", 1)]
            else:
                plan = [(tier, reg, i) for tier in TIERS for reg in REGIMES for i in range(6)]
            for start in range(0, len(plan), 3):
                batch, video_batch, mask_batch = [], [], []
                for tier, reg, i in plan[start:start+3]:
                    frames, mask, row = make_clip(scene, tier, reg, i)
                    filename = Path(robot)/(row["clip_id"]+".mp4")
                    write_video(out/filename, frames)
                    with av.open(str(out/filename)) as container:
                        video = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
                    require(video.shape == (64, 256, 256, 3), "Unexpected decoded clip")
                    row["video"] = filename.as_posix()
                    batch.append(row)
                    video_batch.append(video[::2])
                    mask_batch.append(mask)
                    masks.append(mask)
                    ids.append(row["clip_id"])
                    if (robot, tier) not in preview:
                        preview[robot, tier] = video[32]
                        if tier == "clean":
                            alpha = .55*cv2.resize(mask[8].astype(np.float32), (256, 256))[:, :, None]
                            preview[robot, "clean + mask"] = ((1-alpha)*video[32]+alpha*[55, 220, 152]).astype("uint8")
                estimates = judge.score(video_batch, mask_batch, [r["regime"] for r in batch])
                rows.extend(dict(r, **s) for r, s in zip(batch, estimates))
        finally:
            scene.renderer.close()
        clean = [r for r in rows if r["tier"] == "clean"]
        print(f"{robot} clips={len(rows)} clean_min_up={min(r['min_trunk_up_z'] for r in clean):.4f} "
              f"peak_foot_m_FR_FL_RR_RL={np.max([r['peak_foot_clearance_m'] for r in clean], axis=0).tolist()}",
              flush=True)
    save_figures(out, preview, groups)
    np.savez_compressed(out/"heldout_masks_v3.npz", clip_ids=np.asarray(ids), masks=np.stack(masks))
    rows = sum(groups.values(), [])
    overall = summarize(rows, baseline)
    metrics = dict(smoke_test=args.smoke_test, device=device, members=len(judge.members),
        source_sha256=fingerprints, baseline="Source test clean clips from the frozen training run",
        pair_population="Within each robot; half credit for ties. Overall accuracy is pair-weighted.",
        robots={k:summarize(v, baseline) for k,v in groups.items()}, overall=overall,
        joint_probes=probes, clips=rows)
    (out/"heldout_zeroshot_metrics_v3.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(f"device={device} members=5 source_test_clean={len(baseline)} "
          f"m_j_pairs={overall['ranking']['m_j']['pairwise']['all']} output={out}", flush=True)


if __name__ == "__main__":
    main()
