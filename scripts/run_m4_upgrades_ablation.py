"""Ablation testing U1 (WideRand+Norm), U2 (Factorized ST), U3 (SoftMask), M4-v2, and InfoNCE general representation."""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from tqdm import tqdm

from render_100style_dualview import (
    PANEL_H,
    PANEL_W,
    VIDEO_H,
    VIDEO_W,
    _classify_bone_side,
    _project_points,
    compute_fk_subset,
    parse_bvh,
)


MODEL_DIR = Path(r"d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256")
ABLA_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\bg_ablation")
V1_CACHE = ABLA_DIR / "ablation_tokens.pt"
V2_CACHE = ABLA_DIR / "ablation_v2_tokens.pt"
OUT_JSON = ABLA_DIR / "m4_upgrades_results.json"

SEEDS = [42, 1337, 2026]
EPOCHS = 70
HALF_BS = 8
BATCH_VJEPA = 8


def _make_wide_bg_spec(mode: str, clip_seed: int) -> dict:
    """Create broad-spectrum training backgrounds spanning bright/mid/dark luminance & gridless floors (never bg_C_ood)."""
    rng = random.Random(clip_seed + (101 if mode == "bg_B_wide_1" else 202))
    if mode == "bg_B_wide_1":
        # Dark-olive, slate-indigo, concrete, warm-sand (testing gridless & dark/mid polarity while keeping distinct from bg_C_ood BGR=(62,50,42))
        palettes = [
            ((55, 78, 52), (90, 118, 86), (32, 46, 30), False),     # dark olive forest, gridless
            ((95, 72, 68), (132, 106, 100), (54, 40, 38), False),   # muted plum-slate, gridless
            ((118, 126, 134), (84, 92, 100), (70, 76, 82), True),   # medium concrete + rotated grid
            ((175, 212, 232), (125, 165, 190), (105, 132, 148), True),  # warm sand + grid
        ]
        bg_bgr, grid_bgr, sh_bgr, draw_grid = rng.choice(palettes)
        cam_dist_scale = rng.uniform(0.94, 1.06)
        cam_elev_delta = rng.uniform(-0.08, 0.08)
        limb_tint = rng.uniform(0.85, 1.15)
    elif mode == "bg_B_wide_2":
        palettes = [
            ((78, 82, 95), (112, 118, 135), (45, 48, 56), False),   # brownish-charcoal gridless
            ((210, 196, 178), (156, 142, 126), (128, 118, 106), False),  # overcast cream gridless
            ((155, 192, 165), (108, 148, 118), (88, 114, 94), True),     # bright sage + grid
            ((86, 102, 74), (125, 142, 110), (50, 62, 44), True),        # mossy dark-mid + grid
        ]
        bg_bgr, grid_bgr, sh_bgr, draw_grid = rng.choice(palettes)
        cam_dist_scale = rng.uniform(0.94, 1.06)
        cam_elev_delta = rng.uniform(-0.08, 0.08)
        limb_tint = rng.uniform(0.85, 1.15)
    else:
        raise ValueError(mode)

    return {
        "bg_bgr": bg_bgr,
        "draw_grid": draw_grid,
        "grid_step": rng.choice([0.65, 0.85, 1.15]),
        "grid_rot_rad": rng.uniform(-0.85, 0.85),
        "grid_bgr": grid_bgr,
        "shadow_bgr": sh_bgr,
        "draw_label": rng.choice([True, False]),
        "label_bgr": (220, 225, 232) if sum(bg_bgr) < 340 else (40, 48, 58),
        "seam_bgr": (20, 22, 26) if sum(bg_bgr) < 340 else (65, 72, 82),
        "cam_dist_scale": cam_dist_scale,
        "cam_elev_delta": cam_elev_delta,
        "limb_tint": limb_tint,
    }


def _scale_bgr(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(int(np.clip(c * factor, 0, 255)) for c in color)


def _render_panel_wide(
    pos_3d: np.ndarray,
    joints: List[dict],
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    ground_y: float,
    label: str,
    spec: dict,
) -> np.ndarray:
    """Render one [128, 256, 3] BGR panel for broad-spectrum background spec."""
    img = np.full((PANEL_H, PANEL_W, 3), spec["bg_bgr"], dtype=np.uint8)
    if spec["draw_grid"]:
        cx = round(look_at[0] * 2.0) * 0.5
        cz = round(look_at[2] * 2.0) * 0.5
        grid_r = 3.5
        ct, st = math.cos(spec["grid_rot_rad"]), math.sin(spec["grid_rot_rad"])
        offsets = np.arange(-grid_r, grid_r + 1e-6, spec["grid_step"])
        segs = []
        for o in offsets:
            for a, b in (([o, -grid_r], [o, grid_r]), ([-grid_r, o], [grid_r, o])):
                ax = cx + a[0] * ct - a[1] * st
                az = cz + a[0] * st + a[1] * ct
                bx = cx + b[0] * ct - b[1] * st
                bz = cz + b[0] * st + b[1] * ct
                segs.append(([ax, ground_y, az], [bx, ground_y, bz]))
        gpts = np.asarray(segs, dtype=np.float64).reshape(-1, 3)
        gu, gv, gz = _project_points(gpts, cam_pos, look_at, PANEL_W, PANEL_H)
        for idx in range(0, len(gpts), 2):
            if gz[idx] > 0.25 and gz[idx + 1] > 0.25:
                cv2.line(img, (int(round(gu[idx])), int(round(gv[idx]))), (int(round(gu[idx + 1])), int(round(gv[idx + 1]))), spec["grid_bgr"], 1, cv2.LINE_AA)

    shadow_pts = pos_3d.copy()
    shadow_pts[:, 1] = ground_y
    su, sv, sz = _project_points(shadow_pts, cam_pos, look_at, PANEL_W, PANEL_H)
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1 or sz[j_idx] <= 0.2 or sz[p] <= 0.2:
            continue
        cv2.line(img, (int(round(su[p])), int(round(sv[p]))), (int(round(su[j_idx])), int(round(sv[j_idx]))), spec["shadow_bgr"], 2, cv2.LINE_AA)

    ju, jv, jz = _project_points(pos_3d, cam_pos, look_at, PANEL_W, PANEL_H)
    tint = spec["limb_tint"]
    bones = []
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1:
            continue
        side = _classify_bone_side(j["name"])
        base_c = (235, 99, 37) if side == "left" else ((12, 88, 234) if side == "right" else (59, 41, 30))
        color = _scale_bgr(base_c, tint)
        bones.append((0.5 * (jz[j_idx] + jz[p]), p, j_idx, color, 3 if not j["is_end"] else 2))
    bones.sort(key=lambda x: x[0], reverse=True)
    for _, p, j_idx, color, th in bones:
        if jz[j_idx] > 0.2 and jz[p] > 0.2:
            cv2.line(img, (int(round(ju[p])), int(round(jv[p]))), (int(round(ju[j_idx])), int(round(jv[j_idx]))), color, th, cv2.LINE_AA)

    for j_idx, j in enumerate(joints):
        if jz[j_idx] <= 0.2:
            continue
        pt = (int(round(ju[j_idx])), int(round(jv[j_idx])))
        if j["name"] == "Head":
            cv2.circle(img, pt, 5, _scale_bgr((40, 30, 22), tint), -1, cv2.LINE_AA)
        elif not j["is_end"]:
            side = _classify_bone_side(j["name"])
            dot_c = _scale_bgr((245, 130, 60) if side == "left" else ((30, 120, 248) if side == "right" else (70, 55, 45)), tint)
            cv2.circle(img, pt, 2, dot_c, -1, cv2.LINE_AA)

    if spec["draw_label"]:
        cv2.putText(img, label, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, spec["label_bgr"], 1, cv2.LINE_AA)
    return img


def render_wide_bgs_for_clip(meta: dict, bvh_cache: dict) -> Dict[str, np.ndarray]:
    """Render bg_B_wide_1 and bg_B_wide_2 [16, 256, 256, 3] RGB clips."""
    bvh_path = meta["source_bvh_path"]
    if bvh_path not in bvh_cache:
        bvh_cache[bvh_path] = parse_bvh(Path(bvh_path))
    joints, motion, _ = bvh_cache[bvh_path]
    positions, root_rots = compute_fk_subset(joints, motion, np.asarray(meta["source_bvh_sampled_frames"], dtype=int))
    ground_y = float(np.percentile(positions[:, :, 1], 1.0))

    fwd_raw = root_rots[:, :, 2].copy()
    fwd_raw[:, 1] = 0.0
    norms = np.linalg.norm(fwd_raw, axis=1, keepdims=True)
    fwd_raw = np.where(norms > 1e-6, fwd_raw / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0]))
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
    padded = np.pad(fwd_raw, ((2, 2), (0, 0)), mode="edge")
    fwd_smooth = sum(w * padded[k : k + len(fwd_raw)] for k, w in enumerate(kernel))
    fwd_smooth /= np.maximum(np.linalg.norm(fwd_smooth, axis=1, keepdims=True), 1e-6)

    mean_fwd = fwd_smooth.mean(axis=0)
    mean_fwd[1] = 0.0
    mean_fwd = np.array([0.0, 0.0, 1.0]) if np.linalg.norm(mean_fwd) < 1e-5 else mean_fwd / np.linalg.norm(mean_fwd)
    mean_lat = np.array([mean_fwd[2], 0.0, -mean_fwd[0]], dtype=np.float64)
    rear_dir = (-0.75 * mean_fwd + 0.66 * mean_lat)
    rear_dir /= np.linalg.norm(rear_dir)

    clip_seed = abs(hash(meta["clip_id"])) % (2 ** 31)
    specs = {m: _make_wide_bg_spec(m, clip_seed) for m in ("bg_B_wide_1", "bg_B_wide_2")}
    out = {m: np.zeros((16, VIDEO_H, VIDEO_W, 3), dtype=np.uint8) for m in specs}

    for t in range(16):
        hip_xz = np.array([positions[t, 0, 0], ground_y + 0.90, positions[t, 0, 2]], dtype=np.float64)
        f = fwd_smooth[t]
        side_right = np.array([f[2], 0.0, -f[0]], dtype=np.float64)
        for m, sp in specs.items():
            ds = sp["cam_dist_scale"]
            de = sp["cam_elev_delta"]
            cam_side = hip_xz + side_right * (2.95 * ds) + np.array([0.0, 0.35 + de, 0.0])
            cam_rear = hip_xz + rear_dir * (3.05 * ds) + np.array([0.0, 0.65 + de, 0.0])
            top = _render_panel_wide(positions[t], joints, cam_side, hip_xz, ground_y, "SIDE (ALIGNED)", sp)
            bot = _render_panel_wide(positions[t], joints, cam_rear, hip_xz, ground_y, "REAR-45", sp)
            canvas = np.vstack([top, bot])
            canvas[PANEL_H - 1 : PANEL_H + 1, :, :] = sp["seam_bgr"]
            out[m][t] = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return out


def compute_soft_and_noisy_masks(hard_masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Gaussian-smoothed soft masks, noisy segmented hard masks, and soft noisy masks."""
    n, t_dim, h_dim, w_dim = hard_masks.shape
    hm_np = hard_masks.numpy().astype(np.float32)
    soft_np = np.zeros_like(hm_np)
    noisy_hard_np = np.zeros_like(hm_np, dtype=bool)
    soft_noisy_np = np.zeros_like(hm_np)

    rng = np.random.default_rng(777)
    for i in range(n):
        dx = int(rng.choice([-1, 1]))
        dy = int(rng.choice([-1, 0, 1]))
        for t in range(t_dim):
            s = cv2.GaussianBlur(hm_np[i, t], (3, 3), sigmaX=0.85)
            soft_np[i, t] = np.clip(np.maximum(hm_np[i, t], s), 0.0, 1.0)

            shifted = np.roll(hm_np[i, t] > 0.5, shift=(dy, dx), axis=(0, 1))
            if dx == 1:
                shifted[:, 0] = False
            else:
                shifted[:, -1] = False
            if dy == 1:
                shifted[0, :] = False
            elif dy == -1:
                shifted[-1, :] = False
            keep = rng.random((h_dim, w_dim)) > 0.30  # drop 30% of FG patches
            nh = shifted & keep
            if not nh.any():
                nh = hm_np[i, t] > 0.5
            noisy_hard_np[i, t] = nh
            sn = cv2.GaussianBlur(nh.astype(np.float32), (3, 3), sigmaX=1.0)
            soft_noisy_np[i, t] = np.clip(np.maximum(nh.astype(np.float32), sn), 0.02, 1.0)

    return torch.from_numpy(soft_np), torch.from_numpy(noisy_hard_np), torch.from_numpy(soft_noisy_np)


def load_or_build_v2_cache() -> dict:
    """Reuse ablation_tokens.pt and add broad-spectrum bg_B_wide_1 & bg_B_wide_2 + soft/noisy masks."""
    if V2_CACHE.exists():
        print("Loaded existing V2 cache:", V2_CACHE, flush=True)
        return torch.load(V2_CACHE, map_location="cpu", weights_only=False)

    base = torch.load(V1_CACHE, map_location="cpu", weights_only=False)
    clips = base["clips"]
    tokens = dict(base["tokens"])
    hard_masks = base["masks"]

    assert torch.cuda.is_available(), "CUDA required for V-JEPA 2 wide-BG extraction"
    from transformers import AutoModel, AutoVideoProcessor

    processor = AutoVideoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    try:
        model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa")
    model = model.to("cuda").eval()

    bvh_cache: dict = {}
    rendered_wide = {"bg_B_wide_1": [], "bg_B_wide_2": []}
    for c in tqdm(clips, desc="Rendering wide BGs"):
        res = render_wide_bgs_for_clip(c, bvh_cache)
        for m in rendered_wide:
            rendered_wide[m].append(res[m])

    for m, v_list in rendered_wide.items():
        chunks = []
        for s in tqdm(range(0, len(v_list), BATCH_VJEPA), desc=f"V-JEPA 2 {m}"):
            batch = v_list[s : s + BATCH_VJEPA]
            inputs = processor(batch, return_tensors="pt")
            inputs_cuda = {
                k: (v.to(device="cuda", dtype=torch.float16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                hidden = model(**inputs_cuda).last_hidden_state
            if hidden.shape[1] == 2049:
                hidden = hidden[:, 1:, :]
            chunks.append(hidden.view(len(batch), 8, 16, 16, 1024).to(torch.float16).cpu())
        tokens[m] = torch.cat(chunks, dim=0)

    del model, processor, rendered_wide
    torch.cuda.empty_cache()

    soft_masks, noisy_hard, soft_noisy = compute_soft_and_noisy_masks(hard_masks)
    payload = {
        "clips": clips,
        "tokens": tokens,
        "hard_masks": hard_masks,
        "soft_masks": soft_masks,
        "noisy_hard_masks": noisy_hard,
        "soft_noisy_masks": soft_noisy,
    }
    torch.save(payload, V2_CACHE)
    print("Saved V2 cache to:", V2_CACHE, flush=True)
    return payload


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


class UpgradedCrossAttnProbe(nn.Module):
    """Unified parameterized Cross-Attention probe covering V0..V5."""

    def __init__(
        self,
        factorized_st: bool,
        soft_mask: bool,
        sphere_spec_norm: bool,
        in_dim: int = 1024,
        d: int = 128,
        n_queries: int = 4,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.factorized_st = factorized_st
        self.soft_mask = soft_mask
        self.sphere_spec_norm = sphere_spec_norm
        self.d = d
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = d // n_heads

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_lin = _maybe_sn(nn.Linear(in_dim, d), sphere_spec_norm)
        self.in_drop = nn.Dropout(0.25)

        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.k_proj = _maybe_sn(nn.Linear(d, d), sphere_spec_norm)
        self.v_proj = _maybe_sn(nn.Linear(d, d), sphere_spec_norm)

        if soft_mask:
            self.log_gamma = nn.Parameter(torch.tensor(math.log(2.5)))

        if factorized_st:
            self.sp_merge = _maybe_sn(nn.Linear(n_queries * d, d), sphere_spec_norm)
            self.t_pos = nn.Parameter(torch.randn(1, 8, d) * 0.02)
            # Concatenate [u_t, delta_u_t] -> 2*d -> depthwise/pointwise temporal evolution
            self.t_conv = nn.Sequential(
                _maybe_sn(nn.Conv1d(2 * d, d, kernel_size=3, padding=1), sphere_spec_norm),
                nn.GELU(),
                _maybe_sn(nn.Conv1d(d, d, kernel_size=3, padding=1), sphere_spec_norm),
                nn.GELU(),
            )
            self.t_attn = _maybe_sn(nn.Linear(d, 1), sphere_spec_norm)
            self.out_proj = nn.Identity()
        else:
            self.out_proj = nn.Sequential(
                nn.LayerNorm(n_queries * d),
                _maybe_sn(nn.Linear(n_queries * d, d), sphere_spec_norm),
                nn.GELU(),
            )

        self.head = _maybe_sn(nn.Linear(d, 1), sphere_spec_norm)

    def _attend(self, z_seq: torch.Tensor, mask_seq: torch.Tensor) -> torch.Tensor:
        """Apply multi-head cross-attention across [N, S, d] tokens with [N, S] hard/soft mask."""
        n, s, _ = z_seq.shape
        k = self.k_proj(z_seq).view(n, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z_seq).view(n, s, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.queries.unsqueeze(0).expand(n, -1, -1).view(n, self.n_queries, self.n_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if self.soft_mask:
            bias = torch.exp(self.log_gamma).clamp(max=20.0) * torch.log(mask_seq.float().clamp(min=1e-3, max=1.0))
            logits = logits + bias[:, None, None, :]
        else:
            m_bool = mask_seq.bool()
            valid = m_bool.any(dim=1, keepdim=True)
            m_safe = torch.where(valid, m_bool, torch.ones_like(m_bool))
            logits = logits.masked_fill(~m_safe[:, None, None, :], -1e4)

        attn = torch.softmax(logits, dim=-1)
        return torch.matmul(attn, v).transpose(1, 2).reshape(n, self.n_queries * self.d)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = tokens.shape[0]
        x = tokens.float().reshape(b, 8, 256, 1024)
        z = self.in_drop(self.in_lin(self.in_norm(x)))  # [B, 8, 256, d]

        if self.factorized_st:
            # Per-frame spatial cross-attention
            u_flat = self._attend(z.reshape(b * 8, 256, self.d), mask.reshape(b * 8, 256))
            u = F.gelu(self.sp_merge(u_flat)).view(b, 8, self.d) + self.t_pos  # [B, 8, d]
            du = torch.zeros_like(u)
            du[:, 1:] = u[:, 1:] - u[:, :-1]
            seq_in = torch.cat([u, du], dim=-1).transpose(1, 2)  # [B, 2*d, 8]
            t_feat = self.t_conv(seq_in).transpose(1, 2) + u     # residual [B, 8, d]
            t_w = torch.softmax(self.t_attn(t_feat), dim=1)      # [B, 8, 1]
            h = (t_feat * t_w).sum(dim=1)                        # [B, d]
        else:
            ctx = self._attend(z.reshape(b, 2048, self.d), mask.reshape(b, 2048))
            h = self.out_proj(ctx)

        if self.sphere_spec_norm:
            h = F.normalize(h, dim=-1)
        r = self.head(h).squeeze(-1)
        return r, h


VARIANT_SPECS = {
    "V0_M4_Base": {"factorized_st": False, "soft_mask": False, "sphere_spec_norm": False, "wide_bg": False, "infonce": False},
    "V1_U1_WideRand_Norm": {"factorized_st": False, "soft_mask": False, "sphere_spec_norm": True, "wide_bg": True, "infonce": False},
    "V2_U2_Factorized_ST": {"factorized_st": True, "soft_mask": False, "sphere_spec_norm": False, "wide_bg": False, "infonce": False},
    "V3_U3_SoftMask": {"factorized_st": False, "soft_mask": True, "sphere_spec_norm": False, "wide_bg": False, "infonce": False},
    "V4_M4v2_Combined": {"factorized_st": True, "soft_mask": True, "sphere_spec_norm": True, "wide_bg": True, "infonce": False},
    "V5_M4v2_GeneralRep_InfoNCE": {"factorized_st": True, "soft_mask": True, "sphere_spec_norm": True, "wide_bg": True, "infonce": True},
}


def pairwise_acc(p: torch.Tensor, n: torch.Tensor) -> float:
    return float(((p[:, None] - n[None, :]) > 0).float().mean().item())


def eval_general_rep(
    model: nn.Module,
    clips: List[dict],
    train_idx: List[int],
    test_idx: List[int],
    tokens_gpu: Dict[str, torch.Tensor],
    mask_gpu: torch.Tensor,
) -> dict:
    """Evaluate 128-d representation h on cross-BG retrieval, SNR, effective rank, time-reversal, & unseen task."""
    device = torch.device("cuda")
    model.eval()

    def get_h(mode: str, idxs: List[int], reverse_time: bool = False) -> np.ndarray:
        outs = []
        with torch.inference_mode():
            for s in range(0, len(idxs), 16):
                sub = idxs[s : s + 16]
                xt = tokens_gpu[mode][sub]
                mt = mask_gpu[sub]
                if reverse_time:
                    xt = xt.flip(dims=[1])
                    mt = mt.flip(dims=[1])
                _, h = model(xt, mt)
                h = F.normalize(h, dim=-1)
                outs.append(h.cpu().numpy())
        return np.concatenate(outs, axis=0)

    h_tr_A = get_h("bg_A", train_idx)
    h_te_A = get_h("bg_A", test_idx)
    h_te_B = get_h("bg_B", test_idx)
    h_te_C = get_h("bg_C_ood", test_idx)
    h_te_A_rev = get_h("bg_A", test_idx, reverse_time=True)

    # 1. Cross-BG retrieval A -> C_ood (out of 32 test clips)
    sim_ac = h_te_A @ h_te_C.T
    top1_ret = float((np.argmax(sim_ac, axis=1) == np.arange(len(test_idx))).mean())

    # 2. Motion-to-BG SNR on test clips across (A, B, C_ood)
    stacked = np.stack([h_te_A, h_te_B, h_te_C], axis=1)  # [32, 3, d]
    intra_var = float(np.mean(np.sum((stacked - stacked.mean(axis=1, keepdims=True)) ** 2, axis=-1)))
    inter_var = float(np.mean(np.sum((stacked.mean(axis=1) - stacked.mean(axis=(0, 1))) ** 2, axis=-1)))
    snr = inter_var / max(intra_var, 1e-8)

    # 3. Effective Rank (Participation Ratio of covariance eigenvalues)
    h_c = h_te_A - h_te_A.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(h_c, full_matrices=False)
    eigs = (svals ** 2) + 1e-12
    eff_rank = float((eigs.sum() ** 2) / (eigs ** 2).sum())

    # 4. Time-reversal sensitivity (1 - cos(h(t), h(rev(t))))
    trev_delta = float(np.mean(1.0 - np.sum(h_te_A * h_te_A_rev, axis=-1)))

    # 5. Unseen downstream task: 4-class direction bucket prediction (train@bg_A -> zero-shot test@bg_C_ood)
    def mv_bucket(mv: str) -> int:
        if mv in ("FW", "FR"):
            return 0
        if mv in ("BW", "BR"):
            return 1
        if mv in ("SW", "SR"):
            return 2
        return 3  # TR1, TR2, TR3, ID

    y_tr = np.array([mv_bucket(clips[i]["movement_code"]) for i in train_idx])
    y_te = np.array([mv_bucket(clips[i]["movement_code"]) for i in test_idx])
    # Closed-form Ridge one-vs-all linear probe (alpha=1.0) on normalized h
    y_oh = np.eye(4, dtype=np.float32)[y_tr]
    w_ridge = np.linalg.solve(h_tr_A.T @ h_tr_A + 1.0 * np.eye(h_tr_A.shape[1], dtype=np.float32), h_tr_A.T @ y_oh)
    pred_te = np.argmax(h_te_C @ w_ridge, axis=1)
    lin_acc_ood = float((pred_te == y_te).mean())

    return {
        "h_top1_ret_A_to_C_ood": top1_ret,
        "h_motion_to_bg_snr": snr,
        "h_effective_rank": eff_rank,
        "h_time_reversal_delta": trev_delta,
        "h_linear_probe_mv_ood": lin_acc_ood,
    }


def run_variant_seed(
    vname: str,
    seed: int,
    regime: str,
    clips: List[dict],
    train_idx: List[int],
    test_idx: List[int],
    labels: torch.Tensor,
    tokens_gpu: Dict[str, torch.Tensor],
    hard_masks_gpu: torch.Tensor,
    soft_masks_gpu: torch.Tensor,
    noisy_hard_gpu: torch.Tensor,
    soft_noisy_gpu: torch.Tensor,
) -> dict:
    """Train one variant/seed/regime and return both preference metrics and general-rep metrics."""
    spec = VARIANT_SPECS[vname]
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda")

    model = UpgradedCrossAttnProbe(
        factorized_st=spec["factorized_st"],
        soft_mask=spec["soft_mask"],
        sphere_spec_norm=spec["sphere_spec_norm"],
    ).to(device)

    train_masks = soft_masks_gpu if spec["soft_mask"] else hard_masks_gpu
    eval_clean_masks = soft_masks_gpu if spec["soft_mask"] else hard_masks_gpu
    eval_noisy_masks = soft_noisy_gpu if spec["soft_mask"] else noisy_hard_gpu

    tr_pos = [i for i in train_idx if labels[i].item() == 1]
    tr_neg = [i for i in train_idx if labels[i].item() == 0]
    te_pos = [i for i in test_idx if labels[i].item() == 1]
    te_neg = [i for i in test_idx if labels[i].item() == 0]

    if regime == "R1_clean_same_bg":
        tr_bg = {i: "bg_A" for i in train_idx}
    elif regime == "R2_spurious_bg_shortcut":
        p_sh, n_sh = tr_pos[:], tr_neg[:]
        rng.shuffle(p_sh)
        rng.shuffle(n_sh)
        nb = int(round(0.85 * len(p_sh)))
        tr_bg = {}
        for k, idx in enumerate(p_sh):
            tr_bg[idx] = "bg_A" if k < nb else "bg_B"
        for k, idx in enumerate(n_sh):
            tr_bg[idx] = "bg_B" if k < nb else "bg_A"
    else:
        raise ValueError(regime)

    x_tr_pref = torch.stack([tokens_gpu[tr_bg[i]][i] for i in train_idx], dim=0)
    m_tr = train_masks[train_idx]
    pos_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 1]
    neg_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 0]

    wide_pool = ["bg_A", "bg_B", "bg_B_wide_1", "bg_B_wide_2"] if spec["wide_bg"] else ["bg_A", "bg_B"]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    model.train()
    for ep in range(EPOCHS):
        rng.shuffle(pos_loc)
        rng.shuffle(neg_loc)
        for bs in range(0, len(pos_loc), HALF_BS):
            pb = pos_loc[bs : bs + HALF_BS]
            nb = neg_loc[bs : bs + HALF_BS]
            sel = pb + nb
            g_sel = [train_idx[k] for k in sel]

            opt.zero_grad(set_to_none=True)
            r_pref, _ = model(x_tr_pref[sel], m_tr[sel])
            diffs = r_pref[: len(pb), None] - r_pref[None, len(pb) :]
            loss = F.softplus(-diffs).mean()

            # Sample 2 distinct background domains per mini-batch
            if len(wide_pool) == 2:
                m1, m2 = "bg_A", "bg_B"
            else:
                m1, m2 = rng.sample(wide_pool, 2)

            r1, h1 = model(tokens_gpu[m1][g_sel], train_masks[g_sel])
            r2, h2 = model(tokens_gpu[m2][g_sel], train_masks[g_sel])

            if spec["sphere_spec_norm"]:
                loss_inv = F.mse_loss(h1, h2) + 0.5 * F.mse_loss(r1, r2) + 0.05 * (r1.mean() ** 2 + r2.mean() ** 2)
            else:
                loss_inv = F.mse_loss(h1, h2) + F.mse_loss(r1, r2)
            loss = loss + 1.0 * loss_inv

            if spec["infonce"]:
                z1 = F.normalize(h1, dim=-1)
                z2 = F.normalize(h2, dim=-1)
                logits = (z1 @ z2.T) / 0.15
                tgt = torch.arange(len(sel), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
                loss = loss + 0.35 * loss_nce

            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        def eval_scores(mode_name: str, idxs: List[int], mask_src: torch.Tensor) -> torch.Tensor:
            outs = []
            for s in range(0, len(idxs), 16):
                sub = idxs[s : s + 16]
                r_out, _ = model(tokens_gpu[mode_name][sub], mask_src[sub])
                outs.append(r_out)
            return torch.cat(outs, dim=0)

        r_pos_A = eval_scores("bg_A", te_pos, eval_clean_masks)
        r_neg_A = eval_scores("bg_A", te_neg, eval_clean_masks)
        r_pos_B = eval_scores("bg_B", te_pos, eval_clean_masks)
        r_neg_B = eval_scores("bg_B", te_neg, eval_clean_masks)
        r_pos_C = eval_scores("bg_C_ood", te_pos, eval_clean_masks)
        r_neg_C = eval_scores("bg_C_ood", te_neg, eval_clean_masks)
        r_pos_Cn = eval_scores("bg_C_ood", te_pos, eval_noisy_masks)
        r_neg_Cn = eval_scores("bg_C_ood", te_neg, eval_noisy_masks)

        r_all_A = eval_scores("bg_A", test_idx, eval_clean_masks)
        r_all_C = eval_scores("bg_C_ood", test_idx, eval_clean_masks)
        drift_norm = float((r_all_A - r_all_C).abs().mean().item()) / float(r_all_A.std().clamp(min=1e-6).item())
        corr_ac = float(np.corrcoef(r_all_A.cpu().numpy(), r_all_C.cpu().numpy())[0, 1])

    out = {
        "acc_bgA_vs_bgA": pairwise_acc(r_pos_A, r_neg_A),
        "acc_bgC_ood": pairwise_acc(r_pos_C, r_neg_C),
        "acc_swapped_B_vs_A": pairwise_acc(r_pos_B, r_neg_A),
        "acc_noisy_mask_ood": pairwise_acc(r_pos_Cn, r_neg_Cn),
        "norm_score_drift_A_C": drift_norm,
        "score_corr_A_C": corr_ac,
    }

    if regime == "R1_clean_same_bg":
        gen_metrics = eval_general_rep(model, clips, train_idx, test_idx, tokens_gpu, eval_clean_masks)
        out.update(gen_metrics)
    return out


def eval_raw_baseline_reps(clips: List[dict], train_idx: List[int], test_idx: List[int], tokens_gpu: Dict[str, torch.Tensor], hard_masks_gpu: torch.Tensor) -> dict:
    """Measure Suite B metrics on raw unlearned V-JEPA 2 GlobalMean and FGMaskedMean."""
    out = {}
    for name, masked in [("Raw_GlobalMean_1024", False), ("Raw_FGMaskedMean_1024", True)]:
        def get_raw(mode: str, idxs: List[int], rev: bool = False) -> np.ndarray:
            x = tokens_gpu[mode][idxs].float()
            m = hard_masks_gpu[idxs].float()
            if rev:
                x = x.flip(dims=[1])
                m = m.flip(dims=[1])
            if masked:
                vec = (x * m.unsqueeze(-1)).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp(min=1.0).unsqueeze(-1)
            else:
                vec = x.mean(dim=(1, 2, 3))
            vec = F.normalize(vec, dim=-1)
            return vec.cpu().numpy()

        h_tr_A = get_raw("bg_A", train_idx)
        h_te_A = get_raw("bg_A", test_idx)
        h_te_B = get_raw("bg_B", test_idx)
        h_te_C = get_raw("bg_C_ood", test_idx)
        h_te_rev = get_raw("bg_A", test_idx, rev=True)

        sim_ac = h_te_A @ h_te_C.T
        top1 = float((np.argmax(sim_ac, axis=1) == np.arange(len(test_idx))).mean())
        st = np.stack([h_te_A, h_te_B, h_te_C], axis=1)
        snr = float(np.mean(np.sum((st.mean(1) - st.mean((0, 1))) ** 2, -1))) / max(float(np.mean(np.sum((st - st.mean(1, keepdims=True)) ** 2, -1))), 1e-8)
        _, sv, _ = np.linalg.svd(h_te_A - h_te_A.mean(0, keepdims=True), full_matrices=False)
        eigs = sv ** 2 + 1e-12
        erank = float((eigs.sum() ** 2) / (eigs ** 2).sum())
        trev = float(np.mean(1.0 - np.sum(h_te_A * h_te_rev, axis=-1)))

        def mv_bucket(mv: str) -> int:
            return 0 if mv in ("FW", "FR") else (1 if mv in ("BW", "BR") else (2 if mv in ("SW", "SR") else 3))

        y_tr = np.array([mv_bucket(clips[i]["movement_code"]) for i in train_idx])
        y_te = np.array([mv_bucket(clips[i]["movement_code"]) for i in test_idx])
        y_oh = np.eye(4, dtype=np.float32)[y_tr]
        w_r = np.linalg.solve(h_tr_A.T @ h_tr_A + 1.0 * np.eye(1024, dtype=np.float32), h_tr_A.T @ y_oh)
        lacc = float((np.argmax(h_te_C @ w_r, axis=1) == y_te).mean())

        out[name] = {
            "h_top1_ret_A_to_C_ood": round(top1, 4),
            "h_motion_to_bg_snr": round(snr, 3),
            "h_effective_rank": round(erank, 2),
            "h_time_reversal_delta": round(trev, 5),
            "h_linear_probe_mv_ood": round(lacc, 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    cache = load_or_build_v2_cache()
    clips = cache["clips"]
    train_idx = [i for i, c in enumerate(clips) if c["split"] == "train"]
    test_idx = [i for i, c in enumerate(clips) if c["split"] == "test"]
    labels = torch.tensor([c["pref_label"] for c in clips], dtype=torch.long)

    device = torch.device("cuda")
    tokens_gpu = {k: v.to(device) for k, v in cache["tokens"].items()}
    hard_gpu = cache["hard_masks"].to(device)
    soft_gpu = cache["soft_masks"].to(device)
    noisy_hard_gpu = cache["noisy_hard_masks"].to(device)
    soft_noisy_gpu = cache["soft_noisy_masks"].to(device)

    raw_rep_res = eval_raw_baseline_reps(clips, train_idx, test_idx, tokens_gpu, hard_gpu)
    print("\n=== Raw V-JEPA 2 Baseline General Representation ===", flush=True)
    print(json.dumps(raw_rep_res, indent=2), flush=True)

    results = {"raw_baselines": raw_rep_res, "regimes": {}}
    for regime in ("R1_clean_same_bg", "R2_spurious_bg_shortcut"):
        results["regimes"][regime] = {}
        for vname in VARIANT_SPECS:
            tv = time.time()
            seed_outs = [
                run_variant_seed(vname, s, regime, clips, train_idx, test_idx, labels, tokens_gpu, hard_gpu, soft_gpu, noisy_hard_gpu, soft_noisy_gpu)
                for s in SEEDS
            ]
            agg = {}
            for k in seed_outs[0].keys():
                vals = [x[k] for x in seed_outs]
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            results["regimes"][regime][vname] = agg
            print(
                f"[{regime}] {vname:27s} | OOD={agg['acc_bgC_ood']['mean']:.4f} "
                f"Swap={agg['acc_swapped_B_vs_A']['mean']:.4f} "
                f"NoisyMask={agg['acc_noisy_mask_ood']['mean']:.4f} "
                f"Drift={agg['norm_score_drift_A_C']['mean']:.4f} ({time.time()-tv:.1f}s)",
                flush=True,
            )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAll done in {results['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
