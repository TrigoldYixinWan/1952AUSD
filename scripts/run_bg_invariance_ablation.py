"""Controlled ablation verifying Masked Cross-Attention + Background Randomization Invariance."""

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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


HUM_MANIFEST = Path(r"d:\CursorRepos\PLUSD\data\manifests\humanoid_rendered_clips.jsonl")
MODEL_DIR = Path(r"d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256")
OUT_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\bg_ablation")

SEEDS = [42, 1337, 2026]
EPOCHS = 80
BATCH_SIZE_VJEPA = 8


def _round_robin_by_take(rows: List[dict], target_n: int, seed: int) -> List[dict]:
    """Select target_n clips maximizing diversity across distinct source_takes & regimes."""
    rng = random.Random(seed)
    by_take: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_take[r["source_take"]].append(r)
    takes = sorted(by_take.keys())
    # Put transitional takes first in shuffle buckets so both regimes are well represented
    trans_takes = [t for t in takes if any(x["regime"] == "transitional" for x in by_take[t])]
    steady_takes = [t for t in takes if t not in trans_takes]
    rng.shuffle(trans_takes)
    rng.shuffle(steady_takes)
    ordered_takes = trans_takes + steady_takes
    for t in ordered_takes:
        by_take[t].sort(key=lambda x: x["clip_id"])

    chosen: List[dict] = []
    round_idx = 0
    while len(chosen) < target_n:
        added = False
        for t in ordered_takes:
            if round_idx < len(by_take[t]):
                chosen.append(by_take[t][round_idx])
                added = True
                if len(chosen) >= target_n:
                    break
        if not added:
            break
        round_idx += 1
    return chosen


def sample_train_test_clips() -> Tuple[List[dict], List[dict]]:
    """Sample 64 train + 32 test clips with zero source_take overlap & strict anti-leakage."""
    rows = [json.loads(l) for l in HUM_MANIFEST.open("r", encoding="utf-8")]
    for r in rows:
        assert r.get("included_in_usd_pool") is True
        assert "g1" not in r.get("embodiment", "").lower()
        assert r.get("split") != "held_out_target_eval_only"

    train_pool = [r for r in rows if r["split"] == "train"]
    test_pool = [r for r in rows if r["split"] == "test"]

    tr_smooth = _round_robin_by_take([r for r in train_pool if r["style_group"] == "smooth_low_impact"], 16, seed=11)
    tr_agile = _round_robin_by_take([r for r in train_pool if r["style_group"] == "agile_energetic"], 16, seed=12)
    tr_sub = _round_robin_by_take([r for r in train_pool if r["style_group"] == "suboptimal_or_asymmetric"], 32, seed=13)

    te_smooth = _round_robin_by_take([r for r in test_pool if r["style_group"] == "smooth_low_impact"], 8, seed=21)
    te_agile = _round_robin_by_take([r for r in test_pool if r["style_group"] == "agile_energetic"], 8, seed=22)
    te_sub = _round_robin_by_take([r for r in test_pool if r["style_group"] == "suboptimal_or_asymmetric"], 16, seed=23)

    for r in tr_smooth + tr_agile + te_smooth + te_agile:
        r["pref_label"] = 1
    for r in tr_sub + te_sub:
        r["pref_label"] = 0

    train_clips = tr_smooth + tr_agile + tr_sub
    test_clips = te_smooth + te_agile + te_sub
    assert len(train_clips) == 64 and len(test_clips) == 32

    tr_takes = {r["source_take"] for r in train_clips}
    te_takes = {r["source_take"] for r in test_clips}
    assert len(tr_takes & te_takes) == 0, "Train/test source_take overlap!"
    return train_clips, test_clips


def _render_panel_with_mask(
    pos_3d: np.ndarray,
    joints: List[dict],
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    ground_y: float,
    label: str,
    bg_spec: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render one [128, 256, 3] BGR panel under bg_spec and exact [128, 256] uint8 mask."""
    img = np.full((PANEL_H, PANEL_W, 3), bg_spec["bg_bgr"], dtype=np.uint8)
    mask = np.zeros((PANEL_H, PANEL_W), dtype=np.uint8)

    if bg_spec["draw_grid"]:
        cx = round(look_at[0] * 2.0) * 0.5
        cz = round(look_at[2] * 2.0) * 0.5
        grid_r = 3.5
        step = bg_spec["grid_step"]
        theta = bg_spec["grid_rot_rad"]
        ct, st = math.cos(theta), math.sin(theta)
        offsets = np.arange(-grid_r, grid_r + 1e-6, step)
        segs = []
        for o in offsets:
            p1 = [o, -grid_r]
            p2 = [o, grid_r]
            q1 = [-grid_r, o]
            q2 = [grid_r, o]
            for a, b in ((p1, p2), (q1, q2)):
                ax = cx + a[0] * ct - a[1] * st
                az = cz + a[0] * st + a[1] * ct
                bx = cx + b[0] * ct - b[1] * st
                bz = cz + b[0] * st + b[1] * ct
                segs.append(([ax, ground_y, az], [bx, ground_y, bz]))
        grid_pts = np.asarray(segs, dtype=np.float64).reshape(-1, 3)
        gu, gv, gz = _project_points(grid_pts, cam_pos, look_at, PANEL_W, PANEL_H)
        for idx in range(0, len(grid_pts), 2):
            if gz[idx] > 0.25 and gz[idx + 1] > 0.25:
                cv2.line(
                    img,
                    (int(round(gu[idx])), int(round(gv[idx]))),
                    (int(round(gu[idx + 1])), int(round(gv[idx + 1]))),
                    bg_spec["grid_bgr"],
                    1,
                    cv2.LINE_AA,
                )

    # Project shadows (drawn on RGB, plus foot/toe contact shadow included in mask)
    shadow_pts = pos_3d.copy()
    shadow_pts[:, 1] = ground_y
    su, sv, sz = _project_points(shadow_pts, cam_pos, look_at, PANEL_W, PANEL_H)
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1 or sz[j_idx] <= 0.2 or sz[p] <= 0.2:
            continue
        p1 = (int(round(su[p])), int(round(sv[p])))
        p2 = (int(round(su[j_idx])), int(round(sv[j_idx])))
        cv2.line(img, p1, p2, bg_spec["shadow_bgr"], 2, cv2.LINE_AA)
        if "Ankle" in j["name"] or "Toe" in j["name"]:
            cv2.line(mask, p1, p2, 255, 3)

    # Project 3D skeleton
    ju, jv, jz = _project_points(pos_3d, cam_pos, look_at, PANEL_W, PANEL_H)
    bones = []
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1:
            continue
        side = _classify_bone_side(j["name"])
        if side == "left":
            color = (235, 99, 37)
        elif side == "right":
            color = (12, 88, 234)
        else:
            color = (59, 41, 30)
        thickness = 3 if not j["is_end"] else 2
        depth = 0.5 * (jz[j_idx] + jz[p])
        bones.append((depth, p, j_idx, color, thickness))
    bones.sort(key=lambda x: x[0], reverse=True)

    for _, p, j_idx, color, thickness in bones:
        if jz[j_idx] > 0.2 and jz[p] > 0.2:
            pt1 = (int(round(ju[p])), int(round(jv[p])))
            pt2 = (int(round(ju[j_idx])), int(round(jv[j_idx])))
            cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
            cv2.line(mask, pt1, pt2, 255, thickness + 2)

    for j_idx, j in enumerate(joints):
        if jz[j_idx] <= 0.2:
            continue
        pt = (int(round(ju[j_idx])), int(round(jv[j_idx])))
        if j["name"] == "Head":
            cv2.circle(img, pt, 5, (40, 30, 22), -1, cv2.LINE_AA)
            cv2.circle(mask, pt, 6, 255, -1)
        elif not j["is_end"]:
            side = _classify_bone_side(j["name"])
            dot_c = (245, 130, 60) if side == "left" else ((30, 120, 248) if side == "right" else (70, 55, 45))
            cv2.circle(img, pt, 2, dot_c, -1, cv2.LINE_AA)
            cv2.circle(mask, pt, 3, 255, -1)

    if bg_spec["draw_label"]:
        cv2.putText(img, label, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, bg_spec["label_bgr"], 1, cv2.LINE_AA)

    kernel = np.ones((11, 11), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return img, mask


def _make_bg_spec(bg_mode: str, clip_seed: int) -> dict:
    if bg_mode == "bg_A":
        return {
            "bg_bgr": (222, 226, 232),
            "draw_grid": True,
            "grid_step": 0.5,
            "grid_rot_rad": 0.0,
            "grid_bgr": (186, 194, 206),
            "shadow_bgr": (152, 160, 173),
            "draw_label": True,
            "label_bgr": (55, 65, 81),
            "seam_bgr": (40, 45, 55),
        }
    if bg_mode == "bg_B":
        rng = random.Random(clip_seed)
        palettes = [
            ((195, 220, 238), (140, 175, 200), (115, 135, 155)),  # warm cream
            ((232, 212, 198), (175, 150, 135), (140, 122, 110)),  # cool slate-blue
            ((200, 225, 205), (145, 180, 150), (118, 145, 122)),  # sage tint
            ((170, 180, 195), (110, 125, 145), (90, 100, 115)),   # overcast gray-blue
        ]
        bg_bgr, grid_bgr, sh_bgr = rng.choice(palettes)
        return {
            "bg_bgr": bg_bgr,
            "draw_grid": True,
            "grid_step": rng.choice([0.75, 0.9, 1.1]),
            "grid_rot_rad": rng.uniform(-0.55, 0.55),
            "grid_bgr": grid_bgr,
            "shadow_bgr": sh_bgr,
            "draw_label": rng.choice([True, False]),
            "label_bgr": (35, 45, 55),
            "seam_bgr": (65, 75, 85),
        }
    if bg_mode == "bg_C_ood":
        return {
            "bg_bgr": (62, 50, 42),       # dark charcoal-navy BGR, unseen in training
            "draw_grid": False,           # NO grid lines at all
            "grid_step": 0.5,
            "grid_rot_rad": 0.0,
            "grid_bgr": (62, 50, 42),
            "shadow_bgr": (38, 30, 24),
            "draw_label": False,          # NO text overlay
            "label_bgr": (62, 50, 42),
            "seam_bgr": (25, 22, 20),
        }
    raise ValueError(f"Unknown bg_mode: {bg_mode}")


def render_clip_three_bgs(meta: dict, bvh_cache: dict) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Render one clip under bg_A, bg_B, bg_C_ood and compute exact [8, 16, 16] FG patch mask."""
    bvh_path = meta["source_bvh_path"]
    if bvh_path not in bvh_cache:
        bvh_cache[bvh_path] = parse_bvh(Path(bvh_path))
    joints, motion, _ = bvh_cache[bvh_path]
    bvh_frames = np.asarray(meta["source_bvh_sampled_frames"], dtype=int)
    positions, root_rots = compute_fk_subset(joints, motion, bvh_frames)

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
    rear_dir = -0.75 * mean_fwd + 0.66 * mean_lat
    rear_dir /= np.linalg.norm(rear_dir)

    clip_seed = abs(hash(meta["clip_id"])) % (2 ** 31)
    bg_specs = {m: _make_bg_spec(m, clip_seed) for m in ("bg_A", "bg_B", "bg_C_ood")}
    videos = {m: np.zeros((16, VIDEO_H, VIDEO_W, 3), dtype=np.uint8) for m in ("bg_A", "bg_B", "bg_C_ood")}
    frame_masks = np.zeros((16, VIDEO_H, VIDEO_W), dtype=bool)

    for t in range(16):
        hip_xz = np.array([positions[t, 0, 0], ground_y + 0.90, positions[t, 0, 2]], dtype=np.float64)
        f = fwd_smooth[t]
        side_right = np.array([f[2], 0.0, -f[0]], dtype=np.float64)
        cam_side = hip_xz + side_right * 2.95 + np.array([0.0, 0.35, 0.0])
        cam_rear = hip_xz + rear_dir * 3.05 + np.array([0.0, 0.65, 0.0])

        for mode, spec in bg_specs.items():
            top_bgr, top_m = _render_panel_with_mask(positions[t], joints, cam_side, hip_xz, ground_y, "SIDE (ALIGNED)", spec)
            bot_bgr, bot_m = _render_panel_with_mask(positions[t], joints, cam_rear, hip_xz, ground_y, "REAR-45", spec)
            canvas = np.vstack([top_bgr, bot_bgr])
            canvas[PANEL_H - 1 : PANEL_H + 1, :, :] = spec["seam_bgr"]
            videos[mode][t] = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            if mode == "bg_A":
                frame_masks[t] = np.vstack([top_m, bot_m]) > 0

    # Downsample [16, 256, 256] -> [16, 16, 16] patch mask, then union per tubelet -> [8, 16, 16]
    patch_16 = frame_masks.reshape(16, 16, 16, 16, 16).any(axis=(2, 4))
    tube_mask = patch_16.reshape(8, 2, 16, 16).any(axis=1)  # [8, 16, 16]
    if not tube_mask.any():
        tube_mask[:] = True
    return videos, tube_mask


def extract_or_load_ablation_cache(all_clips: List[dict]) -> dict:
    """Render 3 BGs per clip, run V-JEPA 2 on GPU, and save/load tokens + masks."""
    cache_path = OUT_DIR / "ablation_tokens.pt"
    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if [m["clip_id"] for m in data["clips"]] == [c["clip_id"] for c in all_clips]:
            print("Loaded existing ablation token cache:", cache_path)
            return data

    assert torch.cuda.is_available(), "CUDA required for V-JEPA 2 extraction"
    from transformers import AutoModel, AutoVideoProcessor
    processor = AutoVideoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    try:
        model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa")
    model = model.to("cuda").eval()

    bvh_cache: dict = {}
    modes = ("bg_A", "bg_B", "bg_C_ood")
    rendered = {m: [] for m in modes}
    masks = []
    for c in tqdm(all_clips, desc="Rendering 3 BGs + FG masks"):
        vids, mask = render_clip_three_bgs(c, bvh_cache)
        for m in modes:
            rendered[m].append(vids[m])
        masks.append(mask)

    tokens_by_mode = {}
    for m in modes:
        v_list = rendered[m]
        out_chunks = []
        for s in tqdm(range(0, len(v_list), BATCH_SIZE_VJEPA), desc=f"V-JEPA 2 {m}"):
            batch = v_list[s : s + BATCH_SIZE_VJEPA]
            inputs = processor(batch, return_tensors="pt")
            inputs_cuda = {
                k: (v.to(device="cuda", dtype=torch.float16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                hidden = model(**inputs_cuda).last_hidden_state
            if hidden.shape[1] == 2049:
                hidden = hidden[:, 1:, :]
            assert hidden.shape[1] == 2048 and hidden.shape[2] == 1024
            out_chunks.append(hidden.view(len(batch), 8, 16, 16, 1024).to(torch.float16).cpu())
        tokens_by_mode[m] = torch.cat(out_chunks, dim=0)  # [N, 8, 16, 16, 1024]

    sample_vis_idx = [i for i, c in enumerate(all_clips) if c["split"] == "test"][:2]
    vis_frames = {
        idx: {m: rendered[m][idx][4] for m in modes}  # frame 4 (t=2) for crisp stride pose
        for idx in sample_vis_idx
    }

    payload = {
        "clips": all_clips,
        "tokens": tokens_by_mode,
        "masks": torch.from_numpy(np.stack(masks, axis=0)),  # [N, 8, 16, 16] bool
        "vis_frames": vis_frames,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    del model, processor, rendered
    torch.cuda.empty_cache()
    print("Saved ablation cache to:", cache_path, flush=True)
    return payload


def run_zeroshot_benchmark(clips: List[dict], tokens: Dict[str, torch.Tensor], masks: torch.Tensor) -> dict:
    """Benchmark Global Mean vs FG-Masked Mean on zero-shot BG invariance, SNR, and steady/trans."""
    n = len(clips)
    masks_f = masks.float()  # [N, 8, 16, 16]
    regimes = [c["regime"] for c in clips]
    fg_frac = float(masks_f.mean().item())

    results = {"fg_patch_fraction": round(fg_frac, 4)}
    for pool_name in ("global_mean", "fg_masked_mean"):
        clip_vecs = {}
        cp_scores_A = []
        for m in ("bg_A", "bg_B", "bg_C_ood"):
            t_mean_chunks = []
            for s in range(0, n, 24):
                x = tokens[m][s : s + 24].float()
                if pool_name == "global_mean":
                    tm = x.mean(dim=(2, 3))
                else:
                    mk = masks_f[s : s + 24].unsqueeze(-1)
                    denom = mk.sum(dim=(2, 3)).clamp(min=1.0)
                    tm = (x * mk).sum(dim=(2, 3)) / denom
                t_mean_chunks.append(tm)
            t_mean = torch.cat(t_mean_chunks, dim=0)  # [N, 8, 1024]
            g_vec = F.normalize(t_mean.mean(dim=1), dim=-1)
            clip_vecs[m] = g_vec

            if m == "bg_A":
                tn = F.normalize(t_mean, dim=-1)
                dists = 1.0 - (tn[:, :-1] * tn[:, 1:]).sum(dim=-1)  # [N, 7]
                cp_scores_A = dists.max(dim=1).values.numpy()

        sim_mat = (clip_vecs["bg_A"] @ clip_vecs["bg_C_ood"].T).numpy()  # [N, N]
        same_cos = float(np.diag(sim_mat).mean())
        top1_acc = float((np.argmax(sim_mat, axis=1) == np.arange(n)).mean())

        stacked = torch.stack([clip_vecs["bg_A"], clip_vecs["bg_B"], clip_vecs["bg_C_ood"]], dim=1).numpy()  # [N, 3, 1024]
        intra_bg_var = float(np.mean(np.sum((stacked - stacked.mean(axis=1, keepdims=True)) ** 2, axis=-1)))
        inter_motion_var = float(np.mean(np.sum((stacked.mean(axis=1) - stacked.mean(axis=(0, 1))) ** 2, axis=-1)))
        snr = inter_motion_var / max(intra_bg_var, 1e-8)

        steady_cp = [float(cp_scores_A[i]) for i, r in enumerate(regimes) if r == "steady"]
        trans_cp = [float(cp_scores_A[i]) for i, r in enumerate(regimes) if r == "transitional"]

        results[pool_name] = {
            "same_motion_cos_A_vs_C_ood": round(same_cos, 4),
            "top1_retrieval_A_to_C_ood": round(top1_acc, 4),
            "motion_to_bg_snr": round(snr, 3),
            "steady_cp_mean": round(float(np.mean(steady_cp)), 5),
            "trans_cp_mean": round(float(np.mean(trans_cp)), 5),
        }
    return results


class GlobalMeanMLP(nn.Module):
    """M1 baseline: unweighted global mean -> 128-d bottleneck MLP -> scalar score."""

    def __init__(self, in_dim: int = 1024, d: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.head = nn.Linear(d, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        x = tokens.float().mean(dim=(1, 2, 3))  # [B, 1024]
        h = self.proj(x)
        r = self.head(h).squeeze(-1)
        if return_attn:
            b = tokens.shape[0]
            uniform = torch.full((b, 2048), 1.0 / 2048.0, device=tokens.device)
            return r, h, uniform
        return r, h


class CrossAttnProbe(nn.Module):
    """M2/M3/M4: bottleneck projection + multi-head cross-attention readout (optional FG mask)."""

    def __init__(self, masked: bool, in_dim: int = 1024, d: int = 128, n_queries: int = 4, n_heads: int = 4) -> None:
        super().__init__()
        self.masked = masked
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d),
            nn.Dropout(0.25),
        )
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(n_queries * d),
            nn.Linear(n_queries * d, d),
            nn.GELU(),
        )
        self.head = nn.Linear(d, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        b = tokens.shape[0]
        x = tokens.float().reshape(b, 2048, 1024)
        z = self.in_proj(x)  # [B, 2048, d]
        k = self.k_proj(z).view(b, 2048, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, 2048, hd]
        v = self.v_proj(z).view(b, 2048, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.queries.unsqueeze(0).expand(b, -1, -1).view(b, self.n_queries, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, K, 2048]
        if self.masked:
            m_flat = mask.reshape(b, 2048)
            valid = m_flat.any(dim=1, keepdim=True)
            m_safe = torch.where(valid, m_flat, torch.ones_like(m_flat))
            logits = logits.masked_fill(~m_safe[:, None, None, :], -1e4)

        attn = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, self.n_queries * self.n_heads * self.head_dim)
        h = self.out_proj(ctx)  # [B, d]
        r = self.head(h).squeeze(-1)
        if return_attn:
            attn_sp = attn.mean(dim=(1, 2))  # [B, 2048]
            return r, h, attn_sp
        return r, h


def pairwise_accuracy(scores_pos: torch.Tensor, scores_neg: torch.Tensor) -> float:
    """Compute fraction of (pos, neg) pairs where score(pos) > score(neg)."""
    diff = scores_pos[:, None] - scores_neg[None, :]
    return float((diff > 0).float().mean().item())


def train_and_eval_probe(
    model_name: str,
    seed: int,
    regime: str,
    train_idx: List[int],
    test_idx: List[int],
    labels: torch.Tensor,
    tokens: Dict[str, torch.Tensor],
    masks: torch.Tensor,
) -> Tuple[dict, nn.Module]:
    """Train one probe variant on GPU and evaluate across clean, OOD, and swapped-BG splits."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda")

    if model_name == "M1_GlobalMean_MLP":
        model = GlobalMeanMLP().to(device)
        use_bg_inv = False
    elif model_name == "M2_Unmasked_CrossAttn":
        model = CrossAttnProbe(masked=False).to(device)
        use_bg_inv = False
    elif model_name == "M3_Masked_CrossAttn":
        model = CrossAttnProbe(masked=True).to(device)
        use_bg_inv = False
    elif model_name == "M4_Masked_CrossAttn_BgInv":
        model = CrossAttnProbe(masked=True).to(device)
        use_bg_inv = True
    else:
        raise ValueError(model_name)

    tr_pos = [i for i in train_idx if labels[i].item() == 1]
    tr_neg = [i for i in train_idx if labels[i].item() == 0]
    te_pos = [i for i in test_idx if labels[i].item() == 1]
    te_neg = [i for i in test_idx if labels[i].item() == 0]

    # Assign training background mode per clip depending on regime
    if regime == "R1_clean_same_bg":
        tr_bg = {i: "bg_A" for i in train_idx}
    elif regime == "R2_spurious_bg_shortcut":
        pos_shuf = tr_pos[:]
        neg_shuf = tr_neg[:]
        rng.shuffle(pos_shuf)
        rng.shuffle(neg_shuf)
        n_bias = int(round(0.85 * len(pos_shuf)))  # 27/32 = 84.4%
        tr_bg = {}
        for k, idx in enumerate(pos_shuf):
            tr_bg[idx] = "bg_A" if k < n_bias else "bg_B"
        for k, idx in enumerate(neg_shuf):
            tr_bg[idx] = "bg_B" if k < n_bias else "bg_A"
    else:
        raise ValueError(regime)

    x_tr_pref = torch.stack([tokens[tr_bg[i]][i] for i in train_idx], dim=0)
    m_tr = masks[train_idx]
    x_tr_A = tokens["bg_A"][train_idx]
    x_tr_B = tokens["bg_B"][train_idx]

    # Map global train_idx positions cleanly to local [0..63] positions for balanced mini-batches
    pos_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 1]
    neg_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 0]
    half_bs = 8  # 8 pos + 8 neg = 16 clips (64 pairs/minibatch, peak VRAM < 500MB)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    model.train()
    for _ in range(EPOCHS):
        rng.shuffle(pos_loc)
        rng.shuffle(neg_loc)
        for b_start in range(0, len(pos_loc), half_bs):
            p_b = pos_loc[b_start : b_start + half_bs]
            n_b = neg_loc[b_start : b_start + half_bs]
            sel = p_b + n_b
            opt.zero_grad(set_to_none=True)
            mb = m_tr[sel]
            r_pref, _ = model(x_tr_pref[sel], mb)
            diffs = r_pref[: len(p_b), None] - r_pref[None, len(p_b) :]
            loss = F.softplus(-diffs).mean()
            if use_bg_inv:
                r_a, h_a = model(x_tr_A[sel], mb)
                r_b, h_b = model(x_tr_B[sel], mb)
                loss = loss + 1.0 * (F.mse_loss(h_a, h_b) + F.mse_loss(r_a, r_b))
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        def _eval_mode(mode_name: str, idxs: List[int]) -> torch.Tensor:
            outs = []
            for s in range(0, len(idxs), 16):
                sub = idxs[s : s + 16]
                r_out, _ = model(tokens[mode_name][sub], masks[sub])
                outs.append(r_out)
            return torch.cat(outs, dim=0)

        r_pos_A = _eval_mode("bg_A", te_pos)
        r_neg_A = _eval_mode("bg_A", te_neg)
        r_pos_B = _eval_mode("bg_B", te_pos)
        r_neg_B = _eval_mode("bg_B", te_neg)
        r_pos_C = _eval_mode("bg_C_ood", te_pos)
        r_neg_C = _eval_mode("bg_C_ood", te_neg)

        r_all_A = _eval_mode("bg_A", test_idx)
        r_all_C = _eval_mode("bg_C_ood", test_idx)
        norm_std = float(r_all_A.std().clamp(min=1e-6).item())
        drift_norm = float((r_all_A - r_all_C).abs().mean().item()) / norm_std
        corr_ac = float(np.corrcoef(r_all_A.cpu().numpy(), r_all_C.cpu().numpy())[0, 1])

    metrics = {
        "acc_bgA_vs_bgA": pairwise_accuracy(r_pos_A, r_neg_A),
        "acc_bgC_ood": pairwise_accuracy(r_pos_C, r_neg_C),
        "acc_confounded_A_vs_B": pairwise_accuracy(r_pos_A, r_neg_B),
        "acc_swapped_B_vs_A": pairwise_accuracy(r_pos_B, r_neg_A),
        "norm_score_drift_A_C": drift_norm,
        "score_corr_A_C": corr_ac,
    }
    return metrics, model


def build_attention_figure(
    clips: List[dict],
    tokens: Dict[str, torch.Tensor],
    masks: torch.Tensor,
    vis_frames: dict,
    m2_model: nn.Module,
    m4_model: nn.Module,
    out_png: Path,
) -> None:
    """Save 2x6 visual comparison: [bg_A, bg_B, bg_C_ood, FG Mask, M2 Attn, M4 Attn]."""
    device = torch.device("cuda")
    row_imgs = []
    col_titles = [
        "1. bg_A (Default)",
        "2. bg_B (Train Rand)",
        "3. bg_C_ood (Unseen)",
        "4. Exact 16x16 FG Mask",
        "5. M2 Unmasked (R2)",
        "6. M4 Masked+BgInv (R2)",
    ]
    w_all = 256 * 6
    hdr = np.full((30, w_all, 3), (24, 28, 38), dtype=np.uint8)
    for ci, title in enumerate(col_titles):
        cv2.putText(hdr, title, (ci * 256 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
    row_imgs.append(hdr)

    m2_model.eval()
    m4_model.eval()
    for clip_idx, frames_dict in vis_frames.items():
        x_c = tokens["bg_C_ood"][clip_idx : clip_idx + 1].to(device)
        m_c = masks[clip_idx : clip_idx + 1].to(device)
        with torch.inference_mode():
            _, _, attn2 = m2_model(x_c, m_c, return_attn=True)
            _, _, attn4 = m4_model(x_c, m_c, return_attn=True)

        # Temporal frame 4 corresponds to tubelet t=2
        t_idx = 2
        map2 = attn2[0].view(8, 16, 16)[t_idx].cpu().numpy()
        map4 = attn4[0].view(8, 16, 16)[t_idx].cpu().numpy()
        fg2 = m_c[0, t_idx].cpu().numpy().astype(np.float32)

        def make_heatmap(m16: np.ndarray, base_rgb: np.ndarray, is_mask: bool = False) -> np.ndarray:
            norm = m16 / (m16.max() + 1e-8)
            up = cv2.resize(norm, (256, 256), interpolation=cv2.INTER_NEAREST if is_mask else cv2.INTER_CUBIC)
            up_u8 = np.clip(up * 255.0, 0, 255).astype(np.uint8)
            cmap = cv2.applyColorMap(up_u8, cv2.COLORMAP_TURBO)
            cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
            return np.clip(0.58 * cmap_rgb.astype(np.float32) + 0.42 * base_rgb.astype(np.float32), 0, 255).astype(np.uint8)

        tiles = [
            frames_dict["bg_A"],
            frames_dict["bg_B"],
            frames_dict["bg_C_ood"],
            make_heatmap(fg2, frames_dict["bg_A"], is_mask=True),
            make_heatmap(map2, frames_dict["bg_C_ood"]),
            make_heatmap(map4, frames_dict["bg_C_ood"]),
        ]
        sub_hdr = np.full((24, w_all, 3), (38, 44, 58), dtype=np.uint8)
        cinfo = clips[clip_idx]
        lbl_str = "Preferred" if cinfo["pref_label"] == 1 else "Suboptimal"
        cv2.putText(
            sub_hdr,
            f"Held-out Test Clip: {cinfo['clip_id']} | style_group={cinfo['style_group']} ({lbl_str}) | regime={cinfo['regime']}",
            (10, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 238, 250),
            1,
            cv2.LINE_AA,
        )
        row_imgs.append(sub_hdr)
        row_imgs.append(np.hstack(tiles))

    full_rgb = np.vstack(row_imgs)
    cv2.imwrite(str(out_png), cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    t0 = time.time()
    train_clips, test_clips = sample_train_test_clips()
    all_clips = train_clips + test_clips
    train_idx = list(range(len(train_clips)))
    test_idx = list(range(len(train_clips), len(all_clips)))

    cache = extract_or_load_ablation_cache(all_clips)
    tokens = cache["tokens"]
    masks = cache["masks"]
    labels = torch.tensor([c["pref_label"] for c in all_clips], dtype=torch.long)

    zs_results = run_zeroshot_benchmark(all_clips, tokens, masks)
    print("\n=== Part 1: Zero-Shot Feature Background-Invariance & SNR ===", flush=True)
    print(json.dumps(zs_results, indent=2), flush=True)

    # Pre-stage FP16 tokens (~1.2 GB) and bool masks onto RTX 4090 once to eliminate PCIe transfers
    device = torch.device("cuda")
    tokens_gpu = {k: v.to(device) for k, v in tokens.items()}
    masks_gpu = masks.to(device)

    models = [
        "M1_GlobalMean_MLP",
        "M2_Unmasked_CrossAttn",
        "M3_Masked_CrossAttn",
        "M4_Masked_CrossAttn_BgInv",
    ]
    probe_summary = {}
    saved_r2_models = {}

    for regime in ("R1_clean_same_bg", "R2_spurious_bg_shortcut"):
        probe_summary[regime] = {}
        for mname in models:
            t_m = time.time()
            seed_metrics = []
            last_model = None
            for seed in SEEDS:
                met, mod = train_and_eval_probe(mname, seed, regime, train_idx, test_idx, labels, tokens_gpu, masks_gpu)
                seed_metrics.append(met)
                last_model = mod
            if regime == "R2_spurious_bg_shortcut" and mname in ("M2_Unmasked_CrossAttn", "M4_Masked_CrossAttn_BgInv"):
                saved_r2_models[mname] = last_model

            agg = {}
            for k in seed_metrics[0].keys():
                vals = [sm[k] for sm in seed_metrics]
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            probe_summary[regime][mname] = agg
            print(f"[{regime}] {mname}: acc_ood={agg['acc_bgC_ood']['mean']:.4f}, acc_swap={agg['acc_swapped_B_vs_A']['mean']:.4f} ({time.time()-t_m:.1f}s)", flush=True)

    vis_png = OUT_DIR / "bg_ablation_visual.png"
    build_attention_figure(
        all_clips,
        tokens,
        masks,
        cache["vis_frames"],
        saved_r2_models["M2_Unmasked_CrossAttn"],
        saved_r2_models["M4_Masked_CrossAttn_BgInv"],
        vis_png,
    )

    final_out = {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "seeds": SEEDS,
        "zeroshot_benchmark": zs_results,
        "probe_ablation": probe_summary,
        "visual_png": str(vis_png),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    res_path = OUT_DIR / "ablation_results.json"
    res_path.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print("\n=== Part 2: Downstream Preference Probe Ablation (Mean +- Std over 3 Seeds) ===")
    print(json.dumps(probe_summary, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()
