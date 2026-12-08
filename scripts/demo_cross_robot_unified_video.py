"""Demonstrate frame-by-frame cross-robot unified preference & manifold video playback (Go2 <-> DMC Quadruped)."""

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import av
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from PIL import Image, ImageDraw, ImageFont

from vjepa_loader import VJEPAClipStore


OUT_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\cross_robot_demo")
CACHE_PT = OUT_DIR / "quad_demo_cache.pt"
METRICS_JSON = OUT_DIR / "cross_robot_demo_metrics.json"
MASKS_PNG = OUT_DIR / "cross_robot_masks_check.png"
FILMSTRIP_PNG = OUT_DIR / "cross_robot_demo_filmstrip.png"
MP4_GOOD_PAIR = OUT_DIR / "cross_robot_unified_good_pair.mp4"
MP4_GOOD_VS_FLAIL = OUT_DIR / "cross_robot_unified_good_vs_flail.mp4"

EPOCHS = 90
BATCH_EMB = 16


def get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    cands = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def pil_text(img_rgb: np.ndarray, xy: Tuple[int, int], text: str, size: int = 14, color=(240, 244, 250), bold: bool = False, anchor: str = "lt") -> np.ndarray:
    pil_im = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_im)
    draw.text(xy, text, font=get_font(size, bold=bold), fill=color, anchor=anchor)
    return np.array(pil_im, copy=True)


def compute_auto_soft_fg_mask(frames_rgb: np.ndarray, dataset: str) -> np.ndarray:
    """Compute heuristic [8, 16, 16] soft foreground mask for ExORL DMC or Go2 kine2go clips."""
    # frames_rgb: [16, 256, 256, 3] float32
    fr = frames_rgb.astype(np.float32)
    # 1. Temporal motion energy across 16 frames (normalized)
    mot = np.std(fr, axis=0).mean(axis=-1)  # [256, 256]
    mot = mot / (np.percentile(mot, 97.0) + 1e-5)
    mot = np.clip(mot, 0.0, 1.0)

    # 2. Per-frame appearance saliency (color deviation from border median + Sobel structure)
    frame_sal = np.zeros((len(fr), 256, 256), dtype=np.float32)
    for i in range(len(fr)):
        img = fr[i]
        # Border sky/floor strips give background estimate
        border = np.concatenate([img[:28].reshape(-1, 3), img[-24:].reshape(-1, 3)], axis=0)
        bg_med = np.median(border, axis=0)
        col_dev = np.linalg.norm(img - bg_med[None, None, :], axis=-1)
        if dataset == "ExORL_quadruped":
            # Orange/tan robot body has strong positive (R - B) vs blue floor
            warm = np.maximum(0.0, img[:, :, 0] - img[:, :, 2])
            col_dev = 0.65 * warm + 0.35 * col_dev
        col_dev = np.clip(col_dev / (np.percentile(col_dev, 96.0) + 1e-5), 0.0, 1.0)

        gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx * gx + gy * gy)
        edge = np.clip(edge / (np.percentile(edge, 96.0) + 1e-5), 0.0, 1.0)

        if dataset == "ExORL_quadruped":
            sal = 0.45 * col_dev + 0.35 * mot + 0.20 * edge
        else:
            # Go2 sits centrally with crisp chassis/leg silhouette & strong local motion/edge vs smooth floor
            sal = 0.45 * edge + 0.35 * mot + 0.20 * col_dev
        # Mildly suppress top sky row (row 0..16)
        sal[:18, :] *= 0.25
        frame_sal[i] = sal

    # Downsample [16, 256, 256] -> [16, 16, 16] via 80th-percentile / top energy per 16x16 patch
    blocks = frame_sal.reshape(16, 16, 16, 16, 16)
    p16 = np.percentile(blocks, 82.0, axis=(2, 4))  # [16, 16, 16]
    # Center spatial prior gently downweighting extreme outer columns on side-scrolling floor
    yy, xx = np.mgrid[0:16, 0:16]
    center_w = np.exp(-(((yy - 8.2) / 6.5) ** 2 + ((xx - 7.5) / 6.8) ** 2))
    p16 = p16 * (0.45 + 0.55 * center_w[None, :, :])

    tube = np.maximum(p16[0::2], p16[1::2])  # [8, 16, 16]
    for t in range(8):
        s = cv2.GaussianBlur(tube[t].astype(np.float32), (3, 3), sigmaX=0.85)
        mx = float(s.max()) + 1e-6
        s = np.clip(s / mx, 0.0, 1.0)
        # Sharpen slightly to highlight body vs floor while keeping >= 0.02 soft tail
        tube[t] = np.clip(0.02 + 0.98 * (s ** 1.35), 0.02, 1.0)
    return tube.astype(np.float32)


def decode_grouped_frames(metas: List[dict]) -> Dict[str, np.ndarray]:
    """Decode sampled_frame_indices per clip grouping by mp4_path to open huge videos only once."""
    by_mp4: Dict[str, List[dict]] = defaultdict(list)
    for m in metas:
        by_mp4[m["mp4_path"]].append(m)

    out_frames: Dict[str, np.ndarray] = {}
    for mp4_path, group in by_mp4.items():
        all_needed = sorted({f for m in group for f in m["sampled_frame_indices"]})
        wanted = set(all_needed)
        max_f = max(all_needed)
        decoded: Dict[int, np.ndarray] = {}
        with av.open(mp4_path) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in wanted:
                    arr = frame.to_ndarray(format="rgb24")
                    if arr.shape[0] != 256 or arr.shape[1] != 256:
                        arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
                    decoded[idx] = arr
                if idx >= max_f and len(decoded) == len(wanted):
                    break
        avail = sorted(decoded.keys())
        for m in group:
            seq = [decoded[min(avail, key=lambda x: abs(x - f))] for f in m["sampled_frame_indices"]]
            out_frames[m["clip_id"]] = np.stack(seq, axis=0)
    return out_frames


def load_or_build_demo_cache() -> dict:
    """Select Go2 & ExORL clips with strict source_take disjointness, assign smoothness proxy labels, & cache."""
    if CACHE_PT.exists():
        data = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
        if data.get("cache_version") == "v2_smooth_proxy":
            print("Loaded demo cache:", CACHE_PT, flush=True)
            return data

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = VJEPAClipStore()
    try:
        # 1. ExORL_quadruped (DMC Quadruped): top vs bottom temporal_smoothness_score within train and held-out splits
        ex_all = store.query(morphology_family="quadruped", source_dataset="ExORL_quadruped")
        ex_selected = []
        for split_label, pool, target_total in [
            ("train", [r for r in ex_all if r["split"] == "train"], 40),
            ("held_out", [r for r in ex_all if r["split"] in ("test", "reference", "calib")], 24),
        ]:
            pool.sort(key=lambda r: r["temporal_smoothness_score"], reverse=True)
            n_half = target_total // 2
            pos_sub = pool[:n_half]
            neg_sub = pool[-n_half:]
            for r in pos_sub:
                r["proxy_label"] = 1
            for r in neg_sub:
                r["proxy_label"] = 0
            ex_selected.extend(pos_sub + neg_sub)

        # 2. kine2go_perturbed (Unitree Go2): top vs bottom temporal_smoothness_score within train and reference splits
        k2_all = store.query(morphology_family="quadruped", source_dataset="kine2go_perturbed")
        k2_selected = []
        for split_name, target_total in [("train", 36), ("reference", 24)]:
            sub = [r for r in k2_all if r["split"] == split_name]
            sub.sort(key=lambda r: r["temporal_smoothness_score"], reverse=True)
            n_half = target_total // 2
            pos_sub = sub[:n_half]
            neg_sub = sub[-n_half:]
            for r in pos_sub:
                r["proxy_label"] = 1
            for r in neg_sub:
                r["proxy_label"] = 0
            k2_selected.extend(pos_sub + neg_sub)

        all_metas = ex_selected + k2_selected
        for r in all_metas:
            r["demo_split"] = "train" if r["split"] == "train" else "test"
            r["robot_domain"] = 0 if r["source_dataset"] == "kine2go_perturbed" else 1  # 0=Go2, 1=DMC

        tr_takes = {(r["source_dataset"], r["source_take"]) for r in all_metas if r["demo_split"] == "train"}
        te_takes = {(r["source_dataset"], r["source_take"]) for r in all_metas if r["demo_split"] == "test"}
        assert len(tr_takes & te_takes) == 0, f"Leakage across splits: {tr_takes & te_takes}"

        print(f"Decoding {len(all_metas)} selected clips (ExORL={len(ex_selected)}, Go2={len(k2_selected)})...", flush=True)
        frames_dict = decode_grouped_frames(all_metas)

        tokens_list = []
        masks_list = []
        frames_list = []
        for r in all_metas:
            item = store.get_clip(r["clip_id"], decode_video=False)
            fr = frames_dict[r["clip_id"]]
            msk = compute_auto_soft_fg_mask(fr, r["source_dataset"])
            tokens_list.append(item["tokens"])
            masks_list.append(torch.from_numpy(msk))
            frames_list.append(fr)

        payload = {
            "cache_version": "v2_smooth_proxy",
            "clips": all_metas,
            "tokens": torch.stack(tokens_list, dim=0),
            "soft_masks": torch.stack(masks_list, dim=0),
            "frames": np.stack(frames_list, axis=0),
        }
        torch.save(payload, CACHE_PT)
        print("Saved demo cache ->", CACHE_PT, flush=True)
        return payload
    finally:
        store.close()


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GRL.apply(x, alpha)


class CrossRobotM4v2(nn.Module):
    """Unified M4-v2 Factorized Spatial->Temporal Dual-Head model for frame-by-frame cross-robot readout."""

    def __init__(self, in_dim: int = 1024, d: int = 128, n_queries: int = 4, n_heads: int = 4) -> None:
        super().__init__()
        self.d = d
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = d // n_heads

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_lin = spectral_norm(nn.Linear(in_dim, d))
        self.in_drop = nn.Dropout(0.20)
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.k_proj = spectral_norm(nn.Linear(d, d))
        self.v_proj = spectral_norm(nn.Linear(d, d))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(2.5)))

        self.sp_merge = spectral_norm(nn.Linear(n_queries * d, d))
        self.t_pos = nn.Parameter(torch.randn(1, 8, d) * 0.02)
        self.t_conv = nn.Sequential(
            spectral_norm(nn.Conv1d(2 * d, d, kernel_size=3, padding=1)),
            nn.GELU(),
            spectral_norm(nn.Conv1d(d, d, kernel_size=3, padding=1)),
            nn.GELU(),
        )
        self.t_attn = spectral_norm(nn.Linear(d, 1))
        self.head_pref = spectral_norm(nn.Linear(d, 1))
        self.domain_disc = nn.Sequential(
            nn.Linear(d, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, tokens: torch.Tensor, soft_mask: torch.Tensor, return_details: bool = False):
        b = tokens.shape[0]
        x = tokens.float().reshape(b, 8, 256, 1024)
        z = self.in_drop(self.in_lin(self.in_norm(x)))  # [B, 8, 256, d]

        z_sp = z.reshape(b * 8, 256, self.d)
        m_sp = soft_mask.reshape(b * 8, 256).float().clamp(min=1e-3, max=1.0)
        k = self.k_proj(z_sp).view(b * 8, 256, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z_sp).view(b * 8, 256, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.queries.unsqueeze(0).expand(b * 8, -1, -1).view(b * 8, self.n_queries, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = torch.exp(self.log_gamma).clamp(max=20.0) * torch.log(m_sp)
        logits = logits + bias[:, None, None, :]
        attn = torch.softmax(logits, dim=-1)  # [B*8, H, K, 256]
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b * 8, self.n_queries * self.d)

        u = F.gelu(self.sp_merge(ctx)).view(b, 8, self.d) + self.t_pos  # [B, 8, d]
        du = torch.zeros_like(u)
        du[:, 1:] = u[:, 1:] - u[:, :-1]
        u_ev = self.t_conv(torch.cat([u, du], dim=-1).transpose(1, 2)).transpose(1, 2) + u  # [B, 8, d]
        u_ev_norm = F.normalize(u_ev, dim=-1)  # [B, 8, d] per-tubelet unified embedding
        r_t = self.head_pref(u_ev_norm).squeeze(-1)  # [B, 8] per-tubelet preference score

        t_w = torch.softmax(self.t_attn(u_ev), dim=1).squeeze(-1)  # [B, 8]
        h = F.normalize((u_ev * t_w.unsqueeze(-1)).sum(dim=1), dim=-1)  # [B, d]
        r_clip = self.head_pref(h).squeeze(-1)

        if return_details:
            sp_map = attn.mean(dim=(1, 2)).view(b, 8, 16, 16)
            return r_clip, h, r_t, u_ev_norm, sp_map, t_w
        return r_clip, h, r_t, u_ev_norm


def mmd_and_coral_loss(h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
    """Multi-scale RBF MMD + rescaled CORAL matching normalized 128-d Go2 and DMC embeddings."""
    d_aa = torch.cdist(h_a, h_a, p=2) ** 2
    d_bb = torch.cdist(h_b, h_b, p=2) ** 2
    d_ab = torch.cdist(h_a, h_b, p=2) ** 2
    mmd = torch.tensor(0.0, device=h_a.device)
    for bw in (0.2, 0.5, 1.0, 2.0):
        mmd = mmd + torch.exp(-d_aa / bw).mean() + torch.exp(-d_bb / bw).mean() - 2.0 * torch.exp(-d_ab / bw).mean()
    mean_loss = 10.0 * F.mse_loss(h_a.mean(dim=0), h_b.mean(dim=0))
    ha_c = h_a - h_a.mean(dim=0, keepdim=True)
    hb_c = h_b - h_b.mean(dim=0, keepdim=True)
    cov_a = (ha_c.T @ ha_c) / max(1, h_a.shape[0] - 1)
    cov_b = (hb_c.T @ hb_c) / max(1, h_b.shape[0] - 1)
    return mmd + mean_loss + 200.0 * F.mse_loss(cov_a, cov_b)


def pairwise_acc(p: torch.Tensor, n: torch.Tensor) -> float:
    return float(((p[:, None] - n[None, :]) > 0).float().mean().item())


def linear_domain_acc(h_tr: np.ndarray, d_tr: np.ndarray, h_te: np.ndarray, d_te: np.ndarray) -> float:
    """Measure how easily a Ridge classifier predicts robot identity (Go2 vs DMC); 50% = perfectly aligned."""
    y_tr = (d_tr * 2.0 - 1.0).astype(np.float32)
    w = np.linalg.solve(h_tr.T @ h_tr + 1.0 * np.eye(h_tr.shape[1], dtype=np.float32), h_tr.T @ y_tr)
    pred = (h_te @ w > 0).astype(np.int64)
    return float((pred == d_te).mean())


def train_unified_model(cache: dict) -> Tuple[CrossRobotM4v2, dict]:
    """Train unified Cross-Robot M4-v2 with within-robot BT preference + CORAL/GRL + temporal InfoNCE."""
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    device = torch.device("cuda")

    clips = cache["clips"]
    tokens_gpu = cache["tokens"].to(device)
    masks_gpu = cache["soft_masks"].to(device)

    go2_tr_pos = [i for i, c in enumerate(clips) if c["demo_split"] == "train" and c["robot_domain"] == 0 and c["proxy_label"] == 1]
    go2_tr_neg = [i for i, c in enumerate(clips) if c["demo_split"] == "train" and c["robot_domain"] == 0 and c["proxy_label"] == 0]
    dmc_tr_pos = [i for i, c in enumerate(clips) if c["demo_split"] == "train" and c["robot_domain"] == 1 and c["proxy_label"] == 1]
    dmc_tr_neg = [i for i, c in enumerate(clips) if c["demo_split"] == "train" and c["robot_domain"] == 1 and c["proxy_label"] == 0]

    go2_te_pos = [i for i, c in enumerate(clips) if c["demo_split"] == "test" and c["robot_domain"] == 0 and c["proxy_label"] == 1]
    go2_te_neg = [i for i, c in enumerate(clips) if c["demo_split"] == "test" and c["robot_domain"] == 0 and c["proxy_label"] == 0]
    dmc_te_pos = [i for i, c in enumerate(clips) if c["demo_split"] == "test" and c["robot_domain"] == 1 and c["proxy_label"] == 1]
    dmc_te_neg = [i for i, c in enumerate(clips) if c["demo_split"] == "test" and c["robot_domain"] == 1 and c["proxy_label"] == 0]
    tr_all = go2_tr_pos + go2_tr_neg + dmc_tr_pos + dmc_tr_neg
    te_all = go2_te_pos + go2_te_neg + dmc_te_pos + dmc_te_neg

    # Raw baseline domain separability
    raw_h_tr = F.normalize(tokens_gpu[tr_all].float().mean(dim=(1, 2, 3)), dim=-1).cpu().numpy()
    raw_h_te = F.normalize(tokens_gpu[te_all].float().mean(dim=(1, 2, 3)), dim=-1).cpu().numpy()
    d_tr = np.array([clips[i]["robot_domain"] for i in tr_all])
    d_te = np.array([clips[i]["robot_domain"] for i in te_all])
    raw_domain_acc = linear_domain_acc(raw_h_tr, d_tr, raw_h_te, d_te)

    model = CrossRobotM4v2().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    model.train()
    for ep in range(EPOCHS):
        # Balanced batch containing Go2 pos/neg + DMC pos/neg (8+8+8+8 = 32 clips, only within-embodiment BT)
        g_p = rng.sample(go2_tr_pos, min(8, len(go2_tr_pos)))
        g_n = rng.sample(go2_tr_neg, min(8, len(go2_tr_neg)))
        d_p = rng.sample(dmc_tr_pos, min(8, len(dmc_tr_pos)))
        d_n = rng.sample(dmc_tr_neg, min(8, len(dmc_tr_neg)))
        sel = g_p + g_n + d_p + d_n
        ngp, ngn, ndp, ndn = len(g_p), len(g_n), len(d_p), len(d_n)

        opt.zero_grad(set_to_none=True)
        r_clip, h, r_t, u_ev = model(tokens_gpu[sel], masks_gpu[sel])

        # Strictly within-embodiment preference losses (plus consistency between clip score and mean r_t)
        r_gp, r_gn = r_clip[:ngp], r_clip[ngp : ngp + ngn]
        r_dp, r_dn = r_clip[ngp + ngn : ngp + ngn + ndp], r_clip[ngp + ngn + ndp :]
        loss_bt_go2 = F.softplus(-(r_gp[:, None] - r_gn[None, :])).mean()
        loss_bt_dmc = F.softplus(-(r_dp[:, None] - r_dn[None, :])).mean()
        loss_cons = F.mse_loss(r_clip, r_t.mean(dim=1)) + 0.02 * (r_clip.mean() ** 2)

        # Cross-robot RBF MMD + rescaled CORAL + strong GRL domain confusion
        n_go2 = ngp + ngn
        h_go2, h_dmc = h[:n_go2], h[n_go2:]
        u_go2, u_dmc = u_ev[:n_go2].reshape(-1, 128), u_ev[n_go2:].reshape(-1, 128)
        loss_align = mmd_and_coral_loss(h_go2, h_dmc) + 0.5 * mmd_and_coral_loss(u_go2, u_dmc)

        dom_tgt = torch.cat([torch.zeros(n_go2, dtype=torch.long), torch.ones(ndp + ndn, dtype=torch.long)]).to(device)
        dom_logits = model.domain_disc(grad_reverse(h, alpha=1.2))
        loss_grl = F.cross_entropy(dom_logits, dom_tgt)

        # Within-domain temporal InfoNCE (preserves manifold diversity WITHOUT pushing Go2 and DMC apart!)
        t_pick = rng.randint(0, 6)
        def _within_nce(u_sub: torch.Tensor) -> torch.Tensor:
            z1, z2 = u_sub[:, t_pick], u_sub[:, t_pick + 1]
            lg = (z1 @ z2.T) / 0.15
            tgt = torch.arange(len(u_sub), device=device)
            return 0.5 * (F.cross_entropy(lg, tgt) + F.cross_entropy(lg.T, tgt))

        loss_nce = 0.5 * (_within_nce(u_ev[:n_go2]) + _within_nce(u_ev[n_go2:]))

        loss = loss_bt_go2 + loss_bt_dmc + 0.4 * loss_cons + 1.8 * loss_align + 1.5 * loss_grl + 0.35 * loss_nce
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        def run_subset(idxs: List[int]):
            rs, hs, rts, uevs, sps = [], [], [], [], []
            for s in range(0, len(idxs), 16):
                sub = idxs[s : s + 16]
                rc, h_, rt, uev, sp, _ = model(tokens_gpu[sub], masks_gpu[sub], return_details=True)
                rs.append(rc); hs.append(h_); rts.append(rt); uevs.append(uev); sps.append(sp)
            return torch.cat(rs), torch.cat(hs), torch.cat(rts), torch.cat(uevs), torch.cat(sps)

        r_tr, h_tr, _, _, _ = run_subset(tr_all)
        r_te, h_te, rt_te, uev_te, sp_te = run_subset(te_all)

        n_gp, n_gn, n_dp, n_dn = len(go2_te_pos), len(go2_te_neg), len(dmc_te_pos), len(dmc_te_neg)
        go2_acc = pairwise_acc(r_te[:n_gp], r_te[n_gp : n_gp + n_gn])
        dmc_acc = pairwise_acc(r_te[n_gp + n_gn : n_gp + n_gn + n_dp], r_te[n_gp + n_gn + n_dp :])

        h_te_np = h_te.cpu().numpy()
        h_tr_np = h_tr.cpu().numpy()
        aligned_domain_acc = linear_domain_acc(h_tr_np, d_tr, h_te_np, d_te)

        # Effective rank of unified h
        hc = h_te_np - h_te_np.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(hc, full_matrices=False)
        eigs = (sv ** 2) + 1e-12
        eff_rank = float((eigs.sum() ** 2) / (eigs ** 2).sum())

        r_go2_all = r_te[: n_gp + n_gn].cpu().numpy()
        r_dmc_all = r_te[n_gp + n_gn :].cpu().numpy()

    metrics = {
        "n_train_total": len(tr_all),
        "n_test_total": len(te_all),
        "within_go2_test_pairwise_acc": round(go2_acc, 4),
        "within_dmc_test_pairwise_acc": round(dmc_acc, 4),
        "raw_vjepa_domain_classifier_acc": round(raw_domain_acc, 4),
        "aligned_h_domain_classifier_acc": round(aligned_domain_acc, 4),
        "h_effective_rank": round(eff_rank, 2),
        "go2_test_score_range": [round(float(r_go2_all.min()), 3), round(float(r_go2_all.max()), 3)],
        "dmc_test_score_range": [round(float(r_dmc_all.min()), 3), round(float(r_dmc_all.max()), 3)],
    }
    eval_bundle = {
        "te_all": te_all,
        "r_te": r_te.cpu().numpy(),
        "rt_te": rt_te.cpu().numpy(),      # [N_te, 8]
        "uev_te": uev_te.cpu().numpy(),    # [N_te, 8, 128]
        "sp_te": sp_te.cpu().numpy(),      # [N_te, 8, 16, 16]
        "go2_te_pos": go2_te_pos,
        "go2_te_neg": go2_te_neg,
        "dmc_te_pos": dmc_te_pos,
        "dmc_te_neg": dmc_te_neg,
    }
    return model, {"metrics": metrics, "eval": eval_bundle}


def save_mask_check_png(cache: dict) -> None:
    """Save 2x4 mask verification image for Go2 and ExORL DMC frames."""
    clips = cache["clips"]
    go2_i = next(i for i, c in enumerate(clips) if c["robot_domain"] == 0 and c["demo_split"] == "test")
    dmc_i = next(i for i, c in enumerate(clips) if c["robot_domain"] == 1 and c["demo_split"] == "test")

    tiles = []
    for label, idx in [("Unitree Go2 (kine2go_perturbed)", go2_i), ("DMC Quadruped (ExORL)", dmc_i)]:
        fr = cache["frames"][idx, 6]
        msk = cache["soft_masks"][idx, 3].numpy()
        up = cv2.resize(msk / (msk.max() + 1e-8), (256, 256), interpolation=cv2.INTER_CUBIC)
        cmap = cv2.cvtColor(cv2.applyColorMap(np.clip(up * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        ov = np.clip(0.56 * cmap.astype(np.float32) + 0.44 * fr.astype(np.float32), 0, 255).astype(np.uint8)
        pair = np.hstack([fr, ov])
        sub = np.full((26, 512, 3), (30, 36, 48), dtype=np.uint8)
        sub = pil_text(sub, (256, 13), label, size=14, color=(240, 244, 250), bold=True, anchor="mm")
        tiles.append(np.vstack([sub, pair]))
    full = np.hstack(tiles)
    cv2.imwrite(str(MASKS_PNG), cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
    print("Saved masks check ->", MASKS_PNG, flush=True)


def render_playback_video(
    out_mp4: Path,
    title_banner: str,
    go2_idx: int,
    dmc_idx: int,
    cache: dict,
    eval_bundle: dict,
    pca_mean: np.ndarray,
    pca_vt: np.ndarray,
    cloud_xy: np.ndarray,
    cloud_r: np.ndarray,
    cloud_dom: np.ndarray,
    filmstrip_collector: List[np.ndarray],
) -> None:
    """Render a 1280x580 32-step (looped 2x = 64 frames @ 10fps) cross-robot unified video."""
    te_all = eval_bundle["te_all"]
    pos_map = {g_i: k for k, g_i in enumerate(te_all)}
    gi, di = pos_map[go2_idx], pos_map[dmc_idx]

    g_frames = cache["frames"][go2_idx]  # [16, 256, 256, 3]
    d_frames = cache["frames"][dmc_idx]
    g_sp = eval_bundle["sp_te"][gi]      # [8, 16, 16]
    d_sp = eval_bundle["sp_te"][di]
    g_rt = eval_bundle["rt_te"][gi]      # [8]
    d_rt = eval_bundle["rt_te"][di]

    g_traj = (eval_bundle["uev_te"][gi] - pca_mean) @ pca_vt.T  # [8, 2]
    d_traj = (eval_bundle["uev_te"][di] - pca_mean) @ pca_vt.T  # [8, 2]

    # Shared score axis & 2D manifold bounds
    r_min = float(min(cloud_r.min(), g_rt.min(), d_rt.min()) - 0.15)
    r_max = float(max(cloud_r.max(), g_rt.max(), d_rt.max()) + 0.15)
    xmin, xmax = float(cloud_xy[:, 0].min()), float(cloud_xy[:, 0].max())
    ymin, ymax = float(cloud_xy[:, 1].min()), float(cloud_xy[:, 1].max())
    span_x = max(xmax - xmin, 1e-4) * 1.18
    span_y = max(ymax - ymin, 1e-4) * 1.18
    mx, my = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    w_tot, h_tot = 1280, 580
    col_l, col_c, col_r = 380, 520, 380

    # Pre-render static background 2D manifold card (500x490)
    man_w, man_h = 500, 490
    man_bg = np.full((man_h, man_w, 3), (250, 252, 255), dtype=np.uint8)
    cv2.rectangle(man_bg, (1, 1), (man_w - 2, man_h - 2), (206, 214, 226), 2)
    pad = 40
    pw, ph = man_w - 2 * pad, man_h - 76 - 38

    def xy_to_px(pt: np.ndarray) -> Tuple[int, int]:
        nx = (pt[0] - (mx - 0.5 * span_x)) / span_x
        ny = (pt[1] - (my - 0.5 * span_y)) / span_y
        return int(round(pad + nx * pw)), int(round(58 + (1.0 - ny) * ph))

    cv2.rectangle(man_bg, (pad, 58), (man_w - pad, 58 + ph), (235, 240, 246), 1)
    for k in range(len(cloud_xy)):
        px, py = xy_to_px(cloud_xy[k])
        t_col = float(np.clip((cloud_r[k] - r_min) / max(r_max - r_min, 1e-6), 0.0, 1.0))
        # Red (low pref) -> Amber -> Emerald (high pref)
        c_rgb = (int(220 * (1.0 - t_col) + 22 * t_col), int(80 * (1.0 - t_col) + 175 * t_col), int(60 * (1.0 - t_col) + 105 * t_col))
        c_soft = (int(0.45 * c_rgb[0] + 0.55 * 245), int(0.45 * c_rgb[1] + 0.55 * 245), int(0.45 * c_rgb[2] + 0.55 * 245))
        if cloud_dom[k] == 0:
            cv2.circle(man_bg, (px, py), 4, c_soft, -1, cv2.LINE_AA)
        else:
            tri = np.array([[px, py - 4], [px - 4, py + 4], [px + 4, py + 4]], dtype=np.int32)
            cv2.fillPoly(man_bg, [tri], c_soft, cv2.LINE_AA)
    man_bg = pil_text(man_bg, (man_w // 2, 20), "Unified Cross-Robot Preference Manifold (2D PCA of u_t)", size=15, color=(15, 23, 42), bold=True, anchor="mm")
    man_bg = pil_text(man_bg, (man_w // 2, 42), "Go2 Trail: Cyan Circle  |  DMC Trail: Orange Triangle  |  Cloud Color: Low(Red)->High(Green)", size=11, color=(71, 85, 105), anchor="mm")
    man_bg = pil_text(man_bg, (man_w // 2, man_h - 16), "Shared 128-d Aligned Space (Go2 & DMC Mapped to Same Coordinates)", size=12, color=(100, 116, 139), anchor="mm")

    def draw_robot_col(
        robot_title: str,
        clip_name: str,
        accent_rgb: Tuple[int, int, int],
        frame_img: np.ndarray,
        attn16: np.ndarray,
        r_curve: np.ndarray,
        t_float: float,
    ) -> np.ndarray:
        col = np.full((518, col_l, 3), (250, 252, 255), dtype=np.uint8)
        cv2.rectangle(col, (4, 1), (col_l - 5, 516), (206, 214, 226), 2)
        col = pil_text(col, (col_l // 2, 18), robot_title, size=15, color=(15, 23, 42), bold=True, anchor="mm")
        col = pil_text(col, (col_l // 2, 38), clip_name, size=11, color=(71, 85, 105), anchor="mm")

        v_small = cv2.resize(frame_img, (172, 172), interpolation=cv2.INTER_AREA)
        up_a = cv2.resize(attn16 / (attn16.max() + 1e-8), (172, 172), interpolation=cv2.INTER_CUBIC)
        cmap = cv2.cvtColor(cv2.applyColorMap(np.clip(up_a * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        a_small = np.clip(0.58 * cmap.astype(np.float32) + 0.42 * v_small.astype(np.float32), 0, 255).astype(np.uint8)

        col[52 : 52 + 172, 12 : 12 + 172] = v_small
        col[52 : 52 + 172, 196 : 196 + 172] = a_small
        col = pil_text(col, (98, 234), "Original Frame", size=11, color=(71, 85, 105), anchor="mm")
        col = pil_text(col, (282, 234), "M4-v2 SoftMask Attn", size=11, color=(71, 85, 105), anchor="mm")

        # Interpolate instant score
        t0 = int(math.floor(t_float))
        t1 = min(7, t0 + 1)
        frac = t_float - t0
        r_now = float((1.0 - frac) * r_curve[t0] + frac * r_curve[t1])
        col = pil_text(col, (col_l // 2, 262), f"Live Unified Preference Score r(t) = {r_now:+.2f}", size=14, color=accent_rgb, bold=True, anchor="mm")

        # Score timeline plot (bottom box)
        px0, py0, px1, py1 = 44, 286, col_l - 18, 488
        cv2.rectangle(col, (px0, py0), (px1, py1), (242, 246, 252), -1)
        cv2.rectangle(col, (px0, py0), (px1, py1), (203, 213, 225), 1)
        # Zero line if within [r_min, r_max]
        if r_min < 0.0 < r_max:
            zy = int(round(py1 - ((0.0 - r_min) / (r_max - r_min)) * (py1 - py0)))
            cv2.line(col, (px0, zy), (px1, zy), (186, 196, 210), 1)
            col = pil_text(col, (px0 - 6, zy), "0", size=10, color=(100, 116, 139), anchor="rm")
        col = pil_text(col, (px0 - 6, py0 + 6), f"{r_max:+.1f}", size=10, color=(100, 116, 139), anchor="rm")
        col = pil_text(col, (px0 - 6, py1 - 6), f"{r_min:+.1f}", size=10, color=(100, 116, 139), anchor="rm")

        pts = []
        for tt in range(8):
            tx = int(round(px0 + (tt / 7.0) * (px1 - px0)))
            ty = int(round(py1 - ((r_curve[tt] - r_min) / max(r_max - r_min, 1e-6)) * (py1 - py0)))
            pts.append((tx, ty))
        for tt in range(7):
            cv2.line(col, pts[tt], pts[tt + 1], (180, 192, 208), 2, cv2.LINE_AA)

        # Active cursor + highlighted prefix
        cur_x = int(round(px0 + (t_float / 7.0) * (px1 - px0)))
        cur_y = int(round(py1 - ((r_now - r_min) / max(r_max - r_min, 1e-6)) * (py1 - py0)))
        cv2.line(col, (cur_x, py0), (cur_x, py1), accent_rgb, 1)
        for tt in range(t0):
            cv2.line(col, pts[tt], pts[tt + 1], accent_rgb, 3, cv2.LINE_AA)
        if t0 < 7:
            cv2.line(col, pts[t0], (cur_x, cur_y), accent_rgb, 3, cv2.LINE_AA)
        cv2.circle(col, (cur_x, cur_y), 6, accent_rgb, -1, cv2.LINE_AA)
        cv2.circle(col, (cur_x, cur_y), 6, (255, 255, 255), 1, cv2.LINE_AA)
        col = pil_text(col, ((px0 + px1) // 2, 504), f"Tubelet Time t = {t_float:.1f} / 7.0", size=11, color=(71, 85, 105), anchor="mm")
        return col

    # Generate 32 smooth steps over 16 source frames (2 sub-steps per frame) and loop 2x -> 64 frames
    steps_32 = []
    for s in range(32):
        f_idx = s // 2
        t_float = min(7.0, (s / 31.0) * 7.0)
        t0 = int(math.floor(t_float))
        t1 = min(7, t0 + 1)
        alpha_t = t_float - t0

        g_attn = (1.0 - alpha_t) * g_sp[t0] + alpha_t * g_sp[t1]
        d_attn = (1.0 - alpha_t) * d_sp[t0] + alpha_t * d_sp[t1]

        l_col = draw_robot_col("Unitree Go2 (kine2go)", clips_g_name := cache["clips"][go2_idx]["clip_id"][:34], (2, 132, 199), g_frames[f_idx], g_attn, g_rt, t_float)
        r_col = draw_robot_col("DMC Quadruped (ExORL)", cache["clips"][dmc_idx]["clip_id"][:34], (234, 88, 12), d_frames[f_idx], d_attn, d_rt, t_float)

        # Center manifold with animated trails up to t_float
        center_frame = man_bg.copy()
        for traj, color, is_tri in [(g_traj, (2, 132, 199), False), (d_traj, (234, 88, 12), True)]:
            pts = [xy_to_px(traj[tt]) for tt in range(t0 + 1)]
            cur_pt = xy_to_px((1.0 - alpha_t) * traj[t0] + alpha_t * traj[t1])
            pts.append(cur_pt)
            for k in range(len(pts) - 1):
                cv2.line(center_frame, pts[k], pts[k + 1], color, 3, cv2.LINE_AA)
            if not is_tri:
                cv2.circle(center_frame, cur_pt, 9, color, -1, cv2.LINE_AA)
                cv2.circle(center_frame, cur_pt, 9, (15, 23, 42), 2, cv2.LINE_AA)
            else:
                tri = np.array([[cur_pt[0], cur_pt[1] - 10], [cur_pt[0] - 9, cur_pt[1] + 8], [cur_pt[0] + 9, cur_pt[1] + 8]], dtype=np.int32)
                cv2.fillPoly(center_frame, [tri], color, cv2.LINE_AA)
                cv2.polylines(center_frame, [tri], True, (15, 23, 42), 2, cv2.LINE_AA)

        c_col = np.full((518, col_c, 3), (242, 245, 250), dtype=np.uint8)
        c_col[14 : 14 + man_h, 10 : 10 + man_w] = center_frame

        body = np.hstack([l_col, c_col, r_col])
        hdr = np.full((46, w_tot, 3), (20, 26, 38), dtype=np.uint8)
        hdr = pil_text(hdr, (w_tot // 2, 23), f"{title_banner}   |   Playback Step {s+1}/32", size=17, color=(245, 248, 255), bold=True, anchor="mm")
        ftr = np.full((16, w_tot, 3), (242, 245, 250), dtype=np.uint8)
        full_f = np.vstack([hdr, body, ftr])
        steps_32.append(full_f)

    filmstrip_collector.append(steps_32[4])
    filmstrip_collector.append(steps_32[22])

    all_64 = steps_32 + steps_32  # 6.4s smooth loop @ 10 fps
    with av.open(str(out_mp4), mode="w") as container:
        try:
            stream = container.add_stream("libx264", rate=10)
            stream.options = {"crf": "18", "preset": "fast"}
        except Exception:
            stream = container.add_stream("mpeg4", rate=10)
        stream.width = w_tot
        stream.height = h_tot
        stream.pix_fmt = "yuv420p"
        for arr in all_64:
            fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    print("Saved unified playback MP4 ->", out_mp4, flush=True)


def main() -> None:
    t0 = time.time()
    cache = load_or_build_demo_cache()
    save_mask_check_png(cache)

    _, res_pack = train_unified_model(cache)
    metrics = res_pack["metrics"]
    eval_b = res_pack["eval"]
    print("\n=== Cross-Robot Unified M4-v2 Metrics ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)

    # Fit shared 2D PCA across all held-out test per-tubelet u_ev [N_te*8, 128]
    te_all = eval_b["te_all"]
    uev_flat = eval_b["uev_te"].reshape(-1, 128)
    pca_mean = uev_flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(uev_flat - pca_mean, full_matrices=False)
    pca_vt = vt[:2]
    cloud_xy = (uev_flat - pca_mean) @ pca_vt.T
    cloud_r = eval_b["rt_te"].reshape(-1)
    cloud_dom = np.repeat(np.array([cache["clips"][i]["robot_domain"] for i in te_all]), 8)

    # Pick representative held-out clips for the two demo MP4s
    go2_pos_idx = eval_b["go2_te_pos"][0]
    dmc_pos_idx = eval_b["dmc_te_pos"][0]
    dmc_neg_idx = eval_b["dmc_te_neg"][-1]

    filmstrips: List[np.ndarray] = []
    render_playback_video(
        MP4_GOOD_PAIR,
        "Demo 1: Cross-Robot Smooth Locomotion Alignment (Held-Out Go2 Smooth vs DMC Smooth)",
        go2_pos_idx,
        dmc_pos_idx,
        cache,
        eval_b,
        pca_mean,
        pca_vt,
        cloud_xy,
        cloud_r,
        cloud_dom,
        filmstrips,
    )
    render_playback_video(
        MP4_GOOD_VS_FLAIL,
        "Demo 2: Cross-Robot Quality Contrast (Held-Out Go2 Smooth vs DMC Jittery/Low-Smooth)",
        go2_pos_idx,
        dmc_neg_idx,
        cache,
        eval_b,
        pca_mean,
        pca_vt,
        cloud_xy,
        cloud_r,
        cloud_dom,
        filmstrips,
    )

    # Save 4-panel filmstrip PNG (2 rows x 2 steps) scaled neatly for inspection
    top_strip = np.hstack([cv2.resize(filmstrips[0], (960, 435)), cv2.resize(filmstrips[1], (960, 435))])
    bot_strip = np.hstack([cv2.resize(filmstrips[2], (960, 435)), cv2.resize(filmstrips[3], (960, 435))])
    cv2.imwrite(str(FILMSTRIP_PNG), cv2.cvtColor(np.vstack([top_strip, bot_strip]), cv2.COLOR_RGB2BGR))
    print("Saved filmstrip PNG ->", FILMSTRIP_PNG, flush=True)

    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"All demo artifacts saved in {metrics['elapsed_sec']}s -> {METRICS_JSON}", flush=True)


if __name__ == "__main__":
    main()
