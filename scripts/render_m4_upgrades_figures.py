"""Render 3 publication-quality figures illustrating M4 upgrades, masks/attention, and representation geometry."""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from run_bg_invariance_ablation import render_clip_three_bgs
from run_m4_upgrades_ablation import (
    EPOCHS,
    HALF_BS,
    OUT_JSON,
    UpgradedCrossAttnProbe,
    V2_CACHE,
    VARIANT_SPECS,
    render_wide_bgs_for_clip,
)


ABLA_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\bg_ablation")
FIG1_PNG = ABLA_DIR / "fig1_bg_variants_and_masks.png"
FIG2_PNG = ABLA_DIR / "fig2_attention_and_temporal_focus.png"
FIG3_PNG = ABLA_DIR / "fig3_rep_geometry_and_ablation.png"


def get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load clean Windows TrueType font with fallback."""
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def pil_text(img_rgb: np.ndarray, xy: Tuple[int, int], text: str, size: int = 16, color=(240, 244, 250), bold: bool = False, anchor: str = "lt") -> np.ndarray:
    """Draw crisp anti-aliased text on an RGB numpy array via PIL."""
    pil_im = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_im)
    draw.text(xy, text, font=get_font(size, bold=bold), fill=color, anchor=anchor)
    return np.array(pil_im, copy=True)


def extract_probe_attention(model: UpgradedCrossAttnProbe, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute r, h, spatial attention [B, 8, 16, 16], and temporal weights [B, 8] without modifying base module."""
    b = x.shape[0]
    with torch.inference_mode():
        x_f = x.float().reshape(b, 8, 256, 1024)
        z = model.in_drop(model.in_lin(model.in_norm(x_f)))

        def _attn_weights(z_seq: torch.Tensor, m_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            n, s, _ = z_seq.shape
            k = model.k_proj(z_seq).view(n, s, model.n_heads, model.head_dim).transpose(1, 2)
            v = model.v_proj(z_seq).view(n, s, model.n_heads, model.head_dim).transpose(1, 2)
            q = model.queries.unsqueeze(0).expand(n, -1, -1).view(n, model.n_queries, model.n_heads, model.head_dim).transpose(1, 2)
            logits = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(model.head_dim)
            if model.soft_mask:
                bias = torch.exp(model.log_gamma).clamp(max=20.0) * torch.log(m_seq.float().clamp(min=1e-3, max=1.0))
                logits = logits + bias[:, None, None, :]
            else:
                mb = m_seq.bool()
                valid = mb.any(dim=1, keepdim=True)
                ms = torch.where(valid, mb, torch.ones_like(mb))
                logits = logits.masked_fill(~ms[:, None, None, :], -1e4)
            attn = torch.softmax(logits, dim=-1)  # [N, H, K, S]
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(n, model.n_queries * model.d)
            return ctx, attn.mean(dim=(1, 2))  # [N, S]

        if model.factorized_st:
            u_flat, sp_attn = _attn_weights(z.reshape(b * 8, 256, model.d), mask.reshape(b * 8, 256))
            u = F.gelu(model.sp_merge(u_flat)).view(b, 8, model.d) + model.t_pos
            du = torch.zeros_like(u)
            du[:, 1:] = u[:, 1:] - u[:, :-1]
            t_feat = model.t_conv(torch.cat([u, du], dim=-1).transpose(1, 2)).transpose(1, 2) + u
            t_w = torch.softmax(model.t_attn(t_feat), dim=1).squeeze(-1)  # [B, 8]
            h = (t_feat * t_w.unsqueeze(-1)).sum(dim=1)
            sp_map = sp_attn.view(b, 8, 16, 16)
        else:
            ctx, sp_attn = _attn_weights(z.reshape(b, 2048, model.d), mask.reshape(b, 2048))
            h = model.out_proj(ctx)
            sp_map = sp_attn.view(b, 8, 16, 16)
            t_w = sp_map.sum(dim=(2, 3))  # [B, 8] implied temporal mass

        if model.sphere_spec_norm:
            h = F.normalize(h, dim=-1)
        return h, sp_map, t_w


def train_single_seed_r1(vname: str, clips: List[dict], train_idx: List[int], labels: torch.Tensor, tokens_gpu: Dict[str, torch.Tensor], hard_gpu: torch.Tensor, soft_gpu: torch.Tensor) -> UpgradedCrossAttnProbe:
    """Train seed 42 under R1_clean_same_bg for visualization."""
    spec = VARIANT_SPECS[vname]
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    device = torch.device("cuda")

    model = UpgradedCrossAttnProbe(
        factorized_st=spec["factorized_st"],
        soft_mask=spec["soft_mask"],
        sphere_spec_norm=spec["sphere_spec_norm"],
    ).to(device)

    masks = soft_gpu if spec["soft_mask"] else hard_gpu
    x_tr_pref = tokens_gpu["bg_A"][train_idx]
    m_tr = masks[train_idx]
    pos_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 1]
    neg_loc = [k for k, idx in enumerate(train_idx) if labels[idx].item() == 0]
    wide_pool = ["bg_A", "bg_B", "bg_B_wide_1", "bg_B_wide_2"] if spec["wide_bg"] else ["bg_A", "bg_B"]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    model.train()
    for _ in range(EPOCHS):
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

            m1, m2 = ("bg_A", "bg_B") if len(wide_pool) == 2 else rng.sample(wide_pool, 2)
            r1, h1 = model(tokens_gpu[m1][g_sel], masks[g_sel])
            r2, h2 = model(tokens_gpu[m2][g_sel], masks[g_sel])
            if spec["sphere_spec_norm"]:
                loss_inv = F.mse_loss(h1, h2) + 0.5 * F.mse_loss(r1, r2) + 0.05 * (r1.mean() ** 2 + r2.mean() ** 2)
            else:
                loss_inv = F.mse_loss(h1, h2) + F.mse_loss(r1, r2)
            loss = loss + 1.0 * loss_inv
            if spec["infonce"]:
                z1, z2 = F.normalize(h1, dim=-1), F.normalize(h2, dim=-1)
                logits = (z1 @ z2.T) / 0.15
                tgt = torch.arange(len(sel), device=device)
                loss = loss + 0.35 * 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            loss.backward()
            opt.step()
    model.eval()
    return model


def make_overlay(map16: np.ndarray, base_rgb: np.ndarray, nearest: bool = False, alpha: float = 0.60) -> np.ndarray:
    """Overlay a [16,16] spatial weight/mask map onto [256,256,3] RGB."""
    norm = map16 / (float(map16.max()) + 1e-8)
    up = cv2.resize(norm.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)
    up_u8 = np.clip(up * 255.0, 0, 255).astype(np.uint8)
    cmap_rgb = cv2.cvtColor(cv2.applyColorMap(up_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return np.clip(alpha * cmap_rgb.astype(np.float32) + (1.0 - alpha) * base_rgb.astype(np.float32), 0, 255).astype(np.uint8)


def render_fig1(selected_idx: List[int], clips: List[dict], frames_rgb: Dict[int, dict], soft_np: np.ndarray, noisy_hard_np: np.ndarray) -> None:
    """Render Fig 1: Background randomization spectrum & Soft vs Noisy foreground masks."""
    titles = [
        "1. bg_A (Default)",
        "2. bg_B_wide_1 (U1)",
        "3. bg_B_wide_2 (U1)",
        "4. bg_C_ood (Unseen)",
        "5. U3 Soft FG Mask",
        "6. Noisy Mask (Shift+30% Drop)",
    ]
    w_all = 256 * 6
    rows = []
    hdr = np.full((34, w_all, 3), (22, 27, 38), dtype=np.uint8)
    for ci, t in enumerate(titles):
        hdr = pil_text(hdr, (ci * 256 + 128, 17), t, size=15, color=(240, 245, 255), bold=True, anchor="mm")
    rows.append(hdr)

    f_vis = 6  # frame 6 -> tubelet t=3 (mid-stride pose)
    t_vis = 3
    for idx in selected_idx:
        c = clips[idx]
        lbl = "Preferred" if c["pref_label"] == 1 else "Suboptimal"
        sub = np.full((28, w_all, 3), (38, 46, 62), dtype=np.uint8)
        sub = pil_text(
            sub,
            (12, 14),
            f"Held-out Test Clip: {c['clip_id']} | style_group={c['style_group']} ({lbl}) | regime={c['regime']}",
            size=14,
            color=(230, 238, 250),
            bold=False,
            anchor="lm",
        )
        rows.append(sub)

        fr_d = frames_rgb[idx]
        soft_ov = make_overlay(soft_np[idx, t_vis], fr_d["bg_A"][f_vis], nearest=True, alpha=0.58)
        # Highlight dropped vs kept noisy patches crisply
        noisy_ov = make_overlay(noisy_hard_np[idx, t_vis].astype(np.float32), fr_d["bg_A"][f_vis], nearest=True, alpha=0.62)

        row_tiles = np.hstack([
            fr_d["bg_A"][f_vis],
            fr_d["bg_B_wide_1"][f_vis],
            fr_d["bg_B_wide_2"][f_vis],
            fr_d["bg_C_ood"][f_vis],
            soft_ov,
            noisy_ov,
        ])
        rows.append(row_tiles)

    out_rgb = np.vstack(rows)
    cv2.imwrite(str(FIG1_PNG), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
    print("Saved Fig 1 ->", FIG1_PNG, flush=True)


def render_fig2(
    selected_idx: List[int],
    clips: List[dict],
    frames_rgb: Dict[int, dict],
    tokens_gpu: Dict[str, torch.Tensor],
    hard_gpu: torch.Tensor,
    soft_gpu: torch.Tensor,
    noisy_hard_gpu: torch.Tensor,
    soft_noisy_gpu: torch.Tensor,
    m_v0: UpgradedCrossAttnProbe,
    m_v4: UpgradedCrossAttnProbe,
    m_v5: UpgradedCrossAttnProbe,
) -> None:
    """Render Fig 2: Spatial attention robustness under noisy masks + U2 temporal attention profile."""
    col_titles = [
        "1. Unseen bg_C_ood",
        "2. V0 HardMask (Clean)",
        "3. V0 HardMask (Noisy)",
        "4. V4 M4-v2 Soft (Noisy)",
        "5. V5 +InfoNCE Soft (Noisy)",
    ]
    w_all = 256 * 5  # 1280
    rows = []
    hdr = np.full((34, w_all, 3), (22, 27, 38), dtype=np.uint8)
    for ci, t in enumerate(col_titles):
        hdr = pil_text(hdr, (ci * 256 + 128, 17), t, size=15, color=(240, 245, 255), bold=True, anchor="mm")
    rows.append(hdr)

    f_vis = 6
    t_vis = 3
    for idx in selected_idx:
        c = clips[idx]
        x_c = tokens_gpu["bg_C_ood"][idx : idx + 1]
        _, sp_v0_clean, _ = extract_probe_attention(m_v0, x_c, hard_gpu[idx : idx + 1])
        _, sp_v0_noisy, _ = extract_probe_attention(m_v0, x_c, noisy_hard_gpu[idx : idx + 1])
        _, sp_v4_noisy, tw_v4 = extract_probe_attention(m_v4, x_c, soft_noisy_gpu[idx : idx + 1])
        _, sp_v5_noisy, tw_v5 = extract_probe_attention(m_v5, x_c, soft_noisy_gpu[idx : idx + 1])

        lbl = "Preferred" if c["pref_label"] == 1 else "Suboptimal"
        sub = np.full((28, w_all, 3), (38, 46, 62), dtype=np.uint8)
        sub = pil_text(
            sub,
            (12, 14),
            f"Spatial & Temporal Readout on Unseen bg_C_ood: {c['clip_id']} ({c['style_group']} | {lbl} | {c['regime']})",
            size=14,
            color=(230, 238, 250),
            anchor="lm",
        )
        rows.append(sub)

        base_c = frames_rgb[idx]["bg_C_ood"][f_vis]
        spatial_row = np.hstack([
            base_c,
            make_overlay(sp_v0_clean[0, t_vis].cpu().numpy(), base_c),
            make_overlay(sp_v0_noisy[0, t_vis].cpu().numpy(), base_c),
            make_overlay(sp_v4_noisy[0, t_vis].cpu().numpy(), base_c),
            make_overlay(sp_v5_noisy[0, t_vis].cpu().numpy(), base_c),
        ])
        rows.append(spatial_row)

        # Temporal strip: 8 thumbnails (160x160) + aligned U2 temporal attention bar chart below (1280x110)
        thumbs = [cv2.resize(frames_rgb[idx]["bg_C_ood"][2 * t], (160, 160), interpolation=cv2.INTER_AREA) for t in range(8)]
        for t in range(8):
            cv2.rectangle(thumbs[t], (2, 2), (48, 22), (20, 24, 34), -1)
            thumbs[t] = pil_text(thumbs[t], (6, 12), f"t={t}", size=12, color=(245, 248, 255), bold=True, anchor="lm")
        thumb_row = np.hstack(thumbs)
        rows.append(thumb_row)

        bar_panel = np.full((108, w_all, 3), (247, 249, 252), dtype=np.uint8)
        cv2.line(bar_panel, (0, 0), (w_all, 0), (205, 212, 224), 2)
        tw4 = tw_v4[0].cpu().numpy()
        tw5 = tw_v5[0].cpu().numpy()
        max_w = max(float(tw4.max()), float(tw5.max()), 0.28)
        bar_panel = pil_text(bar_panel, (12, 14), "U2 Temporal Weights:  V4 (Blue) vs V5+InfoNCE (Orange)", size=13, color=(30, 41, 59), bold=True, anchor="lm")

        base_y = 88
        max_h = 56
        for t in range(8):
            cx = t * 160 + 80
            h4 = int(round((tw4[t] / max_w) * max_h))
            h5 = int(round((tw5[t] / max_w) * max_h))
            cv2.rectangle(bar_panel, (cx - 28, base_y - h4), (cx - 4, base_y), (37, 99, 235), -1)
            cv2.rectangle(bar_panel, (cx + 4, base_y - h5), (cx + 28, base_y), (234, 88, 12), -1)
            cv2.line(bar_panel, (cx - 40, base_y), (cx + 40, base_y), (148, 163, 184), 1)
            bar_panel = pil_text(bar_panel, (cx - 16, base_y + 10), f"{tw4[t]:.2f}", size=11, color=(30, 64, 175), anchor="mm")
            bar_panel = pil_text(bar_panel, (cx + 16, base_y + 10), f"{tw5[t]:.2f}", size=11, color=(154, 52, 18), anchor="mm")
        rows.append(bar_panel)

    out_rgb = np.vstack(rows)
    cv2.imwrite(str(FIG2_PNG), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
    print("Saved Fig 2 ->", FIG2_PNG, flush=True)


def _draw_pca_scatter(
    title: str,
    subtitle: str,
    emb_a: np.ndarray,
    emb_c: np.ndarray,
    labels_te: np.ndarray,
    panel_w: int = 530,
    panel_h: int = 440,
) -> np.ndarray:
    """Draw 2D PCA scatter comparing bg_A (circle) -> bg_C_ood (triangle) pairs across 32 test clips."""
    canvas = np.full((panel_h, panel_w, 3), (252, 253, 255), dtype=np.uint8)
    cv2.rectangle(canvas, (1, 1), (panel_w - 2, panel_h - 2), (210, 218, 230), 2)

    both = np.vstack([emb_a, emb_c])
    both_c = both - both.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(both_c, full_matrices=False)
    coords = both_c @ vt[:2].T
    xa, xc = coords[: len(emb_a)], coords[len(emb_a) :]

    pad_l, pad_r, pad_t, pad_b = 45, 30, 68, 42
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
    span_x = max(xmax - xmin, 1e-4) * 1.16
    span_y = max(ymax - ymin, 1e-4) * 1.16
    mid_x, mid_y = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    def to_px(pt: np.ndarray) -> Tuple[int, int]:
        nx = (pt[0] - (mid_x - 0.5 * span_x)) / span_x
        ny = (pt[1] - (mid_y - 0.5 * span_y)) / span_y
        px = int(round(pad_l + nx * plot_w))
        py = int(round(pad_t + (1.0 - ny) * plot_h))
        return px, py

    # Subtle frame & origin crosshairs
    cv2.rectangle(canvas, (pad_l, pad_t), (panel_w - pad_r, panel_h - pad_b), (226, 232, 240), 1)
    ox, oy = to_px(np.array([0.0, 0.0]))
    if pad_l <= ox <= panel_w - pad_r:
        cv2.line(canvas, (ox, pad_t), (ox, panel_h - pad_b), (236, 240, 246), 1)
    if pad_t <= oy <= panel_h - pad_b:
        cv2.line(canvas, (pad_l, oy), (panel_w - pad_r, oy), (236, 240, 246), 1)

    # Connector lines (bg_A -> bg_C_ood shift per clip)
    for i in range(len(xa)):
        p1, p2 = to_px(xa[i]), to_px(xc[i])
        cv2.line(canvas, p1, p2, (175, 184, 198), 1, cv2.LINE_AA)

    for i in range(len(xa)):
        col = (37, 99, 235) if labels_te[i] == 1 else (234, 88, 12)  # Blue=Preferred, Orange=Suboptimal
        p1, p2 = to_px(xa[i]), to_px(xc[i])
        cv2.circle(canvas, p1, 6, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 6, (255, 255, 255), 1, cv2.LINE_AA)
        tri = np.array([[p2[0], p2[1] - 6], [p2[0] - 6, p2[1] + 5], [p2[0] + 6, p2[1] + 5]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], col, cv2.LINE_AA)
        cv2.polylines(canvas, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

    canvas = pil_text(canvas, (panel_w // 2, 18), title, size=16, color=(15, 23, 42), bold=True, anchor="mm")
    canvas = pil_text(canvas, (panel_w // 2, 42), subtitle, size=13, color=(71, 85, 105), bold=False, anchor="mm")
    canvas = pil_text(canvas, (panel_w // 2, panel_h - 18), "Circle: bg_A   Triangle: bg_C_ood (Unseen)   Line: Cross-BG Shift", size=12, color=(100, 116, 139), anchor="mm")
    return canvas


def _draw_grouped_bars(
    title: str,
    groups: List[str],
    series_names: List[str],
    values: np.ndarray,
    colors: List[Tuple[int, int, int]],
    y_max: float = 105.0,
    is_pct: bool = True,
    panel_w: int = 805,
    panel_h: int = 440,
) -> np.ndarray:
    """Draw a clean grouped bar chart with direct numeric labels on top of every bar."""
    canvas = np.full((panel_h, panel_w, 3), (252, 253, 255), dtype=np.uint8)
    cv2.rectangle(canvas, (1, 1), (panel_w - 2, panel_h - 2), (210, 218, 230), 2)
    canvas = pil_text(canvas, (panel_w // 2, 22), title, size=17, color=(15, 23, 42), bold=True, anchor="mm")

    pad_l, pad_r, pad_t, pad_b = 58, 24, 72, 62
    pw = panel_w - pad_l - pad_r
    ph = panel_h - pad_t - pad_b
    base_y = panel_h - pad_b

    # Legend
    lx = 60
    for si, sname in enumerate(series_names):
        cv2.rectangle(canvas, (lx, 44), (lx + 16, 56), colors[si], -1)
        canvas = pil_text(canvas, (lx + 22, 50), sname, size=13, color=(30, 41, 59), anchor="lm")
        lx += len(sname) * 8 + 48

    # Y gridlines
    ticks = [0, 25, 50, 75, 100] if is_pct else [0, 25, 50, 75, 100]
    for tk in ticks:
        y = int(round(base_y - (tk / y_max) * ph))
        cv2.line(canvas, (pad_l, y), (panel_w - pad_r, y), (230, 236, 244), 1)
        canvas = pil_text(canvas, (pad_l - 8, y), f"{tk}%", size=12, color=(100, 116, 139), anchor="rm")
    cv2.line(canvas, (pad_l, base_y), (panel_w - pad_r, base_y), (148, 163, 184), 2)

    n_g, n_s = values.shape
    group_w = pw / n_g
    bar_w = int(min(30, (group_w * 0.72) / n_s))
    total_bars_w = n_s * bar_w + (n_s - 1) * 4

    for gi, gname in enumerate(groups):
        gx0 = int(round(pad_l + gi * group_w + (group_w - total_bars_w) * 0.5))
        for si in range(n_s):
            val = float(values[gi, si])
            bh = int(round((val / y_max) * ph))
            x1 = gx0 + si * (bar_w + 4)
            x2 = x1 + bar_w
            cv2.rectangle(canvas, (x1, base_y - bh), (x2, base_y), colors[si], -1)
            canvas = pil_text(canvas, ((x1 + x2) // 2, base_y - bh - 9), f"{val:.1f}", size=10, color=(30, 41, 59), bold=True, anchor="mm")
        canvas = pil_text(canvas, (int(round(pad_l + (gi + 0.5) * group_w)), base_y + 22), gname, size=13, color=(15, 23, 42), bold=True, anchor="mm")

    return canvas


def render_fig3(
    test_idx: List[int],
    labels: torch.Tensor,
    tokens_gpu: Dict[str, torch.Tensor],
    hard_gpu: torch.Tensor,
    soft_gpu: torch.Tensor,
    m_v4: UpgradedCrossAttnProbe,
    m_v5: UpgradedCrossAttnProbe,
) -> None:
    """Render Fig 3: Representation geometry PCA (collapse vs InfoNCE) + ablation summary bar charts."""
    res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    labels_te = labels[test_idx].numpy()

    def get_raw_global(mode: str) -> np.ndarray:
        v = tokens_gpu[mode][test_idx].float().mean(dim=(1, 2, 3))
        return F.normalize(v, dim=-1).cpu().numpy()

    def get_model_h(mod: UpgradedCrossAttnProbe, mode: str) -> np.ndarray:
        outs = []
        for s in range(0, len(test_idx), 16):
            sub = test_idx[s : s + 16]
            h, _, _ = extract_probe_attention(mod, tokens_gpu[mode][sub], soft_gpu[sub])
            outs.append(F.normalize(h, dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    raw_a, raw_c = get_raw_global("bg_A"), get_raw_global("bg_C_ood")
    v4_a, v4_c = get_model_h(m_v4, "bg_A"), get_model_h(m_v4, "bg_C_ood")
    v5_a, v5_c = get_model_h(m_v5, "bg_A"), get_model_h(m_v5, "bg_C_ood")

    rb = res["raw_baselines"]["Raw_GlobalMean_1024"]
    v4_r1 = res["regimes"]["R1_clean_same_bg"]["V4_M4v2_Combined"]
    v5_r1 = res["regimes"]["R1_clean_same_bg"]["V5_M4v2_GeneralRep_InfoNCE"]

    p1 = _draw_pca_scatter(
        "Raw GlobalMean (1024-d V-JEPA 2)",
        f"SNR={rb['h_motion_to_bg_snr']:.2f} | Ret={rb['h_top1_ret_A_to_C_ood']*100:.1f}% | EffRank={rb['h_effective_rank']:.2f}",
        raw_a, raw_c, labels_te,
    )
    p2 = _draw_pca_scatter(
        "V4 M4-v2 (Pref Only -> 1D Collapse)",
        f"SNR={v4_r1['h_motion_to_bg_snr']['mean']:.2f} | Ret={v4_r1['h_top1_ret_A_to_C_ood']['mean']*100:.1f}% | EffRank={v4_r1['h_effective_rank']['mean']:.2f}",
        v4_a, v4_c, labels_te,
    )
    p3 = _draw_pca_scatter(
        "V5 M4-v2 + InfoNCE (General 128-d Rep)",
        f"SNR={v5_r1['h_motion_to_bg_snr']['mean']:.2f} | Ret={v5_r1['h_top1_ret_A_to_C_ood']['mean']*100:.1f}% | EffRank={v5_r1['h_effective_rank']['mean']:.2f}",
        v5_a, v5_c, labels_te,
    )

    # Bottom charts
    short_names = ["V0 Base", "V1 +U1", "V2 +U2", "V3 +U3", "V4 M4v2", "V5 +NCE"]
    vkeys = ["V0_M4_Base", "V1_U1_WideRand_Norm", "V2_U2_Factorized_ST", "V3_U3_SoftMask", "V4_M4v2_Combined", "V5_M4v2_GeneralRep_InfoNCE"]
    vals_pref = np.array([
        [
            res["regimes"]["R1_clean_same_bg"][vk]["acc_bgC_ood"]["mean"] * 100.0,
            res["regimes"]["R2_spurious_bg_shortcut"][vk]["acc_swapped_B_vs_A"]["mean"] * 100.0,
            res["regimes"]["R1_clean_same_bg"][vk]["acc_noisy_mask_ood"]["mean"] * 100.0,
            (1.0 - res["regimes"]["R1_clean_same_bg"][vk]["norm_score_drift_A_C"]["mean"]) * 100.0,
        ]
        for vk in vkeys
    ])
    b_left = _draw_grouped_bars(
        "Preference Stability Across V0-V5 (% | Higher is Better)",
        short_names,
        ["R1 OOD (bgC)", "R2 Swap (B vs A)", "NoisyMask OOD", "1 - Drift (Score Stability)"],
        vals_pref,
        [(37, 99, 235), (16, 185, 129), (245, 158, 11), (139, 92, 246)],
    )

    rep_groups = ["Raw Global", "Raw FGMask", "V4 (No NCE)", "V5 (+InfoNCE)"]
    rfg = res["raw_baselines"]["Raw_FGMaskedMean_1024"]
    vals_rep = np.array([
        [rb["h_top1_ret_A_to_C_ood"] * 100.0, rb["h_linear_probe_mv_ood"] * 100.0, min(100.0, rb["h_motion_to_bg_snr"] * 5.0)],
        [rfg["h_top1_ret_A_to_C_ood"] * 100.0, rfg["h_linear_probe_mv_ood"] * 100.0, min(100.0, rfg["h_motion_to_bg_snr"] * 5.0)],
        [v4_r1["h_top1_ret_A_to_C_ood"]["mean"] * 100.0, v4_r1["h_linear_probe_mv_ood"]["mean"] * 100.0, min(100.0, v4_r1["h_motion_to_bg_snr"]["mean"] * 5.0)],
        [v5_r1["h_top1_ret_A_to_C_ood"]["mean"] * 100.0, v5_r1["h_linear_probe_mv_ood"]["mean"] * 100.0, min(100.0, v5_r1["h_motion_to_bg_snr"]["mean"] * 5.0)],
    ])
    b_right = _draw_grouped_bars(
        "General Low-Dim Representation Evaluation (Test@bg_C_ood)",
        rep_groups,
        ["Top-1 Ret A->C (%)", "4-Way Dir Probe (%)", "Motion/BG SNR (x5 Scale)"],
        vals_rep,
        [(14, 165, 233), (234, 88, 12), (20, 184, 166)],
    )

    # Assemble 1680 x 960 dashboard
    dash_w = 1680
    top_gap = 20
    top_row = np.hstack([p1, np.full((440, top_gap, 3), (242, 245, 250), dtype=np.uint8), p2, np.full((440, top_gap, 3), (242, 245, 250), dtype=np.uint8), p3])
    bot_gap = 20
    bot_row = np.hstack([b_left, np.full((440, bot_gap, 3), (242, 245, 250), dtype=np.uint8), b_right])

    # Pad rows cleanly to dash_w=1680
    def pad_w(arr: np.ndarray) -> np.ndarray:
        diff = dash_w - arr.shape[1]
        left = diff // 2
        right = diff - left
        return np.hstack([
            np.full((arr.shape[0], left, 3), (242, 245, 250), dtype=np.uint8),
            arr,
            np.full((arr.shape[0], right, 3), (242, 245, 250), dtype=np.uint8),
        ])

    header = np.full((46, dash_w, 3), (22, 27, 38), dtype=np.uint8)
    header = pil_text(
        header,
        (dash_w // 2, 23),
        "PLUSD V-JEPA 2 M4-v2 Upgrades: Preference Stability vs General Low-Dim Representation Geometry",
        size=19,
        color=(245, 248, 255),
        bold=True,
        anchor="mm",
    )
    spacer = np.full((18, dash_w, 3), (242, 245, 250), dtype=np.uint8)
    full = np.vstack([header, spacer, pad_w(top_row), spacer, pad_w(bot_row), spacer])
    cv2.imwrite(str(FIG3_PNG), cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
    print("Saved Fig 3 ->", FIG3_PNG, flush=True)


def main() -> None:
    cache = torch.load(V2_CACHE, map_location="cpu", weights_only=False)
    clips = cache["clips"]
    train_idx = [i for i, c in enumerate(clips) if c["split"] == "train"]
    test_idx = [i for i, c in enumerate(clips) if c["split"] == "test"]
    labels = torch.tensor([c["pref_label"] for c in clips], dtype=torch.long)

    # Pick 1 crisp Preferred clip & 1 Transitional/Suboptimal test clip
    pos_te = [i for i in test_idx if clips[i]["pref_label"] == 1]
    neg_tr_te = [i for i in test_idx if clips[i]["pref_label"] == 0 and clips[i]["regime"] == "transitional"]
    neg_te = neg_tr_te if neg_tr_te else [i for i in test_idx if clips[i]["pref_label"] == 0]
    selected_idx = [pos_te[0], neg_te[0]]

    bvh_cache: dict = {}
    frames_rgb: Dict[int, dict] = {}
    for idx in selected_idx:
        v_base, _ = render_clip_three_bgs(clips[idx], bvh_cache)
        v_wide = render_wide_bgs_for_clip(clips[idx], bvh_cache)
        frames_rgb[idx] = {**v_base, **v_wide}

    soft_np = cache["soft_masks"].numpy()
    noisy_hard_np = cache["noisy_hard_masks"].numpy()
    render_fig1(selected_idx, clips, frames_rgb, soft_np, noisy_hard_np)

    device = torch.device("cuda")
    tokens_gpu = {k: v.to(device) for k, v in cache["tokens"].items()}
    hard_gpu = cache["hard_masks"].to(device)
    soft_gpu = cache["soft_masks"].to(device)
    noisy_hard_gpu = cache["noisy_hard_masks"].to(device)
    soft_noisy_gpu = cache["soft_noisy_masks"].to(device)

    m_v0 = train_single_seed_r1("V0_M4_Base", clips, train_idx, labels, tokens_gpu, hard_gpu, soft_gpu)
    m_v4 = train_single_seed_r1("V4_M4v2_Combined", clips, train_idx, labels, tokens_gpu, hard_gpu, soft_gpu)
    m_v5 = train_single_seed_r1("V5_M4v2_GeneralRep_InfoNCE", clips, train_idx, labels, tokens_gpu, hard_gpu, soft_gpu)

    render_fig2(selected_idx, clips, frames_rgb, tokens_gpu, hard_gpu, soft_gpu, noisy_hard_gpu, soft_noisy_gpu, m_v0, m_v4, m_v5)
    render_fig3(test_idx, labels, tokens_gpu, hard_gpu, soft_gpu, m_v4, m_v5)


if __name__ == "__main__":
    main()
