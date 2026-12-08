"""Visualize V-JEPA 2 [8, 16, 16, 1024] representations as spatiotemporal PCA pseudo-color videos."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import av
import cv2
import numpy as np

from vjepa_loader import VJEPAClipStore


OUT_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\pca_vis")
FPS = 8


def compute_clip_pca_rgb(tokens_fp16: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    """Compute top-3 SVD principal components of [8, 16, 16, 1024] tokens and map to [8, 16, 16, 3] RGB uint8."""
    t_dim, h_dim, w_dim, c_dim = tokens_fp16.shape
    x = tokens_fp16.astype(np.float32).reshape(-1, c_dim)  # [2048, 1024]
    x_centered = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_centered, full_matrices=False)
    total_var = float(np.sum(s ** 2)) + 1e-12
    var_ratios = [float((s[i] ** 2) / total_var) for i in range(3)]

    proj = u[:, :3] * s[:3]  # [2048, 3]
    rgb_norm = np.zeros_like(proj)
    for ch in range(3):
        col = proj[:, ch]
        # Deterministic sign convention so largest-magnitude element is positive
        if abs(col.min()) > abs(col.max()):
            col = -col
        lo = np.percentile(col, 2.0)
        hi = np.percentile(col, 98.0)
        if hi - lo < 1e-6:
            rgb_norm[:, ch] = 0.5
        else:
            rgb_norm[:, ch] = np.clip((col - lo) / (hi - lo), 0.0, 1.0)

    rgb_u8 = (rgb_norm.reshape(t_dim, h_dim, w_dim, 3) * 255.0).astype(np.uint8)
    return rgb_u8, var_ratios


def write_mp4_rgb(frames_rgb: np.ndarray, out_path: Path, fps: int = FPS) -> None:
    """Write [T, H, W, 3] uint8 RGB frames to MP4 using PyAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb.shape[1], frames_rgb.shape[2]
    with av.open(str(out_path), mode="w") as container:
        try:
            stream = container.add_stream("libx264", rate=fps)
            stream.options = {"crf": "18", "preset": "fast"}
        except Exception:
            stream = container.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for arr in frames_rgb:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def select_representative_clips(store: VJEPAClipStore) -> List[Tuple[str, dict]]:
    """Select 4 representative clips spanning quadruped & humanoid steady/transitional regimes."""
    exorl_rows = store.query(morphology_family="quadruped", source_dataset="ExORL_quadruped")
    exorl_rows.sort(key=lambda r: r["vjepa_changepoint_score"], reverse=True)
    quad_exorl = exorl_rows[len(exorl_rows) // 5]  # high-motion ExORL rollout

    kine_rows = store.query(morphology_family="quadruped", source_dataset="kine2go_perturbed")
    kine_pref = [r for r in kine_rows if "canter" in r["source_take"] or "trot" in r["source_take"]]
    kine_pool = kine_pref if kine_pref else kine_rows
    kine_pool.sort(key=lambda r: r["vjepa_changepoint_score"], reverse=True)
    quad_kine2go = kine_pool[len(kine_pool) // 4]

    hum_steady_rows = store.query(
        morphology_family="humanoid",
        regime="steady",
        style_group="agile_energetic",
        movement_code="FW",
    )
    if not hum_steady_rows:
        hum_steady_rows = store.query(morphology_family="humanoid", regime="steady", movement_code="FW")
    hum_steady_rows.sort(key=lambda r: r["vjepa_changepoint_score"], reverse=True)
    hum_steady = hum_steady_rows[len(hum_steady_rows) // 4]

    hum_trans_rows = store.query(morphology_family="humanoid", regime="transitional")
    hum_trans_rows.sort(key=lambda r: r["vjepa_changepoint_score"], reverse=True)
    hum_trans = hum_trans_rows[0]

    return [
        ("quad_exorl", quad_exorl),
        ("quad_kine2go", quad_kine2go),
        ("hum_steady", hum_steady),
        ("hum_trans", hum_trans),
    ]


def add_caption_bar(tile_rgb: np.ndarray, text: str) -> np.ndarray:
    """Draw a compact legible top-left label onto a 256x256 RGB tile."""
    out = tile_rgb.copy()
    cv2.rectangle(out, (0, 0), (len(text) * 7 + 10, 18), (20, 24, 32), -1)
    cv2.putText(out, text, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 248, 255), 1, cv2.LINE_AA)
    return out


def render_clip_visualization(tag: str, meta: dict, store: VJEPAClipStore) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Generate 768x256 side-by-side PCA video and return summary dict + original/pca frames."""
    item = store.get_clip(meta["clip_id"], decode_video=True)
    tokens_np = item["tokens"].cpu().numpy()  # [8, 16, 16, 1024]
    raw_frames = item["decoded_frames"]       # [16, H, W, 3] RGB

    pca_8_rgb, var_ratios = compute_clip_pca_rgb(tokens_np)
    pca_16_rgb = np.repeat(pca_8_rgb, 2, axis=0)  # [16, 16, 16, 3]

    orig_resized = np.zeros((16, 256, 256, 3), dtype=np.uint8)
    pca_nearest = np.zeros((16, 256, 256, 3), dtype=np.uint8)
    combined_frames = np.zeros((16, 256, 768, 3), dtype=np.uint8)

    for f_i in range(16):
        t_idx = f_i // 2
        orig = raw_frames[f_i]
        if orig.shape[0] != 256 or orig.shape[1] != 256:
            orig = cv2.resize(orig, (256, 256), interpolation=cv2.INTER_AREA)

        p_near = cv2.resize(pca_16_rgb[f_i], (256, 256), interpolation=cv2.INTER_NEAREST)
        p_cubic = cv2.resize(pca_16_rgb[f_i], (256, 256), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
        gray_rgb = np.stack([gray, gray, gray], axis=-1)
        overlay = np.clip(0.55 * p_cubic.astype(np.float32) + 0.45 * gray_rgb.astype(np.float32), 0, 255).astype(np.uint8)

        src_f = meta["sampled_frame_indices"][f_i]
        p_orig_lbl = add_caption_bar(orig, f"Orig f={src_f} (tok t={t_idx})")
        p_near_lbl = add_caption_bar(p_near, f"PCA 16x16 t={t_idx}")
        p_ovl_lbl = add_caption_bar(overlay, "PCA Overlay")

        orig_resized[f_i] = p_orig_lbl
        pca_nearest[f_i] = p_near_lbl
        combined_frames[f_i] = np.hstack([p_orig_lbl, p_near_lbl, p_ovl_lbl])

    out_mp4 = OUT_DIR / f"pca_{tag}_{meta['clip_id']}.mp4"
    write_mp4_rgb(combined_frames, out_mp4, fps=FPS)

    info = {
        "tag": tag,
        "clip_id": meta["clip_id"],
        "morphology_family": meta["morphology_family"],
        "source_dataset": meta["source_dataset"],
        "regime": meta["regime"],
        "style_hint_or_name": meta.get("style_hint_or_name"),
        "movement_code": meta.get("movement_code"),
        "vjepa_changepoint_score": meta["vjepa_changepoint_score"],
        "var_ratio_pc1": round(var_ratios[0], 5),
        "var_ratio_pc2": round(var_ratios[1], 5),
        "var_ratio_pc3": round(var_ratios[2], 5),
        "var_ratio_top3_sum": round(sum(var_ratios), 5),
        "mp4_out": str(out_mp4),
    }
    return info, orig_resized, pca_nearest


def build_overview_png(rows_data: List[Tuple[dict, np.ndarray, np.ndarray]], out_png: Path) -> None:
    """Create a 4x6 overview grid ([Orig, PCA] at frames t=0, 6, 12) with per-row metadata headers."""
    sample_frames = [0, 6, 12]
    row_blocks = []
    canvas_w = 256 * (2 * len(sample_frames))  # 1536

    for info, orig_seq, pca_seq in rows_data:
        header = np.full((28, canvas_w, 3), (26, 32, 44), dtype=np.uint8)
        hdr_text = (
            f"[{info['tag']}] {info['clip_id']} | {info['source_dataset']} ({info['regime']}) | "
            f"PC1={info['var_ratio_pc1']:.1%}, PC2={info['var_ratio_pc2']:.1%}, PC3={info['var_ratio_pc3']:.1%} "
            f"(Top3={info['var_ratio_top3_sum']:.1%}) | cp_score={info['vjepa_changepoint_score']:.4f}"
        )
        cv2.putText(header, hdr_text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 250), 1, cv2.LINE_AA)

        tiles = []
        for f_idx in sample_frames:
            tiles.append(orig_seq[f_idx])
            tiles.append(pca_seq[f_idx])
        row_img = np.hstack(tiles)
        row_blocks.append(header)
        row_blocks.append(row_img)

    full_rgb = np.vstack(row_blocks)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = VJEPAClipStore()
    try:
        selected = select_representative_clips(store)
        rows_data = []
        summary_list = []
        for tag, meta in selected:
            info, orig_seq, pca_seq = render_clip_visualization(tag, meta, store)
            rows_data.append((info, orig_seq, pca_seq))
            summary_list.append(info)

        overview_png = OUT_DIR / "vjepa_pca_overview.png"
        build_overview_png(rows_data, overview_png)

        summary_json = OUT_DIR / "pca_vis_summary.json"
        summary_json.write_text(json.dumps(summary_list, indent=2), encoding="utf-8")
        print(json.dumps(summary_list, indent=2))
        print("Overview PNG saved to:", overview_png)
    finally:
        store.close()


if __name__ == "__main__":
    main()
