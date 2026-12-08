"""Extract V-JEPA 2 spatiotemporal representations and build frame-to-token indices."""

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoVideoProcessor


MODEL_DIR = Path(r"d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256")
QUAD_MANIFEST = Path(r"d:\CursorRepos\PLUSD\data\manifests\quadruped_index.jsonl")
HUM_MANIFEST = Path(r"d:\CursorRepos\PLUSD\data\manifests\humanoid_rendered_clips.jsonl")

CACHE_ROOT = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache")
SHARDS_ROOT = CACHE_ROOT / "shards"
SUMMARIES_ROOT = CACHE_ROOT / "summaries"
SQLITE_PATH = CACHE_ROOT / "vjepa_clip_index.sqlite"

CLIP_FRAMES = 16
SHARD_SIZE = 64
BATCH_SIZE = 8


def probe_video_info(mp4_path: Path) -> Tuple[int, float]:
    """Return exact decoded frame count and nominal FPS using PyAV."""
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        n_frames = int(stream.frames) if stream.frames and stream.frames > 0 else 0
        if n_frames <= 0:
            n_frames = sum(1 for _ in container.decode(video=0))
    return n_frames, fps


def read_video_frames_rgb(mp4_path: Path, target_indices: List[int]) -> np.ndarray:
    """Decode exact target_indices from mp4_path into [K, H, W, 3] uint8 RGB."""
    wanted = set(target_indices)
    max_idx = max(target_indices)
    decoded: Dict[int, np.ndarray] = {}

    with av.open(str(mp4_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                decoded[idx] = frame.to_ndarray(format="rgb24")
            if idx >= max_idx and len(decoded) == len(wanted):
                break

    if len(decoded) != len(wanted):
        # Fallback if container stream reported slightly more frames than decodable packets
        available = sorted(decoded.keys())
        if not available:
            raise RuntimeError(f"Decoded 0 frames from {mp4_path}")
        frames = [decoded[min(available, key=lambda x: abs(x - t))] for t in target_indices]
    else:
        frames = [decoded[t] for t in target_indices]
    return np.stack(frames, axis=0)


def collect_quadruped_clips() -> List[dict]:
    """Build quadruped clip extraction schedule from quadruped_index.jsonl."""
    rows = [json.loads(line) for line in QUAD_MANIFEST.open("r", encoding="utf-8")]
    clips: List[dict] = []

    for row in tqdm(rows, desc="Scanning quadruped MP4s"):
        if not row.get("included_in_usd_pool") or row.get("split") == "excluded":
            continue
        ds = row.get("source_dataset")

        if ds == "ExORL_quadruped" and row.get("modality") == "rgb_mp4":
            mp4_path = Path(row["organized_path"])
            n_frames, fps = probe_video_info(mp4_path)
            skip_head = 20 if n_frames > 212 else 0
            usable = n_frames - skip_head
            span = 32  # 16 frames at stride 2
            stride = 2
            n_clips = min(6, max(1, usable // span))
            avail_starts = max(0, usable - span)
            starts = (
                np.linspace(skip_head, skip_head + avail_starts, n_clips, dtype=int).tolist()
                if n_clips > 1
                else [skip_head]
            )
            for w_idx, w_start in enumerate(starts):
                indices = [min(n_frames - 1, int(w_start + i * stride)) for i in range(CLIP_FRAMES)]
                clips.append({
                    "clip_id": f"q_exorl_{row['source_take']}_w{w_idx:02d}",
                    "morphology_family": "quadruped",
                    "source_dataset": ds,
                    "embodiment": row["embodiment"],
                    "source_take": row["source_take"],
                    "split": row["split"],
                    "regime": row["regime"],
                    "style_hint_or_name": row.get("style_hint", ""),
                    "style_group": "exorl_unsupervised",
                    "movement_code": row.get("style_hint", ""),
                    "quality_tier": row.get("quality_tier", ""),
                    "mp4_path": str(mp4_path),
                    "source_bvh_path": None,
                    "video_fps": round(fps, 3),
                    "sampled_frame_indices": indices,
                    "source_bvh_sampled_frames": None,
                })

        elif ds == "kine2go_perturbed" and row.get("has_mp4"):
            mp4_path = Path(row["organized_path"]) / "traj.mp4"
            if not mp4_path.exists():
                continue
            n_frames, fps = probe_video_info(mp4_path)
            target_sec_frames = max(CLIP_FRAMES, int(round(1.5 * fps)))
            stride = max(1, target_sec_frames // CLIP_FRAMES)
            span = (CLIP_FRAMES - 1) * stride + 1
            if n_frames < CLIP_FRAMES:
                indices = np.linspace(0, max(0, n_frames - 1), CLIP_FRAMES, dtype=int).tolist()
                windows = [indices]
            elif n_frames < span:
                indices = np.linspace(0, n_frames - 1, CLIP_FRAMES, dtype=int).tolist()
                windows = [indices]
            else:
                n_clips = min(3, max(1, n_frames // span))
                avail = max(0, n_frames - span)
                starts = (
                    np.linspace(0, avail, n_clips, dtype=int).tolist()
                    if n_clips > 1
                    else [0]
                )
                windows = [[int(ws + i * stride) for i in range(CLIP_FRAMES)] for ws in starts]

            traj_name = Path(row["organized_path"]).name
            for w_idx, indices in enumerate(windows):
                clips.append({
                    "clip_id": f"q_kine2go_{row['source_take']}_{traj_name}_w{w_idx:02d}",
                    "morphology_family": "quadruped",
                    "source_dataset": ds,
                    "embodiment": row["embodiment"],
                    "source_take": row["source_take"],
                    "split": row["split"],
                    "regime": row["regime"],
                    "style_hint_or_name": row.get("style_hint", ""),
                    "style_group": "go2_perturbed_rollout",
                    "movement_code": traj_name,
                    "quality_tier": row.get("quality_tier", ""),
                    "mp4_path": str(mp4_path),
                    "source_bvh_path": None,
                    "video_fps": round(fps, 3),
                    "sampled_frame_indices": indices,
                    "source_bvh_sampled_frames": None,
                })

    return clips


def collect_humanoid_clips() -> List[dict]:
    """Load rendered 100STYLE Dual-View clips with strict anti-leakage checks."""
    clips: List[dict] = []
    with HUM_MANIFEST.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if not row.get("included_in_usd_pool"):
                raise ValueError(f"Non-USD-pool humanoid clip detected: {row.get('clip_id')}")
            if "g1" in str(row.get("embodiment", "")).lower() or row.get("split") == "held_out_target_eval_only":
                raise ValueError(f"Held-out G1 quarantine leakage detected: {row.get('clip_id')}")
            clips.append({
                "clip_id": row["clip_id"],
                "morphology_family": "humanoid",
                "source_dataset": row["source_dataset"],
                "embodiment": row["embodiment"],
                "source_take": row["source_take"],
                "split": row["split"],
                "regime": row["regime"],
                "style_hint_or_name": row["style_name"],
                "style_group": row["style_group"],
                "movement_code": row["movement_code"],
                "quality_tier": row["quality_tier"],
                "mp4_path": row["mp4_path"],
                "source_bvh_path": row["source_bvh_path"],
                "video_fps": row["render_fps"],
                "sampled_frame_indices": row["sampled_frame_indices"],
                "source_bvh_sampled_frames": row["source_bvh_sampled_frames"],
            })
    return clips


def compute_temporal_metrics(temporal_mean_fp32: np.ndarray) -> Tuple[float, float, float, int]:
    """Compute changepoint & smoothness scores from [8, 1024] FP32 temporal embeddings."""
    norms = np.linalg.norm(temporal_mean_fp32, axis=-1, keepdims=True)
    z = temporal_mean_fp32 / np.maximum(norms, 1e-8)
    cos_sim = np.sum(z[:-1] * z[1:], axis=-1)  # [7]
    dists = 1.0 - cos_sim
    return (
        float(np.max(dists)),
        float(np.mean(dists)),
        float(np.mean(cos_sim)),
        int(np.argmax(dists)),
    )


def extract_morphology(
    morphology: str,
    clips: List[dict],
    processor: AutoVideoProcessor,
    model: AutoModel,
) -> List[dict]:
    """Extract batched V-JEPA 2 features, save 64-clip shards & summaries, return index rows."""
    shard_dir = SHARDS_ROOT / morphology
    shard_dir.mkdir(parents=True, exist_ok=True)
    SUMMARIES_ROOT.mkdir(parents=True, exist_ok=True)

    index_rows: List[dict] = []
    global_means: List[np.ndarray] = []
    temporal_means: List[np.ndarray] = []
    cp_scores: List[float] = []
    mean_dists: List[float] = []
    smooth_scores: List[float] = []
    clip_ids_all: List[str] = []

    shard_idx_counter = 0
    buf_tokens: List[torch.Tensor] = []
    buf_clip_ids: List[str] = []
    buf_pending_meta: List[dict] = []

    def flush_shard() -> None:
        nonlocal shard_idx_counter, buf_tokens, buf_clip_ids, buf_pending_meta
        if not buf_tokens:
            return
        shard_path = shard_dir / f"shard_{shard_idx_counter:04d}.pt"
        stacked = torch.stack(buf_tokens, dim=0)  # [M, 8, 16, 16, 1024] float16
        torch.save({"clip_ids": buf_clip_ids, "tokens": stacked}, shard_path)
        for local_i, meta in enumerate(buf_pending_meta):
            meta["shard_path"] = str(shard_path)
            meta["shard_idx"] = local_i
            index_rows.append(meta)
        shard_idx_counter += 1
        buf_tokens = []
        buf_clip_ids = []
        buf_pending_meta = []

    for b_start in tqdm(range(0, len(clips), BATCH_SIZE), desc=f"Extracting {morphology}"):
        batch_clips = clips[b_start : b_start + BATCH_SIZE]
        videos = [read_video_frames_rgb(Path(c["mp4_path"]), c["sampled_frame_indices"]) for c in batch_clips]
        inputs = processor(videos, return_tensors="pt")
        inputs_cuda = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs_cuda[k] = v.to(device="cuda", dtype=torch.float16) if v.is_floating_point() else v.to("cuda")
            else:
                inputs_cuda[k] = v

        with torch.inference_mode():
            outputs = model(**inputs_cuda)
        hidden = outputs.last_hidden_state  # expected [B, 2048, 1024]
        bsz, seq_len, dim = hidden.shape
        if seq_len == 2049 and dim == 1024:
            hidden = hidden[:, 1:, :]
        elif seq_len != 2048 or dim != 1024:
            raise RuntimeError(f"Unexpected V-JEPA 2 hidden shape: {tuple(hidden.shape)}")

        if torch.isnan(hidden).any() or torch.isinf(hidden).any():
            raise RuntimeError(f"NaN/Inf encountered in batch starting at {b_start} for {morphology}")

        grid = hidden.view(bsz, 8, 16, 16, 1024).to(torch.float16).cpu()

        for i, c in enumerate(batch_clips):
            tok = grid[i]  # [8, 16, 16, 1024] float16
            tok_fp32 = tok.float().numpy()
            t_mean_fp32 = tok_fp32.mean(axis=(1, 2))  # [8, 1024]
            g_mean_fp32 = t_mean_fp32.mean(axis=0)    # [1024]
            cp, md, sm, pk = compute_temporal_metrics(t_mean_fp32)

            summary_idx = len(clip_ids_all)
            clip_ids_all.append(c["clip_id"])
            global_means.append(g_mean_fp32.astype(np.float32))
            temporal_means.append(t_mean_fp32.astype(np.float16))
            cp_scores.append(cp)
            mean_dists.append(md)
            smooth_scores.append(sm)

            sf = c["sampled_frame_indices"]
            sb = c["source_bvh_sampled_frames"]
            tok_to_frames = [[int(sf[2 * t]), int(sf[2 * t + 1])] for t in range(8)]
            tok_to_bvh = [[int(sb[2 * t]), int(sb[2 * t + 1])] for t in range(8)] if sb is not None else None

            row_meta = dict(c)
            row_meta.update({
                "temporal_token_to_frames": tok_to_frames,
                "temporal_token_to_bvh_frames": tok_to_bvh,
                "summary_idx": summary_idx,
                "vjepa_changepoint_score": round(cp, 6),
                "vjepa_mean_step_dist": round(md, 6),
                "temporal_smoothness_score": round(sm, 6),
                "peak_transition_token_idx": pk,
                "token_grid_shape": [8, 16, 16, 1024],
            })
            buf_tokens.append(tok)
            buf_clip_ids.append(c["clip_id"])
            buf_pending_meta.append(row_meta)
            if len(buf_tokens) >= SHARD_SIZE:
                flush_shard()

    flush_shard()

    summary_path = SUMMARIES_ROOT / f"{morphology}_summaries.npz"
    np.savez(
        summary_path,
        clip_ids=np.asarray(clip_ids_all, dtype=str),
        global_mean_fp32=np.stack(global_means, axis=0),
        temporal_mean_fp16=np.stack(temporal_means, axis=0),
        vjepa_changepoint_score=np.asarray(cp_scores, dtype=np.float32),
        vjepa_mean_step_dist=np.asarray(mean_dists, dtype=np.float32),
        temporal_smoothness_score=np.asarray(smooth_scores, dtype=np.float32),
    )

    jsonl_path = CACHE_ROOT / f"{morphology}_vjepa_index.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in index_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[{morphology}] extracted={len(index_rows)}, shards={shard_idx_counter}, summary={summary_path}")
    return index_rows


def build_sqlite_index(all_rows: List[dict], path: Path = SQLITE_PATH) -> None:
    """Create vjepa_clip_index.sqlite mapping clips, takes, splits, and frames."""
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE clips (
            clip_id TEXT PRIMARY KEY,
            morphology_family TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            embodiment TEXT NOT NULL,
            source_take TEXT NOT NULL,
            split TEXT NOT NULL,
            regime TEXT NOT NULL,
            style_hint_or_name TEXT,
            style_group TEXT,
            movement_code TEXT,
            quality_tier TEXT,
            mp4_path TEXT NOT NULL,
            source_bvh_path TEXT,
            video_fps REAL,
            sampled_frame_indices_json TEXT NOT NULL,
            source_bvh_sampled_frames_json TEXT,
            temporal_token_to_frames_json TEXT NOT NULL,
            temporal_token_to_bvh_frames_json TEXT,
            shard_path TEXT NOT NULL,
            shard_idx INTEGER NOT NULL,
            summary_idx INTEGER NOT NULL,
            vjepa_changepoint_score REAL NOT NULL,
            vjepa_mean_step_dist REAL NOT NULL,
            temporal_smoothness_score REAL NOT NULL,
            peak_transition_token_idx INTEGER NOT NULL
        )
        """
    )
    cur.execute("CREATE INDEX idx_morph_split ON clips (morphology_family, split)")
    cur.execute("CREATE INDEX idx_morph_regime ON clips (morphology_family, regime)")
    cur.execute("CREATE INDEX idx_dataset ON clips (source_dataset)")
    cur.execute("CREATE INDEX idx_take ON clips (source_take)")

    records = [
        (
            r["clip_id"],
            r["morphology_family"],
            r["source_dataset"],
            r["embodiment"],
            r["source_take"],
            r["split"],
            r["regime"],
            r.get("style_hint_or_name"),
            r.get("style_group"),
            r.get("movement_code"),
            r.get("quality_tier"),
            r["mp4_path"],
            r.get("source_bvh_path"),
            r.get("video_fps"),
            json.dumps(r["sampled_frame_indices"]),
            json.dumps(r["source_bvh_sampled_frames"]) if r["source_bvh_sampled_frames"] is not None else None,
            json.dumps(r["temporal_token_to_frames"]),
            json.dumps(r["temporal_token_to_bvh_frames"]) if r["temporal_token_to_bvh_frames"] is not None else None,
            r["shard_path"],
            int(r["shard_idx"]),
            int(r["summary_idx"]),
            float(r["vjepa_changepoint_score"]),
            float(r["vjepa_mean_step_dist"]),
            float(r["temporal_smoothness_score"]),
            int(r["peak_transition_token_idx"]),
        )
        for r in all_rows
    ]
    cur.executemany(
        "INSERT INTO clips VALUES (" + ",".join(["?"] * 25) + ")",
        records,
    )
    conn.commit()
    conn.close()
    print(f"SQLite index written to {path} with {len(records)} rows.")


def main() -> None:
    t0 = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for V-JEPA 2 extraction.")

    processor = AutoVideoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    try:
        model = AutoModel.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
    except TypeError:
        model = AutoModel.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
    model = model.to("cuda").eval()

    quad_clips = collect_quadruped_clips()
    hum_clips = collect_humanoid_clips()
    print(f"Planned clips: quadruped={len(quad_clips)}, humanoid={len(hum_clips)}, total={len(quad_clips) + len(hum_clips)}")

    quad_rows = extract_morphology("quadruped", quad_clips, processor, model)
    hum_rows = extract_morphology("humanoid", hum_clips, processor, model)
    build_sqlite_index(quad_rows + hum_rows)
    print(f"All V-JEPA 2 extraction and indexing complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
