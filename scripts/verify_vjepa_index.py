"""Verify V-JEPA 2 shards, SQLite/JSONL indices, anti-leakage, and regime diagnostics."""

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from vjepa_loader import VJEPAClipStore


CACHE_ROOT = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache")
SQLITE_PATH = CACHE_ROOT / "vjepa_clip_index.sqlite"


def main() -> None:
    store = VJEPAClipStore()
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row

    rows = [dict(r) for r in conn.execute("SELECT * FROM clips ORDER BY clip_id").fetchall()]
    print(f"Total indexed clips in SQLite: {len(rows)}")

    # 1. Anti-leakage checks
    g1_hits = [r for r in rows if "g1" in r["embodiment"].lower() or "quarantine" in str(r["split"]).lower() or "held_out" in str(r["split"]).lower()]
    assert len(g1_hits) == 0, f"Quarantine G1 leakage detected: {g1_hits[:3]}"

    excluded_hits = [r for r in rows if r["split"] == "excluded" or "ai4_dog_synth_half_flip_jump" in r["source_take"]]
    assert len(excluded_hits) == 0, f"Excluded dataset leakage detected: {excluded_hits[:3]}"

    # Check source_take split separation per morphology+dataset
    take_to_splits = defaultdict(set)
    for r in rows:
        take_to_splits[(r["morphology_family"], r["source_dataset"], r["source_take"])].add(r["split"])
    leaked_takes = {k: sorted(v) for k, v in take_to_splits.items() if len(v) > 1}
    assert len(leaked_takes) == 0, f"Cross-split source_take leakage detected: {list(leaked_takes.items())[:5]}"
    print("Anti-leakage check PASSED: 0 held-out G1 hits, 0 excluded hits, 0 cross-split source_take leaks.")

    # 2. Validate JSONL counts match SQLite
    q_jsonl = [json.loads(l) for l in (CACHE_ROOT / "quadruped_vjepa_index.jsonl").open("r", encoding="utf-8")]
    h_jsonl = [json.loads(l) for l in (CACHE_ROOT / "humanoid_vjepa_index.jsonl").open("r", encoding="utf-8")]
    assert len(q_jsonl) + len(h_jsonl) == len(rows), "JSONL vs SQLite total count mismatch!"

    # 3. Validate random sample clips from quadruped and humanoid via VJEPAClipStore
    rng = np.random.default_rng(42)
    for morph in ("quadruped", "humanoid"):
        morph_rows = [r for r in rows if r["morphology_family"] == morph]
        sample_idx = rng.choice(len(morph_rows), size=min(8, len(morph_rows)), replace=False)
        for idx in sample_idx:
            cid = morph_rows[int(idx)]["clip_id"]
            item = store.get_clip(cid, decode_video=True)
            toks = item["tokens"]
            tmean = item["temporal_mean"]
            gmean = item["global_mean"]
            frames = item["decoded_frames"]
            meta = item["meta"]

            assert tuple(toks.shape) == (8, 16, 16, 1024), f"Bad tokens shape: {toks.shape}"
            assert tuple(tmean.shape) == (8, 1024), f"Bad temporal_mean shape: {tmean.shape}"
            assert tuple(gmean.shape) == (1024,), f"Bad global_mean shape: {gmean.shape}"
            assert frames is not None and frames.shape[0] == 16 and frames.ndim == 4, f"Bad decoded frames shape: {None if frames is None else frames.shape}"
            assert not torch.isnan(toks).any() and not torch.isinf(toks).any(), f"NaN/Inf in tokens for {cid}"
            assert len(meta["sampled_frame_indices"]) == 16
            assert len(meta["temporal_token_to_frames"]) == 8
            if morph == "humanoid":
                assert len(meta["source_bvh_sampled_frames"]) == 16
                assert len(meta["temporal_token_to_bvh_frames"]) == 8
        print(f"[{morph}] Random 8-clip VJEPAClipStore integrity + frame decode check PASSED.")

    # 4. Summary table counts & 100STYLE transitional vs steady changepoint diagnostic
    by_morph_ds = Counter((r["morphology_family"], r["source_dataset"], r["split"]) for r in rows)
    print("\nCounts by (morphology, dataset, split):")
    for k, v in sorted(by_morph_ds.items()):
        print(f"  {k}: {v}")

    hum_steady = [r["vjepa_changepoint_score"] for r in h_jsonl if r["regime"] == "steady"]
    hum_trans = [r["vjepa_changepoint_score"] for r in h_jsonl if r["regime"] == "transitional"]
    hum_steady_sm = [r["temporal_smoothness_score"] for r in h_jsonl if r["regime"] == "steady"]
    hum_trans_sm = [r["temporal_smoothness_score"] for r in h_jsonl if r["regime"] == "transitional"]
    hum_steady_md = [r["vjepa_mean_step_dist"] for r in h_jsonl if r["regime"] == "steady"]
    hum_trans_md = [r["vjepa_mean_step_dist"] for r in h_jsonl if r["regime"] == "transitional"]

    diag = {
        "total_clips": len(rows),
        "quadruped_clips": len(q_jsonl),
        "humanoid_clips": len(h_jsonl),
        "unique_source_takes": len({(r["morphology_family"], r["source_dataset"], r["source_take"]) for r in rows}),
        "quadruped_datasets": dict(Counter(r["source_dataset"] for r in q_jsonl)),
        "humanoid_regimes": dict(Counter(r["regime"] for r in h_jsonl)),
        "quadruped_splits": dict(Counter(r["split"] for r in q_jsonl)),
        "humanoid_splits": dict(Counter(r["split"] for r in h_jsonl)),
        "humanoid_100style_diagnostic": {
            "steady_n": len(hum_steady),
            "transitional_n": len(hum_trans),
            "steady_cp_mean": float(np.mean(hum_steady)),
            "steady_cp_median": float(np.median(hum_steady)),
            "transitional_cp_mean": float(np.mean(hum_trans)),
            "transitional_cp_median": float(np.median(hum_trans)),
            "steady_mean_step_dist": float(np.mean(hum_steady_md)),
            "transitional_mean_step_dist": float(np.mean(hum_trans_md)),
            "steady_smoothness_mean": float(np.mean(hum_steady_sm)),
            "transitional_smoothness_mean": float(np.mean(hum_trans_sm)),
        },
    }

    # Check disk footprint
    shard_bytes = sum(p.stat().st_size for p in (CACHE_ROOT / "shards").rglob("*.pt"))
    summary_bytes = sum(p.stat().st_size for p in (CACHE_ROOT / "summaries").rglob("*.npz"))
    render_bytes = sum(p.stat().st_size for p in Path(r"d:\CursorRepos\PLUSD\data\renders").rglob("*.mp4"))
    diag["storage_gb"] = {
        "shards_gb": round(shard_bytes / (1024 ** 3), 3),
        "summaries_mb": round(summary_bytes / (1024 ** 2), 2),
        "renders_mb": round(render_bytes / (1024 ** 2), 2),
    }

    diag_path = CACHE_ROOT / "verification_stats.json"
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("\n100STYLE V-JEPA 2 Diagnostic:", json.dumps(diag["humanoid_100style_diagnostic"], indent=2))
    print("Storage footprint:", json.dumps(diag["storage_gb"], indent=2))
    print("Saved verification stats to", diag_path)
    store.close()
    conn.close()


if __name__ == "__main__":
    main()
