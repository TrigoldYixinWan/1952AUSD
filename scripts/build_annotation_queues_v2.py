"""Build 3-annotator hourglass annotation queues (v2 lean) and render browser-native 256x256 H.264 quadruped clips."""

import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import av
import cv2
import networkx as nx
import numpy as np
from tqdm import tqdm


SQLITE_PATH = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\vjepa_clip_index.sqlite")
QUEUE_DIR = Path(r"d:\CursorRepos\PLUSD\data\annotations\queues")
QUAD_RENDER_DIR = Path(r"d:\CursorRepos\PLUSD\data\renders\annot_clips_256\quadruped")
VIDEO_MAP_JSON = QUEUE_DIR / "clip_video_map.json"
MANIFEST_JSON = QUEUE_DIR / "queue_manifest.json"

ANNOTATORS = ["ann_01", "ann_02", "ann_03"]
TARGET_COUNTS = {
    "warmup": (12, 8),        # 20 total (steady, transitional)
    "calib": (48, 32),        # 80 total
    "test": (60, 40),         # 100 total
    "wave1_train": (306, 204),  # 510 total -> 170 per annotator
}
QC_REPEATS_PER_ANNOTATOR = 25


def load_clips_with_clean_splits() -> Dict[str, List[dict]]:
    """Load all 1,636 clips from SQLite, assert anti-leakage, & assign clean split_v2 and regime_v2."""
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM clips ORDER BY clip_id").fetchall()]
    conn.close()

    by_morph: Dict[str, List[dict]] = {"quadruped": [], "humanoid": []}
    for r in rows:
        assert "g1" not in r["embodiment"].lower(), f"Quarantine leakage: {r['clip_id']}"
        assert r["split"] != "excluded" and r["split"] != "held_out_target_eval_only"
        r["sampled_frame_indices"] = json.loads(r["sampled_frame_indices_json"])
        if r["morphology_family"] == "humanoid":
            r["split_v2"] = r["split"]
            r["regime_v2"] = r["regime"]
            by_morph["humanoid"].append(r)
        else:
            # Map kine2go_perturbed held-out reference takes cleanly across calib / test / reference
            if r["source_dataset"] == "kine2go_perturbed":
                if r["source_take"] == "ai4_dog_synth_circle_walk":
                    r["split_v2"] = "calib"
                elif r["source_take"] == "ai4_dog_run_00":
                    r["split_v2"] = "test"
                elif r["source_take"] == "ai4_dog_left_turn":
                    r["split_v2"] = "reference"
                else:
                    r["split_v2"] = r["split"]
            else:
                r["split_v2"] = r["split"]
            by_morph["quadruped"].append(r)

    # Assign quadruped regime_v2 = steady (bottom 60% cp_score) vs transitional (top 40%) per dataset+split
    q_groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in by_morph["quadruped"]:
        q_groups[(r["source_dataset"], r["split_v2"])].append(r)
    for _, grp in q_groups.items():
        grp.sort(key=lambda x: x["vjepa_changepoint_score"])
        cut = max(1, int(round(0.60 * len(grp))))
        for idx, item in enumerate(grp):
            item["regime_v2"] = "steady" if idx < cut else "transitional"

    # Assert zero source_take leakage between train, calib, test (and reference excluded from calib/test)
    for morph, mrows in by_morph.items():
        take_map: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for r in mrows:
            take_map[(r["source_dataset"], r["source_take"])].add(r["split_v2"])
        overlaps = {k: sorted(v) for k, v in take_map.items() if len(v) > 1}
        assert len(overlaps) == 0, f"Cross-split source_take leakage in {morph}: {overlaps}"
    return by_morph


def _pair_key(a: dict, b: dict) -> Tuple[str, str]:
    return (a["clip_id"], b["clip_id"]) if a["clip_id"] < b["clip_id"] else (b["clip_id"], a["clip_id"])


def sample_pairs_from_pool(
    pool: List[dict],
    target_n: int,
    regime_k: str,
    split_name: str,
    seed: int,
    used_keys: Set[Tuple[str, str]],
    allow_cross_dataset_frac: float = 0.0,
) -> List[dict]:
    """Sample target_n diverse, informative, graph-connected pairs from a split+regime clip pool."""
    rng = random.Random(seed)
    by_ds: Dict[str, List[dict]] = defaultdict(list)
    for r in pool:
        by_ds[r["source_dataset"]].append(r)

    pairs: List[dict] = []
    n_cross_target = int(round(target_n * allow_cross_dataset_frac)) if len(by_ds) >= 2 else 0
    n_same_target = target_n - n_cross_target

    # 1. Cross-embodiment bridge pairs (explicitly marked; 0 during pure same-BG calib/test if frac=0)
    if n_cross_target > 0:
        ds_names = sorted(by_ds.keys())
        ds0, ds1 = by_ds[ds_names[0]][:], by_ds[ds_names[1]][:]
        rng.shuffle(ds0)
        rng.shuffle(ds1)
        attempts = 0
        while len(pairs) < n_cross_target and attempts < n_cross_target * 20:
            attempts += 1
            a = rng.choice(ds0)
            b = rng.choice(ds1)
            k = _pair_key(a, b)
            if k in used_keys:
                continue
            used_keys.add(k)
            pairs.append({
                "clip_a_row": a,
                "clip_b_row": b,
                "regime_k": regime_k,
                "split": split_name,
                "pair_source": "cross_embodiment_bridge",
            })

    # 2. Allocate remaining same-dataset pairs proportionally to dataset sizes
    total_avail_pairs = 0
    ds_caps = {}
    for ds, items in by_ds.items():
        cap = (len(items) * (len(items) - 1)) // 2
        ds_caps[ds] = cap
        total_avail_pairs += cap

    ds_quotas: Dict[str, int] = {}
    if total_avail_pairs == 0:
        return pairs
    rem = n_same_target
    ds_sorted = sorted(by_ds.keys())
    for i, ds in enumerate(ds_sorted):
        if i == len(ds_sorted) - 1:
            ds_quotas[ds] = min(ds_caps[ds], rem)
        else:
            q = min(ds_caps[ds], int(round(n_same_target * (len(by_ds[ds]) / len(pool)))))
            ds_quotas[ds] = q
            rem -= q

    # Top up if one dataset hit cap
    shortfall = n_same_target - sum(ds_quotas.values())
    for ds in ds_sorted:
        if shortfall <= 0:
            break
        add = min(shortfall, ds_caps[ds] - ds_quotas[ds])
        ds_quotas[ds] += add
        shortfall -= add

    for ds, quota in ds_quotas.items():
        if quota <= 0:
            continue
        items = sorted(by_ds[ds], key=lambda x: x["temporal_smoothness_score"], reverse=True)
        n_it = len(items)
        g = nx.Graph()
        for it in items:
            g.add_node(it["clip_id"])

        added_here: List[dict] = []

        def _try_add(a: dict, b: dict, role: str) -> bool:
            if a["clip_id"] == b["clip_id"]:
                return False
            k = _pair_key(a, b)
            if k in used_keys:
                return False
            used_keys.add(k)
            g.add_edge(a["clip_id"], b["clip_id"])
            added_here.append({
                "clip_a_row": a,
                "clip_b_row": b,
                "regime_k": regime_k,
                "split": split_name,
                "pair_source": role,
            })
            return True

        # Ensure spanning-tree connectivity first using nearby/informative edges if quota permits
        shuffled = items[:]
        rng.shuffle(shuffled)
        for i in range(n_it - 1):
            if len(added_here) >= quota:
                break
            _try_add(shuffled[i], shuffled[i + 1], "same_bg_auto")

        # Fill remaining quota with stratified bands:
        # 65% gradient (moderate rank gap), 20% cross-take/cross-direction ties (top half), 15% boundary/top-vs-bottom
        attempts = 0
        while len(added_here) < quota and attempts < quota * 30:
            attempts += 1
            p_draw = rng.random()
            if p_draw < 0.22 and n_it >= 6:
                # Cross-direction / cross-take tie candidates (both in top 55% smoothness)
                top_pool = items[: max(4, int(0.55 * n_it))]
                a = rng.choice(top_pool)
                b = rng.choice(top_pool)
                if a["source_take"] != b["source_take"] or a["movement_code"] != b["movement_code"]:
                    _try_add(a, b, "same_bg_tie_candidate")
            elif p_draw < 0.37 and n_it >= 6:
                # Top smoothness vs bottom smoothness (catches flipped/stumble vs upright)
                top_pool = items[: max(3, int(0.30 * n_it))]
                bot_pool = items[-max(3, int(0.30 * n_it)) :]
                _try_add(rng.choice(top_pool), rng.choice(bot_pool), "same_bg_boundary")
            else:
                # Informative gradient pair (avoid identical window or extreme trivial gap only)
                i1 = rng.randrange(n_it)
                delta = rng.randint(max(1, n_it // 8), max(2, n_it // 2))
                i2 = min(n_it - 1, i1 + delta) if rng.random() < 0.5 else max(0, i1 - delta)
                _try_add(items[i1], items[i2], "same_bg_auto")

        # Fallback random fill if still below quota
        attempts = 0
        while len(added_here) < quota and attempts < quota * 40:
            attempts += 1
            a, b = rng.sample(items, 2)
            _try_add(a, b, "same_bg_auto")

        pairs.extend(added_here)

    return pairs


def make_queue_record(
    pair_id: str,
    morph: str,
    stage_block: str,
    raw_pair: dict,
    annotator: str,
    rng: random.Random,
    qc_ref_pair_id: str = "",
) -> dict:
    """Format a queue JSONL row with per-annotator random L/R display swap."""
    a = raw_pair["clip_a_row"]
    b = raw_pair["clip_b_row"]
    swapped = bool(rng.random() < 0.5)
    left_row, right_row = (b, a) if swapped else (a, b)
    return {
        "pair_id": pair_id,
        "annotator_id": annotator,
        "morphology_family": morph,
        "stage_block": stage_block,  # "warmup" | "steady" | "transitional"
        "regime_k": raw_pair["regime_k"],
        "split": raw_pair["split"],
        "pair_source": raw_pair["pair_source"],
        "qc_ref_pair_id": qc_ref_pair_id or None,
        "clip_a": a["clip_id"],
        "clip_b": b["clip_id"],
        "left_clip_id": left_row["clip_id"],
        "right_clip_id": right_row["clip_id"],
        "source_dataset_a": a["source_dataset"],
        "source_dataset_b": b["source_dataset"],
        "source_take_a": a["source_take"],
        "source_take_b": b["source_take"],
        "display_order_swapped": swapped,
    }


def build_queues_for_morphology(morph: str, clips: List[dict]) -> Tuple[Dict[str, List[dict]], dict, Set[str]]:
    """Build 3-annotator hourglass queues for one morphology and return stats + referenced clip_ids."""
    used_keys: Set[Tuple[str, str]] = set()
    by_sr: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in clips:
        by_sr[(r["split_v2"], r["regime_v2"])].append(r)

    # Pools
    warmup_pool_s = by_sr[("reference", "steady")] + (by_sr[("train", "steady")][:20] if len(by_sr[("reference", "steady")]) < 16 else [])
    warmup_pool_t = by_sr[("reference", "transitional")] + (by_sr[("train", "transitional")][:16] if len(by_sr[("reference", "transitional")]) < 12 else [])

    base_seed = 1000 if morph == "quadruped" else 2000

    warmup_s = sample_pairs_from_pool(warmup_pool_s, TARGET_COUNTS["warmup"][0], "steady", "warmup", base_seed + 1, used_keys, 0.0)
    warmup_t = sample_pairs_from_pool(warmup_pool_t, TARGET_COUNTS["warmup"][1], "transitional", "warmup", base_seed + 2, used_keys, 0.0)
    warmup_all = warmup_s + warmup_t

    calib_s = sample_pairs_from_pool(by_sr[("calib", "steady")], TARGET_COUNTS["calib"][0], "steady", "calib", base_seed + 3, used_keys, 0.0)
    calib_t = sample_pairs_from_pool(by_sr[("calib", "transitional")], TARGET_COUNTS["calib"][1], "transitional", "calib", base_seed + 4, used_keys, 0.0)
    calib_all = calib_s + calib_t

    test_s = sample_pairs_from_pool(by_sr[("test", "steady")], TARGET_COUNTS["test"][0], "steady", "test", base_seed + 5, used_keys, 0.0)
    test_t = sample_pairs_from_pool(by_sr[("test", "transitional")], TARGET_COUNTS["test"][1], "transitional", "test", base_seed + 6, used_keys, 0.0)
    test_all = test_s + test_t

    tr_s = sample_pairs_from_pool(by_sr[("train", "steady")], TARGET_COUNTS["wave1_train"][0], "steady", "train", base_seed + 7, used_keys, 0.05)
    tr_t = sample_pairs_from_pool(by_sr[("train", "transitional")], TARGET_COUNTS["wave1_train"][1], "transitional", "train", base_seed + 8, used_keys, 0.05)

    # Assign canonical pair_ids to shared & wave1 train pools
    def _assign_ids(plist: List[dict], prefix: str) -> List[Tuple[str, dict]]:
        return [(f"{morph[:4]}_{prefix}_{i:04d}", p) for i, p in enumerate(plist)]

    shared_warmup = _assign_ids(warmup_all, "warm")
    shared_steady = _assign_ids(calib_s + test_s, "sh_st")
    shared_trans = _assign_ids(calib_t + test_t, "sh_tr")

    # Stratified round-robin split of tr_s and tr_t into 3 disjoint annotator buckets (preventing dataset/annotator confounding!)
    def _stratified_split3(plist: List[dict], prefix: str, seed_shuf: int) -> Dict[str, List[Tuple[str, dict]]]:
        rng = random.Random(seed_shuf)
        by_ds = defaultdict(list)
        for p in plist:
            by_ds[(p["clip_a_row"]["source_dataset"], p["pair_source"])].append(p)
        ordered = []
        for k in sorted(by_ds.keys()):
            grp = by_ds[k]
            rng.shuffle(grp)
            ordered.extend(grp)
        # Interleave across buckets via stratified round-robin assignment
        res = {a: [] for a in ANNOTATORS}
        global_i = 0
        for bucket_k in sorted(by_ds.keys()):
            for p in by_ds[bucket_k]:
                ann = ANNOTATORS[global_i % 3]
                res[ann].append((f"{morph[:4]}_{prefix}_{global_i:04d}", p))
                global_i += 1
        return res

    tr_s_split = _stratified_split3(tr_s, "w1_st", base_seed + 11)
    tr_t_split = _stratified_split3(tr_t, "w1_tr", base_seed + 12)

    queues: Dict[str, List[dict]] = {}
    referenced_cids: Set[str] = set()

    for a_idx, ann in enumerate(ANNOTATORS):
        rng_a = random.Random(base_seed + 100 + a_idx)
        q_warm = [make_queue_record(pid, morph, "warmup", p, ann, rng_a) for pid, p in shared_warmup]

        st_items = [(pid, p) for pid, p in (shared_steady + tr_s_split[ann])]
        tr_items = [(pid, p) for pid, p in (shared_trans + tr_t_split[ann])]
        rng_a.shuffle(st_items)
        rng_a.shuffle(tr_items)

        q_st = [make_queue_record(pid, morph, "steady", p, ann, rng_a) for pid, p in st_items]
        q_tr = [make_queue_record(pid, morph, "transitional", p, ann, rng_a) for pid, p in tr_items]

        # Inject 25 silent L/R-swapped QC repeats (15 steady + 10 transitional) placed later in same block
        qc_st_picks = rng_a.sample(range(max(1, len(q_st) // 2)), min(15, len(q_st) // 2))
        qc_tr_picks = rng_a.sample(range(max(1, len(q_tr) // 2)), min(10, len(q_tr) // 2))

        for k_qc, orig_idx in enumerate(qc_st_picks):
            orig = q_st[orig_idx]
            dup = dict(orig)
            dup["pair_id"] = f"{orig['pair_id']}__qc"
            dup["pair_source"] = "qc_flip_repeat"
            dup["qc_ref_pair_id"] = orig["pair_id"]
            dup["display_order_swapped"] = not orig["display_order_swapped"]
            dup["left_clip_id"], dup["right_clip_id"] = orig["right_clip_id"], orig["left_clip_id"]
            ins_pos = rng_a.randint(max(orig_idx + 5, len(q_st) // 2), len(q_st))
            q_st.insert(ins_pos, dup)

        for k_qc, orig_idx in enumerate(qc_tr_picks):
            orig = q_tr[orig_idx]
            dup = dict(orig)
            dup["pair_id"] = f"{orig['pair_id']}__qc"
            dup["pair_source"] = "qc_flip_repeat"
            dup["qc_ref_pair_id"] = orig["pair_id"]
            dup["display_order_swapped"] = not orig["display_order_swapped"]
            dup["left_clip_id"], dup["right_clip_id"] = orig["right_clip_id"], orig["left_clip_id"]
            ins_pos = rng_a.randint(max(orig_idx + 4, len(q_tr) // 2), len(q_tr))
            q_tr.insert(ins_pos, dup)

        full_q = q_warm + q_st + q_tr
        queues[ann] = full_q
        for row in full_q:
            referenced_cids.add(row["clip_a"])
            referenced_cids.add(row["clip_b"])

    stats = {
        "warmup_unique": len(shared_warmup),
        "calib_unique": len(calib_all),
        "test_unique": len(test_all),
        "wave1_train_unique": len(tr_s) + len(tr_t),
        "total_per_annotator": {ann: len(queues[ann]) for ann in ANNOTATORS},
        "referenced_unique_clips": len(referenced_cids),
        "breakdown_ann_01": dict(Counter((r["split"], r["regime_k"], r["pair_source"]) for r in queues["ann_01"])),
    }
    return queues, stats, referenced_cids


def render_quadruped_annot_clips(quad_rows: List[dict], ref_cids: Set[str]) -> Dict[str, str]:
    """Decode only needed frames (grouped by mp4_path) and save 256x256 h264 yuv420p MP4s."""
    QUAD_RENDER_DIR.mkdir(parents=True, exist_ok=True)
    needed = [r for r in quad_rows if r["clip_id"] in ref_cids]
    clip_map: Dict[str, str] = {}
    to_render = []
    for r in needed:
        out_p = QUAD_RENDER_DIR / f"{r['clip_id']}.mp4"
        clip_map[r["clip_id"]] = str(out_p)
        if not out_p.exists() or out_p.stat().st_size < 1024:
            to_render.append(r)

    if not to_render:
        print(f"All {len(needed)} quadruped annotation clips already exist.", flush=True)
        return clip_map

    by_mp4: Dict[str, List[dict]] = defaultdict(list)
    for r in to_render:
        by_mp4[r["mp4_path"]].append(r)

    print(f"Rendering {len(to_render)} browser-native quadruped H.264 clips from {len(by_mp4)} source videos...", flush=True)
    for mp4_path, grp in tqdm(by_mp4.items(), desc="Rendering Quadruped 256p H.264"):
        wanted_idx = sorted({f for r in grp for f in r["sampled_frame_indices"]})
        wanted_set = set(wanted_idx)
        max_f = max(wanted_idx)
        decoded: Dict[int, np.ndarray] = {}
        with av.open(mp4_path) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in wanted_set:
                    arr = frame.to_ndarray(format="rgb24")
                    if arr.shape[0] != 256 or arr.shape[1] != 256:
                        arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
                    decoded[idx] = arr
                if idx >= max_f and len(decoded) == len(wanted_set):
                    break

        avail = sorted(decoded.keys())
        for r in grp:
            seq = [decoded[min(avail, key=lambda x: abs(x - f))] for f in r["sampled_frame_indices"]]
            out_p = QUAD_RENDER_DIR / f"{r['clip_id']}.mp4"
            with av.open(str(out_p), mode="w") as out_c:
                st = out_c.add_stream("libx264", rate=10)
                st.options = {"crf": "19", "preset": "fast", "movflags": "+faststart"}
                st.width = 256
                st.height = 256
                st.pix_fmt = "yuv420p"
                for arr in seq:
                    vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
                    for pkt in st.encode(vf):
                        out_c.mux(pkt)
                for pkt in st.encode():
                    out_c.mux(pkt)
    return clip_map


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    by_morph = load_clips_with_clean_splits()

    manifest = {"annotators": ANNOTATORS, "morphologies": {}}
    video_map: Dict[str, Dict[str, str]] = {"quadruped": {}, "humanoid": {}}

    for morph in ("quadruped", "humanoid"):
        queues, stats, ref_cids = build_queues_for_morphology(morph, by_morph[morph])
        manifest["morphologies"][morph] = {
            k: ( {str(kk): vv for kk, vv in v.items()} if k == "breakdown_ann_01" else v )
            for k, v in stats.items()
        }
        for ann, q_rows in queues.items():
            q_path = QUEUE_DIR / f"{morph}_{ann}_queue.jsonl"
            with q_path.open("w", encoding="utf-8") as fh:
                for row in q_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if morph == "quadruped":
            video_map["quadruped"] = render_quadruped_annot_clips(by_morph["quadruped"], ref_cids)
        else:
            video_map["humanoid"] = {r["clip_id"]: r["mp4_path"] for r in by_morph["humanoid"] if r["clip_id"] in ref_cids}

    VIDEO_MAP_JSON.write_text(json.dumps(video_map, indent=2), encoding="utf-8")
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== Queue Generation Summary ===")
    print(json.dumps(manifest, indent=2))
    print("Saved video map ->", VIDEO_MAP_JSON)
    print("Saved manifest  ->", MANIFEST_JSON)


if __name__ == "__main__":
    main()
