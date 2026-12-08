"""Extract frozen V-JEPA 2 tokens and publish the six zero-warmup annotation queues."""
import argparse
import hashlib
import itertools
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import av
import networkx as nx
import numpy as np
import torch
from filelock import FileLock
from transformers import AutoVideoProcessor, VJEPA2Model

from build_multi_embodiment_dataset_v3 import DATA, MANIFEST, PIPELINE_LOCK, RENDERS, ROBOTS, ROOT, seed_for, validate_plan
from extract_vjepa2_features import build_sqlite_index, compute_temporal_metrics

CACHE = DATA / "vjepa_cache_v3"
MODEL = ROOT / "models/vjepa2-vitl-fpc64-256"
QUEUES = DATA / "annotations/v3_multi_embodiment/queues"
ARCHIVE = DATA / "annotations/archive_v2/queues"
ANNS = ("ann_01", "ann_02", "ann_03")
REGIMES = ("steady", "transitional")
EXCLUDED = ("anymal", "unitree_a1", "unitree_g1", "dmc", "spot", "mocapact", "exorl")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records), encoding="utf-8")


def load_dataset():
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    validate_plan(rows)
    for row in rows:
        cid, robot, morph = row["clip_id"], row["embodiment"], row["morphology_family"]
        fields = [cid, robot, row["source_take"], row["source_dataset"], row.get("source_path") or ""]
        if any(word in " ".join(fields).lower() for word in EXCLUDED):
            raise ValueError(f"Excluded source in {cid}")
        expected = RENDERS / morph / robot / (cid+".mp4")
        if Path(cid).name != cid or Path(row["mp4_path"]).resolve() != expected.resolve() or not expected.is_file():
            raise ValueError(f"Invalid training video path for {cid}")
    with np.load(RENDERS / "masks_v3.npz", allow_pickle=False) as data:
        ids, array = data["clip_ids"].tolist(), data["masks"]
    if (len(set(ids)) != 720 or set(ids) != {r["clip_id"] for r in rows} or
            array.shape != (720, 16, 16, 16) or array.dtype != np.float16 or
            not np.isfinite(array).all() or array.min() < 0 or array.max() > 1):
        raise ValueError("Invalid clip-to-mask bundle")
    means = array.mean(axis=(1, 2, 3), dtype=np.float32)
    if means.min() < .05 or means.max() > .65 or (array.max(axis=(2, 3)) == 0).any():
        raise ValueError("Empty or out-of-range foreground masks")
    return rows, dict(zip(ids, array))


def decode(row):
    with av.open(row["mp4_path"]) as c:
        stream = c.streams.video[0]
        if (stream.codec_context.name, stream.format.name, stream.average_rate) != ("h264", "yuv420p", 20):
            raise ValueError(f"Unexpected encoding for {row['clip_id']}")
        video = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    if video.shape != (64, 256, 256, 3):
        raise ValueError(f"Unexpected video dimensions for {row['clip_id']}")
    return video[::2]


@torch.inference_mode()
def extract(rows, masks, dest, batch_size):
    if not torch.cuda.is_available():
        raise RuntimeError("V-JEPA 2 requires cuda:0")
    proc = AutoVideoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = VJEPA2Model.from_pretrained(MODEL, local_files_only=True, dtype=torch.float16,
                                        attn_implementation="sdpa").eval().requires_grad_(False).to("cuda:0")
    (dest/"summaries").mkdir()
    index = []
    pairs = np.arange(32).reshape(16, 2).tolist()
    for morph in ROBOTS:
        clips = [r for r in rows if r["morphology_family"] == morph]
        (dest/"shards"/morph).mkdir(parents=True)
        vectors, temporal, scores, meta = [], [], [], []
        for start in range(0, len(clips), 16):
            shard = clips[start:start+16]
            shard_path = Path("shards")/morph/f"shard_{start//16:04d}.pt"
            tensor = torch.empty((len(shard), 16, 16, 16, 1024), dtype=torch.float16)
            for j in range(0, len(shard), batch_size):
                batch = shard[j:j+batch_size]
                # Checkpoint defaults resize to 292 then crop. Preserve exact patch registration.
                inputs = proc([decode(r) for r in batch], do_resize=False, do_center_crop=False,
                              do_sample_frames=False, return_tensors="pt")
                pixels = inputs.pixel_values_videos.to("cuda:0", torch.float16)
                if pixels.shape != (len(batch), 32, 3, 256, 256):
                    raise ValueError(f"Processor altered the video lattice: {pixels.shape}")
                hidden = model.get_vision_features(pixels)
                if hidden.shape != (len(batch), 4096, 1024) or not hidden.isfinite().all():
                    raise ValueError(f"Invalid tokens at {morph}/{start+j}")
                grid = hidden.reshape(len(batch), 16, 16, 16, 1024)
                tensor[j:j+len(batch)].copy_(grid)
                weight = torch.from_numpy(np.stack([masks[r["clip_id"]] for r in batch])).to("cuda:0").float()
                sums = (grid.float()*weight[..., None]).sum((2, 3))
                mass = weight.sum((2, 3))[..., None]
                per_t = (sums/mass).cpu().numpy()
                global_mean = (sums.sum(1)/mass.sum(1)).cpu().numpy()
                if not np.isfinite(global_mean).all() or not np.isfinite(per_t).all():
                    raise ValueError("Invalid masked summary")
                for k, r in enumerate(batch):
                    cp, md, sm, peak = compute_temporal_metrics(per_t[k])
                    bvh = r["source_bvh_sampled_frames"]
                    meta.append(dict(r, source_bvh_path=r["source_path"] if bvh else None,
                        encoder_checkpoint=MODEL.name, summary_pooling="foreground_weighted_mean",
                        temporal_token_to_frames=pairs, temporal_token_to_bvh_frames=
                        [[bvh[a], bvh[b]] for a, b in pairs] if bvh else None,
                        shard_path=str(CACHE/shard_path), shard_idx=j+k, summary_idx=len(vectors),
                        token_grid_shape=[16, 16, 16, 1024], vjepa_changepoint_score=cp, vjepa_mean_step_dist=md,
                        temporal_smoothness_score=sm, peak_transition_token_idx=peak))
                    vectors.append(global_mean[k])
                    temporal.append(per_t[k].astype(np.float16))
                    scores.append((cp, md, sm))
            torch.save(dict(clip_ids=[r["clip_id"] for r in shard], tokens=tensor), dest/shard_path)
            print(f"{morph}: extracted {start+len(shard)}/{len(clips)}", flush=True)
        cp, md, sm = np.asarray(scores, dtype=np.float32).T
        np.savez(dest/"summaries"/f"{morph}_summaries.npz", clip_ids=[r["clip_id"] for r in clips],
                 global_mean_fp32=np.stack(vectors), temporal_mean_fp16=np.stack(temporal),
                 vjepa_changepoint_score=cp, vjepa_mean_step_dist=md, temporal_smoothness_score=sm)
        write_jsonl(dest/f"{morph}_vjepa_v3_index.jsonl", meta)
        index.extend(meta)
    build_sqlite_index(index, dest/"vjepa_clip_index_v3.sqlite")


def make_pair(a, b, regime, source):
    a, b = sorted((a, b), key=lambda r: r["clip_id"])
    digest = hashlib.sha256((a["clip_id"]+"|"+b["clip_id"]).encode()).hexdigest()[:20]
    return dict(pair_id="v3_"+digest, morphology_family=a["morphology_family"], stage_block=regime,
                regime_k=regime, split=a["split"], pair_source=source, qc_ref_pair_id=None,
                clip_a=a["clip_id"], clip_b=b["clip_id"], source_take_a=a["source_take"],
                source_take_b=b["source_take"], source_dataset_a=a["source_dataset"],
                source_dataset_b=b["source_dataset"])


def quality_pair(a, b):
    tiers = {a["quality_tier"], b["quality_tier"]}
    if tiers == {"clean"}:
        return "clean_tie_candidate"
    if tiers == {"perturbed", "collapse"}:
        return "perturbed_collapse_boundary"
    if "clean" in tiers and len(tiers) == 2:
        return "clean_quality_contrast"
    return "within_embodiment"


def within_pairs(clips, quotas, rng):
    train = clips[0]["split"] == "train"
    pools = {s: [c for c in clips if c["regime"] == s] for s in REGIMES}
    graph = nx.Graph()
    graph.add_nodes_from(r["clip_id"] for r in clips)
    out = []
    for regime, quota in zip(REGIMES, quotas):
        pool = pools[regime]
        rng.shuffle(pool)
        stage = []

        def add(a, b, kind):
            if not graph.has_edge(a["clip_id"], b["clip_id"]):
                graph.add_edge(a["clip_id"], b["clip_id"])
                stage.append(make_pair(a, b, regime, kind))

        if train:
            for a, b in zip(pool, pool[1:]):
                add(a, b, quality_pair(a, b))
            if regime == "transitional":
                # Two disjoint regime node sets require one connecting edge. Rate this
                # steady anchor vs an impaired recovery with the transitional prompt.
                a = next(c for c in pools["steady"] if c["quality_tier"] == "clean")
                b = next(c for c in pool if c["quality_tier"] == "perturbed")
                add(a, b, "regime_anchor")
        candidates = list(itertools.combinations(pool, 2))
        rng.shuffle(candidates)
        if train:
            # Round-robin the informative boundaries; favor visibly different clean gaits.
            buckets = {s: [] for s in ("clean_quality_contrast", "clean_tie_candidate", "perturbed_collapse_boundary")}
            for a, b in candidates:
                kind = quality_pair(a, b)
                if kind in buckets:
                    buckets[kind].append((a, b))
            buckets["clean_tie_candidate"].sort(key=lambda ab: ab[0].get("movement_code") == ab[1].get("movement_code"))
            ordered = itertools.zip_longest(*buckets.values())
            candidates = [edge for triplet in ordered for edge in triplet if edge] + candidates
        for a, b in candidates:
            if len(stage) == quota:
                break
            add(a, b, quality_pair(a, b))
        if len(stage) != quota:
            raise ValueError(f"Cannot fill {quota} unique pairs in {regime}")
        out.extend(stage)
    if train and not nx.is_connected(graph):
        raise ValueError("Disconnected within-embodiment training graph")
    return out


def display(row, swapped):
    a, b = row["clip_a"], row["clip_b"]
    return dict(row, display_order_swapped=swapped, left_clip_id=b if swapped else a,
                right_clip_id=a if swapped else b)


def annotator_queue(train, shared, ann, rng):
    result = []
    for regime, repeats in zip(REGIMES, (15, 10)):
        items = [dict(r, annotator_id=ann) for r in train+shared if r["regime_k"] == regime]
        rng.shuffle(items)
        # Choose rerated originals across splits, then insert each repeat later in its block.
        refs = rng.sample(items[:len(items)*2//3], repeats)
        ref_ids = {r["pair_id"] for r in refs}
        others = [r for r in items if r["pair_id"] not in ref_ids]
        swaps = {r["pair_id"] for r in rng.sample(others, len(others)//2)}
        # Steady has 270 unpaired originals and transitional 180 (both even).
        swaps.update(r["pair_id"] for r in refs if rng.randrange(2))
        block = [display(r, r["pair_id"] in swaps) for r in items]
        for ref in refs:
            pid = ref["pair_id"]
            repeat = dict(ref, pair_source="qc_flip_repeat", pair_id=pid+"_qc_"+ann, qc_ref_pair_id=pid)
            at = next(i for i, r in enumerate(block) if r["pair_id"] == pid)
            block.insert(rng.randint(min(at+12, len(block)), len(block)), display(repeat, pid not in swaps))
        result.extend(block)
    if len(result) != 500 or sum(r["display_order_swapped"] for r in result) != 250:
        raise ValueError(f"Invalid queue length or side balance for {ann}")
    return result


def generate_queues(rows, dest):
    video_map, summary = {}, {}
    for morph, robots in ROBOTS.items():
        rng = random.Random(seed_for("queues-v3/"+morph))
        clips = [r for r in rows if r["morphology_family"] == morph]
        video_map[morph] = {r["clip_id"]: r["mp4_path"] for r in clips}
        train, shared = [], []
        for robot in robots:
            for split, quotas in (("train", (120,80)), ("calib", (15,10)), ("test", (30,20))):
                pool = [r for r in clips if r["embodiment"] == robot and r["split"] == split]
                (train if split == "train" else shared).extend(within_pairs(pool, quotas, rng))
        for left, right in itertools.combinations(robots, 2):
            for regime, count in zip(REGIMES, (30,20)):
                pool = [r for r in clips if r["split"] == "train" and r["regime"] == regime]
                edges = list(itertools.product([r for r in pool if r["embodiment"] == left],
                                               [r for r in pool if r["embodiment"] == right]))
                train.extend(make_pair(a,b,regime,"cross_embodiment_bridge") for a,b in rng.sample(edges,count))
        if len({r["pair_id"] for r in train+shared}) != 975:
            raise ValueError("Duplicate pairs across the 750 train and 225 shared items")
        assignments = {ann: [] for ann in ANNS}
        for regime, bridge in itertools.product(REGIMES, (True, False)):
            bucket = [r for r in train if r["regime_k"] == regime and
                      (r["pair_source"] == "cross_embodiment_bridge") == bridge]
            rng.shuffle(bucket)
            for i, ann in enumerate(ANNS):
                assignments[ann].extend(bucket[i::3])
        for ann in ANNS:
            queue = annotator_queue(assignments[ann], shared, ann, rng)
            counts = Counter("qc" if r["qc_ref_pair_id"] else r["split"] for r in queue)
            if counts != {"train":250, "calib":75, "test":150, "qc":25}:
                raise ValueError(counts)
            write_jsonl(dest/f"{morph}_{ann}_queue.jsonl", queue)
        summary[morph] = dict(warmup_unique=0, train_unique=750, within_embodiment=600,
                              cross_embodiment=150, calib_unique=75, test_unique=150, qc_per_annotator=25,
                              total_per_annotator={ann: 500 for ann in ANNS})
    (dest/"clip_video_map.json").write_text(json.dumps(video_map, indent=2), encoding="utf-8")
    (dest/"queue_manifest.json").write_text(json.dumps(dict(version="3.0", annotators=ANNS,
        morphologies=summary, clicks_per_annotator=1000, clip_duration_sec=3.2,
        video_fps=20, vjepa_frames=32, temporal_tokens=16), indent=2), encoding="utf-8")


def publish(staged, target, backup):
    if target.exists():
        target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        if backup.exists():
            backup.rename(target)
        raise


def archive_legacy(active, archive):
    """Finish a partial archive without overwriting any earlier copy."""
    archive.mkdir(parents=True, exist_ok=True)
    for src in sorted(active.rglob("*")):
        if not src.is_file():
            continue
        dst = archive / src.relative_to(active)
        dst.parent.mkdir(parents=True, exist_ok=True)
        content = src.read_bytes()
        if dst.exists() and dst.read_bytes() != content:
            digest = hashlib.sha256(content).hexdigest()[:16]
            dst = dst.with_name(f"{dst.stem}.{digest}{dst.suffix}")
        if not dst.exists():
            with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
                f.write(content)
                tmp = Path(f.name)
            tmp.replace(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=2)
    args = parser.parse_args()
    rows, masks = load_dataset()
    with tempfile.TemporaryDirectory(prefix=".v3-build-", dir=DATA) as temp:
        work = Path(temp)
        cache, queues = work/"cache", work/"queues"
        cache.mkdir()
        queues.mkdir()
        generate_queues(rows, queues)
        extract(rows, masks, cache, args.batch_size)
        QUEUES.parent.mkdir(exist_ok=True)
        same = QUEUES.is_dir() and all((QUEUES/p.name).is_file() and
            (QUEUES/p.name).read_bytes() == p.read_bytes() for p in queues.iterdir())
        if QUEUES.exists() and not same:
            manifest = json.loads((QUEUES/"queue_manifest.json").read_text(encoding="utf-8"))
            if manifest.get("version") != "3.0":
                archive_legacy(QUEUES, ARCHIVE)
        publish(cache, CACHE, work/"previous-cache")
        try:
            if not same:
                publish(queues, QUEUES, work/"previous-queues")
        except BaseException:
            CACHE.rename(cache)
            if (work/"previous-cache").exists():
                (work/"previous-cache").rename(CACHE)
            raise
    print("Published 720 frozen feature grids and 6 queues of 500 items.", flush=True)


if __name__ == "__main__":
    with FileLock(PIPELINE_LOCK):
        main()
