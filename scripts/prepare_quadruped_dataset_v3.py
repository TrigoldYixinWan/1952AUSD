"""Audit immutable quadruped v3 annotations and publish canonical preference exports."""
import hashlib
import json
import statistics
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "vjepa_cache_v3"
INDEX = CACHE / "quadruped_vjepa_v3_index.jsonl"
MANIFEST = DATA / "manifests/v3_multi_embodiment_clips.jsonl"
MASKS = DATA / "renders/v3_multi_embodiment/masks_v3.npz"
ANNOTATIONS = DATA / "annotations/v3_multi_embodiment"
EXPORT = ANNOTATIONS / "exports"
DOGS = ("unitree_go2", "google_barkour_vb", "unitree_go1")
REGIMES = ("steady", "transitional")
ANNS = ("ann_01", "ann_02", "ann_03")
SPLITS = ("train", "reference", "calib", "test")
FORBIDDEN = ("anymal", "unitree_a1", "unitree_g1", "dmc", "spot", "mocapact", "exorl")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def endpoints(row):
    return row["clip_a"], row["clip_b"]


def audit_sources(manifest, index):
    lookup = {r["clip_id"]: r for r in manifest}
    dogs = {cid for cid, r in lookup.items() if r["morphology_family"] == "quadruped"}
    meta = {r["clip_id"]: r for r in index}
    require(len(lookup) == len(manifest) == 720 and dogs == set(meta) and
            len(index) == len(meta) == 360, "Manifest or quadruped index coverage mismatch")
    require({r["embodiment"] for r in index} == set(DOGS), "Invalid embodiment roster")
    takes = defaultdict(set)
    for r in manifest:
        require(r["split"] in SPLITS and r["source_take"], f"Invalid split/take in {r['clip_id']}")
        takes[r["split"]].add(r["source_take"])
    overlaps = {}
    for a, b in combinations(SPLITS, 2):
        common = sorted(takes[a] & takes[b])
        require(not common, f"Take leakage {a}/{b}: {common}")
        overlaps[f"{a}/{b}"] = common
    for cid, r in meta.items():
        for key in ("source_take", "embodiment", "split", "regime", "quality_tier", "morphology_family"):
            require(r[key] == lookup[cid][key], f"{key} differs between manifest/index for {cid}")
    with np.load(MASKS, allow_pickle=False) as data:
        ids, masks = data["clip_ids"].tolist(), data["masks"]
        require(set(ids) == set(lookup) and len(ids) == 720 and masks.shape == (720, 16, 16, 16)
                and masks.dtype == np.float16, "Mask coverage, shape or dtype mismatch")
        require(np.isfinite(masks).all() and masks.min() >= 0 and masks.max() <= 1
                and (masks.max(axis=(2, 3)) > 0).all(), "Invalid foreground masks")
    return meta, dict(manifest_clips=720, indexed_quadruped_clips=360, mask_shape=list(masks.shape),
                      unique_takes={s:len(takes[s]) for s in SPLITS}, source_take_intersections=overlaps,
                      forbidden_hits=0, forbidden_tokens=list(FORBIDDEN), missing_index_ids=0, missing_mask_ids=0)


def canonical_label(value):
    if value in (None, "skip", "None"):
        return None
    if value == "both_bad":
        return value
    require(float(value) in (0., .5, 1.), f"Unknown label {value}")
    return str(float(value))


def ratio(a, b):
    return a / b if b else None


def kappa(observed, chance):
    return ratio(observed - chance, 1 - chance)


def agreement(votes):
    """Each triple refers to the same clip order. Directional agreement counts rater pairs."""
    classes = ("1.0", "0.0", "0.5", "both_bad")
    counts = [Counter(row) for row in votes]
    n = len(votes)
    require(n > 0 and all(sum(c.values()) == 3 and set(c) <= set(classes) for c in counts),
            "Shared items require three valid votes")
    totals = sum(counts, Counter())
    observed = sum(v * (v - 1) for c in counts for v in c.values()) / (6 * n)
    chance = sum((totals[t] / (3 * n)) ** 2 for t in classes)
    pairwise = {}
    direction_yes = direction_n = 0
    for i, j in combinations(range(3), 2):
        left, right = (Counter(row[col] for row in votes) for col in (i, j))
        same = sum(row[i] == row[j] for row in votes) / n
        expected = sum(left[t] * right[t] for t in classes) / n ** 2
        pairwise[f"ann_0{i+1}_ann_0{j+1}"] = kappa(same, expected)
        for row in votes:
            if row[i] in classes[:2] and row[j] in classes[:2]:
                direction_n += 1
                direction_yes += row[i] == row[j]
    unanimous = sum(max(c.values()) == 3 for c in counts)
    consensus = sum(max(c.values()) >= 2 for c in counts)
    return dict(pairs=n, fleiss_kappa=kappa(observed, chance), exact_3way_count=unanimous,
                exact_3way_rate=unanimous/n, consensus_2of3_count=consensus,
                consensus_2of3_rate=consensus/n, ambiguous_count=n-consensus,
                pairwise_cohen_kappa=pairwise, binary_direction_agree=direction_yes,
                binary_direction_checked=direction_n, binary_direction_rate=ratio(direction_yes, direction_n))


def graph_metrics(rows):
    edges = set()
    for row in rows:
        label = row["label"]
        a, b = endpoints(row)
        if label in ("1.0", "0.0"):
            edges.add((a, b) if label == "1.0" else (b, a))
    successors = defaultdict(set)
    for a, b in edges:
        successors[a].add(b)
    paths = consistent = cycles = 0
    for a, b in edges:
        for c in successors[b] - {a}:
            paths += 1
            consistent += (a, c) in edges
            cycles += (c, a) in edges
    return dict(strict_edges=len(edges), directed_two_step_paths=paths, transitive_closures=consistent,
                three_cycles=cycles // 3, comparable_paths=consistent+cycles,
                transitivity=ratio(consistent, consistent+cycles))


def export_pair(row, votes):
    counts = Counter(v for v in votes if v is not None)
    label, n = counts.most_common(1)[0]
    keys = ("pair_id", "morphology_family", "regime_k", "split", "pair_source", "clip_a", "clip_b",
            "source_take_a", "source_take_b", "embodiment_a", "embodiment_b")
    return dict({k:row[k] for k in keys}, label=label if label == "both_bad" else float(label),
                vote_counts=dict(counts), is_cross_embodiment=row["embodiment_a"] != row["embodiment_b"],
                annotator_id=row["annotator_id"] if len(votes) == 1 else f"consensus_{n}",
                consensus_strength={1:"single", 2:"majority_2of3", 3:"unanimous_3of3"}[n])


def main():
    labels = [ANNOTATIONS/"labels"/f"quadruped_{ann}_preferences_v3.jsonl" for ann in ANNS]
    paths = [MANIFEST, INDEX, MASKS, *labels]
    checksums = {p.name:sha256(p) for p in paths}
    manifest, index, *groups = [read_jsonl(p) for p in (MANIFEST, INDEX, *labels)]
    for row in manifest + index + sum(groups, []):
        payload = json.dumps(row).lower()
        require(not any(token in payload for token in FORBIDDEN), f"Forbidden source in {row}")
    meta, safety = audit_sources(manifest, index)
    report = dict(anti_leakage=safety, annotators={}, shared={}, input_sha256=checksums)
    exports = {s:[] for s in ("train", "calib", "test")}
    shared = defaultdict(dict)
    seen = {}
    for ann, rows in zip(ANNS, groups):
        original = {r["pair_id"]: r for r in rows if r["pair_source"] != "qc_flip_repeat"}
        require(len(rows) == 500 and len({r["pair_id"] for r in rows}) == len(rows), f"Incomplete/duplicate {ann}")
        for r in rows:
            require(r["annotator_id"] == ann and r["morphology_family"] == "quadruped" and
                    r["regime_k"] in REGIMES and r["split"] in exports, f"Invalid vote {r['pair_id']}")
            a, b = endpoints(r)
            require(a < b, f"Noncanonical or repeated endpoint in {r['pair_id']}")
            for side, cid in zip(("a", "b"), (a, b)):
                require(cid in meta and meta[cid]["source_take"] == r[f"source_take_{side}"] and
                        meta[cid]["split"] == r["split"], f"Endpoint mismatch: {cid}")
                r[f"embodiment_{side}"] = meta[cid]["embodiment"]
            r["label"] = canonical_label(r["label"])
            if r["raw_ui_choice"] in ("left", "right"):
                chosen_a = (r["raw_ui_choice"] == "left") != r["display_order_swapped"]
                require(r["label"] == str(float(chosen_a)), f"Display-order mismatch: {r['pair_id']}")
        agree = checked = repeats = 0
        for r in rows:
            if r["pair_source"] == "qc_flip_repeat":
                repeats += 1
                other = original[r["qc_ref_pair_id"]]
                require(endpoints(r) == endpoints(other) and r["display_order_swapped"] != other["display_order_swapped"],
                        f"Invalid flip-repeat {r['pair_id']}")
                if None not in (r["label"], other["label"]):
                    checked += 1
                    agree += r["label"] == other["label"]
                continue
            signature = (r["pair_id"], r["split"], r["regime_k"])
            key = endpoints(r)
            require(key not in seen or (r["split"] != "train" and seen[key] == signature),
                    f"Conflicting/duplicate original pair: {key}")
            seen[key] = signature
            if r["split"] == "train":
                if r["label"] is not None:
                    exports["train"].append(export_pair(r, [r["label"]]))
            else:
                shared[(r["split"], key)][ann] = r
        times = [r["elapsed_sec"] for r in rows]
        report["annotators"][ann] = dict(count=len(rows), median_elapsed_sec=statistics.median(times),
            fast_click_count=sum(t < 1.2 for t in times), label_counts=dict(Counter(r["label"] or "skip" for r in rows)),
            flip_repeat=dict(count=repeats, agree=agree, checked=checked, rate=ratio(agree, checked)),
            train_graph=graph_metrics([r for r in original.values() if r["split"] == "train"]))
    votes = defaultdict(list)
    shared_counts = Counter()
    for (s, key), raters in sorted(shared.items()):
        require(set(raters) == set(ANNS), f"Missing shared rater for {key}")
        values = [raters[ann]["label"] for ann in ANNS]
        shared_counts[s] += 1
        if None not in values:
            votes[s].append(values)
        if any(n >= 2 for n in Counter(v for v in values if v is not None).values()):
            exports[s].append(export_pair(raters[ANNS[0]], values))
    require(shared_counts == {"calib":75, "test":150}, f"Unexpected shared workload {shared_counts}")
    votes["combined"] = votes["calib"] + votes["test"]
    for s, values in votes.items():
        report["shared"][s] = agreement(values)
        total = sum(shared_counts.values()) if s == "combined" else shared_counts[s]
        report["shared"][s]["incomplete_vote_triples"] = total-len(values)
    anchors = {k:[{field:r[field] for field in ("clip_id", "embodiment", "source_take", "movement_code")}
                  for r in index if r["split"] == "reference" and r["quality_tier"] == "clean" and r["regime"] == k]
               for k in REGIMES}
    require(all({r["embodiment"] for r in rows} == set(DOGS) for rows in anchors.values()), "Missing reference robot")
    exports["merged"] = exports["train"] + exports["calib"] + exports["test"]
    report["exports"] = {s:len(rows) for s,rows in exports.items()}
    report["anchors"] = {k:len(v) for k,v in anchors.items()}
    report["export_label_counts"] = {s:dict(Counter(str(r["label"]) for r in rs)) for s,rs in exports.items()}
    EXPORT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EXPORT) as folder:
        stage = Path(folder)
        for name, rows in exports.items():
            (stage/f"quadruped_{name}_v3.jsonl").write_text(
                "".join(json.dumps(r, allow_nan=False)+"\n" for r in rows), encoding="utf-8")
        (stage/"quadruped_reference_anchors_v3.json").write_text(json.dumps(anchors, indent=2), encoding="utf-8")
        report["export_sha256"] = {p.name:sha256(p) for p in sorted(stage.iterdir())}
        require(checksums == {p.name:sha256(p) for p in paths}, "Inputs changed during audit")
        report_path = stage/"quadruped_audit_report_v3.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for filename in report["export_sha256"]:
            (stage/filename).replace(EXPORT/filename)
        report_path.replace(EXPORT/report_path.name)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
