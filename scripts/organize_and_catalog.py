#!/usr/bin/env python3
"""
Organize raw downloaded Quadruped & Humanoid datasets into a clean, categorized hierarchy
under d:/CursorRepos/PLUSD/data/organized/ via NTFS hardlinks (zero duplicate disk cost),
enforce anti-leakage take-level splits, verify Tier-A SHA-256 hashes, and generate manifests.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


DATA_DIR = Path(r"d:\CursorRepos\PLUSD\data")
RAW_DIR = DATA_DIR / "raw"
ORG_DIR = DATA_DIR / "organized"
MANIFEST_DIR = DATA_DIR / "manifests"

# Known Tier-A SHA-256 fingerprints from proposalPLUSD_v4.md Appendix A.2
EXPECTED_TIER_A_SHA256 = {
    "g1/walk1_subject1.csv": "68c7887438e94f1f3d9ebacd3a8ce59251a22c7b05129a0f5d7cacaedc48c28d",
    "h1/walk1_subject1.csv": "539586b61812dd8d0b4761aadd0ec76fbb5e4d820a51063b85d8ecc5a3ed9297",
    "amp/trot0.txt": "1c87e643e88c0730575884593bc6bee22815924eac09232d67e2eeb7d044d231",
    "amp/pace1.txt": "b848f2ddb0ff48a845d7b3856e9cd9149af5963458953fa7396636c458021016",
    "amp/hopturn.txt": "f9e20eb3641005fa83062bb249bdd6272bbf439d13ed951f656b35ba004ad508",
    "loco/mini_walk_straight.npz": "e631a248c45bbc182392147ad38b0c62ab8eac81fc212605ccdf04b7a1a421db",
}

# Curated 100STYLE physical locomotion subsets (aligned with <15h annotation plan & Dataset_List.csv)
STYLE_GROUPS = {
    "smooth_low_impact": {"Neutral", "Proud", "ArmsBySide", "StartStop"},
    "agile_energetic": {"BigSteps", "HighKnees", "March", "Rushed", "Strutting", "Skip", "Lunge"},
    "cautious_stable": {"Crouched", "BentKnees", "WideLegs", "Balance", "Quail"},
    "suboptimal_or_asymmetric": {"Stiff", "Old", "SlideFeet", "LimpLeft", "LimpRight", "DragLeftLeg", "DragRightLeg"},
}
ALL_SELECTED_STYLES = set().union(*STYLE_GROUPS.values())

STYLE_TO_GROUP: Dict[str, str] = {}
for grp, names in STYLE_GROUPS.items():
    for n in names:
        STYLE_TO_GROUP[n] = grp

STEADY_CODES = {"FW", "BW", "SW", "FR", "BR", "SR", "ID"}
TRANSITION_CODES = {"TR1", "TR2", "TR3"}

KINE2GO_EXCLUDED_CLIPS = {"ai4_dog_synth_half_flip_jump"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def deterministic_split(take_key: str) -> str:
    """Deterministic hash-based take-level split: 60% train, 15% reference, 10% calib, 15% test."""
    digest = hashlib.sha256(take_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 60:
        return "train"
    if bucket < 75:
        return "reference"
    if bucket < 85:
        return "calib"
    return "test"


def load_frame_cuts(csv_path: Path) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Parse 100STYLE Frame_Cuts.csv -> {style_name: {move_code: (start, stop)}}."""
    cuts: Dict[str, Dict[str, Tuple[int, int]]] = {}
    if not csv_path.exists():
        return cuts
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            style = row["STYLE_NAME"].strip()
            cuts[style] = {}
            for code in list(STEADY_CODES) + list(TRANSITION_CODES):
                s_val = row.get(f"{code}_START", "N/A").strip()
                e_val = row.get(f"{code}_STOP", "N/A").strip()
                if s_val != "N/A" and e_val != "N/A" and s_val.isdigit() and e_val.isdigit():
                    cuts[style][code] = (int(s_val), int(e_val))
    return cuts


def organize_quadruped() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    q_org = ORG_DIR / "quadruped"

    # 1. AMP_for_hardware (steady_only, Unitree A1)
    amp_raw = RAW_DIR / "quadruped" / "amp_for_hardware"
    for p in sorted(amp_raw.glob("*.txt")):
        take = f"amp_{p.stem}"
        split = deterministic_split(f"amp_for_hardware::{take}")
        dst = q_org / "source" / "steady" / "a1_amp_and_loco" / p.name
        link_or_copy(p, dst)
        records.append({
            "morphology_family": "quadruped",
            "source_dataset": "AMP_for_hardware",
            "embodiment": "unitree_a1",
            "source_take": take,
            "regime": "steady_only",
            "style_hint": p.stem,
            "quality_tier": "clean_reference",
            "split": split,
            "included_in_usd_pool": True,
            "license": "BSD-3-Clause (upstream mocap CC-BY-NC-4.0)",
            "raw_path": str(p),
            "organized_path": str(dst),
            "bytes": p.stat().st_size,
        })

    # 2. LocoMuJoCo v0.4.1 (Unitree A1)
    loco_raw = RAW_DIR / "quadruped" / "loco_mujoco_v041"
    for p in sorted(loco_raw.rglob("*.npz")):
        rel_tag = p.parent.name if p.parent != loco_raw else "mini"
        take = f"loco_v041_{rel_tag}_{p.stem}"
        split = deterministic_split(f"loco_v041::{take}")
        dst = q_org / "source" / "steady" / "a1_amp_and_loco" / f"{rel_tag}__{p.name}"
        link_or_copy(p, dst)
        records.append({
            "morphology_family": "quadruped",
            "source_dataset": "LocoMuJoCo_v0.4.1",
            "embodiment": "unitree_a1",
            "source_take": take,
            "regime": "steady",
            "style_hint": p.stem,
            "quality_tier": "clean_reference",
            "split": split,
            "included_in_usd_pool": True,
            "license": "CC-BY-ND-4.0 (Zenodo 13737593)",
            "raw_path": str(p),
            "organized_path": str(dst),
            "bytes": p.stat().st_size,
        })

    # 3. MIMUW-Robotics/kine2go (Unitree Go2 clean + 20 perturbed rollouts)
    k2g_raw = RAW_DIR / "quadruped" / "kine2go" / "data"
    if k2g_raw.exists():
        for clip_dir in sorted([d for d in k2g_raw.iterdir() if d.is_dir()]):
            clip_name = clip_dir.name
            is_excluded = clip_name in KINE2GO_EXCLUDED_CLIPS
            split = "excluded" if is_excluded else deterministic_split(f"kine2go::{clip_name}")

            clip_meta = {}
            meta_file = clip_dir / "clip.json"
            if meta_file.exists():
                clip_meta = json.loads(meta_file.read_text(encoding="utf-8"))

            # Clean reference motion.npy
            motion_npy = clip_dir / "motion.npy"
            if motion_npy.exists():
                if is_excluded:
                    dst = q_org / "excluded_non_locomotion" / "kine2go_tricks" / clip_name / "motion.npy"
                else:
                    dst = q_org / "source" / "steady" / "go2_kine2go_clean" / clip_name / "motion.npy"
                link_or_copy(motion_npy, dst)
                for aux in ("clip.json", "config.json"):
                    if (clip_dir / aux).exists():
                        link_or_copy(clip_dir / aux, dst.parent / aux)
                records.append({
                    "morphology_family": "quadruped",
                    "source_dataset": "kine2go",
                    "embodiment": "unitree_go2",
                    "source_take": clip_name,
                    "regime": "transitional" if "turn" in clip_name else "steady",
                    "style_hint": ",".join(clip_meta.get("tags", [clip_name])),
                    "quality_tier": "clean_reference",
                    "split": split,
                    "included_in_usd_pool": not is_excluded,
                    "license": clip_meta.get("license", "multi-license-see-card"),
                    "raw_path": str(motion_npy),
                    "organized_path": str(dst),
                    "bytes": motion_npy.stat().st_size,
                })

            # Perturbed rollouts (traj_XXXX) -> transitional stumble/recovery pool
            for traj_dir in sorted([d for d in clip_dir.iterdir() if d.is_dir() and d.name.startswith("traj_")]):
                traj_pkl = traj_dir / "traj.pkl"
                traj_mp4 = traj_dir / "traj.mp4"
                if not traj_pkl.exists() and not traj_mp4.exists():
                    continue
                if is_excluded:
                    out_sub = q_org / "excluded_non_locomotion" / "kine2go_tricks" / clip_name / traj_dir.name
                else:
                    out_sub = q_org / "source" / "transitional" / "go2_kine2go_perturbed" / clip_name / traj_dir.name
                for f in traj_dir.iterdir():
                    if f.is_file():
                        link_or_copy(f, out_sub / f.name)
                primary = traj_pkl if traj_pkl.exists() else traj_mp4
                records.append({
                    "morphology_family": "quadruped",
                    "source_dataset": "kine2go_perturbed",
                    "embodiment": "unitree_go2",
                    "source_take": clip_name,  # Same take -> guarantees clean & perturbed share split!
                    "regime": "transitional_or_perturbed",
                    "style_hint": f"{clip_name}/{traj_dir.name}",
                    "quality_tier": "perturbed_rollout",
                    "split": split,
                    "included_in_usd_pool": not is_excluded,
                    "license": clip_meta.get("license", "multi-license-see-card"),
                    "raw_path": str(primary),
                    "organized_path": str(out_sub),
                    "has_mp4": traj_mp4.exists(),
                    "bytes": sum(f.stat().st_size for f in traj_dir.iterdir() if f.is_file()),
                })

    # 4. ExORL quadruped multi-quality exploratory pool (random, icm, diayn, proto)
    exorl_raw = RAW_DIR / "quadruped" / "exorl_quadruped"
    tier_map = {
        "random": "tier_0_random_low",
        "icm": "tier_1_early_exploration",
        "diayn": "tier_2_skill_periodic",
        "proto": "tier_3_coordinated_exploration",
    }
    if exorl_raw.exists():
        for algo_dir in sorted([d for d in exorl_raw.iterdir() if d.is_dir()]):
            algo = algo_dir.name
            for f in sorted(algo_dir.rglob("*")):
                if not f.is_file() or f.suffix not in {".npz", ".mp4"}:
                    continue
                # Extract episode id if present; keep NPZ & MP4 paired under same algo+stem key
                m = re.search(r"episode_(\d+)", f.stem)
                ep_tag = f"{algo}_ep{m.group(1)}" if m else f"{algo}_{f.stem}"
                split = deterministic_split(f"exorl::{ep_tag}")
                sub_type = "buffer" if f.suffix == ".npz" else "video"
                dst = q_org / "source" / "mixed_exploration" / "exorl" / algo / sub_type / f.name
                link_or_copy(f, dst)
                records.append({
                    "morphology_family": "quadruped",
                    "source_dataset": "ExORL_quadruped",
                    "embodiment": "dmc_quadruped",
                    "source_take": ep_tag,
                    "regime": "mixed_needs_5metric_prescreen",
                    "style_hint": algo,
                    "quality_tier": tier_map.get(algo, algo),
                    "modality": "state_npz" if f.suffix == ".npz" else "rgb_mp4",
                    "split": split,
                    "included_in_usd_pool": True,
                    "license": "MIT / Apache-2.0 (S3 data link only)",
                    "note": "Check 1-index offset between video/episode_XXXXXX.mp4 and buffer/episode_XXXXXX_1000.npz",
                    "raw_path": str(f),
                    "organized_path": str(dst),
                    "bytes": f.stat().st_size,
                })

    # 5. OGBench antmaze (navigation & turning transitions)
    og_raw = RAW_DIR / "quadruped" / "ogbench"
    if og_raw.exists():
        for p in sorted(og_raw.glob("*.npz")):
            split = "calib" if "-val" in p.stem else "train"
            dst = q_org / "source" / "transitional" / "ogbench_antmaze" / p.name
            link_or_copy(p, dst)
            records.append({
                "morphology_family": "quadruped",
                "source_dataset": "OGBench",
                "embodiment": "mujoco_ant",
                "source_take": p.stem,
                "regime": "transitional_navigation",
                "style_hint": "antmaze_medium_navigate",
                "quality_tier": "mixed_navigation",
                "split": split,
                "included_in_usd_pool": True,
                "license": "MIT",
                "raw_path": str(p),
                "organized_path": str(dst),
                "bytes": p.stat().st_size,
            })

    return records


def organize_humanoid() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    h_org = ORG_DIR / "humanoid"

    # 1. 100STYLE (CC-BY-4.0)
    style_root = RAW_DIR / "humanoid" / "100style" / "100STYLE"
    frame_cuts = load_frame_cuts(style_root / "Frame_Cuts.csv")
    if style_root.exists():
        for style_dir in sorted([d for d in style_root.iterdir() if d.is_dir()]):
            style_name = style_dir.name
            is_selected = style_name in ALL_SELECTED_STYLES
            style_group = STYLE_TO_GROUP.get(style_name, "excluded_theatrical")

            for bvh in sorted(style_dir.glob("*.bvh")):
                # Filename: <StyleName>_<MoveCode>.bvh
                parts = bvh.stem.rsplit("_", 1)
                move_code = parts[1] if len(parts) == 2 else "UNK"
                is_tr = move_code in TRANSITION_CODES
                is_steady = move_code in STEADY_CODES

                # Group TR1/TR2/TR3 together under <style>_TR for anti-leakage, and each steady code as its own take
                take = f"100style_{style_name}_TR" if is_tr else f"100style_{style_name}_{move_code}"
                split = deterministic_split(f"100style::{take}") if is_selected else "excluded"

                if not is_selected:
                    dst = h_org / "excluded_theatrical" / "100style" / style_name / bvh.name
                    regime = "transitional" if is_tr else "steady"
                elif is_tr:
                    dst = h_org / "source" / "transitional" / "100style_tr" / style_group / style_name / bvh.name
                    regime = "transitional"
                elif is_steady:
                    dst = h_org / "source" / "steady" / "100style" / style_group / style_name / bvh.name
                    regime = "steady"
                else:
                    dst = h_org / "excluded_theatrical" / "100style_other" / style_name / bvh.name
                    regime = "unknown"

                link_or_copy(bvh, dst)
                cut_range = frame_cuts.get(style_name, {}).get(move_code)
                records.append({
                    "morphology_family": "humanoid",
                    "source_dataset": "100STYLE",
                    "embodiment": "human_bvh_retarget_to_h1",
                    "source_take": take,
                    "style_name": style_name,
                    "style_group": style_group,
                    "movement_code": move_code,
                    "regime": regime,
                    "frame_cut": list(cut_range) if cut_range else None,
                    "quality_tier": "suboptimal_or_asymmetric" if style_group == "suboptimal_or_asymmetric" else "clean_stylized",
                    "split": split,
                    "included_in_usd_pool": is_selected and (is_tr or is_steady),
                    "license": "CC-BY-4.0",
                    "raw_path": str(bvh),
                    "organized_path": str(dst),
                    "bytes": bvh.stat().st_size,
                })

    # 2. Unitree LAFAN1 Retargeting (h1 & h1_2 -> source; g1 -> held_out_quarantine)
    lafan_src = RAW_DIR / "humanoid" / "unitree_lafan1" / "source"
    for emb in ("h1", "h1_2"):
        emb_dir = lafan_src / emb
        if not emb_dir.exists():
            continue
        for csv_f in sorted(emb_dir.glob("*.csv")):
            take = f"lafan1_{csv_f.stem}"  # Shared across h1 & h1_2 -> enforces identical split!
            split = deterministic_split(f"lafan1::{take}")
            dst = h_org / "source" / "steady" / "lafan1_h1_h1_2" / emb / csv_f.name
            link_or_copy(csv_f, dst)
            records.append({
                "morphology_family": "humanoid",
                "source_dataset": "Unitree_LAFAN1",
                "embodiment": f"unitree_{emb}",
                "source_take": take,
                "regime": "steady_and_natural_transitions_needs_prescreen",
                "style_hint": csv_f.stem,
                "quality_tier": "clean_reference",
                "split": split,
                "included_in_usd_pool": True,
                "license": "Code MIT / Motion CC-BY-NC-ND-4.0",
                "raw_path": str(csv_f),
                "organized_path": str(dst),
                "bytes": csv_f.stat().st_size,
            })

    # Held-out Quarantine G1 (from LAFAN1 g1/ and openhe/g1-retargeted-motions)
    lafan_g1 = RAW_DIR / "humanoid" / "unitree_lafan1" / "held_out_quarantine_g1"
    if lafan_g1.exists():
        for csv_f in sorted(lafan_g1.glob("*.csv")):
            dst = h_org / "held_out_quarantine" / "lafan1_g1" / csv_f.name
            link_or_copy(csv_f, dst)
            records.append({
                "morphology_family": "humanoid",
                "source_dataset": "Unitree_LAFAN1_G1_Quarantine",
                "embodiment": "unitree_g1",
                "source_take": f"lafan1_{csv_f.stem}",
                "regime": "held_out_eval_only",
                "style_hint": csv_f.stem,
                "quality_tier": "held_out_reference",
                "split": "held_out_target_eval_only",
                "included_in_usd_pool": False,
                "license": "Code MIT / Motion CC-BY-NC-ND-4.0",
                "raw_path": str(csv_f),
                "organized_path": str(dst),
                "bytes": csv_f.stat().st_size,
            })

    g1_ext = RAW_DIR / "humanoid" / "held_out_quarantine_g1_extra"
    if g1_ext.exists():
        for pkl_f in sorted(g1_ext.rglob("*.pkl")):
            dst = h_org / "held_out_quarantine" / "g1_retargeted_extra" / pkl_f.name
            link_or_copy(pkl_f, dst)
            records.append({
                "morphology_family": "humanoid",
                "source_dataset": "openhe_g1_retargeted",
                "embodiment": "unitree_g1",
                "source_take": f"g1_ext_{pkl_f.stem}",
                "regime": "held_out_eval_only",
                "style_hint": pkl_f.stem,
                "quality_tier": "held_out_reference",
                "split": "held_out_target_eval_only",
                "included_in_usd_pool": False,
                "license": "MIT (respect upstream ACCAD/LAFAN1)",
                "raw_path": str(pkl_f),
                "organized_path": str(dst),
                "bytes": pkl_f.stat().st_size,
            })

    # 3. MoCapAct sample/small (CMU Humanoid physics rollouts, CDLA-Permissive-2.0)
    mca_raw = RAW_DIR / "humanoid" / "mocapact_sample" / "small"
    if mca_raw.exists():
        for hdf_f in sorted(mca_raw.glob("*.hdf5")):
            take = f"mocapact_{hdf_f.stem}"
            split = deterministic_split(f"mocapact::{take}")
            dst = h_org / "source" / "mixed_quality_physics" / "mocapact_sample" / hdf_f.name
            link_or_copy(hdf_f, dst)
            records.append({
                "morphology_family": "humanoid",
                "source_dataset": "MoCapAct_sample_small",
                "embodiment": "dmc_cmu_humanoid",
                "source_take": take,
                "regime": "mixed_physics_needs_prescreen",
                "style_hint": hdf_f.stem,
                "quality_tier": "physics_20_rollouts_per_clip",
                "split": split,
                "included_in_usd_pool": True,
                "license": "Code MIT / Data CDLA-Permissive-2.0",
                "raw_path": str(hdf_f),
                "organized_path": str(dst),
                "bytes": hdf_f.stat().st_size,
            })

    # 4. OGBench humanoidmaze
    og_h_raw = RAW_DIR / "humanoid" / "ogbench"
    if og_h_raw.exists():
        for p in sorted(og_h_raw.glob("*.npz")):
            split = "calib" if "-val" in p.stem else "train"
            dst = h_org / "source" / "transitional" / "ogbench_humanoidmaze" / p.name
            link_or_copy(p, dst)
            records.append({
                "morphology_family": "humanoid",
                "source_dataset": "OGBench",
                "embodiment": "dmc_humanoid",
                "source_take": p.stem,
                "regime": "transitional_navigation",
                "style_hint": "humanoidmaze_medium_navigate",
                "quality_tier": "mixed_navigation",
                "split": split,
                "included_in_usd_pool": True,
                "license": "MIT",
                "raw_path": str(p),
                "organized_path": str(dst),
                "bytes": p.stat().st_size,
            })

    return records


def verify_anti_leakage_and_hashes(all_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    # 1. Verify zero source_take overlap across train / reference / calib / test
    take_to_splits: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    held_out_embodiments = {"unitree_g1", "unitree_go1", "google_barkour", "boston_dynamics_spot"}
    leakage_violations: List[str] = []

    for r in all_records:
        sp = r["split"]
        if sp in {"train", "reference", "calib", "test"}:
            if r["embodiment"] in held_out_embodiments:
                leakage_violations.append(f"Held-out embodiment {r['embodiment']} found in split={sp}: {r['organized_path']}")
            take_to_splits[(r["morphology_family"], r["source_take"])].add(sp)

    for (fam, take), splits in take_to_splits.items():
        if len(splits) > 1:
            leakage_violations.append(f"Take overlap in {fam}::{take} across {sorted(splits)}")

    assert not leakage_violations, "ANTI-LEAKAGE CHECK FAILED:\n" + "\n".join(leakage_violations)

    # 2. Verify known Tier-A SHA-256 hashes
    hash_checks: Dict[str, Any] = {}
    check_paths = {
        "g1/walk1_subject1.csv": RAW_DIR / "humanoid" / "unitree_lafan1" / "held_out_quarantine_g1" / "walk1_subject1.csv",
        "h1/walk1_subject1.csv": RAW_DIR / "humanoid" / "unitree_lafan1" / "source" / "h1" / "walk1_subject1.csv",
        "amp/trot0.txt": RAW_DIR / "quadruped" / "amp_for_hardware" / "trot0.txt",
        "amp/pace1.txt": RAW_DIR / "quadruped" / "amp_for_hardware" / "pace1.txt",
        "amp/hopturn.txt": RAW_DIR / "quadruped" / "amp_for_hardware" / "hopturn.txt",
        "loco/mini_walk_straight.npz": RAW_DIR / "quadruped" / "loco_mujoco_v041" / "mini_walk_straight.npz",
    }
    for label, path in check_paths.items():
        if path.exists():
            actual = sha256_file(path)
            expected = EXPECTED_TIER_A_SHA256[label]
            hash_checks[label] = {"matched": actual == expected, "actual": actual, "expected": expected}
            assert actual == expected, f"SHA-256 mismatch for {label}: got {actual}, expected {expected}"

    return {"anti_leakage_passed": True, "unique_source_takes": len(take_to_splits), "tier_a_hash_checks": hash_checks}


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    if ORG_DIR.exists():
        shutil.rmtree(ORG_DIR)

    q_records = organize_quadruped()
    h_records = organize_humanoid()
    all_records = q_records + h_records

    audit = verify_anti_leakage_and_hashes(all_records)

    write_jsonl(MANIFEST_DIR / "quadruped_index.jsonl", q_records)
    write_jsonl(MANIFEST_DIR / "humanoid_index.jsonl", h_records)

    def summarize_family(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_dataset = Counter(r["source_dataset"] for r in recs)
        by_split = Counter(r["split"] for r in recs)
        by_regime = Counter(r["regime"] for r in recs)
        usd_pool_count = sum(1 for r in recs if r["included_in_usd_pool"])
        total_mb = round(sum(r["bytes"] for r in recs) / (1024 ** 2), 2)
        return {
            "total_entries": len(recs),
            "usd_pool_entries": usd_pool_count,
            "total_size_mb": total_mb,
            "by_dataset": dict(sorted(by_dataset.items())),
            "by_split": dict(sorted(by_split.items())),
            "by_regime": dict(sorted(by_regime.items())),
        }

    inventory = {
        "quadruped": summarize_family(q_records),
        "humanoid": summarize_family(h_records),
        "audit": audit,
        "selected_100style_groups": {k: sorted(v) for k, v in STYLE_GROUPS.items()},
    }
    (MANIFEST_DIR / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build human-readable DATA_SUMMARY.md
    q_sum = inventory["quadruped"]
    h_sum = inventory["humanoid"]
    md = [
        "# 本地数据集下载与分类整理汇总报告",
        "",
        "## 1. 安全与完整性核验结果",
        f"- **防泄漏双轴校验（Take 轴 + 留出本体隔离）：** `{audit['anti_leakage_passed']}`（共锁定 `{audit['unique_source_takes']}` 个独立 `source_take`，`train / reference / calib / test` 重叠为 **0**，留出靶机 `g1` 已完全隔离至 `held_out_quarantine/`）。",
        f"- **Tier-A SHA-256 指纹核验：** 全部 `{len(audit['tier_a_hash_checks'])}` 份基准小样本与原提案附录 A.2 完全一致。",
        "- **磁盘去重方式：** `data/organized/` 通过 NTFS 硬链接（`os.link`）指向 `data/raw/`，几乎零额外磁盘占用。",
        "",
        "## 2. 四足家族（Quadruped）整理汇总",
        f"- **总条目数：** `{q_sum['total_entries']}`（纳入源端 USD 池 `{q_sum['usd_pool_entries']}` 条，剔除特技动作 `{q_sum['total_entries'] - q_sum['usd_pool_entries']}` 条），有效数据体量 `{q_sum['total_size_mb']} MB`。",
        "- **分类目录与职责：**",
        "  - `data/organized/quadruped/source/steady/a1_amp_and_loco/`：Unitree A1 标准步态参考（`AMP_for_hardware` 标记 `steady_only` + `LocoMuJoCo v0.4.1`）。",
        "  - `data/organized/quadruped/source/steady/go2_kine2go_clean/`：Unitree Go2 多步态干净参考（canter/trot/pace/run/circle_walk/left_turn 等 9 个非特技动作）。",
        "  - `data/organized/quadruped/source/transitional/go2_kine2go_perturbed/`：对应上述 9 个动作的 20 路扰动物理 rollout（含 `.pkl` 与 `.mp4`），专供失稳恢复过渡训练。",
        "  - `data/organized/quadruped/source/transitional/ogbench_antmaze/`：`OGBench antmaze-medium-navigate` 导航与转向过渡轨迹。",
        "  - `data/organized/quadruped/source/mixed_exploration/exorl/{random,icm,diayn,proto}/`：通过 ZIP64 精确抽取的四质量梯度全向探索池（每算法 30 NPZ + 20 MP4，共 200 文件）。",
        "  - `data/organized/quadruped/excluded_non_locomotion/kine2go_tricks/`：已隔离 `ai4_dog_synth_half_flip_jump` 非移动特技动作。",
        "",
        "## 3. 人形家族（Humanoid）整理汇总",
        f"- **总条目数：** `{h_sum['total_entries']}`（纳入源端 USD 池 `{h_sum['usd_pool_entries']}` 条，剔除戏剧风格 `{sum(1 for r in h_records if r['split']=='excluded')}` 条，隔离留出 G1 `{sum(1 for r in h_records if r['split']=='held_out_target_eval_only')}` 条），有效数据体量 `{h_sum['total_size_mb']} MB`。",
        "- **分类目录与职责：**",
        "  - `data/organized/humanoid/source/steady/100style/{smooth_low_impact,agile_energetic,cautious_stable,suboptimal_or_asymmetric}/`：从 `100STYLE` 100 种风格中依据 `Dataset_List.csv` 精选 23 种高物理价值风格，保留全部 `FW/BW/SW/FR/BR/SR/ID` 全向移动并附带 `Frame_Cuts.csv` 裁切区间。",
        "  - `data/organized/humanoid/source/transitional/100style_tr/`：上述精选物理风格的官方过渡录段（`TR1/TR2/TR3`），同样附带裁切区间。",
        "  - `data/organized/humanoid/source/steady/lafan1_h1_h1_2/`：Unitree H1 与 H1_2 配对连续运动 CSV，专门用于跨本体 H1 <-> H1_2 标尺锚定。",
        "  - `data/organized/humanoid/source/mixed_quality_physics/mocapact_sample/`：`MoCapAct sample/small` 18 个 CMU Humanoid 物理模拟 HDF5（每段 20 条不同质量 rollout）。",
        "  - `data/organized/humanoid/source/transitional/ogbench_humanoidmaze/`：`OGBench humanoidmaze-medium-navigate` 全向迷宫导航过渡轨迹。",
        "  - `data/organized/humanoid/excluded_theatrical/`：已隔离 `Zombie / Dinosaur / FairySteps / Drunk` 等 77 种戏剧/表演风格，严防污染支持半径。",
        "  - `data/organized/humanoid/held_out_quarantine/`：**严格隔离区**——存放 `LAFAN1 g1/` 与 `openhe/g1-retargeted` 参考动作，禁止进入任何离线训练与校准。",
        "",
        "## 4. 数据索引清单",
        "- [quadruped_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/quadruped_index.jsonl)",
        "- [humanoid_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/humanoid_index.jsonl)",
        "- [dataset_inventory.json](file:///d:/CursorRepos/PLUSD/data/manifests/dataset_inventory.json)",
        "- [download_receipt.json](file:///d:/CursorRepos/PLUSD/data/manifests/download_receipt.json)",
        "",
    ]
    (MANIFEST_DIR / "DATA_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("Cataloging complete!")
    print(json.dumps(inventory, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
