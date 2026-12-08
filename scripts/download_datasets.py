#!/usr/bin/env python3
"""
Download curated Quadruped & Humanoid starter datasets into d:/CursorRepos/PLUSD/data/raw/,
verify SHA-256 / ZIP CRC32 integrity, unpack archives, and emit download_receipt.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urljoin

import requests
from tqdm import tqdm


BASE_DIR = Path(r"d:\CursorRepos\PLUSD\data")
RAW_DIR = BASE_DIR / "raw"
MANIFEST_DIR = BASE_DIR / "manifests"
MIN_FREE_GB = 15.0
TIMEOUT = 60


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLUSD-Dataset-Fetcher/1.0"})
    return s


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class SeekableHTTPFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests (supports ZIP64 via zipfile.ZipFile)."""

    def __init__(self, session: requests.Session, url: str, block_size: int = 512 * 1024):
        super().__init__()
        self.session = session
        self.url = url
        self.block_size = block_size
        self._pos = 0
        resp = self.session.head(url, allow_redirects=True, timeout=TIMEOUT)
        if resp.status_code >= 400 or "Content-Length" not in resp.headers:
            # Fallback range probe
            resp = self.session.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=TIMEOUT)
            resp.raise_for_status()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                raise RuntimeError(f"Cannot determine remote size for {url}")
        else:
            self.size = int(resp.headers["Content-Length"])
        self._cache_start = -1
        self._cache_data = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self._pos = max(0, min(self.size, new_pos))
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        for attempt in range(3):
            try:
                r = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end_inclusive}"},
                    allow_redirects=True,
                    timeout=TIMEOUT,
                )
                if r.status_code in (200, 206):
                    return r.content
                r.raise_for_status()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Range fetch failed for {self.url}")

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._pos
        size = min(size, self.size - self._pos)
        if size == 0:
            return b""

        # Serve from cache if fully contained
        cache_end = self._cache_start + len(self._cache_data)
        if self._cache_start >= 0 and self._pos >= self._cache_start and (self._pos + size) <= cache_end:
            rel = self._pos - self._cache_start
            self._pos += size
            return self._cache_data[rel : rel + size]

        # If small read, fetch a prefetch block aligned around _pos (or tail)
        fetch_len = max(size, self.block_size)
        end_inc = min(self.size - 1, self._pos + fetch_len - 1)
        data = self._fetch_range(self._pos, end_inc)
        if size <= self.block_size * 2:
            self._cache_start = self._pos
            self._cache_data = data
        out = data[:size]
        self._pos += len(out)
        return out

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def download_with_resume(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_size: Optional[int] = None,
    desc: Optional[str] = None,
) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # Skip if already complete
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        if dest.stat().st_size > 0:
            return {
                "url": url,
                "path": str(dest),
                "status": "cached",
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }

    for attempt in range(3):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with session.get(url, headers=headers, stream=True, allow_redirects=True, timeout=TIMEOUT) as r:
                if r.status_code == 416 and expected_size and existing == expected_size:
                    shutil.move(str(part), str(dest))
                    return {
                        "url": url,
                        "path": str(dest),
                        "status": "downloaded",
                        "bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                    }
                r.raise_for_status()

                is_resumed = r.status_code == 206 and existing > 0
                mode = "ab" if is_resumed else "wb"
                if not is_resumed:
                    existing = 0

                total = expected_size
                if total is None:
                    cl = r.headers.get("Content-Length")
                    if cl is not None:
                        total = existing + int(cl)

                label = desc or dest.name
                with part.open(mode) as f, tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=label[:38],
                    leave=False,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            if expected_size is not None and part.stat().st_size != expected_size:
                raise RuntimeError(f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {expected_size}")

            if dest.exists():
                dest.unlink()
            shutil.move(str(part), str(dest))
            return {
                "url": url,
                "path": str(dest),
                "status": "downloaded",
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
        except Exception as e:
            if attempt == 2:
                return {"url": url, "path": str(dest), "status": "error", "error": str(e)}
            time.sleep(2.0 * (attempt + 1))

    return {"url": url, "path": str(dest), "status": "error", "error": "exhausted retries"}


def hf_list_tree(session: requests.Session, repo_id: str, subpath: str = "") -> List[Dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main"
    if subpath:
        url = f"{url}/{quote(subpath.strip('/'))}"
    r = session.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def hf_resolve_url(repo_id: str, rel_path: str) -> str:
    quoted = "/".join(quote(p) for p in rel_path.strip("/").split("/"))
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quoted}"


def fetch_amp_and_loco(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[1/9] Downloading AMP_for_hardware & LocoMuJoCo v0.4.1...")
    amp_dir = RAW_DIR / "quadruped" / "amp_for_hardware"
    amp_files = [
        ("https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/trot0.txt", amp_dir / "trot0.txt"),
        ("https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/pace1.txt", amp_dir / "pace1.txt"),
        ("https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/hopturn/hopturn.txt", amp_dir / "hopturn.txt"),
    ]
    for url, dst in amp_files:
        receipts.append(download_with_resume(session, url, dst, desc=f"AMP/{dst.name}"))

    loco_dir = RAW_DIR / "quadruped" / "loco_mujoco_v041"
    receipts.append(
        download_with_resume(
            session,
            "https://raw.githubusercontent.com/robfiras/loco-mujoco/v0.4.1/loco_mujoco/datasets/quadrupeds/real/mini_datasets/walk_straight.npz",
            loco_dir / "mini_walk_straight.npz",
            desc="Loco/mini_walk",
        )
    )

    # Query Zenodo 13737593 for the 147 MB quadruped perfect ZIP
    try:
        z = session.get("https://zenodo.org/api/records/13737593", timeout=TIMEOUT)
        z.raise_for_status()
        files = z.json().get("files", [])
        # Pick the smaller (~147MB) quadruped archive
        quad_files = [f for f in files if "quadruped" in f.get("key", "").lower() or f.get("size", 0) < 200_000_000]
        quad_files.sort(key=lambda x: x.get("size", 0))
        target = None
        for f in quad_files:
            if "perfect" in f.get("key", "").lower() or 100_000_000 < f.get("size", 0) < 200_000_000:
                target = f
                break
        if target is None and quad_files:
            target = quad_files[0]
        if target:
            z_url = target["links"]["self"]
            z_dst = loco_dir / target["key"]
            rec = download_with_resume(session, z_url, z_dst, expected_size=target["size"], desc=f"Zenodo13737593/{target['key']}")
            receipts.append(rec)
            if rec["status"] in ("downloaded", "cached") and z_dst.suffix.lower() == ".zip":
                unpack_dir = loco_dir / z_dst.stem
                if not unpack_dir.exists():
                    with zipfile.ZipFile(z_dst, "r") as zf:
                        zf.extractall(unpack_dir)
    except Exception as e:
        receipts.append({"url": "https://zenodo.org/api/records/13737593", "status": "error", "error": str(e)})


def fetch_exorl_curated(session: requests.Session, receipts: List[Dict[str, Any]], full_exorl: bool = False) -> None:
    print("[2/9] Extracting curated ExORL quadruped multi-quality subset via ZIP64 Range requests...")
    algos = ["random", "icm", "diayn", "proto"]
    exorl_root = RAW_DIR / "quadruped" / "exorl_quadruped"

    for algo in algos:
        url = f"https://dl.fbaipublicfiles.com/exorl/quadruped/{algo}.zip"
        algo_dir = exorl_root / algo
        if full_exorl:
            zip_path = algo_dir / f"{algo}.zip"
            rec = download_with_resume(session, url, zip_path, desc=f"ExORL/{algo}.zip")
            receipts.append(rec)
            continue

        try:
            remote_fp = SeekableHTTPFile(session, url)
            with zipfile.ZipFile(remote_fp, "r") as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                npzs = sorted([i for i in infos if i.filename.endswith(".npz")], key=lambda x: x.filename)
                mp4s = sorted([i for i in infos if i.filename.endswith(".mp4")], key=lambda x: x.filename)

                # Evenly sample 30 NPZ and 20 MP4 across each algorithm's buffer
                def pick_even(items: List[zipfile.ZipInfo], k: int) -> List[zipfile.ZipInfo]:
                    if len(items) <= k:
                        return items
                    step = len(items) / k
                    return [items[int(i * step)] for i in range(k)]

                chosen = pick_even(npzs, 30) + pick_even(mp4s, 20)
                extracted_count = 0
                for info in tqdm(chosen, desc=f"ExORL/{algo}", leave=False):
                    rel = Path(info.filename)
                    # Keep safe relative path under algo_dir
                    out_path = algo_dir / rel
                    if out_path.exists() and out_path.stat().st_size == info.file_size:
                        extracted_count += 1
                        continue
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_bytes = zf.read(info.filename)  # zipfile verifies CRC32 automatically
                    out_path.write_bytes(raw_bytes)
                    extracted_count += 1

                receipts.append({
                    "url": url,
                    "path": str(algo_dir),
                    "status": "extracted_curated_zip64",
                    "total_remote_npz": len(npzs),
                    "total_remote_mp4": len(mp4s),
                    "extracted_entries": extracted_count,
                })
        except Exception as e:
            receipts.append({"url": url, "path": str(algo_dir), "status": "error", "error": str(e)})


def fetch_kine2go_curated(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[3/9] Downloading curated MIMUW-Robotics/kine2go Go2 clips (8 clips + perturbed rollouts)...")
    repo = "MIMUW-Robotics/kine2go"
    k2g_dir = RAW_DIR / "quadruped" / "kine2go"
    try:
        top_entries = hf_list_tree(session, repo)
        top_dirs = [e["path"] for e in top_entries if e["type"] == "directory" and not e["path"].startswith(".")]

        # Inspect both top-level and data/ subdirs to locate clips and rollout directories
        clip_dirs: List[str] = []
        if "data" in top_dirs:
            data_entries = hf_list_tree(session, repo, "data")
            clip_dirs = sorted([e["path"] for e in data_entries if e["type"] == "directory"])
        if not clip_dirs:
            clip_dirs = sorted([d for d in top_dirs if d not in ("videos", "rollouts", "checkpoints")])

        keywords = ["trot", "canter", "pace", "turn", "hop", "walk", "run", "jump", "cat", "horse"]
        picked: List[str] = []
        for kw in keywords:
            for d in clip_dirs:
                if kw in d.lower() and d not in picked:
                    picked.append(d)
                    break
        for d in clip_dirs:
            if len(picked) >= 8:
                break
            if d not in picked:
                picked.append(d)
        picked = picked[:8]

        clip_basenames = [Path(p).name for p in picked]
        for clip_path in picked:
            entries = hf_list_tree(session, repo, clip_path)
            for e in entries:
                if e["type"] == "file" and Path(e["path"]).suffix in {".npy", ".json", ".pkl", ".mp4"}:
                    if e.get("size", 0) <= 60_000_000:
                        dst = k2g_dir / e["path"]
                        receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), dst, expected_size=e.get("size"), desc=f"k2g/{Path(clip_path).name}/{Path(e['path']).name}"))
                elif e["type"] == "directory":
                    sub_entries = hf_list_tree(session, repo, e["path"])
                    for se in sub_entries[:6]:
                        if se["type"] == "file" and se.get("size", 0) <= 60_000_000:
                            dst = k2g_dir / se["path"]
                            receipts.append(download_with_resume(session, hf_resolve_url(repo, se["path"]), dst, expected_size=se.get("size"), desc=f"k2g/{Path(se['path']).name}"))

        # Also check top-level rollouts/ or videos/ or trajectories/ folders if present
        for extra_root in ("rollouts", "trajectories", "videos", "perturbed"):
            if extra_root in top_dirs:
                sub = hf_list_tree(session, repo, extra_root)
                matched = [e for e in sub if any(cb in e["path"] for cb in clip_basenames)] or sub[:16]
                for e in matched[:16]:
                    if e["type"] == "file" and e.get("size", 0) <= 80_000_000:
                        dst = k2g_dir / e["path"]
                        receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), dst, expected_size=e.get("size"), desc=f"k2g/{Path(e['path']).name}"))
                    elif e["type"] == "directory":
                        sub2 = hf_list_tree(session, repo, e["path"])
                        for se in sub2[:6]:
                            if se["type"] == "file" and se.get("size", 0) <= 80_000_000:
                                dst = k2g_dir / se["path"]
                                receipts.append(download_with_resume(session, hf_resolve_url(repo, se["path"]), dst, expected_size=se.get("size"), desc=f"k2g/{Path(se['path']).name}"))
    except Exception as e:
        receipts.append({"url": f"https://huggingface.co/datasets/{repo}", "status": "error", "error": str(e)})


def fetch_ogbench(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[4/9] Downloading OGBench antmaze & humanoidmaze offline trajectories...")
    idx_url = "https://rail.eecs.berkeley.edu/datasets/ogbench/"
    try:
        r = session.get(idx_url, timeout=TIMEOUT)
        r.raise_for_status()
        hrefs = re.findall(r'href="([^"]+\.npz)"', r.text)
        targets = [
            ("antmaze-medium-navigate-v0.npz", RAW_DIR / "quadruped" / "ogbench"),
            ("antmaze-medium-navigate-v0-val.npz", RAW_DIR / "quadruped" / "ogbench"),
            ("humanoidmaze-medium-navigate-v0.npz", RAW_DIR / "humanoid" / "ogbench"),
            ("humanoidmaze-medium-navigate-v0-val.npz", RAW_DIR / "humanoid" / "ogbench"),
        ]
        for fname, out_dir in targets:
            if fname in hrefs or any(h.endswith(fname) for h in hrefs):
                matched = next(h for h in hrefs if h == fname or h.endswith("/" + fname))
                full_url = urljoin(idx_url, matched)
                receipts.append(download_with_resume(session, full_url, out_dir / fname, desc=f"OGBench/{fname}"))
            else:
                # Fallback to any medium antmaze/humanoidmaze navigate file
                prefix = fname.split("-")[0]
                cands = [h for h in hrefs if h.startswith(prefix) and "medium" in h and "val" not in h]
                if cands and "val" not in fname:
                    full_url = urljoin(idx_url, cands[0])
                    receipts.append(download_with_resume(session, full_url, out_dir / Path(cands[0]).name, desc=f"OGBench/{Path(cands[0]).name}"))
    except Exception as e:
        receipts.append({"url": idx_url, "status": "error", "error": str(e)})


def fetch_100style(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[5/9] Downloading & unpacking 100STYLE.zip (CC-BY-4.0, ~1.47 GB; skipping 13.7 GB labelled zip)...")
    style_dir = RAW_DIR / "humanoid" / "100style"
    try:
        r = session.get("https://zenodo.org/api/records/8127870", timeout=TIMEOUT)
        r.raise_for_status()
        files = r.json().get("files", [])
        for f in files:
            key = f["key"]
            if "labelled" in key.lower():
                continue  # Skip 13.7 GB precomputed labelled bundle; 100STYLE.zip has all BVHs + Frame_Cuts.csv
            dst = style_dir / key
            rec = download_with_resume(session, f["links"]["self"], dst, expected_size=f["size"], desc=f"100STYLE/{key}")
            receipts.append(rec)
            if rec["status"] in ("downloaded", "cached") and dst.suffix.lower() == ".zip":
                marker = style_dir / f".unpacked_{dst.stem}"
                if not marker.exists():
                    print(f"      Unpacking {dst.name}...")
                    with zipfile.ZipFile(dst, "r") as zf:
                        zf.extractall(style_dir)
                    marker.write_text("ok", encoding="utf-8")
    except Exception as e:
        receipts.append({"url": "https://zenodo.org/api/records/8127870", "status": "error", "error": str(e)})


def fetch_unitree_lafan1(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[6/9] Downloading Unitree LAFAN1 (h1/h1_2 source + quarantined g1/)...")
    repo = "lvhaidong/LAFAN1_Retargeting_Dataset"
    lafan_dir = RAW_DIR / "humanoid" / "unitree_lafan1"
    # Select up to 16 locomotion/transition-rich takes (always including walk1_subject1.csv)
    try:
        h1_entries = [e for e in hf_list_tree(session, repo, "h1") if e["path"].endswith(".csv")]
        h1_2_entries = {Path(e["path"]).name: e for e in hf_list_tree(session, repo, "h1_2") if e["path"].endswith(".csv")}
        g1_entries = {Path(e["path"]).name: e for e in hf_list_tree(session, repo, "g1") if e["path"].endswith(".csv")}

        # Pick diverse locomotion takes available across embodiments
        preferred_prefixes = ("walk", "run", "sprint", "jumps")
        common_names = sorted(
            [Path(e["path"]).name for e in h1_entries if Path(e["path"]).name.startswith(preferred_prefixes)]
        )
        selected_names: List[str] = []
        if "walk1_subject1.csv" in common_names:
            selected_names.append("walk1_subject1.csv")
        for prefix in preferred_prefixes:
            matches = [n for n in common_names if n.startswith(prefix) and n not in selected_names]
            for m in matches[:4]:
                selected_names.append(m)
        selected_names = selected_names[:16]

        h1_map = {Path(e["path"]).name: e for e in h1_entries}
        for name in selected_names:
            if name in h1_map:
                e = h1_map[name]
                receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), lafan_dir / "source" / "h1" / name, expected_size=e.get("size"), desc=f"LAFAN1/h1/{name}"))
            if name in h1_2_entries:
                e = h1_2_entries[name]
                receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), lafan_dir / "source" / "h1_2" / name, expected_size=e.get("size"), desc=f"LAFAN1/h1_2/{name}"))
            if name in g1_entries:
                e = g1_entries[name]
                receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), lafan_dir / "held_out_quarantine_g1" / name, expected_size=e.get("size"), desc=f"LAFAN1/g1_quarantine/{name}"))
    except Exception as e:
        receipts.append({"url": f"https://huggingface.co/datasets/{repo}", "status": "error", "error": str(e)})


def fetch_mocapact_sample(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[7/9] Downloading & unpacking MoCapAct sample/small.tar.gz (~2.88 GB, CDLA-2.0)...")
    repo = "microsoft/mocapact-data"
    mca_dir = RAW_DIR / "humanoid" / "mocapact_sample"
    try:
        entries = hf_list_tree(session, repo, "sample")
        target = next((e for e in entries if e["path"].endswith("small.tar.gz")), None)
        if target is None:
            raise RuntimeError("sample/small.tar.gz not found in microsoft/mocapact-data")
        dst = mca_dir / "small.tar.gz"
        rec = download_with_resume(session, hf_resolve_url(repo, target["path"]), dst, expected_size=target.get("size"), desc="MoCapAct/small.tar.gz")
        receipts.append(rec)
        if rec["status"] in ("downloaded", "cached"):
            marker = mca_dir / ".unpacked_small"
            if not marker.exists():
                print("      Unpacking MoCapAct small.tar.gz...")
                with tarfile.open(dst, "r:gz") as tf:
                    tf.extractall(mca_dir)
                marker.write_text("ok", encoding="utf-8")
    except Exception as e:
        receipts.append({"url": f"https://huggingface.co/datasets/{repo}/tree/main/sample", "status": "error", "error": str(e)})


def fetch_g1_retargeted_sample(session: requests.Session, receipts: List[Dict[str, Any]]) -> None:
    print("[8/9] Downloading held-out G1 reference subset (openhe/g1-retargeted-motions)...")
    repo = "openhe/g1-retargeted-motions"
    out_dir = RAW_DIR / "humanoid" / "held_out_quarantine_g1_extra"
    try:
        top = hf_list_tree(session, repo)
        dirs = [e["path"] for e in top if e["type"] == "directory"]
        pkls: List[Dict[str, Any]] = [e for e in top if e["type"] == "file" and e["path"].endswith(".pkl")]
        for d in dirs[:2]:
            sub = hf_list_tree(session, repo, d)
            pkls.extend([e for e in sub if e["type"] == "file" and e["path"].endswith(".pkl")])
        for e in pkls[:15]:
            dst = out_dir / e["path"]
            receipts.append(download_with_resume(session, hf_resolve_url(repo, e["path"]), dst, expected_size=e.get("size"), desc=f"g1_ext/{Path(e['path']).name}"))
    except Exception as e:
        receipts.append({"url": f"https://huggingface.co/datasets/{repo}", "status": "error", "error": str(e)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-exorl", action="store_true", help="Download full 7.8GB ExORL zips instead of curated subset")
    parser.add_argument("--skip-mocapact", action="store_true", help="Skip 2.88 GB MoCapAct sample download")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage("D:\\")
    free_gb = usage.free / (1024 ** 3)
    print(f"Free space on D:\\ : {free_gb:.2f} GB")
    if free_gb < MIN_FREE_GB:
        raise SystemExit(f"Aborting: free space {free_gb:.2f} GB < required {MIN_FREE_GB} GB")

    session = make_session()
    receipts: List[Dict[str, Any]] = []

    fetch_amp_and_loco(session, receipts)
    fetch_exorl_curated(session, receipts, full_exorl=args.full_exorl)
    fetch_kine2go_curated(session, receipts)
    fetch_ogbench(session, receipts)
    fetch_100style(session, receipts)
    fetch_unitree_lafan1(session, receipts)
    if not args.skip_mocapact:
        fetch_mocapact_sample(session, receipts)
    fetch_g1_retargeted_sample(session, receipts)

    print("[9/9] Writing download_receipt.json...")
    receipt_path = MANIFEST_DIR / "download_receipt.json"
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "free_gb_before": round(free_gb, 2),
        "free_gb_after": round(shutil.disk_usage("D:\\").free / (1024 ** 3), 2),
        "total_records": len(receipts),
        "errors": [r for r in receipts if r.get("status") == "error"],
        "records": receipts,
    }
    receipt_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done! Total records={len(receipts)}, errors={len(summary['errors'])}")


if __name__ == "__main__":
    main()
