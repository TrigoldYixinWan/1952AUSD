"""Reusable loader associating V-JEPA 2 tokens/summaries with exact video/BVH frames."""

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import torch


DEFAULT_SQLITE = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\vjepa_clip_index.sqlite")
DEFAULT_SUMMARIES_DIR = Path(r"d:\CursorRepos\PLUSD\data\vjepa_cache\summaries")


class VJEPAClipStore:
    """Random-access store for V-JEPA 2 representations and source frame correspondence."""

    def __init__(
        self,
        sqlite_path: Path = DEFAULT_SQLITE,
        summaries_dir: Path = DEFAULT_SUMMARIES_DIR,
        max_cached_shards: int = 4,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.summaries_dir = Path(summaries_dir)
        self.max_cached_shards = max_cached_shards
        self._conn = sqlite3.connect(str(self.sqlite_path))
        self._conn.row_factory = sqlite3.Row
        self._summaries: Dict[str, dict] = {}
        self._shard_cache: Dict[str, dict] = {}
        self._shard_order: List[str] = []

    def close(self) -> None:
        self._conn.close()

    def _get_summary_bundle(self, morphology: str) -> dict:
        if morphology not in self._summaries:
            npz_path = self.summaries_dir / f"{morphology}_summaries.npz"
            with np.load(npz_path, allow_pickle=False) as data:
                self._summaries[morphology] = {
                    "global_mean_fp32": data["global_mean_fp32"],
                    "temporal_mean_fp16": data["temporal_mean_fp16"],
                    "vjepa_changepoint_score": data["vjepa_changepoint_score"],
                    "temporal_smoothness_score": data["temporal_smoothness_score"],
                }
        return self._summaries[morphology]

    def _load_shard(self, shard_path: str) -> dict:
        if shard_path in self._shard_cache:
            self._shard_order.remove(shard_path)
            self._shard_order.append(shard_path)
            return self._shard_cache[shard_path]
        data = torch.load(shard_path, map_location="cpu", weights_only=True)
        self._shard_cache[shard_path] = data
        self._shard_order.append(shard_path)
        while len(self._shard_order) > self.max_cached_shards:
            evict = self._shard_order.pop(0)
            del self._shard_cache[evict]
        return data

    def query(
        self,
        morphology_family: Optional[str] = None,
        source_dataset: Optional[str] = None,
        split: Optional[str] = None,
        regime: Optional[str] = None,
        style_group: Optional[str] = None,
        movement_code: Optional[str] = None,
        source_take: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[dict]:
        """Query clip metadata rows matching any combination of filters."""
        clauses = []
        params: List[object] = []
        for col, val in [
            ("morphology_family", morphology_family),
            ("source_dataset", source_dataset),
            ("split", split),
            ("regime", regime),
            ("style_group", style_group),
            ("movement_code", movement_code),
            ("source_take", source_take),
        ]:
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)

        sql = "SELECT * FROM clips"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY clip_id"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_meta(r) for r in rows]

    @staticmethod
    def _row_to_meta(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["sampled_frame_indices"] = json.loads(d.pop("sampled_frame_indices_json"))
        bvh_frames = d.pop("source_bvh_sampled_frames_json")
        d["source_bvh_sampled_frames"] = json.loads(bvh_frames) if bvh_frames is not None else None
        d["temporal_token_to_frames"] = json.loads(d.pop("temporal_token_to_frames_json"))
        tok_bvh = d.pop("temporal_token_to_bvh_frames_json")
        d["temporal_token_to_bvh_frames"] = json.loads(tok_bvh) if tok_bvh is not None else None
        return d

    @staticmethod
    def _decode_frames(mp4_path: str, indices: List[int]) -> np.ndarray:
        wanted = set(indices)
        max_idx = max(indices)
        decoded: Dict[int, np.ndarray] = {}
        with av.open(mp4_path) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in wanted:
                    decoded[idx] = frame.to_ndarray(format="rgb24")
                if idx >= max_idx and len(decoded) == len(wanted):
                    break
        avail = sorted(decoded.keys())
        return np.stack([decoded[min(avail, key=lambda x: abs(x - t))] for t in indices], axis=0)

    def get_clip(self, clip_id: str, decode_video: bool = True) -> dict:
        """Load full [8,16,16,1024] tokens, temporal/global means, optional frames, and meta."""
        row = self._conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown clip_id: {clip_id}")
        meta = self._row_to_meta(row)

        shard = self._load_shard(meta["shard_path"])
        s_idx = int(meta["shard_idx"])
        assert shard["clip_ids"][s_idx] == clip_id, f"Shard alignment mismatch for {clip_id}"
        tokens = shard["tokens"][s_idx]  # [8, 16, 16, 1024] float16

        bundle = self._get_summary_bundle(meta["morphology_family"])
        m_idx = int(meta["summary_idx"])
        temporal_mean = bundle["temporal_mean_fp16"][m_idx]
        global_mean = bundle["global_mean_fp32"][m_idx]

        frames = (
            self._decode_frames(meta["mp4_path"], meta["sampled_frame_indices"])
            if decode_video
            else None
        )
        return {
            "tokens": tokens,
            "temporal_mean": temporal_mean,
            "global_mean": global_mean,
            "decoded_frames": frames,
            "meta": meta,
        }

    def get_frame_range_for_token(
        self, clip_id: str, temporal_token_idx: int
    ) -> Tuple[List[int], Optional[List[int]]]:
        """Return (mp4_frame_pair, bvh_frame_pair_or_None) for temporal tubelet t in [0..7]."""
        row = self._conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown clip_id: {clip_id}")
        meta = self._row_to_meta(row)
        t_pair = meta["temporal_token_to_frames"][temporal_token_idx]
        b_pair = (
            meta["temporal_token_to_bvh_frames"][temporal_token_idx]
            if meta["temporal_token_to_bvh_frames"] is not None
            else None
        )
        return t_pair, b_pair
