"""PLUSD collaborative preference annotator."""

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import tempfile
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse


ROOT_DIR = Path(__file__).resolve().parent.parent
ANNOT_DIR = ROOT_DIR / "data" / "annotations"
V3_DIR = ANNOT_DIR / "v3_multi_embodiment"
QUEUE_DIR = V3_DIR / "queues"
LABELS_DIR = V3_DIR / "labels"
EXPORTS_DIR = V3_DIR / "exports"
VIDEO_MAP_PATH = QUEUE_DIR / "clip_video_map.json"
MANIFEST_PATH = QUEUE_DIR / "queue_manifest.json"
INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"

ANNOTATORS = ["ann_01", "ann_02", "ann_03"]
MORPHOLOGIES = ["quadruped", "humanoid"]
ROLES = ["admin", *ANNOTATORS]
STATE_LOCK = threading.RLock()
CLIENT_DISCONNECTED = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _atomic_write(path: Path, rows: List[dict], private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as fh:
            tmp = Path(fh.name)
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if private:
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _load_tokens() -> Dict[str, str]:
    path = ANNOT_DIR / "access_tokens.json"
    try:
        existing = _load_json(path)
    except FileNotFoundError:
        existing = {}
    if not isinstance(existing, dict):
        raise ValueError("Access tokens must be stored as a JSON object")

    tokens = {}
    for role in ROLES:
        token = existing.get(role)
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", token) or token in tokens.values():
            token = secrets.token_urlsafe(12)
            while token in tokens.values() or token in existing.values():
                token = secrets.token_urlsafe(12)
        tokens[role] = token
    if tokens != existing:
        _atomic_write(path, [tokens], private=True)
    return tokens


def _is_shared_vote(row: dict) -> bool:
    return (row.get("split") in ("calib", "test")
            and row.get("pair_source") != "qc_flip_repeat" and row.get("label") is not None)


class AnnotationState:
    """In-memory index of queues, video paths, and thread-safe JSONL persistence."""

    def __init__(self) -> None:
        with STATE_LOCK:
            self.tokens = _load_tokens()
        self.token_roles = {token: role for role, token in self.tokens.items()}
        self._presence: Dict[str, Dict[str, dict]] = {role: {} for role in ROLES}
        self._label_cache: Dict[Tuple[str, str], List[dict]] = {}
        self.video_map: Dict[str, Dict[str, str]] = _load_json(VIDEO_MAP_PATH)
        self.video_ids = {
            morph: {self._blind_id("clip", morph, clip_id): path for clip_id, path in paths.items()}
            for morph, paths in self.video_map.items()
        }
        self.manifest: dict = _load_json(MANIFEST_PATH)
        if self.manifest.get("version") != "3.0":
            raise RuntimeError(f"Expected queue manifest version 3.0, got {self.manifest.get('version')!r}")
        for morph, clips in self.video_map.items():
            for cid, mp4_path in clips.items():
                norm = mp4_path.replace("\\", "/").lower()
                if "/v3_multi_embodiment/" not in norm:
                    raise RuntimeError(f"Non-v3 clip path detected for {morph}/{cid}: {mp4_path}")
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self.queues: Dict[Tuple[str, str], List[dict]] = {}
        self.queue_by_id: Dict[Tuple[str, str], Dict[str, dict]] = {}
        for morph in MORPHOLOGIES:
            for ann in ANNOTATORS:
                qp = QUEUE_DIR / f"{morph}_{ann}_queue.jsonl"
                rows = _read_jsonl(qp)
                self.queues[(morph, ann)] = rows
                self.queue_by_id[(morph, ann)] = {
                    self._blind_id("pair", morph, r["pair_id"]): r for r in rows
                }
                with STATE_LOCK:
                    try:
                        self._label_cache[(morph, ann)] = _read_jsonl(self.label_file(morph, ann))
                    except FileNotFoundError:
                        self._label_cache[(morph, ann)] = []

    def _blind_id(self, kind: str, morph: str, value: str) -> str:
        key = self.tokens["admin"].encode()
        message = f"{kind}/{morph}/{value}".encode()
        return hmac.new(key, message, hashlib.sha256).hexdigest()[:24]

    def _video_url(self, morph: str, clip_id: str) -> str:
        return f"/video/{morph}/{self._blind_id('clip', morph, clip_id)}.mp4"

    @staticmethod
    def label_file(morph: str, ann: str) -> Path:
        return LABELS_DIR / f"{morph}_{ann}_preferences_v3.jsonl"

    def read_labels(self, morph: str, ann: str) -> List[dict]:
        with STATE_LOCK:
            return [row.copy() for row in self._label_cache[(morph, ann)]]

    def append_label(self, morph: str, ann: str, record: dict) -> None:
        with STATE_LOCK:
            key = (morph, ann)
            # Deduplicate if already submitted
            rows = [r for r in self._label_cache[key] if r["pair_id"] != record["pair_id"]]
            rows.append(record.copy())
            _atomic_write(self.label_file(morph, ann), rows)
            self._label_cache[key] = rows

    def undo_last(self, morph: str, ann: str) -> Optional[dict]:
        with STATE_LOCK:
            key = (morph, ann)
            rows = self._label_cache[key]
            if not rows:
                return None
            _atomic_write(self.label_file(morph, ann), rows[:-1])
            self._label_cache[key] = rows[:-1]
            return rows[-1]

    def update_presence(self, role: str, client_id: str, morph: str) -> None:
        with STATE_LOCK:
            now = time.time()
            clients = {cid: client for cid, client in self._presence[role].items()
                       if now - client["last_seen"] <= 45}
            clients[client_id] = {"last_seen": now, "morphology": morph}
            self._presence[role] = clients

    def team_status(self, morph: str) -> dict:
        with STATE_LOCK:
            now = time.time()
            shared_ids = []
            per_ann = {}
            for ann in ANNOTATORS:
                rows = self._label_cache[(morph, ann)]
                queue = self.queue_by_id[(morph, ann)]
                queue_ids = {row["pair_id"] for row in queue.values()}
                shared_ids.append({row["pair_id"] for row in rows if _is_shared_vote(row)})
                clients = self._presence[ann].values()
                latest = max(clients, key=lambda client: client["last_seen"], default=None)
                age = max(0, now - latest["last_seen"]) if latest else None
                per_ann[ann] = {
                    "done": len(queue_ids.intersection(row["pair_id"] for row in rows)),
                    "total": len(queue),
                    "online": age is not None and age <= 45,
                    "last_seen_sec_ago": int(age) if age is not None else None,
                    "active_morphology": latest["morphology"] if latest else None,
                    "duplicate_tab": sum(now - client["last_seen"] <= 30 for client in clients) > 1,
                }
            return {"morphology": morph, "shared_all_3_done": len(set.intersection(*shared_ids)),
                    "per_annotator": per_ann}

    def get_next_item(self, morph: str, ann: str, stage_filter: str = "all") -> dict:
        queue = self.queues[(morph, ann)]
        done_rows = self.read_labels(morph, ann)
        done_ids = {r["pair_id"] for r in done_rows}

        if stage_filter not in ("steady", "transitional"):
            stage_filter = "all"
        if stage_filter == "all":
            pool = queue
        else:
            pool = [r for r in queue if r["stage_block"] == stage_filter]

        done_in_pool = sum(1 for r in pool if r["pair_id"] in done_ids)
        remaining = [r for r in pool if r["pair_id"] not in done_ids]

        # Breakdown per stage_block
        stage_stats = {}
        for sb in ("steady", "transitional"):
            sb_rows = [r for r in queue if r["stage_block"] == sb]
            stage_stats[sb] = {
                "done": sum(1 for r in sb_rows if r["pair_id"] in done_ids),
                "total": len(sb_rows),
            }

        if not remaining:
            return {
                "finished": True,
                "morphology": morph,
                "annotator": ann,
                "stage_filter": stage_filter,
                "done": done_in_pool,
                "total": len(pool),
                "overall_done": len(done_ids),
                "overall_total": len(queue),
                "stage_stats": stage_stats,
                "can_undo": bool(done_rows),
                "item": None,
                "prefetch_urls": [],
            }

        cur = remaining[0]
        prefetch = []
        for nxt in remaining[1:3]:
            prefetch.append(self._video_url(morph, nxt["left_clip_id"]))
            prefetch.append(self._video_url(morph, nxt["right_clip_id"]))

        left_url = self._video_url(morph, cur["left_clip_id"])
        right_url = self._video_url(morph, cur["right_clip_id"])

        return {
            "finished": False,
            "morphology": morph,
            "annotator": ann,
            "stage_filter": stage_filter,
            "done": done_in_pool,
            "total": len(pool),
            "overall_done": len(done_ids),
            "overall_total": len(queue),
            "stage_stats": stage_stats,
            "can_undo": len(done_rows) > 0,
            "item": {
                "pair_id": self._blind_id("pair", morph, cur["pair_id"]),
                "stage_block": cur["stage_block"],
                "regime_k": cur["regime_k"],
                "left_clip_id": Path(left_url).stem,
                "right_clip_id": Path(right_url).stem,
                "left_video_url": left_url,
                "right_video_url": right_url,
            },
            "prefetch_urls": prefetch,
        }

    def compute_audit(self, morph: str) -> dict:
        per_ann = {}
        shared_votes: Dict[str, Dict[str, object]] = defaultdict(dict)

        with STATE_LOCK:
            labels_by_ann = {ann: self.read_labels(morph, ann) for ann in ANNOTATORS}
        for ann, rows in labels_by_ann.items():
            q_len = len(self.queues[(morph, ann)])
            by_pid = {r["pair_id"]: r for r in rows}

            lbl_counts = Counter(str(r["label"]) for r in rows)
            fast_clicks = sum(1 for r in rows if r.get("is_fast_click"))
            qc_rows = [r for r in rows if r.get("pair_source") == "qc_flip_repeat" and r.get("qc_ref_pair_id") in by_pid]
            qc_valid = [
                (r["label"], by_pid[r["qc_ref_pair_id"]]["label"])
                for r in qc_rows
                if r["label"] is not None and by_pid[r["qc_ref_pair_id"]]["label"] is not None
            ]
            qc_agree = sum(1 for a, b in qc_valid if a == b)
            qc_rate = (qc_agree / len(qc_valid)) if qc_valid else None

            valid_times = [r["elapsed_sec"] for r in rows if 0.2 <= r.get("elapsed_sec", 0) <= 60.0]
            med_sec = float(sorted(valid_times)[len(valid_times) // 2]) if valid_times else None

            per_ann[ann] = {
                "done": len(rows),
                "total": q_len,
                "label_counts": dict(lbl_counts),
                "fast_clicks": fast_clicks,
                "median_sec": round(med_sec, 2) if med_sec is not None else None,
                "qc_pairs_checked": len(qc_valid),
                "qc_consistency": round(qc_rate, 4) if qc_rate is not None else None,
            }

            for r in rows:
                if _is_shared_vote(r):
                    shared_votes[r["pair_id"]][ann] = str(r["label"])

        # Compute 3-rater Fleiss' kappa over shared pairs rated by all 3 annotators
        cats = ["1.0", "0.0", "0.5", "both_bad"]
        cat_to_idx = {c: i for i, c in enumerate(cats)}
        tri_items = [v for v in shared_votes.values() if len(v) == 3]
        fleiss_kappa = None
        exact_3_agree = None
        if len(tri_items) >= 5:
            n_raters = 3
            n_items = len(tri_items)
            mat = [[0] * len(cats) for _ in range(n_items)]
            for i, votes in enumerate(tri_items):
                for lbl in votes.values():
                    if lbl in cat_to_idx:
                        mat[i][cat_to_idx[lbl]] += 1
            p_i = [sum(c * (c - 1) for c in row) / (n_raters * (n_raters - 1)) for row in mat]
            p_bar = sum(p_i) / n_items
            col_sums = [sum(row[j] for row in mat) for j in range(len(cats))]
            total_votes = n_items * n_raters
            p_e = sum((cs / total_votes) ** 2 for cs in col_sums)
            fleiss_kappa = round((p_bar - p_e) / max(1e-8, 1.0 - p_e), 4)
            exact_3_agree = round(sum(1 for row in mat if max(row) == 3) / n_items, 4)

        # Pairwise Cohen's kappa
        pairwise_kappa = {}
        for i in range(len(ANNOTATORS)):
            for j in range(i + 1, len(ANNOTATORS)):
                a1, a2 = ANNOTATORS[i], ANNOTATORS[j]
                both = [(v[a1], v[a2]) for v in shared_votes.values() if a1 in v and a2 in v]
                if len(both) >= 5:
                    po = sum(1 for x, y in both if x == y) / len(both)
                    c1 = Counter(x for x, _ in both)
                    c2 = Counter(y for _, y in both)
                    pe = sum((c1[c] / len(both)) * (c2[c] / len(both)) for c in cats)
                    pairwise_kappa[f"{a1}_vs_{a2}"] = round((po - pe) / max(1e-8, 1.0 - pe), 4)

        return {
            "morphology": morph,
            "per_annotator": per_ann,
            "shared_rated_by_all_3": len(tri_items),
            "exact_3_agree_rate": exact_3_agree,
            "fleiss_kappa": fleiss_kappa,
            "pairwise_cohen_kappa": pairwise_kappa,
        }

    def export_merged(self, morph: str) -> dict:
        """Export deduplicated train + majority-consensus gold calib/test JSONL."""
        with STATE_LOCK:
            return self._export_merged(morph)

    def _export_merged(self, morph: str) -> dict:
        out_path = EXPORTS_DIR / f"{morph}_merged_v3.jsonl"
        merged: List[dict] = []
        shared_buckets: Dict[str, List[dict]] = defaultdict(list)

        for ann in ANNOTATORS:
            for r in self.read_labels(morph, ann):
                if r.get("pair_source") == "qc_flip_repeat" or r["label"] is None:
                    continue
                if r["split"] == "train":
                    merged.append(r)
                elif r["split"] in ("calib", "test"):
                    shared_buckets[r["pair_id"]].append(r)

        ambiguous = 0
        for pid, votes in sorted(shared_buckets.items()):
            counts = Counter(str(v["label"]) for v in votes)
            top_lbl_str, top_cnt = counts.most_common(1)[0]
            if len(votes) >= 2 and top_cnt == 1:
                ambiguous += 1
                continue
            base = dict(votes[0])
            if top_lbl_str == "1.0":
                lbl = 1.0
            elif top_lbl_str == "0.0":
                lbl = 0.0
            elif top_lbl_str == "0.5":
                lbl = 0.5
            else:
                lbl = top_lbl_str
            base["label"] = lbl
            base["annotator_id"] = "consensus_3" if len(votes) == 3 else f"consensus_{len(votes)}"
            base["vote_counts"] = dict(counts)
            merged.append(base)

        _atomic_write(out_path, merged)

        return {
            "exported_path": str(out_path),
            "total_records": len(merged),
            "ambiguous_excluded": ambiguous,
        }


def make_handler(state: AnnotationState, no_auth: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # Request URLs can contain access tokens.

        def end_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def _send_bytes(self, code: int, data: bytes, content_type: str, cookie: str = "") -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                if cookie:
                    self.send_header("Set-Cookie", cookie)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
            except CLIENT_DISCONNECTED:
                pass

        def _send_json(self, code: int, obj: dict, cookie: str = "") -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, data, "application/json; charset=utf-8", cookie)

        @staticmethod
        def _session_cookie(token: str) -> str:
            return f"plusd_token={token}; Path=/; SameSite=Lax; Max-Age=604800"

        @staticmethod
        def _identity(role: str) -> dict:
            return {"ok": True, "role": role, "is_admin": role == "admin",
                    "annotator": None if role == "admin" else role}

        def _require_auth(self, qs: dict) -> Optional[str]:
            if no_auth:
                return "admin"
            token = self.headers.get("X-Auth-Token")
            if token is None:
                token = qs.get("token", [None])[0]
            if token is None:
                try:
                    cookie = SimpleCookie(self.headers.get("Cookie", "")).get("plusd_token")
                except CookieError:
                    cookie = None
                token = cookie.value if cookie else None
            role = state.token_roles.get(token)
            if role is None:
                self._send_json(401, {"error": "Authentication required"})
            return role

        def _require_admin(self, role: str) -> bool:
            if role == "admin":
                return True
            self._send_json(403, {"error": "Admin access required"})
            return False

        def _check_annotator(self, role: str, ann: str) -> bool:
            if role == "admin" or ann == role:
                return True
            self._send_json(403, {"error": "Forbidden: locked to your annotator account"})
            return False

        def _check_morphology(self, morph: str) -> bool:
            if morph in MORPHOLOGIES:
                return True
            self._send_json(400, {"error": "Invalid morphology"})
            return False

        def _read_body_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 65536:
                raise ValueError("Invalid body length")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            return body

        def _client_id(self, body: Optional[dict] = None) -> str:
            client_id = self.headers.get("X-Client-Id") or (body or {}).get("client_id")
            return client_id if isinstance(client_id, str) and 0 < len(client_id) <= 128 else "default"

        def _serve_video(self, morph: str, clip_id: str, role: str) -> None:
            path = state.video_ids.get(morph, {}).get(clip_id)
            if not path and role == "admin":
                path = state.video_map.get(morph, {}).get(clip_id)
            if not path:
                self._send_json(404, {"error": "Unknown clip"})
                return
            try:
                fh = Path(path).open("rb")
            except OSError:
                self._send_json(404, {"error": "Video unavailable"})
                return

            try:
                with fh:
                    size = os.fstat(fh.fileno()).st_size
                    start, end = 0, size - 1
                    range_header = self.headers.get("Range")
                    if range_header is not None:
                        match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", range_header)
                        if match and match[1]:
                            start = int(match[1])
                            end = min(int(match[2]), end) if match[2] else end
                        elif match and match[2]:
                            start = max(0, size - int(match[2]))
                        else:
                            start = size
                        if start > end:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.send_header("Content-Length", "0")
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            return

                    remaining = end - start + 1
                    self.send_response(206 if range_header is not None else 200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(remaining))
                    self.send_header("Cache-Control", "private, no-store")
                    if range_header is not None:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.end_headers()
                    if self.command == "HEAD":
                        return
                    fh.seek(start)
                    while remaining:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except CLIENT_DISCONNECTED:
                pass

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query, keep_blank_values=True)

            if path in ("/", "/index.html"):
                token = qs.get("token", [""])[0]
                cookie = self._session_cookie(token) if token in state.token_roles else ""
                self._send_bytes(200, INDEX_HTML_PATH.read_bytes(), "text/html; charset=utf-8", cookie)
                return

            if not path.startswith(("/api/", "/video/")) or path in ("/api/login", "/api/logout"):
                self._send_json(404, {"error": "Not found"})
                return
            role = self._require_auth(qs)
            if role is None:
                return

            if path.startswith("/video/"):
                match = re.fullmatch(r"/video/([^/]+)/([^/]+)\.mp4", path)
                if match:
                    self._serve_video(match[1], match[2], role)
                else:
                    self._send_json(404, {"error": "Unknown clip"})
                return

            morph = qs.get("morphology", ["quadruped"])[0]
            if path == "/api/whoami":
                self._send_json(200, {**self._identity(role), "morphologies": MORPHOLOGIES,
                                      "annotators": ANNOTATORS})
            elif path == "/api/config":
                config = {"morphologies": MORPHOLOGIES, "annotators": ANNOTATORS}
                if role == "admin":
                    config["manifest"] = state.manifest
                self._send_json(200, config)
            elif path == "/api/next":
                ann = qs.get("annotator", ["ann_01" if role == "admin" else role])[0]
                if not self._check_annotator(role, ann) or not self._check_morphology(morph):
                    return
                if ann not in ANNOTATORS:
                    self._send_json(400, {"error": "Invalid annotator"})
                    return
                if self.command == "GET":
                    state.update_presence(role, self._client_id(), morph)
                stage = qs.get("stage", ["all"])[0]
                self._send_json(200, state.get_next_item(morph, ann, stage))
            elif path == "/api/team_status":
                if self._check_morphology(morph):
                    self._send_json(200, state.team_status(morph))
            elif path == "/api/audit":
                if self._require_admin(role) and self._check_morphology(morph):
                    self._send_json(200, state.compute_audit(morph))
            elif path == "/api/admin/tokens":
                if self._require_admin(role):
                    self._send_json(200, {"tokens": state.tokens})
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if not path.startswith(("/api/", "/video/")):
                self._send_json(404, {"error": "Not found"})
                return
            if path not in ("/api/login", "/api/logout"):
                role = self._require_auth(parse_qs(parsed.query, keep_blank_values=True))
                if role is None:
                    return
                if path == "/api/export_merged" and not self._require_admin(role):
                    return
            # Cross-origin browser forms can submit simple POSTs without a preflight.
            if (self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")
                    or (self.headers.get("Origin") and self.headers.get_content_type() != "application/json")):
                self._send_json(403, {"error": "Cross-origin request blocked"})
                return
            if path == "/api/logout":
                self._send_json(200, {"ok": True}, "plusd_token=; Path=/; Max-Age=0; SameSite=Lax")
                return
            try:
                body = self._read_body_json()
            except ValueError:
                error = "Invalid access code" if path == "/api/login" else "Invalid JSON body"
                self._send_json(401 if path == "/api/login" else 400, {"ok": False, "error": error})
                return
            except CLIENT_DISCONNECTED:
                return

            if path == "/api/login":
                token = body.get("token")
                role = state.token_roles.get(token) if isinstance(token, str) else None
                if role is None:
                    self._send_json(401, {"ok": False, "error": "Invalid access code"})
                else:
                    self._send_json(200, self._identity(role), self._session_cookie(token))
                return

            morph = body.get("morphology", "quadruped")
            if path in ("/api/submit", "/api/undo"):
                ann = body.get("annotator")
                if not self._check_annotator(role, ann) or not self._check_morphology(morph):
                    return
                if ann not in ANNOTATORS:
                    self._send_json(400, {"error": "Invalid annotator"})
                    return
                if path == "/api/submit":
                    self._submit(role, morph, ann, body)
                else:
                    with STATE_LOCK:
                        state.update_presence(role, self._client_id(body), morph)
                        removed = state.undo_last(morph, ann)
                        nxt = state.get_next_item(morph, ann, body.get("stage", "all"))
                    if removed and role != "admin":
                        removed = {"pair_id": state._blind_id("pair", morph, removed["pair_id"])}
                    self._send_json(200, {"ok": True, "removed": removed, "next": nxt})
            elif path == "/api/heartbeat":
                if self._check_morphology(morph):
                    state.update_presence(role, self._client_id(body), morph)
                    self._send_json(200, {"ok": True})
            elif path == "/api/export_merged":
                if self._check_morphology(morph):
                    self._send_json(200, state.export_merged(morph))
            else:
                self._send_json(404, {"error": "Not found"})

        def _submit(self, role: str, morph: str, ann: str, body: dict) -> None:
            pid = body.get("pair_id")
            qrow = state.queue_by_id[(morph, ann)].get(pid) if isinstance(pid, str) else None
            if qrow is None and role == "admin" and isinstance(pid, str):
                qrow = next((row for row in state.queues[(morph, ann)] if row["pair_id"] == pid), None)
            if qrow is None:
                self._send_json(400, {"error": "Unknown pair ID"})
                return
            try:
                elapsed = float(body.get("elapsed_sec", 0.0))
                if not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                self._send_json(400, {"error": "Invalid elapsed time"})
                return

            swapped = bool(qrow["display_order_swapped"])
            labels = {"left": 0.0 if swapped else 1.0, "right": 1.0 if swapped else 0.0,
                      "tie": 0.5, "both_bad": "both_bad", "skip": None}
            choice = body.get("choice")
            if not isinstance(choice, str) or choice not in labels:
                self._send_json(400, {"error": "Unknown choice"})
                return

            record = {
                "pair_id": qrow["pair_id"],
                "morphology_family": morph,
                "regime_k": qrow["regime_k"],
                "stage_block": qrow["stage_block"],
                "clip_a": qrow["clip_a"],
                "clip_b": qrow["clip_b"],
                "source_dataset_a": qrow["source_dataset_a"],
                "source_dataset_b": qrow["source_dataset_b"],
                "source_take_a": qrow["source_take_a"],
                "source_take_b": qrow["source_take_b"],
                "split": qrow["split"],
                "pair_source": qrow["pair_source"],
                "qc_ref_pair_id": qrow["qc_ref_pair_id"],
                "display_order_swapped": swapped,
                "raw_ui_choice": choice,
                "label": labels[choice],
                "elapsed_sec": round(elapsed, 2),
                "is_fast_click": bool(elapsed < 1.2 and choice != "skip"),
                "annotator_id": ann,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            with STATE_LOCK:
                state.update_presence(role, self._client_id(body), morph)
                state.append_label(morph, ann, record)
                nxt = state.get_next_item(morph, ann, body.get("stage", "all"))
            saved = record if role == "admin" else {"pair_id": pid}
            self._send_json(200, {"ok": True, "saved": saved, "next": nxt})

    return Handler


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-auth", action="store_true")
    args = parser.parse_args()

    state = AnnotationState()
    with AnnotationServer((args.host, args.port), make_handler(state, no_auth=args.no_auth)) as server:
        print(
            f"PLUSD Annotator running at http://{args.host}:{args.port} "
            f"(isolated v3 dir: {V3_DIR}) (Press Ctrl+C to stop)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
