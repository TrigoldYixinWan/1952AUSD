"""Render seam-aligned 256x256 Dual-View MP4 clips from selected 100STYLE BVH takes."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import cv2
import numpy as np
from tqdm import tqdm


MANIFEST_IN = Path(r"d:\CursorRepos\PLUSD\data\manifests\humanoid_index.jsonl")
RENDER_ROOT = Path(r"d:\CursorRepos\PLUSD\data\renders\dual_view_256\100style")
MANIFEST_OUT = Path(r"d:\CursorRepos\PLUSD\data\manifests\humanoid_rendered_clips.jsonl")

CLIP_FRAMES = 16
WINDOW_SPAN_BVH = 96  # 1.6s @ 60 fps -> stride = 6 -> 16 frames
MAX_CLIPS_PER_BVH = 4
PANEL_W = 256
PANEL_H = 128
VIDEO_H = 256
VIDEO_W = 256
RENDER_FPS = 10


def _rot_matrices_batch(angles_deg: np.ndarray, axis: str) -> np.ndarray:
    """Compute [N, 3, 3] rotation matrices around X, Y, or Z axis."""
    rad = np.deg2rad(angles_deg)
    c = np.cos(rad)
    s = np.sin(rad)
    n = len(rad)
    mats = np.zeros((n, 3, 3), dtype=np.float64)
    if axis == "X":
        mats[:, 0, 0] = 1.0
        mats[:, 1, 1] = c
        mats[:, 1, 2] = -s
        mats[:, 2, 1] = s
        mats[:, 2, 2] = c
    elif axis == "Y":
        mats[:, 1, 1] = 1.0
        mats[:, 0, 0] = c
        mats[:, 0, 2] = s
        mats[:, 2, 0] = -s
        mats[:, 2, 2] = c
    elif axis == "Z":
        mats[:, 2, 2] = 1.0
        mats[:, 0, 0] = c
        mats[:, 0, 1] = -s
        mats[:, 1, 0] = s
        mats[:, 1, 1] = c
    else:
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return mats


def parse_bvh(path: Path) -> Tuple[List[dict], np.ndarray, float]:
    """Parse a BVH file into joint hierarchy descriptors and [T, C] float64 motion array."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    joints: List[dict] = []
    stack: List[int] = []
    ch_offset = 0
    i = 0
    in_end_site = False

    while i < len(lines):
        toks = lines[i].strip().split()
        if not toks:
            i += 1
            continue
        kw = toks[0]
        if kw == "MOTION":
            i += 1
            break
        if kw in ("ROOT", "JOINT"):
            name = toks[1]
            parent_idx = stack[-1] if stack else -1
            joints.append({
                "name": name,
                "parent": parent_idx,
                "offset": np.zeros(3, dtype=np.float64),
                "pos_channels": [],
                "rot_channels": [],
                "ch_start": ch_offset,
                "is_end": False,
            })
            stack.append(len(joints) - 1)
            in_end_site = False
        elif kw == "End":
            parent_idx = stack[-1]
            parent_name = joints[parent_idx]["name"]
            joints.append({
                "name": f"{parent_name}_End",
                "parent": parent_idx,
                "offset": np.zeros(3, dtype=np.float64),
                "pos_channels": [],
                "rot_channels": [],
                "ch_start": ch_offset,
                "is_end": True,
            })
            stack.append(len(joints) - 1)
            in_end_site = True
        elif kw == "OFFSET":
            joints[stack[-1]]["offset"] = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
        elif kw == "CHANNELS" and not in_end_site:
            n_ch = int(toks[1])
            ch_names = toks[2 : 2 + n_ch]
            j = joints[stack[-1]]
            for local_i, ch_name in enumerate(ch_names):
                if ch_name.endswith("position"):
                    j["pos_channels"].append((ch_name[0], ch_offset + local_i))
                elif ch_name.endswith("rotation"):
                    j["rot_channels"].append((ch_name[0], ch_offset + local_i))
            ch_offset += n_ch
        elif kw == "}":
            stack.pop()
            in_end_site = False
        i += 1

    frame_time = 1.0 / 60.0
    motion_rows: List[List[float]] = []
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("Frames:"):
            i += 1
            continue
        if line.startswith("Frame Time:"):
            frame_time = float(line.split(":", 1)[1].strip())
            i += 1
            continue
        motion_rows.append([float(x) for x in line.split()])
        i += 1

    motion = np.asarray(motion_rows, dtype=np.float64)
    return joints, motion, frame_time


def compute_fk_subset(joints: List[dict], motion: np.ndarray, frame_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world positions [K, J, 3] (meters) and root rotations [K, 3, 3] for selected frame_indices."""
    sub = motion[frame_indices]
    k = len(sub)
    j_count = len(joints)
    positions = np.zeros((k, j_count, 3), dtype=np.float64)
    rotations = np.zeros((k, j_count, 3, 3), dtype=np.float64)

    for j_idx, j in enumerate(joints):
        parent = j["parent"]
        offset_m = j["offset"] * 0.01  # BVH cm -> meters
        if parent == -1:
            pos = np.broadcast_to(offset_m, (k, 3)).copy()
            for axis, col in j["pos_channels"]:
                axis_i = {"X": 0, "Y": 1, "Z": 2}[axis]
                pos[:, axis_i] += sub[:, col] * 0.01
            positions[:, j_idx] = pos
            r_parent = np.broadcast_to(np.eye(3), (k, 3, 3)).copy()
        else:
            r_parent = rotations[:, parent]
            positions[:, j_idx] = positions[:, parent] + np.einsum("nij,j->ni", r_parent, offset_m)

        r_local = np.broadcast_to(np.eye(3), (k, 3, 3)).copy()
        for axis, col in j["rot_channels"]:
            r_local = np.einsum("nij,njk->nik", r_local, _rot_matrices_batch(sub[:, col], axis))
        rotations[:, j_idx] = np.einsum("nij,njk->nik", r_parent, r_local)

    return positions, rotations[:, 0]


def sample_window_indices(start_f: int, stop_f: int, max_clips: int = MAX_CLIPS_PER_BVH) -> List[Tuple[np.ndarray, int]]:
    """Sample up to max_clips non-overlapping 96-frame (16-sample) windows within [start_f, stop_f]."""
    span_total = stop_f - start_f + 1
    if span_total < CLIP_FRAMES:
        return []
    if span_total < WINDOW_SPAN_BVH:
        idx = np.linspace(start_f, stop_f, CLIP_FRAMES, dtype=int)
        approx_stride = max(1, int(round((stop_f - start_f) / max(1, CLIP_FRAMES - 1))))
        return [(idx, approx_stride)]

    n_possible = span_total // WINDOW_SPAN_BVH
    n_clips = min(max_clips, n_possible)
    step_between = (span_total - WINDOW_SPAN_BVH) // max(1, n_clips - 1) if n_clips > 1 else 0
    step_between = max(WINDOW_SPAN_BVH, step_between)

    windows: List[Tuple[np.ndarray, int]] = []
    stride = 6
    for c in range(n_clips):
        w_start = start_f + c * step_between
        if w_start + (CLIP_FRAMES - 1) * stride > stop_f:
            w_start = max(start_f, stop_f - (CLIP_FRAMES - 1) * stride)
        idx = w_start + np.arange(CLIP_FRAMES, dtype=int) * stride
        windows.append((idx, stride))
    return windows


def _classify_bone_side(child_name: str) -> str:
    if child_name.startswith("Left"):
        return "left"
    if child_name.startswith("Right"):
        return "right"
    return "center"


def _project_points(
    pts_world: np.ndarray,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    panel_w: int,
    panel_h: int,
    fov_deg: float = 42.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points (+Y up) to 2D pixel coords (u, v) and depth z_cam."""
    forward = look_at - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / right_norm
    up = np.cross(right, forward)

    rel = pts_world - cam_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ up
    z_cam = rel @ forward

    f = 0.5 * panel_h / math.tan(math.radians(fov_deg) * 0.5)
    z_safe = np.maximum(z_cam, 0.15)
    u = panel_w * 0.5 + f * (x_cam / z_safe)
    v = panel_h * 0.5 - f * (y_cam / z_safe)
    return u, v, z_cam


def render_panel(
    pos_3d: np.ndarray,
    joints: List[dict],
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    panel_w: int,
    panel_h: int,
    ground_y: float,
    label: str,
) -> np.ndarray:
    """Render one camera view into a [panel_h, panel_w, 3] uint8 BGR image."""
    img = np.full((panel_h, panel_w, 3), (222, 226, 232), dtype=np.uint8)  # neutral light-gray sky/floor

    # Draw world-space ground grid around root XZ at ground_y
    cx = round(look_at[0] * 2.0) * 0.5
    cz = round(look_at[2] * 2.0) * 0.5
    grid_r = 3.5
    step = 0.5
    xs = np.arange(cx - grid_r, cx + grid_r + 1e-6, step)
    zs = np.arange(cz - grid_r, cz + grid_r + 1e-6, step)

    grid_segments = []
    for gx in xs:
        grid_segments.append(([gx, ground_y, cz - grid_r], [gx, ground_y, cz + grid_r]))
    for gz in zs:
        grid_segments.append(([cx - grid_r, ground_y, gz], [cx + grid_r, ground_y, gz]))
    grid_pts = np.asarray(grid_segments, dtype=np.float64).reshape(-1, 3)
    gu, gv, gz_cam = _project_points(grid_pts, cam_pos, look_at, panel_w, panel_h)
    for idx in range(0, len(grid_pts), 2):
        if gz_cam[idx] > 0.25 and gz_cam[idx + 1] > 0.25:
            p1 = (int(round(gu[idx])), int(round(gv[idx])))
            p2 = (int(round(gu[idx + 1])), int(round(gv[idx + 1])))
            cv2.line(img, p1, p2, (186, 194, 206), 1, cv2.LINE_AA)

    # Project ground shadows (y = ground_y)
    shadow_pts = pos_3d.copy()
    shadow_pts[:, 1] = ground_y
    su, sv, sz = _project_points(shadow_pts, cam_pos, look_at, panel_w, panel_h)
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1 or sz[j_idx] <= 0.2 or sz[p] <= 0.2:
            continue
        cv2.line(
            img,
            (int(round(su[p])), int(round(sv[p]))),
            (int(round(su[j_idx])), int(round(sv[j_idx]))),
            (152, 160, 173),
            2,
            cv2.LINE_AA,
        )

    # Project 3D skeleton joints and sort bones back-to-front by midpoint camera depth
    ju, jv, jz = _project_points(pos_3d, cam_pos, look_at, panel_w, panel_h)
    bones = []
    for j_idx, j in enumerate(joints):
        p = j["parent"]
        if p == -1:
            continue
        side = _classify_bone_side(j["name"])
        if side == "left":
            color = (235, 99, 37)   # BGR blue (#2563EB)
        elif side == "right":
            color = (12, 88, 234)   # BGR orange-red (#EA580C)
        else:
            color = (59, 41, 30)    # BGR dark slate (#1E293B)
        thickness = 3 if not j["is_end"] else 2
        depth = 0.5 * (jz[j_idx] + jz[p])
        bones.append((depth, p, j_idx, color, thickness))

    bones.sort(key=lambda x: x[0], reverse=True)
    for _, p, j_idx, color, thickness in bones:
        if jz[j_idx] > 0.2 and jz[p] > 0.2:
            cv2.line(
                img,
                (int(round(ju[p])), int(round(jv[p]))),
                (int(round(ju[j_idx])), int(round(jv[j_idx]))),
                color,
                thickness,
                cv2.LINE_AA,
            )

    # Draw joints & head
    for j_idx, j in enumerate(joints):
        if jz[j_idx] <= 0.2:
            continue
        pt = (int(round(ju[j_idx])), int(round(jv[j_idx])))
        if j["name"] == "Head":
            cv2.circle(img, pt, 5, (40, 30, 22), -1, cv2.LINE_AA)
        elif not j["is_end"]:
            side = _classify_bone_side(j["name"])
            dot_c = (245, 130, 60) if side == "left" else ((30, 120, 248) if side == "right" else (70, 55, 45))
            cv2.circle(img, pt, 2, dot_c, -1, cv2.LINE_AA)

    cv2.putText(img, label, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 65, 81), 1, cv2.LINE_AA)
    return img


def render_clip_frames(
    positions: np.ndarray,
    root_rots: np.ndarray,
    joints: List[dict],
) -> np.ndarray:
    """Render [16, 256, 256, 3] RGB uint8 Dual-View clip for one sampled 16-frame window."""
    # Estimate ground plane from lowest toe/ankle end-site Y percentile across the window
    ground_y = float(np.percentile(positions[:, :, 1], 1.0))

    # Extract forward vector (+Z in BVH local hips frame) projected onto XZ ground plane
    fwd_raw = root_rots[:, :, 2].copy()
    fwd_raw[:, 1] = 0.0
    norms = np.linalg.norm(fwd_raw, axis=1, keepdims=True)
    fwd_raw = np.where(norms > 1e-6, fwd_raw / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0]))

    # Smooth horizontal heading across the 16 frames to avoid micro-jitter
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
    padded = np.pad(fwd_raw, ((2, 2), (0, 0)), mode="edge")
    fwd_smooth = np.zeros_like(fwd_raw)
    for k_i, w in enumerate(kernel):
        fwd_smooth += w * padded[k_i : k_i + len(fwd_raw)]
    fwd_smooth /= np.maximum(np.linalg.norm(fwd_smooth, axis=1, keepdims=True), 1e-6)

    # Mean clip heading for the rear-oblique view so turning kinematics remain visible vs camera
    mean_fwd = fwd_smooth.mean(axis=0)
    mean_fwd[1] = 0.0
    if np.linalg.norm(mean_fwd) < 1e-5:
        mean_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        mean_fwd /= np.linalg.norm(mean_fwd)
    mean_lat = np.array([mean_fwd[2], 0.0, -mean_fwd[0]], dtype=np.float64)
    rear_dir = (-0.75 * mean_fwd + 0.66 * mean_lat)
    rear_dir /= np.linalg.norm(rear_dir)

    frames_rgb = np.zeros((len(positions), VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
    for t in range(len(positions)):
        hip_xz = np.array([positions[t, 0, 0], ground_y + 0.90, positions[t, 0, 2]], dtype=np.float64)
        f = fwd_smooth[t]
        side_right = np.array([f[2], 0.0, -f[0]], dtype=np.float64)

        # Top view: body-heading-aligned lateral side view (distance 2.9m, height +1.25m)
        cam_side = hip_xz + side_right * 2.95 + np.array([0.0, 0.35, 0.0])
        top_bgr = render_panel(positions[t], joints, cam_side, hip_xz, PANEL_W, PANEL_H, ground_y, "SIDE (ALIGNED)")

        # Bottom view: rear-oblique 45-deg trailing view (distance 3.0m, elevated +1.55m)
        cam_rear = hip_xz + rear_dir * 3.05 + np.array([0.0, 0.65, 0.0])
        bot_bgr = render_panel(positions[t], joints, cam_rear, hip_xz, PANEL_W, PANEL_H, ground_y, "REAR-45")

        canvas_bgr = np.vstack([top_bgr, bot_bgr])
        canvas_bgr[PANEL_H - 1 : PANEL_H + 1, :, :] = (40, 45, 55)  # 2px seam divider
        frames_rgb[t] = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)

    return frames_rgb


def write_mp4_av(frames_rgb: np.ndarray, out_path: Path, fps: int = RENDER_FPS) -> None:
    """Write [T, H, W, 3] uint8 RGB frames cleanly to H.264/mpeg4 MP4 via PyAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), mode="w") as container:
        try:
            stream = container.add_stream("libx264", rate=fps)
            stream.options = {"crf": "18", "preset": "fast"}
        except Exception:
            stream = container.add_stream("mpeg4", rate=fps)
        stream.width = VIDEO_W
        stream.height = VIDEO_H
        stream.pix_fmt = "yuv420p"

        for frame_arr in frames_rgb:
            frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    entries = []
    with MANIFEST_IN.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("included_in_usd_pool") and row.get("source_dataset") == "100STYLE":
                entries.append(row)

    print(f"Found {len(entries)} physical 100STYLE BVH entries to render.")
    RENDER_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)

    rendered_records: List[dict] = []
    skipped = 0

    for row in tqdm(entries, desc="Rendering 100STYLE Dual-View"):
        bvh_path = Path(row["organized_path"])
        joints, motion, frame_time = parse_bvh(bvh_path)
        n_total = len(motion)
        frame_cut = row.get("frame_cut") or [0, n_total - 1]
        start_f = max(0, int(frame_cut[0]))
        stop_f = min(n_total - 1, int(frame_cut[1]))

        windows = sample_window_indices(start_f, stop_f, MAX_CLIPS_PER_BVH)
        if not windows:
            skipped += 1
            continue

        style_name = row["style_name"]
        mv = row["movement_code"]
        regime = row["regime"]
        style_group = row["style_group"]

        for w_idx, (bvh_frames, stride) in enumerate(windows):
            positions, root_rots = compute_fk_subset(joints, motion, bvh_frames)
            frames_rgb = render_clip_frames(positions, root_rots, joints)
            clip_id = f"h100_{style_name}_{mv}_w{w_idx:02d}"
            out_mp4 = RENDER_ROOT / regime / style_group / f"{clip_id}.mp4"
            write_mp4_av(frames_rgb, out_mp4, fps=RENDER_FPS)

            rendered_records.append({
                "clip_id": clip_id,
                "morphology_family": "humanoid",
                "source_dataset": "100STYLE",
                "embodiment": row["embodiment"],
                "render_view": "dual_view_side_rear45_256",
                "source_take": row["source_take"],
                "style_name": style_name,
                "style_group": style_group,
                "movement_code": mv,
                "regime": regime,
                "split": row["split"],
                "quality_tier": row["quality_tier"],
                "included_in_usd_pool": True,
                "source_bvh_path": str(bvh_path),
                "mp4_path": str(out_mp4),
                "source_fps": round(1.0 / frame_time, 3) if frame_time > 0 else 60.0,
                "render_fps": RENDER_FPS,
                "frame_cut": [start_f, stop_f],
                "bvh_window_start": int(bvh_frames[0]),
                "bvh_window_end": int(bvh_frames[-1]),
                "bvh_stride": int(stride),
                "source_bvh_sampled_frames": [int(x) for x in bvh_frames],
                "sampled_frame_indices": list(range(CLIP_FRAMES)),
                "num_mp4_frames": CLIP_FRAMES,
            })

    with MANIFEST_OUT.open("w", encoding="utf-8") as fh:
        for rec in rendered_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done rendering! Clips created={len(rendered_records)}, skipped_short={skipped}")
    print(f"Manifest saved to {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
