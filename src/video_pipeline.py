"""v13 Single-Take Continuous 24fps Video-Overlap + Optical-Flow Datamosh + Dual Finale Pipeline.

Key architectural guarantees (v13):
  1. Unbroken Visual Continuity (Zero intermediate particle scatter, zero blank-blue reset!):
       Act 1 (T - overlap_sec -> T, live video): RGB split -> Snap back -> B spike (8f) -> Edge/BG code
       Act 2 (T -> T + 3.5s, fine-grained): Deep bridge -> E spike (10f) -> BSOD lock ->
                                            56-frame smooth in-place pixel code-ification (with 10f B/D wave)
       Act 3 (1.5s): Direct-inheritance monotonic #1 (stream-tear) or #5 (radial-dissolve) AI code takeover
       Breath (0.58s): Either `calm` stillness OR `spike` final shock tremor before Act 4
       Act 4 (5.5s):
         - Candidate A (`particle`): 4-layer 'burning ash' slow fluttering peel directly from Act 3's pixels
         - Candidate B (`cursor-push`): ZERO particles — Act 3's exact coded canvas pushed upward row-by-row
                                        by a live blinking `█` pointer -> `#0132D5` void + 4 signal-noise spikes
  2. Locked Fixed-Camera Framing: Zero synthetic zoom/pan; ultra-wide (3.0:1..15:1) height-scaled typography.
  3. Native FPS Sync (`fps=0` / `None` auto-matches source video FPS, e.g. 24.000fps).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.bsod_bridge import render_color_to_bsod_bridge
from src.extractors import DensityResult, build_density_map
from src.flying_code import render_inherited_ash_peel_sequence
from src.pixel_ascii import pixel_bsod_to_code_ascii
from src.pixel_warp import (
    apply_localized_warp,
    apply_optical_flow_datamosh,
    compute_optical_flow,
)
from src.render import DEFAULT_BG_HEX, hex_to_bgr
from src.scene_anchors import SceneAnchors, extract_scene_anchors, select_semantic_spike_mask
from src.terminal_push_finale import render_inherited_cursor_push_sequence
from src.vscode_finale import render_bsod_code_finale


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
V12_FINALE_LAYOUTS = ("stream-tear", "radial-dissolve")
V12_ENDINGS = ("particle", "cursor-push")
V13_BREATH_MODES = ("calm", "spike")


@dataclass
class VideoVfxOutputs:
    full_mp4_path: Path
    vfx_tail_mp4_path: Path
    preview_gif_path: Path
    contact_sheet_path: Path
    timeline_json_path: Path
    total_frames: int
    vfx_frames: int
    fps: int
    final_pure_blue: bool
    spike_ranges: list[tuple[int, int, str]]


def _is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def _resize_to_even_max_width(bgr: np.ndarray, max_width: int | None) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max_width is not None and max_width > 0 and w > max_width:
        scale = max_width / float(w)
        nw = max(16, int(round(w * scale)) & ~1)
        nh = max(16, int(round(h * scale)) & ~1)
        return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    nw = max(16, w & ~1)
    nh = max(16, h & ~1)
    if nw != w or nh != h:
        return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return bgr


def _load_video_segments(
    input_path: Path,
    overlap_sec: float,
    target_fps: int | None,
    max_width: int | None,
    preview_pre_sec: float | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], int, dict]:
    """Load & timestamp-resample pre-overlap frames and overlap window frames (100% fixed camera)."""
    if not _is_video_path(input_path):
        img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        img = _resize_to_even_max_width(img, max_width)
        fps_out = 24 if (target_fps is None or target_fps <= 0) else int(target_fps)
        n_overlap = max(16, int(round(overlap_sec * fps_out)))
        n_pre = max(0, int(round((preview_pre_sec or 0.0) * fps_out)))
        pre_frames = [img.copy() for _ in range(n_pre)]
        overlap_frames = [img.copy() for _ in range(n_overlap)]
        meta = {
            "source_type": "image",
            "src_fps": float(fps_out),
            "target_fps": fps_out,
            "src_duration_sec": float(overlap_sec),
            "pre_overlap_frames": len(pre_frames),
            "overlap_frames": len(overlap_frames),
        }
        return pre_frames, overlap_frames, fps_out, meta

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 1.0 or src_fps > 240.0:
        src_fps = 24.0
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps_out = max(6, int(round(src_fps))) if (target_fps is None or target_fps <= 0) else int(target_fps)

    # Read only the needed tail window when preview_pre_sec is specified (super fast for 30s+ videos!)
    if total_src > 0:
        duration_sec = total_src / src_fps
        eff_overlap = min(float(overlap_sec), duration_sec)
        overlap_start_sec = max(0.0, duration_sec - eff_overlap)
        if preview_pre_sec is not None and preview_pre_sec >= 0.0:
            read_start_sec = max(0.0, overlap_start_sec - float(preview_pre_sec))
        else:
            read_start_sec = 0.0
        start_idx = max(0, int(np.floor(read_start_sec * src_fps)) - 2)
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    else:
        start_idx = 0

    raw_frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        raw_frames.append(_resize_to_even_max_width(frame, max_width))
    cap.release()

    if not raw_frames:
        raise RuntimeError(f"Video contained zero readable frames: {input_path}")

    actual_total = start_idx + len(raw_frames)
    duration_sec = actual_total / src_fps
    eff_overlap = min(float(overlap_sec), duration_sec)
    overlap_start_sec = max(0.0, duration_sec - eff_overlap)
    if preview_pre_sec is not None and preview_pre_sec >= 0.0:
        pre_start_sec = max(0.0, overlap_start_sec - float(preview_pre_sec))
    else:
        pre_start_sec = 0.0

    def _sample_at_time(t_sec: float) -> np.ndarray:
        abs_idx = int(round(t_sec * src_fps))
        rel_idx = max(0, min(len(raw_frames) - 1, abs_idx - start_idx))
        return raw_frames[rel_idx]

    pre_dur = max(0.0, overlap_start_sec - pre_start_sec)
    n_pre = int(round(pre_dur * fps_out))
    pre_frames = [_sample_at_time(pre_start_sec + i / float(fps_out)) for i in range(n_pre)]

    n_overlap = max(16, int(round(eff_overlap * fps_out)))
    overlap_frames = [
        _sample_at_time(overlap_start_sec + (i / float(fps_out)))
        for i in range(n_overlap)
    ]

    meta = {
        "source_type": "video",
        "src_fps": round(src_fps, 3),
        "target_fps": fps_out,
        "src_frames": actual_total,
        "src_duration_sec": round(duration_sec, 3),
        "pre_start_sec": round(pre_start_sec, 3),
        "overlap_start_sec": round(overlap_start_sec, 3),
        "effective_overlap_sec": round(eff_overlap, 3),
        "pre_overlap_frames": len(pre_frames),
        "overlap_frames": len(overlap_frames),
    }
    return pre_frames, overlap_frames, fps_out, meta


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), float(fps), (w, h))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def _write_contact_sheet_24(
    frames: list[np.ndarray],
    labels: list[str],
    out_path: Path,
) -> None:
    """Save a crisp 6x4 (24-cut) contact sheet preserving the exact aspect ratio of the input."""
    n = len(frames)
    if n == 0:
        return
    h, w = frames[0].shape[:2]
    # Keep wide aspect ratio crisp (e.g., 3:1 -> 420x140 tiles; 4:3 -> 320x240 tiles)
    aspect = w / max(1.0, float(h))
    if aspect >= 2.2:
        tw = 420
        th = max(110, int(round(tw / aspect)))
    else:
        tw = 320
        th = max(160, int(round(tw / aspect)))

    idxs = np.linspace(0, n - 1, 24).round().astype(int)
    tiles = []
    for idx in idxs:
        im = cv2.resize(frames[int(idx)], (tw, th), interpolation=cv2.INTER_AREA)
        bar = np.zeros((24, tw, 3), dtype=np.uint8)
        bar[:] = (16, 16, 22)
        lbl = labels[int(idx)] if int(idx) < len(labels) else f"F{int(idx)+1:03d}"
        cv2.putText(bar, lbl[:42], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
        tile = np.vstack([bar, im])
        tile = cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(12, 12, 16))
        tiles.append(tile)
    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(6)]
    cv2.imwrite(str(out_path), np.vstack(rows))


def export_datamosh_ab_videos(
    dm_off_mp4: str | Path,
    dm_on_mp4: str | Path,
    out_dir: str | Path,
    spike_ranges: list[tuple[int, int, str]] | None = None,
    fps: int = 24,
) -> tuple[Path, Path]:
    """Export both real-time 24fps AND 0.5x slow-motion (12fps) spike-focused Datamosh OFF vs ON MP4s."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cap_off = cv2.VideoCapture(str(dm_off_mp4))
    cap_on = cv2.VideoCapture(str(dm_on_mp4))

    off_frames: list[np.ndarray] = []
    on_frames: list[np.ndarray] = []
    while True:
        ok1, f1 = cap_off.read()
        ok2, f2 = cap_on.read()
        if not ok1 or not ok2:
            break
        off_frames.append(f1)
        on_frames.append(f2)
    cap_off.release()
    cap_on.release()

    rt_path = out_root / f"datamosh_OFF_vs_ON_realtime_{fps}fps.mp4"
    slow_path = out_root / "datamosh_OFF_vs_ON_slowmo_0.5x.mp4"
    if not off_frames:
        return rt_path, slow_path

    h, w = off_frames[0].shape[:2]
    aspect = w / max(1.0, float(h))
    # Stack TOP/BOTTOM for ultra-wide (>=2.2:1) so each clip stays huge & razor-sharp!
    # Side-by-side for normal 4:3 / 16:9!
    vertical_stack = aspect >= 2.2
    if vertical_stack:
        tw = min(1280, w) & ~1
        th = max(120, int(round(tw / aspect))) & ~1
    else:
        tw = min(640, w) & ~1
        th = max(160, int(round(tw / aspect))) & ~1

    def _compose(idx: int, tag_extra: str = "") -> np.ndarray:
        a = cv2.resize(off_frames[idx], (tw, th), interpolation=cv2.INTER_AREA)
        b = cv2.resize(on_frames[idx], (tw, th), interpolation=cv2.INTER_AREA)
        if vertical_stack:
            bar1 = np.zeros((28, tw, 3), dtype=np.uint8)
            bar1[:] = (16, 16, 22)
            cv2.putText(
                bar1,
                f"TOP: B/D Datamosh OFF (Clean Warp)  |  F{idx+1:03d} {tag_extra}",
                (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
            bar2 = np.zeros((28, tw, 3), dtype=np.uint8)
            bar2[:] = (16, 16, 22)
            cv2.putText(
                bar2,
                f"BOTTOM: B/D Optical-Flow Datamosh ON  |  F{idx+1:03d} {tag_extra}",
                (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (95, 245, 255),
                1,
                cv2.LINE_AA,
            )
            return np.vstack([bar1, a, bar2, b])
        bar = np.zeros((30, tw * 2, 3), dtype=np.uint8)
        bar[:] = (16, 16, 22)
        cv2.putText(
            bar,
            f"LEFT: Datamosh OFF  |  F{idx+1:03d} {tag_extra}",
            (12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            f"RIGHT: Optical-Flow Datamosh ON  |  F{idx+1:03d} {tag_extra}",
            (tw + 12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (95, 245, 255),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([bar, np.hstack([a, b])])

    # 1. Full real-time 24fps comparison
    rt_frames = [_compose(i) for i in range(len(off_frames))]
    _write_mp4(rt_frames, rt_path, float(fps))

    # 2. 0.5x slow-motion clip zoomed specifically on B/D spike windows (+/- 6 context frames)
    slow_frames: list[np.ndarray] = []
    if spike_ranges:
        for s0, s1, sname in spike_ranges:
            lo = max(0, s0 - 6)
            hi = min(len(off_frames), s1 + 6)
            for idx in range(lo, hi):
                in_spike = ">>> SPIKE ACTIVE <<<" if (s0 <= idx < s1) else "(context)"
                slow_frames.append(_compose(idx, f"[{sname}] {in_spike}"))
    else:
        slow_frames = rt_frames
    _write_mp4(slow_frames, slow_path, max(6.0, float(fps) * 0.5))
    return rt_path, slow_path


def _bell_curve(k: int, n: int, lo: float = 0.45, hi: float = 0.90) -> float:
    """Smooth rise-peak-decay intensity curve across a sustained B/D distortion window."""
    if n <= 1:
        return hi
    u = k / float(n - 1)
    bell = float(np.sin(np.pi * u))
    return lo + (hi - lo) * bell


def render_video_vfx_sequence(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "structure",
    overlap_sec: float = 2.0,
    fps: int | None = 0,
    finale_layout: str = "stream-tear",
    ending: str = "particle",
    ai_era: str = "genesis",
    use_datamosh: bool = True,
    pre_finale_breath: str = "calm",
    duration_scale: float = 1.0,
    preview_pre_sec: float | None = None,
    bg_hex: str = DEFAULT_BG_HEX,
    max_width: int | None = 1440,
    seed: int = 42,
    save_frames: bool = False,
    finale_frames: int | None = None,
) -> VideoVfxOutputs:
    """Run the v13 single-take continuous 24fps VFX pipeline (zero intermediate particle cuts)."""
    if finale_layout not in V12_FINALE_LAYOUTS:
        raise ValueError(f"v13 finale_layout must be one of {V12_FINALE_LAYOUTS}, got {finale_layout!r}")
    if ending not in V12_ENDINGS:
        raise ValueError(f"v13 ending must be one of {V12_ENDINGS}, got {ending!r}")
    if pre_finale_breath not in V13_BREATH_MODES:
        raise ValueError(f"pre_finale_breath must be one of {V13_BREATH_MODES}, got {pre_finale_breath!r}")

    in_path = Path(input_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dscale = float(np.clip(duration_scale, 0.35, 2.5))

    pre_frames, overlap_src, target_fps, src_meta = _load_video_segments(
        input_path=in_path,
        overlap_sec=overlap_sec,
        target_fps=fps,
        max_width=max_width,
        preview_pre_sec=preview_pre_sec,
    )
    h, w = overlap_src[0].shape[:2]
    n_ov = len(overlap_src)
    # Height-proportional ASCII cell size so ultra-wide 3:1..15:1 frames stay sharp & readable!
    ascii_cell = max(7, min(11, int(round(h / 54.0))))

    vfx_frames: list[np.ndarray] = []
    vfx_labels: list[str] = []
    timeline_entries: list[dict] = []
    spike_ranges: list[tuple[int, int, str]] = []

    ema_density: np.ndarray | None = None
    ema_edge: np.ndarray | None = None
    ema_fg: np.ndarray | None = None
    prev_rendered: np.ndarray | None = None
    last_flow: np.ndarray | None = None
    alpha_ema = 0.65

    # Temporal reference frame for locked-camera living-motion extraction (swaying leaf shadows / subject!)
    temporal_ref_bgr = overlap_src[0]
    ema_macro_edges: np.ndarray | None = None
    ema_motion: np.ndarray | None = None
    ema_subject: np.ndarray | None = None
    last_anchors: SceneAnchors | None = None

    # =========================================================================
    # ACT 1: Live Video 2.0s Overlap (T - overlap_sec -> T, Fixed Camera)
    # =========================================================================
    a_end = max(3, int(round(n_ov * 0.21)))
    c_end = max(a_end + 2, int(round(n_ov * 0.33)))
    b_len = max(4, int(round(n_ov * 0.15)))  # ~7 frames @ 24fps (crisp Level-1 non-recursive shock!)
    b_end = min(n_ov - 6, c_end + b_len)
    spike_ranges.append((c_end, b_end, "Shock1_B_Surgical"))

    shock1_anchor: np.ndarray | None = None
    shock1_mask: np.ndarray | None = None

    for i in range(n_ov):
        curr_src = overlap_src[i]
        seed_i = seed + (i // 2) * 7  # 12Hz glyph cadence

        flow_i: np.ndarray | None = None
        if i > 0:
            flow_i = compute_optical_flow(overlap_src[i - 1], curr_src)
            last_flow = flow_i

        raw_dens = build_density_map(curr_src, preset=preset)
        if ema_density is None:
            ema_density = raw_dens.density.copy()
            ema_edge = raw_dens.edge_lock.copy()
            ema_fg = raw_dens.fg_mask.copy()
        else:
            ema_density = alpha_ema * raw_dens.density + (1.0 - alpha_ema) * ema_density
            ema_edge = alpha_ema * raw_dens.edge_lock + (1.0 - alpha_ema) * ema_edge
            ema_fg = alpha_ema * raw_dens.fg_mask + (1.0 - alpha_ema) * ema_fg

        smooth_dens = DensityResult(
            density=ema_density.astype(np.float32),
            edge_lock=ema_edge.astype(np.float32),
            fg_mask=ema_fg.astype(np.float32),
        )

        # Extract texture-free macro edges, living motion & Subject-First anchors (v14 Option A + 순서 2!)
        raw_anc = extract_scene_anchors(
            curr_src,
            prev_bgr=overlap_src[i - 1] if i > 0 else None,
            temporal_ref_bgr=temporal_ref_bgr,
            flow=flow_i,
        )
        if ema_macro_edges is None:
            ema_macro_edges = raw_anc.macro_edges.copy()
            ema_motion = raw_anc.motion_mask.copy()
            ema_subject = raw_anc.subject_mask.copy()
        else:
            ema_macro_edges = 0.70 * raw_anc.macro_edges + 0.30 * ema_macro_edges
            ema_motion = 0.60 * raw_anc.motion_mask + 0.40 * ema_motion
            ema_subject = 0.70 * raw_anc.subject_mask + 0.30 * ema_subject

        smooth_anchors = SceneAnchors(
            macro_edges=ema_macro_edges.astype(np.float32),
            motion_mask=ema_motion.astype(np.float32),
            subject_mask=ema_subject.astype(np.float32),
            subject_edges=raw_anc.subject_edges,
            wavefront_seed=raw_anc.wavefront_seed,
        )
        last_anchors = smooth_anchors

        if i < a_end:
            phase = "Act1_A_rgb_split"
            t_loc = i / max(1, a_end - 1)
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.02 + 0.06 * t_loc,
                preset=preset,
                edge_glitch=0.35 + 0.25 * t_loc,
                early_code_scatter=0.0,
                ascii_cell=ascii_cell,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
                anchors=smooth_anchors,
            )
            lbl = f"F{i+1:03d} Act1-A: Macro RGB"

        elif i < c_end:
            phase = "Act1_C_snap_back"
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.0,
                preset=preset,
                edge_glitch=0.20,
                early_code_scatter=0.0,
                ascii_cell=ascii_cell,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
                anchors=smooth_anchors,
            )
            lbl = f"F{i+1:03d} Act1-C: Snap Back"

        elif i < b_end:
            # v14 Level 1 NON-RECURSIVE Shock 1: 86-90% warm film intact! ONLY 12-14% focal subject/motion
            # semantic zone experiences clean true-color P-frame macroblock drag (zero rainbow explosion!)
            phase = "Act1_B_spike_pixel_stretch"
            k_sp = i - c_end
            if shock1_anchor is None:
                shock1_anchor = prev_rendered.copy() if prev_rendered is not None else curr_src.copy()
                shock1_mask = select_semantic_spike_mask(smooth_anchors, max_area_ratio=0.13, mb=16, seed=seed + 101)
            bell_u = _bell_curve(k_sp, b_end - c_end, lo=0.0, hi=1.0)
            s_val = 0.28 + 0.44 * bell_u
            stage_f = render_color_to_bsod_bridge(
                curr_src,
                transition=0.04 + 0.08 * bell_u,
                preset=preset,
                edge_glitch=0.55 + 0.20 * bell_u,
                early_code_scatter=0.12 * bell_u,
                ascii_cell=ascii_cell,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
                anchors=smooth_anchors,
            )
            if use_datamosh:
                frame = apply_optical_flow_datamosh(
                    stage_f,
                    shock1_anchor,
                    flow=flow_i,
                    strength=s_val,
                    style="pixel-stretch",
                    anchor_mask=shock1_mask,
                    preserve_natural_color=True,
                    bg_hex=bg_hex,
                    seed=seed + 190 + (k_sp // 2) * 11,
                )
            else:
                frame = apply_localized_warp(
                    stage_f,
                    strength=s_val,
                    style="pixel-stretch",
                    anchor_mask=shock1_mask,
                    bg_hex=bg_hex,
                    seed=seed + 190 + (k_sp // 2) * 11,
                )
            lbl = f"F{i+1:03d} Act1-B: Surgical ({'DM' if use_datamosh else 'NoDM'})"

        else:
            phase = "Act1_D_rgb_early_code"
            t_loc = (i - b_end) / max(1, (n_ov - b_end) - 1)
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.06 + 0.28 * (t_loc ** 1.15),
                preset=preset,
                edge_glitch=0.52 + 0.28 * t_loc,
                early_code_scatter=0.18 + 0.56 * t_loc,
                ascii_cell=ascii_cell,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
                anchors=smooth_anchors,
            )
            lbl = f"F{i+1:03d} Act1-D: Subj+Code {int(round(t_loc*100))}%"

        # Never feed distorted Shock 1 frame recursively into next frame!
        if phase != "Act1_B_spike_pixel_stretch":
            prev_rendered = frame
        vfx_frames.append(frame)
        vfx_labels.append(lbl)
        timeline_entries.append({"frame": len(vfx_frames), "phase": phase, "datamosh": bool(use_datamosh)})

    # Cache final real video frame & smoothed density/anchor maps for unbroken Act 2 -> Act 3 -> Act 4!
    final_src = overlap_src[-1]
    final_dens = DensityResult(
        density=ema_density.astype(np.float32),
        edge_lock=ema_edge.astype(np.float32),
        fg_mask=ema_fg.astype(np.float32),
    )
    final_anchors = last_anchors or extract_scene_anchors(final_src)
    # Core importance mask for 4-layer burning-ash peel (foreground subjects + macro contours linger last!)
    core_mask = np.clip(0.45 * final_dens.edge_lock + 0.30 * final_dens.fg_mask + 0.25 * final_anchors.subject_mask, 0.0, 1.0)

    # =========================================================================
    # ACT 2: Gradual BSOD Takeover & Ultra-Fine-Grained In-Place Pixel Code-ification
    # =========================================================================
    test_compact = finale_frames is not None and finale_frames < 40
    n_f_bridge = 4 if test_compact else max(6, int(round(12 * dscale)))
    n_e_spike = 4 if test_compact else max(5, int(round(8 * dscale)))
    n_bsod_lock = 3 if test_compact else max(4, int(round(8 * dscale)))
    n_pix_code = 10 if test_compact else max(20, int(round(56 * dscale)))

    # 2A. Deep Bridge Climb (Frame F: Subject-First wavefront transition 0.36 -> 0.84)
    for k in range(n_f_bridge):
        u = k / max(1, n_f_bridge - 1)
        seed_k = seed + 300 + (k // 2) * 7
        frame = render_color_to_bsod_bridge(
            final_src,
            transition=0.36 + 0.48 * u,
            preset=preset,
            edge_glitch=0.76 + 0.16 * u,
            early_code_scatter=0.72 + 0.26 * u,
            ascii_cell=ascii_cell,
            bg_hex=bg_hex,
            seed=seed_k,
            density_res=final_dens,
            anchors=final_anchors,
        )
        prev_rendered = frame
        vfx_frames.append(frame)
        vfx_labels.append(f"F{len(vfx_frames):03d} Act2-F: Bridge {int(round(u*100))}%")
        timeline_entries.append({"frame": len(vfx_frames), "phase": "Act2_F_deep_bridge"})

    # 2B. v14 Level 1 NON-RECURSIVE Shock 2 — 1-Bit BSOD Bridge Stage (strictly 15% semantic zone!)
    e_sp_start = len(vfx_frames)
    shock2_anchor = prev_rendered.copy() if prev_rendered is not None else vfx_frames[-1].copy()
    shock2_mask = select_semantic_spike_mask(final_anchors, max_area_ratio=0.15, mb=16, seed=seed + 202)
    for k in range(n_e_spike):
        bell_u = _bell_curve(k, n_e_spike, lo=0.0, hi=1.0)
        s_val = 0.32 + 0.46 * bell_u
        bridge_sp = render_color_to_bsod_bridge(
            final_src,
            transition=0.84 + 0.10 * bell_u,
            preset=preset,
            edge_glitch=0.88,
            early_code_scatter=0.85,
            ascii_cell=ascii_cell,
            bg_hex=bg_hex,
            seed=seed + 550 + (k // 2) * 13,
            density_res=final_dens,
            anchors=final_anchors,
        )
        if use_datamosh:
            frame = apply_optical_flow_datamosh(
                bridge_sp,
                shock2_anchor,
                flow=last_flow,
                strength=s_val,
                style="slit-shatter",
                anchor_mask=shock2_mask,
                preserve_natural_color=False,
                bg_hex=bg_hex,
                seed=seed + 550 + (k // 2) * 13,
            )
        else:
            frame = apply_localized_warp(
                bridge_sp,
                strength=s_val,
                style="slit-shatter",
                anchor_mask=shock2_mask,
                bg_hex=bg_hex,
                seed=seed + 550 + (k // 2) * 13,
            )
        vfx_frames.append(frame)
        vfx_labels.append(f"F{len(vfx_frames):03d} Act2-E: 1BitLocal ({'DM' if use_datamosh else 'NoDM'})")
        timeline_entries.append({"frame": len(vfx_frames), "phase": "Act2_E_spike_slit_shatter", "datamosh": bool(use_datamosh)})
    spike_ranges.append((e_sp_start, len(vfx_frames), "Shock2_E_Surgical"))

    # 2C. Full BSOD Chroma Lock (transition 0.88 -> 1.00)
    for k in range(n_bsod_lock):
        u = k / max(1, n_bsod_lock - 1)
        frame = render_color_to_bsod_bridge(
            final_src,
            transition=0.88 + 0.12 * u,
            preset=preset,
            edge_glitch=0.86,
            early_code_scatter=0.0,
            bg_hex=bg_hex,
            seed=seed + 700 + (k // 2) * 7,
            density_res=final_dens,
            anchors=final_anchors,
        )
        prev_rendered = frame
        vfx_frames.append(frame)
        vfx_labels.append(f"F{len(vfx_frames):03d} Act2: BSOD Lock")
        timeline_entries.append({"frame": len(vfx_frames), "phase": "Act2_bsod_lock"})

    # 2D. Ultra-Fine-Grained In-Place Pixel Code-ification (code_level: 0.04 -> 1.00, void_fill: 0.00 -> 0.85)
    # Includes 1 NON-RECURSIVE Level-1 (16% area cap) B/D wave in the middle!
    wave_lo = int(round(n_pix_code * 0.46))
    wave_hi = min(n_pix_code - 3, wave_lo + (3 if test_compact else max(5, int(round(8 * dscale)))))
    w_sp_start = len(vfx_frames) + wave_lo
    spike_ranges.append((w_sp_start, w_sp_start + (wave_hi - wave_lo), "Shock3_MidCode_Surgical"))

    clean_bsod = render_color_to_bsod_bridge(
        final_src,
        transition=1.0,
        preset=preset,
        edge_glitch=0.86,
        bg_hex=bg_hex,
        seed=seed + 801,
        density_res=final_dens,
        anchors=final_anchors,
    )
    last_code_frame = clean_bsod
    shock3_anchor: np.ndarray | None = None
    shock3_mask = select_semantic_spike_mask(final_anchors, max_area_ratio=0.16, mb=16, seed=seed + 303)

    for k in range(n_pix_code):
        u = k / max(1, n_pix_code - 1)
        code_lvl = 0.04 + 0.96 * u
        v_fill = float(np.clip((u - 0.18) / 0.82, 0.0, 1.0)) * 0.85
        seed_k = seed + 900 + (k // 2) * 5

        if wave_lo <= k < wave_hi:
            wk = k - wave_lo
            wlen = wave_hi - wave_lo
            if shock3_anchor is None:
                shock3_anchor = prev_rendered.copy() if prev_rendered is not None else last_code_frame.copy()
            s_val = _bell_curve(wk, wlen, lo=0.30, hi=0.72)
            w_style = "pixel-stretch" if wk < (wlen // 2) else "slit-shatter"
            raw_code, _ = pixel_bsod_to_code_ascii(
                clean_bsod,
                code_level=code_lvl,
                cell_size=ascii_cell,
                void_fill=v_fill,
                bg_hex=bg_hex,
                seed=seed_k,
            )
            if use_datamosh:
                frame = apply_optical_flow_datamosh(
                    raw_code,
                    shock3_anchor,
                    flow=last_flow,
                    strength=s_val,
                    style=w_style,
                    anchor_mask=shock3_mask,
                    preserve_natural_color=False,
                    bg_hex=bg_hex,
                    seed=seed + 1100 + (wk // 2) * 17,
                )
            else:
                frame = apply_localized_warp(
                    raw_code,
                    strength=s_val,
                    style=w_style,
                    anchor_mask=shock3_mask,
                    bg_hex=bg_hex,
                    seed=seed + 1100 + (wk // 2) * 17,
                )
            phase = "Act2_mid_code_BD_wave"
            lbl = f"F{len(vfx_frames)+1:03d} Act2: LocalWave ({'DM' if use_datamosh else 'NoDM'})"
        else:
            frame, _ = pixel_bsod_to_code_ascii(
                clean_bsod,
                code_level=code_lvl,
                cell_size=ascii_cell,
                void_fill=v_fill,
                bg_hex=bg_hex,
                seed=seed_k,
            )
            phase = "Act2_pixel_code_ramp"
            lbl = f"F{len(vfx_frames)+1:03d} Act2: Code {int(round(code_lvl*100))}%"
            prev_rendered = frame

        last_code_frame = frame
        vfx_frames.append(frame)
        vfx_labels.append(lbl)
        timeline_entries.append({"frame": len(vfx_frames), "phase": phase, "code_level": round(code_lvl, 3)})

    # =========================================================================
    # ACT 3: Direct-Inheritance Progressive AI Code Takeover (Zero Blank Reset!)
    # =========================================================================
    n_act3 = 6 if test_compact else max(16, int(round(36 * dscale)))
    act3_base = last_code_frame.copy()
    act3_final = act3_base
    for k in range(n_act3):
        cov = (k + 1) / float(n_act3)
        frame = render_bsod_code_finale(
            ghost_bgr=act3_base,
            preset=ai_era,
            layout=finale_layout,
            code_color="mono",
            ghost_strength=0.92,
            glitch_strength=0.45 + 0.15 * cov,
            edge_chroma=0.72,
            bg_hex=bg_hex,
            coverage=cov,
            seed=seed + 1500,
        )
        act3_final = frame
        prev_rendered = frame
        vfx_frames.append(frame)
        vfx_labels.append(f"F{len(vfx_frames):03d} Act3: AI #{1 if finale_layout=='stream-tear' else 5} {int(round(cov*100))}%")
        timeline_entries.append({"frame": len(vfx_frames), "phase": "Act3_ai_code_takeover", "coverage": round(cov, 3)})

    # =========================================================================
    # ACT 3 -> ACT 4 BREATH (`calm` stillness OR `spike` non-recursive final tremor)
    # =========================================================================
    n_breath = 4 if test_compact else max(8, int(round(14 * dscale)))
    if pre_finale_breath == "spike":
        n_sp = max(2, int(round(n_breath * 0.58)))
        b4_start = len(vfx_frames)
        shock4_anchor = act3_final.copy()
        shock4_mask = select_semantic_spike_mask(final_anchors, max_area_ratio=0.16, mb=16, seed=seed + 404)
        for k in range(n_breath):
            if k < n_sp:
                s_val = _bell_curve(k, n_sp, lo=0.32, hi=0.74)
                if use_datamosh:
                    frame = apply_optical_flow_datamosh(
                        act3_final,
                        shock4_anchor,
                        flow=last_flow,
                        strength=s_val,
                        style="pixel-stretch" if (k % 2 == 0) else "slit-shatter",
                        anchor_mask=shock4_mask,
                        preserve_natural_color=False,
                        bg_hex=bg_hex,
                        seed=seed + 1700 + (k // 2) * 19,
                    )
                else:
                    frame = apply_localized_warp(
                        act3_final,
                        strength=s_val,
                        style="pixel-stretch" if (k % 2 == 0) else "slit-shatter",
                        anchor_mask=shock4_mask,
                        bg_hex=bg_hex,
                        seed=seed + 1700 + (k // 2) * 19,
                    )
                lbl = f"F{len(vfx_frames)+1:03d} Breath: Final Spike"
            else:
                frame = act3_final.copy()
                lbl = f"F{len(vfx_frames)+1:03d} Breath: Settle"
            prev_rendered = frame
            vfx_frames.append(frame)
            vfx_labels.append(lbl)
            timeline_entries.append({"frame": len(vfx_frames), "phase": "Breath_spike"})
        spike_ranges.append((b4_start, b4_start + n_sp, "Shock4_PreFinale_Spike"))
    else:
        for k in range(n_breath):
            frame = act3_final.copy()
            vfx_frames.append(frame)
            vfx_labels.append(f"F{len(vfx_frames):03d} Breath: Calm Hold")
            timeline_entries.append({"frame": len(vfx_frames), "phase": "Breath_calm"})

    # =========================================================================
    # ACT 4: ONE Final Emotional Climax (Directly Inheriting `act3_final`, Zero Seam!)
    # =========================================================================
    n_act4 = finale_frames if finale_frames is not None else max(48, int(round(132 * dscale)))
    if ending == "particle":
        # Candidate A: 4-layer 'burning ash' slow fluttering peel directly from `act3_final`!
        act4_seq = render_inherited_ash_peel_sequence(
            source_code_bgr=act3_final,
            core_mask=core_mask,
            num_frames=n_act4,
            ai_era=ai_era,
            bg_hex=bg_hex,
            seed=seed,
        )
        for k, fr in enumerate(act4_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{len(vfx_frames):03d} Act4-A: AshPeel {int(round(100*k/max(1,n_act4-1)))}%")
            timeline_entries.append({"frame": len(vfx_frames), "phase": "Act4A_ash_peel_finale"})
    else:
        # Candidate B: ZERO particles! Exact `act3_final` pushed upward by live cursor + blue spikes!
        act4_seq = render_inherited_cursor_push_sequence(
            source_code_bgr=act3_final,
            num_frames=n_act4,
            bg_hex=bg_hex,
            seed=seed,
        )
        for k, fr in enumerate(act4_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{len(vfx_frames):03d} Act4-B: CursorPush {int(round(100*k/max(1,n_act4-1)))}%")
            timeline_entries.append({"frame": len(vfx_frames), "phase": "Act4B_cursor_push_finale"})

    bg_arr = np.array(hex_to_bgr(bg_hex), dtype=np.uint8)
    final_pure_blue = bool(np.all(vfx_frames[-1] == bg_arr))

    # --- Export Outputs ---
    full_frames = pre_frames + vfx_frames
    full_mp4_path = out_root / f"full_stitched_{target_fps}fps.mp4"
    vfx_tail_mp4_path = out_root / f"vfx_tail_{target_fps}fps.mp4"
    preview_gif_path = out_root / "preview_12fps.gif"
    contact_sheet_path = out_root / "contact_sheet_24.png"
    timeline_json_path = out_root / "timeline.json"

    _write_mp4(full_frames, full_mp4_path, float(target_fps))
    _write_mp4(vfx_frames, vfx_tail_mp4_path, float(target_fps))

    # Lightweight preview GIF sampled cleanly to <= 90 frames so file stays snappy
    gif_step = max(2, len(vfx_frames) // 85)
    gif_w = min(640 if (w / max(1.0, float(h))) >= 2.2 else 480, w)
    gif_h = max(16, int(round(h * (gif_w / float(w)))))
    pil_frames = [
        Image.fromarray(cv2.cvtColor(cv2.resize(f, (gif_w, gif_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        for f in vfx_frames[::gif_step]
    ]
    if pil_frames:
        pil_frames[0].save(
            str(preview_gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 * gif_step / max(1, target_fps))),
            loop=0,
            optimize=False,
        )

    _write_contact_sheet_24(vfx_frames, vfx_labels, contact_sheet_path)

    if save_frames:
        frames_dir = out_root / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for idx, fr in enumerate(vfx_frames):
            cv2.imwrite(str(frames_dir / f"frame_{idx+1:04d}.png"), fr)

    summary = {
        "version": "v13",
        "input": str(in_path.name),
        "resolution": [w, h],
        "preset": preset,
        "fps": target_fps,
        "overlap_sec": overlap_sec,
        "finale_layout": finale_layout,
        "ending": ending,
        "pre_finale_breath": pre_finale_breath,
        "duration_scale": dscale,
        "ai_era": ai_era,
        "use_datamosh": bool(use_datamosh),
        "bg_hex": bg_hex,
        "total_frames": len(full_frames),
        "vfx_frames": len(vfx_frames),
        "vfx_duration_sec": round(len(vfx_frames) / float(target_fps), 2),
        "final_pure_blue": final_pure_blue,
        "spike_ranges": [{"start": s0, "end": s1, "name": sn} for s0, s1, sn in spike_ranges],
        "source_meta": src_meta,
        "timeline": timeline_entries,
    }
    timeline_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return VideoVfxOutputs(
        full_mp4_path=full_mp4_path,
        vfx_tail_mp4_path=vfx_tail_mp4_path,
        preview_gif_path=preview_gif_path,
        contact_sheet_path=contact_sheet_path,
        timeline_json_path=timeline_json_path,
        total_frames=len(full_frames),
        vfx_frames=len(vfx_frames),
        fps=target_fps,
        final_pure_blue=final_pure_blue,
        spike_ranges=spike_ranges,
    )
