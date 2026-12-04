"""24fps Video 2.0s-Overlap + Optical-Flow Datamosh + Dual Finale VFX Pipeline (v12).

Supports both real video files (.mp4, .mov, .avi, .mkv) and still images (.jpg, .png, .webp):
  1. Video Timestamp Sync: resamples the last `overlap_sec` (default 2.0s -> 48 frames @ 24fps)
     of the input video at exact 24fps timestamps with EMA edge-mask smoothing & 12Hz glyph hold.
  2. Storyboard Frame A -> C -> B -> D -> E -> F Choreography during the 2.0s live video overlap:
     - Early RGB chroma glitch + edge/background random code emergence (Frames D & F).
     - Shock spikes B (`pixel-stretch`) & D (`slit-shatter`) with explicit `use_datamosh` toggle
       (real Farneback optical-flow P-frame datamosh ON vs clean geometric warp OFF for A/B).
  3. Post-Video Climax (Frame G -> Frame H) with ONLY team-approved layouts #1 (`stream-tear`)
     and #5 (`radial-dissolve`) and two selectable final endings:
     - `particle` (Candidate A): Warped form shatters & erases into particles -> dense AI code
       wall -> 3-layer parallax cohesive token ascent + curl wind -> pure `#0132D5` BSOD blue.
     - `cursor-push` (Candidate B): Dense AI code wall + live blinking `█` pointer -> accelerating
       Enter newline pushes scrolling code upward off screen -> `#0132D5` blue void + 4 sharp
       intermittent signal-noise spikes -> pure `#0132D5` BSOD blue.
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
from src.flying_code import render_form_scatter_sequence, render_particle_finale_sequence
from src.pixel_ascii import pixel_bsod_to_code_ascii
from src.pixel_warp import apply_optical_flow_datamosh, compute_optical_flow, warp_bsod_geometry
from src.render import DEFAULT_BG_HEX, hex_to_bgr
from src.terminal_push_finale import render_terminal_push_finale_sequence


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
V12_FINALE_LAYOUTS = ("stream-tear", "radial-dissolve")
V12_ENDINGS = ("particle", "cursor-push")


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


def _is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def _resize_to_even_max_width(bgr: np.ndarray, max_width: int | None) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max_width is not None and max_width > 0 and w > max_width:
        scale = max_width / float(w)
        nw = max(16, int(round(w * scale)) & ~1)
        nh = max(16, int(round(h * scale)) & ~1)
        return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    # H.264 / avc1 requires even width & height
    nw = max(16, w & ~1)
    nh = max(16, h & ~1)
    if nw != w or nh != h:
        return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return bgr


def _load_video_segments(
    input_path: Path,
    overlap_sec: float,
    target_fps: int,
    max_width: int | None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Load & timestamp-resample pre-overlap frames and overlap window frames at `target_fps`."""
    if not _is_video_path(input_path):
        img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        img = _resize_to_even_max_width(img, max_width)
        n_overlap = max(12, int(round(overlap_sec * target_fps)))
        # Still-photo mode: empty pre-overlap, `n_overlap` frames of the image
        overlap_frames = [img.copy() for _ in range(n_overlap)]
        meta = {
            "source_type": "image",
            "src_fps": float(target_fps),
            "src_duration_sec": float(overlap_sec),
            "pre_overlap_frames": 0,
            "overlap_frames": n_overlap,
        }
        return [], overlap_frames, meta

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 1.0 or src_fps > 240.0:
        src_fps = 24.0

    raw_frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        raw_frames.append(_resize_to_even_max_width(frame, max_width))
    cap.release()

    if not raw_frames:
        raise RuntimeError(f"Video contained zero readable frames: {input_path}")

    total_src = len(raw_frames)
    duration_sec = total_src / src_fps
    eff_overlap = min(float(overlap_sec), duration_sec)
    overlap_start_sec = max(0.0, duration_sec - eff_overlap)

    def _sample_at_time(t_sec: float) -> np.ndarray:
        idx = int(round(t_sec * src_fps))
        idx = max(0, min(total_src - 1, idx))
        return raw_frames[idx]

    # Pre-overlap clean video resampled to target_fps
    n_pre = int(round(overlap_start_sec * target_fps))
    pre_frames = [_sample_at_time(i / float(target_fps)) for i in range(n_pre)]

    # Overlap window [overlap_start_sec .. duration_sec] resampled strictly at target_fps
    n_overlap = max(12, int(round(eff_overlap * target_fps)))
    overlap_frames = [
        _sample_at_time(overlap_start_sec + (i / float(target_fps)))
        for i in range(n_overlap)
    ]

    meta = {
        "source_type": "video",
        "src_fps": round(src_fps, 3),
        "src_frames": total_src,
        "src_duration_sec": round(duration_sec, 3),
        "overlap_start_sec": round(overlap_start_sec, 3),
        "effective_overlap_sec": round(eff_overlap, 3),
        "pre_overlap_frames": len(pre_frames),
        "overlap_frames": len(overlap_frames),
    }
    return pre_frames, overlap_frames, meta


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int) -> None:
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
    """Save a crisp 6x4 (24-cut) contact sheet spanning the full VFX sequence."""
    n = len(frames)
    if n == 0:
        return
    idxs = np.linspace(0, n - 1, 24).round().astype(int)
    tiles = []
    for idx in idxs:
        im = cv2.resize(frames[int(idx)], (320, 240), interpolation=cv2.INTER_AREA)
        bar = np.zeros((24, 320, 3), dtype=np.uint8)
        bar[:] = (16, 16, 22)
        lbl = labels[int(idx)] if int(idx) < len(labels) else f"F{int(idx)+1:03d}"
        cv2.putText(bar, lbl[:34], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
        tile = np.vstack([bar, im])
        tile = cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(12, 12, 16))
        tiles.append(tile)
    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(6)]
    cv2.imwrite(str(out_path), np.vstack(rows))


def render_video_vfx_sequence(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "shadow",
    overlap_sec: float = 2.0,
    fps: int = 24,
    finale_layout: str = "stream-tear",
    ending: str = "particle",
    ai_era: str = "genesis",
    use_datamosh: bool = True,
    bg_hex: str = DEFAULT_BG_HEX,
    max_width: int | None = 1024,
    seed: int = 42,
    save_frames: bool = False,
    finale_frames: int | None = None,
) -> VideoVfxOutputs:
    """Run the complete v12 24fps 2.0s video-overlap + optical-flow datamosh + dual finale pipeline."""
    if finale_layout not in V12_FINALE_LAYOUTS:
        raise ValueError(f"v12 finale_layout must be one of {V12_FINALE_LAYOUTS}, got {finale_layout!r}")
    if ending not in V12_ENDINGS:
        raise ValueError(f"v12 ending must be one of {V12_ENDINGS}, got {ending!r}")

    in_path = Path(input_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target_fps = max(6, int(fps))

    pre_frames, overlap_src, src_meta = _load_video_segments(
        input_path=in_path,
        overlap_sec=overlap_sec,
        target_fps=target_fps,
        max_width=max_width,
    )
    h, w = overlap_src[0].shape[:2]
    n_ov = len(overlap_src)

    # --- Stage 1: 2.0s Live Video Overlap (Storyboard Frames A -> C -> B -> D -> E -> F -> G-lock) ---
    vfx_frames: list[np.ndarray] = []
    vfx_labels: list[str] = []
    timeline_entries: list[dict] = []

    ema_density: np.ndarray | None = None
    ema_edge: np.ndarray | None = None
    ema_fg: np.ndarray | None = None
    prev_rendered: np.ndarray | None = None
    last_flow: np.ndarray | None = None
    alpha_ema = 0.65

    # Exact Frame B (pixel-stretch spike) and Frame E (slit-shatter code spike) frame windows
    b_start = max(2, int(round(n_ov * 0.24)))
    b_end = min(n_ov - 6, b_start + max(2, int(round(n_ov * 0.065))))
    e_start = max(b_end + 4, int(round(n_ov * 0.56)))
    e_end = min(n_ov - 4, e_start + max(3, int(round(n_ov * 0.085))))
    lock_start = max(e_end + 2, int(round(n_ov * 0.89)))

    for i in range(n_ov):
        u = i / max(1, n_ov - 1)
        curr_src = overlap_src[i]
        # 12Hz glyph cadence (hold character random seed for 2 frames at 24fps)
        seed_i = seed + (i // 2) * 7

        # Compute dense Farneback optical flow when video is moving
        flow_i: np.ndarray | None = None
        if i > 0:
            flow_i = compute_optical_flow(overlap_src[i - 1], curr_src)
            last_flow = flow_i

        # EMA temporal edge-mask smoothing (kills single-frame Canny/DoG boiling!)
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

        # Frame A -> C -> B -> D -> E -> F -> G-Lock choreography
        if i < int(round(n_ov * 0.14)):
            # Frame A: RGB split + early micro-glitch
            phase = "A_rgb_glitch"
            t_local = i / max(1, int(round(n_ov * 0.14)) - 1)
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.06 + 0.14 * t_local,
                preset=preset,
                edge_glitch=0.55 + 0.25 * t_local,
                early_code_scatter=0.0,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
            )
            lbl = f"F{i+1:03d} A: RGB Split"

        elif i < b_start:
            # Frame C: Snap back almost clean with subtle RGB fringe
            phase = "C_snap_back"
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.02,
                preset=preset,
                edge_glitch=0.35,
                early_code_scatter=0.0,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
            )
            lbl = f"F{i+1:03d} C: Snap Back"

        elif b_start <= i < b_end:
            # Frame B (Zzzzt! Spike 1): Warped BSOD flash (B pixel-stretch, Datamosh ON/OFF!)
            phase = "B_spike_pixel_stretch"
            bsod_f = render_color_to_bsod_bridge(
                curr_src,
                transition=1.0,
                preset=preset,
                edge_glitch=0.92,
                bg_hex=bg_hex,
                seed=seed + i * 19,
                density_res=smooth_dens,
            )
            if use_datamosh:
                frame = apply_optical_flow_datamosh(
                    bsod_f,
                    prev_rendered,
                    flow=flow_i,
                    strength=0.84,
                    style="pixel-stretch",
                    bg_hex=bg_hex,
                    seed=seed + i * 19,
                )
            else:
                frame = warp_bsod_geometry(
                    bsod_f,
                    strength=0.84,
                    style="pixel-stretch",
                    bg_hex=bg_hex,
                    seed=seed + i * 19,
                )
            lbl = f"F{i+1:03d} B: Spike ({'DM' if use_datamosh else 'NoDM'})"

        elif i < e_start:
            # Frame D: RGB spread intensifies + Edge & Background random code emergence!
            phase = "D_rgb_early_code"
            t_local = (i - b_end) / max(1, (e_start - b_end) - 1)
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.14 + 0.24 * t_local,
                preset=preset,
                edge_glitch=0.72 + 0.22 * t_local,
                early_code_scatter=0.26 + 0.40 * t_local,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
            )
            lbl = f"F{i+1:03d} D: RGB+Code {int(round(t_local*100))}%"

        elif e_start <= i < e_end:
            # Frame E (Zzzzt! Spike 2): Sudden Code + Glitch Flash (D slit-shatter, Datamosh ON/OFF!)
            phase = "E_spike_slit_shatter"
            bsod_f = render_color_to_bsod_bridge(
                curr_src,
                transition=1.0,
                preset=preset,
                edge_glitch=0.95,
                bg_hex=bg_hex,
                seed=seed + i * 23,
                density_res=smooth_dens,
            )
            code_f, _ = pixel_bsod_to_code_ascii(
                bsod_f,
                code_level=0.76,
                cell_size=9,
                void_fill=0.40,
                bg_hex=bg_hex,
                seed=seed + i * 23,
            )
            if use_datamosh:
                frame = apply_optical_flow_datamosh(
                    code_f,
                    prev_rendered,
                    flow=flow_i,
                    strength=0.86,
                    style="slit-shatter",
                    bg_hex=bg_hex,
                    seed=seed + i * 23,
                )
            else:
                frame = warp_bsod_geometry(
                    code_f,
                    strength=0.86,
                    style="slit-shatter",
                    bg_hex=bg_hex,
                    seed=seed + i * 23,
                )
            lbl = f"F{i+1:03d} E: CodeSpike ({'DM' if use_datamosh else 'NoDM'})"

        elif i < lock_start:
            # Frame F: Mid-state return -> intensifying RGB spread + heavy edge/bg code -> BSOD takeover
            phase = "F_deep_bridge_code"
            t_local = (i - e_end) / max(1, (lock_start - e_end) - 1)
            frame = render_color_to_bsod_bridge(
                curr_src,
                transition=0.40 + 0.50 * (t_local ** 1.15),
                preset=preset,
                edge_glitch=0.82 + 0.18 * t_local,
                early_code_scatter=0.62 + 0.36 * t_local,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
            )
            lbl = f"F{i+1:03d} F: Deep Code {int(round(t_local*100))}%"

        else:
            # Frame F->G Lock-In: Full BSOD pixel-driven ASCII + B/D warp momentum at video end T!
            phase = "G_lock_in"
            t_local = (i - lock_start) / max(1, (n_ov - lock_start) - 1)
            bsod_f = render_color_to_bsod_bridge(
                curr_src,
                transition=1.0,
                preset=preset,
                edge_glitch=0.95,
                bg_hex=bg_hex,
                seed=seed_i,
                density_res=smooth_dens,
            )
            code_f, _ = pixel_bsod_to_code_ascii(
                bsod_f,
                code_level=0.68 + 0.26 * t_local,
                cell_size=9,
                void_fill=0.35 + 0.25 * t_local,
                warp_strength=0.35 + 0.35 * t_local,
                warp_style="pixel-stretch" if (i % 2 == 0) else "slit-shatter",
                bg_hex=bg_hex,
                seed=seed_i,
            )
            if use_datamosh and t_local >= 0.40:
                frame = apply_optical_flow_datamosh(
                    code_f,
                    prev_rendered,
                    flow=flow_i,
                    strength=0.42 + 0.34 * t_local,
                    style="pixel-stretch",
                    bg_hex=bg_hex,
                    seed=seed_i,
                )
            else:
                frame = code_f
            lbl = f"F{i+1:03d} G0: Lock-In"

        prev_rendered = frame
        vfx_frames.append(frame)
        vfx_labels.append(lbl)
        timeline_entries.append({"frame": i + 1, "u": round(u, 4), "phase": phase, "datamosh": bool(use_datamosh)})

    # --- Stage 2: Post-Video Climax (Frame G Shatter -> Candidate A or Candidate B Frame H) ---
    handoff_frame = vfx_frames[-1]
    base_idx = len(vfx_frames)

    if ending == "particle":
        n_g = 18 if finale_frames is None else max(6, int(round(finale_frames * 0.26)))
        n_h = 52 if finale_frames is None else max(12, finale_frames - n_g)
        g_seq = render_form_scatter_sequence(
            handoff_frame,
            num_frames=n_g,
            flow=last_flow,
            cell_size=10,
            bg_hex=bg_hex,
            seed=seed,
        )
        h_seq = render_particle_finale_sequence(
            h=h,
            w=w,
            num_frames=n_h,
            layout=finale_layout,
            ai_era=ai_era,
            bg_hex=bg_hex,
            seed=seed,
            seed_bg_frame=g_seq[-1],
        )
        for k, fr in enumerate(g_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{base_idx+k+1:03d} G: Shatter {int(round(100*k/max(1,n_g-1)))}%")
            timeline_entries.append({"frame": base_idx + k + 1, "phase": "G_form_scatter"})
        for k, fr in enumerate(h_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{base_idx+n_g+k+1:03d} H-A: Particle {int(round(100*k/max(1,n_h-1)))}%")
            timeline_entries.append({"frame": base_idx + n_g + k + 1, "phase": "H_particle_finale"})
    else:
        # Candidate B: brief Form-G shatter into live blinking cursor newline-push + blue-void spikes
        n_g = 10 if finale_frames is None else max(4, int(round(finale_frames * 0.15)))
        n_h = 66 if finale_frames is None else max(16, finale_frames - n_g)
        g_seq = render_form_scatter_sequence(
            handoff_frame,
            num_frames=n_g,
            flow=last_flow,
            cell_size=10,
            bg_hex=bg_hex,
            seed=seed,
        )
        h_seq = render_terminal_push_finale_sequence(
            h=h,
            w=w,
            num_frames=n_h,
            layout=finale_layout,
            ai_era=ai_era,
            bg_hex=bg_hex,
            seed=seed,
        )
        for k, fr in enumerate(g_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{base_idx+k+1:03d} G: Shatter {int(round(100*k/max(1,n_g-1)))}%")
            timeline_entries.append({"frame": base_idx + k + 1, "phase": "G_form_scatter"})
        for k, fr in enumerate(h_seq):
            vfx_frames.append(fr)
            vfx_labels.append(f"F{base_idx+n_g+k+1:03d} H-B: CursorPush {int(round(100*k/max(1,n_h-1)))}%")
            timeline_entries.append({"frame": base_idx + n_g + k + 1, "phase": "H_cursor_push_finale"})

    # Check pure #0132D5 BSOD ending guarantee
    bg_arr = np.array(hex_to_bgr(bg_hex), dtype=np.uint8)
    final_pure_blue = bool(np.all(vfx_frames[-1] == bg_arr))

    # --- Export Outputs ---
    full_frames = pre_frames + vfx_frames
    full_mp4_path = out_root / f"full_stitched_{target_fps}fps.mp4"
    vfx_tail_mp4_path = out_root / f"vfx_tail_{target_fps}fps.mp4"
    preview_gif_path = out_root / "preview_12fps.gif"
    contact_sheet_path = out_root / "contact_sheet_24.png"
    timeline_json_path = out_root / "timeline.json"

    _write_mp4(full_frames, full_mp4_path, target_fps)
    _write_mp4(vfx_frames, vfx_tail_mp4_path, target_fps)

    # Save 12fps lightweight preview GIF of the VFX tail
    gif_step = max(1, target_fps // 12)
    gif_w = min(512, w)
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
            duration=int(round(1000.0 / max(1, target_fps / gif_step))),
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
        "input": str(in_path.name),
        "preset": preset,
        "fps": target_fps,
        "overlap_sec": overlap_sec,
        "finale_layout": finale_layout,
        "ending": ending,
        "ai_era": ai_era,
        "use_datamosh": bool(use_datamosh),
        "bg_hex": bg_hex,
        "total_frames": len(full_frames),
        "vfx_frames": len(vfx_frames),
        "final_pure_blue": final_pure_blue,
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
    )
