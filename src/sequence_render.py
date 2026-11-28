"""Full multi-frame seizure-pulse sequence renderer (lossless PNG sequence + MP4 + contact sheet)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from PIL import Image

from src.bsod_bridge import render_color_to_bsod_bridge
from src.edge_glitch import apply_color_edge_glitch
from src.extractors import build_density_map
from src.pixel_ascii import pixel_bsod_to_code_ascii
from src.pixel_warp import warp_ascii_chromatic_finish, warp_bsod_geometry
from src.render import DEFAULT_BG_HEX, DEFAULT_FG_HEX
from src.vscode_finale import render_bsod_code_finale


@dataclass(frozen=True)
class FrameSpec:
    """Explicit per-frame rendering specification for deterministic full-sequence production."""

    index: int  # 1-based frame number
    act: str
    stage: str  # original | color-glitch | bridge | bsod | pixel-ascii | finale
    bridge_level: float = 0.0
    edge_glitch: float = 0.85
    edge_chroma: float = 0.85
    code_level: float = 0.0
    void_fill: float = 0.65
    warp_strength: float = 0.0
    warp_style: str = "combo"
    glitch_strength: float = 0.65
    is_jolt: bool = False
    invert_strobe: bool = False
    seed: int = 42
    note: str = ""


def _build_canonical_96_specs(base_seed: int = 42) -> list[FrameSpec]:
    """Build the 5-Act, 6-Jolt 96-frame seizure-pulse choreography."""
    specs: list[FrameSpec] = []

    def add(
        act: str,
        stage: str,
        *,
        bridge: float = 0.0,
        eg: float = 0.85,
        ec: float = 0.85,
        code: float = 0.0,
        vf: float = 0.65,
        ws: float = 0.0,
        wstyle: str = "combo",
        gl: float = 0.65,
        jolt: bool = False,
        inv: bool = False,
        note: str = "",
    ) -> None:
        idx = len(specs) + 1
        specs.append(
            FrameSpec(
                index=idx,
                act=act,
                stage=stage,
                bridge_level=bridge,
                edge_glitch=eg,
                edge_chroma=ec,
                code_level=code,
                void_fill=vf,
                warp_strength=ws,
                warp_style=wstyle,
                glitch_strength=gl,
                is_jolt=jolt,
                invert_strobe=inv,
                seed=base_seed + idx * 13,
                note=note,
            )
        )

    # --- ACT 1 (F001-F012): Reality + JOLT 1 Fakeout Flash + Color Glitch Ramp ---
    for _ in range(5):  # F001-F005
        add("Act1", "original", eg=0.0, ec=0.0, note="calm reality")
    # F006: JOLT 1 — 1-frame flash-forward seizure
    add("Act1", "bridge", bridge=0.30, eg=0.92, ec=0.90, jolt=True, note="JOLT 1: 1f flash-forward")
    for _ in range(2):  # F007-F008: snap BACK to reality
        add("Act1", "original", eg=0.0, ec=0.0, note="fakeout snap-back")
    for eg_v in (0.38, 0.56, 0.74, 0.88):  # F009-F012
        add("Act1", "color-glitch", eg=eg_v, ec=0.85, note="color edge glitch ramp")

    # --- ACT 2 (F013-F028): Gentle Reality Bridge + JOLT 2 BSOD Surge & Recoil Stutter ---
    for bv in (0.14, 0.17, 0.21, 0.25, 0.28):  # F013-F017
        add("Act2", "bridge", bridge=bv, eg=0.85, ec=0.85, note="gentle reality bridge")
    # F018-F019: JOLT 2 — sudden BSOD flash-forward + wave-shear
    add("Act2", "bridge", bridge=0.90, ws=0.48, wstyle="wave-shear", jolt=True, note="JOLT 2a: BSOD flash surge")
    add("Act2", "bridge", bridge=0.96, ws=0.65, wstyle="wave-shear", jolt=True, note="JOLT 2b: BSOD peak surge")
    # F020: violent recoil back to low bridge
    add("Act2", "bridge", bridge=0.26, jolt=True, note="JOLT 2c: reality recoil")
    # F021-F028: stuttering non-linear climb (includes 0.56 -> 0.44 rollback stutter)
    for bv in (0.36, 0.48, 0.56, 0.44, 0.64, 0.76, 0.89, 0.98):
        add("Act2", "bridge", bridge=bv, eg=0.85, ec=0.85, note="stutter bridge climb")

    # --- ACT 3 (F029-F044): BSOD Chroma Lock + Pixel-ASCII Infect + JOLT 3 (3-Frame Seizure 1) ---
    for _ in range(4):  # F029-F032
        add("Act3", "bsod", eg=0.85, ec=0.85, note="BSOD chroma lock")
    for cv in (0.18, 0.23, 0.28, 0.33, 0.38, 0.42):  # F033-F038
        add("Act3", "pixel-ascii", code=cv, vf=0.0, ws=0.0, gl=0.65, note="pixel-ASCII infect")
    # F039-F041: JOLT 3 — 3-frame escalating geometric convulsion
    add("Act3", "pixel-ascii", code=0.46, vf=0.0, ws=0.72, wstyle="wave-shear", gl=0.72, jolt=True, note="JOLT 3a: wave-shear")
    add("Act3", "pixel-ascii", code=0.52, vf=0.0, ws=0.96, wstyle="combo", gl=0.78, jolt=True, note="JOLT 3b: combo peak buckle")
    add("Act3", "pixel-ascii", code=0.48, vf=0.0, ws=0.68, wstyle="slit-shatter", gl=0.72, jolt=True, note="JOLT 3c: slit-shatter recoil")
    for cv, wv in ((0.55, 0.0), (0.59, 0.0), (0.63, 0.08)):  # F042-F044
        add("Act3", "pixel-ascii", code=cv, vf=0.10, ws=wv, wstyle="wave-shear", gl=0.65, note="re-lock in ASCII")

    # --- ACT 4 (F045-F064): Code Mosaic + JOLT 4 (Vortex + Finale Flash) + JOLT 5 (Max Collapse) ---
    for cv, wv in ((0.68, 0.0), (0.72, 0.10), (0.76, 0.14), (0.79, 0.08), (0.82, 0.16), (0.84, 0.12)):  # F045-F050
        add("Act4", "pixel-ascii", code=cv, vf=0.35, ws=wv, wstyle="wave-shear", gl=0.68, note="code mosaic tremor")
    # F051-F053: JOLT 4 — vortex twist + 1f subliminal finale strobe + pixel-stretch snap
    add("Act4", "pixel-ascii", code=0.84, vf=0.55, ws=0.88, wstyle="vortex-buckle", gl=0.78, jolt=True, note="JOLT 4a: vortex-buckle")
    add("Act4", "finale", code=1.00, vf=0.72, ws=0.38, wstyle="wave-shear", gl=0.94, jolt=True, note="JOLT 4b: 1f finale flash-forward")
    add("Act4", "pixel-ascii", code=0.88, vf=0.60, ws=0.92, wstyle="pixel-stretch", gl=0.80, jolt=True, note="JOLT 4c: pixel-stretch snap")
    for cv, vfv, wv in (
        (0.88, 0.45, 0.0),
        (0.90, 0.50, 0.08),
        (0.92, 0.56, 0.0),
        (0.93, 0.62, 0.12),
        (0.95, 0.66, 0.08),
        (0.96, 0.70, 0.14),
    ):  # F054-F059
        add("Act4", "pixel-ascii", code=cv, vf=vfv, ws=wv, wstyle="pixel-stretch", gl=0.68, note="code + void fill build")
    # F060-F062: JOLT 5 — maximum geometry collapse 3-hit
    add("Act4", "pixel-ascii", code=0.94, vf=0.72, ws=0.86, wstyle="slit-shatter", gl=0.80, jolt=True, note="JOLT 5a: slit-shatter")
    add("Act4", "pixel-ascii", code=0.98, vf=0.75, ws=1.00, wstyle="combo", gl=0.88, jolt=True, note="JOLT 5b: MAX collapse")
    add("Act4", "pixel-ascii", code=0.96, vf=0.74, ws=0.72, wstyle="wave-shear", gl=0.76, jolt=True, note="JOLT 5c: wave recoil")
    # F063-F064: 2-frame calm breath in settled full code + void fill right before finale eruption
    add("Act4", "pixel-ascii", code=1.00, vf=0.75, ws=0.0, gl=0.65, note="settled full code + void")
    add("Act4", "pixel-ascii", code=1.00, vf=0.75, ws=0.0, gl=0.65, note="breath before finale")

    # --- ACT 5 (F065-F096): Direct-Inherited Finale Eruption + JOLT 6 Overload + Hard Lock ---
    for gl_v in (0.48, 0.56, 0.62, 0.68, 0.72, 0.78, 0.82, 0.86):  # F065-F072
        add("Act5", "finale", code=1.00, vf=0.75, ws=0.0, gl=gl_v, note="finale eruption")
    # F073-F076: JOLT 6 — finale overload + 1f negative strobe
    add("Act5", "finale", code=1.00, vf=0.75, ws=0.72, wstyle="wave-shear", gl=0.90, jolt=True, note="JOLT 6a: finale wave overload")
    add("Act5", "finale", code=1.00, vf=0.75, ws=0.88, wstyle="combo", gl=0.95, jolt=True, note="JOLT 6b: finale combo overload")
    add("Act5", "finale", code=1.00, vf=0.75, ws=0.65, wstyle="slit-shatter", gl=0.95, jolt=True, inv=True, note="JOLT 6c: 1f invert strobe")
    add("Act5", "finale", code=1.00, vf=0.75, ws=0.55, wstyle="pixel-stretch", gl=0.86, jolt=True, note="JOLT 6d: streak recoil")
    # F077-F096 (20 frames): high-energy climax sustain with sharp 1f micro-twitches & final hard lock
    for offset in range(20):
        f_num = 77 + offset
        if f_num == 81:
            add("Act5", "finale", code=1.00, vf=0.75, ws=0.75, wstyle="wave-shear", gl=0.88, jolt=True, note="twitch jolt F081")
        elif f_num == 85:
            add("Act5", "finale", code=1.00, vf=0.75, ws=0.82, wstyle="pixel-stretch", gl=0.90, jolt=True, note="twitch jolt F085")
        elif f_num == 92:
            add("Act5", "finale", code=1.00, vf=0.75, ws=0.88, wstyle="combo", gl=0.92, jolt=True, note="final snap jolt F092")
        elif f_num >= 94:
            add("Act5", "finale", code=1.00, vf=0.75, ws=0.0, gl=0.68, note="final hard lock")
        else:
            add("Act5", "finale", code=1.00, vf=0.75, ws=0.0, gl=0.70 + (offset % 3) * 0.05, note="finale kinetic sustain")

    assert len(specs) == 96, f"Expected 96 canonical specs, got {len(specs)}"
    return specs


def build_seizure_timeline(num_frames: int = 96, base_seed: int = 42) -> list[FrameSpec]:
    """Return a deterministic N-frame seizure-pulse timeline (exact 96-frame master or resampled N)."""
    canon = _build_canonical_96_specs(base_seed=base_seed)
    n = max(8, int(num_frames))
    if n == 96:
        return canon

    # Resample proportionally across the 96-frame choreography while preserving endpoints & jolt beats
    indices = np.linspace(0, 95, n)
    out: list[FrameSpec] = []
    for i, pos in enumerate(indices):
        src = canon[int(round(float(pos)))]
        out.append(
            FrameSpec(
                index=i + 1,
                act=src.act,
                stage=src.stage,
                bridge_level=src.bridge_level,
                edge_glitch=src.edge_glitch,
                edge_chroma=src.edge_chroma,
                code_level=src.code_level,
                void_fill=src.void_fill,
                warp_strength=src.warp_strength,
                warp_style=src.warp_style,
                glitch_strength=src.glitch_strength,
                is_jolt=src.is_jolt,
                invert_strobe=src.invert_strobe,
                seed=base_seed + (i + 1) * 13,
                note=src.note,
            )
        )
    return out


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int) -> tuple[Path, str]:
    """Write BGR frames to MP4 via OpenCV VideoWriter (tries H.264 avc1 first, then mp4v)."""
    h, w = frames[0].shape[:2]
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        if writer.isOpened():
            for fr in frames:
                writer.write(fr)
            writer.release()
            # Verify readable
            cap = cv2.VideoCapture(str(out_path))
            ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= len(frames)
            cap.release()
            if ok:
                return out_path, codec
    raise RuntimeError(f"Failed to encode MP4 video at {out_path}")


def _build_contact_sheet_24(
    frames: list[np.ndarray],
    specs: list[FrameSpec],
    tile_w: int = 420,
) -> np.ndarray:
    """Build a crisp 4x6 (24-frame) labeled contact sheet prioritizing every major jolt & act transition."""
    n = len(frames)
    if n >= 96:
        # Hand-picked 24 key storytelling + jolt frames across the 96-frame arc (1-based indices)
        picks_1b = [
            1, 6, 11, 15, 19, 20,
            24, 28, 30, 35, 40, 43,
            48, 51, 52, 53, 58, 61,
            64, 68, 74, 75, 85, 96,
        ]
        chosen = [min(n - 1, p - 1) for p in picks_1b]
    else:
        chosen = [int(round(x)) for x in np.linspace(0, n - 1, min(24, n))]
        while len(chosen) < 24:
            chosen.append(n - 1)

    h0, w0 = frames[0].shape[:2]
    tw = min(tile_w, w0)
    th = max(60, int(round(h0 * (tw / float(w0)))))
    bar_h = 22

    tiles: list[np.ndarray] = []
    for idx in chosen:
        sp = specs[idx]
        thumb = cv2.resize(frames[idx], (tw, th), interpolation=cv2.INTER_AREA)
        bar = np.zeros((bar_h, tw, 3), dtype=np.uint8)
        bar[:] = (46, 18, 28) if sp.is_jolt else (18, 18, 24)
        tag = "JOLT " if sp.is_jolt else ""
        label = f"F{sp.index:03d} {tag}{sp.stage}"
        if sp.stage == "bridge":
            label += f" t={sp.bridge_level:.2f}"
        elif sp.stage == "pixel-ascii":
            label += f" c={sp.code_level:.2f}"
            if sp.warp_strength > 0.2:
                label += f" w={sp.warp_strength:.2f}"
        elif sp.stage == "finale" and sp.warp_strength > 0.2:
            label += f" w={sp.warp_strength:.2f}"
        if sp.invert_strobe:
            label += " INV"
        cv2.putText(
            bar,
            label[:44],
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (120, 255, 255) if sp.is_jolt else (235, 235, 240),
            1,
            cv2.LINE_AA,
        )
        tiles.append(np.vstack([bar, thumb]))

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(6)]
    return np.vstack(rows)


def _write_gif(
    frames: list[np.ndarray],
    out_path: Path,
    fps: int,
    max_width: int = 640,
    colors: int = 96,
) -> Path:
    """Write crisp nearest-neighbor adaptive-palette animated GIF from BGR frames."""
    h0, w0 = frames[0].shape[:2]
    tw = min(max_width, w0)
    th = max(60, int(round(h0 * (tw / float(w0)))))
    dur_ms = max(20, int(round(1000.0 / max(1, fps))))

    pil_frames = []
    for bgr in frames:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        if tw < w0:
            im = im.resize((tw, th), Image.Resampling.NEAREST)
        pil_frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors))

    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def render_full_sequence(
    bgr: np.ndarray,
    output_dir: str | Path,
    name: str = "sequence",
    num_frames: int = 96,
    preset: str = "shadow",
    ai_code_preset: str = "transformer",
    finale_layout: str = "auto",
    warp_style_override: str = "auto",
    code_color: str = "mono",
    ascii_cell: int = 9,
    void_fill: float = 0.75,
    base_seed: int = 42,
    fps_list: tuple[int, ...] = (6, 12),
    export_gif: bool = True,
    gif_width: int = 640,
    export_pngs: bool = True,
    bg_hex: str = DEFAULT_BG_HEX,
    fg_hex: str = DEFAULT_FG_HEX,
    verbose: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    """Render a full multi-frame seizure-pulse sequence into PNGs, MP4s, optional GIFs, manifest & sheet."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    frames_dir = out_root / "frames"
    if export_pngs:
        frames_dir.mkdir(parents=True, exist_ok=True)

    specs = build_seizure_timeline(num_frames=num_frames, base_seed=base_seed)
    density_res = build_density_map(bgr, preset=preset)

    rendered_frames: list[np.ndarray] = []

    for sp in specs:
        wstyle = sp.warp_style if warp_style_override == "auto" else warp_style_override
        if sp.stage == "original":
            frame = bgr.copy()
        elif sp.stage == "color-glitch":
            frame = apply_color_edge_glitch(
                bgr=bgr,
                edge_lock=density_res.edge_lock,
                fg_mask=density_res.fg_mask,
                strength=sp.edge_glitch,
                seed=sp.seed,
            )
        elif sp.stage == "bridge":
            frame = render_color_to_bsod_bridge(
                bgr=bgr,
                preset=preset,
                dither="atkinson",
                transition=sp.bridge_level,
                edge_glitch=sp.edge_glitch,
                edge_chroma=sp.edge_chroma,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                seed=sp.seed,
            )
            if sp.warp_strength > 0.0:
                frame = warp_bsod_geometry(
                    frame,
                    strength=sp.warp_strength,
                    style=wstyle,
                    bg_hex=bg_hex,
                    seed=sp.seed,
                )
        elif sp.stage == "bsod":
            frame = render_color_to_bsod_bridge(
                bgr=bgr,
                preset=preset,
                dither="atkinson",
                transition=1.0,
                edge_glitch=sp.edge_glitch,
                edge_chroma=sp.edge_chroma,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                seed=sp.seed,
            )
        elif sp.stage == "pixel-ascii":
            stage1 = render_color_to_bsod_bridge(
                bgr=bgr,
                preset=preset,
                dither="atkinson",
                transition=1.0,
                edge_glitch=sp.edge_glitch,
                edge_chroma=sp.edge_chroma,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                seed=sp.seed,
            )
            frame, _ = pixel_bsod_to_code_ascii(
                stage1_bgr=stage1,
                code_level=sp.code_level,
                cell_size=ascii_cell,
                bg_hex=bg_hex,
                glitch_strength=sp.glitch_strength,
                void_fill=sp.void_fill if sp.void_fill > 0 else void_fill,
                warp_strength=sp.warp_strength,
                warp_style=wstyle,
                seed=sp.seed,
            )
        elif sp.stage == "finale":
            stage1 = render_color_to_bsod_bridge(
                bgr=bgr,
                preset=preset,
                dither="atkinson",
                transition=1.0,
                edge_glitch=sp.edge_glitch,
                edge_chroma=sp.edge_chroma,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                seed=sp.seed,
            )
            base_coded, _ = pixel_bsod_to_code_ascii(
                stage1_bgr=stage1,
                code_level=1.0,
                cell_size=ascii_cell,
                bg_hex=bg_hex,
                glitch_strength=0.65,
                void_fill=sp.void_fill if sp.void_fill > 0 else void_fill,
                warp_strength=0.0,
                seed=sp.seed,
            )
            frame = render_bsod_code_finale(
                ghost_bgr=base_coded,
                preset=ai_code_preset,
                layout=finale_layout,
                code_color=code_color,
                ghost_strength=0.90,
                glitch_strength=sp.glitch_strength,
                edge_chroma=sp.edge_chroma,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                seed=sp.seed,
            )
            if sp.warp_strength > 0.0:
                frame = warp_ascii_chromatic_finish(
                    frame,
                    strength=sp.warp_strength,
                    style=wstyle,
                    bg_hex=bg_hex,
                    seed=sp.seed,
                )
        else:
            raise ValueError(f"Unknown sequence stage: {sp.stage}")

        if sp.invert_strobe:
            frame = cv2.bitwise_not(frame)

        if export_pngs:
            frame_path = frames_dir / f"frame_{sp.index:04d}.png"
            if not cv2.imwrite(str(frame_path), frame):
                raise RuntimeError(f"Failed to save frame: {frame_path}")
        rendered_frames.append(frame)

        if progress_cb is not None:
            progress_cb(sp.index, len(specs), f"{sp.act} | {sp.stage} ({sp.note})")
        if verbose and (sp.index == 1 or sp.index % 16 == 0 or sp.index == len(specs)):
            print(f"[{sp.index:03d}/{len(specs):03d}] {sp.act} | {sp.stage} ({sp.note})")

    mp4_outputs: list[dict[str, object]] = []
    gif_outputs: list[dict[str, object]] = []
    for fps in fps_list:
        mp4_path = out_root / f"{name}_{fps}fps.mp4"
        saved_mp4, codec = _write_mp4(rendered_frames, mp4_path, fps=fps)
        mp4_outputs.append(
            {"path": str(saved_mp4), "fps": fps, "codec": codec, "duration_sec": round(len(specs) / fps, 2)}
        )
        if export_gif:
            gif_path = out_root / f"{name}_{fps}fps.gif"
            saved_gif = _write_gif(rendered_frames, gif_path, fps=fps, max_width=gif_width)
            gif_outputs.append(
                {"path": str(saved_gif), "fps": fps, "duration_sec": round(len(specs) / fps, 2)}
            )

    contact_sheet = _build_contact_sheet_24(rendered_frames, specs)
    contact_path = out_root / f"{name}_contact_sheet_24.png"
    if not cv2.imwrite(str(contact_path), contact_sheet):
        raise RuntimeError(f"Failed to save contact sheet: {contact_path}")

    manifest = {
        "name": name,
        "num_frames": len(specs),
        "resolution": [int(bgr.shape[1]), int(bgr.shape[0])],
        "preset": preset,
        "ai_code_preset": ai_code_preset,
        "finale_layout": finale_layout,
        "warp_style_override": warp_style_override,
        "code_color": code_color,
        "ascii_cell": ascii_cell,
        "void_fill": void_fill,
        "base_seed": base_seed,
        "frames_dir": str(frames_dir) if export_pngs else None,
        "contact_sheet": str(contact_path),
        "mp4_files": mp4_outputs,
        "gif_files": gif_outputs,
        "timeline": [asdict(sp) for sp in specs],
    }
    manifest_path = out_root / "timeline.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return manifest
