#!/usr/bin/env python3
"""CLI runner for 1-Bit Corrupted BSOD, Edge-Glitch & ASCII-Edge Image Processing VFX."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from src.ascii_edges import render_ascii_edge_mask, render_code_ascii_mask
from src.bsod_bridge import render_color_to_bsod_bridge
from src.bsod_overlay import composite_text, load_custom_lines, render_bsod_text_mask
from src.dither import apply_dither
from src.edge_glitch import apply_color_edge_glitch, glitch_edge_maps
from src.extractors import build_density_map
from src.pixel_ascii import pixel_bsod_to_code_ascii
from src.render import DEFAULT_BG_HEX, DEFAULT_FG_HEX, render_bsod_duotone
from src.sequence_render import render_full_sequence
from src.vscode_finale import render_bsod_code_finale


def process_image(
    bgr: np.ndarray,
    mode: str = "bsod",
    preset: str = "structure",
    dither: str = "atkinson",
    text_mode: str = "screen",
    pixel_scale: int = 1,
    detail_boost: float = 1.0,
    threshold_bias: float = 0.0,
    edge_lock_threshold: float = 0.48,
    edge_glitch: float = 0.65,
    edge_chroma: float = 0.0,
    ascii_cell: int = 9,
    ascii_charset: str = "directional",
    ascii_include_fill: bool = True,
    code_level: float = 0.75,
    void_fill: float = 0.65,
    warp_strength: float = 0.0,
    warp_style: str = "combo",
    from_rendered: bool = False,
    bridge_level: float = 0.30,
    ai_code_preset: str = "genesis",
    finale_layout: str = "auto",
    code_file: str | None = None,
    code_color: str = "mono",
    finale_composite: str = "screen",
    ide_theme: str = "bsod-mono",
    ide_chrome: str = "minimal",
    ghost_strength: float = 0.90,
    glitch_strength: float = 0.60,
    text_opacity: float = 0.72,
    font_size: int | None = None,
    custom_lines: list[str] | None = None,
    seed: int = 42,
    bg_hex: str = DEFAULT_BG_HEX,
    fg_hex: str = DEFAULT_FG_HEX,
    chromatic_shift: int = 1,
    glow: float = 0.0,
    return_ascii_text: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[str]]:
    """Run BSOD, Color-Glitch, Bridge, ASCII-Edge, Hybrid, Code-ASCII, Pixel-ASCII, or BSOD Code Finale."""
    valid_modes = (
        "bsod",
        "color-glitch",
        "color-bsod-bridge",
        "ascii-edge",
        "bsod-ascii",
        "code-ascii",
        "bsod-pixel-ascii",
        "bsod-code-finale",
        "vscode-finale",
    )
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode: {mode}")

    if mode == "color-bsod-bridge":
        out = render_color_to_bsod_bridge(
            bgr=bgr,
            preset=preset,
            dither=dither,
            transition=bridge_level,
            pixel_scale=pixel_scale,
            detail_boost=detail_boost,
            threshold_bias=threshold_bias,
            edge_lock_threshold=edge_lock_threshold,
            edge_glitch=edge_glitch,
            edge_chroma=edge_chroma if edge_chroma > 0 else 0.85,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            chromatic_shift=chromatic_shift,
            glow=glow,
            seed=seed,
        )
        return (out, []) if return_ascii_text else out

    if mode in ("bsod-code-finale", "vscode-finale"):
        h, w = bgr.shape[:2]
        if from_rendered:
            ghost_bgr = bgr
        elif ghost_strength > 0.0:
            ghost_bgr = process_image(
                bgr,
                mode="bsod-pixel-ascii",
                preset=preset,
                dither=dither,
                pixel_scale=pixel_scale,
                detail_boost=detail_boost,
                threshold_bias=threshold_bias,
                edge_lock_threshold=edge_lock_threshold,
                edge_glitch=edge_glitch,
                edge_chroma=edge_chroma if edge_chroma > 0 else 0.85,
                ascii_cell=ascii_cell,
                code_level=1.0,
                void_fill=void_fill,
                glitch_strength=glitch_strength,
                seed=seed,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                chromatic_shift=chromatic_shift,
                glow=glow,
            )
        else:
            ghost_bgr = None

        resolved_color = "syntax" if (code_color == "syntax" or ide_theme in ("syntax", "bsod-syntax")) else "mono"
        out = render_bsod_code_finale(
            ghost_bgr=ghost_bgr,
            height=h,
            width=w,
            preset=ai_code_preset,
            code_file=code_file,
            layout=finale_layout,
            code_color=resolved_color,
            composite_mode=finale_composite,
            ghost_strength=ghost_strength,
            glitch_strength=glitch_strength,
            edge_chroma=edge_chroma if edge_chroma > 0 else 0.80,
            font_size=font_size,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            chromatic_shift=chromatic_shift,
            seed=seed,
        )
        return (out, []) if return_ascii_text else out

    if mode == "bsod-pixel-ascii":
        if from_rendered:
            stage1_bgr = bgr
        else:
            stage1_bgr = process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither=dither,
                text_mode="none",
                pixel_scale=pixel_scale,
                detail_boost=detail_boost,
                threshold_bias=threshold_bias,
                edge_lock_threshold=edge_lock_threshold,
                edge_glitch=edge_glitch,
                edge_chroma=edge_chroma if edge_chroma > 0 else 0.85,
                seed=seed,
                bg_hex=bg_hex,
                fg_hex=fg_hex,
                chromatic_shift=chromatic_shift,
                glow=glow,
            )
        out, text_rows = pixel_bsod_to_code_ascii(
            stage1_bgr=stage1_bgr,
            code_level=code_level,
            cell_size=ascii_cell,
            bg_hex=bg_hex,
            glitch_strength=glitch_strength,
            void_fill=void_fill,
            warp_strength=warp_strength,
            warp_style=warp_style,
            seed=seed,
        )
        return (out, text_rows) if return_ascii_text else out

    density_res = build_density_map(
        bgr,
        preset=preset,
        detail_boost=detail_boost,
        threshold_bias=threshold_bias,
    )

    if mode == "color-glitch":
        out = apply_color_edge_glitch(
            bgr=bgr,
            edge_lock=density_res.edge_lock,
            fg_mask=density_res.fg_mask,
            strength=edge_glitch if edge_glitch > 0 else 0.75,
            seed=seed,
        )
        return (out, []) if return_ascii_text else out

    density = density_res.density
    edge_lock = density_res.edge_lock
    if edge_glitch > 0.0:
        density, edge_lock = glitch_edge_maps(
            density=density,
            edge_lock=edge_lock,
            strength=edge_glitch,
            seed=seed + 31,
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if mode == "ascii-edge":
        ascii_mask, ascii_edge_mask, text_rows = render_ascii_edge_mask(
            density=density,
            edge_lock=edge_lock,
            gray=gray,
            cell_size=ascii_cell,
            charset=ascii_charset,
            edge_glitch=edge_glitch,
            include_fill=ascii_include_fill,
            seed=seed,
        )
        out = render_bsod_duotone(
            ascii_mask,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            chromatic_shift=chromatic_shift,
            glow=glow,
            edge_chroma=edge_chroma,
            edge_mask=ascii_edge_mask,
        )
        return (out, text_rows) if return_ascii_text else out

    if mode == "bsod-ascii":
        # Hybrid: 1-bit dithered clouds/foliage (NO BSOD text) + ASCII-rendered glitched edges + chroma
        # Attenuate solid lines in the dither layer so the ASCII glyphs stand out crisply along edges
        k_clear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edge_zone = cv2.dilate((edge_lock > 0.34).astype(np.float32), k_clear)
        soft_density = density * (1.0 - 0.72 * edge_zone)
        dither_bg = apply_dither(
            soft_density,
            edge_lock=None,
            method=dither,
            pixel_scale=pixel_scale,
        )
        ascii_mask, ascii_edge_mask, text_rows = render_ascii_edge_mask(
            density=density,
            edge_lock=edge_lock,
            gray=gray,
            cell_size=ascii_cell,
            charset=ascii_charset,
            edge_glitch=edge_glitch,
            include_fill=False,
            seed=seed,
        )
        # Keep cloud/foliage dither slightly softer (0.78) so 100% white ASCII edges pop in front
        combined = np.maximum(dither_bg * 0.78, ascii_mask)
        out = render_bsod_duotone(
            combined,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            chromatic_shift=chromatic_shift,
            glow=glow,
            edge_chroma=edge_chroma,
            edge_mask=ascii_edge_mask,
        )
        return (out, text_rows) if return_ascii_text else out

    if mode == "code-ascii":
        # Progressive alphanumeric / hex / code-ification frame (designed as next frames after bsod-ascii)
        code_mask, code_edge_mask, text_rows = render_code_ascii_mask(
            density=density,
            edge_lock=edge_lock,
            gray=gray,
            cell_size=ascii_cell,
            code_level=code_level,
            edge_glitch=edge_glitch,
            seed=seed,
        )
        # Smoothly dissolve 1-bit dithered clouds into code as code_level rises 0.0 -> 0.65
        dither_weight = max(0.0, 0.70 * (1.0 - float(np.clip(code_level, 0.0, 1.0)) / 0.65))
        if dither_weight > 0.02:
            k_clear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            edge_zone = cv2.dilate((edge_lock > 0.34).astype(np.float32), k_clear)
            soft_density = density * (1.0 - 0.78 * edge_zone)
            dither_bg = apply_dither(soft_density, edge_lock=None, method=dither, pixel_scale=pixel_scale)
            combined = np.maximum(dither_bg * dither_weight, code_mask)
        else:
            combined = code_mask

        out = render_bsod_duotone(
            combined,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            chromatic_shift=chromatic_shift,
            glow=glow,
            edge_chroma=edge_chroma,
            edge_mask=code_edge_mask,
        )
        return (out, text_rows) if return_ascii_text else out

    # Default 'bsod' mode
    fg_bits = apply_dither(
        density,
        edge_lock=edge_lock,
        method=dither,
        pixel_scale=pixel_scale,
        edge_lock_threshold=edge_lock_threshold,
    )

    h, w = bgr.shape[:2]
    if text_mode == "none":
        final_mask = fg_bits
    else:
        text_bits = render_bsod_text_mask(
            height=h,
            width=w,
            lines=custom_lines,
            font_size=font_size,
            glitch_strength=glitch_strength,
            seed=seed,
        )
        final_mask = composite_text(
            fg_bits=fg_bits,
            text_bits=text_bits,
            fg_mask=density_res.fg_mask,
            mode=text_mode,
            text_opacity=text_opacity,
        )

    out = render_bsod_duotone(
        final_mask,
        bg_hex=bg_hex,
        fg_hex=fg_hex,
        chromatic_shift=chromatic_shift,
        glow=glow,
        edge_chroma=edge_chroma,
        edge_mask=edge_lock,
    )
    return (out, []) if return_ascii_text else out


def _label_tile(img: np.ndarray, label: str) -> np.ndarray:
    tile = img.copy()
    h, w = tile.shape[:2]
    bar_h = max(24, min(36, h // 12))
    bar = np.zeros((bar_h, w, 3), dtype=np.uint8)
    bar[:] = (18, 18, 22)
    font_scale = max(0.45, min(0.75, w / 900.0))
    cv2.putText(
        bar,
        label,
        (10, int(bar_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, tile])


def build_compare_grid(
    bgr: np.ndarray,
    seed: int = 42,
    pixel_scale: int = 1,
    edge_glitch: float = 0.65,
    custom_lines: list[str] | None = None,
) -> np.ndarray:
    """Generate a 2x3 labeled comparison sheet covering presets and text modes."""
    variants = [
        ("1. Original", bgr),
        (
            f"2. bsod structure + edge-glitch={edge_glitch:.2f}",
            process_image(
                bgr,
                mode="bsod",
                preset="structure",
                dither="atkinson",
                text_mode="screen",
                pixel_scale=pixel_scale,
                edge_glitch=edge_glitch,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "3. bsod structure + xor + edge-chroma",
            process_image(
                bgr,
                mode="bsod",
                preset="structure",
                dither="atkinson",
                text_mode="xor",
                pixel_scale=pixel_scale,
                edge_glitch=edge_glitch,
                edge_chroma=0.75,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "4. bsod shadow + no text + edge-chroma",
            process_image(
                bgr,
                mode="bsod",
                preset="shadow",
                dither="atkinson",
                text_mode="none",
                pixel_scale=pixel_scale,
                edge_glitch=edge_glitch,
                edge_chroma=0.85,
                seed=seed,
            ),
        ),
        (
            "5. bsod-ascii (1-bit Fill + ASCII Edges + Chroma)",
            process_image(
                bgr,
                mode="bsod-ascii",
                preset="shadow",
                dither="atkinson",
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                seed=seed,
            ),
        ),
        (
            "6. ascii-edge (Pure ASCII + Chroma Glitch)",
            process_image(
                bgr,
                mode="ascii-edge",
                preset="shadow",
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                seed=seed,
            ),
        ),
    ]
    tiles = [_label_tile(img, title) for title, img in variants]
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_glitch_compare_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    seed: int = 42,
    custom_lines: list[str] | None = None,
) -> np.ndarray:
    """Compare v1 clean edges vs v2 edge-glitched BSOD vs color-glitch side-by-side."""
    variants = [
        (
            "1. v1 Clean Edges (edge_glitch=0.0)",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="screen",
                edge_glitch=0.0,
                edge_chroma=0.0,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "2. v2 BSOD + Edge Glitch (0.65, Pure B/W)",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="screen",
                edge_glitch=0.65,
                edge_chroma=0.0,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "3. v2 BSOD + Heavy Edge Glitch (0.95, Pure B/W)",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="screen",
                edge_glitch=0.95,
                edge_chroma=0.0,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "4. v2 BSOD + Edge Glitch + RGB Chroma Fringe",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="screen",
                edge_glitch=0.80,
                edge_chroma=0.80,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "5. v2 BSOD + Edge Glitch (No Text, Pure 1-bit)",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="none",
                edge_glitch=0.80,
                edge_chroma=0.0,
                custom_lines=custom_lines,
                seed=seed,
            ),
        ),
        (
            "6. v2 Color Edge Glitch (fabeuri Style)",
            process_image(
                bgr,
                mode="color-glitch",
                preset=preset,
                edge_glitch=0.85,
                seed=seed,
            ),
        ),
    ]
    tiles = [_label_tile(img, title) for title, img in variants]
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_ascii_compare_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    seed: int = 42,
) -> np.ndarray:
    """Compare no-text BSOD Chroma Edge Glitch vs 5 ASCII-edge glitch variants."""
    variants = [
        (
            "1. BSOD Chroma Edge Glitch (No BSOD Text)",
            process_image(
                bgr,
                mode="bsod",
                preset=preset,
                dither="atkinson",
                text_mode="none",
                edge_glitch=0.85,
                edge_chroma=0.85,
                seed=seed,
            ),
        ),
        (
            "2. bsod-ascii (1-bit Fill + Directional ASCII Edges)",
            process_image(
                bgr,
                mode="bsod-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                ascii_charset="directional",
                seed=seed,
            ),
        ),
        (
            "3. ascii-edge (Full Directional ASCII + Chroma)",
            process_image(
                bgr,
                mode="ascii-edge",
                preset=preset,
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                ascii_charset="directional",
                ascii_include_fill=True,
                seed=seed,
            ),
        ),
        (
            "4. ascii-edge (Edges Only on Pure BSOD Blue)",
            process_image(
                bgr,
                mode="ascii-edge",
                preset=preset,
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                ascii_charset="directional",
                ascii_include_fill=False,
                seed=seed,
            ),
        ),
        (
            "5. ascii-edge (Glitch Charset 01/#%@ + Cell 10)",
            process_image(
                bgr,
                mode="ascii-edge",
                preset=preset,
                edge_glitch=0.85,
                edge_chroma=0.90,
                ascii_cell=10,
                ascii_charset="glitch",
                ascii_include_fill=True,
                seed=seed,
            ),
        ),
        (
            "6. bsod-ascii (Fine Cell 7 + Glitch Charset)",
            process_image(
                bgr,
                mode="bsod-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.85,
                edge_chroma=0.85,
                ascii_cell=7,
                ascii_charset="glitch",
                seed=seed,
            ),
        ),
    ]
    tiles = [_label_tile(img, title) for title, img in variants]
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_code_sequence_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x2 video-frame progression from bsod-ascii hybrid into full alphanumeric code-ification."""
    variants = [
        (
            "Frame 1: bsod-ascii Hybrid (Baseline)",
            process_image(
                bgr,
                mode="bsod-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.80,
                edge_chroma=0.85,
                ascii_cell=9,
                ascii_charset="directional",
                seed=seed,
            ),
        ),
        (
            "Frame 2: code-ascii (code_level=0.45, Transition)",
            process_image(
                bgr,
                mode="code-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.85,
                edge_chroma=0.85,
                ascii_cell=10,
                code_level=0.45,
                seed=seed + 1,
            ),
        ),
        (
            "Frame 3: code-ascii (code_level=0.75, Alphanumeric/Hex)",
            process_image(
                bgr,
                mode="code-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.90,
                edge_chroma=0.90,
                ascii_cell=10,
                code_level=0.75,
                seed=seed + 2,
            ),
        ),
        (
            "Frame 4: code-ascii (code_level=1.00, Full Code Collapse)",
            process_image(
                bgr,
                mode="code-ascii",
                preset=preset,
                dither="atkinson",
                edge_glitch=0.95,
                edge_chroma=0.95,
                ascii_cell=10,
                code_level=1.00,
                seed=seed + 3,
            ),
        ),
    ]
    tiles = [_label_tile(img, title) for title, img in variants]
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])


def build_pixel_ascii_sequence_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    from_rendered: bool = False,
    cell_size: int = 9,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x3 seamless video progression driven directly from BSOD Chroma Edge pixels."""
    if from_rendered:
        stage1 = bgr
    else:
        stage1 = process_image(
            bgr,
            mode="bsod",
            preset=preset,
            dither="atkinson",
            text_mode="none",
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=seed,
        )

    stages = [
        ("Frame 0: BSOD Chroma Edge (Source Pixels)", 0.00, seed),
        ("Frame 1: Pixel-ASCII Infect (code_level=0.28)", 0.28, seed + 1),
        ("Frame 2: Pixel-ASCII Hybrid (code_level=0.52)", 0.52, seed + 2),
        ("Frame 3: Pixel-Code Alnum/Hex (code_level=0.72)", 0.72, seed + 3),
        ("Frame 4: Full Pixel-Code Mosaic (code_level=0.88)", 0.88, seed + 4),
        ("Frame 5: Code Collapse + Bleed (code_level=1.00)", 1.00, seed + 5),
    ]
    tiles = []
    for title, lvl, s_val in stages:
        if lvl == 0.0:
            img = stage1
        else:
            img, _ = pixel_bsod_to_code_ascii(
                stage1_bgr=stage1,
                code_level=lvl,
                cell_size=cell_size,
                glitch_strength=0.65,
                seed=s_val,
            )
        tiles.append(_label_tile(img, title))
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_bridge_compare_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    edge_glitch: float = 0.80,
    edge_chroma: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x3 gentle reality-preserving bridge sheet from Color Edge Glitch (0.0) to BSOD (1.0)."""
    stages = [
        ("1. Color Edge Glitch (bridge=0.00)", 0.00),
        ("2. Subtle Cracks (bridge=0.15, ~96% Reality)", 0.15),
        ("3. Gentle Infect (bridge=0.30, ~88% Reality)", 0.30),
        ("4. Balanced Clash (bridge=0.50)", 0.50),
        ("5. Heavy BSOD Spread (bridge=0.72)", 0.72),
        ("6. BSOD Chroma Edge No-Text (bridge=1.00)", 1.00),
    ]
    tiles = []
    for title, t_val in stages:
        img = render_color_to_bsod_bridge(
            bgr=bgr,
            preset=preset,
            dither="atkinson",
            transition=t_val,
            edge_glitch=edge_glitch,
            edge_chroma=edge_chroma,
            seed=seed,
        )
        tiles.append(_label_tile(img, title))
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_warp_sequence_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    from_rendered: bool = False,
    cell_size: int = 9,
    warp_style: str = "combo",
    void_fill: float = 0.65,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x3 motion-beat sheet inserting 2 dramatic form-distortion spikes inside BSOD->Code."""
    if from_rendered:
        stage1 = bgr
    else:
        stage1 = process_image(
            bgr,
            mode="bsod",
            preset=preset,
            dither="atkinson",
            text_mode="none",
            edge_glitch=0.80,
            edge_chroma=0.85,
            seed=seed,
        )

    beats = [
        ("Beat 1: BSOD Chroma Base (Stable)", 0.00, 0.00, seed),
        ("Beat 2: ASCII Infect (code=0.32, warp=0.00)", 0.32, 0.00, seed + 1),
        (f"Beat 3: DISTORTION SPIKE 1 (code=0.48, warp=0.82 {warp_style})", 0.48, 0.82, seed + 2),
        ("Beat 4: Code Mosaic Re-Lock (code=0.72, warp=0.10)", 0.72, 0.10, seed + 3),
        (f"Beat 5: DISTORTION SPIKE 2 (code=0.88, warp=0.95 {warp_style})", 0.88, 0.95, seed + 4),
        ("Beat 6: Settled Full Code + Void (code=1.00, warp=0.00)", 1.00, 0.00, seed + 5),
    ]
    tiles = []
    for title, lvl, ws, s_val in beats:
        if lvl == 0.0 and ws == 0.0:
            img = stage1
        else:
            img, _ = pixel_bsod_to_code_ascii(
                stage1_bgr=stage1,
                code_level=lvl,
                cell_size=cell_size,
                glitch_strength=0.65,
                void_fill=void_fill,
                warp_strength=ws,
                warp_style=warp_style,
                seed=s_val,
            )
        tiles.append(_label_tile(img, title))
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_warp_styles_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    from_rendered: bool = False,
    cell_size: int = 9,
    code_level: float = 0.55,
    warp_strength: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x2 showcase comparing all 4 distortion archetypes side-by-side."""
    if from_rendered:
        stage1 = bgr
    else:
        stage1 = process_image(
            bgr,
            mode="bsod",
            preset=preset,
            dither="atkinson",
            text_mode="none",
            edge_glitch=0.80,
            edge_chroma=0.85,
            seed=seed,
        )

    variants = [
        ("A. wave-shear (CRT Sync-Loss Wave Buckling)", "wave-shear", seed + 1),
        ("B. pixel-stretch (Datamosh / Pixel-Sort Smear)", "pixel-stretch", seed + 2),
        ("C. vortex-buckle (Swirl / Pinch + Macro Blocks)", "vortex-buckle", seed + 3),
        ("D. slit-shatter (Slit-Scan Staircase + Coil Flip)", "slit-shatter", seed + 4),
    ]
    tiles = []
    for title, w_style, s_val in variants:
        img, _ = pixel_bsod_to_code_ascii(
            stage1_bgr=stage1,
            code_level=code_level,
            cell_size=cell_size,
            glitch_strength=0.65,
            warp_strength=warp_strength,
            warp_style=w_style,
            seed=s_val,
        )
        tiles.append(_label_tile(img, title))
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])


def build_exhibition_5_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    from_rendered: bool = False,
    void_fill: float = 0.65,
    code_color: str = "mono",
    glitch_strength: float = 0.65,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x3 exhibition showcase: Inherited Base (code_level=1.00 + void_fill) + 5 distinct AI finales."""
    if from_rendered:
        base_code = bgr
    else:
        base_code = process_image(
            bgr,
            mode="bsod-pixel-ascii",
            preset=preset,
            edge_glitch=0.80,
            edge_chroma=0.85,
            ascii_cell=9 if bgr.shape[0] >= 500 else 7,
            code_level=1.0,
            void_fill=void_fill,
            glitch_strength=0.65,
            seed=seed,
        )

    pieces = [
        ("0. Inherited Base (code_level=1.00 + void_fill)", None, None),
        ("1. Genesis 1943-57 [stream-tear]", "genesis", "stream-tear"),
        ("2. Backprop 1986 [edge-cascade]", "backprop", "edge-cascade"),
        ("3. CNN-ResNet 1998-2015 [block-patch]", "cnn_resnet", "block-patch"),
        ("4. Transformer 2017 [diagonal-matrix]", "transformer", "diagonal-matrix"),
        ("5. Diffusion DDPM 2020 [radial-dissolve]", "diffusion", "radial-dissolve"),
    ]
    tiles = []
    for idx, (title, ai_p, lay) in enumerate(pieces):
        if ai_p is None:
            img = base_code
        else:
            img = render_bsod_code_finale(
                ghost_bgr=base_code,
                preset=ai_p,
                layout=lay or "auto",
                code_color=code_color,
                ghost_strength=0.90,
                glitch_strength=glitch_strength,
                edge_chroma=0.82,
                seed=seed + idx * 7,
            )
        tiles.append(_label_tile(img, title))
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])


def build_finale_compare_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    from_rendered: bool = False,
    ai_code_preset: str = "genesis",
    ghost_strength: float = 0.90,
    glitch_strength: float = 0.65,
    seed: int = 42,
) -> np.ndarray:
    """Build a 2x2 comparison sheet across 4 inherited direct-overlay layouts."""
    if from_rendered:
        base_bgr = bgr
    else:
        base_bgr = process_image(
            bgr,
            mode="bsod-pixel-ascii",
            preset=preset,
            edge_glitch=0.80,
            edge_chroma=0.85,
            ascii_cell=9 if bgr.shape[0] >= 500 else 7,
            code_level=1.0,
            void_fill=0.65,
            glitch_strength=0.65,
            seed=seed,
        )

    variants = [
        (
            "A. Genesis [stream-tear]",
            render_bsod_code_finale(
                ghost_bgr=base_bgr,
                preset="genesis",
                layout="stream-tear",
                code_color="mono",
                ghost_strength=ghost_strength,
                glitch_strength=glitch_strength,
                edge_chroma=0.80,
                seed=seed,
            ),
        ),
        (
            "B. Backprop [edge-cascade]",
            render_bsod_code_finale(
                ghost_bgr=base_bgr,
                preset="backprop",
                layout="edge-cascade",
                code_color="mono",
                ghost_strength=ghost_strength,
                glitch_strength=glitch_strength,
                edge_chroma=0.80,
                seed=seed + 1,
            ),
        ),
        (
            "C. ResNet [block-patch]",
            render_bsod_code_finale(
                ghost_bgr=base_bgr,
                preset="cnn_resnet",
                layout="block-patch",
                code_color="mono",
                ghost_strength=ghost_strength,
                glitch_strength=glitch_strength,
                edge_chroma=0.80,
                seed=seed + 2,
            ),
        ),
        (
            "D. Transformer [diagonal-matrix]",
            render_bsod_code_finale(
                ghost_bgr=base_bgr,
                preset="transformer",
                layout="diagonal-matrix",
                code_color="mono",
                ghost_strength=ghost_strength,
                glitch_strength=glitch_strength,
                edge_chroma=0.82,
                seed=seed + 3,
            ),
        ),
    ]
    tiles = [_label_tile(img, title) for title, img in variants]
    return np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])


def build_master_storyboard_grid(
    bgr: np.ndarray,
    preset: str = "shadow",
    ai_code_preset: str = "genesis",
    finale_layout: str = "auto",
    code_color: str = "mono",
    finale_composite: str = "screen",
    ide_theme: str = "bsod-mono",
    ide_chrome: str = "minimal",
    void_fill: float = 0.65,
    ghost_strength: float = 0.90,
    glitch_strength: float = 0.65,
    seed: int = 42,
) -> np.ndarray:
    """Build the complete 3x3 master storyboard from Original Photo to Direct-Inherited AI Code Finale."""
    cell = 7 if bgr.shape[0] < 500 else 9
    f2_color = render_color_to_bsod_bridge(
        bgr, preset=preset, transition=0.0, edge_glitch=0.80, edge_chroma=0.85, seed=seed
    )
    f2b_bridge1 = render_color_to_bsod_bridge(
        bgr, preset=preset, transition=0.22, edge_glitch=0.80, edge_chroma=0.85, seed=seed
    )
    f2c_bridge2 = render_color_to_bsod_bridge(
        bgr, preset=preset, transition=0.52, edge_glitch=0.80, edge_chroma=0.85, seed=seed
    )
    f3_bsod = render_color_to_bsod_bridge(
        bgr, preset=preset, transition=1.0, edge_glitch=0.80, edge_chroma=0.85, seed=seed
    )
    f4_pix30, _ = pixel_bsod_to_code_ascii(
        f3_bsod, code_level=0.30, cell_size=cell, glitch_strength=0.65, void_fill=void_fill, seed=seed + 1
    )
    f5_pix88, _ = pixel_bsod_to_code_ascii(
        f3_bsod, code_level=0.88, cell_size=cell, glitch_strength=0.65, void_fill=void_fill, seed=seed + 2
    )
    f6_pix100, _ = pixel_bsod_to_code_ascii(
        f3_bsod, code_level=1.00, cell_size=cell, glitch_strength=0.65, void_fill=void_fill, seed=seed + 3
    )
    resolved_color = "syntax" if (code_color == "syntax" or ide_theme in ("syntax", "bsod-syntax")) else "mono"
    f7_finale = render_bsod_code_finale(
        ghost_bgr=f6_pix100,
        preset=ai_code_preset,
        layout=finale_layout,
        code_color=resolved_color,
        composite_mode=finale_composite,
        ghost_strength=ghost_strength,
        glitch_strength=glitch_strength,
        edge_chroma=0.82,
        seed=seed + 4,
    )

    frames = [
        ("1. Original Reality", bgr),
        ("2. Color Edge Glitch", f2_color),
        ("3. Gentle Bridge A (t=0.22)", f2b_bridge1),
        ("4. Mid Bridge B (t=0.52)", f2c_bridge2),
        ("5. BSOD Chroma Edge (No Text)", f3_bsod),
        ("6. Pixel-ASCII Infect (0.30)", f4_pix30),
        ("7. Pixel-Code Mosaic (0.88)", f5_pix88),
        ("8. Code Fill + Void (1.00)", f6_pix100),
        (f"9. Finale ({ai_code_preset} / {finale_layout})", f7_finale),
    ]
    tiles = [_label_tile(img, title) for title, img in frames]
    return np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="1-Bit Corrupted BSOD, Edge-Glitch, ASCII-Edge & AI VS Code Finale VFX"
    )
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output", required=True, help="Output PNG/JPG path")
    parser.add_argument(
        "--mode",
        choices=[
            "bsod",
            "color-glitch",
            "color-bsod-bridge",
            "ascii-edge",
            "bsod-ascii",
            "code-ascii",
            "bsod-pixel-ascii",
            "bsod-code-finale",
            "vscode-finale",
        ],
        default="bsod",
        help="Output style mode",
    )
    parser.add_argument(
        "--preset",
        choices=["structure", "shadow", "wireframe"],
        default="structure",
        help="Foreground density extraction preset",
    )
    parser.add_argument(
        "--dither",
        choices=["atkinson", "floyd", "bayer4", "bayer8", "threshold"],
        default="atkinson",
        help="1-bit dithering algorithm (bsod / bsod-ascii modes)",
    )
    parser.add_argument(
        "--text-mode",
        choices=["screen", "xor", "bg-only", "none"],
        default="screen",
        help="BSOD error text compositing mode (bsod mode)",
    )
    parser.add_argument("--pixel-scale", type=int, default=1, help="Coarse 1-bit pixel block scale (>=1)")
    parser.add_argument("--detail-boost", type=float, default=1.0, help="Density multiplier (default: 1.0)")
    parser.add_argument("--threshold-bias", type=float, default=0.0, help="Density offset in [-0.5, 0.5]")
    parser.add_argument("--edge-lock", type=float, default=0.48, help="Thin-line edge lock threshold")
    parser.add_argument(
        "--edge-glitch",
        type=float,
        default=0.65,
        help="Detected-edge glitch strength [0..1] (0 disables edge glitch)",
    )
    parser.add_argument(
        "--edge-chroma",
        type=float,
        default=0.0,
        help="Neon Cyan/Magenta/Green RGB fringe on glitched edges [0..1]",
    )
    parser.add_argument("--ascii-cell", type=int, default=9, help="ASCII glyph cell height in px (default: 9)")
    parser.add_argument(
        "--ascii-charset",
        choices=["directional", "density", "glitch"],
        default="directional",
        help="ASCII character mapping style",
    )
    parser.add_argument(
        "--ascii-edges-only",
        action="store_true",
        help="In ascii-edge mode, render strictly detected edges without cloud/foliage fill",
    )
    parser.add_argument(
        "--code-level",
        type=float,
        default=0.75,
        help="Code-ification progression [0..1] in code-ascii / bsod-pixel-ascii modes",
    )
    parser.add_argument(
        "--void-fill",
        type=float,
        default=0.65,
        help="Adaptive ambient code density [0..1] filling empty BSOD blue voids at high code_level",
    )
    parser.add_argument(
        "--warp-strength",
        type=float,
        default=0.0,
        help="Mid-transition 2D geometric distortion spike strength [0..1] in bsod-pixel-ascii mode (0 disables)",
    )
    parser.add_argument(
        "--warp-style",
        choices=["combo", "wave-shear", "pixel-stretch", "vortex-buckle", "slit-shatter"],
        default="combo",
        help="2D structural distortion archetype for bsod-pixel-ascii warp spikes",
    )
    parser.add_argument(
        "--bridge-level",
        type=float,
        default=0.30,
        help="Transition progression [0..1] in color-bsod-bridge mode (0=color-glitch, 1=bsod)",
    )
    parser.add_argument(
        "--ai-code-preset",
        choices=["genesis", "backprop", "cnn_resnet", "transformer", "diffusion", "lineage", "resnet"],
        default="genesis",
        help="Landmark AI/CV Python source code preset (5 exhibition pieces: genesis, backprop, cnn_resnet, transformer, diffusion)",
    )
    parser.add_argument(
        "--finale-layout",
        choices=["auto", "stream-tear", "edge-cascade", "block-patch", "diagonal-matrix", "radial-dissolve"],
        default="auto",
        help="Spatial processing structure for bsod-code-finale (auto selects each preset's signature layout)",
    )
    parser.add_argument(
        "--code-file",
        default=None,
        help="Optional custom Python source file (.py) for bsod-code-finale mode",
    )
    parser.add_argument(
        "--code-color",
        choices=["mono", "syntax"],
        default="mono",
        help="BSOD AI code text color mode (mono=pure 1-bit white+chroma, syntax=subtle per-era luminous tint)",
    )
    parser.add_argument(
        "--finale-composite",
        choices=["screen", "xor"],
        default="screen",
        help="1-bit compositing mode for bsod-code-finale",
    )
    parser.add_argument(
        "--ide-theme",
        choices=["bsod-mono", "bsod-syntax", "mono", "syntax"],
        default="bsod-mono",
        help="Deprecated alias for --code-color (kept for CLI backward compatibility)",
    )
    parser.add_argument(
        "--ide-chrome",
        choices=["minimal", "full"],
        default="minimal",
        help="Deprecated no-op flag (v8 finale directly inherits prior coded pixels with zero IDE UI)",
    )
    parser.add_argument(
        "--ghost-strength",
        type=float,
        default=0.90,
        help="Live inheritance preservation [0.20..1.00] of preceding code_level=1.0 frame (default: 0.90 = full live base)",
    )
    parser.add_argument(
        "--from-rendered",
        action="store_true",
        help="Treat --input as an already-rendered preceding frame (bsod-pixel-ascii / vscode-finale)",
    )
    parser.add_argument(
        "--save-ascii-txt",
        default=None,
        help="Optional path to also export plain-text ASCII art (.txt)",
    )
    parser.add_argument("--glitch-strength", type=float, default=0.55, help="Text/code glitch strength [0..1]")
    parser.add_argument("--text-opacity", type=float, default=0.72, help="BSOD text opacity [0..1]")
    parser.add_argument("--font-size", type=int, default=None, help="Monospace font size in px")
    parser.add_argument("--text-file", default=None, help="Optional UTF-8 file with custom BSOD text lines")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for glitch placement")
    parser.add_argument("--bg-hex", default=DEFAULT_BG_HEX, help="Background hex color (default: #0132D5)")
    parser.add_argument("--fg-hex", default=DEFAULT_FG_HEX, help="Foreground hex color (default: #FFFFFF)")
    parser.add_argument("--chromatic-shift", type=int, default=1, help="Subtle RGB fringe shift in px (0 to disable)")
    parser.add_argument("--glow", type=float, default=0.0, help="Optional bloom glow strength")
    parser.add_argument("--compare-grid", action="store_true", help="Save a 2x3 general preset comparison sheet")
    parser.add_argument("--compare-glitch", action="store_true", help="Save a 2x3 edge-glitch comparison sheet")
    parser.add_argument("--compare-ascii", action="store_true", help="Save a 2x3 ASCII-edge comparison sheet")
    parser.add_argument(
        "--compare-code-seq",
        action="store_true",
        help="Save a 2x2 video-frame progression sheet from bsod-ascii into full code-ascii",
    )
    parser.add_argument(
        "--compare-pixel-seq",
        action="store_true",
        help="Save a 2x3 seamless video progression driven directly from BSOD Chroma Edge pixels",
    )
    parser.add_argument(
        "--compare-warp-seq",
        action="store_true",
        help="Save a 2x3 motion-beat sheet inserting 2 dramatic form-distortion spikes inside BSOD->Code",
    )
    parser.add_argument(
        "--compare-warp-styles",
        action="store_true",
        help="Save a 2x2 showcase comparing all 4 distortion archetypes (wave-shear/pixel-stretch/vortex-buckle/slit-shatter)",
    )
    parser.add_argument(
        "--compare-bridge",
        action="store_true",
        help="Save a 2x2 bridge sheet from Color Edge Glitch (0.0) into BSOD Chroma Edge (1.0)",
    )
    parser.add_argument(
        "--compare-finale",
        action="store_true",
        help="Save a 2x2 comparison sheet across 4 direct-inherited AI code layouts",
    )
    parser.add_argument(
        "--compare-exhibition-5",
        action="store_true",
        help="Save a 2x3 exhibition showcase: Inherited Base (code_level=1.0+void_fill) + all 5 AI theories x 5 distinct layouts",
    )
    parser.add_argument(
        "--export-full-storyboard",
        action="store_true",
        help="Save the complete 3x3 master storyboard from Original Photo to Direct-Inherited AI Code Finale",
    )
    parser.add_argument(
        "--render-sequence",
        action="store_true",
        help="Render a full multi-frame seizure-pulse PNG sequence + MP4 previews + 24-frame contact sheet into --output dir",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=96,
        help="Total frames for --render-sequence (default: 96)",
    )
    parser.add_argument(
        "--seq-name",
        default="sequence",
        help="Base filename prefix for MP4 & contact sheet in --render-sequence",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bgr = cv2.imread(args.input)
    if bgr is None:
        raise FileNotFoundError(f"Could not read input image: {args.input}")

    if args.render_sequence:
        manifest = render_full_sequence(
            bgr=bgr,
            output_dir=args.output,
            name=args.seq_name,
            num_frames=args.num_frames,
            preset=args.preset,
            ai_code_preset=args.ai_code_preset,
            finale_layout=args.finale_layout,
            code_color=args.code_color,
            ascii_cell=args.ascii_cell,
            void_fill=args.void_fill,
            base_seed=args.seed,
            bg_hex=args.bg_hex,
            fg_hex=args.fg_hex,
            verbose=True,
        )
        print(f"Sequence complete: {manifest['num_frames']} frames -> {manifest['frames_dir']}")
        for m in manifest["mp4_files"]:  # type: ignore[union-attr]
            print(f"  MP4 ({m['fps']}fps, {m['duration_sec']}s, {m['codec']}): {m['path']}")
        print(f"  Contact sheet: {manifest['contact_sheet']}")
        return

    custom_lines = load_custom_lines(args.text_file)
    ascii_rows: list[str] = []

    if args.compare_warp_seq:
        result = build_warp_sequence_grid(
            bgr,
            preset=args.preset,
            from_rendered=args.from_rendered,
            cell_size=args.ascii_cell,
            warp_style=args.warp_style,
            void_fill=args.void_fill,
            seed=args.seed,
        )
    elif args.compare_warp_styles:
        result = build_warp_styles_grid(
            bgr,
            preset=args.preset,
            from_rendered=args.from_rendered,
            cell_size=args.ascii_cell,
            code_level=args.code_level if args.code_level != 0.75 else 0.55,
            warp_strength=args.warp_strength if args.warp_strength > 0 else 0.85,
            seed=args.seed,
        )
    elif args.compare_exhibition_5:
        result = build_exhibition_5_grid(
            bgr,
            preset=args.preset,
            from_rendered=args.from_rendered,
            void_fill=args.void_fill,
            code_color=args.code_color,
            glitch_strength=args.glitch_strength if args.glitch_strength != 0.55 else 0.65,
            seed=args.seed,
        )
    elif args.export_full_storyboard:
        result = build_master_storyboard_grid(
            bgr,
            preset=args.preset,
            ai_code_preset=args.ai_code_preset,
            finale_layout=args.finale_layout,
            code_color=args.code_color,
            finale_composite=args.finale_composite,
            ide_theme=args.ide_theme,
            void_fill=args.void_fill,
            ghost_strength=args.ghost_strength,
            glitch_strength=args.glitch_strength if args.glitch_strength != 0.55 else 0.65,
            seed=args.seed,
        )
    elif args.compare_finale:
        result = build_finale_compare_grid(
            bgr,
            preset=args.preset,
            from_rendered=args.from_rendered,
            ai_code_preset=args.ai_code_preset,
            ghost_strength=args.ghost_strength,
            glitch_strength=args.glitch_strength if args.glitch_strength != 0.55 else 0.65,
            seed=args.seed,
        )
    elif args.compare_bridge:
        result = build_bridge_compare_grid(
            bgr,
            preset=args.preset,
            edge_glitch=args.edge_glitch if args.edge_glitch > 0 else 0.80,
            edge_chroma=args.edge_chroma if args.edge_chroma > 0 else 0.85,
            seed=args.seed,
        )
    elif args.compare_pixel_seq:
        result = build_pixel_ascii_sequence_grid(
            bgr,
            preset=args.preset,
            from_rendered=args.from_rendered,
            cell_size=args.ascii_cell,
            seed=args.seed,
        )
    elif args.compare_code_seq:
        result = build_code_sequence_grid(bgr, preset=args.preset, seed=args.seed)
    elif args.compare_ascii:
        result = build_ascii_compare_grid(bgr, preset=args.preset, seed=args.seed)
    elif args.compare_glitch:
        result = build_glitch_compare_grid(
            bgr,
            preset=args.preset,
            seed=args.seed,
            custom_lines=custom_lines,
        )
    elif args.compare_grid:
        result = build_compare_grid(
            bgr,
            seed=args.seed,
            pixel_scale=args.pixel_scale,
            edge_glitch=args.edge_glitch,
            custom_lines=custom_lines,
        )
    else:
        want_txt = bool(args.save_ascii_txt)
        out = process_image(
            bgr,
            mode=args.mode,
            preset=args.preset,
            dither=args.dither,
            text_mode=args.text_mode,
            pixel_scale=args.pixel_scale,
            detail_boost=args.detail_boost,
            threshold_bias=args.threshold_bias,
            edge_lock_threshold=args.edge_lock,
            edge_glitch=args.edge_glitch,
            edge_chroma=args.edge_chroma,
            ascii_cell=args.ascii_cell,
            ascii_charset=args.ascii_charset,
            ascii_include_fill=not args.ascii_edges_only,
            code_level=args.code_level,
            void_fill=args.void_fill,
            warp_strength=args.warp_strength,
            warp_style=args.warp_style,
            from_rendered=args.from_rendered,
            bridge_level=args.bridge_level,
            ai_code_preset=args.ai_code_preset,
            finale_layout=args.finale_layout,
            code_file=args.code_file,
            code_color=args.code_color,
            finale_composite=args.finale_composite,
            ide_theme=args.ide_theme,
            ide_chrome=args.ide_chrome,
            ghost_strength=args.ghost_strength,
            glitch_strength=args.glitch_strength,
            text_opacity=args.text_opacity,
            font_size=args.font_size,
            custom_lines=custom_lines,
            seed=args.seed,
            bg_hex=args.bg_hex,
            fg_hex=args.fg_hex,
            chromatic_shift=args.chromatic_shift,
            glow=args.glow,
            return_ascii_text=want_txt,
        )
        if want_txt:
            result, ascii_rows = out  # type: ignore[misc]
        else:
            result = out  # type: ignore[assignment]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), result):
        raise RuntimeError(f"Failed to write output image: {out_path}")
    print(f"Saved: {out_path} ({result.shape[1]}x{result.shape[0]})")

    if args.save_ascii_txt and ascii_rows:
        txt_path = Path(args.save_ascii_txt)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text("\n".join(ascii_rows) + "\n", encoding="utf-8")
        print(f"Saved ASCII text: {txt_path} ({len(ascii_rows)} lines)")


if __name__ == "__main__":
    main()
