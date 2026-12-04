"""Non-linear Color-Edge-Glitch to 1-Bit BSOD Chroma Edge transition bridge (v7 reality-preserving)."""

from __future__ import annotations

import cv2
import numpy as np

from src.dither import apply_dither
from src.edge_glitch import (
    apply_color_edge_glitch,
    apply_restrained_macro_rgb,
    carve_semantic_early_code,
    glitch_edge_maps,
    inject_early_code_scatter,
)
from src.extractors import build_density_map
from src.render import DEFAULT_BG_HEX, DEFAULT_FG_HEX, hex_to_bgr, render_bsod_duotone


_BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)


def _corrupt_color_towards_bsod(
    stage2_bgr: np.ndarray,
    fg_mask: np.ndarray,
    t: float,
    bg_hex: str,
    seed: int,
) -> np.ndarray:
    """Gently shift remaining photographic regions toward BSOD blue as transition rises.

    Uses an ease-in power curve (t ** 1.65) so low-t bridges (0.12-0.35) preserve natural
    warm sunlight, foliage greens, and realistic skin/cloud tones almost completely intact.
    """
    h, w = stage2_bgr.shape[:2]
    t_soft = float(np.clip(t, 0.0, 1.0) ** 1.65)
    if t_soft <= 0.01:
        return stage2_bgr.copy()

    bg_bgr = np.array(hex_to_bgr(bg_hex), dtype=np.float32).reshape(1, 1, 3)
    img = stage2_bgr.astype(np.float32).copy()

    # 1. Sky-selective blue pull toward #0132D5 (very subtle at low t, strong only past mid-bridge)
    b_ch = img[:, :, 0]
    r_ch = img[:, :, 2]
    sky_blue = np.clip((b_ch - r_ch + 12.0) / 120.0, 0.0, 1.0)
    sky_weight = sky_blue * (1.0 - 0.65 * np.clip(fg_mask, 0.0, 1.0))
    pull = np.clip(t_soft * (0.14 + 0.62 * sky_weight), 0.0, 0.78)[:, :, None]
    img = img * (1.0 - pull) + bg_bgr * pull

    # 2. Gentle progressive posterization (only noticeable once t > 0.35)
    if t > 0.25:
        levels = max(5.0, 18.0 - 13.0 * t)
        quant = np.round(img / (255.0 / levels)) * (255.0 / levels)
        quant_alpha = float(np.clip(t_soft * 0.68, 0.0, 0.68))
        img = img * (1.0 - quant_alpha) + quant * quant_alpha

    # 3. Mild contrast tightening at higher t
    contrast = 1.0 + 0.28 * t_soft
    img = np.clip((img - 127.5) * contrast + 127.5, 0.0, 255.0)

    # 4. Localized horizontal signal tears (short segments at low t; wider strips only at high t)
    rng = np.random.default_rng(seed + 409)
    num_tears = max(3, int((h / 34.0) * (0.15 + 0.95 * t)))
    max_shift = max(3, int(w * (0.008 + 0.022 * t)))
    for _ in range(num_tears):
        y0 = int(rng.integers(0, max(1, h - 6)))
        bh = int(rng.integers(2, max(4, int(7 * t) + 3)))
        y1 = min(h, y0 + bh)
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift == 0:
            continue
        if t < 0.55:
            span = int(rng.integers(max(24, w // 10), max(48, int(w * (0.16 + 0.35 * t)))))
            x0 = int(rng.integers(0, max(1, w - span)))
            img[y0:y1, x0 : x0 + span] = np.roll(img[y0:y1, x0 : x0 + span], shift, axis=1)
        else:
            img[y0:y1] = np.roll(img[y0:y1], shift, axis=1)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def render_color_to_bsod_bridge(
    bgr: np.ndarray,
    preset: str = "shadow",
    dither: str = "atkinson",
    transition: float = 0.30,
    pixel_scale: int = 1,
    detail_boost: float = 1.0,
    threshold_bias: float = 0.0,
    edge_lock_threshold: float = 0.48,
    edge_glitch: float = 0.85,
    edge_chroma: float = 0.85,
    early_code_scatter: float = 0.0,
    ascii_cell: int = 10,
    bg_hex: str = DEFAULT_BG_HEX,
    fg_hex: str = DEFAULT_FG_HEX,
    chromatic_shift: int = 1,
    glow: float = 0.0,
    seed: int = 42,
    density_res=None,
    anchors=None,
) -> np.ndarray:
    """Render a reality-preserving glitch bridge from Color Edge Glitch (0.0) to BSOD Chroma (1.0).

    Uses an ease-in coverage curve (t ** 1.75) and localized edge/VRAM clusters so low values
    (e.g. t=0.15, t=0.30) keep the real photograph vividly intact while small electric-blue BSOD
    fractures begin cracking outward from glitched edges.
      - t = 0.00: byte-identical to color-glitch (Frame 2)
      - t = 0.15: ~4% localized BSOD cracks hugging strongest edges (~96% reality intact)
      - t = 0.30: ~12% localized BSOD patches & micro-tears (~88% reality intact)
      - t = 0.55: ~35% balanced reality vs BSOD scanline/block collision
      - t = 0.78: ~65% BSOD majority with fragmented photographic pockets
      - t = 1.00: byte-identical to BSOD Chroma Edge No-Text (Frame 3)
    """
    t = float(np.clip(transition, 0.0, 1.0))

    if density_res is None:
        density_res = build_density_map(
            bgr,
            preset=preset,
            detail_boost=detail_boost,
            threshold_bias=threshold_bias,
        )

    # Exact Frame 2: Color Edge Glitch (v14 restrained macro-edge Option A when `anchors` is provided)
    ecs = float(np.clip(early_code_scatter, 0.0, 1.0))
    if anchors is not None:
        stage2_bgr = apply_restrained_macro_rgb(
            bgr=bgr,
            macro_edges=anchors.macro_edges,
            subject_mask=anchors.subject_mask,
            strength=edge_glitch if edge_glitch > 0 else 0.55,
            seed=seed,
        )
        if ecs > 0.0:
            stage2_bgr = carve_semantic_early_code(
                stage2_bgr,
                subject_mask=anchors.subject_mask,
                macro_edges=anchors.macro_edges,
                motion_mask=anchors.motion_mask,
                aperture_mask=anchors.aperture_mask,
                subject_protect=anchors.subject_protect,
                progression_order=anchors.progression_order,
                intensity=ecs,
                cell_size=ascii_cell,
                bg_hex=bg_hex,
                seed=seed,
            )
    else:
        stage2_bgr = apply_color_edge_glitch(
            bgr=bgr,
            edge_lock=density_res.edge_lock,
            fg_mask=density_res.fg_mask,
            strength=edge_glitch if edge_glitch > 0 else 0.75,
            seed=seed,
        )
        if ecs > 0.0:
            stage2_bgr = inject_early_code_scatter(
                stage2_bgr,
                edge_lock=density_res.edge_lock,
                edge_code_prob=0.18 + 0.58 * ecs,
                bg_code_prob=0.015 + 0.075 * ecs,
                cell_size=ascii_cell,
                seed=seed,
            )
    if t <= 0.0:
        return stage2_bgr

    # Exact Frame 3: BSOD Chroma Edge Glitch (no BSOD text)
    d_gl = density_res.density
    e_gl = density_res.edge_lock
    if edge_glitch > 0.0:
        d_gl, e_gl = glitch_edge_maps(
            density=d_gl,
            edge_lock=e_gl,
            strength=edge_glitch,
            seed=seed + 31,
        )
    fg_bits = apply_dither(
        d_gl,
        edge_lock=e_gl,
        method=dither,
        pixel_scale=pixel_scale,
        edge_lock_threshold=edge_lock_threshold,
    )
    stage3_bgr = render_bsod_duotone(
        fg_bits,
        bg_hex=bg_hex,
        fg_hex=fg_hex,
        chromatic_shift=chromatic_shift,
        glow=glow,
        edge_chroma=edge_chroma,
        edge_mask=e_gl,
    )
    if t >= 1.0:
        return stage3_bgr

    h, w = bgr.shape[:2]
    rng = np.random.default_rng(seed + 613)

    # Decaying photographic base (preserves realistic colors strongly at low t)
    corrupt_s2 = _corrupt_color_towards_bsod(
        stage2_bgr=stage2_bgr,
        fg_mask=density_res.fg_mask,
        t=t,
        bg_hex=bg_hex,
        seed=seed,
    )

    # 1. Edge-outward distance field (strongest detected glitched edges crack open first)
    edge_seed = ((e_gl > 0.36) | (density_res.edge_lock > 0.38)).astype(np.uint8)
    if np.any(edge_seed):
        dist = cv2.distanceTransform(1 - edge_seed, cv2.DIST_L2, 5).astype(np.float32)
        dist_scale = max(14.0, 0.28 * float(min(h, w)))
        dist_norm = np.clip(dist / dist_scale, 0.0, 1.0)
    else:
        dist_norm = np.full((h, w), 0.5, dtype=np.float32)

    # 2. Localized horizontal glitch tear segments (avoids full-width bars slicing through faces/trees at low t)
    local_band = np.ones((h, w), dtype=np.float32)
    num_local_strips = max(18, int(h / 5.5))
    for _ in range(num_local_strips):
        y0 = int(rng.integers(0, h))
        bh = int(rng.integers(2, max(4, h // 45)))
        y1 = min(h, y0 + bh)
        # Segment width scales cleanly: localized patches rather than full-width stripes
        span_min = max(18, w // 14)
        span_max = max(span_min + 8, int(w * (0.24 + 0.38 * t)))
        span = int(rng.integers(span_min, min(w, span_max) + 1))
        x0 = int(rng.integers(0, max(1, w - span + 1)))
        val = float(rng.random())
        local_band[y0:y1, x0 : x0 + span] = np.minimum(local_band[y0:y1, x0 : x0 + span], val)

    # 3. Multi-scale VRAM rectangular block clusters (organic databending pockets)
    gh1 = max(4, h // 10)
    gw1 = max(4, w // 20)
    blk1 = cv2.resize(rng.random((gh1, gw1)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    gh2 = max(4, h // 24)
    gw2 = max(4, w // 48)
    blk2 = cv2.resize(rng.random((gh2, gw2)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    block_map = 0.50 * blk1 + 0.50 * blk2

    # 4. Crisp 1-bit Bayer 4x4 halftone frontier
    bayer_map = np.tile(_BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]

    # Combine priority field (lower value = snaps to BSOD earlier)
    fg_bias = 1.0 - np.clip(density_res.density, 0.0, 1.0)
    if anchors is not None:
        # v14 순서 2: Subject-First semantic wavefront expansion (child/cat/motion -> frames -> outer wall!)
        macro_priority = (
            0.62 * anchors.wavefront_seed
            + 0.24 * block_map
            + 0.14 * local_band
        ).astype(np.float32)
    else:
        macro_priority = (
            0.38 * dist_norm
            + 0.30 * block_map
            + 0.24 * local_band
            + 0.08 * fg_bias
        ).astype(np.float32)
    priority = (0.91 * macro_priority + 0.09 * bayer_map).astype(np.float32)

    # Ease-in coverage curve: preserves reality vividly at low t (0.15 -> ~4%, 0.30 -> ~12%, 0.55 -> ~35%)
    effective_cov = float(np.clip(t ** 1.75, 0.0, 1.0))
    thresh = float(np.quantile(priority, effective_cov))
    bsod_mask = (priority <= thresh).astype(np.uint8)
    macro_thresh = float(np.quantile(macro_priority, effective_cov))
    macro_mask = (macro_priority <= macro_thresh).astype(np.uint8)

    # Only lock core edges late in the bridge (t >= 0.65) so low-t frames stay reality-dominant
    if t >= 0.65:
        late_t = (t - 0.65) / 0.35
        core_snap = (e_gl > (0.62 - 0.26 * late_t)).astype(np.uint8)
        bsod_mask = np.maximum(bsod_mask, core_snap)

    # Composite crisp hard-edged BSOD takeover over reality-preserving base
    out = corrupt_s2.copy().astype(np.float32)
    s3_f = stage3_bgr.astype(np.float32)
    m3 = bsod_mask[:, :, None].astype(np.float32)
    out = out * (1.0 - m3) + s3_f * m3

    # 5. Subtle Neon Cyan/Green/Magenta chromatic glitch seam strictly on MACRO fracture edges
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    frontier = cv2.dilate(macro_mask, k3) - cv2.erode(macro_mask, k3)
    frontier_f = (frontier > 0).astype(np.float32)
    if np.any(frontier_f):
        dx = max(2, int(round(3 * max(0.4, edge_chroma))))
        f_cyan = np.roll(frontier_f, -dx, axis=1)
        f_green = np.roll(frontier_f, max(1, dx // 2), axis=1)
        f_mag = np.roll(frontier_f, dx, axis=1)
        seam_env = float(np.clip(t * 2.2, 0.25, 1.0)) * (1.0 - abs(2.0 * t - 1.0) * 0.35)
        seam_gain = 82.0 * max(0.35, float(edge_chroma)) * seam_env
        out[:, :, 0] = np.clip(out[:, :, 0] + (f_cyan * 0.80 + f_mag * 0.70 - f_green * 0.45) * seam_gain, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] + (f_green * 1.05 + f_cyan * 0.55 - f_mag * 0.45) * seam_gain, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] + (f_mag * 1.05 - f_cyan * 0.50) * seam_gain, 0, 255)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)
