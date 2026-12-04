"""Edge-localized glitch engine for 1-bit BSOD masks and color edge glitching."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.fonts import load_monospace_font


_EARLY_EDGE_CHARS = list("0123456789ABCDEF#{}[]<>+-=/\\|:*")
_EARLY_BG_TOKENS = [
    "0x4E",
    "0xFF",
    "0x00",
    "01",
    "10",
    "NULL",
    "SEG#",
    "NaN",
    "->",
    "::",
    "[]",
    "{0}",
    "A7",
    "C0",
    "B5",
]


def glitch_edge_maps(
    density: np.ndarray,
    edge_lock: np.ndarray,
    strength: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply aggressive edge-localized glitching to density and edge_lock maps.

    Combines:
      1. Edge-weighted localized horizontal scanline tearing (wires/poles fracture sideways)
      2. Silhouette block jitter / databending (rectangular chunks shatter off edges)
      3. Multi-tap directional edge ghosting (vibrating echo trails)
      4. Edge-band 1-bit bit-rot sparks & dropout notches
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return density.copy(), edge_lock.copy()

    h, w = edge_lock.shape
    rng = np.random.default_rng(seed)

    d_out = density.copy().astype(np.float32)
    e_out = edge_lock.copy().astype(np.float32)

    # 1. Edge-weighted localized scanline micro-tearing
    row_weights = edge_lock.mean(axis=1) + 0.35 * density.mean(axis=1) + 1e-4
    row_probs = row_weights / row_weights.sum()

    num_slices = max(12, int((h / 10.0) * s))
    max_shift = max(4, int(w * 0.032 * s))
    for _ in range(num_slices):
        y0 = int(rng.choice(h, p=row_probs))
        bh = int(rng.integers(2, max(4, int(9 * s) + 2)))
        y1 = min(h, y0 + bh)
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift == 0:
            shift = 3 if rng.random() < 0.5 else -3

        # 65% localized segment tear (fractures specific wire/pylon span), 35% full-row tear
        if rng.random() < 0.65:
            row_edges = np.flatnonzero(e_out[y0:y1].max(axis=0) > 0.25)
            if row_edges.size > 0:
                cx = int(rng.choice(row_edges))
                span = int(rng.integers(max(24, w // 12), max(48, w // 3)))
                x0 = max(0, cx - span // 2)
                x1 = min(w, x0 + span)
                e_out[y0:y1, x0:x1] = np.roll(e_out[y0:y1, x0:x1], shift, axis=1)
                d_out[y0:y1, x0:x1] = np.roll(d_out[y0:y1, x0:x1], shift, axis=1)
                continue

        e_out[y0:y1] = np.roll(e_out[y0:y1], shift, axis=1)
        d_out[y0:y1] = np.roll(d_out[y0:y1], shift, axis=1)

    # 2. Silhouette block jitter / databending around detected edges
    edge_coords = np.argwhere(edge_lock > 0.30)
    if edge_coords.shape[0] > 0:
        num_blocks = max(25, int(140 * s))
        for _ in range(num_blocks):
            cy, cx = edge_coords[int(rng.integers(0, edge_coords.shape[0]))]
            bh = int(rng.integers(2, max(4, int(11 * s) + 2)))
            bw = int(rng.integers(5, max(10, int(28 * s) + 4)))
            sy0 = max(0, min(h - bh, int(cy) - bh // 2))
            sx0 = max(0, min(w - bw, int(cx) - bw // 2))

            dx = int(rng.integers(-max(4, int(22 * s)), max(5, int(22 * s)) + 1))
            dy = int(rng.integers(-max(2, int(6 * s)), max(3, int(6 * s)) + 1))
            ty0 = max(0, min(h - bh, sy0 + dy))
            tx0 = max(0, min(w - bw, sx0 + dx))

            if rng.random() < 0.20:
                # Corrupted dropout notch across edge
                e_out[ty0 : ty0 + bh, tx0 : tx0 + bw] *= 0.15
                d_out[ty0 : ty0 + bh, tx0 : tx0 + bw] *= 0.25
            else:
                # Displace/clone edge fragment
                e_out[ty0 : ty0 + bh, tx0 : tx0 + bw] = np.maximum(
                    e_out[ty0 : ty0 + bh, tx0 : tx0 + bw] * 0.4,
                    edge_lock[sy0 : sy0 + bh, sx0 : sx0 + bw],
                )
                d_out[ty0 : ty0 + bh, tx0 : tx0 + bw] = np.maximum(
                    d_out[ty0 : ty0 + bh, tx0 : tx0 + bw] * 0.5,
                    density[sy0 : sy0 + bh, sx0 : sx0 + bw],
                )

    # 3. Multi-tap directional edge ghosting (echo trails)
    tap1_x = max(2, int(round(5 * s)))
    tap1_y = max(1, int(round(2 * s)))
    tap2_x = -max(3, int(round(9 * s)))
    tap2_y = -max(1, int(round(2 * s)))

    echo1 = np.roll(np.roll(e_out, tap1_x, axis=1), tap1_y, axis=0)
    echo2 = np.roll(np.roll(e_out, tap2_x, axis=1), tap2_y, axis=0)

    # Modulate echoes with horizontal glitch bars so ghosting flickers organically
    bar_mask = (rng.random((h, 1)) < (0.55 + 0.35 * s)).astype(np.float32)
    e_ghost = np.maximum(echo1 * (0.55 * s), echo2 * (0.38 * s)) * bar_mask
    d_out = np.clip(np.maximum(d_out, e_ghost * 0.88), 0.0, 1.0)
    e_out = np.clip(np.maximum(e_out, e_ghost * 0.72), 0.0, 1.0)

    # 4. Edge-band 1-bit bit-rot static sparks
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edge_band = cv2.dilate((e_out > 0.28).astype(np.float32), k_band)
    spark_on = (rng.random((h, w)) < (0.09 * s)) & (edge_band > 0.5)
    spark_off = (rng.random((h, w)) < (0.07 * s)) & (e_out > 0.35)
    d_out[spark_on] = np.clip(d_out[spark_on] + 0.65 * s, 0.0, 1.0)
    e_out[spark_off] *= 0.25

    return d_out.astype(np.float32), e_out.astype(np.float32)


def apply_color_edge_glitch(
    bgr: np.ndarray,
    edge_lock: np.ndarray,
    fg_mask: np.ndarray,
    strength: float = 0.75,
    seed: int = 42,
) -> np.ndarray:
    """Apply fabeuri-style sharp color edge glitching (Cyan/Magenta/Green RGB split + crisp edge blocks).

    Preserves dark foreground core contrast (pylons, wires, foliage) and leaves smooth skies crisp,
    while throwing sharp chromatic RGB echoes and micro-block artifacts tightly along detected edges.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    rng = np.random.default_rng(seed + 77)
    out = bgr.astype(np.float32).copy()

    # Tight, crisp edge mask focused on actual sharp structures (not soft cloud halos)
    k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw_edge = np.clip((edge_lock - 0.18) / 0.65, 0.0, 1.0)
    edge_band = cv2.dilate((raw_edge > 0.25).astype(np.float32), k_tight)
    edge_band_soft = cv2.GaussianBlur(edge_band, (0, 0), 0.9)

    # 1. Localized sharp scanline micro-tearing strictly on edge strips
    row_weights = raw_edge.mean(axis=1) + 1e-4
    row_probs = row_weights / row_weights.sum()
    num_slices = max(18, int((h / 7.5) * s))
    max_shift = max(4, int(w * 0.022 * s))
    for _ in range(num_slices):
        y0 = int(rng.choice(h, p=row_probs))
        bh = int(rng.integers(2, max(4, int(6 * s) + 2)))
        y1 = min(h, y0 + bh)
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift == 0:
            shift = 3
        band_slice = edge_band[y0:y1, :, None]
        rolled = np.roll(out[y0:y1], shift, axis=1)
        out[y0:y1] = out[y0:y1] * (1.0 - band_slice * 0.90) + rolled * (band_slice * 0.90)

    # 2. Sharp multi-directional RGB channel separation (keeps dark edges dark, splits fringe hues)
    dx = max(2, int(round(5 * s)))
    dy = max(1, int(round(2 * s)))
    b_ch = np.roll(np.roll(out[:, :, 0], -dx, axis=1), dy, axis=0)
    g_ch = np.roll(np.roll(out[:, :, 1], max(1, dx // 2), axis=1), -dy, axis=0)
    r_ch = np.roll(np.roll(out[:, :, 2], dx, axis=1), 0, axis=0)
    rgb_split = np.stack([b_ch, g_ch, r_ch], axis=-1)

    alpha_split = np.clip(edge_band_soft * (0.75 + 0.25 * s), 0.0, 0.95)[:, :, None]
    out = out * (1.0 - alpha_split) + rgb_split * alpha_split

    # 3. High-saturation Neon Green / Electric Blue / Magenta edge ghosts without washing out dark cores
    e_sharp = (raw_edge > 0.28).astype(np.float32) * raw_edge
    e_cyan = np.roll(np.roll(e_sharp, -dx, axis=1), dy, axis=0)
    e_green = np.roll(np.roll(e_sharp, max(1, dx // 2), axis=1), -dy, axis=0)
    e_mag = np.roll(np.roll(e_sharp, dx, axis=1), dy // 2, axis=0)

    # Apply vibrant complementary color tinting strictly on shifted ghost edges (not washing white clouds)
    ghost_b = np.clip(e_cyan * 0.9 + e_mag * 0.95 - e_green * 0.5, -0.5, 1.0)
    ghost_g = np.clip(e_green * 1.1 + e_cyan * 0.55 - e_mag * 0.85, -0.8, 1.0)
    ghost_r = np.clip(e_mag * 1.05 - e_cyan * 0.75 - e_green * 0.6, -0.8, 1.0)

    gain = 155.0 * s
    out[:, :, 0] = np.clip(out[:, :, 0] + ghost_b * gain, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] + ghost_g * gain, 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] + ghost_r * gain, 0, 255)

    # 4. Crisp pixelated micro-blocks & channel-swapped digital sparks hugging edges
    edge_coords = np.argwhere(raw_edge > 0.32)
    if edge_coords.shape[0] > 0:
        num_blocks = max(45, int(220 * s))
        for _ in range(num_blocks):
            cy, cx = edge_coords[int(rng.integers(0, edge_coords.shape[0]))]
            bh = int(rng.integers(2, max(4, int(7 * s) + 2)))
            bw = int(rng.integers(3, max(7, int(15 * s) + 3)))
            sy0 = max(0, min(h - bh, int(cy) - bh // 2))
            sx0 = max(0, min(w - bw, int(cx) - bw // 2))

            ox = int(rng.integers(-max(3, int(11 * s)), max(4, int(11 * s)) + 1))
            oy = int(rng.integers(-max(2, int(5 * s)), max(3, int(5 * s)) + 1))
            ty0 = max(0, min(h - bh, sy0 + oy))
            tx0 = max(0, min(w - bw, sx0 + ox))

            patch = out[sy0 : sy0 + bh, sx0 : sx0 + bw].copy()
            roll_c = int(rng.integers(0, 3))
            if roll_c > 0:
                patch = np.roll(patch, roll_c, axis=2)
            out[ty0 : ty0 + bh, tx0 : tx0 + bw] = (
                out[ty0 : ty0 + bh, tx0 : tx0 + bw] * 0.15 + patch * 0.85
            )

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def inject_early_code_scatter(
    bgr: np.ndarray,
    edge_lock: np.ndarray,
    edge_code_prob: float = 0.30,
    bg_code_prob: float = 0.04,
    cell_size: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Inject crisp 1-bit code characters along RGB-glitched edges and randomly across the background.

    Implements storyboard Frames D-F: while the realistic color scene & RGB chroma split are still
    alive, code glyphs begin emerging along detected edges (inheriting vibrant neon cyan/green/magenta
    or high-contrast chroma colors) and scattering sparingly across open background sky/ground.
    """
    ep = float(np.clip(edge_code_prob, 0.0, 1.0))
    bp = float(np.clip(bg_code_prob, 0.0, 1.0))
    if ep <= 0.0 and bp <= 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    ch = max(7, int(cell_size))
    cw = max(6, int(round(ch * 0.66)))
    cols = max(1, w // cw)
    rows = max(1, h // ch)

    # Exact block max-pooling of edge_lock per character cell so thin wires don't bloat
    eh = rows * ch
    ew = cols * cw
    e_grid = edge_lock[:eh, :ew].reshape(rows, ch, cols, cw).max(axis=(1, 3))

    rgb_base = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb_base, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"
    font = load_monospace_font(max(8, int(round(ch * 1.04))))

    rng = np.random.default_rng(seed + 1301)
    # High-contrast neon chroma accent palette that harmonizes with fabeuri RGB split & #0132D5 BSOD
    edge_palette = (
        (0, 255, 245),    # electric cyan
        (72, 255, 130),   # neon green
        (255, 72, 225),   # vivid magenta
        (248, 252, 255),  # crisp white
        (28, 108, 255),   # electric BSOD blue
    )
    bg_palette = (
        (24, 96, 255),    # electric blue
        (80, 228, 255),   # ice cyan
        (235, 244, 255),  # crisp chalk white
        (120, 255, 175),  # subtle neon mint
    )

    for r in range(rows):
        y0 = r * ch
        for c in range(cols):
            x0 = c * cw
            e_val = float(e_grid[r, c])
            if e_val >= 0.26:
                # Edge-hugging code conversion (stronger edges convert earlier & more densely)
                p_hit = ep * float(np.clip((e_val - 0.18) / 0.55, 0.25, 1.0))
                if rng.random() < p_hit:
                    glyph = _EARLY_EDGE_CHARS[int(rng.integers(0, len(_EARLY_EDGE_CHARS)))]
                    # Mix local pixel color with crisp high-contrast neon chroma so glyph pops cleanly
                    col = edge_palette[int(rng.integers(0, len(edge_palette)))]
                    # Tiny 1px dark/blue shadow behind bright glyphs over bright white clouds for readability
                    draw.text((x0 + 1, y0 + 1), glyph, fill=(1, 50, 213), font=font)
                    draw.text((x0, y0), glyph, fill=col, font=font)
            elif bp > 0.0 and rng.random() < bp:
                # Sparse random background code token scatter (1-3 char glitch fragment)
                tok = _EARLY_BG_TOKENS[int(rng.integers(0, len(_EARLY_BG_TOKENS)))]
                col = bg_palette[int(rng.integers(0, len(bg_palette)))]
                if rng.random() < 0.55:
                    # Single character scatter
                    draw.text((x0, y0), tok[0], fill=col, font=font)
                else:
                    # Short 2-4 char code fragment sitting in open sky/background
                    draw.text((x0 + 1, y0 + 1), tok, fill=(1, 50, 213), font=font)
                    draw.text((x0, y0), tok, fill=col, font=font)

    return cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def apply_restrained_macro_rgb(
    bgr: np.ndarray,
    macro_edges: np.ndarray,
    subject_mask: np.ndarray | None = None,
    strength: float = 0.60,
    seed: int = 42,
) -> np.ndarray:
    """v14 Option A: Ultra-restrained 1-2px razor-sharp RGB separation ONLY on macro structural edges.

    Completely eliminates brick-mortar noise, random rainbow blocks, and cheap glitch confetti:
    85-92% of the warm photographic frame stays completely untouched while true structural contours
    (subject silhouette, doorframe, window frames, porch beam) develop surgical 1-2px RGB fringes.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    out = bgr.astype(np.float32).copy()

    # Keep ONLY crisp dominant macro edges (weighted toward focal subject for 순서 2!)
    edge_clean = np.clip((macro_edges.astype(np.float32) - 0.28) / 0.62, 0.0, 1.0)
    if subject_mask is not None and subject_mask.shape[:2] == (h, w):
        subj_w = 0.35 + 0.65 * np.clip(subject_mask.astype(np.float32), 0.0, 1.0)
        edge_clean = np.clip(edge_clean * subj_w * 1.15, 0.0, 1.0)

    k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thin_band = cv2.dilate((edge_clean > 0.25).astype(np.float32), k_thin)
    band_soft = cv2.GaussianBlur(thin_band, (0, 0), 0.75)

    # Strictly 1-2px optical chromatic fringe (never smeared rainbow bars!)
    dx = 1 if s < 0.55 else 2
    b_ch = np.roll(out[:, :, 0], -dx, axis=1)
    g_ch = out[:, :, 1]
    r_ch = np.roll(out[:, :, 2], dx, axis=1)
    rgb_split = np.stack([b_ch, g_ch, r_ch], axis=-1)

    alpha = np.clip(band_soft * (0.38 + 0.42 * s), 0.0, 0.78)[:, :, None]
    out = out * (1.0 - alpha) + rgb_split * alpha

    # Subtle 2-3 micro horizontal 1px scanline shifts strictly inside high-subject/edge strips
    rng = np.random.default_rng(seed + 7121)
    row_energy = (edge_clean * thin_band).mean(axis=1)
    if float(row_energy.max()) > 1e-4:
        probs = (row_energy + 1e-5) / float((row_energy + 1e-5).sum())
        num_micro = max(2, int(round(6 * s)))
        for _ in range(num_micro):
            y0 = int(rng.choice(h, p=probs))
            bh = int(rng.integers(1, 3))
            y1 = min(h, y0 + bh)
            sh = int(rng.choice([-3, -2, 2, 3]))
            mask_row = thin_band[y0:y1, :, None]
            rolled = np.roll(out[y0:y1], sh, axis=1)
            out[y0:y1] = out[y0:y1] * (1.0 - mask_row * 0.75) + rolled * (mask_row * 0.75)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def carve_semantic_early_code(
    bgr: np.ndarray,
    subject_mask: np.ndarray,
    macro_edges: np.ndarray,
    motion_mask: np.ndarray | None = None,
    aperture_mask: np.ndarray | None = None,
    subject_protect: np.ndarray | None = None,
    progression_order: str = "arch-first",
    intensity: float = 0.50,
    cell_size: int = 9,
    bg_hex: str = "#0132D5",
    seed: int = 42,
) -> np.ndarray:
    """v14.1 Option A: Sub-surface `#0132D5` + pure-white 1-bit code carved along key elements.

    Supports both:
      - `arch-first`    (순서 1): Carves along architectural apertures (doorway/windows/under-porch)
                                  & macro contours FIRST while shielding the living subject (boy/cat)!
      - `subject-first` (순서 2): Carves right on focal subjects & living motion FIRST!
    """
    inten = float(np.clip(intensity, 0.0, 1.0))
    if inten <= 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    ch = max(8, int(cell_size))
    cw = max(6, int(round(ch * 0.64)))
    cols = max(1, w // cw)
    rows = max(1, h // ch)
    eh, ew = rows * ch, cols * cw

    subj_g = subject_mask[:eh, :ew].reshape(rows, ch, cols, cw).mean(axis=(1, 3))
    edge_g = macro_edges[:eh, :ew].reshape(rows, ch, cols, cw).max(axis=(1, 3))
    if motion_mask is not None and motion_mask.shape[:2] == (h, w):
        mot_g = motion_mask[:eh, :ew].reshape(rows, ch, cols, cw).mean(axis=(1, 3))
    else:
        mot_g = np.zeros_like(subj_g)
    if aperture_mask is not None and aperture_mask.shape[:2] == (h, w):
        ap_g = aperture_mask[:eh, :ew].reshape(rows, ch, cols, cw).mean(axis=(1, 3))
    else:
        ap_g = np.zeros_like(subj_g)
    if subject_protect is not None and subject_protect.shape[:2] == (h, w):
        prot_g = subject_protect[:eh, :ew].reshape(rows, ch, cols, cw).mean(axis=(1, 3))
    else:
        prot_g = np.zeros_like(subj_g)

    if progression_order == "arch-first":
        # 순서 1: Doorway/windows/under-porch apertures & macro architectural lines FIRST;
        # actively protect the living boy & cat until high intensity!
        arch_prio = np.maximum(edge_g * 0.92, ap_g * (0.45 + 0.45 * inten))
        shield = np.clip(1.0 - prot_g * (1.10 - 0.55 * inten), 0.0, 1.0)
        cell_prio = arch_prio * shield
    else:
        # 순서 2: Focal subject & living motion FIRST, then macro contours
        subj_hit = np.maximum(subj_g, mot_g * 1.15)
        macro_weight = float(np.clip((inten - 0.25) / 0.75, 0.0, 0.70))
        cell_prio = np.maximum(
            subj_hit * (0.45 + 0.55 * (edge_g > 0.18).astype(np.float32)),
            edge_g * macro_weight,
        )

    hex_clean = bg_hex.lstrip("#")
    bg_rgb = (int(hex_clean[0:2], 16), int(hex_clean[2:4], 16), int(hex_clean[4:6], 16))
    canvas = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"
    font = load_monospace_font(max(9, int(round(ch * 1.02))))

    rng = np.random.default_rng(seed + 7919)
    # Crisp, clean technical code stream (no cartoonish neon colors!)
    code_stream = "01::0x0132D5->ptr[mem]=NULL;def_sync(x,t):return(0xFF&bit);if_err:break;//0101"
    n_st = len(code_stream)

    # Strict threshold keeps total carved area tasteful (~3% early -> ~18% late bridge)
    thresh = float(np.clip(0.76 - 0.44 * inten, 0.28, 0.74))

    for r in range(rows):
        y0 = r * ch
        c = 0
        while c < cols:
            if float(cell_prio[r, c]) < thresh:
                c += 1
                continue
            # Group contiguous active cells along a contour into a crisp 2-6 char carved `#0132D5` slit!
            span_end = c + 1
            max_span = int(rng.integers(2, 7))
            while span_end < cols and (span_end - c) < max_span and float(cell_prio[r, span_end]) >= thresh * 0.80:
                span_end += 1

            # Deterministic subtle sparsity so seams breathe organically like real surface fractures
            if rng.random() > (0.35 + 0.55 * inten):
                c = span_end + 1
                continue

            x0 = c * cw
            x1 = min(w, span_end * cw)
            y1 = min(h, y0 + ch)
            # Carve a razor-clean `#0132D5` sub-surface micro-cavity right into the contour pixels!
            draw.rectangle([x0, y0, x1, y1], fill=bg_rgb)
            # Write crisp pure chalk-white 1-bit code inside the carved BSOD blue seam!
            seg_len = span_end - c
            pos = (r * 19 + c * 7 + seed) % n_st
            txt = (code_stream[pos:] + code_stream[:pos])[:seg_len]
            # 85% pure chalk white, 15% soft pale ice-white (Option A: zero green/magenta confetti!)
            col_rgb = (252, 254, 255) if (rng.random() < 0.85) else (205, 232, 255)
            draw.text((x0 + 1, y0), txt, fill=col_rgb, font=font)
            c = span_end + 1

    return cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)
