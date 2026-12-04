"""Direct-inheritance BSOD AI-code finale engine with 5 distinct spatial layouts for 5 exhibition pieces.

Core principle (v8):
  - NEVER hides, blurs, or dims the preceding `code_level=1.00` pixel-coded scene behind a blank
    split-screen IDE! Instead, inherits `base_bgr` at 100% live visual presence and directly
    composites raw, continuous, format-free landmark AI source code onto/into `base_bgr` (just like
    `bsod_overlay.py` directly overlaid BSOD error text, now upgraded with meaningful AI code and
    5 distinct algorithmic processing structures):
      1. `stream-tear`     (genesis 1943-57):    Unbroken horizontal ROM-dump stream + memory-stride tears
      2. `edge-cascade`    (backprop 1986):      3-tier topographic code flow following inherited pixel energy
      3. `block-patch`     (cnn_resnet 1998-15): Multi-scale receptive-field patches + identity skip windows
      4. `diagonal-matrix` (transformer 2017):   Intersecting angled attention ribbons + XOR matrix crossings
      5. `radial-dissolve` (diffusion 2020):     Stochastic noise-field multi-scale code precipitation
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.ai_code_corpus import build_raw_code_stream, load_ai_code
from src.bsod_overlay import apply_text_glitch
from src.fonts import load_monospace_font
from src.render import DEFAULT_BG_HEX, DEFAULT_FG_HEX, hex_to_bgr


FINALE_LAYOUTS: tuple[str, ...] = (
    "stream-tear",
    "edge-cascade",
    "block-patch",
    "diagonal-matrix",
    "radial-dissolve",
)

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


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return load_monospace_font(size)


def _measure_char_w(font: ImageFont.FreeTypeFont | ImageFont.ImageFont, font_size: int) -> float:
    try:
        return max(5.0, float(font.getlength("M")))
    except AttributeError:
        return max(5.0, font_size * 0.62)


def _render_raw_wrapped_stream_mask(
    h: int,
    w: int,
    stream: str,
    font_size: int,
    rng: np.random.Generator,
    row_density: float = 1.0,
    x_jitter_scale: float = 0.8,
) -> np.ndarray:
    """Render an unbroken format-free 1-bit bitmap text stream across (h, w)."""
    font = _load_font(font_size)
    char_w = _measure_char_w(font, font_size)
    line_h = max(font_size + 2, int(round(font_size * 1.14)))
    chars_per_row = max(12, int(w / char_w) + 6)

    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"

    n_stream = max(1, len(stream))
    cursor = int(rng.integers(0, n_stream))
    y = 2
    while y < h:
        if rng.random() <= row_density:
            # Slice continuous stream with arbitrary wrap (no strict Python newlines/indentation)
            row_parts: list[str] = []
            rem = chars_per_row
            while rem > 0:
                take = min(rem, n_stream - cursor)
                row_parts.append(stream[cursor : cursor + take])
                cursor = (cursor + take) % n_stream
                rem -= take
            line_txt = "".join(row_parts)
            xj = int(rng.integers(-int(font_size * x_jitter_scale), int(font_size * x_jitter_scale) + 1)) if x_jitter_scale > 0 else 0
            draw.text((xj - 6, y), line_txt, fill=255, font=font)
        else:
            cursor = (cursor + chars_per_row // 2) % n_stream
        y += line_h

    return (np.asarray(canvas, dtype=np.float32) > 127.0).astype(np.float32)


def _apply_screen_and_xor_on_live_base(
    base_bgr: np.ndarray,
    screen_mask: np.ndarray,
    xor_mask: np.ndarray,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    edge_chroma: float = 0.80,
    code_color: str = "mono",
    tint_bgr: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Directly composite 1-bit AI code masks onto live inherited `base_bgr` with BSOD chroma fringe."""
    out = base_bgr.astype(np.float32).copy()
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    fg_arr = np.array(fg_bgr, dtype=np.float32).reshape(1, 1, 3)

    if code_color == "syntax" and tint_bgr is not None:
        text_col = np.array(tint_bgr, dtype=np.float32).reshape(1, 1, 3)
    else:
        text_col = fg_arr

    # 1. Screen overlay (bright crisp 1-bit AI code stamped directly on top of inherited coded pixels)
    sm = np.clip(screen_mask, 0.0, 1.0)[:, :, None]
    out = np.maximum(out, bg_arr * (1.0 - sm) + text_col * sm)

    # 2. Authentic 1-bit VRAM XOR inversion (flips inherited bright code <-> deep BSOD blue!)
    xm_bool = xor_mask > 0.5
    if np.any(xm_bool):
        base_fg = np.clip(np.linalg.norm(out - bg_arr, axis=2) / 290.0, 0.0, 1.0)
        # Where inherited pixel is already bright, XOR punches it down to electric BSOD blue;
        # where inherited pixel is blue/dark, XOR lights it up to crisp white/tint!
        inv_target = np.where(base_fg[:, :, None] > 0.42, bg_arr * 0.92, text_col)
        x_alpha = np.clip(xor_mask, 0.0, 1.0)[:, :, None]
        out = out * (1.0 - x_alpha) + inv_target * x_alpha

    # 3. Sharp Neon Cyan / Green / Magenta chromatic fringe along newly stamped code edges
    ec = float(np.clip(edge_chroma, 0.0, 1.0))
    if ec > 0.0:
        union_m = np.clip(np.maximum(screen_mask, xor_mask), 0.0, 1.0)
        dx = max(2, int(round(4 * ec)))
        dy = max(1, int(round(2 * ec)))
        e_cyan = np.roll(np.roll(union_m, -dx, axis=1), dy, axis=0)
        e_green = np.roll(np.roll(union_m, max(1, dx // 2), axis=1), -dy, axis=0)
        e_mag = np.roll(np.roll(union_m, dx, axis=1), 0, axis=0)

        only_fringe = np.clip(1.0 - union_m * 0.90, 0.0, 1.0)
        out[:, :, 0] = np.clip(
            out[:, :, 0] + (e_cyan * 85.0 + e_mag * 105.0 - e_green * 95.0) * ec * only_fringe, 0, 255
        )
        out[:, :, 1] = np.clip(
            out[:, :, 1] + (e_green * 210.0 + e_cyan * 145.0 - e_mag * 45.0) * ec * only_fringe, 0, 255
        )
        out[:, :, 2] = np.clip(
            out[:, :, 2] + (e_mag * 220.0 - e_cyan * 35.0) * ec * only_fringe, 0, 255
        )

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _layout_stream_tear(
    base_bgr: np.ndarray,
    stream: str,
    heroes: list[str],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    glitch_strength: float,
    edge_chroma: float,
    code_color: str,
    font_size: int | None,
    seed: int,
) -> np.ndarray:
    """Layout 1 (genesis 1943-57): Full-width continuous BSOD ROM-dump stream + scanline tearing."""
    h, w = base_bgr.shape[:2]
    rng = np.random.default_rng(seed + 11)
    fs = font_size if font_size else max(12, min(19, int(round(h / 24.0))))

    # Enrich stream with hero perceptron/neuron fragments
    enriched = "  //  ".join(heroes) + "  ;;  " + stream
    raw_mask = _render_raw_wrapped_stream_mask(h, w, enriched, font_size=fs, rng=rng, row_density=0.88, x_jitter_scale=0.9)
    if glitch_strength > 0.0:
        raw_mask = apply_text_glitch(raw_mask, strength=glitch_strength, seed=seed + 101)

    # Sparse XOR strips mixed into the horizontal tears for authentic BSOD VRAM collision
    xor_mask = np.zeros((h, w), dtype=np.float32)
    num_xor_bands = max(2, int(6 * max(0.3, glitch_strength)))
    for _ in range(num_xor_bands):
        bh = int(rng.integers(max(8, h // 32), max(16, h // 12)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        xor_mask[y0 : y0 + bh] = raw_mask[y0 : y0 + bh]
    screen_mask = np.clip(raw_mask - xor_mask, 0.0, 1.0)

    return _apply_screen_and_xor_on_live_base(
        base_bgr=base_bgr,
        screen_mask=screen_mask * 0.92,
        xor_mask=xor_mask,
        bg_bgr=bg_bgr,
        fg_bgr=fg_bgr,
        edge_chroma=edge_chroma,
        code_color=code_color,
        tint_bgr=(255, 248, 175),
    )


def _layout_edge_cascade(
    base_bgr: np.ndarray,
    stream: str,
    heroes: list[str],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    glitch_strength: float,
    edge_chroma: float,
    code_color: str,
    font_size: int | None,
    seed: int,
) -> np.ndarray:
    """Layout 2 (backprop 1986): 3-tier topographic code flow following inherited pixel energy & edges."""
    h, w = base_bgr.shape[:2]
    rng = np.random.default_rng(seed + 22)
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)

    # Extract smooth topographic energy field directly from inherited `base_bgr`
    fg_e = np.clip(np.linalg.norm(base_bgr.astype(np.float32) - bg_arr, axis=2) / 310.0, 0.0, 1.0)
    gx = cv2.Sobel(fg_e, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fg_e, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    topo_raw = 0.65 * cv2.GaussianBlur(fg_e, (0, 0), 9.0) + 0.35 * cv2.GaussianBlur(grad_mag, (0, 0), 7.0)
    p95 = float(np.percentile(topo_raw, 95)) + 1e-5
    topo = np.clip(topo_raw / p95, 0.0, 1.0)

    base_fs = font_size if font_size else max(11, min(17, int(round(h / 26.0))))
    hero_stream = "  ::  ".join(heroes) + "  ;;  " + stream

    # Tier 1 (High inherited energy): BOLD large Backprop equations XOR-carving the core silhouette
    m_high = _render_raw_wrapped_stream_mask(h, w, hero_stream, font_size=int(round(base_fs * 1.45)), rng=rng, row_density=0.95)
    # Tier 2 (Mid halo band): Medium Backprop chain-rule stream flowing around the silhouette
    m_mid = _render_raw_wrapped_stream_mask(h, w, stream, font_size=base_fs, rng=rng, row_density=0.85)
    # Tier 3 (Low open voids): Fine sparse gradient error echoes
    m_low = _render_raw_wrapped_stream_mask(h, w, stream, font_size=max(9, int(round(base_fs * 0.78))), rng=rng, row_density=0.55)

    # Create crisp contour wave bands from topo field (modulated with Bayer for 1-bit edge feel)
    bayer = np.tile(_BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    topo_d = topo + (bayer - 0.5) * 0.08

    high_zone = (topo_d >= 0.58).astype(np.float32)
    mid_zone = ((topo_d >= 0.30) & (topo_d < 0.58)).astype(np.float32)
    low_zone = (topo_d < 0.30).astype(np.float32)

    xor_mask = m_high * high_zone
    screen_mask = np.maximum(m_mid * mid_zone * 0.92, m_low * low_zone * 0.58)

    if glitch_strength > 0.0:
        # Apply gentle scanline wave shifts synced across both masks
        num_waves = max(6, int(16 * glitch_strength))
        for _ in range(num_waves):
            bh = int(rng.integers(3, max(6, h // 22)))
            y0 = int(rng.integers(0, max(1, h - bh)))
            sh = int(rng.integers(-int(w * 0.06 * glitch_strength) - 2, int(w * 0.06 * glitch_strength) + 3))
            xor_mask[y0 : y0 + bh] = np.roll(xor_mask[y0 : y0 + bh], sh, axis=1)
            screen_mask[y0 : y0 + bh] = np.roll(screen_mask[y0 : y0 + bh], sh, axis=1)

    return _apply_screen_and_xor_on_live_base(
        base_bgr=base_bgr,
        screen_mask=screen_mask,
        xor_mask=xor_mask,
        bg_bgr=bg_bgr,
        fg_bgr=fg_bgr,
        edge_chroma=edge_chroma,
        code_color=code_color,
        tint_bgr=(215, 255, 145),
    )


def _layout_block_patch(
    base_bgr: np.ndarray,
    stream: str,
    heroes: list[str],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    glitch_strength: float,
    edge_chroma: float,
    code_color: str,
    font_size: int | None,
    seed: int,
) -> np.ndarray:
    """Layout 3 (cnn_resnet 1998-2015): Multi-scale receptive-field patches + identity skip windows."""
    h, w = base_bgr.shape[:2]
    rng = np.random.default_rng(seed + 33)
    out = base_bgr.copy()
    bg_arr = np.array(bg_bgr, dtype=np.uint8)

    base_fs = font_size if font_size else max(11, min(16, int(round(h / 26.0))))
    hero_stream = " // ".join(heroes) + " ; " + stream

    # Pre-render 3 font scales of ResNet code (Small / Medium / Large receptive-field tiles)
    masks_by_scale = [
        _render_raw_wrapped_stream_mask(h, w, stream, font_size=max(9, int(round(base_fs * 0.85))), rng=rng, row_density=1.0),
        _render_raw_wrapped_stream_mask(h, w, hero_stream, font_size=int(round(base_fs * 1.25)), rng=rng, row_density=1.0),
        _render_raw_wrapped_stream_mask(h, w, hero_stream, font_size=int(round(base_fs * 1.95)), rng=rng, row_density=1.0),
    ]

    screen_mask = np.zeros((h, w), dtype=np.float32)
    xor_mask = np.zeros((h, w), dtype=np.float32)

    # Stamp 22-34 irregular multi-scale convolutional patches across the canvas (~50% coverage;
    # the remaining ~50% stays 100% pure untouched inherited `base_bgr` like ResNet's `+ x` skip!)
    num_patches = max(18, int(26 + 10 * glitch_strength))
    for i in range(num_patches):
        scale_idx = 2 if (i % 5 == 0) else (1 if i % 2 == 0 else 0)
        if scale_idx == 2:
            bw = int(rng.integers(max(110, w // 6), max(160, w // 3)))
            bh = int(rng.integers(max(36, h // 8), max(60, h // 4)))
        elif scale_idx == 1:
            bw = int(rng.integers(max(80, w // 9), max(130, w // 4)))
            bh = int(rng.integers(max(26, h // 11), max(46, h // 5)))
        else:
            bw = int(rng.integers(max(50, w // 14), max(90, w // 6)))
            bh = int(rng.integers(max(18, h // 16), max(34, h // 7)))

        bh = min(bh, h - 2)
        bw = min(bw, w - 2)
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        y1, x1 = y0 + bh, x0 + bw

        patch_m = masks_by_scale[scale_idx][y0:y1, x0:x1]
        mode_roll = float(rng.random())
        if mode_roll < 0.42:
            # Solid BSOD-blue receptive-field overwrite patch (fresh code tile replacing local pixels)
            out[y0:y1, x0:x1] = bg_arr
            screen_mask[y0:y1, x0:x1] = patch_m
            xor_mask[y0:y1, x0:x1] = 0.0
        elif mode_roll < 0.78:
            # XOR convolutional patch directly inverting inherited pixels underneath
            xor_mask[y0:y1, x0:x1] = np.maximum(xor_mask[y0:y1, x0:x1], patch_m)
        else:
            # Direct screen stamp preserving underlying pixel mosaic
            screen_mask[y0:y1, x0:x1] = np.maximum(screen_mask[y0:y1, x0:x1], patch_m * 0.95)

        # Crisp 1px receptive-field corner ticks (pure databending registration cue, not IDE UI)
        tick = max(4, min(10, bw // 10, bh // 4))
        screen_mask[y0, x0 : x0 + tick] = 1.0
        screen_mask[y0 : y0 + tick, x0] = 1.0
        screen_mask[y1 - 1, x1 - tick : x1] = 1.0
        screen_mask[y1 - tick : y1, x1 - 1] = 1.0

    return _apply_screen_and_xor_on_live_base(
        base_bgr=out,
        screen_mask=screen_mask,
        xor_mask=xor_mask,
        bg_bgr=bg_bgr,
        fg_bgr=fg_bgr,
        edge_chroma=edge_chroma,
        code_color=code_color,
        tint_bgr=(255, 225, 130),
    )


def _layout_diagonal_matrix(
    base_bgr: np.ndarray,
    stream: str,
    heroes: list[str],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    glitch_strength: float,
    edge_chroma: float,
    code_color: str,
    font_size: int | None,
    seed: int,
) -> np.ndarray:
    """Layout 4 (transformer 2017): Intersecting angled diagonal attention ribbons + XOR matrix crossings."""
    h, w = base_bgr.shape[:2]
    rng = np.random.default_rng(seed + 44)
    base_fs = font_size if font_size else max(12, min(18, int(round(h / 24.0))))
    hero_stream = "  ::  ".join(heroes) + "  ;  " + stream

    # Render oversized square canvas so rotated 1-bit ribbons cover every corner cleanly
    diag = int(np.ceil(np.hypot(h, w))) + 32

    def _make_angled_ribbons(angle_deg: float, fs_val: int, num_strips: int, strip_frac: float) -> np.ndarray:
        big = _render_raw_wrapped_stream_mask(diag, diag, hero_stream, font_size=fs_val, rng=rng, row_density=1.0, x_jitter_scale=0.3)
        # Keep strictly distinct ribbon bands along the unrotated y-axis
        keep = np.zeros((diag, diag), dtype=np.float32)
        step = diag / float(max(1, num_strips))
        band_h = max(int(fs_val * 1.5), int(step * strip_frac))
        for k in range(num_strips):
            cy = int((k + 0.5) * step + rng.integers(-int(step * 0.15), int(step * 0.15) + 1))
            y0 = max(0, cy - band_h // 2)
            y1 = min(diag, y0 + band_h)
            keep[y0:y1, :] = 1.0
        banded = big * keep
        M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle_deg, 1.0)
        M[0, 2] += (w - diag) / 2.0
        M[1, 2] += (h - diag) / 2.0
        # INTER_NEAREST keeps crisp aliased 1-bit pixel edges!
        warped = cv2.warpAffine(banded, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0.0)
        return (warped > 0.5).astype(np.float32)

    ribbon_a = _make_angled_ribbons(angle_deg=-19.0, fs_val=int(round(base_fs * 1.25)), num_strips=5, strip_frac=0.40)
    ribbon_b = _make_angled_ribbons(angle_deg=+15.0, fs_val=int(round(base_fs * 1.05)), num_strips=4, strip_frac=0.34)

    # Narrow horizontal attention-head scanline strips
    horiz_full = _render_raw_wrapped_stream_mask(h, w, stream, font_size=base_fs, rng=rng, row_density=1.0)
    horiz_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(3):
        bh = int(rng.integers(max(12, h // 18), max(22, h // 9)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        horiz_mask[y0 : y0 + bh] = horiz_full[y0 : y0 + bh]

    # Intersections between attention ribbons trigger intense XOR matrix interference!
    cross_zone = ((ribbon_a > 0.5) & (ribbon_b > 0.5)) | ((ribbon_a > 0.5) & (horiz_mask > 0.5))
    union_all = np.maximum(np.maximum(ribbon_a, ribbon_b), horiz_mask)
    xor_mask = np.where(cross_zone, 1.0, 0.0).astype(np.float32)
    # Also XOR one of the counter-diagonal ribbons partially for matrix tension
    xor_mask = np.maximum(xor_mask, ribbon_b * 0.9)
    screen_mask = np.clip(union_all - xor_mask, 0.0, 1.0)

    if glitch_strength > 0.0:
        num_tears = max(5, int(14 * glitch_strength))
        for _ in range(num_tears):
            bh = int(rng.integers(2, max(5, h // 26)))
            y0 = int(rng.integers(0, max(1, h - bh)))
            sh = int(rng.integers(-int(w * 0.08 * glitch_strength) - 2, int(w * 0.08 * glitch_strength) + 3))
            screen_mask[y0 : y0 + bh] = np.roll(screen_mask[y0 : y0 + bh], sh, axis=1)
            xor_mask[y0 : y0 + bh] = np.roll(xor_mask[y0 : y0 + bh], sh, axis=1)

    return _apply_screen_and_xor_on_live_base(
        base_bgr=base_bgr,
        screen_mask=screen_mask * 0.95,
        xor_mask=xor_mask,
        bg_bgr=bg_bgr,
        fg_bgr=fg_bgr,
        edge_chroma=min(1.0, edge_chroma * 1.12),
        code_color=code_color,
        tint_bgr=(255, 165, 255),
    )


def _layout_radial_dissolve(
    base_bgr: np.ndarray,
    stream: str,
    heroes: list[str],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
    glitch_strength: float,
    edge_chroma: float,
    code_color: str,
    font_size: int | None,
    seed: int,
) -> np.ndarray:
    """Layout 5 (diffusion 2020 DDPM): Multi-octave stochastic noise-field 3-scale code precipitation."""
    h, w = base_bgr.shape[:2]
    rng = np.random.default_rng(seed + 55)
    base_fs = font_size if font_size else max(11, min(16, int(round(h / 26.0))))

    # Multi-octave smooth Gaussian noise field (echoing DDPM forward/reverse noise diffusion)
    n1 = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), max(8.0, min(h, w) * 0.045))
    n2 = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), max(3.0, min(h, w) * 0.015))
    noise = 0.65 * n1 + 0.35 * n2
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)

    # Radial envelope (pulls larger equation bursts toward organic center/off-center epicenters)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * (0.45 + 0.10 * float(rng.random())), h * (0.45 + 0.10 * float(rng.random()))
    rad = np.sqrt(((xx - cx) / max(1.0, w * 0.55)) ** 2 + ((yy - cy) / max(1.0, h * 0.65)) ** 2)
    rad_field = np.clip(0.55 * noise + 0.45 * (1.0 - np.clip(rad, 0.0, 1.0)), 0.0, 1.0)

    bayer = np.tile(_BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    d_field = rad_field + (bayer - 0.5) * 0.14

    # 3 radically different font scales precipitating out of noise clusters
    hero_stream = "  ::  ".join(heroes) + "  ;;  " + stream
    m_small = _render_raw_wrapped_stream_mask(h, w, stream, font_size=max(9, int(round(base_fs * 0.80))), rng=rng, row_density=0.90)
    m_mid = _render_raw_wrapped_stream_mask(h, w, hero_stream, font_size=int(round(base_fs * 1.25)), rng=rng, row_density=0.90)

    # Scale 3: Huge hero Diffusion equations stamped at organic noise peaks
    hero_canvas = Image.new("L", (w, h), 0)
    hdraw = ImageDraw.Draw(hero_canvas)
    hdraw.fontmode = "1"
    big_fs = max(18, min(32, int(round(h / 13.5))))
    big_font = _load_font(big_fs)
    num_bursts = max(4, min(8, h // 75 + 2))
    for k in range(num_bursts):
        frag = heroes[k % len(heroes)]
        by = int(rng.integers(max(4, h // 12), max(8, h - big_fs - 4)))
        bx = int(rng.integers(-int(w * 0.08), max(1, int(w * 0.62))))
        hdraw.text((bx, by), frag, fill=255, font=big_font)
    m_hero = (np.asarray(hero_canvas, dtype=np.float32) > 127.0).astype(np.float32)
    if glitch_strength > 0.0:
        m_hero = apply_text_glitch(m_hero, strength=min(1.0, glitch_strength * 1.15), seed=seed + 303)

    # Combine 3 scales across noise tiers while leaving plenty of live inherited `base_bgr` visible
    low_blobs = ((d_field >= 0.34) & (d_field < 0.56)).astype(np.float32)
    mid_blobs = (d_field >= 0.56).astype(np.float32)

    screen_mask = np.maximum(m_small * low_blobs * 0.72, m_mid * mid_blobs * 0.92)
    xor_mask = m_hero

    # Fine stochastic micro-pixel noise scatter across masks
    scatter_drop = (rng.random((h, w)) < (0.14 * max(0.2, glitch_strength))).astype(np.float32)
    screen_mask *= 1.0 - scatter_drop * 0.65

    return _apply_screen_and_xor_on_live_base(
        base_bgr=base_bgr,
        screen_mask=screen_mask,
        xor_mask=xor_mask,
        bg_bgr=bg_bgr,
        fg_bgr=fg_bgr,
        edge_chroma=edge_chroma,
        code_color=code_color,
        tint_bgr=(155, 255, 235),
    )


def render_bsod_code_finale(
    ghost_bgr: np.ndarray | None = None,
    height: int = 768,
    width: int = 1024,
    preset: str = "genesis",
    code_file: str | None = None,
    layout: str = "auto",
    code_color: str = "mono",
    composite_mode: str = "screen",
    ghost_strength: float = 0.85,
    glitch_strength: float = 0.65,
    edge_chroma: float = 0.80,
    font_size: int | None = None,
    bg_hex: str = DEFAULT_BG_HEX,
    fg_hex: str = DEFAULT_FG_HEX,
    chromatic_shift: int = 1,
    coverage: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Directly inherit the preceding `code_level=1.00` coded frame and composite landmark AI code.

    Keeps the inherited `ghost_bgr` (`base_bgr`) LIVE at full visual clarity and overlays raw
    format-free AI code using the requested layout (`stream-tear` #1 or `radial-dissolve` #5
    in v13, with legacy layouts preserved for backward compatibility).

    `coverage` in [0.0, 1.0] enables monotonic, zero-cut progressive growth of the AI code
    directly on top of `ghost_bgr` (0.0 = exact `ghost_bgr`, 1.0 = full AI code takeover).
    """
    if code_color not in ("mono", "syntax"):
        raise ValueError(f"Unsupported code_color: {code_color}")

    bg_bgr = hex_to_bgr(bg_hex)
    fg_bgr = hex_to_bgr(fg_hex)

    if ghost_bgr is not None:
        base_bgr = ghost_bgr.copy()
    else:
        base_bgr = np.zeros((int(height), int(width), 3), dtype=np.uint8)
        base_bgr[:] = bg_bgr

    cov = float(np.clip(coverage, 0.0, 1.0))
    if cov <= 0.0:
        return base_bgr

    stream, heroes, default_layout = build_raw_code_stream(preset=preset, code_file=code_file, seed=seed)
    resolved_layout = default_layout if layout == "auto" else layout
    if resolved_layout not in FINALE_LAYOUTS:
        raise ValueError(f"Unsupported finale layout: {resolved_layout}. Choose from {FINALE_LAYOUTS}")

    # Scale default font cleanly by height so ultra-wide (3:1..15:1) media walls remain sharp & legible
    h_img, w_img = base_bgr.shape[:2]
    eff_font = font_size
    if eff_font is None and (w_img / max(1.0, float(h_img))) >= 2.2:
        eff_font = max(12, min(20, int(round(h_img / 26.0))))

    g_keep = float(np.clip(ghost_strength, 0.20, 1.0))
    if g_keep < 0.75 and ghost_bgr is not None:
        bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
        base_bgr = np.clip(
            bg_arr * (1.0 - g_keep) + base_bgr.astype(np.float32) * g_keep, 0, 255
        ).astype(np.uint8)

    gl = float(np.clip(glitch_strength, 0.0, 1.0))
    ec = float(np.clip(edge_chroma, 0.0, 1.0))

    if resolved_layout == "stream-tear":
        full_out = _layout_stream_tear(base_bgr, stream, heroes, bg_bgr, fg_bgr, gl, ec, code_color, eff_font, seed)
    elif resolved_layout == "edge-cascade":
        full_out = _layout_edge_cascade(base_bgr, stream, heroes, bg_bgr, fg_bgr, gl, ec, code_color, eff_font, seed)
    elif resolved_layout == "block-patch":
        full_out = _layout_block_patch(base_bgr, stream, heroes, bg_bgr, fg_bgr, gl, ec, code_color, eff_font, seed)
    elif resolved_layout == "diagonal-matrix":
        full_out = _layout_diagonal_matrix(base_bgr, stream, heroes, bg_bgr, fg_bgr, gl, ec, code_color, eff_font, seed)
    else:
        full_out = _layout_radial_dissolve(base_bgr, stream, heroes, bg_bgr, fg_bgr, gl, ec, code_color, eff_font, seed)

    if cov >= 0.999:
        return full_out

    # Monotonic 1-bit layout-matched reveal field so Act 3 grows organically out of Act 2 with zero cuts!
    rng_cov = np.random.default_rng(seed + 7717)
    if resolved_layout == "radial-dissolve":
        yy, xx = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
        rad = np.hypot((xx - w_img * 0.5) / max(1.0, w_img * 0.5), (yy - h_img * 0.5) / max(1.0, h_img * 0.5))
        rad_n = np.clip(rad / 1.42, 0.0, 1.0)
        coarse = rng_cov.random((max(4, h_img // 28), max(4, w_img // 28))).astype(np.float32)
        noise = cv2.resize(coarse, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
        reveal_field = np.clip(rad_n * 0.52 + noise * 0.48, 0.0, 1.0)
    else:
        # #1 stream-tear: crisp horizontal memory-stride bands & line segments locking in across full width
        band_h = max(8, h_img // 28)
        n_bands = max(2, h_img // band_h + 1)
        band_order = rng_cov.random((n_bands, max(6, w_img // 84))).astype(np.float32)
        reveal_field = cv2.resize(band_order, (w_img, h_img), interpolation=cv2.INTER_NEAREST)

    mask = reveal_field <= cov
    out = base_bgr.copy()
    out[mask] = full_out[mask]
    return out
