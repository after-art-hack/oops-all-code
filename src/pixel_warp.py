"""2D structural distortion & kinetic warp-spike engine for BSOD -> Pixel-ASCII transitions.

All warps use pure OpenCV (`cv2.remap` with `INTER_NEAREST`) + NumPy so 1-bit pixels and ASCII
glyphs stay razor-sharp (zero bilinear blur) while dramatically bending, smearing, twisting, or
shattering the silhouette during mid-transition motion beats.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.render import DEFAULT_BG_HEX, hex_to_bgr


WARP_STYLES: tuple[str, ...] = (
    "combo",
    "wave-shear",
    "pixel-stretch",
    "vortex-buckle",
    "slit-shatter",
)


def _remap_nearest(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, bg_bgr: tuple[int, ...]) -> np.ndarray:
    """Remap with crisp nearest-neighbor pixel preservation and horizontal CRT wrap-around."""
    h, w = img.shape[:2]
    mx = np.mod(map_x, float(w)).astype(np.float32)
    my = np.clip(map_y, 0.0, float(h - 1)).astype(np.float32)
    bv = int(bg_bgr[0]) if img.ndim == 2 else tuple(int(c) for c in bg_bgr)
    return cv2.remap(
        img,
        mx,
        my,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bv,
    )


def _warp_wave_shear(
    bgr: np.ndarray,
    s: float,
    bg_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Multi-frequency CRT sync-loss wave buckling + abrupt horizontal phase jumps."""
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y_norm = yy / max(1.0, float(h))
    x_norm = xx / max(1.0, float(w))

    # Sweeping non-linear S-curve + harmonic ripple
    ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
    ph3 = float(rng.uniform(0.0, 2.0 * np.pi))
    dx = (
        (w * 0.075 * s) * np.sin(2.0 * np.pi * (1.4 * y_norm) + ph1)
        + (w * 0.035 * s) * np.sin(2.0 * np.pi * (4.3 * y_norm + 0.6 * x_norm) + ph2)
    )
    dy = (h * 0.045 * s) * np.sin(2.0 * np.pi * (1.8 * x_norm + 0.4 * y_norm) + ph3)

    # Abrupt horizontal sync-loss phase jumps (classic CRT vertical-hold collapse)
    num_jumps = max(5, int(11 * s))
    jump_shift = np.zeros((h, 1), dtype=np.float32)
    for _ in range(num_jumps):
        y0 = int(rng.integers(0, max(1, h - 8)))
        bh = int(rng.integers(max(4, h // 48), max(12, h // 10)))
        y1 = min(h, y0 + bh)
        mag = float(rng.uniform(-w * 0.14 * s, w * 0.14 * s))
        jump_shift[y0:y1, 0] += mag

    map_x = xx + dx + jump_shift
    map_y = yy + dy
    return _remap_nearest(bgr, map_x, map_y, bg_bgr)


def _warp_pixel_stretch(
    bgr: np.ndarray,
    s: float,
    bg_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Datamosh / pixel-sort directional streaking of high-energy foreground BSOD pixels."""
    h, w = bgr.shape[:2]
    out = bgr.copy()
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    fg_e = np.clip(np.linalg.norm(out.astype(np.float32) - bg_arr, axis=2) / 300.0, 0.0, 1.0)

    # Row weights favor active wires/tree/pylon rows
    row_w = fg_e.mean(axis=1) + 0.02
    row_p = row_w / row_w.sum()

    num_streaks = max(16, int((h / 11.0) * (0.5 + 1.1 * s)))
    bh_lo = max(2, h // 140)
    bh_hi = max(bh_lo + 2, int(h * 0.028 * s) + 4)
    span_lo = max(12, int(w * 0.06 * s))
    span_hi = max(span_lo + 8, int(w * 0.30 * s) + 12)
    for _ in range(num_streaks):
        y0 = int(rng.choice(h, p=row_p))
        bh = int(rng.integers(bh_lo, bh_hi))
        y1 = min(h, y0 + bh)

        # Find bright foreground anchor pixels inside this strip
        band_e = fg_e[y0:y1].max(axis=0)
        hot_xs = np.flatnonzero(band_e > 0.30)
        if hot_xs.size == 0:
            continue

        anchor_x = int(rng.choice(hot_xs))
        direction = 1 if rng.random() < 0.58 else -1
        span = int(rng.integers(span_lo, span_hi))

        # Stagger each row slightly inside the band for organic liquid/datamosh streak edges
        for ry in range(y0, y1):
            jitter_span = max(8, span + int(rng.integers(-span // 4, span // 4 + 1)))
            ax = int(np.clip(anchor_x + int(rng.integers(-3, 4)), 0, w - 1))
            if direction > 0:
                x_end = min(w, ax + jitter_span)
                if x_end > ax + 2:
                    # Repeat small 3-6px source sample so chroma texture smears cleanly
                    src_w = min(int(rng.integers(2, 6)), w - ax)
                    src_tile = out[ry, ax : ax + src_w]
                    reps = (x_end - ax + src_w - 1) // src_w
                    out[ry, ax:x_end] = np.tile(src_tile, (reps, 1))[: x_end - ax]
            else:
                x_start = max(0, ax - jitter_span)
                if ax > x_start + 2:
                    src_w = min(int(rng.integers(2, 6)), ax + 1)
                    src_tile = out[ry, ax - src_w + 1 : ax + 1]
                    reps = (ax - x_start + src_w - 1) // src_w
                    out[ry, x_start:ax] = np.tile(src_tile, (reps, 1))[: ax - x_start]

    # Subtle diagonal shear so stretched streaks feel kinetically propelled
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shear_dx = (w * 0.045 * s) * np.sin(2.0 * np.pi * (yy / max(1.0, float(h))) * 1.1)
    return _remap_nearest(out, xx + shear_dx, yy, bg_bgr)


def _warp_vortex_buckle(
    bgr: np.ndarray,
    s: float,
    bg_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Localized non-linear swirl + pinch/bulge lens buckling combined with macro-block fracture."""
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx.copy()
    map_y = yy.copy()

    # Place 2-3 localized spatial distortion epicenters across the frame
    num_centers = 2 if s < 0.70 else 3
    max_dim = float(max(h, w))
    for k in range(num_centers):
        cx = float(rng.uniform(0.18 * w, 0.82 * w))
        cy = float(rng.uniform(0.18 * h, 0.82 * h))
        rad_max = float(rng.uniform(0.24 * max_dim, 0.42 * max_dim))

        rx = map_x - cx
        ry = map_y - cy
        dist = np.sqrt(rx * rx + ry * ry) + 1e-5
        inside = dist < rad_max
        if not np.any(inside):
            continue

        falloff = np.zeros_like(dist)
        falloff[inside] = (1.0 - dist[inside] / rad_max) ** 1.65

        # Alternating swirl direction + radial pinch/bulge
        spin_dir = 1.0 if (k % 2 == 0) else -1.0
        angle = spin_dir * (1.25 * s) * falloff
        radial_pull = 1.0 + (0.38 * s * (1.0 if k % 2 == 0 else -0.75)) * falloff

        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        nx = cx + (rx * cos_a - ry * sin_a) * radial_pull
        ny = cy + (rx * sin_a + ry * cos_a) * radial_pull
        map_x[inside] = nx[inside]
        map_y[inside] = ny[inside]

    warped = _remap_nearest(bgr, map_x, map_y, bg_bgr)

    # Heavy displaced macro-blocks shattering off the buckled geometry
    num_blocks = max(6, int(14 * s))
    for _ in range(num_blocks):
        bh = int(rng.integers(max(10, h // 18), max(20, h // 7)))
        bw = int(rng.integers(max(24, w // 12), max(48, w // 4)))
        sy0 = int(rng.integers(0, max(1, h - bh)))
        sx0 = int(rng.integers(0, max(1, w - bw)))
        dx = int(rng.integers(-int(w * 0.10 * s) - 4, int(w * 0.10 * s) + 5))
        dy = int(rng.integers(-int(h * 0.05 * s) - 2, int(h * 0.05 * s) + 3))
        ty0 = max(0, min(h - bh, sy0 + dy))
        tx0 = max(0, min(w - bw, sx0 + dx))
        warped[ty0 : ty0 + bh, tx0 : tx0 + bw] = warped[sy0 : sy0 + bh, sx0 : sx0 + bw]

    return warped


def _warp_slit_shatter(
    bgr: np.ndarray,
    s: float,
    bg_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Slit-scan vertical & horizontal staircase displacement + CRT deflection-coil reversals."""
    h, w = bgr.shape[:2]
    out = bgr.copy()

    # 1. Vertical slit-scan strips with stepped cumulative wave displacement
    x = 0
    step_idx = 0
    while x < w:
        sw = int(rng.integers(max(6, w // 95), max(14, w // 36)))
        x1 = min(w, x + sw)
        v_shift = int(
            round(
                (h * 0.075 * s) * np.sin(step_idx * 0.65)
                + rng.integers(-int(h * 0.055 * s) - 1, int(h * 0.055 * s) + 2)
            )
        )
        if v_shift != 0:
            out[:, x:x1] = np.roll(out[:, x:x1], v_shift, axis=0)
        x = x1
        step_idx += 1

    # 2. Horizontal slit bands with jagged staircase shearing
    y = 0
    row_idx = 0
    while y < h:
        sh = int(rng.integers(max(5, h // 48), max(12, h // 18)))
        y1 = min(h, y + sh)
        h_shift = int(
            round(
                (w * 0.095 * s) * np.cos(row_idx * 0.55)
                + rng.integers(-int(w * 0.065 * s) - 2, int(w * 0.065 * s) + 3)
            )
        )
        if h_shift != 0:
            out[y:y1, :] = np.roll(out[y:y1, :], h_shift, axis=1)
        y = y1
        row_idx += 1

    # 3. 2-4 narrow CRT deflection-coil horizontal mirror reversals
    num_flips = max(2, int(4 * s))
    for _ in range(num_flips):
        fh = int(rng.integers(max(6, h // 40), max(14, h // 14)))
        y0 = int(rng.integers(0, max(1, h - fh)))
        out[y0 : y0 + fh] = out[y0 : y0 + fh, ::-1]

    return out


def warp_bsod_geometry(
    bgr: np.ndarray,
    strength: float = 0.80,
    style: str = "combo",
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> np.ndarray:
    """Apply Pre-ASCII structural 2D spatial distortion to a BSOD Chroma frame."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return bgr.copy()
    if style not in WARP_STYLES:
        raise ValueError(f"Unsupported warp style: {style}. Choose from {WARP_STYLES}")

    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 911)

    if style == "wave-shear":
        return _warp_wave_shear(bgr, s, bg_bgr, rng)
    if style == "pixel-stretch":
        return _warp_pixel_stretch(bgr, s, bg_bgr, rng)
    if style == "vortex-buckle":
        return _warp_vortex_buckle(bgr, s, bg_bgr, rng)
    if style == "slit-shatter":
        return _warp_slit_shatter(bgr, s, bg_bgr, rng)

    # Default 'combo': Wave-Shear + Datamosh Pixel-Stretch + Localized Vortex Buckle
    step1 = _warp_wave_shear(bgr, s * 0.82, bg_bgr, rng)
    step2 = _warp_pixel_stretch(step1, s * 0.72, bg_bgr, rng)
    step3 = _warp_vortex_buckle(step2, s * 0.58, bg_bgr, rng)
    return step3


def warp_ascii_chromatic_finish(
    bgr: np.ndarray,
    strength: float = 0.55,
    style: str = "combo",
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> np.ndarray:
    """Post-ASCII kinetic finish: differential R/G/B channel warp & sync-loss smear on rendered glyphs."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 1103)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y_norm = yy / max(1.0, float(h))
    ph = float(rng.uniform(0.0, 2.0 * np.pi))

    # Crisp horizontal sync ripple + abrupt micro-band shears on the rendered ASCII characters
    base_dx = (w * 0.022 * s) * np.sin(2.0 * np.pi * (2.6 * y_norm) + ph)
    num_tears = max(5, int(14 * s))
    for _ in range(num_tears):
        y0 = int(rng.integers(0, max(1, h - 6)))
        bh = int(rng.integers(2, max(6, h // 24)))
        y1 = min(h, y0 + bh)
        base_dx[y0:y1, :] += float(rng.uniform(-w * 0.045 * s, w * 0.045 * s))

    base_dy = (h * 0.012 * s) * np.sin(2.0 * np.pi * (xx / max(1.0, float(w))) * 2.0 + ph)

    # Channel-differential displacement splits warped glyphs into electric cyan/green/magenta trails
    ch_b = _remap_nearest(bgr[:, :, 0], xx + base_dx * 0.55 - 2.5 * s, yy + base_dy * 0.7, (bg_bgr[0],))
    ch_g = _remap_nearest(bgr[:, :, 1], xx + base_dx * 1.00, yy + base_dy * 1.0, (bg_bgr[1],))
    ch_r = _remap_nearest(bgr[:, :, 2], xx + base_dx * 1.48 + 2.5 * s, yy + base_dy * 1.2, (bg_bgr[2],))

    out = np.stack([ch_b, ch_g, ch_r], axis=-1)

    # Extra directional smear burst when style is pixel-stretch or combo
    if style in ("pixel-stretch", "combo") and s >= 0.35:
        out = _warp_pixel_stretch(out, s * 0.38, bg_bgr, rng)

    return out


def compute_optical_flow(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
    """Compute dense 2D Farneback optical flow (H, W, 2) from prev_bgr -> curr_bgr."""
    h, w = curr_bgr.shape[:2]
    # Compute at half resolution when >640px wide for fast, clean motion-vector fields
    scale = 0.5 if w > 640 else 1.0
    if scale < 1.0:
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        g1 = cv2.cvtColor(cv2.resize(prev_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(curr_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    else:
        g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    flow_small = cv2.calcOpticalFlowFarneback(
        g1,
        g2,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    if scale < 1.0:
        flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR) / scale
    else:
        flow = flow_small
    return flow.astype(np.float32)


def _build_localized_fracture_mask(
    h: int,
    w: int,
    edge_lock: np.ndarray | None,
    locality: float,
    mb: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a crisp boolean mask restricting warp/datamosh strictly to edge zones & narrow pockets.

    `locality` in (0.0, 1.0]:
      - 0.22..0.38: tasteful edge-hugging macroblocks + 2-4 narrow fracture pockets (~18-38% area)
      - >= 0.99: full-frame mask (backward-compatible legacy behavior)
    """
    loc = float(np.clip(locality, 0.05, 1.0))
    if loc >= 0.99:
        return np.ones((h, w), dtype=bool)

    gh, gw = max(2, h // mb), max(2, w // mb)
    mask_grid = np.zeros((gh, gw), dtype=bool)

    # 1. Edge-hugging macroblocks (concentrated on strongest detected structural edges!)
    if edge_lock is not None and edge_lock.shape[:2] == (h, w):
        e_grid = cv2.resize(edge_lock.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        # Keep top edge blocks modulated with stochastic block selection so it feels organic, not uniform
        e_norm = e_grid / (float(np.percentile(e_grid, 95)) + 1e-4)
        e_norm = np.clip(e_norm, 0.0, 1.0)
        # Dilate edges by 1 block sparsely so datamosh drags right off object contours
        e_dil = cv2.dilate(e_norm, np.ones((3, 3), dtype=np.float32))
        rand_g = rng.random((gh, gw)).astype(np.float32)
        score = e_norm * 0.55 + e_dil * 0.25 + rand_g * 0.20
        thresh = float(np.clip(0.84 - 0.56 * loc, 0.28, 0.80))
        mask_grid |= (score > thresh) & (e_dil > 0.16)
    else:
        rand_g = rng.random((gh, gw)).astype(np.float32)
        mask_grid |= rand_g > (1.0 - loc * 0.65)

    # 2. 2-4 narrow localized horizontal fracture pockets (never full-width mush!)
    num_pockets = max(2, int(round(2 + 4 * loc)))
    for _ in range(num_pockets):
        ph = int(rng.integers(1, max(2, min(4, gh // 6 + 1))))
        pw = int(rng.integers(max(2, gw // 6), max(4, int(gw * (0.24 + 0.26 * loc)))))
        py0 = int(rng.integers(0, max(1, gh - ph)))
        px0 = int(rng.integers(0, max(1, gw - pw)))
        mask_grid[py0 : py0 + ph, px0 : px0 + pw] = True

    mask_full = cv2.resize(mask_grid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask_full


def apply_localized_warp(
    bgr: np.ndarray,
    strength: float = 0.70,
    style: str = "pixel-stretch",
    edge_lock: np.ndarray | None = None,
    locality: float = 0.32,
    anchor_mask: np.ndarray | None = None,
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> np.ndarray:
    """Apply clean B (pixel-stretch) or D (slit-shatter) warp ONLY inside semantic/localized zones."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return bgr.copy()
    h, w = bgr.shape[:2]
    if anchor_mask is not None and anchor_mask.shape[:2] == (h, w):
        active_mask = anchor_mask.astype(bool)
    else:
        mb = max(10, min(24, min(h, w) // 24))
        rng = np.random.default_rng(seed + 1409)
        active_mask = _build_localized_fracture_mask(h, w, edge_lock, locality=locality, mb=mb, rng=rng)

    fallback_style = style if style in ("pixel-stretch", "slit-shatter") else "pixel-stretch"
    warped = warp_bsod_geometry(bgr, strength=s * 0.72, style=fallback_style, bg_hex=bg_hex, seed=seed)
    out = bgr.copy()
    out[active_mask] = warped[active_mask]
    return out


def apply_optical_flow_datamosh(
    curr_bgr: np.ndarray,
    prev_rendered_bgr: np.ndarray | None,
    flow: np.ndarray | None = None,
    strength: float = 0.80,
    style: str = "pixel-stretch",
    edge_lock: np.ndarray | None = None,
    locality: float = 0.35,
    anchor_mask: np.ndarray | None = None,
    preserve_natural_color: bool = False,
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> np.ndarray:
    """Apply surgical, non-exploding MPEG P-frame Datamoshing paired with B (pixel-stretch) or D (slit-shatter).

    When `anchor_mask` is supplied (v14 Level 1: strict 10-18% semantic zone cap), restricts ALL
    P-frame block motion, smears, and B/D warps strictly inside `anchor_mask`, keeping 82-90% of
    the frame untouched. When `preserve_natural_color=True`, eliminates artificial neon rainbow
    channel shifts for authentic true-color cinema datamosh.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return curr_bgr.copy()

    bg_bgr = hex_to_bgr(bg_hex)
    h, w = curr_bgr.shape[:2]
    mb = max(10, min(20, min(h, w) // 26))
    rng = np.random.default_rng(seed + 1409)
    if anchor_mask is not None and anchor_mask.shape[:2] == (h, w):
        active_mask = anchor_mask.astype(bool)
    else:
        active_mask = _build_localized_fracture_mask(h, w, edge_lock, locality=locality, mb=mb, rng=rng)

    if prev_rendered_bgr is None or prev_rendered_bgr.shape != curr_bgr.shape:
        fallback_style = style if style in ("pixel-stretch", "slit-shatter") else "pixel-stretch"
        warped = warp_bsod_geometry(curr_bgr, strength=s * 0.72, style=fallback_style, bg_hex=bg_hex, seed=seed)
        out = curr_bgr.copy()
        out[active_mask] = warped[active_mask]
        return out

    if flow is None:
        flow = compute_optical_flow(prev_rendered_bgr, curr_bgr)

    fx = flow[:, :, 0]
    fy = flow[:, :, 1]

    # Quantize flow onto crisp MPEG macroblocks (16x16 style)
    gh, gw = max(2, h // mb), max(2, w // mb)
    fx_mb = cv2.resize(cv2.resize(fx, (gw, gh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
    fy_mb = cv2.resize(cv2.resize(fy, (gw, gh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
    mag_mb = np.sqrt(fx_mb * fx_mb + fy_mb * fy_mb)

    # For locked fixed-camera shots, inject restrained directional codec vectors (bounded, never chaotic)
    if float(np.percentile(mag_mb, 90)) < 0.35:
        yy_g, xx_g = np.mgrid[0:gh, 0:gw].astype(np.float32)
        dir_sign = 1.0 if (seed % 2 == 0) else -1.0
        fx_grid = dir_sign * (5.0 + 9.0 * s) * (0.60 + 0.40 * np.sin(2.0 * np.pi * yy_g / max(1.0, gh / 2.2)))
        fy_grid = (2.0 * s) * np.cos(2.0 * np.pi * xx_g / max(1.0, gw / 1.8))
        fx_mb = cv2.resize(fx_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        fy_mb = cv2.resize(fy_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mag_mb = np.sqrt(fx_mb * fx_mb + fy_mb * fy_mb)

    # 1. Bounded P-frame macroblock advection (crisp visible codec shift strictly inside semantic zone!)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    max_shift = max(10.0, min(38.0, w * 0.032))
    dx_clamped = np.clip(fx_mb * (1.6 + 2.2 * s), -max_shift, max_shift)
    dy_clamped = np.clip(fy_mb * (1.2 + 1.6 * s), -max_shift * 0.5, max_shift * 0.5)
    advected = _remap_nearest(prev_rendered_bgr, xx - dx_clamped, yy - dy_clamped, bg_bgr)
    if s >= 0.45:
        advected = _remap_nearest(advected, xx - dx_clamped * 0.75, yy - dy_clamped * 0.75, bg_bgr)

    # 2. Compose P-frame advected blocks STRICTLY inside `active_mask`
    block_rand = cv2.resize(rng.random((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    motion_norm = np.clip(mag_mb / (float(np.percentile(mag_mb, 80)) + 0.4), 0.0, 1.0)
    mosh_score = motion_norm * 0.55 + block_rand * 0.45
    mosh_mask = active_mask & (mosh_score > (0.42 - 0.20 * s))

    moshed = curr_bgr.copy()
    moshed[mosh_mask] = advected[mosh_mask]

    # Option A color discipline: ONLY apply subtle 1-2px blue/cyan micro-shift when NOT preserving natural film!
    if not preserve_natural_color:
        chroma_shift = max(1, int(round(3 * s)))
        adv_b = np.roll(advected[:, :, 0], -chroma_shift, axis=1)
        adv_g = advected[:, :, 1]
        adv_r = np.roll(advected[:, :, 2], chroma_shift, axis=1)
        adv_chroma = np.stack([adv_b, adv_g, adv_r], axis=-1)
        chroma_mask = active_mask & (mosh_score > (0.78 - 0.16 * s))
        moshed[chroma_mask] = adv_chroma[chroma_mask]

    # 3. Short, surgical micro-smear ribbons STRICTLY clipped inside `active_mask` (never giant bars!)
    active_rows = np.where(active_mask.any(axis=1))[0]
    num_ribbons = max(2, int(round(5 * s)))
    if active_rows.size > 0:
        for _ in range(num_ribbons):
            ch = max(3, min(mb, int(rng.integers(4, max(6, mb)))))
            y0 = int(active_rows[int(rng.integers(0, active_rows.size))])
            y0 = max(0, min(h - ch, y0))
            y1 = min(h, y0 + ch)
            row_xs = np.where(active_mask[y0])[0]
            if row_xs.size < 4:
                continue
            x_anchor = int(row_xs[int(rng.integers(0, row_xs.size))])
            # Short crisp smear (max 4-7% of width) clipped strictly to `active_mask`!
            span = int(rng.integers(max(mb, w // 40), max(mb * 2, int(w * (0.04 + 0.04 * s)))))
            local_fx = float(np.median(fx_mb[y0:y1, x_anchor]))
            strip = moshed[y0:y1, x_anchor : min(w, x_anchor + 1)]
            if local_fx >= 0:
                x1 = min(w, x_anchor + span)
                sub_m = active_mask[y0:y1, x_anchor:x1]
                tiled = np.tile(strip, (1, x1 - x_anchor, 1))
                moshed[y0:y1, x_anchor:x1][sub_m] = tiled[sub_m]
            else:
                x0 = max(0, x_anchor - span)
                sub_m = active_mask[y0:y1, x0:x_anchor]
                tiled = np.tile(strip, (1, x_anchor - x0, 1))
                moshed[y0:y1, x0:x_anchor][sub_m] = tiled[sub_m]

    # 4. Layer restrained B (pixel-stretch) or D (slit-shatter) strictly inside `active_mask`
    if style == "slit-shatter":
        styled = _warp_slit_shatter(moshed, s * 0.42, bg_bgr, rng)
    else:
        styled = _warp_pixel_stretch(moshed, s * 0.36, bg_bgr, rng)

    out = curr_bgr.copy()
    out[active_mask] = styled[active_mask]
    return out
