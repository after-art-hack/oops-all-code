"""Deep 2D particle-physics flying-code finale engine (Candidate A for v12).

Implements Storyboard Frames G and H with zero cross-lines and pure 1-bit crispness:
  1. Frame G (`render_form_scatter_sequence`):
     The warped code-ified silhouette does NOT stay frozen in place — active cells detach
     progressively (edge-first + spatially coherent wave) into living 1-bit character particles
     driven by outward warp shear + optional video optical-flow momentum, erasing the
     underlying silhouette cleanly to pure `#0132D5` BSOD blue while bridging seamlessly into H.
  2. Frame H (`render_particle_finale_sequence`):
     - Beat 1: Rapid, edge-to-edge dense AI code fill in layout #1 (`stream-tear`) or
       #5 (`radial-dissolve`), zero diagonal cross-lines.
     - Beat 2: Cohesive code-token clusters + 3-layer depth-parallax (`z = 0.42 / 0.72 / 1.00`)
       staggered lift-off with cubic ease-in upward buoyancy, 2D curl-like turbulent wind drift,
       selective phosphor trails on foreground hero shards, and graceful mid-flight dispersion
       (tokens stay semi-readable as they lift, then break into shimmering single glyphs!).
     - Beat 3: Pure 1-bit stochastic flicker & glyph-erosion evaporation into 100% pure
       `#0132D5` BSOD blue on the closing frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.ai_code_corpus import build_raw_code_stream
from src.fonts import load_monospace_font
from src.render import DEFAULT_BG_HEX, hex_to_bgr


_EROSION_TINY = (".", ":", "'", "`", "-")
_MUTATION_CHARS = list("0123456789ABCDEF{}[]<>:=+-*/|!?#$%&")


def _prebuild_glyph_atlas(
    chars: list[str],
    font_size: int,
) -> dict[str, tuple[np.ndarray, int, int]]:
    """Pre-render crisp 1-bit boolean masks for every glyph at `font_size`."""
    font = load_monospace_font(font_size)
    atlas: dict[str, tuple[np.ndarray, int, int]] = {}
    pad_w = max(font_size + 4, int(round(font_size * 1.15)))
    pad_h = max(font_size + 4, int(round(font_size * 1.35)))
    for ch in set(chars):
        if not ch or ch == " ":
            continue
        img = Image.new("L", (pad_w, pad_h), 0)
        draw = ImageDraw.Draw(img)
        draw.fontmode = "1"
        draw.text((1, 1), ch, fill=255, font=font)
        arr = np.asarray(img, dtype=np.uint8) > 127
        ys, xs = np.where(arr)
        if ys.size == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = arr[y0:y1, x0:x1]
        atlas[ch] = (crop, x0, y0)
    return atlas


def _blit_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
    color_bgr: tuple[int, int, int],
) -> None:
    """Fast bounds-clipped 1-bit glyph blit onto a BGR uint8 canvas."""
    ch, cw = mask.shape
    h, w = canvas.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + cw)
    y1 = min(h, y + ch)
    if x0 >= x1 or y0 >= y1:
        return
    sub_mask = mask[y0 - y : y1 - y, x0 - x : x1 - x]
    roi = canvas[y0:y1, x0:x1]
    roi[sub_mask] = color_bgr


def _smooth_2d_field(h: int, w: int, rng: np.random.Generator, freq_div: int = 96) -> np.ndarray:
    """Create a smooth normalized [0, 1] 2D low-frequency field for organic wave release."""
    gh = max(4, h // freq_div)
    gw = max(4, w // freq_div)
    coarse = rng.random((gh, gw)).astype(np.float32)
    smooth = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = float(smooth.min()), float(smooth.max())
    if hi - lo < 1e-5:
        return np.full((h, w), 0.5, dtype=np.float32)
    return np.clip((smooth - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class _FormParticle:
    x0: float
    y0: float
    cell_x: int
    cell_y: int
    cell_w: int
    cell_h: int
    vx: float
    vy: float
    detach_t: float
    fade_t: float
    phase: float
    char: str
    color_bgr: tuple[int, int, int]
    layer: int


def render_form_scatter_sequence(
    warped_code_bgr: np.ndarray,
    num_frames: int = 18,
    flow: np.ndarray | None = None,
    cell_size: int = 10,
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> list[np.ndarray]:
    """Frame G: Active warped silhouette shatters into flying code particles & erases itself.

    Every active foreground cell detaches at a spatially coherent trigger time `detach_t`,
    erasing its static patch to pure `#0132D5` while launching a crisp 1-bit code particle
    outward/upward with warp shear + optional optical-flow velocity. Particles stay alive
    through the final frame so Frame H's dense fill seamlessly inherits the swirling field.
    """
    n_frames = max(2, int(num_frames))
    h, w = warped_code_bgr.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    rng = np.random.default_rng(seed + 2201)

    ch = max(7, int(cell_size))
    cw = max(6, int(round(ch * 0.68)))
    rows = max(1, h // ch)
    cols = max(1, w // cw)

    diff = np.linalg.norm(warped_code_bgr.astype(np.float32) - bg_arr, axis=2)
    active_bin = (diff > 26.0).astype(np.uint8)
    dist_inside = cv2.distanceTransform(active_bin, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = max(1.0, float(dist_inside.max()))
    core_norm = np.clip(dist_inside / max_dist, 0.0, 1.0)
    noise_field = _smooth_2d_field(h, w, rng, freq_div=88)

    base_font = max(10, int(round(ch * 1.15)))
    atlases = [
        _prebuild_glyph_atlas(_MUTATION_CHARS + list(_EROSION_TINY), base_font),
        _prebuild_glyph_atlas(_MUTATION_CHARS + list(_EROSION_TINY), base_font + 3),
    ]

    particles: list[_FormParticle] = []
    for r in range(rows):
        y0 = r * ch
        y1 = min(h, y0 + ch)
        for c in range(cols):
            x0 = c * cw
            x1 = min(w, x0 + cw)
            cell_diff = diff[y0:y1, x0:x1]
            peak = float(cell_diff.max())
            if peak < 28.0:
                continue

            idx = int(np.argmax(cell_diff))
            py, px = divmod(idx, cell_diff.shape[1])
            pix = warped_code_bgr[y0 + py, x0 + px]
            col_bgr = (int(pix[0]), int(pix[1]), int(pix[2]))
            if max(col_bgr) < 175:
                col_bgr = (255, 238, 175)

            cy = (y0 + y1) * 0.5
            cx = (x0 + x1) * 0.5
            c_val = float(core_norm[int(cy), int(cx)])
            n_val = float(noise_field[int(cy), int(cx)])
            y_bias = 0.12 * (1.0 - cy / max(1.0, float(h)))
            detach_t = float(
                np.clip(0.03 + 0.34 * c_val + 0.28 * n_val + y_bias + rng.uniform(-0.04, 0.04), 0.02, 0.72)
            )
            # Keep scattered glyphs vividly alive into Frame H handoff (no abrupt empty dip!)
            fade_t = float(np.clip(detach_t + rng.uniform(0.45, 0.78), 0.78, 1.18))

            nx = (cx - w * 0.5) / max(1.0, w * 0.5)
            ny = (cy - h * 0.5) / max(1.0, h * 0.5)
            flow_vx, flow_vy = 0.0, 0.0
            if flow is not None and flow.shape[:2] == (h, w):
                flow_vx = float(flow[int(cy), int(cx), 0]) * 6.5
                flow_vy = float(flow[int(cy), int(cx), 1]) * 5.0

            vx = flow_vx + nx * w * float(rng.uniform(0.06, 0.16)) + float(rng.uniform(-w * 0.06, w * 0.06))
            vy = flow_vy - h * float(rng.uniform(0.14, 0.34)) + ny * h * 0.05

            particles.append(
                _FormParticle(
                    x0=float(x0),
                    y0=float(y0),
                    cell_x=x0,
                    cell_y=y0,
                    cell_w=x1 - x0,
                    cell_h=y1 - y0,
                    vx=vx,
                    vy=vy,
                    detach_t=detach_t,
                    fade_t=fade_t,
                    phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                    char=_MUTATION_CHARS[int(rng.integers(0, len(_MUTATION_CHARS)))],
                    color_bgr=col_bgr,
                    layer=1 if rng.random() < 0.32 else 0,
                )
            )

    frames: list[np.ndarray] = []
    static_base = warped_code_bgr.copy()
    erased = np.zeros(len(particles), dtype=bool)
    order = np.argsort([p.detach_t for p in particles])
    ptr = 0

    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)
        while ptr < len(order):
            idx = int(order[ptr])
            p = particles[idx]
            if p.detach_t > t:
                break
            static_base[p.cell_y : p.cell_y + p.cell_h, p.cell_x : p.cell_x + p.cell_w] = bg_bgr
            erased[idx] = True
            ptr += 1

        if t >= 0.78:
            rem_alpha = float(np.clip((t - 0.78) / 0.20, 0.0, 1.0))
            if rem_alpha >= 0.99:
                frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
            else:
                frame = static_base.copy()
                kill_mask = rng.random((h, w)) < (rem_alpha * 0.88)
                frame[kill_mask] = bg_bgr
        else:
            frame = static_base.copy()

        for idx, p in enumerate(particles):
            if not erased[idx]:
                continue
            dt = t - p.detach_t
            if dt <= 0.0 or t > p.fade_t:
                continue

            ease_up = 0.40 * dt + 1.05 * (dt ** 1.70)
            swirl_x = (w * 0.022) * np.sin(p.phase + t * 9.0 + p.y0 * 0.014)
            swirl_y = (h * 0.012) * np.cos(p.phase * 1.3 - t * 6.5 + p.x0 * 0.012)
            px = int(round(p.x0 + p.vx * (dt ** 0.92) + swirl_x))
            py = int(round(p.y0 + p.vy * ease_up + swirl_y))

            if px < -24 or px > w + 24 or py < -24 or py > h + 24:
                continue

            life_frac = dt / max(0.05, p.fade_t - p.detach_t)
            if life_frac > 0.76:
                if ((idx * 31 + fi * 17) % 100) / 100.0 < (life_frac - 0.72) * 2.0:
                    continue
                glyph_ch = _EROSION_TINY[(idx + fi) % len(_EROSION_TINY)]
            else:
                if ((idx * 13 + fi * 7) % 29) == 0:
                    glyph_ch = _MUTATION_CHARS[(idx + fi * 5) % len(_MUTATION_CHARS)]
                else:
                    glyph_ch = p.char

            atlas = atlases[p.layer]
            entry = atlas.get(glyph_ch) or atlas.get("0")
            if entry is None:
                continue
            mask, ox, oy = entry

            # Selective electric cyan echo only on hero scattering shards
            if p.layer == 1 and (idx % 3 == 0) and life_frac < 0.75:
                _blit_mask(frame, mask, px + ox - 2, py + oy + 2, (255, 225, 50))
            _blit_mask(frame, mask, px + ox, py + oy, p.color_bgr)

        frames.append(frame)

    return frames


@dataclass
class _AscendParticle:
    x0: float
    y0: float
    char: str
    layer: int            # 0=far, 1=mid, 2=foreground
    z_depth: float        # 0.42, 0.72, 1.00
    spawn_t: float        # Beat 1 edge-to-edge fill trigger
    release_t: float      # Beat 2 staggered token-ribbon lift-off
    fade_t: float         # Beat 3 stochastic flicker evaporation
    speed_y: float        # upward distance scale
    drift_amp: float      # horizontal curl turbulence amplitude
    disperse_x: float     # per-character gradual dispersion within a token
    disperse_y: float
    phase_x: float
    phase_y: float
    color_bgr: tuple[int, int, int]
    has_trail: bool
    trail_bgr: tuple[int, int, int]


def render_particle_finale_sequence(
    h: int,
    w: int,
    num_frames: int = 52,
    layout: str = "stream-tear",
    ai_era: str = "genesis",
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
    seed_bg_frame: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Frame H (Candidate A): Dense code fill -> cohesive token ribbons & 3-layer parallax flight -> pure #0132D5.

    Supports team-approved layouts (`stream-tear` #1 and `radial-dissolve` #5) with ZERO diagonal
    cross-lines. Keeps palette ultra-clean BSOD chalk-white + electric ice-cyan with selective
    phosphor trails only on foreground hero shards & sparse glitch sparks.
    """
    n_frames = max(8, int(num_frames))
    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 3107)

    raw_stream, _, _ = build_raw_code_stream(preset=ai_era, seed=seed)
    stream_chars = [c for c in raw_stream if 32 <= ord(c) <= 126]
    if len(stream_chars) < 64:
        stream_chars = list("def forward(x,w):return x@w+0xFF#NULL;if loss<1e-6:break;")
    n_stream = len(stream_chars)

    base_scale = max(0.65, min(1.5, h / 768.0))
    layer_fonts = [
        max(8, int(round(10 * base_scale))),   # Layer 0: Far atmospheric bed
        max(11, int(round(14 * base_scale))),  # Layer 1: Mid main dense AI code
        max(15, int(round(19 * base_scale))),  # Layer 2: Foreground hero shards
    ]
    all_chars = list(set(stream_chars) | set(_MUTATION_CHARS) | set(_EROSION_TINY))
    atlases = [_prebuild_glyph_atlas(all_chars, fs) for fs in layer_fonts]

    wave_field = _smooth_2d_field(h, w, rng, freq_div=110)
    spawn_field = _smooth_2d_field(h, w, rng, freq_div=72)

    particles: list[_AscendParticle] = []

    # --- Layer 1 (Core Dense Code Field filling 100% edge-to-edge in Beat 1!) ---
    fs1 = layer_fonts[1]
    cell_h1 = max(fs1 + 2, int(round(fs1 * 1.24)))
    cell_w1 = max(7, int(round(fs1 * 0.66)))
    rows1 = max(4, h // cell_h1)
    cols1 = max(8, w // cell_w1)

    cx_mid, cy_mid = w * 0.5, h * 0.5
    max_rad = max(1.0, float(np.hypot(cx_mid, cy_mid)))

    cursor = int(rng.integers(0, n_stream))
    for r in range(rows1):
        y0 = r * cell_h1 + 2
        row_shift = 0
        if layout == "stream-tear" and (r % 5 == 0 or rng.random() < 0.22):
            row_shift = int(rng.integers(-cell_w1 * 3, cell_w1 * 4))

        # Group adjacent characters into cohesive 3-to-6 char token clusters so real code snippets
        # detach & drift upward gracefully as ribbons before gradually dispersing into single glyphs!
        c = 0
        while c < cols1:
            tok_len = int(rng.integers(3, 7))
            tok_end = min(cols1, c + tok_len)
            tx0 = ((c * cell_w1 + row_shift) % w)
            ty0 = min(h - 1, y0)
            y_norm = y0 / max(1.0, float(h))
            w_val = float(wave_field[ty0, tx0])
            s_val = float(spawn_field[ty0, tx0])

            # Shared token dynamics (ribbon cohesion!)
            tok_speed_y = h * float(rng.uniform(0.76, 1.14))
            tok_drift_amp = w * float(rng.uniform(0.018, 0.044))
            tok_phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
            tok_phase_y = float(rng.uniform(0.0, 2.0 * np.pi))

            if layout == "radial-dissolve":
                rad = float(np.hypot(tx0 - cx_mid, y0 - cy_mid)) / max_rad
                tok_spawn = float(np.clip(0.00 + 0.11 * rad + 0.04 * s_val, 0.0, 0.15))
                tok_release = float(
                    np.clip(0.24 + 0.16 * (1.0 - rad) + 0.18 * w_val + 0.08 * (1.0 - y_norm), 0.22, 0.62)
                )
            else:
                # #1 stream-tear: fast scanline-ribbon full-width fill by t=0.14 (zero empty margins!)
                tok_spawn = float(np.clip(0.00 + 0.08 * s_val + 0.05 * ((r % 7) / 7.0), 0.0, 0.14))
                tok_release = float(
                    np.clip(0.24 + 0.18 * y_norm + 0.20 * w_val + rng.uniform(-0.03, 0.03), 0.22, 0.64)
                )

            # Ultra-clean BSOD palette: crisp white + electric ice-cyan (rare subtle mint/magenta)
            p_col = rng.random()
            if p_col < 0.72:
                tok_col = (255, 253, 250)     # pure chalk white
            elif p_col < 0.91:
                tok_col = (255, 232, 145)     # electric ice-cyan
            elif p_col < 0.97:
                tok_col = (210, 255, 185)     # cool terminal mint
            else:
                tok_col = (252, 165, 255)     # rare delicate magenta highlight

            tok_has_trail = bool(rng.random() < 0.10)
            tok_trail_bgr = (255, 215, 65) if (r % 2 == 0) else (245, 110, 255)

            for cc in range(c, tok_end):
                ch = stream_chars[cursor]
                cursor = (cursor + 1) % n_stream
                if ch == " ":
                    continue
                if layout == "radial-dissolve" and rng.random() < 0.18 * (1.0 - s_val):
                    continue
                if layout != "radial-dissolve" and rng.random() < 0.06:
                    continue

                x0 = (cc * cell_w1 + row_shift) % w
                rel = float(np.clip(tok_release + (cc - c) * 0.008 + rng.uniform(-0.012, 0.012), 0.21, 0.66))
                fade_t = float(np.clip(rel + rng.uniform(0.28, 0.42), 0.56, 0.90))

                particles.append(
                    _AscendParticle(
                        x0=float(x0),
                        y0=float(y0),
                        char=ch,
                        layer=1,
                        z_depth=0.72,
                        spawn_t=float(np.clip(tok_spawn + (cc - c) * 0.004, 0.0, 0.15)),
                        release_t=rel,
                        fade_t=fade_t,
                        speed_y=tok_speed_y * float(rng.uniform(0.95, 1.05)),
                        drift_amp=tok_drift_amp,
                        disperse_x=float(rng.uniform(-w * 0.018, w * 0.018)),
                        disperse_y=float(rng.uniform(-h * 0.025, h * 0.025)),
                        phase_x=tok_phase_x,
                        phase_y=tok_phase_y,
                        color_bgr=tok_col,
                        has_trail=tok_has_trail,
                        trail_bgr=tok_trail_bgr,
                    )
                )
            c = tok_end

    # --- Layer 0 (Far Parallax Deep-Sky Micro Code Bed — subtle atmospheric depth) ---
    num_far = min(750, max(280, (rows1 * cols1) // 4))
    for _ in range(num_far):
        ch = stream_chars[cursor]
        cursor = (cursor + 1) % n_stream
        if ch == " ":
            ch = "0"
        x0 = float(rng.uniform(0, w))
        y0 = float(rng.uniform(0, h))
        w_val = float(wave_field[min(h - 1, int(y0)), min(w - 1, int(x0))])
        spawn_t = float(rng.uniform(0.0, 0.12))
        release_t = float(np.clip(0.20 + 0.24 * w_val + rng.uniform(-0.04, 0.05), 0.18, 0.56))
        fade_t = float(np.clip(release_t + rng.uniform(0.24, 0.36), 0.48, 0.84))
        col_bgr = (255, 168, 92) if rng.random() < 0.70 else (255, 198, 138)
        particles.append(
            _AscendParticle(
                x0=x0,
                y0=y0,
                char=ch,
                layer=0,
                z_depth=0.42,
                spawn_t=spawn_t,
                release_t=release_t,
                fade_t=fade_t,
                speed_y=h * float(rng.uniform(0.38, 0.62)),
                drift_amp=w * float(rng.uniform(0.010, 0.022)),
                disperse_x=0.0,
                disperse_y=0.0,
                phase_x=float(rng.uniform(0.0, 2.0 * np.pi)),
                phase_y=float(rng.uniform(0.0, 2.0 * np.pi)),
                color_bgr=col_bgr,
                has_trail=False,
                trail_bgr=(255, 130, 50),
            )
        )

    # --- Layer 2 (Foreground Hero Code Shards — largest, crisp white + selective cyan/magenta wake) ---
    num_fg = min(210, max(95, (rows1 * cols1) // 13))
    for i in range(num_fg):
        ch = stream_chars[cursor]
        cursor = (cursor + 1) % n_stream
        if ch == " ":
            ch = "x"
        x0 = float(rng.uniform(w * 0.02, w * 0.98))
        y0 = float(rng.uniform(h * 0.08, h * 0.98))
        w_val = float(wave_field[min(h - 1, int(y0)), min(w - 1, int(x0))])
        spawn_t = float(rng.uniform(0.03, 0.16))
        release_t = float(np.clip(0.28 + 0.20 * w_val + 0.12 * (y0 / max(1.0, float(h))), 0.26, 0.62))
        fade_t = float(np.clip(release_t + rng.uniform(0.28, 0.42), 0.68, 0.92))
        col_bgr = (255, 255, 255) if (i % 4 != 0) else (255, 245, 135)
        trail_bgr = (255, 228, 45) if (i % 3 != 0) else (248, 95, 255)
        particles.append(
            _AscendParticle(
                x0=x0,
                y0=y0,
                char=ch,
                layer=2,
                z_depth=1.00,
                spawn_t=spawn_t,
                release_t=release_t,
                fade_t=fade_t,
                speed_y=h * float(rng.uniform(1.18, 1.62)),
                drift_amp=w * float(rng.uniform(0.032, 0.065)),
                disperse_x=0.0,
                disperse_y=0.0,
                phase_x=float(rng.uniform(0.0, 2.0 * np.pi)),
                phase_y=float(rng.uniform(0.0, 2.0 * np.pi)),
                color_bgr=col_bgr,
                has_trail=True,
                trail_bgr=trail_bgr,
            )
        )

    particles.sort(key=lambda p: p.layer)

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)

        # Hard guarantee: closing frames are 100% mathematically pure #0132D5 BSOD blue
        if t >= 0.93:
            frames.append(np.full((h, w, 3), bg_bgr, dtype=np.uint8))
            continue

        # Seamless inheritance of Frame G's final scattered particles during first 14%
        if seed_bg_frame is not None and seed_bg_frame.shape[:2] == (h, w) and t < 0.16:
            blend = float(np.clip(1.0 - t / 0.16, 0.0, 1.0))
            frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
            keep = (rng.random((h, w)) < blend) & (
                np.linalg.norm(seed_bg_frame.astype(np.float32) - np.array(bg_bgr, dtype=np.float32), axis=2) > 25.0
            )
            frame[keep] = seed_bg_frame[keep]
        else:
            frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)

        for idx, p in enumerate(particles):
            if t < p.spawn_t or t > p.fade_t:
                continue

            if t <= p.release_t:
                pre_tension = float(np.clip((t - (p.release_t - 0.07)) / 0.07, 0.0, 1.0))
                jx = int(round(np.sin(fi * 2.1 + p.phase_x) * 2.0 * pre_tension)) if pre_tension > 0 else 0
                jy = -int(round(pre_tension * 2.2)) if pre_tension > 0 else 0
                px = int(round(p.x0)) + jx
                py = int(round(p.y0)) + jy
                vel_norm = 0.0
                life_after_release = 0.0
            else:
                tau = (t - p.release_t) / max(0.12, 0.93 - p.release_t)
                rise = p.speed_y * (0.24 * tau + 0.98 * (tau ** 2.25))
                wind_ramp = min(1.0, tau * 2.2)
                curl_x = p.drift_amp * wind_ramp * (
                    0.68 * np.sin((p.y0 / max(1.0, float(h))) * 5.0 + t * 7.5 + p.phase_x)
                    + 0.32 * np.cos((p.x0 / max(1.0, float(w))) * 4.2 - t * 5.0 + p.phase_y)
                )
                # Cohesive token slowly breaks apart as tau**1.6 rises
                disp_k = tau ** 1.65
                px = int(round(p.x0 + curl_x + p.disperse_x * disp_k))
                py = int(round(p.y0 - rise + p.disperse_y * disp_k))
                vel_norm = float(np.clip(tau * 1.4, 0.0, 1.0))
                life_after_release = (t - p.release_t) / max(0.05, p.fade_t - p.release_t)

            if px < -28 or px > w + 28 or py < -28 or py > h + 28:
                continue

            glyph_ch = p.char
            if life_after_release > 0.65:
                evap = (life_after_release - 0.65) / 0.35
                if ((idx * 37 + fi * 19) % 100) / 100.0 < (evap ** 1.15) * 0.92:
                    continue
                if evap > 0.55:
                    glyph_ch = _EROSION_TINY[(idx + fi) % len(_EROSION_TINY)]
            elif vel_norm > 0.35 and ((idx * 17 + fi * 11) % 37) == 0:
                glyph_ch = _MUTATION_CHARS[(idx + fi * 3) % len(_MUTATION_CHARS)]

            atlas = atlases[p.layer]
            entry = atlas.get(glyph_ch) or atlas.get("0") or atlas.get(".")
            if entry is None:
                continue
            mask, ox, oy = entry

            # Selective velocity-aligned phosphor trail (clean & luminous, never noisy!)
            if p.has_trail and vel_norm > 0.16 and life_after_release < 0.78:
                trail_dy = int(round((3.0 + 6.0 * vel_norm) * p.z_depth))
                trail_dx = int(round(-1.5 * np.cos(t * 7.5 + p.phase_x) * p.z_depth))
                _blit_mask(frame, mask, px + ox + trail_dx, py + oy + trail_dy, p.trail_bgr)
                if p.layer == 2 and vel_norm > 0.45:
                    _blit_mask(frame, mask, px + ox + trail_dx * 2, py + oy + int(trail_dy * 1.75), (255, 165, 65))

            _blit_mask(frame, mask, px + ox, py + oy, p.color_bgr)

        frames.append(frame)

    return frames


@dataclass
class _AshFlake:
    x0: float
    y0: float
    cell_x: int
    cell_y: int
    cell_w: int
    cell_h: int
    peel_t: float
    life_span: float
    max_rise: float
    wind_x: float
    flutter_amp: float
    hover_amp: float
    phase_x: float
    phase_y: float
    char: str
    color_bgr: tuple[int, int, int]
    tier: int  # 0=delicate small, 1=mid, 2=hero foreground flake


def render_inherited_ash_peel_sequence(
    source_code_bgr: np.ndarray,
    core_mask: np.ndarray | None = None,
    num_frames: int = 132,
    ai_era: str = "genesis",
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
) -> list[np.ndarray]:
    """v13 Candidate A: Zero-seam 4-layer 'burning ash' nostalgic slow peel from `source_code_bgr`.

    Unlike v12 (which spawned a brand-new code wall and lifted everything at once), v13 directly
    inherits the exact live coded landscape `source_code_bgr` (Frame 0 is 100% pixel-identical!)
    and peels it away slowly in 4 staggered layers ('몇 꺼풀씩 나풀나풀 서서히'):
      - Peel 1 (outer / low-core background): first thin wisps lift and flutter gently upward
      - Peel 2 (mid-density courtyard / texture): second layer loosens in cohesive ribbons
      - Peel 3 (architectural lines / walls): structure thins into a ghostly coded echo
      - Peel 4 (foreground core memory — child/cat/silhouette): lingers longest, then lets go
      - Closing frames (t >= 0.90): 100% mathematically pure `#0132D5` BSOD stillness
    """
    n_frames = max(16, int(num_frames))
    h, w = source_code_bgr.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    rng = np.random.default_rng(seed + 8801)

    # Height-proportional cell size so 3:1..3.4:1 ultra-wide & 16:9 frames stay razor-sharp
    ch = max(7, min(14, int(round(h / 46.0))))
    cw = max(5, int(round(ch * 0.66)))
    rows = max(1, h // ch)
    cols = max(1, w // cw)

    # Active non-BSOD pixels in the exact inherited Act 3 canvas
    diff = np.linalg.norm(source_code_bgr.astype(np.float32) - bg_arr, axis=2)

    # Foreground subject importance map: high = lingers longest (Peel 4), low = peels first (Peel 1)
    if core_mask is not None and core_mask.shape[:2] == (h, w):
        core_smooth = cv2.GaussianBlur(np.clip(core_mask.astype(np.float32), 0.0, 1.0), (0, 0), max(3.0, h * 0.015))
    else:
        active_bin = (diff > 26.0).astype(np.float32)
        core_smooth = cv2.GaussianBlur(active_bin, (0, 0), max(5.0, h * 0.025))
    c_hi = float(np.percentile(core_smooth, 96)) + 1e-5
    core_norm = np.clip(core_smooth / c_hi, 0.0, 1.0)

    # Smooth low-frequency organic burn-front field so peels happen in poetic ribbons, not salt-and-pepper
    burn_noise = _smooth_2d_field(h, w, rng, freq_div=max(24, h // 8))
    ribbon_noise = _smooth_2d_field(h, w, rng, freq_div=max(16, h // 14))

    raw_stream, _, _ = build_raw_code_stream(preset=ai_era, seed=seed)
    stream_chars = [c for c in raw_stream if 33 <= ord(c) <= 126]
    if len(stream_chars) < 48:
        stream_chars = list("def forward(x,w):return x@w+0xFF#NULL;if loss<1e-6:break;")
    n_stream = len(stream_chars)

    # 3 crisp 1-bit glyph sizes (small cooling ash / standard / subtle hero)
    base_fs = max(9, int(round(ch * 1.08)))
    all_chars = list(set(stream_chars) | set(_MUTATION_CHARS) | set(_EROSION_TINY))
    atlases = [
        _prebuild_glyph_atlas(all_chars, max(7, base_fs - 3)),  # Tier 0: cooling/far small ash
        _prebuild_glyph_atlas(all_chars, base_fs),              # Tier 1: primary glyph ash
        _prebuild_glyph_atlas(all_chars, base_fs + 2),          # Tier 2: delicate foreground flake
    ]

    flakes: list[_AshFlake] = []
    # Step through grid cells; group 2-3 adjacent horizontal cells slightly in phase for ash-ribbon feel
    cursor = int(rng.integers(0, n_stream))
    cell_scores: list[tuple[int, int, int, int, float, tuple[int, int, int]]] = []
    for r in range(rows):
        y0 = r * ch
        y1 = min(h, y0 + ch)
        for c in range(cols):
            x0 = c * cw
            x1 = min(w, x0 + cw)
            cell_diff = diff[y0:y1, x0:x1]
            peak = float(cell_diff.max())
            if peak < 24.0:
                continue

            idx = int(np.argmax(cell_diff))
            py, px = divmod(idx, cell_diff.shape[1])
            pix = source_code_bgr[y0 + py, x0 + px]
            # Keep pure nostalgic BSOD white + pale ice-cyan (soften harsh magenta into clean ice-white)
            b_v, g_v, r_v = int(pix[0]), int(pix[1]), int(pix[2])
            if r_v > g_v + 55 and b_v > 180:
                col_bgr = (255, 240, 220)
            elif max(b_v, g_v, r_v) < 175:
                col_bgr = (255, 228, 175)
            else:
                col_bgr = (min(255, b_v + 12), min(255, g_v + 12), min(255, r_v + 12))

            cy = min(h - 1, (y0 + y1) // 2)
            cx = min(w - 1, (x0 + x1) // 2)
            y_norm = cy / max(1.0, float(h))
            x_norm = cx / max(1.0, float(w))
            # Lower score -> peels FIRST (Peel 1: upper/outer low-core background);
            # Higher score -> lingers LONGEST (Peel 4: child/cat/doorway core silhouette!)
            score = (
                0.52 * float(core_norm[cy, cx])
                + 0.26 * float(burn_noise[cy, cx])
                + 0.12 * float(ribbon_noise[cy, cx])
                + 0.10 * y_norm
                - 0.04 * x_norm
            )
            cell_scores.append((x0, y0, x1 - x0, y1 - y0, score, col_bgr))

    # Quantize cell scores cleanly into 4 distinct peeling layers (4꺼풀!) with graceful breathing gaps
    if cell_scores:
        scores_arr = np.array([cs[4] for cs in cell_scores], dtype=np.float32)
        q1, q2, q3 = np.quantile(scores_arr, [0.18, 0.45, 0.75])
    else:
        q1, q2, q3 = 0.25, 0.50, 0.75

    # Layer time windows (normalized t in [0, 1]; total duration ~5.5s -> each peel unfolds gently over ~1.0s!)
    layer_windows = (
        (0.06, 0.23),  # 꺼풀 1: outer sparse wisps (18%)
        (0.22, 0.40),  # 꺼풀 2: courtyard & secondary texture (27%)
        (0.39, 0.57),  # 꺼풀 3: walls & architecture (30%)
        (0.56, 0.73),  # 꺼풀 4: lingering core memory — child/cat/silhouette (25%)
    )

    for (x0, y0, cw_i, ch_i, sc, col_bgr) in cell_scores:
        if sc <= q1:
            p_layer = 0
            local_u = float(np.clip((sc - float(scores_arr.min())) / max(1e-4, float(q1 - scores_arr.min())), 0.0, 1.0))
        elif sc <= q2:
            p_layer = 1
            local_u = float(np.clip((sc - q1) / max(1e-4, float(q2 - q1)), 0.0, 1.0))
        elif sc <= q3:
            p_layer = 2
            local_u = float(np.clip((sc - q2) / max(1e-4, float(q3 - q2)), 0.0, 1.0))
        else:
            p_layer = 3
            local_u = float(np.clip((sc - q3) / max(1e-4, float(scores_arr.max() - q3)), 0.0, 1.0))

        t_lo, t_hi = layer_windows[p_layer]
        peel_t = float(np.clip(t_lo + (t_hi - t_lo) * local_u + rng.uniform(-0.015, 0.015), 0.05, 0.74))
        # Each fluttering ash flake floats slowly for ~1.1-1.5s, fading completely before t=0.90!
        max_life = max(0.11, 0.89 - peel_t)
        life_span = float(min(max_life, rng.uniform(0.18, 0.27)))

        ch_glyph = stream_chars[cursor]
        cursor = (cursor + 1) % n_stream

        # Subtle depth tier & calm, weightless ash motion (gentle rise + leaf-like flutter sway)
        tier = 2 if rng.random() < 0.14 else (1 if rng.random() < 0.72 else 0)
        z_mul = (0.72, 0.96, 1.20)[tier]
        # Gentle vertical rise (~32-62% of frame height over entire lifespan — NEVER rockets away!)
        max_rise = h * float(rng.uniform(0.32, 0.62)) * z_mul
        # Soft leftward-or-rightward nostalgic breeze + pendulum flutter
        wind_x = w * float(rng.uniform(0.012, 0.036)) * z_mul
        flutter_amp = max(4.0, h * float(rng.uniform(0.016, 0.038))) * z_mul
        hover_amp = max(2.0, h * float(rng.uniform(0.008, 0.022)))

        flakes.append(
            _AshFlake(
                x0=float(x0),
                y0=float(y0),
                cell_x=x0,
                cell_y=y0,
                cell_w=cw_i,
                cell_h=ch_i,
                peel_t=peel_t,
                life_span=life_span,
                max_rise=max_rise,
                wind_x=wind_x,
                flutter_amp=flutter_amp,
                hover_amp=hover_amp,
                phase_x=float(rng.uniform(0.0, 2.0 * np.pi)),
                phase_y=float(rng.uniform(0.0, 2.0 * np.pi)),
                char=ch_glyph,
                color_bgr=col_bgr,
                tier=tier,
            )
        )

    # Sort detachment order for O(N) incremental erasure of the exact live `source_code_bgr`
    order = np.argsort([f.peel_t for f in flakes])
    erased = np.zeros(len(flakes), dtype=bool)
    static_base = source_code_bgr.copy()
    ptr = 0

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)

        # Guarantee final ~0.6s (t >= 0.90) is 100% silent, pure #0132D5 BSOD blue!
        if t >= 0.90:
            frames.append(np.full((h, w, 3), bg_bgr, dtype=np.uint8))
            continue

        # Erase each cell on static_base the exact frame its ash flake lifts off
        while ptr < len(order):
            idx = int(order[ptr])
            fl = flakes[idx]
            if fl.peel_t > t:
                break
            static_base[fl.cell_y : fl.cell_y + fl.cell_h, fl.cell_x : fl.cell_x + fl.cell_w] = bg_bgr
            erased[idx] = True
            ptr += 1

        # Clean up any sub-threshold untouched specks gently after Layer 4 finishes peeling
        if t >= 0.74:
            clean_p = float(np.clip((t - 0.74) / 0.08, 0.0, 1.0))
            if clean_p >= 0.99:
                frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
            else:
                frame = static_base.copy()
                kill = rng.random((h, w)) < (clean_p * 0.85)
                frame[kill] = bg_bgr
        else:
            frame = static_base.copy()

        # Draw living fluttering ash flakes in depth order
        for idx, fl in enumerate(flakes):
            if not erased[idx]:
                continue
            dt = t - fl.peel_t
            if dt <= 0.0 or dt >= fl.life_span:
                continue

            age = dt / max(1e-4, fl.life_span)  # 0.0 -> 1.0

            # Gentle fluttering burnt-ash trajectory:
            # Smooth slow lift + intermittent warm-air hover + side-to-side leaf pendulum sway!
            rise_y = fl.max_rise * (0.32 * (age ** 1.30) + 0.68 * (age ** 1.95))
            hover_y = fl.hover_amp * np.sin(age * 5.2 + fl.phase_y) * (1.0 - 0.4 * age)
            flutter_x = (
                fl.wind_x * (age ** 1.20)
                + fl.flutter_amp * np.sin(age * 6.4 + fl.phase_x) * (0.35 + 0.65 * age)
            )
            px = int(round(fl.x0 + flutter_x))
            py = int(round(fl.y0 - rise_y + hover_y))

            if px < -20 or px > w + 20 or py < -20 or py > h + 20:
                continue

            # Gradual 1-bit ash cooling & erosion: full glyph -> smaller far glyph -> ':' -> '.' -> gone
            if age > 0.74:
                evap = (age - 0.74) / 0.26
                if ((idx * 37 + fi * 13) % 100) / 100.0 < (evap ** 1.10) * 0.90:
                    continue
                glyph_ch = _EROSION_TINY[(idx + fi // 2) % len(_EROSION_TINY)]
                atlas = atlases[0]
                col = (255, 198, 128)  # cooled pale ice-blue ember
            elif age > 0.48:
                glyph_ch = fl.char
                atlas = atlases[0] if fl.tier <= 1 else atlases[1]
                # Softly cool bright white toward pale luminous sky-cyan as it drifts farther away
                col = (
                    min(255, int(fl.color_bgr[0])),
                    max(175, int(fl.color_bgr[1] * 0.92)),
                    max(135, int(fl.color_bgr[2] * 0.80)),
                )
            else:
                glyph_ch = fl.char
                atlas = atlases[fl.tier]
                col = fl.color_bgr

            entry = atlas.get(glyph_ch) or atlas.get("0") or atlas.get(".")
            if entry is None:
                continue
            mask, ox, oy = entry
            _blit_mask(frame, mask, px + ox, py + oy, col)

        frames.append(frame)

    return frames
