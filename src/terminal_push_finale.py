"""Live-cursor terminal newline-push finale engine with BSOD signal-noise spikes (Candidate B for v12).

Implements the second final-climax candidate requested by the team:
  - Beat 1: Full-screen dense AI code fill (`stream-tear` #1 or `radial-dissolve` #5) on `#0132D5`
    with a live blinking 1-bit block pointer (`█`) anchored at the bottom line.
  - Beat 2: Accelerating newline (`Enter`) pushes — slow deliberate taps at first, then holding
    Enter down — physically scrolling the entire code block upward row-by-row off the top of the
    screen while opening pure `#0132D5` BSOD blue underneath and keeping the live pointer active.
  - Beat 3: Stark `#0132D5` BSOD blue void (with live pointer blinking in uncanny silence)
    punctuated by 3-4 sharp 1-to-3 frame intermittent signal-noise spikes (RGB sync static bars,
    pixel-stretch ghost code flashes, slit-shatter static bursts) returning cleanly to `#0132D5`.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.ai_code_corpus import build_raw_code_stream
from src.fonts import load_monospace_font
from src.pixel_warp import warp_bsod_geometry
from src.render import DEFAULT_BG_HEX, hex_to_bgr


_SPIKE_SNIPPETS = (
    "0x0000007E :: IRQL_NOT_LESS_OR_EQUAL :: 0xFFFFF800",
    "SEGFAULT @ 0x7FF0C0DE -> MEM_DUMP_ABORT [NULL]",
    "SYS_SYNC_LOSS // CRT_HBLANK_ERR // 01011001 0xFF",
    "STACK_OVERFLOW :: PTR* -> 0x00000000 :: NaN",
    "KERNEL_PANIC :: DMA_CHANNEL_CORRUPT :: B50D",
)


def _build_code_lines(
    rows: int,
    cols: int,
    layout: str,
    ai_era: str,
    seed: int,
) -> list[str]:
    """Build `rows` lines of dense AI code formatted for #1 stream-tear or #5 radial-dissolve."""
    raw_stream, _, _ = build_raw_code_stream(preset=ai_era, seed=seed)
    clean = "".join(c for c in raw_stream if 32 <= ord(c) <= 126)
    if len(clean) < 64:
        clean = "def forward(x, w): return x @ w + 0xFF # NULL; if loss < 1e-6: break; "
    n = len(clean)
    rng = np.random.default_rng(seed + 4109)
    cursor = int(rng.integers(0, n))

    lines: list[str] = []
    cx = cols * 0.5
    cy = rows * 0.5
    max_r = max(1.0, float(np.hypot(cx, cy)))

    for r in range(rows):
        buf: list[str] = []
        # Subtle stream-tear memory-stride indent jitter on #1
        lead_spaces = 0
        if layout == "stream-tear" and (r % 6 == 0 or rng.random() < 0.18):
            lead_spaces = int(rng.integers(0, min(6, max(1, cols // 12))))
        for c in range(cols):
            if c < lead_spaces:
                buf.append(" ")
                continue
            ch = clean[cursor]
            cursor = (cursor + 1) % n
            if layout == "radial-dissolve":
                # #5: subtle stochastic pockets near outer corners while keeping strong dense body
                rad = float(np.hypot(c - cx, r - cy)) / max_r
                if rad > 0.72 and rng.random() < (rad - 0.65) * 0.65:
                    buf.append(" ")
                    continue
            buf.append(ch)
        lines.append("".join(buf))

    return lines


def _render_terminal_buffer(
    h: int,
    w: int,
    lines: list[str],
    line_h: int,
    char_w: int,
    font,
    bg_bgr: tuple[int, int, int],
    scroll_rows_offset: int,
    cursor_on: bool,
    cursor_row: int,
    cursor_col: int,
    micro_stutter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render crisp 1-bit terminal code lines shifted upward by `scroll_rows_offset` + live block cursor."""
    bg_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
    canvas = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"

    pad_x = max(8, char_w)
    pad_y = max(6, line_h // 3)
    num_rows = len(lines)

    # Render only lines that are still visible above y=0 after shifting upward by scroll_rows_offset
    for src_r in range(scroll_rows_offset, num_rows):
        dst_r = src_r - scroll_rows_offset
        y = pad_y + dst_r * line_h
        if y >= h:
            break
        txt = lines[src_r]
        if not txt.strip():
            continue

        # Subtle horizontal scanline micro-stutter on fast push-up frames (tactile CRT feel)
        jx = 0
        if micro_stutter > 0.0 and (dst_r < 4 or rng.random() < 0.12 * micro_stutter):
            jx = int(rng.integers(-int(6 * micro_stutter) - 1, int(6 * micro_stutter) + 2))

        # Subtle monochrome BSOD chalk-white / ice-cyan line variation
        if src_r % 7 == 0:
            col_rgb = (145, 232, 255)
        else:
            col_rgb = (248, 252, 255)
        draw.text((pad_x + jx, y), txt, fill=col_rgb, font=font)

    # Draw live blinking 1-bit terminal pointer (bold crisp block rectangle)
    if cursor_on:
        cx = pad_x + cursor_col * char_w
        cy = min(h - line_h - 4, pad_y + cursor_row * line_h)
        bw = max(9, int(round(char_w * 1.15)))
        bh = max(13, int(round(line_h * 0.96)))
        # Crisp 2px electric-cyan halo + pure white solid terminal block pointer
        draw.rectangle([cx + 2, cy + 1, cx + bw + 2, cy + bh + 1], fill=(80, 235, 255))
        draw.rectangle([cx, cy, cx + bw, cy + bh], fill=(255, 255, 255))

    return cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _apply_blue_void_signal_spike(
    frame_bgr: np.ndarray,
    spike_kind: int,
    intensity: float,
    font,
    bg_hex: str,
    seed: int,
) -> np.ndarray:
    """Inject a razor-sharp 1-to-3 frame signal-noise spike across the empty `#0132D5` BSOD void.

    spike_kind:
      0 -> Horizontal RGB sync-tear static bars + 1-bit bit-rot snow
      1 -> B (pixel-stretch) torn memory-leak code ghost flash
      2 -> D (slit-shatter) stepped interference shards + chromatic cursor split
      3 -> High-voltage razor thin horizontal static crackle
    """
    h, w = frame_bgr.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 5303)
    out = frame_bgr.copy()
    s = float(np.clip(intensity, 0.15, 1.0))

    if spike_kind in (0, 3):
        # Horizontal RGB sync-tear static bars + crisp 1-bit white/cyan/magenta snow
        num_bars = max(3, int((10 if spike_kind == 0 else 4) * s))
        for _ in range(num_bars):
            bh = int(rng.integers(2, max(5, int((h // 22 if spike_kind == 0 else h // 48) * s) + 3)))
            y0 = int(rng.integers(0, max(1, h - bh)))
            y1 = min(h, y0 + bh)
            x0 = int(rng.integers(0, max(1, w // 3))) if rng.random() < 0.45 else 0
            x1 = min(w, x0 + int(rng.integers(w // 3, w + 1))) if x0 > 0 else w

            noise = rng.random((y1 - y0, x1 - x0))
            band = out[y0:y1, x0:x1]
            band[noise > 0.68] = (255, 255, 255)        # crisp white static
            band[(noise > 0.56) & (noise <= 0.68)] = (255, 238, 40)  # electric cyan
            band[(noise > 0.48) & (noise <= 0.56)] = (250, 75, 255)  # vivid magenta
            band[noise < 0.12] = (15, 18, 42)           # deep sync-blank dropout

        # Add 2-3 razor-thin full-width 1px scanline sparks
        for _ in range(max(2, int(5 * s))):
            sy = int(rng.integers(0, h))
            col = (255, 255, 255) if rng.random() < 0.6 else (255, 235, 55)
            out[sy : min(h, sy + 2), :] = col
        return out

    # Spike kinds 1 & 2: Paint torn ghost code fragments + static bars, then hit with B or D warp!
    canvas = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"
    num_ghost_lines = max(8, int(18 * s))
    for i in range(num_ghost_lines):
        gy = int(rng.integers(h // 14, max(h // 14 + 2, (13 * h) // 14)))
        gx = int(rng.integers(-w // 8, w // 3))
        txt = _SPIKE_SNIPPETS[(i + seed) % len(_SPIKE_SNIPPETS)] * 3
        col_rgb = (255, 255, 255) if (i % 3 != 0) else (95, 245, 255)
        draw.text((gx, gy), txt, fill=col_rgb, font=font)
        if rng.random() < 0.65:
            draw.text((gx + 5, gy), txt, fill=(255, 75, 235), font=font)

    ghost_bgr = cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # Inject crisp horizontal static ribbons before warping
    for _ in range(max(4, int(9 * s))):
        y0 = int(rng.integers(0, max(1, h - 8)))
        bh = int(rng.integers(2, max(5, h // 32)))
        mask = rng.random((bh, w)) > 0.56
        ghost_bgr[y0 : y0 + bh][mask] = (255, 252, 248)

    style = "pixel-stretch" if spike_kind == 1 else "slit-shatter"
    warped = warp_bsod_geometry(ghost_bgr, strength=min(0.92, 0.62 + 0.30 * s), style=style, bg_hex=bg_hex, seed=seed)

    # Keep the spike razor-localized to 3-5 horizontal interference bands across the blue void
    band_keep = np.zeros(h, dtype=bool)
    num_windows = max(3, int(5 * s))
    for wi in range(num_windows):
        # Spread across vertical thirds so spikes always feel bold and rhythmic
        lo_y = int((wi / num_windows) * (h * 0.82))
        hi_y = max(lo_y + 8, int(((wi + 1) / num_windows) * (h * 0.88)))
        wy = int(rng.integers(lo_y, min(h - 20, hi_y)))
        wh = int(rng.integers(max(18, h // 16), max(32, h // 6)))
        band_keep[wy : min(h, wy + wh)] = True
    out[band_keep] = warped[band_keep]

    # Chromatic RGB horizontal channel split on the spike bands
    shift = max(3, int(round(8 * s)))
    out[band_keep, :, 0] = np.roll(out[band_keep, :, 0], -shift, axis=1)
    out[band_keep, :, 2] = np.roll(out[band_keep, :, 2], shift, axis=1)
    return out


def render_terminal_push_finale_sequence(
    h: int,
    w: int,
    num_frames: int = 72,
    layout: str = "stream-tear",
    ai_era: str = "genesis",
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
    keep_cursor_at_end: bool = False,
) -> list[np.ndarray]:
    """Frame H (Candidate B): Live cursor -> accelerating newline push-up -> BSOD void + signal-noise spikes.

    Timeline (normalized t in [0, 1]):
      - [0.00, 0.22]: Dense AI code wall (`#1 stream-tear` or `#5 radial-dissolve`) with live blinking `█`.
      - [0.22, 0.60]: Accelerating Enter/newline pushes scroll code upward off the top edge while
                      clean `#0132D5` BSOD rows expand beneath and the live cursor stays anchored.
      - [0.60, 1.00]: Pure `#0132D5` BSOD blue void + live blinking pointer interrupted by 4 sharp
                      1-to-3 frame intermittent signal-noise spikes (`지지직!`), ending on clean `#0132D5`.
    """
    n_frames = max(16, int(num_frames))
    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 4201)

    base_scale = max(0.65, min(1.5, h / 768.0))
    font_size = max(11, int(round(14 * base_scale)))
    font = load_monospace_font(font_size)
    try:
        char_w = max(7, int(round(float(font.getlength("M")))))
    except AttributeError:
        char_w = max(7, int(round(font_size * 0.64)))
    line_h = max(font_size + 3, int(round(font_size * 1.28)))

    pad_x = max(8, char_w)
    pad_y = max(6, line_h // 3)
    num_cols = max(16, (w - pad_x * 2) // char_w)
    num_rows = max(8, (h - pad_y * 2) // line_h)

    lines = _build_code_lines(rows=num_rows, cols=num_cols, layout=layout, ai_era=ai_era, seed=seed)
    # Leave room on the very bottom line right after a short code fragment for the live cursor at Beat 1
    tail_prompt = ">> 0x0132D5::flush() "
    if len(lines) > 0:
        lines[-1] = tail_prompt

    # Schedule 4 sharp intermittent signal-noise spikes during Beat 3 (blue void)
    # Each entry: (start_frame, duration_frames, spike_kind, intensity)
    void_start = int(round(n_frames * 0.61))
    void_len = max(8, n_frames - void_start)
    spike_specs = [
        (void_start + max(2, int(round(void_len * 0.16))), 2, 0, 0.85),  # Sync-tear RGB static bar
        (void_start + max(5, int(round(void_len * 0.40))), 2, 1, 0.92),  # B pixel-stretch ghost code flash
        (void_start + max(8, int(round(void_len * 0.64))), 3, 2, 0.95),  # D slit-shatter static burst
        (void_start + max(10, int(round(void_len * 0.84))), 1, 3, 0.72), # Final crisp 1-frame crackle
    ]
    # Map frame index -> (spike_kind, intensity)
    spike_map: dict[int, tuple[int, float]] = {}
    last_spike_end = void_start
    for s_start, s_dur, s_kind, s_int in spike_specs:
        for k in range(s_dur):
            fi_s = s_start + k
            # Never clobber the very last 2 frames so ending returns cleanly to pure #0132D5
            if fi_s < n_frames - 2:
                # Peak on middle/first frame, slightly sharper decay on trailing frame
                decay = 1.0 if k == 0 else (0.78 if k == 1 else 0.55)
                spike_map[fi_s] = (s_kind, s_int * decay)
                last_spike_end = max(last_spike_end, fi_s)

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)

        # Compute Beat 1 / Beat 2 / Beat 3 scroll offset (how many rows have been pushed off the top!)
        if t < 0.22:
            scroll_offset = 0
            # Live cursor sits right after `>> 0x0132D5::flush() ` on the bottom row during Beat 1
            cursor_row = num_rows - 1
            cursor_col = min(num_cols - 2, len(tail_prompt))
            micro_stutter = 0.0
            # Natural 2.5Hz terminal blink (~4 frames ON / 3 frames OFF)
            cursor_on = (fi % 7) < 4
        elif t < 0.60:
            # Accelerating newline pushes: gentle single-line taps at first, then rapid held-Enter burst!
            u = (t - 0.22) / (0.60 - 0.22)
            # Smooth ease-in power curve mapped cleanly to [1 .. num_rows]
            raw_shift = 1.0 + (num_rows - 1) * (0.22 * u + 0.78 * (u ** 2.15))
            scroll_offset = min(num_rows, int(round(raw_shift)))
            # Once Enter is pressed, cursor moves cleanly to column 0 of the active bottom row
            cursor_row = num_rows - 1
            cursor_col = 0
            # Tactile horizontal CRT stutter scales with scroll velocity
            micro_stutter = float(np.clip(u * 1.15, 0.0, 1.0))
            # During active Enter presses, cursor stays bright & responsive (brief micro-blinks)
            cursor_on = (fi % 5) != 4
        else:
            # Beat 3: Code has completely scrolled off top -> pure #0132D5 BSOD blue void!
            scroll_offset = num_rows
            cursor_row = num_rows - 1
            cursor_col = 0
            micro_stutter = 0.0
            if fi > last_spike_end and not keep_cursor_at_end:
                # Final spike short-circuits the lone pointer -> closing frames are 100% pure #0132D5
                cursor_on = False
            else:
                # Eerie slow terminal blink in the blue void (~5 frames ON / 4 frames OFF)
                cursor_on = (fi % 9) < 5

        frame = _render_terminal_buffer(
            h=h,
            w=w,
            lines=lines,
            line_h=line_h,
            char_w=char_w,
            font=font,
            bg_bgr=bg_bgr,
            scroll_rows_offset=scroll_offset,
            cursor_on=cursor_on,
            cursor_row=cursor_row,
            cursor_col=cursor_col,
            micro_stutter=micro_stutter,
            rng=rng,
        )

        # Beat 3 intermittent razor-sharp signal-noise spikes!
        if fi in spike_map:
            s_kind, s_int = spike_map[fi]
            frame = _apply_blue_void_signal_spike(
                frame_bgr=frame,
                spike_kind=s_kind,
                intensity=s_int,
                font=font,
                bg_hex=bg_hex,
                seed=seed + fi * 13,
            )

        frames.append(frame)

    return frames


def render_inherited_cursor_push_sequence(
    source_code_bgr: np.ndarray,
    num_frames: int = 132,
    bg_hex: str = DEFAULT_BG_HEX,
    seed: int = 42,
    keep_cursor_at_end: bool = False,
) -> list[np.ndarray]:
    """v13 Candidate B: Zero-particle, zero-cut live cursor newline push directly on `source_code_bgr`.

    Preserves 100% pixel continuity from Act 3 (NO intermediate particle scatter, NO blank cut!):
      - Beat 1 (t in [0.00, 0.16]): Exact inherited `source_code_bgr` holds live while a crisp
        blinking 1-bit terminal block cursor (`█`) awakens at the bottom-left.
      - Beat 2 (t in [0.16, 0.56]): Rhythmic, accelerating `Enter` newline pushes physically shift
        the ENTIRE inherited coded landscape (`source_code_bgr`) upward in discrete terminal line
        steps (`line_h`), opening pure `#0132D5` BSOD rows below while the live cursor stays active.
      - Beat 3 (t in [0.56, 1.00]): Pure `#0132D5` BSOD void + lone blinking pointer punctuated by
        4 sharp intermittent signal-noise spikes (Sync Bar, B Stretch, D Shatter, Micro Zap),
        settling into 100% pure `#0132D5` BSOD blue.
    """
    n_frames = max(20, int(num_frames))
    h, w = source_code_bgr.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)
    rng = np.random.default_rng(seed + 5209)

    # Height-proportional terminal row step so 3:1..3.4:1 ultra-wide & 16:9 feel crisp & readable
    font_size = max(12, min(22, int(round(h / 28.0))))
    font = load_monospace_font(font_size)
    try:
        char_w = max(8, int(round(float(font.getlength("M")))))
    except AttributeError:
        char_w = max(8, int(round(font_size * 0.64)))
    line_h = max(font_size + 4, int(round(font_size * 1.32)))
    num_rows = max(6, int(np.ceil(h / float(line_h))))

    pad_x = max(12, char_w)
    cursor_y = max(4, h - line_h - max(6, line_h // 4))
    cursor_w = max(10, int(round(char_w * 1.18)))
    cursor_h = max(14, int(round(line_h * 0.92)))

    # Schedule 4 sharp intermittent signal-noise spikes during Beat 3 (blue void)
    void_start = int(round(n_frames * 0.58))
    void_len = max(12, n_frames - void_start)
    spike_specs = [
        (void_start + max(3, int(round(void_len * 0.14))), 3, 0, 0.88),  # Sync-tear RGB static bar
        (void_start + max(8, int(round(void_len * 0.38))), 3, 1, 0.94),  # B pixel-stretch ghost code flash
        (void_start + max(13, int(round(void_len * 0.62))), 4, 2, 0.96), # D slit-shatter static burst
        (void_start + max(18, int(round(void_len * 0.82))), 2, 3, 0.78), # Final crisp static crackle
    ]
    spike_map: dict[int, tuple[int, float]] = {}
    last_spike_end = void_start
    for s_start, s_dur, s_kind, s_int in spike_specs:
        for k in range(s_dur):
            fi_s = s_start + k
            if fi_s < n_frames - 6:
                decay = 1.0 if k == 0 else (0.84 if k == 1 else (0.62 if k == 2 else 0.45))
                spike_map[fi_s] = (s_kind, s_int * decay)
                last_spike_end = max(last_spike_end, fi_s)

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)

        if t < 0.16:
            scroll_rows = 0
            micro_stutter = 0.0
            # Awaken live cursor right on frame 1 so Frame 0 stays 100% pure inherited Act 3!
            cursor_on = (fi >= 2) and ((fi % 8) < 5)
        elif t < 0.56:
            # Deliberate slow single-line Enter taps at first, then accelerating push-up!
            u = (t - 0.16) / (0.56 - 0.16)
            raw_shift = 1.0 + (num_rows - 1) * (0.16 * u + 0.84 * (u ** 2.25))
            scroll_rows = min(num_rows, int(round(raw_shift)))
            micro_stutter = float(np.clip(u * 1.15, 0.0, 1.0))
            cursor_on = (fi % 6) != 5
        else:
            scroll_rows = num_rows
            micro_stutter = 0.0
            if fi > last_spike_end and not keep_cursor_at_end:
                cursor_on = False
            else:
                cursor_on = (fi % 10) < 6

        scroll_px = scroll_rows * line_h
        frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)

        if scroll_px < h:
            vis_h = h - scroll_px
            frame[0:vis_h, :] = source_code_bgr[scroll_px:h, :]
            # Subtle CRT horizontal scanline micro-stutter on exiting top lines during rapid pushes
            if micro_stutter > 0.12 and vis_h > line_h:
                num_jit = max(1, int(round(3 * micro_stutter)))
                for _ in range(num_jit):
                    jy = int(rng.integers(0, max(1, min(vis_h, line_h * 3))))
                    jh = min(vis_h - jy, max(2, line_h // 3))
                    jshift = int(rng.integers(-int(7 * micro_stutter) - 1, int(7 * micro_stutter) + 2))
                    if jh > 0 and jshift != 0:
                        frame[jy : jy + jh, :] = np.roll(frame[jy : jy + jh, :], jshift, axis=1)

        # Anchor live 1-bit terminal block cursor at bottom-left on a clean BSOD pocket
        if cursor_on:
            # Subtle clean `#0132D5` 1-row margin around cursor so it reads sharply even at scroll_rows=0
            bx0 = max(0, pad_x - 4)
            bx1 = min(w, pad_x + cursor_w + 6)
            by0 = max(0, cursor_y - 3)
            by1 = min(h, cursor_y + cursor_h + 4)
            frame[by0:by1, bx0:bx1] = bg_bgr
            # Crisp 2px electric-cyan halo + pure white solid terminal block pointer
            frame[
                cursor_y + 1 : min(h, cursor_y + cursor_h + 1),
                pad_x + 2 : min(w, pad_x + cursor_w + 2),
            ] = (255, 235, 80)
            frame[
                cursor_y : min(h, cursor_y + cursor_h),
                pad_x : min(w, pad_x + cursor_w),
            ] = (255, 255, 255)

        if fi in spike_map:
            s_kind, s_int = spike_map[fi]
            frame = _apply_blue_void_signal_spike(
                frame_bgr=frame,
                spike_kind=s_kind,
                intensity=s_int,
                font=font,
                bg_hex=bg_hex,
                seed=seed + fi * 13,
            )

        frames.append(frame)

    return frames
