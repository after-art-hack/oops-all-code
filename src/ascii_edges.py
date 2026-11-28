"""Directional & glitched ASCII-art edge renderer for BSOD / chroma glitch pipelines."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.fonts import load_monospace_font


# Classic density ramp from sparse to dense
_DENSITY_RAMP = " .,:;+*?%S#@"
# Corrupted terminal / binary glitch characters for bit-rot mutations
_GLITCH_CHARS = list("01/\\|#%@$?!=+*^~")

# Rich alphanumeric & code vocabularies for progressive code-ification (code-ascii mode)
_CODE_CORE_CHARS = list("0123456789ABCDEFGHKMNPRSTVWXYZ#$%&@[]{}<>")
_CODE_MID_CHARS = list("0123456789abcdefhikmnorstuvwxyz+-=*^~:;/?!")
_CODE_SPARSE_CHARS = list(".,:;`'~-01acex")
_CODE_TOKENS = [
    "0x4E",
    "0xFF",
    "0x00",
    "0xA7",
    "0x1F",
    "0x9C",
    "NULL",
    "ERR!",
    "SEG#",
    "PTR*",
    "XOR",
    "MOV",
    "JMP",
    "SYS",
    "MEM",
    "BIT",
    "EOF",
    "NaN",
    "REG",
    "INT",
    "0101",
    "1010",
    "1101",
    "{0x}",
    "[::]",
    "->0",
    "!=0",
    "&&1",
    "A7F2",
    "C0DE",
    "B50D",
    "F8E1",
]


def _load_font(size: int):
    return load_monospace_font(size)


def render_ascii_edge_mask(
    density: np.ndarray,
    edge_lock: np.ndarray,
    gray: np.ndarray,
    cell_size: int = 8,
    charset: str = "directional",
    edge_glitch: float = 0.75,
    include_fill: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Render detected & glitched edges (and optional dither-tone fill) as 1-bit ASCII glyphs.

    Args:
        density: Glitched [0, 1] foreground density map.
        edge_lock: Glitched [0, 1] thin-edge/structure strength map.
        gray: Original grayscale image (used for gradient orientation cues).
        cell_size: Approximate character height in pixels (e.g., 7..12).
        charset: 'directional' (orientation-aware / \\ | - + # @),
                 'density' (classic .,:;+*?%S#@), or 'glitch' (hex/binary/symbol corruption).
        edge_glitch: Glitch intensity [0..1] for character mutation & scanline offset.
        include_fill: If True, also represent cloud/foliage density with light ASCII characters;
                      if False, render strictly detected edge structures as ASCII.
        seed: Deterministic RNG seed.

    Returns:
        (ascii_mask, ascii_edge_mask, text_rows):
          - ascii_mask: [0, 1] float32 mask of all rendered ASCII glyphs (H x W)
          - ascii_edge_mask: [0, 1] float32 mask of strong-edge ASCII glyphs (drives RGB chroma)
          - text_rows: list of plain ASCII strings (one per character row)
    """
    if charset not in ("directional", "density", "glitch"):
        raise ValueError(f"Unsupported ascii charset: {charset}")

    h, w = edge_lock.shape
    ch = max(6, int(cell_size))
    cw = max(5, int(round(ch * 0.68)))

    cols = max(1, w // cw)
    rows = max(1, h // ch)

    # Compute gradient orientation from both glitched edge_lock and original gray so thin wires
    # keep accurate /, \, -, | orientation even after edge glitching.
    gray_f = gray.astype(np.float32) / 255.0
    gx_e = cv2.Sobel(edge_lock, cv2.CV_32F, 1, 0, ksize=3)
    gy_e = cv2.Sobel(edge_lock, cv2.CV_32F, 0, 1, ksize=3)
    gx_g = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)

    # Blend gradient vectors (edge_lock dominates so glitched displacement is respected)
    gx = 0.70 * gx_e + 0.30 * gx_g
    gy = 0.70 * gy_e + 0.30 * gy_g

    # Structure-tensor orientation pooling per cell (avoids opposite-sign gradient cancellation!)
    jxx = cv2.resize(gx * gx, (cols, rows), interpolation=cv2.INTER_AREA)
    jyy = cv2.resize(gy * gy, (cols, rows), interpolation=cv2.INTER_AREA)
    jxy = cv2.resize(gx * gy, (cols, rows), interpolation=cv2.INTER_AREA)

    # Principal gradient angle in [-pi/2, pi/2], then +pi/2 gives edge tangent direction
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tangent_deg = (np.degrees(grad_angle) + 90.0) % 180.0
    # Coherence in [0, 1]: high (~1) on clean directional lines, low (~0) on junctions/crossings
    trace = jxx + jyy + 1e-6
    coherence = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * (jxy ** 2), 0.0)) / trace

    # Exact per-cell block max & mean pooling (zero artificial dilation bloat -> 1px wire stays 1 cell!)
    crop_h = rows * ch
    crop_w = cols * cw
    e_blocks = edge_lock[:crop_h, :crop_w].reshape(rows, ch, cols, cw)
    d_blocks = density[:crop_h, :crop_w].reshape(rows, ch, cols, cw)
    edge_max = e_blocks.max(axis=(1, 3))
    edge_mean = e_blocks.mean(axis=(1, 3))
    dens_mean = d_blocks.mean(axis=(1, 3))

    rng = np.random.default_rng(seed + 209)
    s = float(np.clip(edge_glitch, 0.0, 1.0))

    canvas_all = Image.new("L", (w, h), 0)
    canvas_edge = Image.new("L", (w, h), 0)
    draw_all = ImageDraw.Draw(canvas_all)
    draw_edge = ImageDraw.Draw(canvas_edge)
    draw_all.fontmode = "1"
    draw_edge.fontmode = "1"

    font_px = max(7, int(round(ch * 1.05)))
    font = _load_font(font_px)

    text_rows: list[str] = []
    # Sparse horizontal glitch shift on a subset of rows so lines visibly fracture cleanly
    row_x_shifts = np.zeros(rows, dtype=np.int32)
    if s > 0.0:
        torn_rows = rng.random(rows) < (0.18 * s)
        shifts = rng.integers(-max(2, int(cw * 2.0 * s)), max(3, int(cw * 2.0 * s)) + 1, size=rows)
        row_x_shifts[torn_rows] = shifts[torn_rows]

    for r in range(rows):
        row_chars: list[str] = []
        y_px = r * ch
        rx_shift = int(row_x_shifts[r])

        for c in range(cols):
            em = float(edge_max[r, c])
            ea = float(edge_mean[r, c])
            dm = float(dens_mean[r, c])
            ang = float(tangent_deg[r, c])
            coh = float(coherence[r, c])

            is_core_edge = (em >= 0.50 and ea >= 0.10) or (em >= 0.66)
            is_echo_edge = (not is_core_edge) and (em >= 0.30 and ea >= 0.07)
            ch_out = " "
            intensity = 0

            if is_core_edge:
                if charset == "density":
                    idx = int(np.clip(max(em, dm) * (len(_DENSITY_RAMP) - 1), 2, len(_DENSITY_RAMP) - 1))
                    ch_out = _DENSITY_RAMP[idx]
                elif charset == "glitch":
                    if ea > 0.42:
                        ch_out = str(rng.choice(["#", "@", "X", "%", "0", "1", "$"]))
                    elif coh > 0.38:
                        if ang < 22.5 or ang >= 157.5:
                            ch_out = "=" if ea > 0.25 else "-"
                        elif ang < 67.5:
                            ch_out = "\\"
                        elif ang < 112.5:
                            ch_out = "|"
                        else:
                            ch_out = "/"
                    else:
                        ch_out = str(rng.choice(["+", "*", "?", "!", "0", "1"]))
                else:  # directional (default)
                    if ea > 0.48 and coh < 0.38:
                        ch_out = "@" if ea > 0.66 else "#"
                    elif ea > 0.34 and coh < 0.30:
                        ch_out = "X" if em > 0.72 else "+"
                    else:
                        if ang < 20.0 or ang >= 160.0:
                            ch_out = "=" if ea > 0.28 else "-"
                        elif ang < 70.0:
                            ch_out = "\\"
                        elif ang < 110.0:
                            ch_out = "|" if ea > 0.22 else "!"
                        else:
                            ch_out = "/"

                # Glitch mutation along fractured core edges
                if s > 0.0 and rng.random() < (0.12 * s):
                    ch_out = _GLITCH_CHARS[int(rng.integers(0, len(_GLITCH_CHARS)))]

                intensity = 255
            elif is_echo_edge:
                # Lighter echo/glitch trail glyphs around fractured wires/poles
                if ang < 20.0 or ang >= 160.0:
                    ch_out = "~" if rng.random() < 0.35 * s else "-"
                elif ang < 70.0:
                    ch_out = "`" if ea < 0.12 else "\\"
                elif ang < 110.0:
                    ch_out = ":"
                else:
                    ch_out = "'" if ea < 0.12 else "/"
                intensity = 185
            elif include_fill and dm >= 0.16:
                # Soft background structure / clouds / foliage stippled with lighter ASCII glyphs
                if dm < 0.30:
                    ch_out = "."
                    intensity = 160
                elif dm < 0.46:
                    ch_out = ":"
                    intensity = 195
                elif dm < 0.64:
                    ch_out = ";" if (r + c) % 2 == 0 else "+"
                    intensity = 225
                else:
                    ch_out = "*" if dm < 0.78 else "#"
                    intensity = 255

            row_chars.append(ch_out)
            if ch_out != " ":
                x_px = c * cw + rx_shift
                draw_all.text((x_px, y_px), ch_out, fill=intensity, font=font)
                if is_core_edge or is_echo_edge:
                    draw_edge.text((x_px, y_px), ch_out, fill=255 if is_core_edge else 160, font=font)

        text_rows.append("".join(row_chars))

    ascii_mask = np.asarray(canvas_all, dtype=np.float32) / 255.0
    ascii_edge_mask = np.asarray(canvas_edge, dtype=np.float32) / 255.0

    # Apply subtle micro-scanline tearing directly on the rendered ASCII bitmap for crisp glitch energy
    if s > 0.0:
        num_tears = max(8, int((h / 28.0) * s))
        max_shift = max(3, int(w * 0.018 * s))
        for _ in range(num_tears):
            y0 = int(rng.integers(0, max(1, h - 6)))
            bh = int(rng.integers(2, max(4, int(7 * s) + 2)))
            y1 = min(h, y0 + bh)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                ascii_mask[y0:y1] = np.roll(ascii_mask[y0:y1], shift, axis=1)
                ascii_edge_mask[y0:y1] = np.roll(ascii_edge_mask[y0:y1], shift, axis=1)

    return ascii_mask, ascii_edge_mask, text_rows


def render_code_ascii_mask(
    density: np.ndarray,
    edge_lock: np.ndarray,
    gray: np.ndarray,
    cell_size: int = 10,
    code_level: float = 0.75,
    edge_glitch: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Render progressive alphanumeric / hex / code-ified ASCII transition frames.

    Designed as subsequent video frames after `bsod-ascii`:
      - code_level ~ 0.35..0.55: directional wires mutate into digits/letters/hex tokens while
        retaining clear scene silhouettes.
      - code_level ~ 0.70..0.85: rich alphanumeric & code syntax (`0-9`, `A-Z`, `a-z`, `0x4E`,
        `NULL`, `{}[]`, operators) overtakes both edges and clouds/foliage.
      - code_level ~ 1.00: full corrupted code/hex dump modulated by the glitched scene energy
        and strong neon chroma edges.

    Returns:
        (code_mask, code_edge_mask, text_rows)
    """
    h, w = edge_lock.shape
    ch = max(7, int(cell_size))
    cw = max(5, int(round(ch * 0.66)))
    cols = max(1, w // cw)
    rows = max(1, h // ch)

    lvl = float(np.clip(code_level, 0.0, 1.0))
    s = float(np.clip(edge_glitch, 0.0, 1.0))

    # Structure-tensor orientation so lower code_level retains directional strokes
    gray_f = gray.astype(np.float32) / 255.0
    gx_e = cv2.Sobel(edge_lock, cv2.CV_32F, 1, 0, ksize=3)
    gy_e = cv2.Sobel(edge_lock, cv2.CV_32F, 0, 1, ksize=3)
    gx_g = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gx = 0.70 * gx_e + 0.30 * gx_g
    gy = 0.70 * gy_e + 0.30 * gy_g

    jxx = cv2.resize(gx * gx, (cols, rows), interpolation=cv2.INTER_AREA)
    jyy = cv2.resize(gy * gy, (cols, rows), interpolation=cv2.INTER_AREA)
    jxy = cv2.resize(gx * gy, (cols, rows), interpolation=cv2.INTER_AREA)
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tangent_deg = (np.degrees(grad_angle) + 90.0) % 180.0

    crop_h = rows * ch
    crop_w = cols * cw
    e_blocks = edge_lock[:crop_h, :crop_w].reshape(rows, ch, cols, cw)
    d_blocks = density[:crop_h, :crop_w].reshape(rows, ch, cols, cw)
    edge_max = e_blocks.max(axis=(1, 3))
    edge_mean = e_blocks.mean(axis=(1, 3))
    dens_mean = d_blocks.mean(axis=(1, 3))

    rng = np.random.default_rng(seed + 409)

    # Pre-generate a full corrupted code/hex stream matrix so tokens read coherently left-to-right
    token_grid = [[" "] * cols for _ in range(rows)]
    for r in range(rows):
        c = 0
        while c < cols:
            if rng.random() < (0.30 + 0.42 * lvl):
                tok = _CODE_TOKENS[int(rng.integers(0, len(_CODE_TOKENS)))]
                for ch_t in tok:
                    if c < cols:
                        token_grid[r][c] = ch_t
                        c += 1
                # Small separator or operator
                if c < cols and rng.random() < 0.65:
                    token_grid[r][c] = str(rng.choice([" ", ":", ";", "_", "/", ".", ",", "|"]))
                    c += 1
            else:
                token_grid[r][c] = _CODE_CORE_CHARS[int(rng.integers(0, len(_CODE_CORE_CHARS)))]
                c += 1

    canvas_all = Image.new("L", (w, h), 0)
    canvas_edge = Image.new("L", (w, h), 0)
    draw_all = ImageDraw.Draw(canvas_all)
    draw_edge = ImageDraw.Draw(canvas_edge)
    draw_all.fontmode = "1"
    draw_edge.fontmode = "1"

    font_px = max(8, int(round(ch * 1.05)))
    font = _load_font(font_px)

    row_x_shifts = np.zeros(rows, dtype=np.int32)
    if s > 0.0:
        torn_rows = rng.random(rows) < (0.20 + 0.18 * lvl) * s
        max_rx = max(3, int(cw * (2.0 + 2.5 * lvl) * s))
        shifts = rng.integers(-max_rx, max_rx + 1, size=rows)
        row_x_shifts[torn_rows] = shifts[torn_rows]

    text_rows: list[str] = []
    # Probability of replacing directional line strokes with rich alphanumeric/code characters
    code_prob_edge = 0.25 + 0.75 * lvl
    # Sparse ambient code bleed into empty blue sky as code_level approaches 1.0
    sky_bleed_prob = max(0.0, (lvl - 0.55) / 0.45) * 0.48

    for r in range(rows):
        row_chars: list[str] = []
        y_px = r * ch
        rx_shift = int(row_x_shifts[r])

        for c in range(cols):
            em = float(edge_max[r, c])
            ea = float(edge_mean[r, c])
            dm = float(dens_mean[r, c])
            ang = float(tangent_deg[r, c])

            is_core_edge = (em >= 0.48 and ea >= 0.09) or (em >= 0.64)
            is_echo_edge = (not is_core_edge) and (em >= 0.28 and ea >= 0.06)

            ch_out = " "
            intensity = 0
            edge_intensity = 0

            if is_core_edge:
                if rng.random() < code_prob_edge:
                    # Use coherent code/hex token or bold alphanumeric character
                    cand = token_grid[r][c]
                    if cand == " ":
                        cand = _CODE_CORE_CHARS[int(rng.integers(0, len(_CODE_CORE_CHARS)))]
                    ch_out = cand
                else:
                    if ang < 20.0 or ang >= 160.0:
                        ch_out = "=" if ea > 0.26 else "-"
                    elif ang < 70.0:
                        ch_out = "\\"
                    elif ang < 110.0:
                        ch_out = "|"
                    else:
                        ch_out = "/"
                intensity = 255
                edge_intensity = 255

            elif is_echo_edge:
                if rng.random() < (0.35 + 0.60 * lvl):
                    cand = token_grid[r][c]
                    if cand == " ":
                        cand = _CODE_MID_CHARS[int(rng.integers(0, len(_CODE_MID_CHARS)))]
                    ch_out = cand
                else:
                    ch_out = "/" if ang >= 110.0 else ("\\" if ang >= 20.0 else "-")
                intensity = 205
                edge_intensity = 175

            elif dm >= (0.16 - 0.05 * lvl):
                # Clouds / foliage progressively convert from sparse dots into lowercase/digits/code tokens
                if dm > 0.56:
                    ch_out = token_grid[r][c] if rng.random() < (0.45 + 0.50 * lvl) else _CODE_CORE_CHARS[int(rng.integers(0, len(_CODE_CORE_CHARS)))]
                    if ch_out == " ":
                        ch_out = _CODE_MID_CHARS[int(rng.integers(0, len(_CODE_MID_CHARS)))]
                    intensity = 225
                    edge_intensity = 110 if lvl > 0.70 else 0
                elif dm > 0.32:
                    if rng.random() < (0.30 + 0.65 * lvl):
                        ch_out = _CODE_MID_CHARS[int(rng.integers(0, len(_CODE_MID_CHARS)))]
                    else:
                        ch_out = ":" if (r + c) % 2 == 0 else "+"
                    intensity = 185
                else:
                    if rng.random() < (0.20 + 0.65 * lvl):
                        ch_out = _CODE_SPARSE_CHARS[int(rng.integers(0, len(_CODE_SPARSE_CHARS)))]
                    else:
                        ch_out = "."
                    intensity = 145

            elif sky_bleed_prob > 0.0 and rng.random() < sky_bleed_prob:
                # High code_level: subtle corrupted hex/code noise bleeding into empty BSOD sky
                cand = token_grid[r][c]
                if cand != " ":
                    ch_out = cand.lower() if rng.random() < 0.6 else cand
                    intensity = 110 if lvl < 0.90 else 135

            row_chars.append(ch_out)
            if ch_out != " ":
                x_px = c * cw + rx_shift
                draw_all.text((x_px, y_px), ch_out, fill=intensity, font=font)
                if edge_intensity > 0:
                    draw_edge.text((x_px, y_px), ch_out, fill=edge_intensity, font=font)

        text_rows.append("".join(row_chars))

    code_mask = np.asarray(canvas_all, dtype=np.float32) / 255.0
    code_edge_mask = np.asarray(canvas_edge, dtype=np.float32) / 255.0

    # Micro-scanline glitch tears across the rendered code layer (intensifies slightly with code_level)
    if s > 0.0:
        num_tears = max(10, int((h / 24.0) * s * (0.85 + 0.55 * lvl)))
        max_shift = max(4, int(w * (0.018 + 0.016 * lvl) * s))
        for _ in range(num_tears):
            y0 = int(rng.integers(0, max(1, h - 7)))
            bh = int(rng.integers(2, max(4, int(8 * s) + 2)))
            y1 = min(h, y0 + bh)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                code_mask[y0:y1] = np.roll(code_mask[y0:y1], shift, axis=1)
                code_edge_mask[y0:y1] = np.roll(code_edge_mask[y0:y1], shift, axis=1)

    return code_mask, code_edge_mask, text_rows
