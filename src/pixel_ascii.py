"""Pixel-driven progressive ASCII / code-ification directly from a rendered BSOD Chroma image."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.fonts import load_monospace_font
from src.pixel_warp import warp_ascii_chromatic_finish, warp_bsod_geometry
from src.render import DEFAULT_BG_HEX, hex_to_bgr


_CODE_CORE = list("0123456789ABCDEFGHKMNPRSTVWXYZ#$%&@[]{}<>")
_CODE_MID = list("0123456789abcdefhikmnorstuvwxyz+-=*^~:;/?!")
_CODE_LIGHT = list(".,:;`'~-01acex")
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


def pixel_bsod_to_code_ascii(
    stage1_bgr: np.ndarray,
    code_level: float = 0.70,
    cell_size: int = 9,
    bg_hex: str = DEFAULT_BG_HEX,
    glitch_strength: float = 0.65,
    void_fill: float = 0.65,
    warp_strength: float = 0.0,
    warp_style: str = "combo",
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Convert an already-rendered BSOD Chroma Edge Glitch image into progressive ASCII/code frames.

    Reads the ACTUAL pixel values (foreground activation & exact white/cyan/green/magenta chroma
    colors) of `stage1_bgr` so subsequent video frames lock seamlessly onto the preceding frame's
    exact geometry and chroma palette:
      - code_level = 0.00: returns stage1_bgr unchanged
      - code_level ~ 0.30: bright/glitched edge cells begin converting in-place to pixel-colored
                           ASCII glyphs while untouched dithered pixels stay pixel-identical
      - code_level ~ 0.60: wires, poles, pylon, and denser clouds convert into rich alphanumeric
                           & hex/code tokens painted in each cell's exact chroma/white pixel color
      - code_level ~ 0.85: full pixel-colored ASCII/code mosaic locked to stage1_bgr's pixel field
      - code_level = 1.00: full code-ification with corrupted hex/code bleeding into BSOD blue sky
    """
    lvl = float(np.clip(code_level, 0.0, 1.0))
    ws = float(np.clip(warp_strength, 0.0, 1.0))
    if lvl <= 0.0 and ws <= 0.0:
        return stage1_bgr.copy(), []

    # Optional Pre-ASCII 2D geometric warp: bends/smears/shatters Stage 1 form BEFORE ASCII sampling
    if ws > 0.0:
        stage1_bgr = warp_bsod_geometry(
            stage1_bgr,
            strength=ws,
            style=warp_style,
            bg_hex=bg_hex,
            seed=seed,
        )
        if lvl <= 0.0:
            return stage1_bgr, []

    h, w = stage1_bgr.shape[:2]
    bg_bgr = np.array(hex_to_bgr(bg_hex), dtype=np.float32)
    bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))

    # Compute per-pixel foreground energy relative to BSOD background color
    diff_vec = stage1_bgr.astype(np.float32) - bg_bgr.reshape(1, 1, 3)
    fg_energy = np.clip(np.linalg.norm(diff_vec, axis=2) / 345.0, 0.0, 1.0).astype(np.float32)

    ch = max(6, int(cell_size))
    cw = max(5, int(round(ch * 0.66)))
    cols = max(1, w // cw)
    rows = max(1, h // ch)

    # Structure-tensor orientation computed directly from stage1_bgr's foreground energy
    gx = cv2.Sobel(fg_energy, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fg_energy, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.resize(gx * gx, (cols, rows), interpolation=cv2.INTER_AREA)
    jyy = cv2.resize(gy * gy, (cols, rows), interpolation=cv2.INTER_AREA)
    jxy = cv2.resize(gx * gy, (cols, rows), interpolation=cv2.INTER_AREA)
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tangent_deg = (np.degrees(grad_angle) + 90.0) % 180.0
    trace = jxx + jyy + 1e-6
    coherence = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * (jxy ** 2), 0.0)) / trace

    rng = np.random.default_rng(seed + 521)

    # Coherent left-to-right token stream grid so code tokens (0x4E, NULL, SEG#, XOR...) read naturally
    token_grid = [[" "] * cols for _ in range(rows)]
    for r in range(rows):
        c = 0
        while c < cols:
            if rng.random() < (0.28 + 0.45 * lvl):
                tok = _CODE_TOKENS[int(rng.integers(0, len(_CODE_TOKENS)))]
                for ch_t in tok:
                    if c < cols:
                        token_grid[r][c] = ch_t
                        c += 1
                if c < cols and rng.random() < 0.65:
                    token_grid[r][c] = str(rng.choice([" ", ":", ";", "_", "/", ".", "|"]))
                    c += 1
            else:
                token_grid[r][c] = _CODE_CORE[int(rng.integers(0, len(_CODE_CORE)))]
                c += 1

    # At lower code_level, start from stage1_bgr so unconverted cells stay pixel-identical;
    # at high code_level (>= 0.80), start from clean BSOD blue for pure code mosaic.
    if lvl < 0.82:
        base_rgb = cv2.cvtColor(stage1_bgr, cv2.COLOR_BGR2RGB)
        canvas = Image.fromarray(base_rgb, mode="RGB")
    else:
        canvas = Image.new("RGB", (w, h), bg_rgb)

    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"
    font = _load_font(max(7, int(round(ch * 1.06))))

    # Fraction of active cells converted into ASCII/code grows smoothly with code_level
    # (1.0 when lvl >= 0.82 so every cell is ASCII-fied in the late frames)
    convert_prob_edge = min(1.0, 0.32 + 0.95 * lvl)
    convert_prob_fill = min(1.0, max(0.0, (lvl - 0.15) / 0.65))
    # Probability that a converted cell uses alphanumeric/code tokens instead of pure directional lines
    alnum_prob = float(np.clip((lvl - 0.10) / 0.72, 0.12, 1.0))
    # Adaptive void fill: when code_level approaches 1.0, populate empty BSOD blue voids evenly with
    # dim-to-mid ambient hex/code so large open skies/grounds don't stay blank before the finale
    vf = float(np.clip(void_fill, 0.0, 1.0))
    void_ramp = float(np.clip((lvl - 0.68) / 0.32, 0.0, 1.0))
    local_act_map = cv2.boxFilter(fg_energy, cv2.CV_32F, (41, 41))
    local_act_grid = cv2.resize(local_act_map, (cols, rows), interpolation=cv2.INTER_AREA)

    # Subtle row-level glitch horizontal offset for converted glyphs
    s = float(np.clip(glitch_strength, 0.0, 1.0))
    row_x_shifts = np.zeros(rows, dtype=np.int32)
    if s > 0.0:
        torn_rows = rng.random(rows) < (0.14 + 0.20 * lvl) * s
        max_rx = max(2, int(cw * (1.2 + 2.0 * lvl) * s))
        shifts = rng.integers(-max_rx, max_rx + 1, size=rows)
        row_x_shifts[torn_rows] = shifts[torn_rows]

    text_rows: list[str] = []
    # Pre-split BGR to float for fast block color sampling
    bgr_f = stage1_bgr.astype(np.float32)

    for r in range(rows):
        y0 = r * ch
        y1 = min(h, y0 + ch)
        row_chars: list[str] = []
        rx_shift = int(row_x_shifts[r])

        for c in range(cols):
            x0 = c * cw
            x1 = min(w, x0 + cw)

            cell_e = fg_energy[y0:y1, x0:x1]
            e_max = float(cell_e.max())
            e_mean = float(cell_e.mean())
            ang = float(tangent_deg[r, c])
            coh = float(coherence[r, c])

            is_strong = (e_max >= 0.58 and e_mean >= 0.14) or (e_mean >= 0.36)
            is_active = e_max >= 0.26 and e_mean >= 0.05

            ch_out = " "

            if is_strong or is_active:
                should_convert = (
                    (lvl >= 0.82)
                    or (is_strong and rng.random() < convert_prob_edge)
                    or ((not is_strong) and rng.random() < convert_prob_fill)
                )

                if should_convert:
                    # Sample EXACT dominant foreground pixel color from stage1_bgr (excluding BSOD blue bg)
                    cell_pix = bgr_f[y0:y1, x0:x1]
                    act_mask = cell_e > 0.18
                    if np.any(act_mask):
                        weights = (cell_e[act_mask] ** 2)[:, None]
                        fg_bgr = (cell_pix[act_mask] * weights).sum(axis=0) / (weights.sum() + 1e-6)
                    else:
                        fg_bgr = np.array([255.0, 255.0, 255.0], dtype=np.float32)

                    # Modulate glyph brightness slightly by cell density so depth/clouds remain readable
                    bright_scale = 1.0 if is_strong else float(np.clip(0.68 + 0.50 * e_mean, 0.68, 1.0))
                    # Blend toward bg_bgr by (1 - bright_scale) so dim cloud glyphs sit naturally in BSOD space
                    col_bgr = bg_bgr * (1.0 - bright_scale) + fg_bgr * bright_scale
                    glyph_rgb = (
                        int(np.clip(round(col_bgr[2]), 0, 255)),
                        int(np.clip(round(col_bgr[1]), 0, 255)),
                        int(np.clip(round(col_bgr[0]), 0, 255)),
                    )

                    # Choose character based on cell pixel energy + orientation + code_level
                    if is_strong:
                        if rng.random() < alnum_prob:
                            cand = token_grid[r][c]
                            if cand == " ":
                                cand = _CODE_CORE[int(rng.integers(0, len(_CODE_CORE)))]
                            ch_out = cand
                        else:
                            if e_mean > 0.58 and coh < 0.36:
                                ch_out = "@" if e_mean > 0.75 else "#"
                            elif coh < 0.30:
                                ch_out = "X" if e_mean > 0.45 else "+"
                            elif ang < 20.0 or ang >= 160.0:
                                ch_out = "=" if e_mean > 0.35 else "-"
                            elif ang < 70.0:
                                ch_out = "\\"
                            elif ang < 110.0:
                                ch_out = "|"
                            else:
                                ch_out = "/"
                    else:
                        # Mid/light dithered cloud & foliage pixel cells
                        if e_mean > 0.24:
                            if rng.random() < alnum_prob:
                                cand = token_grid[r][c]
                                ch_out = cand if cand != " " else _CODE_MID[int(rng.integers(0, len(_CODE_MID)))]
                            else:
                                ch_out = "+" if (r + c) % 2 == 0 else ";"
                        elif e_mean > 0.11:
                            if rng.random() < alnum_prob:
                                ch_out = _CODE_MID[int(rng.integers(0, len(_CODE_MID)))]
                            else:
                                ch_out = ":"
                        else:
                            if rng.random() < (alnum_prob * 0.85):
                                ch_out = _CODE_LIGHT[int(rng.integers(0, len(_CODE_LIGHT)))]
                            else:
                                ch_out = "."

                    # Clear cell to BSOD blue when replacing in-place on top of stage1_bgr
                    if lvl < 0.82:
                        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg_rgb)
                    draw.text((x0 + rx_shift, y0), ch_out, fill=glyph_rgb, font=font)

            elif void_ramp > 0.0 and vf > 0.0:
                # Adaptive void fill: emptier BSOD regions receive steadier ambient code fabric
                emptiness = float(np.clip(1.0 - float(local_act_grid[r, c]) * 2.1, 0.28, 1.0))
                cell_void_prob = void_ramp * vf * (0.45 + 0.52 * emptiness)
                if rng.random() < cell_void_prob:
                    cand = token_grid[r][c]
                    if cand == " ":
                        cand = _CODE_MID[int(rng.integers(0, len(_CODE_MID)))]
                    ch_out = cand.lower() if rng.random() < 0.48 else cand
                    bleed_t = 0.34 + 0.24 * void_ramp * (0.55 + 0.45 * float(rng.random()))
                    col_bgr = bg_bgr * (1.0 - bleed_t) + np.array([255.0, 255.0, 255.0]) * bleed_t
                    bleed_rgb = (int(col_bgr[2]), int(col_bgr[1]), int(col_bgr[0]))
                    draw.text((x0 + rx_shift, y0), ch_out, fill=bleed_rgb, font=font)

            row_chars.append(ch_out)
        text_rows.append("".join(row_chars))

    out_bgr = cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # Apply light horizontal micro-scanline tears for kinetic video-frame glitch feel
    if s > 0.0 and lvl >= 0.25:
        num_tears = max(6, int((h / 32.0) * s * (0.5 + 0.8 * lvl)))
        max_shift = max(3, int(w * (0.012 + 0.015 * lvl) * s))
        for _ in range(num_tears):
            y0 = int(rng.integers(0, max(1, h - 7)))
            bh = int(rng.integers(2, max(4, int(7 * s) + 2)))
            y1 = min(h, y0 + bh)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                out_bgr[y0:y1] = np.roll(out_bgr[y0:y1], shift, axis=1)

    # Optional Post-ASCII kinetic finish: channel-differential warp & sync-loss smear on glyphs
    if ws > 0.0:
        out_bgr = warp_ascii_chromatic_finish(
            out_bgr,
            strength=ws * 0.65,
            style=warp_style,
            bg_hex=bg_hex,
            seed=seed,
        )

    return out_bgr, text_rows
