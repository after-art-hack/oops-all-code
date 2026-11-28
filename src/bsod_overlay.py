"""BSOD monospace 1-bit text overlay and deterministic glitch generator."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from src.fonts import load_monospace_font


DEFAULT_BSOD_LINES = [
    "FATAL_SYSTEM_ERROR",
    "",
    "If this is the first time you've seen this stop",
    "error screen, restart your computer. If this",
    "screen appears again, follow these steps:",
    "",
    "Check to make sure any new hardware or software",
    "is properly installed.",
    "If this is a new installation, ask your hardware",
    "or software manufacturer for any Windows updates",
    "you might need.",
    "",
    "Technical information:",
    "*** STOP: 0x0000004E (0x0000008D, 0x00000007,",
    "    0x00000000, 0x00000000)",
    "*** PFN_LIST_CORRUPT",
    "",
    "A problem has been detected and Windows has been",
    "shut down to prevent damage to your computer.",
    "",
]

def _load_monospace_font(font_size: int):
    return load_monospace_font(font_size)


def render_bsod_text_mask(
    height: int,
    width: int,
    lines: list[str] | None = None,
    font_size: int | None = None,
    glitch_strength: float = 0.55,
    seed: int = 42,
) -> np.ndarray:
    """Render a tiled, corrupted 1-bit BSOD monospace text mask in {0.0, 1.0}."""
    text_lines = lines if lines else DEFAULT_BSOD_LINES
    if font_size is None:
        # Scale font size proportionally to image height so it feels authentic at any resolution
        font_size = max(11, min(22, int(round(height / 30.0))))

    font = _load_monospace_font(font_size)
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    # 1-bit aliased bitmap text (classic BSOD terminal crispness)
    draw.fontmode = "1"

    rng = np.random.default_rng(seed)
    line_height = max(font_size + 2, int(round(font_size * 1.18)))

    # Tile multiple offset BSOD columns across wide frames so text doesn't look cloned horizontally
    char_w = max(6, int(round(font_size * 0.62)))
    col_width = max(width, 54 * char_w) if width < 60 * char_w else 52 * char_w
    num_cols = max(1, (width // col_width) + 2)

    for col in range(num_cols):
        base_x = col * col_width - (font_size if col > 0 else 0)
        y = 4
        # Offset starting line per column for organic corrupted log feel
        idx = (col * 7) % len(text_lines)
        while y < height:
            raw_line = text_lines[idx % len(text_lines)]
            idx += 1
            if raw_line:
                x_jitter = int(rng.integers(-font_size, font_size)) if glitch_strength > 0 else 8
                draw.text((base_x + x_jitter, y), raw_line, fill=255, font=font)
            y += line_height

    mask = (np.asarray(canvas, dtype=np.float32) > 127.0).astype(np.float32)

    if glitch_strength > 0.0:
        mask = apply_text_glitch(mask, strength=glitch_strength, seed=seed + 101)

    return mask


def apply_text_glitch(mask: np.ndarray, strength: float = 0.55, seed: int = 143) -> np.ndarray:
    """Apply horizontal scanline band shifts and corrupted memory block dropouts."""
    h, w = mask.shape
    out = mask.copy()
    rng = np.random.default_rng(seed)
    s = float(np.clip(strength, 0.0, 1.0))

    # 1. Horizontal scanline band tearing (memory stride corruption)
    num_bands = max(4, int(14 * s))
    for _ in range(num_bands):
        band_h = int(rng.integers(max(3, h // 90), max(8, h // 18)))
        y0 = int(rng.integers(0, max(1, h - band_h)))
        shift = int(rng.integers(-int(w * 0.14 * s) - 2, int(w * 0.14 * s) + 3))
        out[y0 : y0 + band_h] = np.roll(out[y0 : y0 + band_h], shift, axis=1)

    # 2. Sparse rectangular corruption dropouts (empty blue pockets like in the reference)
    num_dropouts = max(2, int(10 * s))
    for _ in range(num_dropouts):
        bh = int(rng.integers(max(6, h // 45), max(14, h // 10)))
        bw = int(rng.integers(max(16, w // 14), max(32, w // 3)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        out[y0 : y0 + bh, x0 : x0 + bw] = 0.0

    return out


def composite_text(
    fg_bits: np.ndarray,
    text_bits: np.ndarray,
    fg_mask: np.ndarray,
    mode: str = "screen",
    text_opacity: float = 0.85,
) -> np.ndarray:
    """Composite 1-bit BSOD text with the 1-bit dithered foreground mask.

    Returns a continuous [0.0, 1.0] white-intensity mask for duotone rendering.
    """
    if mode == "none":
        return fg_bits.copy()
    if mode == "screen":
        return np.maximum(fg_bits, text_bits * float(text_opacity))
    if mode == "bg-only":
        bg_allow = (fg_mask < 0.35).astype(np.float32)
        return np.maximum(fg_bits, text_bits * bg_allow * float(text_opacity))
    if mode == "xor":
        # Authentic 1-bit VRAM XOR corruption
        fg_b = fg_bits > 0.5
        tx_b = text_bits > 0.5
        xored = np.logical_xor(fg_b, tx_b).astype(np.float32)
        # Preserve text_opacity in pure-text areas
        only_text = np.logical_and(~fg_b, tx_b)
        xored[only_text] = float(text_opacity)
        return xored
    raise ValueError(f"Unsupported text composite mode: {mode}")


def load_custom_lines(text_file: str | None) -> list[str] | None:
    """Load custom BSOD text lines from a UTF-8 text file if provided."""
    if not text_file:
        return None
    content = Path(text_file).read_text(encoding="utf-8")
    return content.splitlines()
