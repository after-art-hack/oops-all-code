"""BSOD duotone color rendering and optional chromatic/CRT post-processing."""

from __future__ import annotations

import cv2
import numpy as np


# Measured directly from the Reels BSOD reference background (#0132D5)
DEFAULT_BG_HEX = "#0132D5"
DEFAULT_FG_HEX = "#FFFFFF"


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to OpenCV (B, G, R) tuple."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b, g, r)


def render_bsod_duotone(
    intensity_mask: np.ndarray,
    bg_hex: str = DEFAULT_BG_HEX,
    fg_hex: str = DEFAULT_FG_HEX,
    chromatic_shift: int = 1,
    glow: float = 0.0,
    edge_chroma: float = 0.0,
    edge_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Map [0.0, 1.0] mask to BSOD blue-to-white BGR image with optional chromatic glitch fringe."""
    mask = np.clip(intensity_mask.astype(np.float32), 0.0, 1.0)
    bg = np.array(hex_to_bgr(bg_hex), dtype=np.float32).reshape(1, 1, 3)
    fg = np.array(hex_to_bgr(fg_hex), dtype=np.float32).reshape(1, 1, 3)

    if chromatic_shift > 0:
        s = int(chromatic_shift)
        # Subtle RGB channel misregistration (pale cyan/lavender edge fringe like CRT/VHS)
        m_b = np.roll(mask, -s, axis=1)
        m_g = mask
        m_r = np.roll(mask, s, axis=1)
        m_3 = np.stack(
            [
                0.75 * mask + 0.25 * m_b,
                m_g,
                0.75 * mask + 0.25 * m_r,
            ],
            axis=-1,
        )
    else:
        m_3 = mask[:, :, None]

    out = bg * (1.0 - m_3) + fg * m_3

    # Optional sharp Neon Green / Cyan / Magenta chromatic glitch strictly along glitched edges
    ec = float(np.clip(edge_chroma, 0.0, 1.0))
    if ec > 0.0 and edge_mask is not None:
        em = (edge_mask > 0.36).astype(np.float32) * np.clip(edge_mask.astype(np.float32), 0.0, 1.0)
        dx = max(2, int(round(5 * ec)))
        dy = max(1, int(round(2 * ec)))
        e_cyan = np.roll(np.roll(em, -dx, axis=1), dy, axis=0)
        e_green = np.roll(np.roll(em, max(1, dx // 2), axis=1), -dy, axis=0)
        e_mag = np.roll(np.roll(em, dx, axis=1), 0, axis=0)

        only_ghost = np.clip(1.0 - mask * 0.85, 0.0, 1.0)
        # Keep distinct separated neon hues (Green / Magenta / Cyan) rather than washing to white
        out[:, :, 0] = np.clip(out[:, :, 0] + (e_cyan * 95.0 + e_mag * 110.0 - e_green * 120.0) * ec * only_ghost, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] + (e_green * 235.0 + e_cyan * 165.0 - e_mag * 45.0) * ec * only_ghost, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] + (e_mag * 245.0 - e_cyan * 40.0) * ec * only_ghost, 0, 255)

    if glow > 0.0:
        blur = cv2.GaussianBlur(out, (0, 0), 2.5)
        out = np.clip(out + blur * float(glow) * 0.25, 0.0, 255.0)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)
