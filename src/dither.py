"""1-bit dithering algorithms (Atkinson, Floyd-Steinberg, Bayer, Threshold)."""

from __future__ import annotations

import cv2
import numpy as np


_BAYER_4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 16.0

_BAYER_8 = (
    np.array(
        [
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 64.0


def atkinson_dither(density: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Classic 1-bit Atkinson error diffusion (propagates 6/8 of quantization error)."""
    h, w = density.shape
    buf = density.astype(np.float32).tolist()
    out = [[0] * w for _ in range(h)]
    t = float(threshold)

    for y in range(h):
        row = buf[y]
        out_row = out[y]
        row_p1 = buf[y + 1] if y + 1 < h else None
        row_p2 = buf[y + 2] if y + 2 < h else None
        for x in range(w):
            old = row[x]
            if old >= t:
                out_row[x] = 1
                err = (old - 1.0) * 0.125
            else:
                err = old * 0.125

            if err != 0.0:
                if x + 1 < w:
                    row[x + 1] += err
                if x + 2 < w:
                    row[x + 2] += err
                if row_p1 is not None:
                    if x > 0:
                        row_p1[x - 1] += err
                    row_p1[x] += err
                    if x + 1 < w:
                        row_p1[x + 1] += err
                if row_p2 is not None:
                    row_p2[x] += err

    return np.asarray(out, dtype=np.float32)


def floyd_steinberg_dither(density: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Standard Floyd-Steinberg error diffusion."""
    h, w = density.shape
    buf = density.astype(np.float32).tolist()
    out = [[0] * w for _ in range(h)]
    t = float(threshold)

    for y in range(h):
        row = buf[y]
        out_row = out[y]
        row_p1 = buf[y + 1] if y + 1 < h else None
        for x in range(w):
            old = row[x]
            if old >= t:
                out_row[x] = 1
                err = old - 1.0
            else:
                err = old

            if err != 0.0:
                if x + 1 < w:
                    row[x + 1] += err * 0.4375
                if row_p1 is not None:
                    if x > 0:
                        row_p1[x - 1] += err * 0.1875
                    row_p1[x] += err * 0.3125
                    if x + 1 < w:
                        row_p1[x + 1] += err * 0.0625

    return np.asarray(out, dtype=np.float32)


def bayer_dither(density: np.ndarray, size: int = 4) -> np.ndarray:
    """Vectorized Bayer ordered dithering."""
    mat = _BAYER_4 if size == 4 else _BAYER_8
    h, w = density.shape
    tiled = np.tile(mat, (h // size + 1, w // size + 1))[:h, :w]
    return (density > tiled).astype(np.float32)


def apply_dither(
    density: np.ndarray,
    edge_lock: np.ndarray | None = None,
    method: str = "atkinson",
    pixel_scale: int = 1,
    edge_lock_threshold: float = 0.48,
) -> np.ndarray:
    """Convert a continuous density map into a 1-bit binary mask in {0.0, 1.0}.

    Supports optional coarse pixel_scale (downscale -> dither -> nearest upscale)
    and edge-locking so ultra-thin structures (wires, silhouettes) stay intact.
    """
    h, w = density.shape
    scale = max(1, int(pixel_scale))

    if scale > 1:
        sw = max(1, w // scale)
        sh = max(1, h // scale)
        work_density = cv2.resize(density, (sw, sh), interpolation=cv2.INTER_AREA)
        if edge_lock is not None:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (scale, scale))
            work_edge = cv2.resize(cv2.dilate(edge_lock, k), (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            work_edge = None
    else:
        work_density = density
        work_edge = edge_lock

    if method == "atkinson":
        bits = atkinson_dither(work_density)
    elif method == "floyd":
        bits = floyd_steinberg_dither(work_density)
    elif method == "bayer4":
        bits = bayer_dither(work_density, size=4)
    elif method == "bayer8":
        bits = bayer_dither(work_density, size=8)
    elif method == "threshold":
        bits = (work_density >= 0.45).astype(np.float32)
    else:
        raise ValueError(f"Unsupported dithering method: {method}")

    if work_edge is not None:
        bits = np.maximum(bits, (work_edge >= edge_lock_threshold).astype(np.float32))

    if scale > 1:
        bits = cv2.resize(bits, (w, h), interpolation=cv2.INTER_NEAREST)

    return (bits > 0.5).astype(np.float32)
