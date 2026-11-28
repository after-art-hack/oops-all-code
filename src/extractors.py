"""Feature, edge, thin-structure, and texture density extractors."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DensityResult:
    """Intermediate density and edge-lock maps in [0.0, 1.0]."""

    density: np.ndarray
    edge_lock: np.ndarray
    fg_mask: np.ndarray


def _normalize_percentile(arr: np.ndarray, low_p: float = 2.0, high_p: float = 99.0) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo = float(np.percentile(arr, low_p))
    hi = float(np.percentile(arr, high_p))
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def extract_thin_structures(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract thin dark lines, thin bright highlights, and multi-scale edges.

    Uses morphological Black-Hat / Top-Hat so 1-2px power lines, lattice frames,
    and fine bevel highlights survive without being wiped out by smoothing.
    """
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    bh3 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k3).astype(np.float32)
    bh5 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k5).astype(np.float32)
    bh9 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k9).astype(np.float32)
    thin_dark = np.maximum(np.maximum(bh3, bh5 * 0.9), bh9 * 0.65)
    thin_dark = _normalize_percentile(thin_dark, 50.0, 99.5)

    th5 = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k5).astype(np.float32)
    th9 = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k9).astype(np.float32)
    thin_bright = np.maximum(th5, th9 * 0.7)
    thin_bright = _normalize_percentile(thin_bright, 55.0, 99.5)

    gray_f = gray.astype(np.float32) / 255.0
    g_small = cv2.GaussianBlur(gray_f, (0, 0), 0.8)
    g_large = cv2.GaussianBlur(gray_f, (0, 0), 2.4)
    dog = np.abs(g_small - g_large)

    sx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(sx, sy)

    edges = np.clip(0.55 * _normalize_percentile(grad, 40.0, 99.0) + 0.55 * _normalize_percentile(dog, 40.0, 99.0), 0.0, 1.0)
    return thin_dark, thin_bright, edges


def extract_texture_density(gray: np.ndarray, sigma: float = 2.6) -> np.ndarray:
    """Compute local standard deviation to separate textured areas from flat gradients."""
    gray_f = gray.astype(np.float32) / 255.0
    mean = cv2.GaussianBlur(gray_f, (0, 0), sigma)
    mean_sq = cv2.GaussianBlur(gray_f * gray_f, (0, 0), sigma)
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return _normalize_percentile(local_std, 20.0, 98.5)


def build_density_map(
    bgr: np.ndarray,
    preset: str = "structure",
    detail_boost: float = 1.0,
    threshold_bias: float = 0.0,
) -> DensityResult:
    """Build a foreground white-density map and thin-edge lock map for 1-bit BSOD rendering.

    Presets:
      - 'shadow': Faithful to the Reels BSOD reference (bright blue sky -> clean blue,
                  dark foliage/pylon/wires -> dense white stippling & crisp white lines).
      - 'structure': Structure/texture-first mapping for general scenes (e.g., train window)
                     where smooth dark skies or smooth bright panels should stay BSOD blue
                     while poles, wires, clouds, bezels, and rails pop in 1-bit white.
      - 'wireframe': High-precision edge/line extraction with minimal surface fill.
    """
    if preset not in ("structure", "shadow", "wireframe"):
        raise ValueError(f"Unsupported preset: {preset}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thin_dark, thin_bright, edges = extract_thin_structures(gray)
    tex_fine = extract_texture_density(gray, sigma=1.8)
    tex_mid = extract_texture_density(gray, sigma=4.0)
    texture = np.clip(0.65 * tex_fine + 0.35 * tex_mid, 0.0, 1.0)

    b_ch = bgr[:, :, 0].astype(np.float32) / 255.0
    g_ch = bgr[:, :, 1].astype(np.float32) / 255.0
    r_ch = bgr[:, :, 2].astype(np.float32) / 255.0
    luma = gray.astype(np.float32) / 255.0
    inv_luma = 1.0 - luma

    # Identify smooth sky-like or flat low-variance areas
    blueness = np.clip((b_ch - r_ch) * 1.8, 0.0, 1.0)
    smooth_mask = np.clip(1.0 - texture * 1.8, 0.0, 1.0)

    if preset == "shadow":
        # Push bright sky strongly to 0 while giving dark foliage rich stippled range (0.35..0.82)
        sky_suppress = np.clip(blueness * smooth_mask * (luma > 0.36).astype(np.float32), 0.0, 1.0)
        tone = np.clip((inv_luma - 0.36) / 0.56, 0.0, 1.0)
        # Keep foliage stippled with blue micro-gaps rather than solid white blocks
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray).astype(np.float32) / 255.0
        foliage_grain = np.clip(0.32 + 0.42 * (1.0 - clahe) + 0.36 * tex_fine, 0.0, 0.84)
        dark_fill = tone * foliage_grain * (1.0 - 0.88 * sky_suppress)

        line_signal = np.clip(1.45 * thin_dark + 0.55 * edges, 0.0, 1.0)
        density = np.maximum(dark_fill, line_signal * 0.94)
        edge_lock = np.clip(thin_dark * 1.55 + edges * 0.45, 0.0, 1.0)

    elif preset == "structure":
        # Suppress smooth flat regions (both dark smooth sky & smooth metallic panels)
        # Emphasize high-frequency textures (clouds, gravel, foliage), edges, and thin dark silhouettes
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray).astype(np.float32) / 255.0
        local_bg = cv2.GaussianBlur(luma, (0, 0), 22.0)
        local_dark_silhouette = np.clip((local_bg - luma) * 3.0, 0.0, 1.0)
        local_bright_pop = np.clip((luma - local_bg) * 2.8, 0.0, 1.0)

        # Combine local structural contrast + texture + cloud volume + multi-scale edges
        structural_fill = (
            0.52 * texture
            + 0.48 * local_dark_silhouette
            + 0.50 * local_bright_pop * (0.45 + 0.55 * texture)
            + 0.18 * (1.0 - clahe) * texture
        )
        # Suppress smooth gradients cleanly into pure BSOD blue; cap fill so stippling stays airy
        structural_fill = np.clip((structural_fill - 0.14) / 0.78, 0.0, 0.88)

        line_signal = np.clip(1.35 * thin_dark + 0.55 * thin_bright + 0.72 * edges, 0.0, 1.0)
        density = np.maximum(structural_fill, line_signal * 0.92)
        edge_lock = np.clip(thin_dark * 1.45 + edges * 0.55, 0.0, 1.0)

    else:  # wireframe
        v = float(np.median(gray))
        lo = int(max(10, 0.55 * v))
        hi = int(min(255, 1.35 * v))
        canny = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.7), lo, hi).astype(np.float32) / 255.0
        density = np.clip(0.85 * thin_dark + 0.45 * thin_bright + 0.75 * edges + 0.90 * canny, 0.0, 1.0)
        density = np.clip((density - 0.18) / 0.72, 0.0, 1.0)
        edge_lock = np.clip(np.maximum(canny, thin_dark * 1.1), 0.0, 1.0)

    density = np.clip(density * float(detail_boost) + float(threshold_bias), 0.0, 1.0).astype(np.float32)
    edge_lock = np.clip(edge_lock * float(detail_boost), 0.0, 1.0).astype(np.float32)

    # Smooth foreground presence mask (used for bg-only text masking)
    fg_mask = cv2.GaussianBlur((density > 0.28).astype(np.float32), (0, 0), 3.0)
    fg_mask = np.clip(fg_mask * 1.6, 0.0, 1.0)
    return DensityResult(density=density, edge_lock=edge_lock, fg_mask=fg_mask)
