"""Pure OpenCV scene key-element extractor for semantic, restrained media-art VFX (v14).

Separates true scene structure and living subjects from fine background texture (brick mortar,
gravel, film grain) using purely classical 2D computer vision (zero deep learning):
  1. `macro_edges`: 2-pass bilateral-filtered architectural & subject contours (kills brick noise!)
  2. `motion_mask`: temporal difference + flow energy isolating moving elements (swaying shadows,
                    child, cat, waves, leaves)
  3. `subject_mask`: combined living-motion + Lab color-contrast saliency focusing on foreground
                     subjects (for Subject-First 순서 2 emergence & wavefront propagation)
  4. `select_semantic_spike_mask`: strict area-capped (10-18% Level 1) macroblock mask anchored
                                   to 1-2 semantic zones (never smearing the entire screen!)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SceneAnchors:
    """Semantic 2D maps in [0.0, 1.0] extracted from a video frame."""

    macro_edges: np.ndarray     # Clean architectural + subject contours (brick/grain filtered out)
    motion_mask: np.ndarray     # Living temporal motion (moving subject / swaying leaf shadows)
    subject_mask: np.ndarray    # Foreground subject saliency + motion (peaks on boy/cat/focal objects)
    subject_edges: np.ndarray   # Macro edges weighted strongly toward focal subjects & living motion
    wavefront_seed: np.ndarray  # Smooth priority field [0=first to convert, 1=last] for 순서 2!


def _norm_p(arr: np.ndarray, lo_p: float = 5.0, hi_p: float = 99.0) -> np.ndarray:
    a = arr.astype(np.float32)
    lo = float(np.percentile(a, lo_p))
    hi = float(np.percentile(a, hi_p))
    if hi - lo < 1e-5:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def extract_scene_anchors(
    curr_bgr: np.ndarray,
    prev_bgr: np.ndarray | None = None,
    temporal_ref_bgr: np.ndarray | None = None,
    flow: np.ndarray | None = None,
) -> SceneAnchors:
    """Extract texture-free macro edges, living temporal motion, and foreground subject saliency."""
    h, w = curr_bgr.shape[:2]

    # Work at half-res when > 720px wide for fast bilateral filtering, then upsample cleanly
    scale = 0.5 if w > 720 else 1.0
    if scale < 1.0:
        sw, sh = max(64, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(curr_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = curr_bgr
        sh, sw = h, w

    # 1. Macro structural edges: 2-pass edge-preserving bilateral filter erases brick/sand texture!
    bilat = cv2.bilateralFilter(small, d=9, sigmaColor=62, sigmaSpace=62)
    bilat = cv2.bilateralFilter(bilat, d=9, sigmaColor=55, sigmaSpace=55)
    gray_b = cv2.cvtColor(bilat, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    grad = _norm_p(np.sqrt(gx * gx + gy * gy), 35.0, 99.2)
    # Suppress low-level wall ripple cleanly so only crisp structural contours survive
    grad_clean = np.clip((grad - 0.24) / 0.68, 0.0, 1.0)

    med = float(np.median(gray_b))
    c_lo = int(max(18, 0.58 * med))
    c_hi = int(min(245, 1.38 * med))
    canny = cv2.Canny(gray_b, c_lo, c_hi).astype(np.float32) / 255.0

    macro_small = np.clip(np.maximum(grad_clean * 0.92, canny * 0.85), 0.0, 1.0)
    macro_edges = (
        cv2.resize(macro_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if scale < 1.0
        else macro_small
    ).astype(np.float32)

    # 2. Living temporal motion mask (isolates moving subjects + swaying tree-leaf shadows!)
    motion = np.zeros((h, w), dtype=np.float32)
    ref = temporal_ref_bgr if (temporal_ref_bgr is not None and temporal_ref_bgr.shape == curr_bgr.shape) else prev_bgr
    if ref is not None and ref.shape == curr_bgr.shape:
        # Compare lightly blurred frames so codec compression noise doesn't trigger false motion
        g_curr = cv2.GaussianBlur(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
        g_ref = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
        diff = np.abs(g_curr - g_ref)
        # Meaningful real movement > 5.5 gray levels
        diff_clean = np.clip((diff - 4.5) / 24.0, 0.0, 1.0)
        motion = np.maximum(motion, cv2.GaussianBlur(diff_clean, (0, 0), max(3.0, h * 0.012)))

    if flow is not None and flow.shape[:2] == (h, w):
        fmag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        f_clean = np.clip((fmag - 0.35) / 2.8, 0.0, 1.0)
        motion = np.maximum(motion, cv2.GaussianBlur(f_clean, (0, 0), max(3.0, h * 0.012)))

    motion_mask = np.clip(motion * 1.45, 0.0, 1.0).astype(np.float32)

    # 3. Foreground subject saliency (Lab color uniqueness vs broad architectural background!)
    lab = cv2.cvtColor(bilat, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Compare against strong broad surround & scene median so distinct subjects (blue shirt, cat,
    # doorway figure, bright shoes) pop cleanly against uniform terracotta brick & beige courtyard
    bg_l = float(np.median(lab[:, :, 0]))
    bg_a = float(np.median(lab[:, :, 1]))
    bg_b = float(np.median(lab[:, :, 2]))
    lab_broad = cv2.GaussianBlur(lab, (0, 0), max(14.0, sh * 0.14))

    # Color-chroma contrast (a, b channels distinguish blue/cool/white subjects from warm brick/ground!)
    d_global_ab = np.sqrt((lab[:, :, 1] - bg_a) ** 2 + (lab[:, :, 2] - bg_b) ** 2)
    d_local = np.sqrt(
        0.45 * (lab[:, :, 0] - lab_broad[:, :, 0]) ** 2
        + 1.35 * (lab[:, :, 1] - lab_broad[:, :, 1]) ** 2
        + 1.35 * (lab[:, :, 2] - lab_broad[:, :, 2]) ** 2
    )
    sal_small = _norm_p(0.55 * _norm_p(d_local, 25.0, 99.0) + 0.45 * _norm_p(d_global_ab, 35.0, 99.0), 25.0, 98.5)
    # Soft spatial prior: slightly down-weight extreme outer 6% borders where frame clutter sits
    yy_s, xx_s = np.mgrid[0:sh, 0:sw].astype(np.float32)
    border_y = np.clip(np.minimum(yy_s, sh - 1 - yy_s) / max(1.0, sh * 0.08), 0.25, 1.0)
    border_x = np.clip(np.minimum(xx_s, sw - 1 - xx_s) / max(1.0, sw * 0.04), 0.35, 1.0)
    sal_small = cv2.GaussianBlur(sal_small * border_y * border_x, (0, 0), max(3.0, sh * 0.02))
    saliency = (
        cv2.resize(sal_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if scale < 1.0
        else sal_small
    ).astype(np.float32)

    # Combine living temporal motion + Lab subject saliency + macro contour density!
    # Check max() (not 99.2 percentile) so even a small moving subject (boy/cat ~0.5% area) locks 순서 2!
    has_motion = float(motion_mask.max()) > 0.18
    if has_motion:
        mot_halo = cv2.GaussianBlur(
            cv2.dilate((motion_mask > 0.14).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))),
            (0, 0),
            max(14.0, h * 0.055),
        )
        mot_halo = _norm_p(mot_halo, 0.0, 99.9)
        subj_raw = 0.74 * mot_halo + 0.18 * saliency + 0.08 * cv2.GaussianBlur(macro_edges, (0, 0), max(4.0, h * 0.015))
    else:
        subj_raw = 0.72 * saliency + 0.28 * cv2.GaussianBlur(macro_edges, (0, 0), max(4.0, h * 0.015))
    subject_mask = _norm_p(subj_raw, 15.0, 99.5)

    # Subject-weighted macro edges (crisp contours around boy/cat/moving shadows + dominant frames)
    subj_dil = cv2.dilate(subject_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    subject_edges = np.clip(macro_edges * (0.22 + 0.95 * subj_dil), 0.0, 1.0).astype(np.float32)

    # 4. Subject-First Wavefront Priority Field (순서 2: 0.0 = subject/motion converts FIRST, 1.0 = outer wall LAST!)
    seed_bin = ((subject_mask > 0.52) | (motion_mask > 0.42)).astype(np.uint8)
    if np.any(seed_bin):
        dist = cv2.distanceTransform(1 - seed_bin, cv2.DIST_L2, 5).astype(np.float32)
        dist_n = np.clip(dist / max(24.0, float(min(h, w)) * 0.95), 0.0, 1.0)
    else:
        dist_n = 1.0 - subject_mask

    # Blend distance-from-subject with inverted macro_edges so architectural lines follow right after subjects!
    wavefront_seed = np.clip(dist_n * 0.74 + (1.0 - macro_edges) * 0.16 + (1.0 - subject_mask) * 0.10, 0.0, 1.0)

    return SceneAnchors(
        macro_edges=macro_edges,
        motion_mask=motion_mask,
        subject_mask=subject_mask,
        subject_edges=subject_edges,
        wavefront_seed=wavefront_seed.astype(np.float32),
    )


def select_semantic_spike_mask(
    anchors: SceneAnchors,
    max_area_ratio: float = 0.15,
    mb: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Build a strict area-capped (Level 1: 10-18%) macroblock mask anchored to 1-2 semantic zones.

    Guarantees datamosh NEVER overwhelms or smears the entire screen — keeps 82-90% of the
    composition razor-sharp and untouched while targeting focal subject / motion / macro contours.
    """
    h, w = anchors.macro_edges.shape[:2]
    cap = float(np.clip(max_area_ratio, 0.04, 0.35))
    gh, gw = max(2, h // mb), max(2, w // mb)
    rng = np.random.default_rng(seed + 6103)

    # Score every macroblock by Subject-First priority (subject + motion + macro contour)
    subj_g = cv2.resize(anchors.subject_mask, (gw, gh), interpolation=cv2.INTER_AREA)
    mot_g = cv2.resize(anchors.motion_mask, (gw, gh), interpolation=cv2.INTER_AREA)
    edge_g = cv2.resize(anchors.macro_edges, (gw, gh), interpolation=cv2.INTER_AREA)

    # Smooth spatial cluster selector so blocks form 1-2 cohesive architectural/subject zones
    # rather than noisy isolated single-block confetti!
    cluster_noise = cv2.resize(
        rng.random((max(2, gh // 3), max(2, gw // 4))).astype(np.float32),
        (gw, gh),
        interpolation=cv2.INTER_CUBIC,
    )
    score_g = 0.44 * subj_g + 0.28 * mot_g + 0.16 * edge_g + 0.12 * cluster_noise

    # Strict hard cap: pick ONLY the top `cap` fraction of macroblocks!
    k_blocks = max(2, int(round(gh * gw * cap)))
    flat = score_g.ravel()
    if k_blocks >= flat.size:
        mask_g = np.ones((gh, gw), dtype=bool)
    else:
        thresh = float(np.partition(flat, flat.size - k_blocks)[flat.size - k_blocks])
        mask_g = score_g >= thresh

    # Morphological closing on the tiny grid removes isolated 1-block dust so zones look surgical
    k3 = np.ones((2, 2), dtype=np.uint8)
    mask_u8 = cv2.morphologyEx(mask_g.astype(np.uint8), cv2.MORPH_OPEN, k3)
    if not np.any(mask_u8):
        mask_u8 = mask_g.astype(np.uint8)

    mask_full = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask_full
