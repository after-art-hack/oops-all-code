"""Pure OpenCV scene key-element extractor for semantic, restrained media-art VFX (v14.1).

Separates true scene structure, architectural apertures, and living subjects from fine background
texture (brick mortar, gravel, film grain) using purely classical 2D computer vision (zero DL):
  1. `macro_edges`: 2-pass bilateral-filtered architectural & subject contours (kills brick noise!)
  2. `motion_mask`: temporal difference + flow energy isolating moving living elements (boy/cat/leaves)
  3. `aperture_mask`: dark architectural openings & structural pockets (open doorway, windows, under-porch)
  4. `subject_mask`: living-motion + Lab color-contrast saliency focusing on foreground subjects
  5. `wavefront_seed`: priority field [0=first to convert, 1=last] supporting BOTH:
       - `arch-first`    (순서 1): architectural apertures, frames & shadows FIRST -> moving subject LAST!
       - `subject-first` (순서 2): moving subject (boy/cat) FIRST -> expands outward to house & courtyard!
  6. `select_semantic_spike_mask`: strict Level-1 area-capped (10-18%) macroblock mask respecting order.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


PROGRESSION_ORDERS = ("arch-first", "subject-first")


@dataclass
class SceneAnchors:
    """Semantic 2D maps in [0.0, 1.0] extracted from a video frame."""

    macro_edges: np.ndarray      # Clean architectural + subject contours (brick/grain filtered out)
    motion_mask: np.ndarray      # Living temporal motion (moving subject / swaying leaf shadows)
    aperture_mask: np.ndarray    # Architectural openings & shadow pockets (doorway/windows/under-porch)
    subject_mask: np.ndarray     # Foreground subject saliency + motion (peaks on boy/cat/focal objects)
    subject_protect: np.ndarray  # Smooth protection halo around moving subject (for 순서 1 preservation!)
    subject_edges: np.ndarray    # Macro edges weighted strongly toward focal subjects & living motion
    wavefront_seed: np.ndarray   # Priority field [0=first to convert, 1=last]
    progression_order: str = "arch-first"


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
    progression_order: str = "arch-first",
) -> SceneAnchors:
    """Extract texture-free macro edges, temporal motion, apertures, and progression wavefront."""
    if progression_order not in PROGRESSION_ORDERS:
        raise ValueError(f"Unsupported progression_order: {progression_order}. Choose from {PROGRESSION_ORDERS}")

    h, w = curr_bgr.shape[:2]

    scale = 0.5 if w > 720 else 1.0
    if scale < 1.0:
        sw, sh = max(64, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(curr_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = curr_bgr
        sh, sw = h, w

    # 1. Macro structural edges: 2-pass bilateral filter erases brick/sand texture cleanly!
    bilat = cv2.bilateralFilter(small, d=9, sigmaColor=62, sigmaSpace=62)
    bilat = cv2.bilateralFilter(bilat, d=9, sigmaColor=55, sigmaSpace=55)
    gray_b = cv2.cvtColor(bilat, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    grad = _norm_p(np.sqrt(gx * gx + gy * gy), 35.0, 99.2)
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

    # 2. Architectural apertures & shadow pockets (doorway interior, windows, under-porch, leaf shadows!)
    luma_b = gray_b.astype(np.float32) / 255.0
    broad_luma = cv2.GaussianBlur(luma_b, (0, 0), max(14.0, sh * 0.14))
    # Darker enclosed regions relative to surrounding walls/courtyard
    dark_cavities = np.clip((broad_luma - luma_b) * 3.2, 0.0, 1.0)
    abs_dark = np.clip((0.46 - luma_b) / 0.34, 0.0, 1.0)
    ap_small = cv2.GaussianBlur(np.clip(0.65 * dark_cavities + 0.35 * abs_dark, 0.0, 1.0), (0, 0), max(2.0, sh * 0.012))
    aperture_mask = (
        cv2.resize(ap_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if scale < 1.0
        else ap_small
    ).astype(np.float32)
    aperture_mask = _norm_p(aperture_mask, 20.0, 98.5)

    # 3. Living temporal motion mask (isolates moving subjects like boy/cat!)
    motion = np.zeros((h, w), dtype=np.float32)
    ref = temporal_ref_bgr if (temporal_ref_bgr is not None and temporal_ref_bgr.shape == curr_bgr.shape) else prev_bgr
    if ref is not None and ref.shape == curr_bgr.shape:
        g_curr = cv2.GaussianBlur(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
        g_ref = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
        diff = np.abs(g_curr - g_ref)
        diff_clean = np.clip((diff - 4.5) / 24.0, 0.0, 1.0)
        motion = np.maximum(motion, cv2.GaussianBlur(diff_clean, (0, 0), max(3.0, h * 0.012)))

    if flow is not None and flow.shape[:2] == (h, w):
        fmag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        f_clean = np.clip((fmag - 0.35) / 2.8, 0.0, 1.0)
        motion = np.maximum(motion, cv2.GaussianBlur(f_clean, (0, 0), max(3.0, h * 0.012)))

    motion_mask = np.clip(motion * 1.45, 0.0, 1.0).astype(np.float32)

    # 4. Foreground subject saliency (Lab color uniqueness vs broad architectural background!)
    lab = cv2.cvtColor(bilat, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_a = float(np.median(lab[:, :, 1]))
    bg_b = float(np.median(lab[:, :, 2]))
    lab_broad = cv2.GaussianBlur(lab, (0, 0), max(14.0, sh * 0.14))

    d_global_ab = np.sqrt((lab[:, :, 1] - bg_a) ** 2 + (lab[:, :, 2] - bg_b) ** 2)
    d_local = np.sqrt(
        0.45 * (lab[:, :, 0] - lab_broad[:, :, 0]) ** 2
        + 1.35 * (lab[:, :, 1] - lab_broad[:, :, 1]) ** 2
        + 1.35 * (lab[:, :, 2] - lab_broad[:, :, 2]) ** 2
    )
    sal_small = _norm_p(0.55 * _norm_p(d_local, 25.0, 99.0) + 0.45 * _norm_p(d_global_ab, 35.0, 99.0), 25.0, 98.5)
    yy_s, xx_s = np.mgrid[0:sh, 0:sw].astype(np.float32)
    border_y = np.clip(np.minimum(yy_s, sh - 1 - yy_s) / max(1.0, sh * 0.08), 0.25, 1.0)
    border_x = np.clip(np.minimum(xx_s, sw - 1 - xx_s) / max(1.0, sw * 0.04), 0.35, 1.0)
    sal_small = cv2.GaussianBlur(sal_small * border_y * border_x, (0, 0), max(3.0, sh * 0.02))
    saliency = (
        cv2.resize(sal_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if scale < 1.0
        else sal_small
    ).astype(np.float32)

    has_motion = float(motion_mask.max()) > 0.18
    if has_motion:
        mot_halo = cv2.GaussianBlur(
            cv2.dilate((motion_mask > 0.14).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))),
            (0, 0),
            max(14.0, h * 0.055),
        )
        mot_halo = _norm_p(mot_halo, 0.0, 99.9)
        subj_raw = 0.74 * mot_halo + 0.18 * saliency + 0.08 * cv2.GaussianBlur(macro_edges, (0, 0), max(4.0, h * 0.015))
        # Wide protective sanctuary around the living subject (boy & cat) for 순서 1 (`arch-first`)!
        protect_dil = cv2.dilate((motion_mask > 0.12).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)))
        subject_protect = _norm_p(cv2.GaussianBlur(protect_dil, (0, 0), max(18.0, h * 0.075)), 0.0, 99.5)
    else:
        subj_raw = 0.72 * saliency + 0.28 * cv2.GaussianBlur(macro_edges, (0, 0), max(4.0, h * 0.015))
        subject_protect = np.clip((saliency - 0.55) / 0.45, 0.0, 1.0).astype(np.float32)

    subject_mask = _norm_p(subj_raw, 15.0, 99.5)

    subj_dil = cv2.dilate(subject_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    subject_edges = np.clip(macro_edges * (0.22 + 0.95 * subj_dil), 0.0, 1.0).astype(np.float32)

    # 5. Wavefront Priority Field [0.0 = converts FIRST, 1.0 = converts LAST]
    if progression_order == "arch-first":
        # 순서 1: Architectural apertures (doorway, windows, under-porch) + macro edges convert FIRST;
        # moving focal subject (boy & cat!) is actively protected until the very end of the bridge!
        arch_seed_bin = (((aperture_mask > 0.50) | (macro_edges > 0.55)) & (subject_protect < 0.35)).astype(np.uint8)
        if np.any(arch_seed_bin):
            dist = cv2.distanceTransform(1 - arch_seed_bin, cv2.DIST_L2, 5).astype(np.float32)
            dist_n = np.clip(dist / max(24.0, float(min(h, w)) * 0.72), 0.0, 1.0)
        else:
            dist_n = 1.0 - aperture_mask
        wavefront_raw = (
            0.46 * dist_n
            + 0.26 * (1.0 - aperture_mask)
            + 0.14 * (1.0 - macro_edges)
            + 0.52 * subject_protect  # Strong protection pushes boy & cat to the very end!
        )
        wavefront_seed = _norm_p(wavefront_raw, 1.0, 99.5)
    else:
        # 순서 2: Moving subject (boy & cat) converts FIRST and radiates outward!
        seed_bin = ((subject_mask > 0.52) | (motion_mask > 0.42)).astype(np.uint8)
        if np.any(seed_bin):
            dist = cv2.distanceTransform(1 - seed_bin, cv2.DIST_L2, 5).astype(np.float32)
            dist_n = np.clip(dist / max(24.0, float(min(h, w)) * 0.95), 0.0, 1.0)
        else:
            dist_n = 1.0 - subject_mask
        wavefront_seed = np.clip(dist_n * 0.74 + (1.0 - macro_edges) * 0.16 + (1.0 - subject_mask) * 0.10, 0.0, 1.0)

    return SceneAnchors(
        macro_edges=macro_edges,
        motion_mask=motion_mask,
        aperture_mask=aperture_mask,
        subject_mask=subject_mask,
        subject_protect=subject_protect.astype(np.float32),
        subject_edges=subject_edges,
        wavefront_seed=wavefront_seed.astype(np.float32),
        progression_order=progression_order,
    )


def select_semantic_spike_mask(
    anchors: SceneAnchors,
    max_area_ratio: float = 0.14,
    mb: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Build a strict area-capped (Level 1: 10-18%) macroblock mask respecting `progression_order`.

    - `arch-first`    (순서 1): Targets architectural apertures (doorway/windows/under-porch) & macro lines,
                                explicitly protecting the moving subject (boy/cat) from early distortion!
    - `subject-first` (순서 2): Targets focal subject & living motion zone directly.
    """
    h, w = anchors.macro_edges.shape[:2]
    cap = float(np.clip(max_area_ratio, 0.04, 0.35))
    gh, gw = max(2, h // mb), max(2, w // mb)
    rng = np.random.default_rng(seed + 6103)

    cluster_noise = cv2.resize(
        rng.random((max(2, gh // 3), max(2, gw // 4))).astype(np.float32),
        (gw, gh),
        interpolation=cv2.INTER_CUBIC,
    )
    edge_g = cv2.resize(anchors.macro_edges, (gw, gh), interpolation=cv2.INTER_AREA)

    if anchors.progression_order == "arch-first":
        ap_g = cv2.resize(anchors.aperture_mask, (gw, gh), interpolation=cv2.INTER_AREA)
        prot_g = cv2.resize(anchors.subject_protect, (gw, gh), interpolation=cv2.INTER_AREA)
        # Prioritize doorway/windows/porch & macro frames while actively shielding the boy & cat!
        score_g = (0.48 * ap_g + 0.34 * edge_g + 0.18 * cluster_noise) * np.clip(1.0 - prot_g * 0.95, 0.02, 1.0)
    else:
        subj_g = cv2.resize(anchors.subject_mask, (gw, gh), interpolation=cv2.INTER_AREA)
        mot_g = cv2.resize(anchors.motion_mask, (gw, gh), interpolation=cv2.INTER_AREA)
        score_g = 0.44 * subj_g + 0.28 * mot_g + 0.16 * edge_g + 0.12 * cluster_noise

    k_blocks = max(2, int(round(gh * gw * cap)))
    flat = score_g.ravel()
    if k_blocks >= flat.size:
        mask_g = np.ones((gh, gw), dtype=bool)
    else:
        thresh = float(np.partition(flat, flat.size - k_blocks)[flat.size - k_blocks])
        mask_g = score_g >= thresh

    k2 = np.ones((2, 2), dtype=np.uint8)
    mask_u8 = cv2.morphologyEx(mask_g.astype(np.uint8), cv2.MORPH_OPEN, k2)
    if not np.any(mask_u8):
        mask_u8 = mask_g.astype(np.uint8)

    mask_full = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask_full
