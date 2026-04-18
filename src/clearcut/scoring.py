"""Scoring heuristics for clearcut engine outputs."""

import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from skimage import morphology

logger = logging.getLogger(__name__)


@dataclass
class ScoredResult:
    """Scores for a single engine output."""
    engine_name: str
    foreground_completeness: float
    background_suppression: float
    edge_quality: float
    center_crop_sanity: float
    consensus_score: float
    final_score: float
    elapsed_ms: float
    metadata: dict = field(default_factory=dict)


def compute_scores(
    rgba_image: Image.Image,
    alpha_mask: Image.Image,
    original_rgb: Image.Image,
    ensemble_masks: list[np.ndarray],
    weights: dict[str, float],
) -> ScoredResult:
    """Compute all scoring heuristics for an engine output.

    Args:
        rgba_image: RGBA output from the engine.
        alpha_mask: Grayscale alpha mask (L mode).
        original_rgb: Original RGB input image.
        ensemble_masks: List of all engine masks (including this one) for consensus.
        weights: Scoring weights from config.

    Returns:
        ScoredResult with individual and composite scores.
    """
    # Convert mask to numpy binary
    mask_np = np.array(alpha_mask)
    if mask_np.ndim == 2:
        binary_mask = (mask_np > 127).astype(np.uint8)
    else:
        binary_mask = (mask_np[:, :, 0] > 127).astype(np.uint8)

    fg = score_foreground_completeness(binary_mask, ensemble_masks)
    bg = score_background_suppression(binary_mask)
    edge = score_edge_quality(binary_mask)
    center = score_center_crop_sanity(binary_mask)
    consensus = score_consensus(binary_mask, ensemble_masks)

    # Composite
    final = (
        weights.get("foreground_completeness", 0.30) * fg
        + weights.get("background_suppression", 0.20) * bg
        + weights.get("edge_quality", 0.25) * edge
        + weights.get("center_crop_sanity", 0.10) * center
        + weights.get("consensus_score", 0.15) * consensus
    )

    return ScoredResult(
        engine_name="",  # Filled in by caller
        foreground_completeness=round(fg, 2),
        background_suppression=round(bg, 2),
        edge_quality=round(edge, 2),
        center_crop_sanity=round(center, 2),
        consensus_score=round(consensus, 2),
        final_score=round(final, 2),
        elapsed_ms=0.0,
    )


def score_foreground_completeness(
    binary_mask: np.ndarray, ensemble_masks: list[np.ndarray]
) -> float:
    """Estimate whether the model removed subject parts accidentally.

    Compares mask area against the ensemble median mask.
    Penalizes masks with unnatural holes.
    """
    if len(ensemble_masks) == 0:
        return 50.0  # Neutral score

    # Compute mask areas
    mask_area = binary_mask.sum()
    ensemble_areas = [m.sum() for m in ensemble_masks]
    median_area = float(np.median(ensemble_areas))

    if median_area == 0:
        return 50.0

    # Ratio of this mask to median
    area_ratio = mask_area / median_area

    # Score: 100 if ratio ~1, penalize if much smaller
    if area_ratio >= 0.8 and area_ratio <= 1.2:
        area_score = 100.0
    elif area_ratio < 0.8:
        area_score = max(0.0, (area_ratio / 0.8) * 100.0)
    else:
        area_score = max(0.0, 100.0 - (area_ratio - 1.2) * 50.0)

    # Check for holes (connected component analysis)
    holes_score = _check_for_holes(binary_mask)

    return 0.7 * area_score + 0.3 * holes_score


def _check_for_holes(binary_mask: np.ndarray) -> float:
    """Check for unnatural holes in the foreground."""
    # Invert mask to find holes (background regions inside foreground)
    inverted = 1 - binary_mask

    # Label connected components
    labeled, num = morphology.label(inverted, return_num=True, connectivity=2)

    if num <= 1:
        return 100.0  # No holes

    # Count hole pixels (exclude background border component)
    hole_pixels = 0
    total_pixels = binary_mask.size
    for label_id in range(1, num + 1):
        component = (labeled == label_id)
        # If this component is surrounded by foreground, it's a hole
        if _is_enclosed_hole(component, binary_mask):
            hole_pixels += component.sum()

    hole_ratio = hole_pixels / total_pixels
    return max(0.0, 100.0 - hole_ratio * 500.0)


def _is_enclosed_hole(component: np.ndarray, foreground_mask: np.ndarray) -> bool:
    """Check if a component is enclosed within the foreground."""
    # Dilate the component and check if it touches the image border
    from scipy import ndimage
    dilated = ndimage.binary_dilation(component, iterations=5)
    # Check borders
    touches_border = (
        dilated[0, :].any()
        or dilated[-1, :].any()
        or dilated[:, 0].any()
        or dilated[:, -1].any()
    )
    return not touches_border


def score_background_suppression(binary_mask: np.ndarray) -> float:
    """Estimate whether too much background remains.

    Penalizes:
    - Small disconnected alpha islands away from main component
    - High alpha coverage near image corners
    """
    h, w = binary_mask.shape

    # Corner analysis: check mask coverage in corners
    corner_size = min(h, w) // 8
    corners = [
        binary_mask[:corner_size, :corner_size],
        binary_mask[:corner_size, -corner_size:],
        binary_mask[-corner_size:, :corner_size],
        binary_mask[-corner_size:, -corner_size:],
    ]
    corner_coverage = sum(c.sum() for c in corners) / (4 * corner_size * corner_size)
    corner_score = max(0.0, 100.0 - corner_coverage * 200.0)

    # Disconnected islands
    labeled, num = morphology.label(binary_mask, return_num=True, connectivity=2)
    if num <= 1:
        island_score = 100.0
    else:
        # Find main component (largest)
        sizes = [(labeled == i).sum() for i in range(1, num + 1)]
        main_size = max(sizes)
        total = binary_mask.sum()
        main_ratio = main_size / total if total > 0 else 0
        island_score = main_ratio * 100.0

    return 0.6 * corner_score + 0.4 * island_score


def score_edge_quality(binary_mask: np.ndarray) -> float:
    """Estimate haloing, jagged boundaries, or overfeathering.

    Uses boundary length relative to area and smoothness metrics.
    """
    from skimage import filters, measure

    # Find contours
    contours = measure.find_contours(binary_mask, 0.5)
    if len(contours) == 0:
        return 50.0

    total_contour_length = sum(len(c) for c in contours)
    mask_area = binary_mask.sum()

    if mask_area == 0:
        return 0.0

    # Contour-to-area ratio (lower is generally better for clean masks)
    ratio = total_contour_length / np.sqrt(mask_area)
    ratio_score = min(100.0, max(0.0, 100.0 - ratio * 0.5))

    # Edge smoothness: check alpha gradient around boundary
    # Create a distance transform
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(binary_mask)
    edge_band = (dist > 0) & (dist <= 5)
    edge_pixels = edge_band.sum()

    if edge_pixels > 0:
        smoothness_score = min(100.0, 100.0 - (edge_pixels / mask_area) * 100.0)
    else:
        smoothness_score = 100.0

    return 0.5 * ratio_score + 0.5 * smoothness_score


def score_center_crop_sanity(binary_mask: np.ndarray) -> float:
    """Estimate whether the subject was wrongly truncated.

    Penalizes masks touching too much of the border.
    """
    h, w = binary_mask.shape
    border_px = max(2, min(h, w) // 50)

    # Check how much of the mask touches the border
    border_mask = np.zeros_like(binary_mask)
    border_mask[:border_px, :] = 1
    border_mask[-border_px:, :] = 1
    border_mask[:, :border_px] = 1
    border_mask[:, -border_px:] = 1

    border_overlap = (binary_mask & border_mask).sum()
    total_foreground = binary_mask.sum()

    if total_foreground == 0:
        return 0.0

    overlap_ratio = border_overlap / total_foreground

    # Score: 100 if no border overlap, decrease as overlap increases
    if overlap_ratio < 0.05:
        return 100.0
    elif overlap_ratio < 0.20:
        return 100.0 - (overlap_ratio - 0.05) * 200.0
    else:
        return max(0.0, 80.0 - (overlap_ratio - 0.20) * 100.0)


def score_consensus(
    binary_mask: np.ndarray, ensemble_masks: list[np.ndarray]
) -> float:
    """Use cross-engine agreement to spot outliers.

    Computes IoU of this mask against the ensemble union/intersection.
    """
    if len(ensemble_masks) <= 1:
        return 80.0  # Neutral if only one engine

    # Compute union and intersection of all masks
    union = np.zeros_like(binary_mask)
    intersection = np.ones_like(binary_mask)
    for m in ensemble_masks:
        union = union | (m > 0)
        intersection = intersection & (m > 0)

    # IoU with union
    intersection_with_union = (binary_mask & union).sum()
    union_total = (binary_mask | union).sum()

    if union_total == 0:
        iou = 0.0
    else:
        iou = intersection_with_union / union_total

    return iou * 100.0
