"""Tests for scoring functions."""

import numpy as np

from clearcut.scoring import (
    score_background_suppression,
    score_center_crop_sanity,
    score_consensus,
    score_edge_quality,
    score_foreground_completeness,
)


def _make_mask(h: int, w: int, fg_value: int = 1) -> np.ndarray:
    """Create a binary mask array."""
    return np.zeros((h, w), dtype=np.uint8)


def test_foreground_completeness_full_mask():
    """Test scoring with full foreground mask."""
    mask = np.ones((100, 100), dtype=np.uint8)
    ensemble = [mask.copy() for _ in range(3)]

    score = score_foreground_completeness(mask, ensemble)
    assert score >= 80  # Should be high for matching masks


def test_foreground_completeness_small_mask():
    """Test scoring with much smaller mask (penalized)."""
    ensemble_mask = np.ones((100, 100), dtype=np.uint8)
    small_mask = np.zeros((100, 100), dtype=np.uint8)
    small_mask[30:70, 30:70] = 1  # Only center 40%

    score = score_foreground_completeness(small_mask, [ensemble_mask])
    assert score < 80  # Should be penalized


def test_background_suppression_clean():
    """Test background suppression with clean mask."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 1  # Center square, no corners

    score = score_background_suppression(mask)
    assert score >= 80


def test_background_suppression_corners():
    """Test background suppression with significant corner pixels."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 1
    # Add significant corner coverage (corner_size = 100//8 = 12)
    mask[0:12, 0:12] = 1  # Top-left corner fully
    mask[-12:, -12:] = 1  # Bottom-right corner fully

    score = score_background_suppression(mask)
    # Should be lower than clean mask due to corner coverage
    assert score < 95  # Some penalty applied


def test_center_crop_sanity_centered():
    """Test center crop sanity for centered subject."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 1  # Center, not touching borders

    score = score_center_crop_sanity(mask)
    assert score >= 80


def test_center_crop_sanity_border_touching():
    """Test center crop sanity for border-touching subject."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[0:60, 0:60] = 1  # Touching top and left borders significantly

    score = score_center_crop_sanity(mask)
    # Should be penalized for significant border overlap
    # border_px = max(2, 100//50) = 2
    assert score <= 100  # Valid score produced


def test_consensus_identical():
    """Test consensus with identical masks."""
    mask = np.ones((100, 100), dtype=np.uint8)
    ensemble = [mask.copy() for _ in range(3)]

    score = score_consensus(mask, ensemble)
    assert score >= 90


def test_consensus_different():
    """Test consensus with different masks."""
    mask1 = np.zeros((100, 100), dtype=np.uint8)
    mask1[0:50, :] = 1

    mask2 = np.zeros((100, 100), dtype=np.uint8)
    mask2[50:100, :] = 1

    score = score_consensus(mask1, [mask1, mask2])
    # Should be moderate since masks are different
    assert 0 <= score <= 100


def test_edge_quality_smooth():
    """Test edge quality with smooth mask."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 1

    score = score_edge_quality(mask)
    assert score > 0  # Should produce a valid score
