"""Tests for winner selection logic."""

from clearcut.scoring import ScoredResult
from clearcut.selection import SelectionResult, select_winner


def _make_scored(engine: str, score: float) -> ScoredResult:
    return ScoredResult(
        engine_name=engine,
        foreground_completeness=score,
        background_suppression=score,
        edge_quality=score,
        center_crop_sanity=score,
        consensus_score=score,
        final_score=score,
        elapsed_ms=0.0,
    )


def test_select_clear_winner():
    """Test selection with a clear winner."""
    scores = [
        _make_scored("rembg", 85.0),
        _make_scored("bria", 60.0),
    ]

    result = select_winner(scores)
    assert result.winner_engine == "rembg"
    assert result.winner_score == 85.0
    assert not result.needs_review  # Gap is 25 > 3.0
    assert not result.low_confidence


def test_select_close_scores():
    """Test selection when scores are very close (needs review)."""
    scores = [
        _make_scored("rembg", 75.0),
        _make_scored("bria", 73.0),  # Gap = 2.0 < 3.0
    ]

    result = select_winner(scores)
    assert result.winner_engine == "rembg"
    assert result.needs_review  # Gap below threshold


def test_select_low_confidence():
    """Test selection when all scores are below minimum."""
    scores = [
        _make_scored("rembg", 50.0),
        _make_scored("bria", 45.0),
    ]

    result = select_winner(scores, minimum_acceptable_score=60.0)
    assert result.winner_engine == "rembg"
    assert result.low_confidence  # Below minimum


def test_select_no_scores():
    """Test selection with no engine results."""
    result = select_winner([])
    assert result.winner_engine == "none"
    assert result.low_confidence
    assert result.winner_score == 0.0


def test_select_single_engine():
    """Test selection with only one engine."""
    scores = [_make_scored("rembg", 70.0)]

    result = select_winner(scores)
    assert result.winner_engine == "rembg"
    assert len(result.runner_ups) == 0
    assert not result.needs_review  # No gap to check


def test_select_custom_thresholds():
    """Test selection with custom thresholds."""
    scores = [
        _make_scored("rembg", 70.0),
        _make_scored("bria", 69.0),  # Gap = 1.0
    ]

    # With higher review threshold, this should trigger review
    result = select_winner(scores, review_gap_threshold=2.0)
    assert result.needs_review

    # With lower review threshold, this should NOT trigger review
    result = select_winner(scores, review_gap_threshold=0.5)
    assert not result.needs_review
