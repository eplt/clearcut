"""Winner selection logic for clearcut."""

import logging
from dataclasses import dataclass, field

from clearcut.scoring import ScoredResult

logger = logging.getLogger(__name__)


@dataclass
class SelectionResult:
    """Result of winner selection for a single image."""
    image_name: str
    winner_engine: str
    winner_score: float
    runner_ups: list[tuple[str, float]]  # (engine, score) pairs
    needs_review: bool
    low_confidence: bool
    all_scores: list[ScoredResult] = field(default_factory=list)


def select_winner(
    scores: list[ScoredResult],
    review_gap_threshold: float = 3.0,
    minimum_acceptable_score: float = 60.0,
) -> SelectionResult:
    """Select the best engine output for an image.

    Args:
        scores: List of scored results from all engines.
        review_gap_threshold: Score gap below which to flag for review.
        minimum_acceptable_score: Minimum score to consider acceptable.

    Returns:
        SelectionResult with winner and flags.
    """
    if not scores:
        return SelectionResult(
            image_name="",
            winner_engine="none",
            winner_score=0.0,
            runner_ups=[],
            needs_review=False,
            low_confidence=True,
            all_scores=[],
        )

    # Sort by final_score descending
    ranked = sorted(scores, key=lambda s: s.final_score, reverse=True)

    winner = ranked[0]
    runner_ups = [(s.engine_name, s.final_score) for s in ranked[1:]]

    # Check gap between 1st and 2nd
    needs_review = False
    if len(ranked) > 1:
        gap = ranked[0].final_score - ranked[1].final_score
        needs_review = gap < review_gap_threshold

    # Check minimum score
    low_confidence = winner.final_score < minimum_acceptable_score

    logger.debug(
        f"Winner for image): {winner.engine_name} "
        f"(score={winner.final_score:.1f}, review={needs_review}, "
        f"low_conf={low_confidence})"
    )

    return SelectionResult(
        image_name="",  # Filled by caller
        winner_engine=winner.engine_name,
        winner_score=winner.final_score,
        runner_ups=runner_ups,
        needs_review=needs_review,
        low_confidence=low_confidence,
        all_scores=ranked,
    )
