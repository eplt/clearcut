"""Reporting layer for clearcut - CSV, JSON, and timing reports."""

import csv
import json
import logging
from pathlib import Path
from typing import Any

from clearcut.discovery import ImageFile
from clearcut.scoring import ScoredResult
from clearcut.selection import SelectionResult

logger = logging.getLogger(__name__)


def write_csv_report(
    output_dir: Path,
    results: list[dict[str, Any]],
    filename: str = "run_summary.csv",
) -> Path:
    """Write run summary CSV report.

    Columns: source_file, source_hash, width, height, engine, elapsed_ms,
    foreground_completeness, background_suppression, edge_quality,
    center_crop_sanity, consensus_score, final_score, selected,
    needs_review, low_confidence, output_png_path, output_mask_path
    """
    csv_path = output_dir / filename
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "source_file",
        "source_hash",
        "width",
        "height",
        "engine",
        "elapsed_ms",
        "foreground_completeness",
        "background_suppression",
        "edge_quality",
        "center_crop_sanity",
        "consensus_score",
        "final_score",
        "selected",
        "needs_review",
        "low_confidence",
        "output_png_path",
        "output_mask_path",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    logger.info(f"CSV report written to {csv_path}")
    return csv_path


def write_json_report(
    output_dir: Path,
    image_results: list[dict[str, Any]],
    filename: str = "run_summary.json",
) -> Path:
    """Write nested JSON report with per-image winner, runner-ups, scores, timings."""
    json_path = output_dir / filename
    json_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "total_images": len(image_results),
        "images": image_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"JSON report written to {json_path}")
    return json_path


def write_timing_report(
    output_dir: Path,
    timing_data: list[dict[str, Any]],
    filename: str = "timing_by_engine.csv",
) -> Path:
    """Write aggregate timing report per engine.

    Columns: engine, images_processed, mean_elapsed_ms,
    median_elapsed_ms, p95_elapsed_ms
    """
    csv_path = output_dir / filename
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "engine",
        "images_processed",
        "mean_elapsed_ms",
        "median_elapsed_ms",
        "p95_elapsed_ms",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in timing_data:
            writer.writerow(row)

    logger.info(f"Timing report written to {csv_path}")
    return csv_path


def write_low_confidence_report(
    output_dir: Path,
    selections: list[SelectionResult],
    filename: str = "low_confidence.csv",
) -> Path | None:
    """Write CSV of images flagged as low confidence or needing review."""
    flagged = [
        s for s in selections if s.low_confidence or s.needs_review
    ]
    if not flagged:
        return None

    csv_path = output_dir / filename
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_name",
        "winner_engine",
        "winner_score",
        "needs_review",
        "low_confidence",
        "runner_ups",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in flagged:
            writer.writerow({
                "image_name": s.image_name,
                "winner_engine": s.winner_engine,
                "winner_score": s.winner_score,
                "needs_review": s.needs_review,
                "low_confidence": s.low_confidence,
                "runner_ups": "; ".join(f"{e}={score:.1f}" for e, score in s.runner_ups),
            })

    logger.info(f"Low confidence report written to {csv_path}")
    return csv_path


def build_csv_rows(
    image_file: ImageFile,
    scores: list[ScoredResult],
    selection: SelectionResult,
    output_paths: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Build CSV rows for a single image's results."""
    rows = []
    for score in scores:
        paths = output_paths.get(score.engine_name, {})
        rows.append({
            "source_file": str(image_file.path),
            "source_hash": "",  # Filled by pipeline
            "width": image_file.size_bytes,  # Will be replaced with actual width
            "height": 0,  # Will be replaced with actual height
            "engine": score.engine_name,
            "elapsed_ms": score.elapsed_ms,
            "foreground_completeness": score.foreground_completeness,
            "background_suppression": score.background_suppression,
            "edge_quality": score.edge_quality,
            "center_crop_sanity": score.center_crop_sanity,
            "consensus_score": score.consensus_score,
            "final_score": score.final_score,
            "selected": score.engine_name == selection.winner_engine,
            "needs_review": selection.needs_review,
            "low_confidence": selection.low_confidence,
            "output_png_path": paths.get("rgba", ""),
            "output_mask_path": paths.get("mask", ""),
        })
    return rows
