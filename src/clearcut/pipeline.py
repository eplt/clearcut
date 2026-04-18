"""Pipeline orchestrator for clearcut."""

import logging
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from clearcut.config import Config
from clearcut.discovery import ImageFile
from clearcut.engines.base import BackgroundRemovalEngine, EngineResult
from clearcut.engines.rembg_engine import RembgEngine
from clearcut.preprocess import PreparedImage, prepare_image
from clearcut.reporting import build_csv_rows, write_csv_report, write_json_report, write_low_confidence_report, write_timing_report
from clearcut.scoring import ScoredResult, compute_scores
from clearcut.selection import SelectionResult, select_winner
from clearcut.utils.hashes import hash_file
from clearcut.utils.image_ops import strip_padding
from clearcut.utils.timing import TimingRecord, aggregate_timings

logger = logging.getLogger(__name__)


@dataclass
class ImageResult:
    """Complete result for one processed image."""
    image_file: ImageFile
    prepared: PreparedImage
    engine_results: list[EngineResult]
    scores: list[ScoredResult]
    selection: SelectionResult
    output_paths: dict[str, dict[str, str]]
    error: str | None = None


class Pipeline:
    """Main pipeline orchestrator for background removal ensemble."""

    def __init__(self, config: Config, output_dir: Path):
        self.config = config
        self.output_dir = output_dir.resolve()
        self.engines: list[BackgroundRemovalEngine] = []
        self.timing_records: list[TimingRecord] = []
        self.all_results: list[ImageResult] = []
        self.all_selections: list[SelectionResult] = []

    def initialize_engines(self) -> list[BackgroundRemovalEngine]:
        """Create and warm up enabled engines."""
        self.engines = []
        engine_configs = self.config.engines

        # rembg
        if engine_configs.get("rembg", {}).enabled or "rembg" in engine_configs:
            rembg_cfg = engine_configs.get("rembg")
            if rembg_cfg and rembg_cfg.enabled:
                engine = RembgEngine(model=rembg_cfg.model)
                if engine.is_available():
                    engine.warmup()
                    self.engines.append(engine)
                    logger.info("rembg engine initialized")

        # bria
        if engine_configs.get("bria", {}).enabled or "bria" in engine_configs:
            bria_cfg = engine_configs.get("bria")
            if bria_cfg and bria_cfg.enabled:
                try:
                    from clearcut.engines.bria_engine import BriaEngine
                    engine = BriaEngine(device=bria_cfg.device)
                    if engine.is_available():
                        engine.warmup()
                        self.engines.append(engine)
                        logger.info("BRIA engine initialized")
                except ImportError:
                    logger.warning("BRIA engine skipped: torch/transformers not installed")

        # birefnet (optional)
        if engine_configs.get("birefnet", {}).enabled or "birefnet" in engine_configs:
            birefnet_cfg = engine_configs.get("birefnet")
            if birefnet_cfg and birefnet_cfg.enabled:
                try:
                    from clearcut.engines.birefnet_engine import BiRefNetEngine
                    engine = BiRefNetEngine(device=birefnet_cfg.device)
                    if engine.is_available():
                        engine.warmup()
                        self.engines.append(engine)
                        logger.info("BiRefNet engine initialized")
                except ImportError:
                    logger.warning("BiRefNet engine skipped: torch/transformers not installed")

        if not self.engines:
            logger.warning("No engines are available/enabled!")

        return self.engines

    def process_image(self, image_file: ImageFile) -> ImageResult | None:
        """Process a single image through the full pipeline."""
        # Prepare
        prepared = prepare_image(image_file, self.config.preprocess)
        if prepared is None:
            return None

        # Run each engine
        engine_results: list[EngineResult] = []
        for engine in self.engines:
            try:
                logger.info(f"Running {engine.name} on {image_file.path.name}")
                result = engine.remove_background(prepared.image)
                result.elapsed_ms = result.elapsed_ms  # Already set by engine

                # Strip padding if was added
                if prepared.was_padded:
                    result.rgba_image = strip_padding(
                        result.rgba_image, prepared.pad_px, prepared.original_size
                    )
                    result.alpha_mask = strip_padding(
                        result.alpha_mask, prepared.pad_px, prepared.original_size
                    )

                engine_results.append(result)
                self.timing_records.append(TimingRecord(
                    name=engine.name,
                    elapsed_ms=result.elapsed_ms,
                    metadata={"image": image_file.path.name},
                ))
            except Exception as e:
                logger.error(f"Engine {engine.name} failed on {image_file.path.name}: {e}")
                logger.debug(traceback.format_exc())

        # Compute ensemble masks for consensus
        ensemble_masks = []
        for er in engine_results:
            mask_np = _mask_to_numpy(er.alpha_mask)
            ensemble_masks.append(mask_np)

        # Score each result
        scores: list[ScoredResult] = []
        for er in engine_results:
            try:
                original_rgb = prepared.image.convert("RGB")
                scored = compute_scores(
                    rgba_image=er.rgba_image,
                    alpha_mask=er.alpha_mask,
                    original_rgb=original_rgb,
                    ensemble_masks=ensemble_masks,
                    weights={
                        "foreground_completeness": self.config.scoring.weights.foreground_completeness,
                        "background_suppression": self.config.scoring.weights.background_suppression,
                        "edge_quality": self.config.scoring.weights.edge_quality,
                        "center_crop_sanity": self.config.scoring.weights.center_crop_sanity,
                        "consensus_score": self.config.scoring.weights.consensus_score,
                    },
                )
                scored.engine_name = er.engine_name
                scored.elapsed_ms = er.elapsed_ms
                scores.append(scored)
            except Exception as e:
                logger.error(f"Scoring failed for {er.engine_name} on {image_file.path.name}: {e}")

        # Select winner
        selection = select_winner(
            scores,
            review_gap_threshold=self.config.review_gap_threshold,
            minimum_acceptable_score=self.config.minimum_acceptable_score,
        )
        selection.image_name = image_file.path.name

        # Save outputs
        output_paths = self._save_outputs(
            image_file, prepared, engine_results, selection
        )

        result = ImageResult(
            image_file=image_file,
            prepared=prepared,
            engine_results=engine_results,
            scores=scores,
            selection=selection,
            output_paths=output_paths,
        )

        self.all_results.append(result)
        self.all_selections.append(selection)

        return result

    def _save_outputs(
        self,
        image_file: ImageFile,
        prepared: PreparedImage,
        engine_results: list[EngineResult],
        selection: SelectionResult,
    ) -> dict[str, dict[str, str]]:
        """Save engine outputs to disk."""
        output_paths: dict[str, dict[str, str]] = {}
        base_name = image_file.path.stem

        # Per-engine outputs
        per_engine_dir = self.output_dir / "per_engine" / base_name
        per_engine_dir.mkdir(parents=True, exist_ok=True)

        for er in engine_results:
            paths = {}

            # Save RGBA
            rgba_path = per_engine_dir / f"{er.engine_name}.png"
            er.rgba_image.save(str(rgba_path))
            paths["rgba"] = str(rgba_path)

            # Save mask
            if self.config.save_masks:
                mask_path = per_engine_dir / f"{er.engine_name}_mask.png"
                er.alpha_mask.save(str(mask_path))
                paths["mask"] = str(mask_path)

            output_paths[er.engine_name] = paths

        # Selected winner
        selected_dir = self.output_dir / "selected"
        selected_dir.mkdir(parents=True, exist_ok=True)

        winner_result = None
        for er in engine_results:
            if er.engine_name == selection.winner_engine:
                winner_result = er
                break

        if winner_result:
            winner_path = selected_dir / f"{base_name}.png"
            winner_result.rgba_image.save(str(winner_path))
            # Update output_paths for winner
            for engine_name, paths in output_paths.items():
                if engine_name == selection.winner_engine:
                    paths["selected"] = str(winner_path)

        # Runner-ups
        if self.config.save_runnerups:
            for engine_name, _ in selection.runner_ups:
                for er in engine_results:
                    if er.engine_name == engine_name:
                        runnerup_path = selected_dir / f"{base_name}_{engine_name}.png"
                        er.rgba_image.save(str(runnerup_path))
                        break

        return output_paths

    def process_batch(self, image_files: list[ImageFile]) -> list[ImageResult]:
        """Process a batch of images."""
        logger.info(f"Processing batch of {len(image_files)} image(s)")
        results = []
        for i, img_file in enumerate(image_files):
            logger.info(f"[{i+1}/{len(image_files)}] Processing {img_file.path.name}")
            result = self.process_image(img_file)
            if result:
                results.append(result)
        return results

    def generate_reports(self) -> dict[str, Path]:
        """Generate all reports from processed results."""
        report_dir = self.output_dir / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)

        csv_rows = []
        image_json_results = []
        timing_by_engine: dict[str, list[float]] = {}

        for result in self.all_results:
            source_hash = hash_file(result.image_file.path)
            img = Image.open(result.image_file.path)
            w, h = img.size

            # CSV rows
            for score in result.scores:
                paths = result.output_paths.get(score.engine_name, {})
                csv_rows.append({
                    "source_file": str(result.image_file.path),
                    "source_hash": source_hash,
                    "width": w,
                    "height": h,
                    "engine": score.engine_name,
                    "elapsed_ms": round(score.elapsed_ms, 1),
                    "foreground_completeness": score.foreground_completeness,
                    "background_suppression": score.background_suppression,
                    "edge_quality": score.edge_quality,
                    "center_crop_sanity": score.center_crop_sanity,
                    "consensus_score": score.consensus_score,
                    "final_score": score.final_score,
                    "selected": score.engine_name == result.selection.winner_engine,
                    "needs_review": result.selection.needs_review,
                    "low_confidence": result.selection.low_confidence,
                    "output_png_path": paths.get("rgba", ""),
                    "output_mask_path": paths.get("mask", ""),
                })

                # Timing aggregation
                timing_by_engine.setdefault(score.engine_name, []).append(score.elapsed_ms)

            # JSON per-image
            image_json = {
                "source_file": str(result.image_file.path),
                "source_hash": source_hash,
                "width": w,
                "height": h,
                "winner": result.selection.winner_engine,
                "winner_score": result.selection.winner_score,
                "needs_review": result.selection.needs_review,
                "low_confidence": result.selection.low_confidence,
                "engines": [
                    {
                        "name": s.engine_name,
                        "final_score": s.final_score,
                        "elapsed_ms": s.elapsed_ms,
                    }
                    for s in result.scores
                ],
            }
            image_json_results.append(image_json)

        # Write reports
        reports = {}
        reports["csv"] = write_csv_report(report_dir, csv_rows)
        reports["json"] = write_json_report(report_dir, image_json_results)

        # Timing report
        timing_rows = []
        for engine_name, times in timing_by_engine.items():
            import statistics
            timing_rows.append({
                "engine": engine_name,
                "images_processed": len(times),
                "mean_elapsed_ms": round(statistics.mean(times), 1),
                "median_elapsed_ms": round(statistics.median(times), 1),
                "p95_elapsed_ms": round(sorted(times)[int(len(times) * 0.95)] if len(times) > 1 else times[0], 1),
            })
        reports["timing"] = write_timing_report(report_dir, timing_rows)

        # Low confidence report
        lc_path = write_low_confidence_report(report_dir, self.all_selections)
        if lc_path:
            reports["low_confidence"] = lc_path

        return reports


def _mask_to_numpy(mask: Image.Image) -> "numpy.ndarray":
    """Convert a PIL mask image to a binary numpy array."""
    import numpy as np
    arr = np.array(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return (arr > 127).astype(np.uint8)
