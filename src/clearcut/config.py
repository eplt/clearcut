"""Configuration loading and management for clearcut."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clearcut.utils.io import load_yaml


@dataclass
class PreprocessConfig:
    exif_transpose: bool = True
    pad_border_px: int = 0
    max_dimension: int | None = None


@dataclass
class ScoringWeights:
    foreground_completeness: float = 0.30
    background_suppression: float = 0.20
    edge_quality: float = 0.25
    center_crop_sanity: float = 0.10
    consensus_score: float = 0.15


@dataclass
class ScoringConfig:
    weights: ScoringWeights = field(default_factory=ScoringWeights)


@dataclass
class EngineConfig:
    enabled: bool = True
    model: str = "u2net"
    device: str = "cpu"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    """Top-level configuration for clearcut."""
    input_extensions: list[str] = field(default_factory=lambda: [".png", ".jpg", ".jpeg"])
    recursive: bool = True
    save_masks: bool = True
    save_runnerups: bool = True
    max_workers: int = 2
    review_gap_threshold: float = 3.0
    minimum_acceptable_score: float = 60.0
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    engines: dict[str, EngineConfig] = field(default_factory=dict)


def _parse_engine_config(data: dict) -> dict[str, EngineConfig]:
    """Parse engine config section from YAML data."""
    result = {}
    engines_data = data.get("engines", {})
    for name, cfg in engines_data.items():
        if isinstance(cfg, dict):
            result[name] = EngineConfig(
                enabled=cfg.get("enabled", True),
                model=cfg.get("model", ""),
                device=cfg.get("device", "cpu"),
                extra={k: v for k, v in cfg.items() if k not in ("enabled", "model", "device")},
            )
    return result


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from a YAML file, falling back to defaults."""
    if path is None:
        # Try default location relative to project root
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if default_path.exists():
            path = default_path

    if path is not None and Path(path).exists():
        data = load_yaml(path)
    else:
        data = {}

    preprocess_data = data.get("preprocess", {})
    scoring_data = data.get("scoring", {})
    weights_data = scoring_data.get("weights", {})

    return Config(
        input_extensions=data.get("input_extensions", [".png", ".jpg", ".jpeg"]),
        recursive=data.get("recursive", True),
        save_masks=data.get("save_masks", True),
        save_runnerups=data.get("save_runnerups", True),
        max_workers=data.get("max_workers", 2),
        review_gap_threshold=data.get("review_gap_threshold", 3.0),
        minimum_acceptable_score=data.get("minimum_acceptable_score", 60.0),
        preprocess=PreprocessConfig(
            exif_transpose=preprocess_data.get("exif_transpose", True),
            pad_border_px=preprocess_data.get("pad_border_px", 0),
            max_dimension=preprocess_data.get("max_dimension"),
        ),
        scoring=ScoringConfig(
            weights=ScoringWeights(
                foreground_completeness=weights_data.get("foreground_completeness", 0.30),
                background_suppression=weights_data.get("background_suppression", 0.20),
                edge_quality=weights_data.get("edge_quality", 0.25),
                center_crop_sanity=weights_data.get("center_crop_sanity", 0.10),
                consensus_score=weights_data.get("consensus_score", 0.15),
            )
        ),
        engines=_parse_engine_config(data),
    )


def merge_config_overrides(config: Config, **kwargs) -> Config:
    """Apply CLI overrides to a config object."""
    if "max_workers" in kwargs:
        config.max_workers = kwargs["max_workers"]
    if "engines" in kwargs:
        # Override which engines are enabled
        engine_list = kwargs["engines"]
        if isinstance(engine_list, str):
            engine_list = [e.strip() for e in engine_list.split(",")]
        for name in config.engines:
            config.engines[name].enabled = name in engine_list
    if "review_gap_threshold" in kwargs:
        config.review_gap_threshold = kwargs["review_gap_threshold"]
    if "minimum_acceptable_score" in kwargs:
        config.minimum_acceptable_score = kwargs["minimum_acceptable_score"]
    if "save_masks" in kwargs:
        config.save_masks = kwargs["save_masks"]
    if "save_runnerups" in kwargs:
        config.save_runnerups = kwargs["save_runnerups"]
    return config
