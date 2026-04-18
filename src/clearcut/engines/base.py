"""Base engine adapter interface for clearcut."""

from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image


@dataclass
class EngineResult:
    """Result from a background removal engine."""
    engine_name: str
    rgba_image: Image.Image  # RGBA image with background removed
    alpha_mask: Image.Image  # Grayscale alpha mask (L mode)
    elapsed_ms: float
    metadata: dict[str, Any]


class BackgroundRemovalEngine(Protocol):
    """Protocol that all engine adapters must implement."""

    name: str

    def warmup(self) -> None:
        """Pre-load model weights. Called once before processing begins."""
        ...

    def is_available(self) -> bool:
        """Check if this engine can run (dependencies, model weights, etc.)."""
        ...

    def remove_background(self, image: Image.Image) -> EngineResult:
        """Remove background from an image.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            EngineResult with RGBA image, alpha mask, and metadata.
        """
        ...
