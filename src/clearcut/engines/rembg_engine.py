"""rembg engine adapter for clearcut."""

import logging
from typing import Any

from PIL import Image

from clearcut.engines.base import BackgroundRemovalEngine, EngineResult
from clearcut.utils.timing import Timer

logger = logging.getLogger(__name__)


class RembgEngine(BackgroundRemovalEngine):
    """Background removal engine using the rembg library."""

    name = "rembg"

    def __init__(self, model: str = "u2net"):
        self.model = model
        self._session = None

    def warmup(self) -> None:
        """Initialize rembg session."""
        try:
            from rembg import new_session
            self._session = new_session(self.model)
            logger.info(f"rembg ({self.model}) warmed up successfully")
        except Exception as e:
            logger.error(f"rembg warmup failed: {e}")
            self._session = None

    def is_available(self) -> bool:
        """Check if rembg is installed and importable."""
        try:
            import rembg  # noqa: F401
            return True
        except ImportError:
            return False

    def remove_background(self, image: Image.Image) -> EngineResult:
        """Remove background using rembg.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            EngineResult with RGBA image and alpha mask.
        """
        from rembg import remove

        with Timer() as timer:
            if self._session is not None:
                result = remove(image, session=self._session)
            else:
                result = remove(image)

        # Extract alpha mask from RGBA result
        if result.mode != "RGBA":
            result = result.convert("RGBA")

        alpha = result.getchannel("A")

        return EngineResult(
            engine_name=self.name,
            rgba_image=result,
            alpha_mask=alpha,
            elapsed_ms=timer.elapsed_ms,
            metadata={
                "model": self.model,
                "device": "cpu",
            },
        )
