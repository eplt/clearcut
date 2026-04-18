"""BRIA RMBG 2.0 engine adapter for clearcut."""

import logging

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize

from clearcut.engines.base import BackgroundRemovalEngine, EngineResult
from clearcut.utils.timing import Timer

logger = logging.getLogger(__name__)


class BriaEngine(BackgroundRemovalEngine):
    """Background removal engine using BRIA RMBG 2.0."""

    name = "bria"

    # BRIA RMBG 2.0 expects 1024x1024 input
    MODEL_INPUT_SIZE = (1024, 1024)

    def __init__(self, device: str = "cpu", model_path: str | None = None):
        self.device = device
        self.model_path = model_path
        self._model = None
        self._processor = None

    def warmup(self) -> None:
        """Load the BRIA RMBG 2.0 model."""
        try:
            from transformers import AutoModelForImageSegmentation, AutoProcessor

            model_id = self.model_path or "briaai/RMBG-2.0"
            logger.info(f"Loading BRIA RMBG 2.0 from {model_id}...")

            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForImageSegmentation.from_pretrained(
                model_id, trust_remote_code=True
            )

            # Move to device
            if self.device == "mps" and torch.backends.mps.is_available():
                self._model = self._model.to(torch.device("mps"))
            elif self.device == "cuda" and torch.cuda.is_available():
                self._model = self._model.to(torch.device("cuda"))
            else:
                self.device = "cpu"
                self._model = self._model.to(torch.device("cpu"))

            self._model.eval()
            logger.info(f"BRIA RMBG 2.0 loaded on {self.device}")
        except Exception as e:
            logger.error(f"BRIA warmup failed: {e}")
            self._model = None
            self._processor = None

    def is_available(self) -> bool:
        """Check if BRIA dependencies are available."""
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def remove_background(self, image: Image.Image) -> EngineResult:
        """Remove background using BRIA RMBG 2.0.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            EngineResult with RGBA image and alpha mask.
        """
        if self._model is None or self._processor is None:
            raise RuntimeError("BRIA engine not initialized. Call warmup() first.")

        original_size = image.size

        with Timer() as timer:
            # Prepare input
            im = image.copy()
            im = im.resize(self.MODEL_INPUT_SIZE, Image.LANCZOS)

            # Convert to numpy and normalize
            im_np = np.array(im).astype(np.float32)
            im_np = im_np / 255.0

            # Normalize with ImageNet stats
            im_np = normalize(
                torch.from_numpy(im_np).permute(2, 0, 1).unsqueeze(0),
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

            # Inference
            with torch.no_grad():
                outputs = self._model(im_np)
                pred = outputs[0][0]

                # Post-process
                pred = pred - pred.min()
                pred = pred / pred.max()

                # Convert to PIL
                pred_np = (pred.squeeze().cpu().numpy() * 255).astype(np.uint8)
                mask_pil = Image.fromarray(pred_np, mode="L")

            # Resize mask back to original size
            mask_pil = mask_pil.resize(original_size, Image.LANCZOS)

            # Create RGBA image
            rgba = image.copy().convert("RGBA")
            rgba.putalpha(mask_pil)

        return EngineResult(
            engine_name=self.name,
            rgba_image=rgba,
            alpha_mask=mask_pil,
            elapsed_ms=timer.elapsed_ms,
            metadata={
                "model": "briaai/RMBG-2.0",
                "device": self.device,
                "input_size": self.MODEL_INPUT_SIZE,
            },
        )
