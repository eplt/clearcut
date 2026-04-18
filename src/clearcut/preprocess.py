"""Image preprocessing layer for clearcut."""

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from clearcut.config import PreprocessConfig
from clearcut.discovery import ImageFile
from clearcut.utils.hashes import hash_file
from clearcut.utils.image_ops import add_padding

logger = logging.getLogger(__name__)


@dataclass
class PreparedImage:
    """Result of preparing an image for inference."""
    original_path: Path
    image: Image.Image  # Prepared image for inference
    original_size: tuple[int, int]  # (width, height) of original
    source_hash: str  # SHA256 hash of source file
    was_padded: bool
    pad_px: int


def prepare_image(
    image_file: ImageFile,
    config: PreprocessConfig,
) -> PreparedImage | None:
    """Open, validate, and preprocess an image for background removal.

    Steps:
    1. Open with Pillow
    2. Apply EXIF transpose
    3. Convert to RGB for inference
    4. Optionally add border padding
    5. Optionally downscale to max dimension
    6. Compute source hash

    Returns:
        PreparedImage or None if the file is invalid.
    """
    path = image_file.path

    # Reject zero-byte files
    if image_file.size_bytes == 0:
        logger.error(f"Zero-byte file, skipping: {path}")
        return None

    # Compute source hash
    source_hash = hash_file(path)

    try:
        img = Image.open(path)
    except Exception as e:
        logger.error(f"Cannot open image {path}: {e}")
        return None

    original_size = img.size

    # EXIF transpose
    if config.exif_transpose:
        try:
            img = apply_exif_transpose(img)
        except Exception as e:
            logger.warning(f"EXIF transpose failed for {path}: {e}")

    # Convert to RGB
    img = convert_to_rgb(img)

    # Optional downscale
    if config.max_dimension is not None:
        img = maybe_downscale(img, config.max_dimension)

    # Optional border padding
    was_padded = False
    pad_px = config.pad_border_px or 0
    if pad_px > 0:
        img = add_padding(img, pad_px, mode="RGB")
        was_padded = True

    return PreparedImage(
        original_path=path,
        image=img,
        original_size=original_size,
        source_hash=source_hash,
        was_padded=was_padded,
        pad_px=pad_px,
    )


def apply_exif_transpose(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation tag to rotate/flip the image."""
    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img


def convert_to_rgb(img: Image.Image) -> Image.Image:
    """Convert an image to RGB mode for inference."""
    if img.mode == "RGBA":
        # Create a white background and composite
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])  # 3 is the alpha channel
        return background
    elif img.mode in ("RGB", "L"):
        if img.mode == "L":
            return img.convert("RGB")
        return img
    elif img.mode == "P":
        return img.convert("RGB")
    elif img.mode == "LA":
        return img.convert("RGB")
    elif img.mode == "CMYK":
        return img.convert("RGB")
    else:
        return img.convert("RGB")


def maybe_downscale(img: Image.Image, max_dimension: int) -> Image.Image:
    """Downscale image if its largest dimension exceeds max_dimension."""
    w, h = img.size
    largest = max(w, h)
    if largest > max_dimension:
        scale = max_dimension / largest
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        logger.debug(f"Downscaled image from {w}x{h} to {new_w}x{new_h}")
    return img
