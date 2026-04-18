"""Image operation utilities for clearcut."""

from pathlib import Path

import numpy as np
from PIL import Image


def create_checkerboard(width: int, height: int, size: int = 16) -> Image.Image:
    """Create a checkerboard pattern background for transparency preview."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if ((x // size) + (y // size)) % 2 == 0:
                img[y, x] = [255, 255, 255]
            else:
                img[y, x] = [200, 200, 200]
    return Image.fromarray(img, "RGB")


def composite_on_checkerboard(rgba: Image.Image, checker_size: int = 16) -> Image.Image:
    """Composite an RGBA image onto a checkerboard background."""
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")

    checkerboard = create_checkerboard(rgba.width, rgba.height, checker_size)
    checkerboard = checkerboard.convert("RGBA")
    result = Image.alpha_composite(checkerboard, rgba)
    return result


def add_padding(
    img: Image.Image, pad_px: int, mode: str = "RGBA"
) -> Image.Image:
    """Add border padding to an image."""
    if pad_px <= 0:
        return img

    new_width = img.width + 2 * pad_px
    new_height = img.height + 2 * pad_px
    padded = Image.new(mode, (new_width, new_height), 0)
    padded.paste(img, (pad_px, pad_px))
    return padded


def strip_padding(
    img: Image.Image, pad_px: int, original_size: tuple[int, int] | None = None
) -> Image.Image:
    """Remove border padding from an image."""
    if pad_px <= 0:
        return img

    left = pad_px
    top = pad_px
    right = img.width - pad_px
    bottom = img.height - pad_px

    if original_size is not None:
        # Crop back to original size centered
        cx = img.width // 2
        cy = img.height // 2
        ow, oh = original_size
        left = cx - ow // 2
        top = cy - oh // 2
        right = left + ow
        bottom = top + oh

    return img.crop((left, top, right, bottom))
