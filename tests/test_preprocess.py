"""Tests for preprocessing."""

import tempfile
from pathlib import Path

from PIL import Image

from clearcut.config import PreprocessConfig
from clearcut.discovery import ImageFile
from clearcut.preprocess import convert_to_rgb, maybe_downscale, prepare_image


def test_convert_rgba_to_rgb():
    """Test RGBA to RGB conversion with white background."""
    rgba = Image.new("RGBA", (10, 10), (255, 0, 0, 128))
    rgb = convert_to_rgb(rgba)
    assert rgb.mode == "RGB"
    assert rgb.size == (10, 10)


def test_convert_grayscale_to_rgb():
    """Test grayscale to RGB conversion."""
    gray = Image.new("L", (10, 10), 128)
    rgb = convert_to_rgb(gray)
    assert rgb.mode == "RGB"


def test_convert_rgb_unchanged():
    """Test RGB mode is unchanged."""
    rgb = Image.new("RGB", (10, 10), (255, 0, 0))
    result = convert_to_rgb(rgb)
    assert result is rgb


def test_maybe_downscale():
    """Test downscaling large images."""
    img = Image.new("RGB", (2000, 1000))
    result = maybe_downscale(img, 1024)
    assert max(result.size) == 1024
    # Aspect ratio preserved
    assert result.width == 1024
    assert result.height == 512


def test_maybe_downscale_no_change():
    """Test no downscaling for small images."""
    img = Image.new("RGB", (512, 256))
    result = maybe_downscale(img, 1024)
    assert result is img


def test_prepare_image_basic():
    """Test basic image preparation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a real test image
        img = Image.new("RGB", (100, 100), (255, 0, 0))
        img_path = Path(tmpdir) / "test.png"
        img.save(str(img_path))

        image_file = ImageFile(
            path=img_path,
            extension=".png",
            size_bytes=img_path.stat().st_size,
        )

        config = PreprocessConfig(exif_transpose=True, pad_border_px=0, max_dimension=None)
        result = prepare_image(image_file, config)

        assert result is not None
        assert result.image.mode == "RGB"
        assert result.original_size == (100, 100)
        assert result.source_hash is not None
        assert not result.was_padded


def test_prepare_image_with_padding():
    """Test image preparation with border padding."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (100, 100), (255, 0, 0))
        img_path = Path(tmpdir) / "test.png"
        img.save(str(img_path))

        image_file = ImageFile(
            path=img_path,
            extension=".png",
            size_bytes=img_path.stat().st_size,
        )

        config = PreprocessConfig(exif_transpose=True, pad_border_px=10, max_dimension=None)
        result = prepare_image(image_file, config)

        assert result is not None
        assert result.was_padded
        assert result.image.size == (120, 120)  # 100 + 2*10
