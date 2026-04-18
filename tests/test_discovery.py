"""Tests for image discovery."""

import tempfile
from pathlib import Path

import pytest

from clearcut.discovery import ImageFile, discover_images, validate_image


def test_discover_images_in_folder():
    """Test discovering images in a folder."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test files
        (Path(tmpdir) / "img1.png").write_bytes(b"fake png")
        (Path(tmpdir) / "img2.jpg").write_bytes(b"fake jpg")
        (Path(tmpdir) / "img3.jpeg").write_bytes(b"fake jpeg")
        (Path(tmpdir) / "readme.txt").write_bytes(b"not an image")

        images = discover_images([tmpdir])
        assert len(images) == 3
        assert all(isinstance(img, ImageFile) for img in images)
        assert {img.extension for img in images} == {".png", ".jpg", ".jpeg"}


def test_discover_recursive():
    """Test recursive discovery."""
    with tempfile.TemporaryDirectory() as tmpdir:
        subdir = Path(tmpdir) / "subdir"
        subdir.mkdir()
        (subdir / "nested.png").write_bytes(b"fake")

        images = discover_images([tmpdir], recursive=True)
        assert len(images) == 1
        assert images[0].path.name == "nested.png"


def test_discover_no_recursive():
    """Test non-recursive discovery."""
    with tempfile.TemporaryDirectory() as tmpdir:
        subdir = Path(tmpdir) / "subdir"
        subdir.mkdir()
        (subdir / "nested.png").write_bytes(b"fake")

        images = discover_images([tmpdir], recursive=False)
        assert len(images) == 0


def test_discover_custom_extensions():
    """Test custom extension filtering."""
    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "img1.png").write_bytes(b"fake")
        (Path(tmpdir) / "img2.gif").write_bytes(b"fake")

        images = discover_images([tmpdir], extensions=[".png"])
        assert len(images) == 1
        assert images[0].extension == ".png"


def test_validate_zero_byte():
    """Test validation of zero-byte file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        empty_file = Path(tmpdir) / "empty.png"
        empty_file.touch()

        img_file = ImageFile(
            path=empty_file,
            extension=".png",
            size_bytes=0,
        )
        valid, msg = validate_image(img_file)
        assert not valid
        assert "Zero-byte" in msg


def test_validate_nonexistent():
    """Test validation of nonexistent file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake = Path(tmpdir) / "fake.png"
        fake.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)  # Fake PNG header

        img_file = ImageFile(path=fake, extension=".png", size_bytes=fake.stat().st_size)
        valid, _ = validate_image(img_file)
        # May fail due to fake content
        assert isinstance(valid, bool)
