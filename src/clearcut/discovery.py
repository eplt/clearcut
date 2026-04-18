"""Image discovery layer for clearcut."""

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageFile:
    """Represents a discovered image file."""
    path: Path
    extension: str
    size_bytes: int

    @property
    def stem(self) -> str:
        return self.path.stem


def discover_images(
    input_paths: list[str | Path],
    extensions: list[str] | None = None,
    recursive: bool = True,
) -> list[ImageFile]:
    """Scan folders for supported image files.

    Args:
        input_paths: List of file or directory paths to scan.
        extensions: Supported file extensions (e.g. ['.png', '.jpg', '.jpeg']).
        recursive: Whether to scan directories recursively.

    Returns:
        List of ImageFile objects, deduplicated and sorted by path.
    """
    if extensions is None:
        extensions = [".png", ".jpg", ".jpeg"]

    extensions_lower = [e.lower() for e in extensions]
    seen: set[Path] = set()
    results: list[ImageFile] = []

    for input_path in input_paths:
        p = Path(input_path).resolve()

        if p.is_file():
            if p.suffix.lower() in extensions_lower and p not in seen:
                seen.add(p)
                results.append(ImageFile(
                    path=p,
                    extension=p.suffix.lower(),
                    size_bytes=p.stat().st_size,
                ))
            continue

        if not p.is_dir():
            logger.warning(f"Input path does not exist, skipping: {p}")
            continue

        # Directory scanning
        pattern = "**/*" if recursive else "*"
        for file_path in p.glob(pattern):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in extensions_lower:
                continue
            if file_path in seen:
                continue

            seen.add(file_path)
            results.append(ImageFile(
                path=file_path,
                extension=file_path.suffix.lower(),
                size_bytes=file_path.stat().st_size,
            ))

    # Sort by path for deterministic ordering
    results.sort(key=lambda x: x.path)
    logger.info(f"Discovered {len(results)} image(s) from {len(input_paths)} input path(s)")
    return results


def validate_image(image_file: ImageFile) -> tuple[bool, str]:
    """Check if an image file is valid (non-zero, readable).

    Returns:
        (is_valid, error_message)
    """
    if image_file.size_bytes == 0:
        return False, f"Zero-byte file: {image_file.path}"

    try:
        from PIL import Image
        with Image.open(image_file.path) as img:
            img.verify()
        return True, ""
    except Exception as e:
        return False, f"Cannot open image: {image_file.path} - {e}"
