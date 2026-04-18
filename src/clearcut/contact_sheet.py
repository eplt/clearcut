"""Contact sheet generation for clearcut."""

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clearcut.selection import SelectionResult
from clearcut.utils.image_ops import composite_on_checkerboard

logger = logging.getLogger(__name__)


def generate_contact_sheet(
    image_name: str,
    original: Image.Image,
    engine_results: list[tuple[str, Image.Image, Image.Image]],  # (name, rgba, mask)
    selection: SelectionResult,
    output_path: Path,
) -> Path:
    """Generate a contact sheet for review.

    Each row contains:
    - Original image
    - Per-engine results on checkerboard
    - Raw masks
    - Final selected winner
    - Numeric scores under each tile
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute layout
    tile_w = 256
    tile_h = 256
    label_h = 40
    n_engines = len(engine_results)
    # Columns: original + engines + masks + winner
    n_cols = 1 + n_engines + n_engines + 1  # original, rgba per engine, masks, winner

    sheet_w = n_cols * tile_w
    sheet_h = tile_h + label_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 240))

    draw = ImageDraw.Draw(sheet)
    font = _get_font(14)

    x_offset = 0

    # Original
    thumb = _make_thumbnail(original, (tile_w, tile_h))
    sheet.paste(thumb, (x_offset, 0))
    _draw_label(draw, x_offset, tile_h, tile_w, "Original", font)
    x_offset += tile_w

    # Engine results (RGBA on checkerboard)
    for engine_name, rgba, mask in engine_results:
        # RGBA on checkerboard
        composite = composite_on_checkerboard(rgba)
        thumb = _make_thumbnail(composite, (tile_w, tile_h))
        sheet.paste(thumb, (x_offset, 0))

        # Find score for this engine
        score = None
        for s in selection.all_scores:
            if s.engine_name == engine_name:
                score = s
                break

        label = f"{engine_name}"
        if score:
            label += f" ({score.final_score:.1f})"
        if engine_name == selection.winner_engine:
            label += " [WINNER]"

        _draw_label(draw, x_offset, tile_h, tile_w, label, font)
        x_offset += tile_w

    # Masks (grayscale)
    for engine_name, rgba, mask in engine_results:
        if mask.mode != "L":
            mask = mask.convert("L")
        thumb = _make_thumbnail(mask.convert("RGB"), (tile_w, tile_h))
        sheet.paste(thumb, (x_offset, 0))
        _draw_label(draw, x_offset, tile_h, tile_w, f"{engine_name} mask", font)
        x_offset += tile_w

    # Winner result highlighted
    winner_rgba = None
    for engine_name, rgba, mask in engine_results:
        if engine_name == selection.winner_engine:
            winner_rgba = rgba
            break

    if winner_rgba:
        composite = composite_on_checkerboard(winner_rgba)
        thumb = _make_thumbnail(composite, (tile_w, tile_h))
        sheet.paste(thumb, (x_offset, 0))
        _draw_label(draw, x_offset, tile_h, tile_w, "SELECTED", font)

    sheet.save(str(output_path))
    logger.info(f"Contact sheet saved: {output_path}")
    return output_path


def _make_thumbnail(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize image to fit within size, maintaining aspect ratio."""
    img_copy = img.copy()
    img_copy.thumbnail(size, Image.LANCZOS)
    # Center on white/tile-sized canvas
    thumb = Image.new("RGB", size, (255, 255, 255))
    x = (size[0] - img_copy.width) // 2
    y = (size[1] - img_copy.height) // 2
    thumb.paste(img_copy, (x, y))
    return thumb


def _draw_label(
    draw: ImageDraw.ImageDraw, x: int, y: int, w: int, text: str, font: ImageFont.FreeTypeFont | None
):
    """Draw a text label below a tile."""
    label_y = y + 4
    draw.text((x + 4, label_y), text, fill=(0, 0, 0), font=font)


def _get_font(size: int = 14):
    """Get a font for labels, falling back to default."""
    try:
        from PIL import ImageFont
        # Try common system fonts
        for font_name in ["Arial", "Helvetica", "DejaVuSans", "Menlo"]:
            try:
                return ImageFont.truetype(font_name, size)
            except (OSError, IOError):
                continue
    except Exception:
        pass
    return ImageFont.load_default()


def generate_batch_review_sheet(
    flagged_results: list[tuple[str, Image.Image, list, SelectionResult]],
    output_path: Path,
) -> Path:
    """Generate a contact sheet with multiple flagged images for batch review.

    Each flagged image gets a row in the sheet.
    """
    if not flagged_results:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tile_w = 256
    tile_h = 256
    label_h = 40
    row_h = tile_h + label_h

    # Determine columns from first result
    _, _, engine_results, _ = flagged_results[0]
    n_cols = 1 + len(engine_results) + 1  # original, engines, winner

    sheet_w = n_cols * tile_w
    sheet_h = row_h * len(flagged_results)

    sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 240))
    font = _get_font(12)

    for row_idx, (image_name, original, engines, selection) in enumerate(flagged_results):
        y_offset = row_idx * row_h
        draw = ImageDraw.Draw(sheet)

        x_offset = 0
        # Original
        thumb = _make_thumbnail(original, (tile_w, tile_h))
        sheet.paste(thumb, (x_offset, y_offset))
        _draw_label(draw, x_offset, y_offset + tile_h, tile_w, image_name[:30], font)
        x_offset += tile_w

        # Engine results
        for engine_name, rgba, mask in engines:
            composite = composite_on_checkerboard(rgba)
            thumb = _make_thumbnail(composite, (tile_w, tile_h))
            sheet.paste(thumb, (x_offset, y_offset))

            score = None
            for s in selection.all_scores:
                if s.engine_name == engine_name:
                    score = s
                    break

            label = f"{engine_name}"
            if score:
                label += f" ({score.final_score:.1f})"
            if engine_name == selection.winner_engine:
                label += " *"

            _draw_label(draw, x_offset, y_offset + tile_h, tile_w, label, font)
            x_offset += tile_w

        # Winner
        for engine_name, rgba, mask in engines:
            if engine_name == selection.winner_engine:
                composite = composite_on_checkerboard(rgba)
                thumb = _make_thumbnail(composite, (tile_w, tile_h))
                sheet.paste(thumb, (x_offset, y_offset))
                _draw_label(draw, x_offset, y_offset + tile_h, tile_w, "WINNER", font)
                break

    sheet.save(str(output_path))
    logger.info(f"Batch review sheet saved: {output_path}")
    return output_path
