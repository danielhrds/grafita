"""Contact sheet: one cell per image, our render next to Samsung's, with a caption."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (24, 24, 24)
TEXT = (230, 230, 230)
MUTED = (150, 150, 150)


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit(img: np.ndarray, height: int) -> Image.Image:
    im = Image.fromarray(img)
    width = round(im.width * height / im.height)
    return im.resize((width, height), Image.Resampling.LANCZOS)


def contact_sheet(
    cells: list[tuple[str, str, np.ndarray, np.ndarray | None]],
    columns: int = 3,
    thumb_height: int = 360,
    gap: int = 16,
) -> Image.Image:
    """cells: (title, subtitle, ours_uint8, samsung_uint8 or None), already oriented."""
    font, small = _font(18), _font(14)
    caption_h = 52
    rendered = []
    for title, subtitle, ours, samsung in cells:
        parts = [_fit(ours, thumb_height)]
        if samsung is not None:
            parts.append(_fit(samsung, thumb_height))
        w = sum(p.width for p in parts) + gap // 2 * (len(parts) - 1)
        cell = Image.new("RGB", (w, thumb_height + caption_h), BACKGROUND)
        x = 0
        for p in parts:
            cell.paste(p, (x, 0))
            x += p.width + gap // 2
        d = ImageDraw.Draw(cell)
        d.text((0, thumb_height + 6), title, fill=TEXT, font=font)
        d.text((0, thumb_height + 30), subtitle, fill=MUTED, font=small)
        rendered.append(cell)

    cell_w = max(c.width for c in rendered)
    cell_h = thumb_height + caption_h
    rows = -(-len(rendered) // columns)
    sheet = Image.new(
        "RGB",
        (columns * cell_w + (columns + 1) * gap, rows * cell_h + (rows + 1) * gap),
        BACKGROUND,
    )
    for i, cell in enumerate(rendered):
        r, c = divmod(i, columns)
        sheet.paste(cell, (gap + c * (cell_w + gap), gap + r * (cell_h + gap)))
    return sheet


def annotate(
    img: np.ndarray,
    boxes: list[tuple[str, tuple[float, float, float, float]]] = (),
    grid: bool = False,
) -> Image.Image:
    """Draw labelled rectangles (fractions of the image) and optionally a 10 % grid."""
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    font = _font(max(12, w // 60))
    if grid:
        for i in range(1, 10):
            x, y = round(w * i / 10), round(h * i / 10)
            d.line([(x, 0), (x, h)], fill=(255, 255, 0), width=1)
            d.line([(0, y), (w, y)], fill=(255, 255, 0), width=1)
            d.text((x + 3, 3), f".{i}", fill=(255, 255, 0), font=font)
            d.text((3, y + 3), f".{i}", fill=(255, 255, 0), font=font)
    for label, (x, y, bw, bh) in boxes:
        x0, y0, x1, y1 = x * w, y * h, (x + bw) * w, (y + bh) * h
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 255), width=max(2, w // 400))
        d.text((x0 + 4, y0 + 2), label, fill=(255, 0, 255), font=font)
    return im
