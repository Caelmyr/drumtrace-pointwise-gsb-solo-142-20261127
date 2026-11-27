from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import ceil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .digitize import thumbnail
from .errors import require
from .marks import failures_in_region, uncovered_mask
from .values import Box, choice, integer, obj, optional_real, text

MM_PER_INCH = 25.4
PAPERS = {"A4": (210, 297), "Letter": (215.9, 279.4)}


@dataclass(frozen=True)
class Sheet:
    paper: str
    orientation: str
    margin_mm: float
    density: int
    fitting: str
    name: str
    regions: tuple[Box, ...]
    proof_mm: float

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Sheet:
        row = obj(body, "裁片复核板")
        raw = row.get("regions", [])
        require(isinstance(raw, list) and 0 < len(raw) <= 8, "请选择一到八个原件裁片")
        regions = tuple(Box.read(item, width, height, name="裁片", minimum=4) for item in raw)
        result = cls(
            choice(row.get("paper", "A4"), "纸张", PAPERS),
            choice(row.get("orientation", "landscape"), "纸张方向", ("portrait", "landscape")),
            optional_real(row.get("margin_mm"), "装订留白", 12, 4, 35),
            integer(row.get("density", 144), "输出密度", 96, 220),
            choice(row.get("fitting", "indexed"), "印图比例", ("indexed", "actual")),
            text(row.get("name", "Proof board"), "图版标题", required=True, limit=70),
            regions, optional_real(row.get("proof_mm"), "比对直尺长度", 30, 5, 120),
        )
        return result

    def mm_dimensions(self) -> tuple[float, float]:
        w, h = PAPERS[self.paper]
        return (h, w) if self.orientation == "landscape" else (w, h)

    def px(self, mm: float) -> int:
        return round(mm * self.density / MM_PER_INCH)

    def serial(self) -> dict:
        return {
            "paper": self.paper, "orientation": self.orientation, "margin_mm": self.margin_mm,
            "density": self.density, "fitting": self.fitting, "name": self.name,
            "regions": [box.serial() for box in self.regions], "proof_mm": self.proof_mm,
        }


def font(size: int, bold: bool = False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(family, size)
    except OSError:
        return ImageFont.load_default(size=size)


def fit_line(draw: ImageDraw.ImageDraw, message: str, shade: str, initial: int,
             max_width: int) -> tuple[str, ImageFont.ImageFont]:
    size = initial
    face = font(size)
    while size > 9 and draw.textlength(message, font=face) > max_width:
        size -= 1
        face = font(size)
    if draw.textlength(message, font=face) <= max_width:
        return message, face
    trim = message
    while trim and draw.textlength(trim + "…", font=face) > max_width:
        trim = trim[:-1]
    return trim + "…", face


def _paste(canvas: Image.Image, photo: Image.Image, location: tuple[int, int]):
    if photo.mode == "RGBA":
        canvas.paste(photo.convert("RGB"), location, photo.getchannel("A"))
    else:
        canvas.paste(photo.convert("RGB"), location)


def _tiles(sheet: Sheet, width: int, height: int) -> tuple[list[Box], int, int]:
    margin = sheet.px(sheet.margin_mm)
    usable_w = width - 2 * margin
    photo_top = margin + sheet.px(14)
    photo_bottom = height - margin - sheet.px(22)
    count = len(sheet.regions)
    columns = 1 if count == 1 else (3 if count > 4 else 2)
    rows = ceil(count / columns)
    gutter = sheet.px(4)
    box_y = (photo_bottom - photo_top - (rows - 1) * gutter) // rows
    box_x = (usable_w - (columns - 1) * gutter) // columns
    tiles = []
    for i in range(count):
        y = photo_top + (i // columns) * (box_y + gutter)
        x = margin + (i % columns) * (box_x + gutter)
        tiles.append(Box(x, y, x + box_x, y + box_y))
    return tiles, margin, photo_bottom


def render(sheet: Sheet, scan: dict, image: Image.Image, marks: list[dict]) -> tuple[Image.Image, dict]:
    width, height = [sheet.px(length) for length in sheet.mm_dimensions()]
    canvas = Image.new("RGB", (width, height), (253, 250, 243))
    draw = ImageDraw.Draw(canvas)
    tiles, margin, photo_bottom = _tiles(sheet, width, height)
    body = font(sheet.px(3.5))
    title, title_font = fit_line(draw, sheet.name, "#282e2b", sheet.px(6), width - 2 * margin)
    draw.text((margin, margin), title, font=title_font, fill="#282e2b")
    draw.text((margin, margin + sheet.px(7)), f"{scan['accession']}    {scan['event_date']}    {scan['original_digest'][:12]}",
              font=body, fill="#52706b")
    missing = uncovered_mask(image, marks)
    audit = []
    for i, (origin, tile) in enumerate(zip(sheet.regions, tiles)):
        crop = image.crop(origin.rect())
        max_width = tile.width - sheet.px(3)
        max_height = tile.height - sheet.px(8)
        if sheet.fitting == "actual":
            require(scan["dpi_x"] and scan["dpi_y"], "原文件没有双轴 DPI，不能制作实尺图板")
            target = (round(crop.width * sheet.density / scan["dpi_x"]),
                      round(crop.height * sheet.density / scan["dpi_y"]))
            require(max_width >= target[0] > 0 and max_height >= target[1] > 0,
                    f"第 {i+1} 片在这一实尺格放不下", max_width=max_width, max_height=max_height)
            crop = crop.resize(target, Image.Resampling.LANCZOS)
        else:
            crop.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        audit_row = failures_in_region(origin, marks, missing)
        dx = tile.left + (tile.width - crop.width) // 2
        dy = tile.top + (max_height - crop.height) // 2
        _paste(canvas, crop, (dx, dy))
        draw.rectangle(tile.rect(), outline="#b4b8ac", width=1)
        description = f"{i+1:02d}   {origin.left}:{origin.top}   {origin.width} x {origin.height} px"
        if audit_row["unavailable"]:
            description += "   /   missing"
        line, face = fit_line(draw, description, "#303836", sheet.px(3.0), max_width)
        draw.text((tile.left + 5, tile.bottom - sheet.px(5)), line, font=face, fill="#303836")
        audit.append({"source": origin.serial(), "placement": [dx, dy, crop.width, crop.height], **audit_row})
    y = photo_bottom + sheet.px(8)
    length = sheet.px(sheet.proof_mm)
    draw.line((margin, y, margin + length, y), fill="#282e2b", width=max(1, sheet.px(0.30)))
    for stop in (margin, margin + length):
        draw.line((stop, y - sheet.px(2), stop, y + sheet.px(2)), fill="#282e2b", width=2)
    draw.text((margin, y + sheet.px(3)), f"{sheet.proof_mm:g} mm  ·  Print at 100%", font=body, fill="#52706b")
    return canvas, {
        "settings": sheet.serial(), "expected_mm": list(sheet.mm_dimensions()), "pixels": [width, height],
        "source": scan["id"], "dpi": sheet.density, "tiles": audit,
        "measurement_bar": {"millimeters": sheet.proof_mm, "pixels": length},
    }


def to_pdf(image: Image.Image, density: int) -> bytes:
    output = BytesIO()
    image.convert("RGB").save(output, "PDF", resolution=density)
    return output.getvalue()
