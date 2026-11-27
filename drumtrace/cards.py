from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import ceil, cos, floor, radians, sin
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .digitize import thumbnail
from .errors import require
from .marks import failures_in_region, uncovered_mask
from .values import Box, choice, integer, obj, optional_real, real, text

MM_PER_INCH = 25.4
PAPERS = {"A4": (210, 297), "Letter": (215.9, 279.4)}
SLOT_STRATEGIES = ("least", "roomy")


@dataclass(frozen=True)
class SlotPlan:
    first: tuple[float, float]
    second: tuple[float, float]
    strategy: str

    @classmethod
    def read(cls, body: Any) -> SlotPlan:
        value = obj(body, "夹槽排版")

        def dimensions(key: str, label: str) -> tuple[float, float]:
            row = obj(value.get(key), label)
            return (
                real(row.get("width_mm"), f"{label}实尺宽", 10, 1200),
                real(row.get("height_mm"), f"{label}实尺高", 10, 1200),
            )

        return cls(dimensions("first", "槽一"), dimensions("second", "槽二"),
                   choice(value.get("strategy"), "入槽策略", SLOT_STRATEGIES))

    def pair(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.first, self.second

    def serial(self) -> dict:
        return {
            "first": {"width_mm": self.first[0], "height_mm": self.first[1]},
            "second": {"width_mm": self.second[0], "height_mm": self.second[1]},
            "strategy": self.strategy,
        }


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
    slots: SlotPlan | None

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Sheet:
        row = obj(body, "裁片复核板")
        raw = row.get("regions", [])
        require(isinstance(raw, list) and 0 < len(raw) <= 8, "请选择一到八个原件裁片")
        regions = tuple(Box.read(item, width, height, name="裁片", minimum=4) for item in raw)
        fitting = choice(row.get("fitting", "indexed"), "印图比例", ("indexed", "actual"))
        slots = row.get("slots")
        plan = SlotPlan.read(slots) if slots is not None else None
        if plan is not None:
            require(fitting == "actual", "夹槽排版需要原件实尺")
            require(len(regions) == 2, "夹槽排版需要正好两片裁框")
        result = cls(
            choice(row.get("paper", "A4"), "纸张", PAPERS),
            choice(row.get("orientation", "landscape"), "纸张方向", ("portrait", "landscape")),
            optional_real(row.get("margin_mm"), "装订留白", 12, 4, 35),
            integer(row.get("density", 144), "输出密度", 96, 220),
            fitting,
            text(row.get("name", "Proof board"), "图版标题", required=True, limit=70),
            regions, optional_real(row.get("proof_mm"), "比对直尺长度", 30, 5, 120),
            plan,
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
            "slots": self.slots.serial() if self.slots else None,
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
    if sheet.slots is not None:
        return render_slotted(sheet, scan, image, marks)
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


def _expanded_size(width: int, height: int, degrees: float) -> tuple[int, int]:
    """Size of rotate(-degrees, expand=True); PIL rounds corner positions, 0/90 stay transposes."""
    if degrees == 0:
        return width, height
    if degrees == 90:
        return height, width
    angle = radians(degrees)
    cosine = round(cos(angle), 15)
    sine = round(sin(angle), 15)
    center_x, center_y = width / 2, height / 2
    shift_x = center_x * (1 - cosine) - center_y * sine
    shift_y = center_x * sine + center_y * (1 - cosine)
    xs = (shift_x, shift_x + width * cosine, shift_x + width * cosine + height * sine,
          shift_x + height * sine)
    ys = (shift_y, shift_y - width * sine, shift_y - width * sine + height * cosine,
          shift_y + height * cosine)
    return (ceil(max(xs)) - floor(min(xs)), ceil(max(ys)) - floor(min(ys)))


def _rotation_candidates(pieces: list[tuple[int, int]],
                         slots: list[tuple[int, int]]) -> dict[str, float | None]:
    least = None
    roomy = None
    steps = 9000
    for k in range(steps + 1):
        degrees = 90.0 * k / steps
        narrowest = None
        for (piece_w, piece_h), (slot_w, slot_h) in zip(pieces, slots):
            expanded_w, expanded_h = _expanded_size(piece_w, piece_h, degrees)
            local = min((slot_w - expanded_w) / 2, (slot_h - expanded_h) / 2)
            narrowest = local if narrowest is None else min(narrowest, local)
        if narrowest < 0:
            continue
        if least is None:
            least = degrees
        if roomy is None or narrowest > roomy[0]:
            roomy = (narrowest, degrees)
    return {"least": least, "roomy": None if roomy is None else roomy[1]}


def _slot_boxes(slot_sizes: list[tuple[int, int]], margin: int, gutter: int, photo_top: int,
                area_w: int, area_h: int) -> tuple[str, list[Box]]:
    (w1, h1), (w2, h2) = slot_sizes
    if w1 + gutter + w2 <= area_w and max(h1, h2) <= area_h:
        left = margin + (area_w - (w1 + gutter + w2)) // 2
        return "row", [
            Box(left, photo_top + (area_h - h1) // 2, left + w1, photo_top + (area_h - h1) // 2 + h1),
            Box(left + w1 + gutter, photo_top + (area_h - h2) // 2,
                left + w1 + gutter + w2, photo_top + (area_h - h2) // 2 + h2),
        ]
    require(max(w1, w2) <= area_w and h1 + gutter + h2 <= area_h,
            "两个实尺槽在这张版面上排不下，请换纸张、方向或调整槽尺")
    top = photo_top + (area_h - (h1 + gutter + h2)) // 2
    return "column", [
        Box(margin + (area_w - w1) // 2, top, margin + (area_w - w1) // 2 + w1, top + h1),
        Box(margin + (area_w - w2) // 2, top + h1 + gutter,
            margin + (area_w - w2) // 2 + w2, top + h1 + gutter + h2),
    ]


def render_slotted(sheet: Sheet, scan: dict, image: Image.Image, marks: list[dict]) -> tuple[Image.Image, dict]:
    require(scan["dpi_x"] and scan["dpi_y"], "原文件没有双轴 DPI，不能制作实尺图板")
    slots = sheet.slots
    width, height = [sheet.px(length) for length in sheet.mm_dimensions()]
    margin = sheet.px(sheet.margin_mm)
    gutter = sheet.px(6)
    photo_top = margin + sheet.px(14)
    photo_bottom = height - margin - sheet.px(22)
    area_w = width - 2 * margin
    area_h = photo_bottom - photo_top
    slot_sizes = [(sheet.px(w), sheet.px(h)) for w, h in slots.pair()]
    targets = [
        (round(region.width * sheet.density / scan["dpi_x"]),
         round(region.height * sheet.density / scan["dpi_y"]))
        for region in sheet.regions
    ]
    candidates = _rotation_candidates(targets, slot_sizes)
    degrees = candidates["least"] if slots.strategy == "least" else candidates["roomy"]
    require(degrees is not None, "两片裁框在任何共同右转角下都放不进这两个槽，请放宽槽尺或改小裁框")
    arrangement, boxes = _slot_boxes(slot_sizes, margin, gutter, photo_top, area_w, area_h)
    canvas = Image.new("RGB", (width, height), (253, 250, 243))
    draw = ImageDraw.Draw(canvas)
    body = font(sheet.px(3.5))
    title, title_font = fit_line(draw, sheet.name, "#282e2b", sheet.px(6), width - 2 * margin)
    draw.text((margin, margin), title, font=title_font, fill="#282e2b")
    draw.text((margin, margin + sheet.px(7)), f"{scan['accession']}    {scan['event_date']}    {scan['original_digest'][:12]}",
              font=body, fill="#52706b")
    angle = radians(degrees)
    cosine, sine = cos(angle), sin(angle)
    missing = uncovered_mask(image, marks)
    tiles = []
    narrowest = None
    for i, (origin, target, slot_box, slot_mm) in enumerate(zip(sheet.regions, targets, boxes, slots.pair())):
        crop = image.crop(origin.rect()).convert("RGBA").resize(target, Image.Resampling.LANCZOS)
        rotated = crop.rotate(-degrees, expand=True, resample=Image.Resampling.BICUBIC,
                              fillcolor=(0, 0, 0, 0))
        require(rotated.width <= slot_box.width and rotated.height <= slot_box.height,
                f"第 {i+1} 片右转 {degrees:.2f}° 后放不进自己的槽")
        paste_x = round(slot_box.left + (slot_box.width - rotated.width) / 2)
        paste_y = round(slot_box.top + (slot_box.height - rotated.height) / 2)
        _paste(canvas, rotated, (paste_x, paste_y))
        center_x = paste_x + rotated.width / 2
        center_y = paste_y + rotated.height / 2
        piece_w, piece_h = target

        def corner(px: float, py: float) -> tuple[float, float]:
            x, y = px - piece_w / 2, py - piece_h / 2
            return (x * cosine - y * sine + center_x, x * sine + y * cosine + center_y)

        top_left = corner(0, 0)
        top_right = corner(piece_w, 0)
        bottom_left = corner(0, piece_h)
        bottom_right = corner(piece_w, piece_h)
        pen = max(1, sheet.px(0.35))
        draw.line([top_left, top_right, bottom_right, bottom_left, top_left],
                  fill="#8a4b2c", width=pen, joint="curve")
        ruler_pen = max(2, sheet.px(0.5))
        draw.line([top_left, top_right], fill="#223f35", width=ruler_pen)
        draw.line([top_left, bottom_left], fill="#223f35", width=ruler_pen)
        dot = max(2.0, sheet.px(0.8))
        label_font = font(sheet.px(3.2))
        for order, (px, py) in enumerate((top_left, top_right, bottom_left)):
            draw.ellipse((px - dot, py - dot, px + dot, py + dot), fill="#223f35")
            out_x, out_y = px - center_x, py - center_y
            norm = max(1e-6, (out_x * out_x + out_y * out_y) ** 0.5)
            draw.text((px + out_x / norm * sheet.px(3.6), py + out_y / norm * sheet.px(3.6)),
                      str(order + 1), font=label_font, fill="#223f35", anchor="mm")
        draw.rectangle(slot_box.rect(), outline="#4d6a8a", width=2)
        margin_x_mm = (slot_box.width - rotated.width) / 2 * MM_PER_INCH / sheet.density
        margin_y_mm = (slot_box.height - rotated.height) / 2 * MM_PER_INCH / sheet.density
        local = min(margin_x_mm, margin_y_mm)
        narrowest = local if narrowest is None else min(narrowest, local)
        caption = f"{i+1:02d}   slot {slot_mm[0]:g} x {slot_mm[1]:g} mm   margin {margin_x_mm:.2f} / {margin_y_mm:.2f} mm"
        line, face = fit_line(draw, caption, "#303836", sheet.px(3.0), slot_box.width - sheet.px(3))
        draw.text((slot_box.left + 5, slot_box.bottom - sheet.px(5)), line, font=face, fill="#303836")
        frame_mm = {
            "width": round(origin.width * MM_PER_INCH / scan["dpi_x"], 4),
            "height": round(origin.height * MM_PER_INCH / scan["dpi_y"], 4),
        }
        tiles.append({
            "source": origin.serial(),
            "placement": [paste_x, paste_y, rotated.width, rotated.height],
            "slot": slot_box.serial(),
            "slot_mm": {"width": slot_mm[0], "height": slot_mm[1]},
            "frame_mm": frame_mm,
            "margins_mm": {"horizontal": round(margin_x_mm, 3), "vertical": round(margin_y_mm, 3)},
            "ruler": {
                "vertex": {"x": round(top_left[0], 2), "y": round(top_left[1], 2)},
                "arm_a_end": {"x": round(top_right[0], 2), "y": round(top_right[1], 2)},
                "arm_b_end": {"x": round(bottom_left[0], 2), "y": round(bottom_left[1], 2)},
                "arm_a_mm": frame_mm["width"],
                "arm_b_mm": frame_mm["height"],
                "angle_deg": 90.0,
            },
            **failures_in_region(origin, marks, missing),
        })
    y = photo_bottom + sheet.px(8)
    length = sheet.px(sheet.proof_mm)
    draw.line((margin, y, margin + length, y), fill="#282e2b", width=max(1, sheet.px(0.30)))
    for stop in (margin, margin + length):
        draw.line((stop, y - sheet.px(2), stop, y + sheet.px(2)), fill="#282e2b", width=2)
    draw.text((margin, y + sheet.px(3)), f"{sheet.proof_mm:g} mm  ·  Print at 100%", font=body, fill="#52706b")
    return canvas, {
        "settings": sheet.serial(), "expected_mm": list(sheet.mm_dimensions()), "pixels": [width, height],
        "source": scan["id"], "dpi": sheet.density,
        "layout": {
            "kind": "clamped_slots", "strategy": slots.strategy,
            "rotation_deg": round(degrees, 4),
            "candidates": {key: None if value is None else round(value, 4)
                           for key, value in candidates.items()},
            "narrowest_margin_mm": round(narrowest, 3), "arrangement": arrangement,
        },
        "tiles": tiles,
        "measurement_bar": {"millimeters": sheet.proof_mm, "pixels": length},
    }


def to_pdf(image: Image.Image, density: int) -> bytes:
    output = BytesIO()
    image.convert("RGB").save(output, "PDF", resolution=density)
    return output.getvalue()
