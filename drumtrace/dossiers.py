from __future__ import annotations

from dataclasses import dataclass
from math import floor, ceil
from typing import Any

from PIL import Image, ImageDraw

from .cards import fit_line, font, to_pdf
from .errors import require
from .marks import failures_in_region, uncovered_mask
from .profile import Wave, continuous_blocks
from .scale import PlateScale
from .values import Box, Interval, Point, integer, obj, optional_real, text, truth


@dataclass(frozen=True)
class Ticket:
    name: str
    before: float
    after: float
    padding: int
    show_measure: bool
    density: int

    @classmethod
    def read(cls, incoming: Any) -> Ticket:
        row = obj(incoming, "读签见证卡")
        return cls(
            text(row.get("name"), "见证卡名", limit=70) or "Arrival witness",
            optional_real(row.get("before"), "见证前沿", 1.4, 0.02, 25),
            optional_real(row.get("after"), "见证后沿", 2.2, 0.02, 25),
            integer(row.get("padding", 14), "见证取景留边", 3, 150),
            truth(row.get("show_measure"), "标示测量", True),
            integer(row.get("density", 150), "存纸 DPI", 96, 220),
        )

    def serial(self) -> dict:
        return {"name": self.name, "before": self.before, "after": self.after, "padding": self.padding,
                "show_measure": self.show_measure, "density": self.density}


def scope_of_reading(registered: dict, ticket: Ticket) -> Interval:
    anchor = registered["reading"]["seconds"]
    return Interval(anchor - ticket.before, anchor + ticket.after)


def _region(result: dict, traced: dict, window: Interval, image: Image.Image, space: int) -> Box:
    wave = Wave.from_trace(traced)
    points = [row["pixel"] for row in wave.within(window) if row["reliable"]]
    points.append(result["reading"]["source_pixel"])
    x = [spot["x"] for spot in points]
    y = [spot["y"] for spot in points]
    left, right = floor(min(x)) - space, ceil(max(x)) + space + 1
    top, bottom = floor(min(y)) - space, ceil(max(y)) + space + 1
    return Box(max(0, left), max(0, top), min(image.width, right), min(image.height, bottom))


def _paper_strip(
    photo: Image.Image, raw_box: Box, traced: dict, registered: dict, window: Interval,
    size: tuple[int, int], plan: Ticket, marks: list[dict]
) -> tuple[Image.Image, dict]:
    image = photo.crop(raw_box.rect()).convert("RGBA")
    target_w, target_h = size
    factor = min(target_w / raw_box.width, target_h / raw_box.height)
    raster_w, raster_h = max(1, round(raw_box.width * factor)), max(1, round(raw_box.height * factor))
    raster = image.resize((raster_w, raster_h), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", size, "#eee7d5")
    inset_x = (target_w - raster_w) // 2
    inset_y = (target_h - raster_h) // 2
    sheet.paste(raster.convert("RGB"), (inset_x, inset_y), raster.getchannel("A"))
    paint = ImageDraw.Draw(sheet)

    def x(value: float) -> float:
        return inset_x + (value - raw_box.left) / raw_box.width * raster_w

    def y(value: float) -> float:
        return inset_y + (value - raw_box.top) / raw_box.height * raster_h

    cross = registered["reading"]["source_pixel"]
    ix, iy = x(cross["x"]), y(cross["y"])
    paint.line((ix, inset_y, ix, inset_y + raster_h), fill="#b77c31", width=1)
    paint.ellipse((ix - 6, iy - 6, ix + 6, iy + 6), outline="#9e4a33", width=2)
    points = Wave.from_trace(traced).within(window)
    if plan.show_measure:
        for point in points:
            if not point["reliable"]:
                continue
            where = point["pixel"]
            dx, dy = x(where["x"]), y(where["y"])
            paint.point((dx, dy - 3), fill="#326b52")
        confirm = registered["reading"]["confirmed_pixel"]
        if raw_box.contains(confirm["x"], confirm["y"]):
            fx, fy = x(confirm["x"]), y(confirm["y"])
            paint.rectangle((fx - 4, fy - 4, fx + 4, fy + 4), outline="#2e614a", width=2)
    paint.rectangle((inset_x, inset_y, inset_x + raster_w - 1, inset_y + raster_h - 1), outline="#9e987e")
    return sheet, {
        "pixel": cross, "local": {"x": ix, "y": iy},
        "image_rectangle": [inset_x, inset_y, raster_w, raster_h],
        "source": raw_box.serial(),
        "conditions": failures_in_region(raw_box, marks, uncovered_mask(photo, marks)),
    }


def _plot(trace: dict, reading: dict, window: Interval, size: tuple[int, int]) -> Image.Image:
    w, h = size
    out = Image.new("RGB", size, "#fcfaee")
    paint = ImageDraw.Draw(out)
    x0, x1, y0, y1 = 55, w - 24, 20, h - 34
    local = Wave.from_trace(trace).within(window)
    amplitudes = [row["mm"] for row in local if row["reliable"]]
    quiet = reading["reference"]["median_mm"]
    anchor = reading["reading"]["seconds"]
    gate = reading["settings"]["threshold"]
    a, b = min([quiet - gate, *amplitudes]), max([quiet + gate, *amplitudes])
    padding = max(0.11, (b - a) * 0.08)
    a -= padding
    b += padding

    def xy(time: float, value: float) -> tuple[float, float]:
        return x0 + (time - window.start) / window.length * (x1 - x0), y1 - (value - a) / (b - a) * (y1 - y0)

    def grid_line(v: float, color: str):
        _, y = xy(window.start, v)
        paint.line((x0, y, x1, y), fill=color, width=1)

    grid_line(quiet, "#b5bcab")
    if reading["settings"]["polarity"] != "down":
        grid_line(quiet + gate, "#d7a763")
    if reading["settings"]["polarity"] != "up":
        grid_line(quiet - gate, "#d7a763")
    for i in range(6):
        t = window.start + i / 5 * window.length
        x, _ = xy(t, 0)
        paint.line((x, y0, x, y1), fill="#e0dbca", width=1)
        paint.text((x - 10, y1 + 6), f"{t:.4g}", font=font(12), fill="#5f6456")
    for value in (a, quiet, b):
        _, y = xy(0, value)
        paint.text((9, y - 7), f"{value:.3g}", font=font(12), fill="#5f6456")
    blocks = continuous_blocks(local, Wave.from_trace(trace).step_hint)
    for segment in blocks:
        points = [xy(item["seconds"], item["mm"]) for item in segment]
        if len(points) > 1:
            paint.line(points, fill="#2f5e4c", width=2)
        elif points:
            paint.point(points[0], fill="#2f5e4c")
    x, _ = xy(anchor, quiet)
    paint.line((x, y0, x, y1), fill="#984c38", width=2)
    return out


def create(image: Image.Image, scan: dict, marks: list[dict], scale: PlateScale,
           traced: dict, registered: dict, plan: Ticket) -> tuple[dict, Image.Image, bytes]:
    require(registered["can_enter"] and registered["reading"], "在案读签还需核对，不能制作见证卡")
    area = scope_of_reading(registered, plan)
    raw_box = _region(registered, traced, area, image, plan.padding)
    declared = registered["reading"]
    width, height = 1050, 706
    out = Image.new("RGB", (width, height), "#fbf7eb")
    draw = ImageDraw.Draw(out)
    title, face = fit_line(draw, plan.name, "#214238", 29, width - 115)
    draw.text((40, 26), title, font=face, fill="#214238")
    draw.text((41, 66), f"{scan['accession']}   {scan['station']}   /   phase {declared['phase']}",
              font=font(17), fill="#596f60")
    clock = declared["clock"] or "relative time"
    description = f"{declared['seconds']:.6g} s    {clock}    {declared['offset_mm']:.5g} mm"
    draw.text((41, 96), description, font=font(17, True), fill="#214238")
    cut, photo_position = _paper_strip(image, raw_box, traced, registered, area, (970, 275), plan, marks)
    out.paste(cut, (40, 135))
    graph = _plot(traced, registered, area, (970, 205))
    out.paste(graph, (40, 430))
    draw.line((41, height - 56, width - 41, height - 56), fill="#bfbba9", width=1)
    instance = f"SOURCE {scan['original_digest'][:12]}   /   {raw_box.left}:{raw_box.top}   {raw_box.width} × {raw_box.height} px"
    draw.text((42, height - 39), instance, font=font(13), fill="#596f60")
    result = {
        "settings": plan.serial(), "source_view": photo_position, "window": area.serial(),
        "summary": {"confirmed": True, "arrival_seconds": declared["seconds"], "phase": declared["phase"],
                    "amplitude_mm": declared["offset_mm"], "image_width": width, "image_height": height},
        "paper_scale": scale.serial(), "source_hash": scan["original_digest"],
    }
    return result, out, to_pdf(out, plan.density)
