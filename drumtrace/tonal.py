from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .cards import font
from .digitize import luminance, rgb_arrays
from .errors import require
from .marks import uncovered_mask
from .values import Box, choice, integer, obj, optional_real

ORDERS = ("ascending", "descending")


@dataclass(frozen=True)
class GrayRamp:
    area: Box
    patches: int
    minimum_gap: float
    order: str
    channel_deviation: float
    trim: float

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> GrayRamp:
        row = obj(body, "扫描灰阶校验")
        area = Box.read(row.get("area"), width, height, minimum=12)
        count = integer(row.get("patches", 5), "色块数", 3, 16)
        require(area.width >= count * 5 and area.area <= 900_000, "灰阶每块至少 5 px，整框最多 90 万原像素")
        return cls(
            area, count, optional_real(row.get("minimum_gap"), "最小灰阶差", 0.045, 0.005, 0.35),
            choice(row.get("order", "ascending"), "阶梯走向", ORDERS),
            optional_real(row.get("channel_deviation"), "最大色通道偏差", 0.06, 0.005, 0.45),
            optional_real(row.get("trim"), "色块边缘裁去比例", 0.16, 0, 0.39),
        )

    def serial(self) -> dict:
        return {
            "area": self.area.serial(), "patches": self.patches, "minimum_gap": self.minimum_gap,
            "order": self.order, "channel_deviation": self.channel_deviation, "trim": self.trim,
        }


def _trimmed(box: Box, factor: float) -> Box:
    a, b = int(box.width * factor), int(box.height * factor)
    return Box(box.left + a, box.top + b, box.right - a, box.bottom - b)


def _check_patch(rgb: np.ndarray, visible: np.ndarray, zone: Box, settings: GrayRamp) -> dict:
    raw = rgb[zone.top:zone.bottom, zone.left:zone.right]
    valid = visible[zone.top:zone.bottom, zone.left:zone.right]
    core = _trimmed(zone, settings.trim)
    y0, y1 = core.top - zone.top, core.bottom - zone.top
    x0, x1 = core.left - zone.left, core.right - zone.left
    values = raw[y0:y1, x0:x1]
    covered = valid[y0:y1, x0:x1]
    fraction = float(covered.mean())
    colors = values[covered].astype(np.float32) / 255
    result = {
        "part": zone.serial(), "core": core.serial(), "sampled_fraction": round(fraction, 6),
        "support": "ok" if fraction >= 0.85 else "partial",
    }
    if not colors.size:
        return {**result, "luma": None, "rgb": None, "cast": None, "range": None,
                "high_clip": None, "low_clip": None, "status": "uncovered"}
    through = luminance(values)[covered]
    med_rgb = np.median(colors, axis=0)
    contrast = float(np.ptp(med_rgb))
    q = np.quantile(through, [0.1, 0.5, 0.9])
    fate = "ok"
    if fraction < 0.85:
        fate = "partial"
    elif contrast > settings.channel_deviation:
        fate = "cast"
    return {
        **result, "luma": round(float(q[1]), 7), "rgb": np.around(med_rgb, 6).tolist(),
        "range": round(float(q[2] - q[0]), 7), "cast": round(contrast, 7),
        "high_clip": round(float((through >= 0.99).mean()), 6),
        "low_clip": round(float((through <= 0.01).mean()), 6), "status": fate,
    }


def _neighbors(records: list[dict], config: GrayRamp) -> list[dict]:
    expected = 1 if config.order == "ascending" else -1
    output = []
    for n, (a, b) in enumerate(zip(records, records[1:]), start=1):
        if a["luma"] is None or b["luma"] is None or a["support"] != "ok" or b["support"] != "ok":
            output.append({"first": n, "second": n+1, "signed_gap": None, "status": "no_joint_source"})
            continue
        gap = expected * (b["luma"] - a["luma"])
        state = "reversed" if gap < 0 else "too_close" if gap < config.minimum_gap else "ok"
        output.append({"first": n, "second": n+1, "signed_gap": round(gap, 7), "status": state})
    return output


def _view(crop: Image.Image, scope: Box, rows: list[dict], gaps: list[dict]) -> Image.Image:
    display = crop.convert("RGBA")
    scale = min(4, 880 / crop.width, 240 / crop.height)
    width, height = max(100, round(crop.width * scale)), max(36, round(crop.height * scale))
    preview = Image.new("RGB", (max(460, width + 36), height + 90), "#f5efdd")
    content = display.resize((width, height), Image.Resampling.NEAREST)
    preview.paste(content.convert("RGB"), (18, 43), content.getchannel("A"))
    brush = ImageDraw.Draw(preview)
    brush.text((18, 16), "Gray step calibration", font=font(18, True), fill="#264d41")
    color = {"ok": "#427d68", "partial": "#c77c48", "uncovered": "#a74e40", "cast": "#8f67a3"}
    for i, row in enumerate(rows, start=1):
        box = row["core"]
        x0 = 18 + (box["left"] - scope.left) * width / crop.width
        x1 = 18 + (box["right"] - scope.left) * width / crop.width
        y0 = 43 + (box["top"] - scope.top) * height / crop.height
        y1 = 43 + (box["bottom"] - scope.top) * height / crop.height
        brush.rectangle((x0, y0, max(x0 + 1, x1 - 1), max(y0 + 1, y1 - 1)), outline=color[row["status"]])
        line = "—" if row["luma"] is None else f"{row['luma']:.3f}"
        brush.text((x0, height + 51), f"{i}  {line}", font=font(11), fill="#28473d")
    count = sum(row["status"] != "ok" for row in gaps)
    brush.text((18, height + 72), f"Adjacent steps requiring review: {count}", font=font(11), fill="#4d655a")
    return preview


def measure(image: Image.Image, marks: list[dict], config: GrayRamp) -> tuple[dict, Image.Image]:
    box = config.area
    rgb, covered = rgb_arrays(image)
    usable = covered & ~uncovered_mask(image, marks)
    edges = np.linspace(box.left, box.right, config.patches + 1, dtype=int)
    results = [_check_patch(rgb, usable, Box(int(a), box.top, int(b), box.bottom), config)
               for a, b in zip(edges, edges[1:])]
    neighbors = _neighbors(results, config)
    return {
        "settings": config.serial(), "patches": results, "neighbors": neighbors,
        "summary": {
            "included": len(results), "complete": sum(record["support"] == "ok" for record in results),
            "cast": sum(record["status"] == "cast" for record in results),
            "not_monotone": sum(row["status"] == "reversed" for row in neighbors),
            "weak_steps": sum(row["status"] == "too_close" for row in neighbors),
            "pass": all(row["status"] == "ok" for row in (*results, *neighbors)),
        },
    }, _view(image.crop(box.rect()), box, results, neighbors)
