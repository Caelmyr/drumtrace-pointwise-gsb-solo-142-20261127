from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .cards import font
from .digitize import raster_artifact, rgb_arrays
from .errors import require
from .marks import failures_in_region, uncovered_mask
from .scale import PlateScale
from .values import Box, Point, choice, integer, obj, truth


@dataclass(frozen=True)
class Cutout:
    region: Box
    enlargement: int
    rulers: str
    loss: str
    caption: bool

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Cutout:
        value = obj(body, "原件放大取读")
        rect = Box.read(value.get("region"), width, height, name="放大原件框", minimum=6)
        scale = integer(value.get("enlargement", 2), "显示倍数", 1, 8)
        require(max(rect.width, rect.height) * scale <= 3600 and rect.area * scale * scale <= 2_400_000,
                "取读副图超过像素预算，请缩小取读区或缩小倍数")
        return cls(rect, scale, choice(value.get("rulers", "pixel"), "边梭标注", ("pixel", "physical", "none")),
                   choice(value.get("loss", "outline"), "无原扫显示", ("clear", "outline", "paper")),
                   truth(value.get("caption"), "调阅信息", True))

    def serial(self) -> dict:
        return {
            "region": self.region.serial(), "enlargement": self.enlargement,
            "rulers": self.rulers, "loss": self.loss, "caption": self.caption,
        }


def _legend_position(i: int, span: int, steps: int) -> int:
    return round(i * (span - 1) / steps)


def _ruler_marks(output: Image.Image, clip: Cutout, inset: int, top: int,
                 scale: PlateScale | None) -> dict:
    draw = ImageDraw.Draw(output)
    rect = clip.region
    width, height = rect.width * clip.enlargement, rect.height * clip.enlargement
    horizontal = []
    vertical = []
    begin = (inset, top)
    gray = "#667267"
    pen = font(11)
    top_anchor_pixels = min(5, max(1, width // 85))
    left_anchor_pixels = min(4, max(1, height // 70))
    for i in range(top_anchor_pixels + 1):
        x = _legend_position(i, width, top_anchor_pixels)
        px = rect.left + x / clip.enlargement
        label = f"{round(px, 2):g}"
        if clip.rulers == "physical":
            result = scale.to_physical(Point(px, rect.top))
            label = f"{result['seconds']:.4g} s"
        draw.line((begin[0] + x, top - 4, begin[0] + x, top), fill=gray, width=1)
        draw.text((begin[0] + x - 5, top - 20), label, font=pen, fill=gray)
        horizontal.append({"x": x, "raw": px, "label": label})
    for i in range(left_anchor_pixels + 1):
        y = _legend_position(i, height, left_anchor_pixels)
        py = rect.top + y / clip.enlargement
        label = f"{round(py, 2):g}"
        if clip.rulers == "physical":
            result = scale.to_physical(Point(rect.left, py))
            label = f"{result['mm']:.4g} mm"
        draw.line((inset - 4, top + y, inset, top + y), fill=gray, width=1)
        draw.text((5, top + y - 7), label, font=pen, fill=gray)
        vertical.append({"y": y, "raw": py, "label": label})
    return {"horizontal": horizontal, "vertical": vertical}


def zoomed(image: Image.Image, scan: dict, annotations: list[dict], clip: Cutout,
           scale: PlateScale | None) -> tuple[dict, Image.Image]:
    require(clip.rulers != "physical" or scale is not None, "毫米与秒标需要已保存的标尺")
    rect = clip.region
    crop = image.crop(rect.rect())
    rgb, visible = rgb_arrays(crop)
    unavailable = uncovered_mask(image, annotations)
    support = visible & ~unavailable[rect.top:rect.bottom, rect.left:rect.right]
    values = rgb.copy()
    if clip.loss != "clear":
        values[~support] = (234, 217, 196) if clip.loss == "paper" else (230, 183, 129)
    if clip.loss == "outline":
        y, x = np.indices(support.shape)
        values[(~support) & ((x - y) % 7 < 2)] = (183, 109, 56)
    plot = raster_artifact(crop, values, support if clip.loss == "clear" else np.ones(support.shape, dtype=bool))
    w, h = plot.width * clip.enlargement, plot.height * clip.enlargement
    plot = plot.resize((w, h), resample=Image.Resampling.NEAREST)
    guides = clip.rulers != "none"
    inset = 76 if guides else 0
    top = 36 if guides else 0
    bottom = 36 if clip.caption else 0
    pad_right = 54 if guides else 0
    size = (w + inset + pad_right, h + top + bottom)
    view = Image.new("RGBA", size, (249, 243, 226, 255))
    if clip.loss == "clear":
        view.paste(plot, (inset, top))
    else:
        view.alpha_composite(plot, (inset, top))
    readings = _ruler_marks(view, clip, inset, top, scale) if guides else None
    if clip.caption:
        draw = ImageDraw.Draw(view)
        note = f"{scan['accession']}   {rect.left}:{rect.top}   {scan['original_digest'][:12]}"
        draw.text((7, h + top + 11), note, fill="#364842", font=font(12))
    return {
        "settings": clip.serial(), "ticks": readings,
        "summary": {"image_width": size[0], "image_height": size[1], "image_x": inset, "image_y": top,
                    **failures_in_region(rect, annotations, unavailable)},
    }, view
