from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, find_objects, gaussian_filter, label, uniform_filter

from .digitize import luminance, rgb_arrays
from .errors import require
from .marks import uncovered_mask
from .values import Box, integer, obj, optional_real

LABELS = {"pale": "褪印", "streak": "刮印", "dark": "污迹"}


@dataclass(frozen=True)
class Detection:
    area: Box
    contrast: float
    minimal_area: int
    noise_sigma: float
    max_findings: int

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Detection:
        options = obj(body, "纸况巡检")
        region = Box.read(options.get("area"), width, height, name="巡检窗", minimum=20)
        require(region.area <= 2_500_000, "这是局部纸况巡检，裁框最多 250 万原像素")
        return cls(region, optional_real(options.get("contrast"), "局部明暗异常", 0.16, 0.03, 0.7),
                   integer(options.get("minimal_area", 20), "最小连续像素数", 6, 4000),
                   optional_real(options.get("noise_sigma"), "背景纹理像素", 6, 1, 30),
                   integer(options.get("max_findings", 18), "最多显示", 1, 60))

    def serial(self) -> dict:
        return {
            "area": self.area.serial(), "contrast": self.contrast, "minimal_area": self.minimal_area,
            "noise_sigma": self.noise_sigma, "max_findings": self.max_findings,
        }


def _observed_gauss(gray: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    value = gaussian_filter(np.where(valid, gray, 0), sigma=sigma)
    denominator = gaussian_filter(valid.astype(float), sigma=sigma)
    return np.divide(value, denominator, out=gray.copy(), where=denominator > 0.12)


def _shape_test(component: np.ndarray) -> tuple[float, float]:
    y, x = np.nonzero(component)
    coords = np.stack([x, y], axis=1)
    matrix = np.cov(coords.T)
    eigenvalue, eigenvector = np.linalg.eigh(matrix)
    skew = float(np.sqrt(max(1, eigenvalue[-1]) / max(0.25, eigenvalue[0])))
    vx, vy = eigenvector[:, -1]
    direction = float(np.degrees(np.arctan2(vy, vx)) % 180)
    return skew, direction


def _separate(shape: np.ndarray, response: np.ndarray, config: Detection, light: bool) -> list[dict]:
    refined = binary_closing(shape, structure=np.ones((3, 3)))
    connected, _ = label(refined, structure=np.ones((3, 3)))
    items = []
    for i, slices in enumerate(find_objects(connected), start=1):
        if slices is None:
            continue
        component = (connected[slices] == i) & shape[slices]
        size = int(component.sum())
        if size < config.minimal_area:
            continue
        rows, cols = slices
        skew, angle = _shape_test(component)
        if skew >= 4:
            selected = "streak"
        elif light:
            selected = "pale"
        else:
            selected = "dark"
        position = Box(
            int(config.area.left + cols.start), int(config.area.top + rows.start),
            int(config.area.left + cols.stop), int(config.area.top + rows.stop),
        )
        values = np.abs(response[slices][component])
        avg = float(values.mean())
        items.append({
            "candidate": selected, "label": LABELS[selected], "area": position.serial(), "pixels": size,
            "contrast_mean": round(avg, 6), "contrast_peak": round(float(values.max()), 6),
            "angle": round(angle, 3), "elongation": round(skew, 4),
            "coverage": round(size / position.area, 5), "importance": round(avg * np.sqrt(size), 5),
        })
    return items


def _render(crop: Image.Image, items: list[dict], region: Box) -> Image.Image:
    rgba = crop.convert("RGBA")
    over = Image.new("RGBA", crop.size)
    draw = ImageDraw.Draw(over)
    for row in items:
        box = Box(**row["area"])
        points = (box.left - region.left, box.top - region.top, box.right - region.left - 1,
                  box.bottom - region.top - 1)
        ink = {"dark": (155, 75, 147), "pale": (37, 151, 128), "streak": (207, 132, 54)}[row["candidate"]]
        draw.rectangle(points, fill=(*ink, 58), outline=(*ink, 240), width=2)
    return Image.alpha_composite(rgba, over)


def detect(image: Image.Image, marks: list[dict], config: Detection) -> tuple[dict, Image.Image]:
    scope = config.area
    crop = image.crop(scope.rect())
    rgb, visible = rgb_arrays(crop)
    keep = visible & ~uncovered_mask(image, marks)[scope.top:scope.bottom, scope.left:scope.right]
    gray = luminance(rgb)
    paper = _observed_gauss(gray, keep, config.noise_sigma * 2)
    smooth = _observed_gauss(gray, keep, 0.8)
    residual = smooth - paper
    dark = residual < -config.contrast
    light = residual > config.contrast
    density = uniform_filter(keep.astype(np.float32), size=5, mode="nearest")
    valid = keep & (density > 0.76)
    readings = [*_separate(dark & valid, residual, config, False),
                *_separate(light & valid, residual, config, True)]
    readings.sort(key=lambda row: (-row["importance"], row["area"]["left"], row["area"]["top"]))
    chosen = readings[:config.max_findings]
    report = {
        "settings": config.serial(), "findings": chosen,
        "summary": {
            "total": len(readings), "shown": len(chosen), "unobserved_pixels": int((~keep).sum()),
            "dark_candidates": sum(row["candidate"] == "dark" for row in chosen),
            "light_candidates": sum(row["candidate"] == "pale" for row in chosen),
            "streak_candidates": sum(row["candidate"] == "streak" for row in chosen),
        },
    }
    return report, _render(crop, chosen, scope)
