from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from .digitize import luminance, rgb_arrays
from .errors import require
from .marks import point_evidence, uncovered_mask
from .scale import PlateScale
from .values import Interval, choice, integer, obj, optional_real, timestamp


@dataclass(frozen=True)
class Plane:
    time: Interval
    amplitude: Interval
    width: int
    height: int
    mode: str
    offset: float
    threshold: float

    @classmethod
    def read(cls, body: Any) -> Plane:
        value = obj(body, "复扫比绘")
        width = integer(value.get("width", 800), "并看宽度", 64, 1600)
        height = integer(value.get("height", 260), "并看高度", 32, 900)
        require(width * height <= 900_000, "比绘窗口最多 90 万像素")
        region = Interval.read(value.get("time"), "走时")
        amplitude = Interval.read(value.get("amplitude"), "振幅")
        require(region.length <= 86400 and amplitude.length <= 500, "比绘图窗过宽")
        return cls(region, amplitude, width, height,
                   choice(value.get("mode", "overlay"), "比绘显示", ("overlay", "difference", "wipe")),
                   optional_real(value.get("offset"), "B 加时", 0, -86400, 86400),
                   optional_real(value.get("threshold"), "差异门槛", 0.22, 0, 1))

    def parameters(self) -> dict:
        return {
            "time": self.time.serial(), "amplitude": self.amplitude.serial(), "width": self.width,
            "height": self.height, "mode": self.mode, "offset": self.offset, "threshold": self.threshold,
        }


@dataclass
class Rendition:
    rgb: np.ndarray
    valid: np.ndarray
    raw_x: np.ndarray
    raw_y: np.ndarray
    seconds: np.ndarray


def _reference_time(a: PlateScale, b: PlateScale, owner: str) -> datetime | None:
    chosen = a if owner == "a" else b
    if not chosen.start:
        return None
    return timestamp(chosen.start, "纸件时刻")


def time_shift(a: PlateScale, b: PlateScale, user_offset: float) -> float:
    ref_a = _reference_time(a, b, "a")
    ref_b = _reference_time(a, b, "b")
    if ref_a and ref_b:
        return (ref_b - ref_a).total_seconds() + user_offset
    return user_offset


def physical_grid(scale: PlateScale, seconds: np.ndarray, mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchors = scale.anchors()
    as_x = np.asarray([row[1] for row in anchors], dtype=np.float64)
    as_u = np.asarray([row[0] for row in anchors], dtype=np.float64)
    fraction = np.interp(seconds, as_x, as_u)
    anchored = (seconds >= as_x[0]) & (seconds <= as_x[-1])
    vertical = mm / scale.mm_extent
    ((a, b), (c, d)) = scale.matrix
    x = scale.zero.x + a * fraction[None, :] + b * vertical[:, None]
    y = scale.zero.y + c * fraction[None, :] + d * vertical[:, None]
    return x, y, anchored


def project(scan: Image.Image, scale: PlateScale, marks: list[dict], plane: Plane, offset: float = 0.0) -> Rendition:
    seconds = np.linspace(plane.time.start, plane.time.stop, plane.width) - offset
    mm = np.linspace(plane.amplitude.stop, plane.amplitude.start, plane.height)
    sx, sy, anchored = physical_grid(scale, seconds, mm)
    data, visible = rgb_arrays(scan)
    evidence = visible & ~uncovered_mask(scan, marks)
    position = np.stack([sy, sx])
    fraction = map_coordinates(evidence.astype(np.float32), position, order=1, cval=0, prefilter=False)
    usable = (fraction >= 0.9999) & anchored[None, :]
    rgb = np.zeros((plane.height, plane.width, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[:, :, channel] = map_coordinates(data[:, :, channel], position, order=1, cval=0, prefilter=False)
    rgb[~usable] = 0
    return Rendition(rgb, usable, sx, sy, seconds)


def _comparison(left: Rendition, right: Rendition, plane: Plane) -> tuple[np.ndarray, dict]:
    a, b = luminance(left.rgb), luminance(right.rgb)
    shared = left.valid & right.valid
    left_only = left.valid & ~right.valid
    right_only = right.valid & ~left.valid
    delta = np.abs(a - b)
    color = np.zeros((*shared.shape, 3), dtype=np.float32)
    color[:] = (222, 214, 196)
    if plane.mode == "difference":
        strength = np.clip(delta / max(0.04, plane.threshold), 0, 1)
        color[shared] = np.stack([220 - 86 * strength, 231 - 167 * strength, 219 - 111 * strength], axis=2)[shared]
    elif plane.mode == "wipe":
        middle = plane.width // 2
        color[:, :middle] = left.rgb[:, :middle]
        color[:, middle:] = right.rgb[:, middle:]
    else:
        color[shared] = np.stack([185 + 66 * a, 132 + 113 * b, 132 + 112 * a], axis=2)[shared]
    color[left_only] = np.stack([83 + 151 * a, 53 + 164 * a, 55 + 133 * a], axis=2)[left_only]
    color[right_only] = np.stack([44 + 163 * b, 87 + 147 * b, 89 + 148 * b], axis=2)[right_only]
    color[~(left.valid | right.valid)] = (224, 218, 203)
    count = int(shared.sum())
    agreement = {
        "joint_pixels": count, "a_only_pixels": int(left_only.sum()), "b_only_pixels": int(right_only.sum()),
        "neither_pixels": int((~(left.valid | right.valid)).sum()),
        "difference_fraction": round(float((delta[shared] > plane.threshold).mean()), 6) if count else None,
        "mean_luma_difference": round(float(delta[shared].mean()), 6) if count else None,
    }
    return np.rint(np.clip(color, 0, 255)).astype(np.uint8), agreement


def _rows(plane: Plane, left: Rendition, right: Rendition) -> list[dict]:
    metric = np.abs(luminance(left.rgb) - luminance(right.rgb))
    shared = left.valid & right.valid
    rows = []
    for part in np.array_split(np.arange(plane.width), min(16, plane.width)):
        paired = shared[:, part]
        sample = metric[:, part][paired]
        start = plane.time.start + part[0] * plane.time.length / (plane.width - 1)
        stop = plane.time.start + part[-1] * plane.time.length / (plane.width - 1)
        rows.append({
            "start": round(float(start), 6), "stop": round(float(stop), 6),
            "paired_fraction": round(float(paired.mean()), 6),
            "strong_difference": round(float((sample > plane.threshold).mean()), 6) if sample.size else None,
        })
    return rows


def compare(plane: Plane, first: tuple, second: tuple) -> tuple[dict, Image.Image]:
    actual_offset = time_shift(first[1], second[1], plane.offset)
    require(isfinite(actual_offset), "两次校时差无效")
    a = project(*first, plane)
    b = project(*second, plane, actual_offset)
    rgb, metrics = _comparison(a, b, plane)
    return {
        "plane": plane.parameters(),
        "effective_offset_seconds": actual_offset,
        "clock_aligned": bool(first[1].start and second[1].start),
        "summary": metrics, "intervals": _rows(plane, a, b),
    }, Image.fromarray(rgb)


def locate(a: tuple, b: tuple, plane: Plane, seconds: float, mm: float) -> dict:
    actual_offset = time_shift(a[1], b[1], plane.offset)
    ret = {"seconds": seconds, "mm": mm, "sources": {}}
    for label, record, offset in (("a", a, 0), ("b", b, actual_offset)):
        scan, scale, masks = record
        absolute = seconds - offset
        point, extended = scale.to_pixel(absolute, mm)
        physical = point_evidence(scan, masks, point.x, point.y, blended=True)
        state = "outside_time_marks" if extended and physical["state"] != "outside_scan" else physical["state"]
        ret["sources"][label] = {
            "pixel": point.serial(), "seconds": absolute, "eligible": state == "observed",
            "status": state, "linked_marks": physical["masks"],
        }
    return ret
