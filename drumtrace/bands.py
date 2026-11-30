from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from .compare import Plane, physical_grid
from .digitize import raster_artifact, rgb_arrays
from .errors import require
from .grid import Grid, prepare
from .marks import uncovered_mask
from .scale import PlateScale
from .values import Box, Interval, integer, obj, optional_real, truth


@dataclass(frozen=True)
class Bands:
    area: Box
    spacing: int
    spread: int
    floor: float
    keep_outer: bool

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Bands:
        value = obj(body, "鼓纸纸道导览")
        area = Box.read(value.get("area"), width, height, minimum=12)
        require(area.area <= 1_200_000, "纸道导览最多检查 120 万原像素")
        return cls(
            area, integer(value.get("spacing", 24), "最少道间隔", 4, 500),
            integer(value.get("spread", 13), "参考道的半高", 2, 250),
            optional_real(value.get("floor"), "最小强度", 0.06, 0.004, 0.8),
            truth(value.get("keep_outer"), "纳入首尾亮线", False),
        )

    def serial(self) -> dict:
        return {"area": self.area.serial(), "spacing": self.spacing, "spread": self.spread,
                "floor": self.floor, "keep_outer": self.keep_outer}


def _band_density(ink: np.ndarray, valid: np.ndarray, spacing: int) -> tuple[np.ndarray, np.ndarray]:
    counts = valid.sum(axis=1)
    coverage = counts / valid.shape[1]
    row_vote = np.clip(ink - 0.2, 0, 1).sum(axis=1) / np.maximum(1, counts)
    values = np.where(coverage >= 0.45, row_vote, 0)
    small = gaussian_filter1d(values, sigma=max(1, min(6, spacing / 7)))
    backdrop = gaussian_filter1d(values, sigma=max(5, spacing / 2))
    return np.clip(small - backdrop * 0.65, 0, None), coverage


def band_report(image: Image.Image, settings: Bands, grid: Grid,
                annotations: list[dict]) -> tuple[dict, Image.Image]:
    area = settings.area
    crop = image.crop(area.rect())
    ink = prepare(crop, grid)
    unavailable = uncovered_mask(image, annotations)[area.top:area.bottom, area.left:area.right]
    density, coverage = _band_density(ink.ink, ink.covered & ~unavailable, settings.spacing)
    work = np.pad(density, 1) if settings.keep_outer else density
    peaks, info = find_peaks(work, distance=settings.spacing, prominence=settings.floor)
    if settings.keep_outer:
        peaks -= 1
    chosen = []
    for i, y in enumerate(peaks):
        top, bottom = max(0, y - settings.spread), min(area.height, y + settings.spread + 1)
        usable = coverage[top:bottom].mean()
        if coverage[y] < 0.45:
            continue
        span = Box(area.left, area.top + int(top), area.right, area.top + int(bottom))
        chosen.append({
            "region": span.serial(), "center_y": int(area.top + y),
            "prominence": round(float(info["prominences"][i]), 6),
            "observed_fraction": round(float(usable), 6),
        })
    overlay = crop.convert("RGBA")
    layer = Image.new("RGBA", overlay.size)
    draw = ImageDraw.Draw(layer)
    for row in chosen:
        span = Box(**row["region"])
        rect = (0, span.top - area.top, area.width - 1, span.bottom - area.top - 1)
        draw.rectangle(rect, fill=(29, 118, 103, 68), outline=(29, 145, 120, 228), width=2)
        y = row["center_y"] - area.top
        draw.line((0, y, area.width - 1, y), fill=(181, 114, 50, 180), width=1)
    return {
        "settings": settings.serial(), "bands": chosen,
        "summary": {"bands": len(chosen), "analyzed_rows": area.height,
                    "uncertain_rows": int((coverage < 0.45).sum())},
    }, Image.alpha_composite(overlay, layer)


CLAMP_WINDOWS = 3


@dataclass(frozen=True)
class ClampFixture:
    gap_min: int
    gap_max: int
    half: int

    @classmethod
    def read(cls, body: Any) -> ClampFixture:
        value = obj(body, "夹具")
        half = integer(value.get("half", 12), "窗半高", 2, 60)
        gap_min = integer(value.get("gap_min", 70), "行距下限", 2 * half + 1, 2000)
        gap_max = integer(value.get("gap_max", 85), "行距上限", gap_min, min(2000, gap_min + 160))
        return cls(gap_min, gap_max, half)

    def serial(self) -> dict:
        return {"windows": CLAMP_WINDOWS, "gap_min": self.gap_min, "gap_max": self.gap_max, "half": self.half}


@dataclass(frozen=True)
class ClampPlacement:
    fixture: ClampFixture
    top_center: int
    gap: int

    @classmethod
    def read(cls, body: Any) -> ClampPlacement:
        value = obj(body, "夹单")
        fixture = ClampFixture.read(value)
        gap = integer(value.get("gap"), "共同窗距", fixture.gap_min, fixture.gap_max)
        top_center = integer(value.get("top_center"), "上窗心", 0, 12000)
        return cls(fixture, top_center, gap)

    def centers(self) -> list[int]:
        return [self.top_center + index * self.gap for index in range(CLAMP_WINDOWS)]


def _window_lanes(sorted_lanes: list[dict], rows: list[int], center: int, half: int) -> list[dict]:
    low = bisect_left(rows, center - half)
    high = bisect_right(rows, center + half)
    return sorted_lanes[low:high]


def _clamp_lane(lane: dict) -> dict:
    return {"center_y": lane["center_y"], "prominence": lane["prominence"]}


def clamp_ticket(lanes: list[dict], area: Box, placement: ClampPlacement) -> dict:
    centers = placement.centers()
    half = placement.fixture.half
    require(centers[0] - half >= area.top and centers[-1] + half <= area.bottom - 1,
            "三窗要完整落在所查范围里")
    ordered = sorted(lanes, key=lambda lane: lane["center_y"])
    rows = [lane["center_y"] for lane in ordered]
    picked, offsets = [], []
    for index, center in enumerate(centers):
        inside = _window_lanes(ordered, rows, center, half)
        require(len(inside) == 1,
                f"第{index + 1}窗读到 {len(inside)} 道，这个位置没法同时对上三道",
                window=index + 1, found=len(inside))
        picked.append(inside[0])
        offsets.append(inside[0]["center_y"] - center)
    require(len({lane["center_y"] for lane in picked}) == CLAMP_WINDOWS, "三窗要各对一条不同的实迹")
    return {
        "windows": CLAMP_WINDOWS, "half": half, "gap": placement.gap, "top_center": placement.top_center,
        "gap_min": placement.fixture.gap_min, "gap_max": placement.fixture.gap_max,
        "centers": centers, "lanes": [_clamp_lane(lane) for lane in picked], "offsets": offsets,
        "min_prominence": min(lane["prominence"] for lane in picked),
        "max_eccentricity": max(abs(offset) for offset in offsets),
    }


def clamp_options(lanes: list[dict], area: Box, fixture: ClampFixture) -> list[dict]:
    ordered = sorted(lanes, key=lambda lane: lane["center_y"])
    rows = [lane["center_y"] for lane in ordered]
    half = fixture.half
    best: dict[tuple, tuple] = {}
    for gap in range(fixture.gap_min, fixture.gap_max + 1):
        low = area.top + half
        high = area.bottom - 1 - half - (CLAMP_WINDOWS - 1) * gap
        for top_center in range(low, high + 1):
            centers = [top_center + index * gap for index in range(CLAMP_WINDOWS)]
            picked = []
            for center in centers:
                inside = _window_lanes(ordered, rows, center, half)
                if len(inside) != 1:
                    break
                picked.append(inside[0])
            else:
                key = tuple(lane["center_y"] for lane in picked)
                if len(set(key)) < CLAMP_WINDOWS:
                    continue
                offsets = [lane["center_y"] - center for lane, center in zip(picked, centers)]
                option = {
                    "top_center": top_center, "gap": gap, "centers": centers,
                    "lanes": [_clamp_lane(lane) for lane in picked], "offsets": offsets,
                    "min_prominence": min(lane["prominence"] for lane in picked),
                    "max_eccentricity": max(abs(offset) for offset in offsets),
                }
                order = (option["max_eccentricity"], sum(abs(offset) for offset in offsets), gap, top_center)
                if key not in best or order < best[key][0]:
                    best[key] = (order, option)
    contenders = [option for _, option in best.values()]
    front = []
    for option in contenders:
        dominated = any(
            other["min_prominence"] >= option["min_prominence"]
            and other["max_eccentricity"] <= option["max_eccentricity"]
            and (other["min_prominence"] > option["min_prominence"]
                 or other["max_eccentricity"] < option["max_eccentricity"])
            for other in contenders
        )
        if not dominated:
            front.append(option)
    front.sort(key=lambda option: (-option["min_prominence"], option["max_eccentricity"],
                                   option["gap"], option["top_center"]))
    return front


def clamp_recheck(lanes: list[dict], ticket: dict) -> dict:
    ordered = sorted(lanes, key=lambda lane: lane["center_y"])
    rows = [lane["center_y"] for lane in ordered]
    half = ticket["half"]
    signed = ticket["max_eccentricity"]
    windows, problems, offsets = [], [], []
    for index, center in enumerate(ticket["centers"]):
        inside = _window_lanes(ordered, rows, center, half)
        count = len(inside)
        status = "ok"
        if count == 0:
            status = "missing"
            problems.append(f"第{index + 1}窗缺道（读到 0 道）")
        elif count > 1:
            status = "multiple"
            problems.append(f"第{index + 1}窗多道（读到 {count} 道）")
        offset = inside[0]["center_y"] - center if count == 1 else None
        if offset is not None:
            offsets.append((index, offset))
        windows.append({
            "index": index + 1, "center": center, "top": center - half, "bottom": center + half,
            "lanes": [_clamp_lane(lane) for lane in inside], "count": count,
            "offset": offset, "status": status,
        })
    single = len(offsets) == CLAMP_WINDOWS
    actual = max(abs(offset) for _, offset in offsets) if single else None
    if single:
        for index, offset in offsets:
            if abs(offset) > signed:
                problems.append(f"第{index + 1}窗实际偏心 {abs(offset)} 行，超过单签 {signed}")
    return {
        "windows": windows, "signed_eccentricity": signed, "max_eccentricity": actual,
        "exceeded": actual is not None and actual > signed,
        "problems": problems, "eligible": not problems,
    }


def clamp_overlay(overlay: Image.Image, area: Box, ticket: dict) -> Image.Image:
    layer = Image.new("RGBA", overlay.size)
    draw = ImageDraw.Draw(layer)
    half = ticket["half"]
    for center in ticket["centers"]:
        top = center - half - area.top
        bottom = center + half - area.top
        draw.rectangle((0, top, area.width - 1, bottom), outline=(176, 84, 24, 235), width=2)
        draw.line((0, center - area.top, area.width - 1, center - area.top), fill=(176, 84, 24, 190), width=1)
    return Image.alpha_composite(overlay, layer)


@dataclass(frozen=True)
class Rectify:
    time: Interval
    amplitude: Interval
    pixels_per_second: float
    pixels_per_mm: float

    @classmethod
    def read(cls, body: Any) -> Rectify:
        value = obj(body, "校正纸道")
        seconds = Interval.read(value.get("time"), "校正走时")
        mm = Interval.read(value.get("amplitude"), "校正振幅")
        result = cls(
            seconds, mm,
            optional_real(value.get("pixels_per_second"), "每秒输出像素", 16, 0.25, 3000),
            optional_real(value.get("pixels_per_mm"), "每毫米输出像素", 20, 0.25, 1000),
        )
        w, h = result.shape()
        require(w <= 3600 and h <= 2200 and w * h <= 2_100_000,
                "校正图需在 3600×2200 和 210 万像素内", width=w, height=h)
        return result

    def shape(self) -> tuple[int, int]:
        return max(2, ceil(self.time.length * self.pixels_per_second)), max(2, ceil(self.amplitude.length * self.pixels_per_mm))

    def serial(self) -> dict:
        return {"time": self.time.serial(), "amplitude": self.amplitude.serial(),
                "pixels_per_second": self.pixels_per_second, "pixels_per_mm": self.pixels_per_mm}


def rectify(scan: Image.Image, config: Rectify, scale: PlateScale,
            annotations: list[dict]) -> tuple[dict, Image.Image]:
    width, height = config.shape()
    seconds = np.linspace(config.time.start, config.time.stop, width)
    amplitude = np.linspace(config.amplitude.stop, config.amplitude.start, height)
    x, y, in_cal = physical_grid(scale, seconds, amplitude)
    source, covered = rgb_arrays(scan)
    eligible = covered & ~uncovered_mask(scan, annotations)
    source_coordinates = np.stack([y, x])
    observed = map_coordinates(eligible.astype(np.float32), source_coordinates,
                              order=1, prefilter=False, mode="constant", cval=0) >= 0.9999
    observed &= in_cal[None, :]
    resampled = np.stack([map_coordinates(source[:, :, ch], source_coordinates, order=1, prefilter=False,
                                          mode="constant", cval=0) for ch in range(3)], axis=-1)
    picture = raster_artifact(scan, resampled, observed)
    probe = []
    for value in (0, width // 2, width - 1):
        for row in (0, height - 1):
            probe.append({
                "output": {"x": value, "y": row}, "original": {"x": float(x[row, value]), "y": float(y[row, value])},
                "seconds": float(seconds[value]), "mm": float(amplitude[row]), "observed": bool(observed[row, value]),
            })
    return {
        "settings": config.serial(), "probes": probe,
        "summary": {
            "observed_fraction": round(float(observed.mean()), 7), "image_width": width, "image_height": height,
            "actual_seconds_per_column": config.time.length / (width - 1),
            "actual_mm_per_row": config.amplitude.length / (height - 1), "unusable_columns": int((~observed.any(axis=0)).sum()),
        },
    }, picture
