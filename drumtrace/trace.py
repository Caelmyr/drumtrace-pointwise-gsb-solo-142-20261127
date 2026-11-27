from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter1d

from .errors import require
from .grid import Grid, prepare
from .marks import evidence_crop
from .scale import PlateScale
from .values import Box, Point, integer, obj, optional_real, sequence, text

MAX_TRACE_COORDINATES = 450_000


@dataclass(frozen=True)
class Lane:
    name: str
    region: Box
    anchors: tuple[Point, ...]
    maximum_step: int
    weight: float
    confidence_floor: float

    @classmethod
    def read(cls, value: Any, width: int, height: int) -> Lane:
        value = obj(value, "描迹纸道")
        region = Box.read(value.get("region"), width, height, name="纸道框", minimum=3)
        require(region.area <= MAX_TRACE_COORDINATES, "请将纸道框裁在 45 万原像素以内")
        rows = sequence(value.get("anchors", []), "落笔", maximum=20)
        anchors = sorted((Point.read(row, "落笔") for row in rows), key=lambda item: item.x)
        columns = [int(point.x) for point in anchors]
        require(len(set(columns)) == len(columns), "同一原图列只能有一个落笔")
        require(all(region.contains(point.x, point.y) for point in anchors), "落笔应在这次纸道框内")
        return cls(text(value.get("name"), "纸道名", required=True, limit=64), region, tuple(anchors),
                   integer(value.get("maximum_step", 8), "相邻纸列最大像素跨度", 1, 32),
                   optional_real(value.get("weight"), "相邻跳笔惩罚", 0.04, 0, 1),
                   optional_real(value.get("confidence_floor"), "墨迹置信下限", 0.27, 0.02, 0.95))

    def serial(self) -> dict:
        return {"name": self.name, "region": self.region.serial(),
                "anchors": [point.serial() for point in self.anchors], "maximum_step": self.maximum_step,
                "weight": self.weight, "confidence_floor": self.confidence_floor}


def transition_rows(rows: int, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    moves = np.arange(-step, step + 1)
    indices = np.arange(rows)[:, None] + moves[None, :]
    permitted = (indices >= 0) & (indices < rows)
    return np.clip(indices, 0, rows - 1), permitted, moves


def _line(ink: np.ndarray, valid: np.ndarray, lane: Lane) -> tuple[np.ndarray, np.ndarray]:
    height, width = ink.shape
    indices, permitted, moves = transition_rows(height, lane.maximum_step)
    continuity = (np.abs(moves) ** 1.25) * lane.weight
    anchors = {int(point.x) - lane.region.left: point.y - lane.region.top for point in lane.anchors}
    row_grid = np.arange(height)
    values = -0.85 * ink + np.where(valid, 0, 0.43)
    centered = np.minimum(1, np.abs(row_grid - (height - 1) / 2) / max(1, height / 2))
    values += (0.004 * centered)[:, None]
    backs = np.zeros((width, height), dtype=np.int32)
    for x, y in anchors.items():
        distance = np.abs(row_grid - y)
        values[:, x] += np.where(distance <= 1.5, 0.2 * distance, 40 + distance * 2)
    previous = values[:, 0]
    for x in range(1, width):
        reach = previous[indices] + continuity[None, :]
        reach = np.where(permitted, reach, float("inf"))
        selected = reach.argmin(axis=1)
        previous = reach[row_grid, selected] + values[:, x]
        backs[x] = indices[row_grid, selected]
    path = np.zeros(width, dtype=np.int32)
    path[-1] = previous.argmin()
    for x in range(width - 1, 0, -1):
        path[x - 1] = backs[x, path[x]]
    return path, values


def _subpixel(path: np.ndarray, ink: np.ndarray, valid: np.ndarray) -> np.ndarray:
    columns = np.arange(ink.shape[1])
    middle = ink[path, columns]
    up = np.maximum(0, path - 1)
    down = np.minimum(ink.shape[0] - 1, path + 1)
    neighbors = (up != path) & (down != path) & valid[up, columns] & valid[down, columns] & valid[path, columns]
    a, b = ink[up, columns], ink[down, columns]
    denominator = a - 2 * middle + b
    ratio = np.zeros(path.shape)
    good = neighbors & (denominator < -0.035) & (middle >= a) & (middle >= b)
    ratio[good] = np.clip(0.5 * (a[good] - b[good]) / denominator[good], -0.5, 0.5)
    return path + ratio


def ink_confidence(path: np.ndarray, ink: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    columns = np.arange(path.size)
    center = ink[path, columns]
    height = ink.shape[0]
    alternatives = ink.copy()
    for delta in range(-3, 4):
        nearby = np.clip(path + delta, 0, height - 1)
        alternatives[nearby, columns] = 0
    other = alternatives.max(axis=0)
    local = maximum_filter1d(ink, size=3, axis=0, mode="nearest")[path, columns]
    score = 0.76 * center + 0.13 * local + 0.11 * np.clip(center - other, 0, 1)
    return np.where(valid[path, columns], score, 0), other


def gap_runs(samples: list[dict]) -> list[dict]:
    gaps = []
    active = []
    for index, sample in enumerate(samples):
        if not sample["reliable"]:
            active.append(index)
        elif active:
            gaps.append(_describe_gap(samples, active))
            active = []
    if active:
        gaps.append(_describe_gap(samples, active))
    return gaps


def _describe_gap(samples: list[dict], indices: list[int]) -> dict:
    first, last = samples[indices[0]], samples[indices[-1]]
    counts: dict[str, int] = {}
    for i in indices:
        status = samples[i]["state"]
        counts[status] = counts.get(status, 0) + 1
    return {
        "start": first["seconds"], "stop": last["seconds"], "samples": len(indices),
        "first_pixel": first["pixel"], "last_pixel": last["pixel"], "reasons": counts,
    }


def path_trace(image: Image.Image, lane: Lane, settings: Grid, scale: PlateScale, marks: list[dict]) -> dict:
    require(abs(scale.timing.x - scale.zero.x) >= abs(scale.timing.y - scale.zero.y),
            "纸道描迹只沿扫描横列推进；陡转纸带需重新转向上传")
    bounds = lane.region
    crop, support = evidence_crop(image, marks, bounds)
    view = prepare(crop, settings)
    valid = view.covered & support
    require(np.count_nonzero(valid) >= bounds.width, "这个纸道框缺少可描原件")
    ink = np.where(valid, view.ink, 0)
    path, _ = _line(ink, valid, lane)
    y = _subpixel(path, ink, valid) + bounds.top
    x = np.arange(bounds.left, bounds.right)
    confidence, competitors = ink_confidence(path, ink, valid)
    seconds, mm, extended = scale.physical_axes(x, y)
    order = np.argsort(seconds, kind="stable")
    samples = []
    for index in order:
        covered = bool(valid[path[index], index])
        calibrated = not bool(extended[index])
        strength = float(confidence[index])
        state = "observed"
        if not covered:
            state = "no_source"
        elif not calibrated:
            state = "outside_marks"
        elif strength < lane.confidence_floor:
            state = "weak_ink"
        samples.append({
            "pixel": {"x": int(x[index]), "y": round(float(y[index]), 5)},
            "seconds": round(float(seconds[index]), 7), "mm": round(float(mm[index]), 6),
            "confidence": round(strength, 5), "competitor": round(float(competitors[index]), 5),
            "covered": covered, "reliable": state == "observed", "state": state,
        })
    gaps = gap_runs(samples)
    observed = [item for item in samples if item["reliable"]]
    return {
        "lane": lane.serial(), "samples": samples, "gaps": gaps,
        "summary": {
            "columns": bounds.width, "readable": len(observed), "gaps": len(gaps),
            "readable_fraction": round(len(observed) / bounds.width, 6),
            "first": samples[0]["seconds"], "last": samples[-1]["seconds"],
            "peak_to_peak_mm": round(max(item["mm"] for item in observed) - min(item["mm"] for item in observed), 5)
            if observed else None,
        },
    }


def trace_overlay(image: Image.Image, trace: dict, cropped: bool = False) -> Image.Image:
    region = Box(**trace["lane"]["region"])
    base = image.crop(region.rect()) if cropped else image.copy()
    dx = region.left if cropped else 0
    dy = region.top if cropped else 0
    canvas = base.convert("RGBA")
    panel = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(panel)
    for a, b in zip(trace["samples"], trace["samples"][1:]):
        pa, pb = a["pixel"], b["pixel"]
        color = (44, 184, 183, 230) if a["reliable"] and b["reliable"] else (218, 119, 62, 175)
        draw.line((pa["x"] - dx, pa["y"] - dy, pb["x"] - dx, pb["y"] - dy), width=2, fill=color)
    for anchor in trace["lane"]["anchors"]:
        x, y = anchor["x"] - dx, anchor["y"] - dy
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(236, 183, 61, 255), width=2)
    return Image.alpha_composite(canvas, panel)
