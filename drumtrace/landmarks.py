from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from .cards import font
from .digitize import rgb_arrays
from .errors import ArchiveError, require
from .marks import uncovered_mask
from .values import Box, Point, choice, obj, optional_real, sequence, text

MODELS = ("similarity", "affine")


@dataclass(frozen=True)
class Tie:
    a: Point
    b: Point
    title: str

    @classmethod
    def read(cls, row: Any, a: tuple[int, int], b: tuple[int, int], number: int) -> Tie:
        data = obj(row, f"原纸同名点 {number}")
        return cls(Point.read(data.get("a"), "主图点").bounded(*a, "主图点"),
                   Point.read(data.get("b"), "复扫点").bounded(*b, "复扫点"),
                   text(data.get("title"), "刻痕名", limit=32) or f"T{number}")

    def serial(self) -> dict:
        return {"a": self.a.serial(), "b": self.b.serial(), "title": self.title}


@dataclass(frozen=True)
class LandmarkPlan:
    area: Box
    points: tuple[Tie, ...]
    model: str
    tolerance: float
    mix: float

    @classmethod
    def read(cls, body: Any, reference: tuple[int, int], alternate: tuple[int, int]) -> LandmarkPlan:
        value = obj(body, "刻痕套准")
        zone = Box.read(value.get("area"), *reference, name="主图框", minimum=12)
        require(zone.area <= 950_000, "刻痕套准窗口最多 95 万原像素")
        model = choice(value.get("model", "similarity"), "扫描变形模式", MODELS)
        minimum = 2 if model == "similarity" else 3
        metadata = sequence(value.get("points"), "同名刻痕", minimum=minimum, maximum=12)
        ties = tuple(Tie.read(row, reference, alternate, i+1) for i, row in enumerate(metadata))
        for side in ("a", "b"):
            positions = [(getattr(pair, side).x, getattr(pair, side).y) for pair in ties]
            require(len(set(positions)) == len(ties), "同一侧的原图点不可重复", side=side)
        return cls(zone, ties, model, optional_real(value.get("tolerance"), "刻痕允许像素差", 2, 0.05, 50),
                   optional_real(value.get("mix"), "第二原扫混合比例", 0.45, 0.05, 0.95))

    def serial(self) -> dict:
        return {"area": self.area.serial(), "points": [point.serial() for point in self.points],
                "model": self.model, "tolerance": self.tolerance, "mix": self.mix}


def _tie_arrays(ties: tuple[Tie, ...]) -> tuple[np.ndarray, np.ndarray]:
    first, second = [], []
    for pair in ties:
        first.append([pair.a.x, pair.a.y])
        second.append([pair.b.x, pair.b.y])
    return np.asarray(first), np.asarray(second)


def _design(x: np.ndarray, form: str) -> np.ndarray:
    if form == "affine":
        return np.hstack([x, np.ones((len(x), 1))])
    result = np.zeros((2 * len(x), 4))
    word_x, word_y = x.T
    result[::2, 0] = word_x
    result[::2, 1] = -word_y
    result[1::2, 0] = word_y
    result[1::2, 1] = word_x
    result[::2, 2] = 1
    result[1::2, 3] = 1
    return result


def solve(a: np.ndarray, b: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray] | None:
    # Center both point sets to keep millimeter-size discrepancies stable on long scans.
    shift_a = np.mean(a, axis=0)
    shift_b = np.mean(b, axis=0)
    use_a, use_b = a - shift_a, b - shift_b
    design = _design(use_a, mode)
    goal = use_b if mode == "affine" else use_b.flatten()
    params, _, rank, _ = np.linalg.lstsq(design, goal, rcond=None)
    if rank != design.shape[1]:
        return None
    if mode == "affine":
        matrix, offset = params[:2].T, params[2]
    else:
        p, q, u, v = params
        matrix = np.array([[p, -q], [q, p]])
        offset = np.array([u, v])
    offset = offset + shift_b - matrix @ shift_a
    if abs(np.linalg.det(matrix)) < 1e-4 or np.linalg.cond(matrix) > 30:
        return None
    return matrix, offset


def support_mask(image: Image.Image, annotations: list[dict]) -> np.ndarray:
    return ~uncovered_mask(image, annotations)


def _available(point: Point, mask: np.ndarray) -> bool:
    x, y = point.x, point.y
    x0, y0 = int(x), int(y)
    x1, y1 = min(mask.shape[1] - 1, int(np.ceil(x))), min(mask.shape[0] - 1, int(np.ceil(y)))
    return bool(mask[y0:y1 + 1, x0:x1 + 1].all())


def residuals(a: np.ndarray, b: np.ndarray, matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a @ matrix.T + offset - b, axis=1)


def _best_ties(a: np.ndarray, b: np.ndarray, plan: LandmarkPlan, eligible: np.ndarray):
    minimum = 3 if plan.model == "affine" else 2
    use = np.flatnonzero(eligible)
    best = None
    rank = None
    for choice_ in combinations(use, minimum):
        choice_ = np.asarray(choice_)
        fit = solve(a[choice_], b[choice_], plan.model)
        if fit is None:
            continue
        d = residuals(a, b, *fit)
        credible = eligible & (d <= plan.tolerance)
        value = (int(credible.sum()), -float(np.dot(d[credible], d[credible])))
        if rank is None or value > rank:
            rank, best = value, credible
    if best is None:
        raise ArchiveError("刻痕不能形成独立变换，直线模型至少需要两个可用点", code="landmarks_insufficient")
    best_fit = solve(a[best], b[best], plan.model)
    require(best_fit is not None, "一致的刻痕退化为一条线，不能套准")
    accurate = residuals(a, b, *best_fit)
    renewed = eligible & (accurate <= plan.tolerance)
    require(int(renewed.sum()) >= minimum, "合格刻痕没有达到这类套准所需数量")
    return best_fit, accurate, renewed


def _register(
    zone: Box, one: Image.Image, two: Image.Image, visible_a: np.ndarray, visible_b: np.ndarray,
    matrix: np.ndarray, offset: np.ndarray, mix: float,
) -> tuple[Image.Image, Image.Image, dict]:
    native = np.mgrid[zone.top:zone.bottom, zone.left:zone.right]
    mapped = matrix @ np.stack([native[1].ravel(), native[0].ravel()]) + offset[:, None]
    source = np.stack([mapped[1], mapped[0]]).reshape(2, zone.height, zone.width)
    a, _ = rgb_arrays(one.crop(zone.rect()))
    b, _ = rgb_arrays(two)
    actual_a = visible_a[zone.top:zone.bottom, zone.left:zone.right]
    actual_b = map_coordinates(visible_b.astype(np.float32), source, order=1, prefilter=False, cval=0) > 0.9999
    projected = np.stack([map_coordinates(b[:, :, k], source, order=1, prefilter=False, cval=0)
                          for k in range(3)], axis=-1)
    both = actual_a & actual_b
    combined = np.full(a.shape, (211, 204, 182), dtype=np.uint8)
    combined[actual_a] = a[actual_a]
    combined[actual_b] = projected[actual_b]
    combined[both] = np.rint(a[both] * (1 - mix) + projected[both] * mix).astype(np.uint8)
    out_a = Image.fromarray(combined)
    difference = np.abs(a.astype(np.float32) - projected).mean(axis=-1) / 255
    rgb = np.empty(a.shape, dtype=np.uint8)
    rgb[:, :] = (228, 219, 198)
    normalized = np.clip(difference * 1.8, 0, 0.95)
    rgb[both] = np.stack([212-66*normalized, 230-164*normalized, 208-87*normalized], axis=-1)[both].astype(np.uint8)
    rgb[actual_a & ~actual_b] = (185, 138, 110)
    rgb[actual_b & ~actual_a] = (92, 146, 131)
    return out_a, Image.fromarray(rgb), {
        "paired": int(both.sum()), "only_a": int((actual_a & ~actual_b).sum()),
        "only_b": int((actual_b & ~actual_a).sum()), "unobserved": int((~(actual_a | actual_b)).sum()),
        "mean_absolute_difference": round(float(difference[both].mean()), 6) if both.any() else None,
    }


def report(
    plan: LandmarkPlan, first: Image.Image, other: Image.Image,
    annotations_a: list[dict], annotations_b: list[dict],
) -> tuple[dict, Image.Image, Image.Image]:
    a, b = _tie_arrays(plan.points)
    covered_a, covered_b = support_mask(first, annotations_a), support_mask(other, annotations_b)
    visible_a = np.asarray([_available(tie.a, covered_a) for tie in plan.points])
    visible_b = np.asarray([_available(tie.b, covered_b) for tie in plan.points])
    mask = visible_a & visible_b
    (basis, offset), quality, accepted = _best_ties(a, b, plan, mask)
    calibrated, diff, counts = _register(plan.area, first, other, covered_a, covered_b, basis, offset, plan.mix)
    locations = []
    draw = ImageDraw.Draw(calibrated)
    for i, pair in enumerate(plan.points):
        point = pair.a
        predicted = basis @ a[i] + offset
        grade = "agreed" if accepted[i] else "excluded" if not mask[i] else "outlying"
        items = [float(v) for v in predicted]
        locations.append({
            **pair.serial(), "predicted_b": {"x": items[0], "y": items[1]},
            "observed_a": bool(visible_a[i]), "observed_b": bool(visible_b[i]),
            "error": float(quality[i]), "status": grade,
        })
        if not plan.area.contains(point.x, point.y):
            continue
        x = point.x - plan.area.left
        y = point.y - plan.area.top
        color = "#2e6c57" if accepted[i] else "#ab5545"
        draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
        draw.text((x+6, y-8), pair.title, font=font(12), fill=color)
    return {
        "settings": plan.serial(), "matrix": basis.tolist(), "offset": offset.tolist(), "points": locations,
        "summary": {**counts, "accepted": int(accepted.sum()), "outlying": int((mask & ~accepted).sum()),
                    "max_agreed_residual": float(quality[accepted].max())},
    }, calibrated, diff


def probe(plan: LandmarkPlan, result: dict, point: Point, second: Image.Image, notes: list[dict]) -> dict:
    require(plan.area.contains(point.x, point.y), "该点在已套准图窗外")
    xy = np.asarray(result["matrix"]) @ np.asarray([point.x, point.y]) + result["offset"]
    mapped = Point(float(xy[0]), float(xy[1]))
    outside = not (0 <= mapped.x < second.width and 0 <= mapped.y < second.height)
    observed = not outside and _available(mapped, support_mask(second, notes))
    return {
        "source_a": point.serial(), "source_b": mapped.serial(), "observed_b": observed,
        "status": "outside_frame" if outside else "observed" if observed else "paper_gap",
    }
