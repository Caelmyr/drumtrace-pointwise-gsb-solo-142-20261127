from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees, hypot
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.stats import theilslopes

from .digitize import luminance, raster_artifact, rgb_arrays
from .errors import require
from .marks import uncovered_mask
from .values import Box, Point, integer, obj, optional_real


@dataclass(frozen=True)
class Border:
    area: Box
    margin: int
    contrast: float
    search_ratio: float

    @classmethod
    def read(cls, value: Any, width: int, height: int) -> Border:
        row = obj(value, "纸边取景")
        scope = Box.read(row.get("area"), width, height, name="纸边扫描窗", minimum=30)
        require(scope.area <= 3_200_000, "纸边扫描窗最多 320 万原像素")
        return cls(scope, integer(row.get("margin", 4), "留白", 0, 45),
                   optional_real(row.get("contrast"), "最低边差", 0.13, 0.025, 0.75),
                   optional_real(row.get("search_ratio"), "向内找边", 0.28, 0.10, 0.45))

    def serial(self) -> dict:
        return {"area": self.area.serial(), "margin": self.margin, "contrast": self.contrast,
                "search_ratio": self.search_ratio}


def _traces(gray: np.ndarray, valid: np.ndarray, threshold: float, ratio: float,
            backward: bool = False) -> list[tuple[float, float, float]]:
    if backward:
        gray = gray[:, ::-1]
        valid = valid[:, ::-1]
    limit = max(6, round(gray.shape[1] * ratio))
    sample_rows = np.linspace(0.11 * (gray.shape[0] - 1), 0.89 * (gray.shape[0] - 1),
                              min(gray.shape[0], 42), dtype=int)
    votes = []
    for row in sample_rows:
        values = gray[row, :limit]
        available = valid[row, :limit]
        if available.mean() < 0.7:
            continue
        filtered = gaussian_filter1d(values, sigma=1.15, mode="nearest")
        # Use a combined near/far step to distinguish persistent edges from narrow grid strokes.
        index = np.arange(3, limit - 3)
        upper = (filtered[index + 1] + filtered[index + 2] + filtered[index + 3]) / 3
        lower = (filtered[index - 1] + filtered[index - 2] + filtered[index - 3]) / 3
        score = np.abs(upper - lower)
        is_covered = available[index - 2] & available[index] & available[index + 2]
        eligible = np.flatnonzero((score > threshold) & is_covered)
        if not eligible.size:
            continue
        good = eligible[np.argmax(score[eligible])]
        position = float(index[good])
        if backward:
            position = gray.shape[1] - 1 - position
        votes.append((float(row), position, float(score[good])))
    return votes


def _fit(votes: list[tuple], length: int) -> dict:
    if len(votes) < 7:
        return {"state": "unresolved", "hits": len(votes), "model": None, "points": votes}
    data = np.array(votes)
    initial = theilslopes(data[:, 1], data[:, 0])
    error = np.abs(data[:, 1] - initial.intercept - initial.slope * data[:, 0])
    cutoff = max(2.2, min(7.0, np.quantile(error, 0.55) * 2.5))
    agreed = error <= cutoff
    if int(agreed.sum()) < 7 or agreed.mean() < 0.5:
        return {"state": "uncertain", "hits": len(votes), "model": None, "points": votes}
    a, b = np.polyfit(data[agreed, 0], data[agreed, 1], 1, w=data[agreed, 2])
    low, high = np.quantile(data[agreed, 0], [0.08, 0.92])
    if high - low < length * 0.35:
        return {"state": "short_run", "hits": len(votes), "model": None, "points": votes}
    return {"state": "observed", "hits": len(votes), "accepted_points": int(agreed.sum()),
            "model": {"slope": float(a), "intercept": float(b), "observed_from": float(low),
                      "observed_to": float(high)}, "points": votes}


def _cut(a: dict, b: dict) -> Point:
    # Vertical model x=a0+a1*y; horizontal model y=b0+b1*x.
    discriminant = 1 - a["slope"] * b["slope"]
    require(abs(discriminant) > 0.2, "取景线几乎平行，不能给四角")
    x = (a["intercept"] + a["slope"] * b["intercept"]) / discriminant
    return Point(x, b["intercept"] + b["slope"] * x)


def _deliver(crop: Image.Image, support: np.ndarray, corners: list[Point], margin: int) -> tuple[Image.Image, dict]:
    top_l, top_r, bot_l, bot_r = corners
    w = max(hypot(top_l.x - top_r.x, top_l.y - top_r.y), hypot(bot_l.x - bot_r.x, bot_l.y - bot_r.y))
    h = max(hypot(top_l.x - bot_l.x, top_l.y - bot_l.y), hypot(top_r.x - bot_r.x, top_r.y - bot_r.y))
    width, height = round(w) + 2 * margin + 1, round(h) + 2 * margin + 1
    require(width > 8 and height > 8 and width * height <= 3_600_000, "纸边四角无法输出为可用大小")
    ux = (np.linspace(0, width - 1, width) - margin) / max(1, width - 1 - 2 * margin)
    vy = (np.linspace(0, height - 1, height) - margin) / max(1, height - 1 - 2 * margin)
    positions = []
    for coord in ("x", "y"):
        left = getattr(top_l, coord) + vy * (getattr(bot_l, coord) - getattr(top_l, coord))
        right = getattr(top_r, coord) + vy * (getattr(bot_r, coord) - getattr(top_r, coord))
        positions.append(left[:, None] * (1 - ux[None, :]) + right[:, None] * ux[None, :])
    x, y = positions
    fit = np.stack([y, x])
    coverage = map_coordinates(support.astype(np.float32), fit, order=1, prefilter=False, cval=0) >= 0.9999
    raw, _ = rgb_arrays(crop)
    colors = np.stack([map_coordinates(raw[:, :, ch], fit, order=1, prefilter=False, cval=0)
                       for ch in range(3)], axis=2)
    return raster_artifact(crop, colors, coverage), {"width": width, "height": height,
                                                    "observed_fraction": round(float(coverage.mean()), 6)}


def estimate(image: Image.Image, marks: list[dict], config: Border) -> tuple[dict, Image.Image, Image.Image | None]:
    scope = config.area
    crop = image.crop(scope.rect())
    rgb, valid = rgb_arrays(crop)
    missing = uncovered_mask(image, marks)[scope.top:scope.bottom, scope.left:scope.right]
    usable = valid & ~missing
    gray = luminance(rgb)
    source = [("left", gray, usable, False), ("right", gray, usable, True),
              ("top", gray.T, usable.T, False), ("bottom", gray.T, usable.T, True)]
    edges = {}
    base = crop.convert("RGBA")
    overlay = Image.new("RGBA", base.size)
    brush = ImageDraw.Draw(overlay)
    for name, pixels, support, backward in source:
        got = _fit(_traces(pixels, support, config.contrast, config.search_ratio, backward), pixels.shape[0])
        edges[name] = got
        fit = got["model"]
        if fit is None:
            continue
        u = (fit["observed_from"], fit["observed_to"])
        v = (fit["slope"] * u[0] + fit["intercept"], fit["slope"] * u[1] + fit["intercept"])
        line = (v[0], u[0], v[1], u[1]) if name in ("left", "right") else (u[0], v[0], u[1], v[1])
        brush.line(line, fill=(34, 130, 108, 230), width=2)
    models = {label: item["model"] for label, item in edges.items()}
    good = sum(fit is not None for fit in models.values())
    output = None
    corners = []
    detail = {}
    if good == 4:
        local = [_cut(models[side], models[height])
                 for height in ("top", "bottom") for side in ("left", "right")]
        inside = all(-0.1 * crop.width <= p.x <= 1.1 * crop.width and -0.1 * crop.height <= p.y <= 1.1 * crop.height
                     for p in local)
        ordered = min(local[1].x-local[0].x, local[3].x-local[2].x,
                      local[2].y-local[0].y, local[3].y-local[1].y) > 8
        if ordered and inside:
            output, detail = _deliver(crop, usable, local, config.margin)
            corners = [Point(pr.x+scope.left, pr.y+scope.top).serial() for pr in local]
            for point in local:
                brush.ellipse((point.x-4, point.y-4, point.x+4, point.y+4), fill=(176, 92, 52, 220))
    report = {
        "settings": config.serial(), "edges": edges, "original_corners": corners,
        "summary": {"observed_edges": good, "output_ready": output is not None,
                    "rotation_deg": round(degrees(atan(models["top"]["slope"])), 5) if models["top"] else None, **detail},
    }
    return report, Image.alpha_composite(base, overlay), output
