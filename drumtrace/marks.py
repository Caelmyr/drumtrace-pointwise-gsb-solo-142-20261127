from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .digitize import rgb_arrays
from .errors import require
from .values import Box, choice, obj, sequence, text

MASK_KINDS = ("missing", "fold", "note", "tear", "checked")
EXCLUDED = {"missing", "fold", "tear"}
COLORS = {"missing": "#b85049", "fold": "#9766bf", "note": "#3d8d90", "tear": "#d7894a", "checked": "#5b9873"}


def read_mark(body: Any, width: int, height: int) -> dict:
    value = obj(body, "纸况标记")
    return {
        "kind": choice(value.get("kind"), "纸况分类", MASK_KINDS),
        "title": text(value.get("title"), "标记名", required=True, limit=64),
        "region": Box.read(value.get("region"), width, height, name="纸况框", minimum=2).serial(),
        "notes": text(value.get("notes"), "标记说明", limit=800),
    }


def uncovered_mask(image: Image.Image, marks: list[dict]) -> np.ndarray:
    _, coverage = rgb_arrays(image)
    result = ~coverage
    for mark in marks:
        if mark["kind"] in EXCLUDED:
            region = Box(**mark["region"])
            result[region.top:region.bottom, region.left:region.right] = True
    return result


def mark_summary(marks: list[dict], image: Image.Image) -> dict:
    blocked = uncovered_mask(image, marks)
    count_by_kind = Counter(mark["kind"] for mark in marks)
    boxes_by_kind: dict[str, int] = {}
    for kind in MASK_KINDS:
        if not count_by_kind[kind]:
            continue
        coverage = np.zeros(blocked.shape, dtype=bool)
        for mark in marks:
            if mark["kind"] != kind:
                continue
            box = Box(**mark["region"])
            coverage[box.top:box.bottom, box.left:box.right] = True
        boxes_by_kind[kind] = int(coverage.sum())
    return {
        "annotated": len(marks), "count_by_kind": dict(count_by_kind), "pixels_by_kind": boxes_by_kind,
        "uncovered_pixels": int(blocked.sum()), "usable_fraction": round(1 - float(blocked.mean()), 6),
    }


def draw_marks(image: Image.Image, marks: list[dict]) -> Image.Image:
    body = image.convert("RGBA")
    overlay = Image.new("RGBA", body.size)
    brush = ImageDraw.Draw(overlay)
    for mark in marks:
        box = Box(**mark["region"])
        color = tuple(int(COLORS[mark["kind"]][i:i + 2], 16) for i in (1, 3, 5))
        outline = (*color, 255)
        fill = (*color, 50 if mark["kind"] in EXCLUDED else 24)
        brush.rectangle(box.rect(), fill=fill, outline=outline, width=max(1, width_hint(image)))
    return Image.alpha_composite(body, overlay)


def width_hint(image: Image.Image) -> int:
    return max(1, min(6, int(round(min(image.size) / 212))))


def failures_in_region(region: Box, marks: list[dict], missing: np.ndarray) -> dict:
    affected = []
    pixel_count = int(missing[region.top:region.bottom, region.left:region.right].sum())
    for mark in marks:
        box = Box(**mark["region"])
        left, top = max(box.left, region.left), max(box.top, region.top)
        right, bottom = min(box.right, region.right), min(box.bottom, region.bottom)
        if right > left and bottom > top:
            affected.append({"id": mark["id"], "title": mark["title"], "kind": mark["kind"],
                             "overlap_pixels": (right - left) * (bottom - top)})
    return {"area": region.area, "unavailable": pixel_count, "fraction": round(pixel_count / region.area, 6),
            "overlaps": affected}


def read_regions(body, width: int, height: int, high: int = 12) -> list[Box]:
    rows = sequence(body, "纸片框", maximum=high, minimum=1)
    return [Box.read(row, width, height, name=f"纸片 {i+1}", minimum=4) for i, row in enumerate(rows)]


def evidence_crop(image: Image.Image, notes: list[dict], region: Box) -> tuple[Image.Image, np.ndarray]:
    crop = image.crop(region.rect())
    _, valid = rgb_arrays(crop)
    usable = valid.copy()
    for mark in notes:
        if mark["kind"] not in EXCLUDED:
            continue
        clipped = intersect_regions(Box(**mark["region"]), region)
        if clipped is None:
            continue
        local_x = slice(clipped.left - region.left, clipped.right - region.left)
        local_y = slice(clipped.top - region.top, clipped.bottom - region.top)
        usable[local_y, local_x] = False
    return crop, usable


def intersect_regions(a: Box, b: Box) -> Box | None:
    left, top = max(a.left, b.left), max(a.top, b.top)
    right, bottom = min(a.right, b.right), min(a.bottom, b.bottom)
    return Box(left, top, right, bottom) if right > left and bottom > top else None


def point_evidence(image: Image.Image, notes: list[dict], x: float, y: float,
                   blended: bool = False) -> dict:
    import math
    if not (0 <= x < image.width and 0 <= y < image.height):
        return {"observed": False, "state": "outside_scan", "masks": []}
    left, top = int(x), int(y)
    right = math.ceil(x) + 1 if blended else left + 1
    bottom = math.ceil(y) + 1 if blended else top + 1
    if right > image.width or bottom > image.height:
        return {"observed": False, "state": "outside_scan", "masks": []}
    region = Box(left, top, right, bottom)
    blockers = [mark["id"] for mark in notes if mark["kind"] in EXCLUDED
                and intersect_regions(Box(**mark["region"]), region)]
    _, covered = rgb_arrays(image.crop(region.rect()))
    if blockers:
        return {"observed": False, "state": "masked", "masks": blockers}
    if not covered.all():
        return {"observed": False, "state": "transparent", "masks": []}
    return {"observed": True, "state": "observed", "masks": []}


def annotation_crop(image: Image.Image, notes: list[dict], id: str) -> tuple[Image.Image, dict]:
    from .errors import Missing
    found = next((row for row in notes if row["id"] == id), None)
    if found is None:
        raise Missing("纸况标注", id)
    box = Box(**found["region"])
    pad = max(4, round(min(box.width, box.height) * 0.08))
    scope = Box(max(0, box.left-pad), max(0, box.top-pad), min(image.width, box.right+pad),
                min(image.height, box.bottom+pad))
    require(scope.area <= 5_000_000, "纸况窗超过原像素裁片上限")
    crop, original_support = evidence_crop(image, [], scope)
    _, valid = evidence_crop(image, notes, scope)
    entries = []
    for note in notes:
        clipped = intersect_regions(Box(**note["region"]), scope)
        if not clipped:
            continue
        local = Box(clipped.left-scope.left, clipped.top-scope.top, clipped.right-scope.left, clipped.bottom-scope.top)
        entries.append({**note, "region": local.serial()})
    return draw_marks(crop, entries), {
        "annotation": id, "source": scope.serial(), "marked_box": box.serial(),
        "transparent_pixels": int((~original_support).sum()),
        "paper_excluded_pixels": int((~valid & original_support).sum()), "contributing_marks": len(entries),
    }
