from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label

from .digitize import luminance, rgb_arrays
from .errors import require
from .marks import uncovered_mask
from .values import Box, integer, obj, optional_real

MAX_SIDE = (180, 120)
STRATEGIES = ("economy", "clearest")
STRATEGY_LABEL = {"economy": "少划可见纸", "clearest": "沿最清楚裂纹"}
# 8 邻接位移与对应的步长，斜向按欧氏距离计。
_STEPS = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356))
# 清楚裂界里长度代价的份量，避免为追高亮度在亮噪声上无限绕行。
_LENGTH_WEIGHT = 0.35
_EVIDENCE_INK = (196, 92, 60)
_ECONOMY_INK = (61, 120, 168)
_PAPER_INK = (207, 132, 54)


@dataclass(frozen=True)
class SplitPlan:
    area: Box
    band: Box
    side_a: Box
    side_b: Box
    threshold: float
    minimal_bridge: int

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> SplitPlan:
        value = obj(body, "疑裂分幅")
        area = Box.read(value.get("area"), width, height, name="巡检纸面", minimum=8)
        require(area.width <= MAX_SIDE[0] and area.height <= MAX_SIDE[1],
                f"分幅纸面最多 {MAX_SIDE[0]}×{MAX_SIDE[1]} 原像素")
        band = Box.read(value.get("band"), width, height, name="疑裂窄带", minimum=2)
        side_a = Box.read(value.get("side_a"), width, height, name="已认纸 A", minimum=3)
        side_b = Box.read(value.get("side_b"), width, height, name="已认纸 B", minimum=3)
        for name, box in (("疑裂窄带", band), ("已认纸 A", side_a), ("已认纸 B", side_b)):
            require(_contains(area, box), f"{name}需要完整落在巡检纸面内")
        require(not _overlap(side_a, side_b), "两块已认纸不能重叠")
        require(not _overlap(band, side_a) and not _overlap(band, side_b),
                "疑裂窄带不能压住已认纸，已认纸要完整保留")
        threshold = optional_real(value.get("threshold"), "裂界亮度门槛", 0.55, 0.05, 0.98)
        bridge = integer(value.get("minimal_bridge", 1), "最小纸宽回查 / px", 1, 24)
        return cls(area, band, side_a, side_b, threshold, bridge)

    @property
    def axis(self) -> str:
        # 窄带的长边方向就是裂纹走向；两侧纸片沿短边分开。
        return "vertical" if self.band.height >= self.band.width else "horizontal"

    def serial(self) -> dict:
        return {
            "area": self.area.serial(), "band": self.band.serial(),
            "side_a": self.side_a.serial(), "side_b": self.side_b.serial(),
            "threshold": self.threshold, "minimal_bridge": self.minimal_bridge, "axis": self.axis,
        }


def _contains(outer: Box, inner: Box) -> bool:
    return (outer.left <= inner.left and outer.top <= inner.top
            and inner.right <= outer.right and inner.bottom <= outer.bottom)


def _overlap(a: Box, b: Box) -> bool:
    return not (a.right <= b.left or b.right <= a.left or a.bottom <= b.top or b.bottom <= a.top)


def _local(box: Box, scope: Box) -> tuple[slice, slice]:
    return (slice(box.top - scope.top, box.bottom - scope.top),
            slice(box.left - scope.left, box.right - scope.left))


def _support_masks(image: Image.Image, marks: list[dict], plan: SplitPlan) -> tuple[np.ndarray, np.ndarray]:
    crop = image.crop(plan.area.rect())
    rgb, covered = rgb_arrays(crop)
    blocked = uncovered_mask(image, marks)[plan.area.top:plan.area.bottom, plan.area.left:plan.area.right]
    observed = covered & ~blocked
    gray = luminance(rgb)
    return gray, observed


def _crack_candidates(gray: np.ndarray, observed: np.ndarray, plan: SplitPlan) -> np.ndarray:
    candidates = np.zeros(gray.shape, dtype=bool)
    rows, cols = _local(plan.band, plan.area)
    band_observed = observed[rows, cols]
    band_bright = gray[rows, cols] >= plan.threshold
    candidates[rows, cols] = band_observed & band_bright
    return candidates


def _edge_sets(shape: tuple[int, int], plan: SplitPlan) -> tuple[set, set]:
    h, w = shape
    rows, cols = _local(plan.band, plan.area)
    if plan.axis == "vertical":
        entry = {(rows.start, x) for x in range(cols.start, cols.stop)}
        exit_ = {(rows.stop - 1, x) for x in range(cols.start, cols.stop)}
    else:
        entry = {(y, cols.start) for y in range(rows.start, rows.stop)}
        exit_ = {(y, cols.stop - 1) for y in range(rows.start, rows.stop)}
    return entry, exit_


def _shortest(candidates: np.ndarray, entry: set, exit_: set, costs: np.ndarray) -> list[tuple[int, int]] | None:
    """在候选像素上做 8 邻接 Dijkstra；costs 是每个候选像点的经过代价。"""
    h, w = candidates.shape
    heap: list[tuple[float, int]] = []
    distances: dict[int, float] = {}
    previous: dict[int, int] = {}
    targets = set()

    def node(y: int, x: int) -> int:
        return y * w + x

    for y, x in entry:
        if candidates[y, x]:
            index = node(y, x)
            heapq.heappush(heap, (float(costs[y, x]), index))
            distances[index] = float(costs[y, x])
    for y, x in exit_:
        if candidates[y, x]:
            targets.add(node(y, x))
    if not heap or not targets:
        return None
    while heap:
        distance, index = heapq.heappop(heap)
        if distance != distances.get(index):
            continue
        if index in targets:
            chain = []
            current = index
            while current is not None:
                chain.append((current // w, current % w))
                current = previous.get(current)
            chain.reverse()
            return chain
        y, x = divmod(index, w)
        for dy, dx, step in _STEPS:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or not candidates[ny, nx]:
                continue
            nxt = node(ny, nx)
            offered = distance + step * _LENGTH_WEIGHT + float(costs[ny, nx])
            if offered < distances.get(nxt, np.inf):
                distances[nxt] = offered
                previous[nxt] = index
                heapq.heappush(heap, (offered, nxt))
    return None


def _path_mask(shape: tuple[int, int], chain: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for y, x in chain:
        mask[y, x] = True
    return mask


def _extend(chain: list[tuple[int, int]], plan: SplitPlan, shape: tuple[int, int],
            observed: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """把实测裂界沿裂纹走向接到巡检纸面的边，记录穿过无原扫处的待核段。"""
    h, w = shape
    vertical = plan.axis == "vertical"

    def walk(start: tuple[int, int], direction: int):
        y, x = start
        added, pending = [], []
        if vertical:
            target = h - 1 if direction > 0 else 0
            while y != target:
                y += direction
                added.append((y, x))
                if not observed[y, x]:
                    pending.append((y, x))
        else:
            target = w - 1 if direction > 0 else 0
            while x != target:
                x += direction
                added.append((y, x))
                if not observed[y, x]:
                    pending.append((y, x))
        return added, pending

    head, head_pending = walk(chain[0], -1)
    tail, tail_pending = walk(chain[-1], 1)
    return head + chain + tail, head_pending + tail_pending


def _build_variant(name: str, candidates: np.ndarray, gray: np.ndarray, observed: np.ndarray,
                   plan: SplitPlan, entry: set, exit_: set) -> dict:
    if name == "economy":
        # 每个候选像点代价相同，Dijkstra 取最短路径，划掉的可见纸最少。
        costs = np.ones(gray.shape, dtype=np.float32)
    else:
        # 越亮的像点越像清楚裂纹，代价越低；无原扫处不进入候选，故绕行断扫。
        costs = (1.06 - gray).astype(np.float32)
    chain = _shortest(candidates, entry, exit_, costs)
    if chain is None:
        return {"strategy": name, "label": STRATEGY_LABEL[name], "state": "unresolved",
                "reason": "窄带内没有跨过整条窄带、且亮度达到门槛的连续实拍裂界",
                "boundary": [], "evidence_boundary": [], "pieces": [], "cut_pixels": 0,
                "observed_cut_pixels": 0, "pending_pixels": 0, "removed_visible_pixels": 0,
                "mean_boundary_luminance": None, "peak_boundary_luminance": None,
                "anchors_kept": {"A": False, "B": False, "separate": False}}
    full, pending = _extend(chain, plan, gray.shape, observed)
    cut = _path_mask(gray.shape, full)
    # 裂界是单像素墙，用 4 邻接填充才能被一条 4 连通边界真正隔成两片；
    # 候选裂界本身的搜索仍用 8 邻接，允许斜向追踪弯裂。
    paper = observed & ~cut
    components, _ = label(paper)
    anchor_rows, anchor_cols = _local(plan.side_a, plan.area)
    anchor_b_rows, anchor_b_cols = _local(plan.side_b, plan.area)
    label_a = components[anchor_rows, anchor_cols]
    label_b = components[anchor_b_rows, anchor_b_cols]
    kept_a = bool(np.unique(label_a).size == 1 and int(label_a[0, 0]) > 0)
    kept_b = bool(np.unique(label_b).size == 1 and int(label_b[0, 0]) > 0)
    distinct = bool(kept_a and kept_b and int(label_a[0, 0]) != int(label_b[0, 0]))
    state = "split" if distinct else "review"
    reason = "" if distinct else "裂界未能把两块已认纸分到两片，请人工核对窄带与门槛"

    def piece(anchor: Box, tag: int) -> dict:
        rows, cols = _local(anchor, plan.area)
        tag_id = int(components[rows, cols][0, 0])
        region = _component_box(components, tag_id, plan.area) if tag_id else anchor.serial()
        return {"anchor": tag, "component": tag_id, "region": region,
                "observed_pixels": int((components == tag_id).sum())}
    lit = gray[_path_mask(gray.shape, chain)]
    return {
        "strategy": name, "label": STRATEGY_LABEL[name], "state": state, "reason": reason,
        "boundary": [{"x": plan.area.left + x, "y": plan.area.top + y} for y, x in full],
        "evidence_boundary": [{"x": plan.area.left + x, "y": plan.area.top + y} for y, x in chain],
        "pieces": [piece(plan.side_a, "A"), piece(plan.side_b, "B")],
        "cut_pixels": int(cut.sum()),
        "observed_cut_pixels": int((cut & observed).sum()),
        "pending_pixels": len(pending),
        "removed_visible_pixels": int((cut & observed).sum()),
        "mean_boundary_luminance": round(float(lit.mean()), 6),
        "peak_boundary_luminance": round(float(lit.max()), 6),
        "anchors_kept": {"A": kept_a, "B": kept_b, "separate": distinct},
    }


def _component_box(components: np.ndarray, tag: int, scope: Box) -> dict:
    ys, xs = np.nonzero(components == tag)
    return Box(int(scope.left + xs.min()), int(scope.top + ys.min()),
               int(scope.left + xs.max()) + 1, int(scope.top + ys.max()) + 1).serial()


def _probe_width(variant: dict, plan: SplitPlan, observed: np.ndarray, width: int) -> dict:
    if variant.get("state") == "unresolved":
        return {"width_px": width, "state": "unresolved", "reaches": {}}
    shape = observed.shape
    cut = np.zeros(shape, dtype=bool)
    for point in variant["boundary"]:
        y = point["y"] - plan.area.top
        x = point["x"] - plan.area.left
        cut[y, x] = True
    paper = observed & ~cut
    # 用 W×W 方形结构元腐蚀纸面：腐蚀后留下的核心点，都是某个 W 像素宽实心纸方块的
    # 中心（用 2W-1 半径的距离阈值等价表达）。细颈宽度不足 W 时核心在此断裂，
    # 锚纸便无法沿够宽的走廊连到裂界。加一圈非纸边框，避免把巡检框外误当成无限纸。
    padded = np.pad(paper, 1, mode="constant", constant_values=False)
    distance = distance_transform_edt(padded)[1:-1, 1:-1]
    core = distance * 2 + 1 >= width
    core_components, _ = label(core)
    boundary_adjacent = _boundary_neighbors(cut, observed)
    reach = {}
    pending = False
    for anchor, name in ((plan.side_a, "A"), (plan.side_b, "B")):
        rows, cols = _local(anchor, plan.area)
        anchor_tags = set(int(tag) for tag in np.unique(core_components[rows, cols])) - {0}
        boundary_tags = set(int(tag) for tag in np.unique(core_components[boundary_adjacent])) - {0}
        # 同一够宽核心连通域须同时覆盖已认纸和裂界邻接处，才算沿 W 宽实纸回到该纸。
        if anchor_tags & boundary_tags:
            reach[name] = "reached"
        else:
            reach[name] = "thin_bridge"
            pending = True
    return {"width_px": width, "state": "review" if pending else "reached",
            "reaches": reach, "note": "只有细桥或断扫处连通时留待核" if pending else ""}


def _boundary_neighbors(cut: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """标记与裂界切点 4 邻接、且本身是实拍纸的像点，作为够宽走廊的终点。"""
    neighbors = np.zeros(cut.shape, dtype=bool)
    ys, xs = np.nonzero(cut)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = np.clip(ys + dy, 0, cut.shape[0] - 1)
        nx = np.clip(xs + dx, 0, cut.shape[1] - 1)
        neighbors[ny, nx] = True
    return neighbors & observed & ~cut


def analyze(image: Image.Image, marks: list[dict], plan: SplitPlan) -> tuple[dict, Image.Image]:
    gray, observed = _support_masks(image, marks, plan)
    # 已认纸必须是完整实拍纸，否则无法保证完整保留。
    for name, anchor in (("A", plan.side_a), ("B", plan.side_b)):
        rows, cols = _local(anchor, plan.area)
        require(observed[rows, cols].all(), f"已认纸 {name} 内有无原扫或被纸况标记遮挡的像点，不能作为分幅锚纸")
    candidates = _crack_candidates(gray, observed, plan)
    entry, exit_ = _edge_sets(gray.shape, plan)
    variants = [_build_variant(name, candidates, gray, observed, plan, entry, exit_) for name in STRATEGIES]
    point = _visible_point(gray, observed, plan)
    report = {
        "settings": plan.serial(),
        "candidate_pixels": int(candidates.sum()),
        "probe_point": point,
        "variants": variants,
        "summary": {
            "frame_pixels": plan.area.area,
            "band_pixels": plan.band.area,
            "candidate_pixels": int(candidates.sum()),
            "observed_fraction": round(float(observed.mean()), 6),
            "resolved": sum(v["state"] == "split" for v in variants),
            "economy_removed": next(v["removed_visible_pixels"] for v in variants if v["strategy"] == "economy"),
            "clearest_removed": next(v["removed_visible_pixels"] for v in variants if v["strategy"] == "clearest"),
        },
    }
    return report, overlay(image, plan, report)


def backcheck(image: Image.Image, marks: list[dict], plan: SplitPlan, variant_name: str,
              width: int) -> dict:
    require(variant_name in STRATEGIES, "分幅策略不在可选范围内")
    gray, observed = _support_masks(image, marks, plan)
    candidates = _crack_candidates(gray, observed, plan)
    entry, exit_ = _edge_sets(gray.shape, plan)
    variant = _build_variant(variant_name, candidates, gray, observed, plan, entry, exit_)
    outcome = _probe_width(variant, plan, observed, width)
    point = _visible_point(gray, observed, plan)
    rgb, _ = rgb_arrays(image.crop(plan.area.rect()))
    color = None
    if point is not None:
        y = point["y"] - plan.area.top
        x = point["x"] - plan.area.left
        color = [int(v) for v in rgb[y, x]]
    return {
        "strategy": variant_name, "label": STRATEGY_LABEL[variant_name],
        "probe_point": point, "probe_rgb": color, "width_check": outcome,
        "variant_state": variant["state"],
    }


def _visible_point(gray: np.ndarray, observed: np.ndarray, plan: SplitPlan) -> dict | None:
    """在巡检纸面里选一个实拍、亮度接近纸底中位数的可见纸点，供点读回查。"""
    rows, cols = _local(plan.band, plan.area)
    guard = np.zeros(gray.shape, dtype=bool)
    guard[rows, cols] = True
    eligible = observed & ~guard
    if not eligible.any():
        eligible = observed
    if not eligible.any():
        return None
    target = float(np.median(gray[eligible]))
    ys, xs = np.nonzero(eligible)
    diff = np.abs(gray[ys, xs] - target)
    index = int(np.argmin(diff))
    y, x = int(ys[index]), int(xs[index])
    return {"x": plan.area.left + x, "y": plan.area.top + y,
            "luminance": round(float(gray[y, x]), 6)}


def overlay(image: Image.Image, plan: SplitPlan, report: dict) -> Image.Image:
    base = image.crop(plan.area.rect()).convert("RGBA")
    layer = Image.new("RGBA", base.size)
    brush = ImageDraw.Draw(layer)
    band = Box(plan.band.left - plan.area.left, plan.band.top - plan.area.top,
               plan.band.right - plan.area.left, plan.band.bottom - plan.area.top)
    brush.rectangle(band.rect(), outline=(120, 120, 110, 220), width=1)
    for name, anchor in (("A", plan.side_a), ("B", plan.side_b)):
        local = Box(anchor.left - plan.area.left, anchor.top - plan.area.top,
                    anchor.right - plan.area.left, anchor.bottom - plan.area.top)
        brush.rectangle(local.rect(), fill=(*_PAPER_INK, 46), outline=(*_PAPER_INK, 235), width=2)
        brush.text((local.left + 2, local.top + 1), name, fill=(*_PAPER_INK, 255))
    for variant in report["variants"]:
        if variant.get("state") == "unresolved":
            continue
        ink = _EVIDENCE_INK if variant["strategy"] == "clearest" else _ECONOMY_INK
        points = [(p["x"] - plan.area.left, p["y"] - plan.area.top) for p in variant["boundary"]]
        brush.line(points, fill=(*ink, 225), width=1)
        for point in variant.get("evidence_boundary", []):
            x = point["x"] - plan.area.left
            y = point["y"] - plan.area.top
            brush.point((x, y), fill=(*ink, 255))
    point = report.get("probe_point")
    if point:
        x = point["x"] - plan.area.left
        y = point["y"] - plan.area.top
        brush.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(48, 96, 80, 255), width=1)
    return Image.alpha_composite(base, layer)
