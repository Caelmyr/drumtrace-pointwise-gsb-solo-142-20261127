from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from math import ceil, floor
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import find_peaks

from .cards import fit_line, font
from .errors import require
from .profile import Wave
from .scale import PlateScale
from .values import Interval, Point, choice, obj, optional_real, sequence

MAX_CYCLE_COUNT = 200_000


@dataclass(frozen=True)
class PeriodLockPlan:
    window: Interval
    period: Interval
    max_error: float
    mechanical_period: float | None
    preference: str
    points: tuple[Point, ...]

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> PeriodLockPlan:
        data = obj(body, "跨缺对周")
        raw_points = sequence(data.get("points"), "对周读点", maximum=4, minimum=4)
        points = tuple(Point.read(item, f"对周读点 {i+1}").bounded(width, height, f"对周读点 {i+1}")
                       for i, item in enumerate(raw_points))
        return cls(
            Interval.read(data.get("window"), "分周秒窗"),
            Interval.read(data.get("period"), "周期上下限"),
            optional_real(data.get("max_error"), "最大读秒误差", 0.05, 0.0001, 5),
            optional_real(data.get("mechanical_period"), "机械周期", 0.0, 0.0001, 86400)
            if data.get("mechanical_period") not in (None, "") else None,
            choice(data.get("preference", "image"), "采用方案", ("image", "mechanism")),
            points,
        )

    def serial(self) -> dict:
        return {
            "window": self.window.serial(), "period": self.period.serial(), "max_error": self.max_error,
            "mechanical_period": self.mechanical_period, "preference": self.preference,
            "points": [point.serial() for point in self.points],
        }


def _click_seconds(scale: PlateScale, point: Point) -> float:
    fraction, _ = scale.projection(point.x, point.y)
    seconds, _ = scale.seconds_at(fraction)
    return float(seconds)


def _snap_up_peak(wave: Wave, click_second: float, lane_region: dict, max_error: float,
                  min_distance: float) -> dict:
    index = bisect_left(wave.times, click_second)
    if index == 0 or index == len(wave.times):
        require(False, f"读点 {click_second:.4g} 秒落在描迹走时范围外")
    window_rows = wave.within(Interval(click_second - max_error, click_second + max_error))
    eligible = [row for row in window_rows if row["reliable"]]
    require(eligible, "读点附近没有连续原墨，无法认峰；请把读点落在有原墨的向上峰上")
    times = np.array([row["seconds"] for row in eligible])
    values = np.array([row["mm"] for row in eligible])
    peaks, _ = find_peaks(values, distance=max(1.0, min_distance / wave.step_hint))
    candidates = peaks[np.abs(times[peaks] - click_second) <= max_error + 1e-9]
    if not candidates.size:
        # 平顶（相邻样点同高）不会被 find_peaks 认作峰：取误差窗内的最高台段，
        # 但台段两侧都不能有更高的样点，否则那只是上坡/下坡而不是向上峰。
        highest = np.max(values)
        plateau = np.flatnonzero(values >= highest - 1e-9)
        if plateau.size:
            left_higher = plateau[0] > 0 and values[plateau[0] - 1] > highest + 1e-9
            right_higher = plateau[-1] + 1 < values.size and values[plateau[-1] + 1] > highest + 1e-9
            if not left_higher and not right_higher:
                candidates = plateau[np.abs(times[plateau] - click_second) <= max_error + 1e-9]
    require(bool(candidates.size), f"读点 {click_second:.4g} 秒在 {max_error:g} 秒误差内没有可认的向上峰")
    chosen = int(candidates[np.argmin(np.abs(times[candidates] - click_second))])
    row = eligible[chosen]
    pixel = row["pixel"]
    require(lane_region["left"] <= pixel["x"] < lane_region["right"]
            and lane_region["top"] <= pixel["y"] < lane_region["bottom"], "认出的峰不在所选纸道框内")
    return {
        "seconds": float(row["seconds"]), "mm": float(row["mm"]), "pixel": dict(pixel),
        "click_seconds": round(click_second, 7),
        "residual_seconds": round(float(row["seconds"]) - click_second, 7),
    }


def _fit_candidates(times: np.ndarray, plan: PeriodLockPlan) -> list[dict]:
    # 四个读点依次对应整数周序号 0、1、n、n+1，n 为两窗之间相隔的整周数。
    n_max = min(MAX_CYCLE_COUNT, int(floor((times[3] - times[0]) / plan.period.start)))
    require(n_max >= 1, "按周期下限两窗之间至少要相隔一个整周，请放宽周期下限或检查读点")
    n = np.arange(1, n_max + 1, dtype=np.float64)
    s1 = times[1] - times[0]
    s2 = times[3] - times[2]
    gap = times[2] - times[1]
    period = (s1 + gap + s2) / (n + 1.0)
    keep = (period >= plan.period.start - 1e-12) & (period <= plan.period.stop + 1e-12)
    require(bool(np.any(keep)), "周期上下限内找不到能同时对上四个峰的整周数")
    n = n[keep]
    period = period[keep]
    t0 = times[0] + (s1 - period) / 2.0
    predicted = np.column_stack([t0, t0 + period, t0 + n * period, t0 + (n + 1.0) * period])
    residual = predicted - times[None, :]
    rms = np.sqrt(np.mean(residual ** 2, axis=1))
    max_abs = np.max(np.abs(residual), axis=1)
    within = max_abs <= plan.max_error + 1e-9
    require(bool(np.any(within)), "没有方案能让四个峰都落在给定的最大读秒误差内")
    n, period, t0 = n[within], period[within], t0[within]
    residual, rms, max_abs = residual[within], rms[within], max_abs[within]
    order = np.argsort(rms)
    return [{
        "cycle_count": int(n[i]), "period_seconds": float(period[i]),
        "first_peak_seconds": float(t0[i]), "rms_residual_seconds": float(rms[i]),
        "max_residual_seconds": float(max_abs[i]),
        "residual_seconds": [round(float(x), 7) for x in residual[i]],
    } for i in order]


def _choose(candidates: list[dict], plan: PeriodLockPlan) -> tuple[str, dict, list[dict]]:
    image_best = candidates[0]
    image_tagged = {"basis": "image", **image_best}
    if plan.mechanical_period is None:
        return "image", image_best, [image_tagged]
    mechanism_best = min(candidates, key=lambda item: (abs(item["period_seconds"] - plan.mechanical_period),
                                                       item["rms_residual_seconds"]))
    mechanism_tagged = {"basis": "mechanism", **mechanism_best}
    if plan.preference == "mechanism":
        return "mechanism", mechanism_best, [image_tagged, mechanism_tagged]
    return "image", image_best, [image_tagged, mechanism_tagged]


def _row_at(wave: Wave, second: float) -> dict | None:
    index = bisect_left(wave.times, second)
    if index < len(wave.times) and abs(wave.times[index] - second) <= 1e-7:
        return wave.rows[index]
    if index == 0 or index == len(wave.times):
        return None
    before, after = wave.rows[index - 1], wave.rows[index]
    gap = after["seconds"] - before["seconds"]
    if gap <= 0 or gap > 2.5 * wave.step_hint or not before["reliable"] or not after["reliable"]:
        return None
    ratio = (second - before["seconds"]) / gap
    return {
        "seconds": second, "reliable": True, "state": "interpolated",
        "mm": before["mm"] + ratio * (after["mm"] - before["mm"]),
        "pixel": {axis: before["pixel"][axis] + ratio * (after["pixel"][axis] - before["pixel"][axis])
                  for axis in ("x", "y")},
    }


def _boundary_pixel(wave: Wave, second: float, side: str) -> tuple[dict, str]:
    row = _row_at(wave, second)
    if row is not None:
        return dict(row["pixel"]), "interpolated" if row.get("state") == "interpolated" else "sample"
    # 边界落在缺扫里：退回这一侧最近的原墨样点，并标明不是真正的边界原像。
    times = wave.times
    index = bisect_left(times, second)
    anchor_index = max(0, index - 1) if side == "start" else min(len(times) - 1, index)
    nearest = wave.rows[anchor_index]
    return dict(nearest["pixel"]), "gap_proxy"


def _gap_runs_in(interval: Interval, wave: Wave) -> list[dict]:
    rows = wave.within(interval)
    runs, active = [], []
    for position, row in enumerate(rows):
        if not row["reliable"]:
            active.append(position)
        elif active:
            first, last = rows[active[0]], rows[active[-1]]
            runs.append({"start": float(first["seconds"]), "stop": float(last["seconds"]),
                         "samples": len(active), "states": sorted({rows[i]["state"] for i in active})})
            active = []
    if active:
        first, last = rows[active[0]], rows[active[-1]]
        runs.append({"start": float(first["seconds"]), "stop": float(last["seconds"]),
                     "samples": len(active), "states": sorted({rows[i]["state"] for i in active})})
    return runs


def _cycles(wave: Wave, plan: PeriodLockPlan, fit: dict) -> list[dict]:
    t0, period = fit["first_peak_seconds"], fit["period_seconds"]
    first_index = max(0, ceil((plan.window.start - t0) / period - 1e-10))
    last_index = min(MAX_CYCLE_COUNT - 1, floor((plan.window.stop - t0) / period + 1e-10))
    output = []
    for k in range(first_index, last_index + 1):
        start, stop = t0 + k * period, t0 + (k + 1) * period
        rows = wave.within(Interval(start, stop))
        gaps = _gap_runs_in(Interval(start, stop), wave)
        observed = [row for row in rows if row["reliable"]]
        full = start >= plan.window.start - 1e-9 and stop <= plan.window.stop + 1e-9
        # 整周必须完全落在分周秒窗内、含至少两个原墨样点，且周内没有任何缺笔/弱墨段。
        continuous = full and not gaps and len(observed) >= 2
        if continuous:
            # 再用相邻样点间距确认整周内没有被超出描迹步长的断口隔开。
            spans = [b["seconds"] - a["seconds"] for a, b in zip(observed, observed[1:])]
            continuous = max(spans) <= 2.5 * wave.step_hint + 1e-9
        entry: dict[str, Any] = {
            "index": k, "start_seconds": round(start, 7), "stop_seconds": round(stop, 7),
            "full_cycle": full, "continuous_ink": continuous,
            "observed_samples": len(observed), "gap_runs": gaps,
        }
        start_pixel, start_mode = _boundary_pixel(wave, start, "start")
        stop_pixel, stop_mode = _boundary_pixel(wave, stop, "stop")
        entry["boundary_pixels"] = {"start": {k_: round(v, 5) for k_, v in start_pixel.items()},
                                    "stop": {k_: round(v, 5) for k_, v in stop_pixel.items()},
                                    "start_mode": start_mode, "stop_mode": stop_mode}
        # 任一整周边界落在缺扫里（只能取到邻近原墨代理点），该周就无法连续回查，须待核。
        boundary_in_gap = start_mode == "gap_proxy" or stop_mode == "gap_proxy"
        if continuous and not boundary_in_gap:
            values = np.array([row["mm"] for row in observed])
            high_pos, low_pos = int(np.argmax(values)), int(np.argmin(values))
            high, low = observed[high_pos], observed[low_pos]
            entry.update({
                "status": "measured",
                "peak_to_peak_mm": round(float(high["mm"] - low["mm"]), 6),
                "high_point": {"seconds": float(high["seconds"]), "mm": float(high["mm"]),
                               "pixel": dict(high["pixel"])},
                "low_point": {"seconds": float(low["seconds"]), "mm": float(low["mm"]),
                              "pixel": dict(low["pixel"])},
            })
        else:
            if not full:
                reason = "partial_window"
            elif boundary_in_gap:
                reason = "boundary_in_gap"
            else:
                reason = "gap_inside"
            entry.update({"status": "pending", "reason": reason, "peak_to_peak_mm": None,
                          "high_point": None, "low_point": None})
        output.append(entry)
    return output


def _summarize_cycles(cycles: list[dict]) -> dict:
    measured = [row for row in cycles if row["status"] == "measured"]
    pending = [row for row in cycles if row["status"] == "pending"]
    best = max(measured, key=lambda row: row["peak_to_peak_mm"], default=None)
    return {
        "cycles_total": len(cycles), "cycles_measured": len(measured), "cycles_pending": len(pending),
        "largest_full_cycle": None if best is None else {
            "index": best["index"],
            "start_seconds": best["start_seconds"], "stop_seconds": best["stop_seconds"],
            "peak_to_peak_mm": best["peak_to_peak_mm"],
            "high_pixel": best["high_point"]["pixel"], "low_pixel": best["low_point"]["pixel"],
            "high_seconds": best["high_point"]["seconds"], "low_seconds": best["low_point"]["seconds"],
            "start_pixel": best["boundary_pixels"]["start"], "stop_pixel": best["boundary_pixels"]["stop"],
        },
    }


def _plot(report: dict, wave: Wave, plan: PeriodLockPlan) -> Image.Image:
    w, h = 1040, 420
    image = Image.new("RGB", (w, h), "#f7f2e4")
    draw = ImageDraw.Draw(image)
    draw.text((22, 20), "Cross-gap period lock", font=font(25, True), fill="#24473b")
    left, top, right, bottom = 78, 78, 1006, 330
    draw.rectangle((left, top, right, bottom), fill="#e8e1cb")
    region = plan.window
    rows = wave.within(region)
    if not rows:
        draw.text((left, top + 14), "No trace samples inside this window", font=font(17), fill="#535343")
        return image
    values = [row["mm"] for row in rows if row["reliable"]]
    top_value = max([abs(v) for v in values] + [0.25])

    def xy(second: float, mm: float) -> tuple[float, float]:
        x = left + (second - region.start) / region.length * (right - left)
        y = (top + bottom) / 2 - mm / top_value * ((bottom - top) / 2) * 0.92
        return x, y

    for i in range(6):
        second = region.start + region.length * i / 5
        x, _ = xy(second, 0)
        draw.line((x, top, x, bottom), fill="#d4ccb4")
        draw.text((x - 12, bottom + 8), f"{second:.4g} s", fill="#625c4c", font=font(12))
    _, zero_y = xy(region.start, 0)
    draw.line((left, zero_y, right, zero_y), fill="#b6ac92", width=2)
    previous = None
    for row in rows:
        point = xy(row["seconds"], row["mm"])
        if row["reliable"]:
            if previous is not None:
                draw.line((previous, point), fill="#24473b", width=2)
            previous = point
        else:
            previous = None
    for cycle in report["cycles"]:
        x0, _ = xy(cycle["start_seconds"], 0)
        x1, _ = xy(cycle["stop_seconds"], 0)
        color = "#c98a3b" if cycle["status"] == "pending" else "#3f7a5f"
        draw.line((x0, top, x0, bottom), fill=color, width=1)
        draw.line((x1, top, x1, bottom), fill=color, width=1)
        if cycle["status"] == "measured":
            high, low = cycle["high_point"], cycle["low_point"]
            draw.ellipse((xy(high["seconds"], high["mm"])[0] - 3, xy(high["seconds"], high["mm"])[1] - 3,
                          xy(high["seconds"], high["mm"])[0] + 3, xy(high["seconds"], high["mm"])[1] + 3),
                         fill="#9c3f2e")
            draw.ellipse((xy(low["seconds"], low["mm"])[0] - 3, xy(low["seconds"], low["mm"])[1] - 3,
                          xy(low["seconds"], low["mm"])[0] + 3, xy(low["seconds"], low["mm"])[1] + 3),
                         fill="#2c4d75")
    fit = report["adopted_fit"]
    for peak in report["picked_peaks"]:
        x, y = xy(peak["seconds"], peak["mm"])
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#b7862f", width=2)
    note = (f"T={fit['period_seconds']:.5g} s   t0={fit['first_peak_seconds']:.5g} s   "
            f"window gap n={fit['cycle_count']} cycles   measured {report['cycle_summary']['cycles_measured']} / "
            f"pending {report['cycle_summary']['cycles_pending']}")
    caption, face = fit_line(draw, note, "#535343", 13, right - left)
    draw.text((left, h - 28), caption, font=face, fill="#535343")
    return image


def process(trace_payload: dict, plan: PeriodLockPlan, scale: PlateScale) -> tuple[dict, Image.Image]:
    wave = Wave.from_trace(trace_payload)
    lane_region = trace_payload["lane"]["region"]
    # 同一整周内的相邻上峰至少相隔半个周期；再留一半裕量避免抹掉真实的近邻峰。
    min_distance = max(wave.step_hint, plan.period.start * 0.25)
    clicked = [_click_seconds(scale, point) for point in plan.points]
    picked = [_snap_up_peak(wave, second, lane_region, plan.max_error, min_distance) for second in clicked]
    times = np.array([row["seconds"] for row in picked], dtype=float)
    require(all(b > a for a, b in zip(times, times[1:])), "四个向上峰必须按走时先后排列")
    require(times[1] - times[0] >= plan.period.start - 1e-9 and times[1] - times[0] <= plan.period.stop + 1e-9,
            "前窗两峰间距不在给定周期上下限内")
    require(times[3] - times[2] >= plan.period.start - 1e-9 and times[3] - times[2] <= plan.period.stop + 1e-9,
            "后窗两峰间距不在给定周期上下限内")
    candidates = _fit_candidates(times, plan)
    basis, adopted, tagged = _choose(candidates, plan)
    cycles = _cycles(wave, plan, adopted)
    report = {
        "settings": plan.serial(),
        "picked_peaks": [{
            "seconds": round(row["seconds"], 7), "mm": round(row["mm"], 6), "pixel": row["pixel"],
            "click_seconds": row["click_seconds"], "residual_seconds": row["residual_seconds"],
        } for row in picked],
        "candidate_fits": tagged,
        "adopted_basis": basis,
        "adopted_fit": {key: (round(value, 7) if isinstance(value, float) else value)
                        for key, value in adopted.items()},
        "cycles": cycles,
        "cycle_summary": _summarize_cycles(cycles),
        "summary": {
            "period_seconds": round(adopted["period_seconds"], 7),
            "first_peak_seconds": round(adopted["first_peak_seconds"], 7),
            "window_cycle_count": adopted["cycle_count"],
            "max_residual_seconds": round(adopted["max_residual_seconds"], 7),
            "cycles_measured": _summarize_cycles(cycles)["cycles_measured"],
            "cycles_pending": _summarize_cycles(cycles)["cycles_pending"],
        },
    }
    largest = report["cycle_summary"]["largest_full_cycle"]
    if largest is not None:
        report["summary"]["largest_peak_to_peak_mm"] = largest["peak_to_peak_mm"]
    else:
        report["summary"]["largest_peak_to_peak_mm"] = None
    return report, _plot(report, wave, plan)


def csv_rows(report: dict) -> list[list[Any]]:
    rows = [["cycle_index", "start_seconds", "stop_seconds", "status", "peak_to_peak_mm",
             "high_seconds", "high_mm", "high_x", "high_y", "low_seconds", "low_mm", "low_x", "low_y",
             "boundary_start_x", "boundary_start_y", "boundary_stop_x", "boundary_stop_y", "gap_runs"]]
    for cycle in report["cycles"]:
        high, low = cycle["high_point"], cycle["low_point"]
        bounds = cycle["boundary_pixels"]
        rows.append([
            cycle["index"], cycle["start_seconds"], cycle["stop_seconds"], cycle["status"],
            cycle["peak_to_peak_mm"],
            None if high is None else high["seconds"], None if high is None else high["mm"],
            None if high is None else high["pixel"]["x"], None if high is None else high["pixel"]["y"],
            None if low is None else low["seconds"], None if low is None else low["mm"],
            None if low is None else low["pixel"]["x"], None if low is None else low["pixel"]["y"],
            bounds["start"]["x"], bounds["start"]["y"], bounds["stop"]["x"], bounds["stop"]["y"],
            len(cycle["gap_runs"]),
        ])
    return rows
