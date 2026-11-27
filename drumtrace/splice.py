"""双原扫换片拼接。

两张同一鼓段的原扫各自有独立纸尺，本模块把两份已保存描迹换算到同一个
台站时刻轴，在用户给定的换片秒窗内寻找合格接点，并保留折痕、少纸形成的
原墨缺口。接点不生成任何新墨迹：合并样点全部来自两张原扫的已描原像素。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import arrival
from .errors import require
from .profile import Wave, continuous_blocks
from .scale import PlateScale
from .values import Interval, choice, identifier, integer, obj, real, timestamp

PREFERENCES = ("clarity", "steady")
CANDIDATE_LIMIT = 240
# 接点两侧相邻原像素在台站时间上不超过这个采样间隔时，视为墨迹相邻，
# 此时允许把空间错位放宽到用户容差的连续墨迹倍数。
CONTIGUOUS_TIME_FACTOR = 1.5
CONTIGUOUS_TOLERANCE_FACTOR = 1.5


@dataclass(frozen=True)
class SplicePlan:
    second_id: str
    window: Interval
    junction_tolerance_mm: float
    keep_seconds: float
    preference: str
    width: int
    height: int

    @classmethod
    def read(cls, body: Any) -> "SplicePlan":
        value = obj(body, "换片拼接")
        return cls(
            identifier(value.get("second"), "后一张原扫"),
            Interval.read(value.get("window"), "换片秒窗"),
            real(value.get("tolerance_mm"), "接点允许错位毫米", 0.001, 60),
            real(value.get("keep_seconds"), "两侧至少保留连续原墨秒", 0.01, 86400),
            choice(value.get("preference", "clarity"), "接点取舍", PREFERENCES),
            integer(value.get("width", 1100), "拼接线宽", 120, 4000),
            integer(value.get("height", 260), "拼接线高", 60, 1200),
        )

    def parameters(self) -> dict:
        return {
            "second": self.second_id, "window": self.window.serial(),
            "tolerance_mm": self.junction_tolerance_mm, "keep_seconds": self.keep_seconds,
            "preference": self.preference, "width": self.width, "height": self.height,
        }


def clock_offset_seconds(first: PlateScale, second: PlateScale) -> float:
    """第二张纸尺首点时刻相对第一张的台站秒差。"""
    require(bool(first.start and second.start), "两张纸尺都需填写起点时刻，才能按同一台站时刻落接")
    base_a = timestamp(first.start, "前一张首点时刻")
    base_b = timestamp(second.start, "第二张首点时刻")
    return (base_b - base_a).total_seconds()


@dataclass(frozen=True)
class AlignedTrace:
    scan_id: str
    title: str
    scale: PlateScale
    rows: list[dict]
    times: list[float]
    step: float
    shift: float

    def station_clock(self, station_seconds: float) -> str | None:
        return self.scale.timestamp_at(station_seconds - self.shift)


def align_trace(payload: dict, scan: dict, scale: PlateScale, shift: float) -> AlignedTrace:
    wave = Wave.from_trace(payload)
    rows = []
    for row in wave.rows:
        rows.append({**row, "station_seconds": round(row["seconds"] + shift, 7),
                     "home_seconds": row["seconds"], "scan": scan["id"], "scan_title": scan["title"]})
    times = [row["station_seconds"] for row in rows]
    return AlignedTrace(scan["id"], scan["title"], scale, rows, times, wave.step_hint, shift)


def _interp_mm(trace: AlignedTrace, station: float) -> dict | None:
    times = trace.times
    if station < times[0] or station > times[-1]:
        return None
    index = int(np.searchsorted(times, station))
    if index < len(times) and abs(times[index] - station) <= 1e-7:
        row = trace.rows[index]
        return row if row["reliable"] else None
    left, right = trace.rows[index - 1], trace.rows[index]
    gap = right["station_seconds"] - left["station_seconds"]
    if not left["reliable"] or not right["reliable"] or gap <= 0 or gap > 2.5 * trace.step:
        return None
    fraction = (station - left["station_seconds"]) / gap
    return {
        "station_seconds": station,
        "home_seconds": round(station - trace.shift, 7), "reliable": True,
        "mm": left["mm"] + fraction * (right["mm"] - left["mm"]),
        "confidence": min(left["confidence"], right["confidence"]),
        "pixel": {axis: left["pixel"][axis] + fraction * (right["pixel"][axis] - left["pixel"][axis])
                  for axis in ("x", "y")},
    }


def _run_length(trace: AlignedTrace, index: int, direction: int) -> float:
    """从某个可靠样点向前后量同一段连续可靠原墨的秒长（台站秒）。"""
    rows = trace.rows
    j = index
    while True:
        nxt = j + direction
        if nxt < 0 or nxt >= len(rows) or not rows[nxt]["reliable"]:
            break
        if not (1e-8 < abs(rows[nxt]["station_seconds"] - rows[j]["station_seconds"]) <= 2.5 * trace.step):
            break
        j = nxt
    if direction < 0:
        return rows[index]["station_seconds"] - rows[j]["station_seconds"]
    return rows[j]["station_seconds"] - rows[index]["station_seconds"]


def _observed_index(trace: AlignedTrace, station: float) -> int | None:
    index = int(np.searchsorted(trace.times, station))
    for candidate in (index, index - 1):
        if 0 <= candidate < len(trace.rows) and trace.rows[candidate]["reliable"] \
                and abs(trace.times[candidate] - station) <= max(trace.step, 1e-6):
            return candidate
    return None


def _bearing(trace: AlignedTrace, index: int, direction: int) -> float | None:
    """沿连续可靠原墨找最近的另一个样点，估计接处笔向（台站秒/毫米）。"""
    rows = trace.rows
    j = index
    for _ in range(4):
        nxt = j + direction
        if not (0 <= nxt < len(rows)) or not rows[nxt]["reliable"]:
            break
        if not (1e-8 < abs(rows[nxt]["station_seconds"] - rows[j]["station_seconds"]) <= 2.5 * trace.step):
            break
        j = nxt
    if j == index:
        return None
    a, b = rows[index], rows[j]
    dt = b["station_seconds"] - a["station_seconds"]
    if abs(dt) <= 0:
        return None
    return (b["mm"] - a["mm"]) / dt


@dataclass
class JunctionReport:
    candidates: list[dict]
    chosen: dict | None
    coverage: dict
    reason: str


def _candidate(first: AlignedTrace, second: AlignedTrace, plan: SplicePlan,
               station: float, left_row: dict, right_row: dict,
               left_index: int, right_index: int) -> dict | None:
    offset_mm = abs(left_row["mm"] - right_row["mm"])
    # 两张原扫采样步长不同；接点两侧各取最近的相邻原像素时刻。
    left_step = _neighbor_gap(first, left_index)
    right_step = _neighbor_gap(second, right_index)
    contiguous = left_step is not None and right_step is not None and left_row["reliable"] and right_row["reliable"]
    allowed = plan.junction_tolerance_mm * (CONTIGUOUS_TOLERANCE_FACTOR if contiguous else 1.0)
    if offset_mm > allowed:
        return None
    left_run = _run_length(first, left_index, -1)
    right_run = _run_length(second, right_index, 1)
    if left_run < plan.keep_seconds or right_run < plan.keep_seconds:
        return None
    left_bearing = _bearing(first, left_index, -1)
    right_bearing = _bearing(second, right_index, 1)
    direction_change = None
    if left_bearing is not None and right_bearing is not None:
        # 前一张沿时间反向取的斜率要翻回时间正向，再比较接处两侧笔向。
        forward_left = -left_bearing
        angle = abs(degrees(atan2(1.0, forward_left) - atan2(1.0, right_bearing)))
        direction_change = min(angle, 180 - angle)
    clarity = round(min(left_row["confidence"], right_row["confidence"]), 5)
    return {
        "station_seconds": round(station, 7),
        "station_clock": first.station_clock(station),
        "offset_mm": round(offset_mm, 6),
        "allowed_mm": round(allowed, 6),
        "left_run_seconds": round(left_run, 6),
        "right_run_seconds": round(right_run, 6),
        "contiguous_ink": bool(contiguous),
        "left_step_seconds": round(left_step, 6) if left_step is not None else None,
        "right_step_seconds": round(right_step, 6) if right_step is not None else None,
        "direction_change_deg": round(direction_change, 4) if direction_change is not None else None,
        "clarity": clarity,
        "left": {"scan": first.scan_id, "title": first.title,
                 "pixel": dict(left_row["pixel"]), "mm": round(left_row["mm"], 6),
                 "home_seconds": round(left_row["home_seconds"], 7),
                 "clock": first.scale.timestamp_at(left_row["home_seconds"])},
        "right": {"scan": second.scan_id, "title": second.title,
                  "pixel": dict(right_row["pixel"]), "mm": round(right_row["mm"], 6),
                  "home_seconds": round(right_row["home_seconds"], 7),
                  "clock": second.scale.timestamp_at(right_row["home_seconds"])},
    }


def _neighbor_gap(trace: AlignedTrace, index: int) -> float | None:
    """该样点与最近的可靠相邻原像素的台站秒距。"""
    rows = trace.rows
    best = None
    for nxt in (index - 1, index + 1):
        if 0 <= nxt < len(rows) and rows[nxt]["reliable"]:
            gap = abs(rows[nxt]["station_seconds"] - rows[index]["station_seconds"])
            if 1e-8 < gap <= CONTIGUOUS_TIME_FACTOR * trace.step and (best is None or gap < best):
                best = gap
    return best


def find_junctions(first: AlignedTrace, second: AlignedTrace, plan: SplicePlan,
                   selected: float | None = None) -> JunctionReport:
    coverage = {
        "first_span": Interval(first.times[0], first.times[-1]).serial(),
        "second_span": Interval(second.times[0], second.times[-1]).serial(),
        "overlap": None,
    }
    overlap_start = max(first.times[0], second.times[0], plan.window.start)
    overlap_stop = min(first.times[-1], second.times[-1], plan.window.stop)
    if overlap_stop <= overlap_start:
        return JunctionReport([], None, coverage, "换片秒窗内两张原扫没有共同覆盖的台站时刻")
    coverage["overlap"] = Interval(overlap_start, overlap_stop).serial()

    # 以前一张的可靠原像素时刻为候选接点，逐点在第二张上插值同位笔位。
    candidates: list[dict] = []
    seen: set[float] = set()
    for index, row in enumerate(first.rows):
        station = row["station_seconds"]
        if not row["reliable"] or not (overlap_start <= station <= overlap_stop) or station in seen:
            continue
        seen.add(station)
        counterpart = _interp_mm(second, station)
        if counterpart is None:
            continue
        right_index = _observed_index(second, station)
        if right_index is None:
            continue
        item = _candidate(first, second, plan, station, row, counterpart, index, right_index)
        if item is not None:
            candidates.append(item)

    if not candidates:
        return JunctionReport([], None, coverage, "秒窗内没有同时满足错位、连续原墨保留秒数的接点")

    steady_rank = sorted(candidates, key=lambda row: (
        float("inf") if row["direction_change_deg"] is None else row["direction_change_deg"],
        row["offset_mm"], -row["clarity"]))
    clarity_rank = sorted(candidates, key=lambda row: (-row["clarity"], row["offset_mm"],
                                                       float("inf") if row["direction_change_deg"] is None
                                                       else row["direction_change_deg"]))
    for rank, rows in ((clarity_rank, "clarity"), (steady_rank, "steady")):
        for order, item in enumerate(rank):
            item[f"{rows}_rank"] = order + 1
    chosen = None
    if selected is not None:
        chosen = next((row for row in candidates if abs(row["station_seconds"] - selected) <= 1e-7), None)
        require(chosen is not None, "选择的接点已不在合格列表内，请重新计算接点")
    if chosen is None:
        chosen = clarity_rank[0] if plan.preference == "clarity" else steady_rank[0]
    chosen = {**chosen, "selected": True}
    limited = (clarity_rank if plan.preference == "clarity" else steady_rank)[:CANDIDATE_LIMIT]
    return JunctionReport(limited, chosen, coverage, "ok")


def merge_samples(first: AlignedTrace, second: AlignedTrace, junction_station: float) -> dict:
    """按台站时刻合并两份描迹；接点前后各取一张原扫，缺口原样保留。"""
    chosen: list[dict] = []
    for trace, accept in ((first, lambda t: t <= junction_station + 1e-7),
                          (second, lambda t: t > junction_station + 1e-7)):
        for row in trace.rows:
            if accept(row["station_seconds"]):
                chosen.append(row)
    chosen.sort(key=lambda row: row["station_seconds"])
    samples = []
    for row in chosen:
        samples.append({
            "seconds": row["station_seconds"], "mm": row["mm"], "pixel": dict(row["pixel"]),
            "confidence": row["confidence"], "competitor": row.get("competitor", 0.0),
            "covered": row["covered"], "reliable": row["reliable"], "state": row["state"],
            "scan": row["scan"], "scan_title": row["scan_title"],
            "home_seconds": row["home_seconds"],
        })
    observed = [row for row in samples if row["reliable"]]
    gaps = []
    active: list[int] = []
    for index, row in enumerate(samples):
        if not row["reliable"]:
            active.append(index)
        elif active:
            head, tail = samples[active[0]], samples[active[-1]]
            gaps.append({"start": head["seconds"], "stop": tail["seconds"], "samples": len(active),
                         "first_pixel": head["pixel"], "last_pixel": tail["pixel"],
                         "scans": sorted({samples[i]["scan"] for i in active})})
            active = []
    if active:
        head, tail = samples[active[0]], samples[active[-1]]
        gaps.append({"start": head["seconds"], "stop": tail["seconds"], "samples": len(active),
                     "first_pixel": head["pixel"], "last_pixel": tail["pixel"],
                     "scans": sorted({samples[i]["scan"] for i in active})})
    return {
        "samples": samples, "gaps": gaps,
        "summary": {
            "columns": len(samples), "readable": len(observed), "gaps": len(gaps),
            "readable_fraction": round(len(observed) / max(1, len(samples)), 6),
            "first": samples[0]["seconds"], "last": samples[-1]["seconds"],
            "junction_seconds": round(junction_station, 7),
            "peak_to_peak_mm": round(max((r["mm"] for r in observed), default=0)
                                     - min((r["mm"] for r in observed), default=0), 5) if observed else None,
            "scans": sorted({row["scan"] for row in samples}),
        },
    }


def build_splice(first_ctx, second_ctx, trace_a: dict, trace_b: dict, plan: SplicePlan,
                 selected: float | None = None) -> tuple[dict, Image.Image]:
    require(first_ctx.scan["id"] != plan.second_id, "请选择另一张扫描作为后一张原扫")
    require(second_ctx.scan["collection_id"] == first_ctx.scan["collection_id"], "两张原扫需在同一馆藏组内")
    scale_a, scale_b = first_ctx.scale(), second_ctx.scale()
    shift = clock_offset_seconds(scale_a, scale_b)
    first = align_trace(trace_a["payload"], first_ctx.scan, scale_a, 0.0)
    second = align_trace(trace_b["payload"], second_ctx.scan, scale_b, shift)
    report = find_junctions(first, second, plan, selected)
    require(report.chosen is not None, report.reason)
    junction = report.chosen["station_seconds"]
    merged = merge_samples(first, second, junction)
    data = {
        "settings": plan.parameters(),
        "clock_offset_seconds": round(shift, 7),
        "first": {"scan": first_ctx.scan["id"], "title": first_ctx.scan["title"], "trace": trace_a["id"]},
        "second": {"scan": second_ctx.scan["id"], "title": second_ctx.scan["title"], "trace": trace_b["id"]},
        "coverage": report.coverage,
        "candidate_count": len(report.candidates),
        "candidates": report.candidates,
        "junction": report.chosen,
        "merged": merged,
    }
    return data, splice_overlay(data, first, second)


def splice_overlay(data: dict, first: AlignedTrace, second: AlignedTrace) -> Image.Image:
    plan = data["settings"]
    width, height = plan["width"], plan["height"]
    canvas = Image.new("RGB", (width, height), "#f4f0e6")
    draw = ImageDraw.Draw(canvas)
    merged = data["merged"]["samples"]
    times = [row["seconds"] for row in merged]
    mm_values = [row["mm"] for row in merged if row["reliable"]]
    lo, hi = min(times), max(times)
    bottom = min(mm_values) - 1.0 if mm_values else -1.0
    top = max(mm_values) + 1.0 if mm_values else 1.0

    def x(t):
        return 8 + (width - 16) * (t - lo) / max(1e-9, hi - lo)

    def y(mm):
        return height - 24 - (height - 44) * (mm - bottom) / max(1e-9, top - bottom)

    colors = {first.scan_id: (44, 120, 104), second.scan_id: (150, 96, 42)}
    previous = None
    for row in merged:
        if not row["reliable"]:
            previous = None
            continue
        point = (x(row["seconds"]), y(row["mm"]))
        if previous is not None:
            draw.line((previous, point), fill=colors.get(row["scan"], (80, 80, 80)), width=2)
        previous = point
    junction = data["junction"]["station_seconds"]
    jx = x(junction)
    draw.line((jx, 12, jx, height - 22), fill=(172, 58, 50), width=2)
    draw.text((jx + 5, 12), "junction", fill=(172, 58, 50))
    for gap in data["merged"]["gaps"]:
        draw.rectangle((x(gap["start"]), 14, x(gap["stop"]), height - 24), outline=(150, 60, 60))
        draw.text((x(gap["start"]) + 2, height - 20), "gap", fill=(150, 60, 60))
    draw.text((10, height - 18), f"A {first.title}", fill=colors[first.scan_id])
    draw.text((max(10, width - 190), height - 18), f"B {second.title}", fill=colors[second.scan_id])
    return canvas


# ------------------------------------------------------------------ 跨接点读签

def splice_wave(merged: dict) -> Wave:
    return Wave.from_trace(merged)


def verify_single_scan(wave: Wave, reading: arrival.Reading, baseline: float,
                       onset_seconds: float, confirmed_to: float) -> dict:
    """在单张原扫的连续可靠笔段上核对门槛跨越与持续时长。"""
    rows = wave.within(Interval(onset_seconds - 2.5 * wave.step_hint, confirmed_to + 1e-7))
    for segment in continuous_blocks(rows, wave.step_hint):
        times = [row["seconds"] for row in segment]
        if onset_seconds < times[0] - 1e-7 or confirmed_to > times[-1] + 1e-7:
            continue
        found = arrival.isolate_onset(segment, reading, baseline)
        if not found:
            continue
        start, stop = found
        edge = segment[start]
        if abs(edge["seconds"] - onset_seconds) <= 2.5 * wave.step_hint \
                and segment[stop]["seconds"] + 1e-8 >= edge["seconds"] + reading.hold:
            return {"status": "confirmed_single_scan", "scan": segment[start].get("scan"),
                    "from_seconds": edge["seconds"], "to_seconds": segment[stop]["seconds"]}
    return {"status": "not_confirmed_single_scan"}


def pick_splice(merged: dict, traces: dict[str, dict], scales: dict[str, PlateScale],
                reading: arrival.Reading, home_scale: PlateScale) -> dict:
    """在拼接描迹上做到时读签，并对跨接点的候选做单原扫核对。"""
    wave = splice_wave(merged)
    quiet = arrival.quiet_reference(wave, reading)
    result = {"settings": reading.serial(), "reference": quiet, "reading": None,
              "can_enter": False, "status": "check_quiet",
              "reason": "平静窗没有足够连续可读的基线墨迹"}
    if quiet["status"] != "observed":
        return result
    baseline = quiet["median_mm"]
    rows = wave.within(reading.search)
    junction = merged["summary"]["junction_seconds"]
    for block in continuous_blocks(rows, wave.step_hint):
        found = arrival.isolate_onset(block, reading, baseline)
        if not found:
            continue
        start, stop = found
        edge, end = block[start], block[stop]
        crosses_junction = edge["seconds"] < junction < end["seconds"]
        signed_target = baseline + (reading.threshold if edge["mm"] > baseline else -reading.threshold)
        low = block[start - 1] if start else None
        point = arrival._crossing(edge, low, signed_target)
        reading_row = {
            "seconds": round(point["seconds"], 7),
            "clock": home_scale.timestamp_at(point["seconds"]),
            "phase": reading.station_phase, "offset_mm": round(point["mm"] - baseline, 6),
            "mode": point["kind"], "source_pixel": point["pixel"],
            "bracket_left": low, "bracket_right": edge,
            "confirmed_to": end["seconds"], "confirmed_pixel": end["pixel"],
            "crosses_junction": crosses_junction,
            "source_scan": edge.get("scan"),
        }
        if not crosses_junction:
            return {**result, "status": "entered", "can_enter": True,
                    "reason": "偏转在同一连续可读笔段持续够长，未跨越换片接点",
                    "reading": {**reading_row, "verification": {
                        "status": "within_single_scan", "scan": edge.get("scan")}},
                    "search_coverage": len([r for r in rows if r["reliable"]])}
        verification = _verify_across(traces, scales, reading, baseline, edge, end, point)
        reading_row["verification"] = verification
        if verification["status"] == "entered_single_scan":
            return {**result, "status": "entered", "can_enter": True,
                    "reason": "候选跨越接点，已在一份原扫内核对门槛跨越与持续时长",
                    "reading": reading_row,
                    "search_coverage": len([r for r in rows if r["reliable"]])}
        return {**result, "status": "recheck", "can_enter": False,
                "reason": "门槛跨越点与持续末点分在接点两侧，且没有一份原扫能单独证实，留待复查",
                "reading": reading_row,
                "search_coverage": len([r for r in rows if r["reliable"]])}
    why = "寻读窗没有同方向够长的可读偏转" if rows else "寻读窗没有可读的连续原扫笔段"
    return {**result, "status": "recheck", "reason": why,
            "search_coverage": sum(r["reliable"] for r in rows)}


def _verify_across(traces: dict[str, dict], scales: dict[str, PlateScale], reading: arrival.Reading,
                   baseline: float, edge: dict, end: dict, point: dict) -> dict:
    onset, confirmed_to = point["seconds"], end["seconds"]
    for scan_id, record in traces.items():
        scale = scales[scan_id]
        shift = record["_shift"]
        # 把台站时刻换回该原扫自己的纸尺累计秒后，再在该原扫笔段上核对。
        shifted_rows = [{**row, "seconds": row["seconds"] + shift} for row in record["payload"]["samples"]]
        local_wave = Wave(shifted_rows, [row["seconds"] for row in shifted_rows],
                          Wave.from_trace(record["payload"]).step_hint)
        check = verify_single_scan(local_wave, reading, baseline, onset, confirmed_to)
        if check["status"] == "confirmed_single_scan":
            home_onset = onset - shift
            return {
                "status": "entered_single_scan", "scan": scan_id,
                "scan_title": record.get("_title", scan_id),
                "onset_home_seconds": round(home_onset, 7),
                "onset_clock": scale.timestamp_at(home_onset),
                "confirmed_home_seconds": round(confirmed_to - shift, 7),
                "onset_pixel": point["pixel"],
            }
    return {"status": "split_across_junction",
            "left_scan": edge.get("scan"), "right_scan": end.get("scan")}
