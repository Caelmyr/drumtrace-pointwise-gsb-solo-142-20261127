from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import StringIO
from typing import Any

import csv

from .chronology import CalendarScope, Span, iso, sweep
from .database import Database
from .profile import Wave, continuous_blocks
from .scale import PlateScale
from .values import choice, obj, optional_real, timestamp
from .witness import validity


@dataclass(frozen=True)
class InkScope:
    calendar: CalendarScope
    trace_mode: str
    min_run: float

    @classmethod
    def read(cls, body: Any) -> InkScope:
        data = obj(body, "馆藏实墨清单")
        return cls(CalendarScope.read(data),
                   choice(data.get("trace_mode", "latest"), "选择描迹", ("latest", "reviewed")),
                   optional_real(data.get("min_run"), "最短可读秒", 0.1, 0, 3600))


def _selected_records(db: Database, scan: dict, mode: str) -> tuple[list[dict], str]:
    result = []
    id = scan["id"]
    choices = db.results(id, ("trace",), detail=True)
    if not choices:
        return result, "no_trace"
    denied = False
    outdated = 0
    confirmed = set()
    if mode == "reviewed":
        confirmed = {row["result_id"] for row in db.latest_reviews(id)
                     if row["kind"] == "trace" and row["decision"] == "confirmed"}
    for row in choices:
        if mode == "reviewed" and row["id"] not in confirmed:
            denied = True
            continue
        if not validity(db, row)["current"]:
            outdated += 1
            continue
        result.append(row)
        if mode == "latest":
            break
    state = "included" if result else "stale_trace" if outdated else "not_confirmed" if denied else "no_trace"
    return result, state


def _intervals(scan: dict, origin: datetime, record: dict, plan: InkScope) -> list[dict]:
    wave = Wave.from_trace(record["payload"])
    segments = continuous_blocks(wave.rows, wave.step_hint)
    output = []
    for block in segments:
        a, b = block[0]["seconds"], block[-1]["seconds"]
        if b <= a or b - a < plan.min_run:
            continue
        span = Span(origin + timedelta(seconds=a), origin + timedelta(seconds=b), scan["id"], a, b, scan["title"])
        saved = span.clip(plan.calendar.start, plan.calendar.stop)
        if saved is None or saved.stop - saved.start < timedelta(seconds=plan.min_run):
            continue
        first = wave.sample(saved.lower_seconds)
        last = wave.sample(saved.upper_seconds)
        if first is None or last is None:
            continue
        output.append({
            **saved.serial(), "trace": record["id"], "paper_id": record["payload"]["lane"]["name"],
            "first_pixel": first["pixel"], "last_pixel": last["pixel"],
            "positive_support": round((saved.stop - saved.start).total_seconds(), 7),
        })
    return output


def _merge_scan(runs: list[dict]) -> list[Span]:
    grouped: dict[str, list[Span]] = defaultdict(list)
    for row in runs:
        segment = Span(timestamp(row["start"], "纸墨开始"), timestamp(row["stop"], "纸墨结束"),
                       row["scan"], row["relative_start"], row["relative_stop"], row["title"])
        if segment.start < segment.stop:
            grouped[segment.scan_id].append(segment)
    output = []
    for group in grouped.values():
        ordered = sorted(group, key=lambda row: (row.start, row.stop))
        pending = ordered[0]
        for next in ordered[1:]:
            if next.start > pending.stop:
                output.append(pending)
                pending = next
            elif next.stop > pending.stop:
                pending = Span(pending.start, next.stop, pending.scan_id, pending.lower_seconds,
                               next.upper_seconds, pending.title)
        output.append(pending)
    return output


def report(db: Database, collection: str, plan: InkScope) -> dict:
    catalog = db.collection(collection)
    rows = []
    excluded = []
    for scan in db.scans(collection, latest=300):
        state = db.setting(scan["id"], "scale")
        if state is None:
            excluded.append({"scan": scan["id"], "title": scan["title"], "reason": "needs_scale"})
            continue
        scale = PlateScale.read(state["data"], scan["width"], scan["height"])
        if not scale.start:
            excluded.append({"scan": scan["id"], "title": scan["title"], "reason": "relative_clock"})
            continue
        selected, cause = _selected_records(db, scan, plan.trace_mode)
        if not selected:
            excluded.append({"scan": scan["id"], "title": scan["title"], "reason": cause})
            continue
        base = timestamp(scale.start, "原件首时")
        eligible = [run for record in selected for run in _intervals(scan, base, record, plan)]
        if eligible:
            rows.extend(eligible)
        else:
            excluded.append({"scan": scan["id"], "title": scan["title"], "reason": "no_clipped_run"})
    active = _merge_scan(rows)
    sweep_state = sweep(active, plan.calendar.start, plan.calendar.stop)
    marked = []
    for segment in sweep_state:
        need = segment["simultaneous"] == 0 and segment["length_seconds"] >= plan.calendar.min_gap
        marked.append({**segment, "recheck": need})
    readable = sum(row["length_seconds"] for row in marked if row["simultaneous"] > 0)
    multi = sum(row["length_seconds"] for row in marked if row["simultaneous"] > 1)
    same = len({row.scan_id for row in active})
    return {
        "group": catalog, "trace_mode": plan.trace_mode,
        "windows": sorted(rows, key=lambda row: (row["start"], row["stop"], row["scan"])),
        "coverage": marked, "excluded": excluded,
        "summary": {
            "readable_seconds": round(readable, 8), "same_time_multiple_sources": round(multi, 8),
            "readable_scans": same, "waiting_scans": len(excluded), "intervals": len(rows),
            "gaps": sum(row["recheck"] for row in marked),
        },
    }


def table(report: dict) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["trace", "scan", "UTC from", "UTC to", "source from X", "from Y", "source to X", "to Y", "seconds"])
    for row in report["windows"]:
        begin, end = row["first_pixel"], row["last_pixel"]
        writer.writerow([row["trace"], row["scan"], row["start"], row["stop"], begin["x"], begin["y"], end["x"],
                         end["y"], row["positive_support"]])
    return output.getvalue().encode("utf-8")
