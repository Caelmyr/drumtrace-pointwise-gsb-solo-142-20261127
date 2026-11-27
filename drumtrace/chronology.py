from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from PIL import Image, ImageDraw

from .cards import fit_line, font
from .database import Database
from .errors import require
from .scale import PlateScale
from .values import obj, optional_real, timestamp
from .witness import validity


@dataclass(frozen=True)
class CalendarScope:
    start: datetime | None
    stop: datetime | None
    min_gap: float

    @classmethod
    def read(cls, incoming: Any) -> CalendarScope:
        data = obj(incoming, "馆藏走时覆盖")
        start = timestamp(data["start"], "起始时刻") if data.get("start") else None
        stop = timestamp(data["stop"], "截止时刻") if data.get("stop") else None
        require(start is None or stop is None or stop > start, "馆藏结束时刻应晚于起始")
        gap = optional_real(data.get("min_gap"), "最短需跟进缺段", 0.25, 0, 86400)
        return cls(start, stop, gap)


@dataclass(frozen=True)
class Span:
    start: datetime
    stop: datetime
    scan_id: str
    lower_seconds: float
    upper_seconds: float
    title: str

    def clip(self, lower: datetime | None, upper: datetime | None) -> Span | None:
        start = max(self.start, lower) if lower else self.start
        stop = min(self.stop, upper) if upper else self.stop
        delta = (start - self.start).total_seconds()
        duration = (stop - self.start).total_seconds()
        if start >= stop:
            return None
        return Span(start, stop, self.scan_id, self.lower_seconds + delta, self.lower_seconds + duration, self.title)

    def serial(self) -> dict:
        return {"start": iso(self.start), "stop": iso(self.stop), "scan": self.scan_id, "title": self.title,
                "relative_start": round(self.lower_seconds, 6), "relative_stop": round(self.upper_seconds, 6)}


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def from_scale(item: dict, scale: PlateScale) -> Span | None:
    if not scale.start:
        return None
    origin = timestamp(scale.start, "原件首时")
    lo, hi = scale.anchors()[0][1], scale.anchors()[-1][1]
    return Span(origin + timedelta(seconds=lo), origin + timedelta(seconds=hi), item["id"], lo, hi, item["title"])


def collection_spans(db: Database, group: str, scope: CalendarScope) -> tuple[list[Span], list[dict]]:
    ready = []
    unknown = []
    for row in db.scans(group, latest=300):
        record = db.setting(row["id"], "scale")
        if record is None:
            unknown.append({"scan": row["id"], "title": row["title"], "reason": "needs_scale"})
            continue
        scale = PlateScale.read(record["data"], row["width"], row["height"])
        span = from_scale(row, scale)
        if span is None:
            unknown.append({"scan": row["id"], "title": row["title"], "reason": "relative_clock"})
            continue
        entered = span.clip(scope.start, scope.stop)
        if entered is not None:
            ready.append(entered)
    ready.sort(key=lambda row: (row.start, row.stop, row.scan_id))
    return ready, unknown


def sweep(raw: list[Span], lower: datetime | None, upper: datetime | None) -> list[dict]:
    if not raw and (lower is None or upper is None):
        return []
    events = []
    for specimen in raw:
        events.extend([(specimen.start, specimen.scan_id, True), (specimen.stop, specimen.scan_id, False)])
    moments = sorted({event[0] for event in events} | ({lower} if lower else set()) | ({upper} if upper else set()))
    by_clock = {}
    for when, id, open_ in events:
        by_clock.setdefault(when, []).append((id, open_))
    scanned = set()
    result = []
    for current, after in zip(moments, moments[1:]):
        for id, open_ in by_clock.get(current, ()):
            if open_:
                scanned.add(id)
            else:
                scanned.discard(id)
        seconds = (after - current).total_seconds()
        result.append({"start": iso(current), "stop": iso(after), "length_seconds": seconds,
                       "scans": sorted(scanned), "simultaneous": len(scanned)})
    return result


def _pending(db: Database, scans: list[dict]) -> dict:
    counts = Counter()
    queue = []
    for scan in scans:
        results = db.results(scan["id"], ("arrival", "splice-arrival"), detail=True)
        last = db.latest_reviews(scan["id"])
        checked = {row["result_id"]: row for row in last}
        for item in results:
            reason = None
            if not validity(db, item)["current"]:
                reason = "sources_changed"
            elif not item["payload"]["can_enter"]:
                reason = "pending_evidence"
            elif item["id"] not in checked:
                reason = "pending_review"
            elif checked[item["id"]]["decision"] != "confirmed":
                reason = checked[item["id"]]["decision"]
            if reason:
                queue.append({"result": item["id"], "scan": scan["id"], "work": item["name"], "reason": reason})
                counts[reason] += 1
            else:
                counts["confirmed"] += 1
    return {"queue": queue, "counts": dict(counts)}


def analyze(db: Database, group: str, scope: CalendarScope) -> dict:
    collection = db.collection(group)
    scans = db.scans(group, latest=300)
    ready, unknown = collection_spans(db, group, scope)
    ranges = sweep(ready, scope.start, scope.stop)
    marked = [{**row, "follow_up": row["simultaneous"] == 0 and row["length_seconds"] >= scope.min_gap} for row in ranges]
    cover = [row["length_seconds"] for row in marked if row["simultaneous"]]
    gaps = [row["length_seconds"] for row in marked if not row["simultaneous"]]
    return {
        "collection": collection,
        "spans": [row.serial() for row in ready], "unknown_clock": unknown, "continuity": marked,
        "arrival_register": _pending(db, scans),
        "summary": {
            "scans_in_catalog": len(scans), "scans_in_window": len(ready), "unplaced_scans": len(unknown),
            "covered_seconds": round(sum(cover), 6),
            "duplicate_seconds": round(sum(row["length_seconds"] for row in marked if row["simultaneous"] > 1), 6),
            "gaps_to_follow": sum(row["follow_up"] for row in marked),
            "missing_seconds": round(sum(gaps), 6),
            "median_gap_seconds": round(median(gaps), 6) if gaps else None,
        },
    }


def draw_report(data: dict) -> Image.Image:
    lanes = data["spans"][:16]
    segments = data["continuity"]
    width, line = 1180, 34
    height = 170 + max(1, len(lanes)) * line
    canvas = Image.new("RGB", (width, height), "#f9f4e5")
    paint = ImageDraw.Draw(canvas)
    paint.text((23, 22), "Collection record coverage", fill="#254738", font=font(23, True))
    station = data["collection"]
    paint.text((23, 64), f"{station['accession']}  ·  {station['station']}", fill="#537063", font=font(16))
    if not segments:
        paint.text((23, 120), "No scan has an absolute paper clock in this range.", fill="#764e3b", font=font(16))
        return canvas
    begin = timestamp(segments[0]["start"], "区间首时")
    end = timestamp(segments[-1]["stop"], "区间末时")
    duration = (end - begin).total_seconds()
    x_begin, x_end = 254, width - 34

    def x(at: str) -> float:
        t = timestamp(at, "覆盖时刻")
        return x_begin + (t - begin).total_seconds() / max(duration, .00001) * (x_end - x_begin)

    y_start = 100
    palette = {0: "#d6b27d", 1: "#8aad91"}
    for window in segments:
        a, b = x(window["start"]), x(window["stop"])
        color = palette.get(window["simultaneous"], "#3c7861")
        paint.rectangle((a, y_start, max(a+1,b), y_start+19), fill=color)
    for index, row in enumerate(lanes):
        y = 131 + line * index
        label, face = fit_line(paint, row["title"], "#4e6559", 15, x_begin - 39)
        paint.text((23, y), label, fill="#4e6559", font=face)
        paint.line((x_begin, y+16, x_end, y+16), fill="#d7d2bf")
        a, b = x(row["start"]), x(row["stop"])
        paint.rounded_rectangle((a, y+3, max(a+1,b), y+17), 3, fill="#4b826c")
    for i in range(5):
        stamp = begin + timedelta(seconds=duration * i / 4)
        at = iso(stamp)
        dx = x(at)
        paint.line((dx, height - 36, dx, height - 29), fill="#72745d")
        label = stamp.strftime("%H:%M:%S")
        paint.text((dx - 22, height - 24), label, fill="#5a6353", font=font(12))
    return canvas
