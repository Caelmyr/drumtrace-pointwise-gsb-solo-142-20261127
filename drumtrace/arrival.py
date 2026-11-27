from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any

from .errors import require
from .profile import Wave, continuous_blocks
from .scale import PlateScale
from .values import Interval, choice, obj, optional_real, text

PHASES = ("P", "S", "coda", "uncategorized")


@dataclass(frozen=True)
class Reading:
    station_phase: str
    quiet: Interval
    search: Interval
    threshold: float
    hold: float
    polarity: str
    label: str

    @classmethod
    def read(cls, body: Any) -> Reading:
        incoming = obj(body, "到时读签")
        quiet = Interval.read(incoming.get("quiet"), "平静窗")
        search = Interval.read(incoming.get("search"), "寻读窗")
        require(quiet.stop <= search.start, "平静窗应结束在寻读窗之前或其起点")
        return cls(
            choice(incoming.get("phase", "P"), "波段", PHASES), quiet, search,
            optional_real(incoming.get("threshold"), "偏转门槛毫米", 0.32, 0.01, 250),
            optional_real(incoming.get("hold"), "持续秒", 0.45, 0.01, 60),
            choice(incoming.get("polarity", "either"), "偏转方向", ("either", "up", "down")),
            text(incoming.get("label"), "登记名", limit=80) or "到时读签",
        )

    def serial(self) -> dict:
        return {"phase": self.station_phase, "quiet": self.quiet.serial(),
                "search": self.search.serial(), "threshold": self.threshold,
                "hold": self.hold, "polarity": self.polarity, "label": self.label}

    def crosses(self, offset: float) -> bool:
        if self.polarity == "up":
            return offset >= self.threshold
        if self.polarity == "down":
            return offset <= -self.threshold
        return abs(offset) >= self.threshold


def quiet_reference(wave: Wave, setting: Reading) -> dict:
    rows = wave.within(setting.quiet)
    eligible = [row for row in rows if row["reliable"]]
    enough = len(eligible) >= 3 and len(eligible) / max(1, len(rows)) >= 0.72
    if not enough:
        return {"status": "quiet_unreadable", "available": len(eligible), "samples": len(rows)}
    values = [row["mm"] for row in eligible]
    baseline = median(values)
    spread = median(abs(value - baseline) for value in values)
    return {"status": "observed", "available": len(eligible), "samples": len(rows),
            "median_mm": round(baseline, 6), "deviation_mm": round(spread, 6)}


def isolate_onset(block: list[dict], setting: Reading, baseline: float) -> tuple[int, int] | None:
    first = None
    sign = 0
    for i, point in enumerate(block):
        offset = point["mm"] - baseline
        direction = 1 if offset >= 0 else -1
        if not setting.crosses(offset):
            first = None
        elif first is None or direction != sign:
            first = i
            sign = direction
        if first is not None and point["seconds"] - block[first]["seconds"] + 1e-8 >= setting.hold:
            return first, i
    return None


def _crossing(point: dict, before: dict | None, signed_target: float) -> dict:
    if before is None or point["mm"] == before["mm"]:
        return {**point, "kind": "first_observed"}
    mix = (signed_target - before["mm"]) / (point["mm"] - before["mm"])
    if mix < 0 or mix > 1:
        return {**point, "kind": "first_observed"}
    offset = point["seconds"] - before["seconds"]
    return {
        **point, "seconds": before["seconds"] + mix * offset,
        "mm": signed_target, "kind": "between_samples",
        "pixel": {key: round(before["pixel"][key] + mix * (point["pixel"][key] - before["pixel"][key]), 5)
                  for key in ("x", "y")},
    }


def pick(trace: dict, setting: Reading, scale: PlateScale) -> dict:
    wave = Wave.from_trace(trace)
    quiet = quiet_reference(wave, setting)
    result = {"settings": setting.serial(), "reference": quiet, "reading": None, "can_enter": False}
    if quiet["status"] != "observed":
        return {**result, "status": "check_quiet", "reason": "平静窗没有足够连续可读的基线墨迹"}
    baseline = quiet["median_mm"]
    rows = wave.within(setting.search)
    blocks = continuous_blocks(rows, wave.step_hint)
    for block in blocks:
        found = isolate_onset(block, setting, baseline)
        if found:
            start, stop = found
            edge = block[start]
            signed_target = baseline + (setting.threshold if edge["mm"] > baseline else -setting.threshold)
            low = block[start - 1] if start else None
            point = _crossing(edge, low, signed_target)
            seconds = round(point["seconds"], 7)
            return {
                **result, "status": "entered", "reason": "偏转在同一连续可读笔段持续够长", "can_enter": True,
                "reading": {
                    "seconds": seconds, "clock": scale.timestamp_at(seconds), "phase": setting.station_phase,
                    "offset_mm": round(point["mm"] - baseline, 6), "mode": point["kind"],
                    "source_pixel": point["pixel"], "bracket_left": low, "bracket_right": edge,
                    "confirmed_to": block[stop]["seconds"], "confirmed_pixel": block[stop]["pixel"],
                },
                "search_coverage": len([row for row in rows if row["reliable"]]),
            }
    why = "寻读窗没有同方向够长的可读偏转" if blocks else "寻读窗没有可读的连续原扫笔段"
    return {**result, "status": "recheck", "reason": why, "search_coverage": sum(row["reliable"] for row in rows)}


