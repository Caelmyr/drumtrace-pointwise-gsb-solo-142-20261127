from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from .errors import ArchiveError, require

ID = re.compile(r"^[0-9a-f]{24}$")
UTC = timezone.utc


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def obj(value: Any, name: str = "记录") -> Mapping[str, Any]:
    require(isinstance(value, dict), f"{name}需要是对象")
    return value


def text(value: Any, name: str, *, required: bool = False, limit: int = 160) -> str:
    require(value is None or isinstance(value, str), f"{name}需要是文字")
    clean = (value or "").strip()
    require(not required or bool(clean), f"请填写{name}")
    require(len(clean) <= limit, f"{name}不能超过 {limit} 字符")
    require(all(ord(letter) >= 32 or letter in "\n\t" for letter in clean), f"{name}含有控制字符")
    return clean


def integer(value: Any, name: str, low: int, high: int) -> int:
    number = real(value, name, low, high)
    require(number.is_integer(), f"{name}需要是整数")
    return int(number)


def real(value: Any, name: str, low: float | None = None,
         high: float | None = None) -> float:
    require(value is not None and not isinstance(value, bool), f"{name}需要是数字")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArchiveError(f"{name}需要是数字") from exc
    require(isfinite(number), f"{name}需要是有限数字")
    if low is not None:
        require(number >= low, f"{name}不能小于 {low}")
    if high is not None:
        require(number <= high, f"{name}不能大于 {high}")
    return number


def optional_real(value: Any, name: str, default: float, low: float,
                  high: float) -> float:
    return default if value in (None, "") else real(value, name, low, high)


def choice(value: Any, name: str, options: Iterable[str]) -> str:
    require(isinstance(value, str) and value in options, f"{name}不在可选范围内")
    return value


def truth(value: Any, name: str, default: bool = False) -> bool:
    if value is None:
        return default
    require(isinstance(value, bool), f"{name}需要为开关")
    return value


def identifier(value: Any, name: str = "编号") -> str:
    require(isinstance(value, str) and ID.fullmatch(value) is not None, f"{name}无效")
    return value


def sequence(value: Any, name: str, *, maximum: int, minimum: int = 0) -> list[Any]:
    require(isinstance(value, list), f"{name}需要是列表")
    require(minimum <= len(value) <= maximum, f"{name}需要 {minimum} 至 {maximum} 项")
    return value


def timestamp(value: Any, name: str) -> datetime:
    raw = text(value, name, required=True, limit=56)
    try:
        result = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ArchiveError(f"{name}需要 ISO 日期时间") from exc
    require(result.tzinfo is not None, f"{name}需要明确时区")
    return result.astimezone(UTC)


def decimal_units(value: Any, name: str, minimum: str, maximum: str,
                  places: str = "0.001") -> str:
    try:
        number = Decimal(str(value))
        require(number.is_finite(), f"{name}需要是有限数字")
        require(Decimal(minimum) <= number <= Decimal(maximum), f"{name}超出范围")
        return format(number.quantize(Decimal(places)), "f")
    except InvalidOperation as exc:
        raise ArchiveError(f"{name}需要是数字") from exc


def filename(value: Any, default: str = "scan") -> str:
    if not isinstance(value, str):
        return default
    leaf = Path(value.replace("\\", "/")).name
    clean = "".join(letter for letter in leaf if letter.isprintable() and letter not in "‮‭").strip()
    return clean[:120] or default


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    @classmethod
    def read(cls, value: Any, name: str = "位置") -> Point:
        incoming = obj(value, name)
        return cls(real(incoming.get("x"), f"{name} X"), real(incoming.get("y"), f"{name} Y"))

    def bounded(self, width: int, height: int, label: str = "位置") -> Point:
        require(0 <= self.x < width and 0 <= self.y < height, f"{label}超出原扫描范围")
        return self

    def serial(self) -> dict[str, float]:
        return {"x": round(self.x, 6), "y": round(self.y, 6)}


@dataclass(frozen=True)
class Interval:
    start: float
    stop: float

    @classmethod
    def read(cls, value: Any, name: str = "区间") -> Interval:
        incoming = obj(value, name)
        start = real(incoming.get("start"), f"{name}起点")
        stop = real(incoming.get("stop"), f"{name}终点")
        require(stop > start, f"{name}终点须晚于起点")
        return cls(start, stop)

    @property
    def length(self) -> float:
        return self.stop - self.start

    def intersect(self, other: Interval) -> Interval | None:
        start = max(self.start, other.start)
        stop = min(self.stop, other.stop)
        return Interval(start, stop) if stop > start else None

    def serial(self) -> dict[str, float]:
        return {"start": round(self.start, 6), "stop": round(self.stop, 6)}


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def read(cls, value: Any, width: int, height: int, *, name: str = "图框",
             minimum: int = 1) -> Box:
        incoming = obj(value, name)
        limits = {"left": width - 1, "top": height - 1, "right": width, "bottom": height}
        values = {key: integer(incoming.get(key), f"{name} {key}", 0, lim)
                  for key, lim in limits.items()}
        result = cls(**values)
        require(result.width >= minimum and result.height >= minimum, f"{name}尺寸过小")
        return result

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return self.width * self.height

    def rect(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def serial(self) -> dict[str, int]:
        return dict(zip(("left", "top", "right", "bottom"), self.rect()))
