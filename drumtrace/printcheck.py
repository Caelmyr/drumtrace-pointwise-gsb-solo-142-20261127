from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, hypot
from typing import Any

from PIL import Image

from .errors import require
from .values import Point, integer, obj, real

PAGE_TOLERANCE_MM = 1.5
ARM_TOLERANCE_MM = 0.8
ARM_TOLERANCE_FRACTION = 0.005
ANGLE_TOLERANCE_DEG = 0.5
EXPECTED_ANGLE_DEG = 90.0
CHECK_LABELS = {
    "page_width": "纸宽", "page_height": "纸高",
    "arm_a": "横臂尺长", "arm_b": "纵臂尺长", "angle": "夹角",
}


@dataclass(frozen=True)
class Reading:
    paper_width_mm: float
    paper_height_mm: float
    piece: int
    vertex: Point
    arm_a_end: Point
    arm_b_end: Point

    @classmethod
    def read(cls, body: Any) -> Reading:
        value = obj(body, "印样核对")
        return cls(
            real(value.get("paper_width_mm"), "实量纸宽", 40, 1500),
            real(value.get("paper_height_mm"), "实量纸高", 40, 1500),
            integer(value.get("piece"), "核对片序", 1, 8),
            _clicked(value, "vertex", "直角顶点"),
            _clicked(value, "arm_a", "横臂端点"),
            _clicked(value, "arm_b", "纵臂端点"),
        )


def _clicked(value: Any, key: str, label: str) -> Point:
    return Point(
        real(value.get(f"{key}_x"), f"{label} X", 0, 12000),
        real(value.get(f"{key}_y"), f"{label} Y", 0, 12000),
    )


def _arm_ok(measured: float, expected: float) -> bool:
    return abs(measured - expected) <= max(ARM_TOLERANCE_MM, ARM_TOLERANCE_FRACTION * expected)


def verify(payload: dict, image: Image.Image, reading: Reading) -> dict:
    layout = payload.get("layout") or {}
    require(layout.get("kind") == "clamped_slots", "这份复核板不是夹槽排版，没有槽内直角尺可核",
            code="not_clamped_slots")
    tiles = payload.get("tiles") or []
    require(1 <= reading.piece <= len(tiles), "核对片序超出图板裁片数")
    ruler = tiles[reading.piece - 1].get("ruler")
    require(isinstance(ruler, dict), "这片裁片没有直角尺记录")
    for label, point in (("直角顶点", reading.vertex), ("横臂端点", reading.arm_a_end),
                         ("纵臂端点", reading.arm_b_end)):
        require(0 <= point.x < image.width and 0 <= point.y < image.height,
                f"{label}超出印样图像范围")
    px_per_mm_x = image.width / reading.paper_width_mm
    px_per_mm_y = image.height / reading.paper_height_mm

    def physical(point: Point) -> tuple[float, float]:
        return point.x / px_per_mm_x, point.y / px_per_mm_y

    vx, vy = physical(reading.vertex)
    ax, ay = physical(reading.arm_a_end)
    bx, by = physical(reading.arm_b_end)
    arm_a = hypot(ax - vx, ay - vy)
    arm_b = hypot(bx - vx, by - vy)
    require(arm_a > 0.2 and arm_b > 0.2, "三个对应点挤在一起，量不出尺长")
    cosine = ((ax - vx) * (bx - vx) + (ay - vy) * (by - vy)) / (arm_a * arm_b)
    angle = degrees(acos(max(-1.0, min(1.0, cosine))))
    expected_w, expected_h = payload["expected_mm"]
    checks = {
        "page_width": abs(reading.paper_width_mm - expected_w) <= PAGE_TOLERANCE_MM,
        "page_height": abs(reading.paper_height_mm - expected_h) <= PAGE_TOLERANCE_MM,
        "arm_a": _arm_ok(arm_a, ruler["arm_a_mm"]),
        "arm_b": _arm_ok(arm_b, ruler["arm_b_mm"]),
        "angle": abs(angle - EXPECTED_ANGLE_DEG) <= ANGLE_TOLERANCE_DEG,
    }
    failures = [name for name, ok in checks.items() if not ok]
    skew_only = failures == ["angle"]
    if not failures:
        note = "页幅、两段尺长与夹角都在容差内，这片可按实尺核。"
    elif skew_only:
        note = "页幅看着对、两段尺长没改，但夹角歪了：这片不能按实尺核。"
    else:
        note = "、".join(CHECK_LABELS[name] for name in failures) + " 不符，这片不能按实尺核。"
    return {
        "piece": reading.piece,
        "verdict": "actual_scale_ok" if not failures else "not_actual_scale",
        "angle_skew_only": skew_only,
        "note": note,
        "failures": failures,
        "print_pixels": [image.width, image.height],
        "measured_page_mm": [reading.paper_width_mm, reading.paper_height_mm],
        "expected_page_mm": [expected_w, expected_h],
        "page": {
            "ok": checks["page_width"] and checks["page_height"],
            "width_ok": checks["page_width"], "height_ok": checks["page_height"],
            "delta_mm": [round(reading.paper_width_mm - expected_w, 3),
                         round(reading.paper_height_mm - expected_h, 3)],
        },
        "scale": {
            "px_per_mm_x": round(px_per_mm_x, 4),
            "px_per_mm_y": round(px_per_mm_y, 4),
            "anisotropy_fraction": round(abs(px_per_mm_x - px_per_mm_y)
                                         / ((px_per_mm_x + px_per_mm_y) / 2), 6),
        },
        "arms": {
            "arm_a": {"measured_mm": round(arm_a, 3), "expected_mm": ruler["arm_a_mm"],
                      "delta_mm": round(arm_a - ruler["arm_a_mm"], 3), "ok": checks["arm_a"]},
            "arm_b": {"measured_mm": round(arm_b, 3), "expected_mm": ruler["arm_b_mm"],
                      "delta_mm": round(arm_b - ruler["arm_b_mm"], 3), "ok": checks["arm_b"]},
            "angle": {"measured_deg": round(angle, 3), "expected_deg": EXPECTED_ANGLE_DEG,
                      "delta_deg": round(angle - EXPECTED_ANGLE_DEG, 3), "ok": checks["angle"]},
        },
        "tolerances": {
            "page_mm": PAGE_TOLERANCE_MM, "arm_mm": ARM_TOLERANCE_MM,
            "arm_fraction": ARM_TOLERANCE_FRACTION, "angle_deg": ANGLE_TOLERANCE_DEG,
        },
    }
