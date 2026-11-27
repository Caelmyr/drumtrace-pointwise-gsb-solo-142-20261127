from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .digitize import luminance, raster_artifact, rgb_arrays
from .errors import require
from .marks import uncovered_mask
from .values import Box, choice, obj, optional_real, truth

CURVES = ("levels", "soft", "local")


@dataclass(frozen=True)
class Contrast:
    area: Box
    curve: str
    low_percentile: float
    high_percentile: float
    gamma: float
    intensity: float
    balance: bool
    paper_limit: float

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Contrast:
        value = obj(body, "褪色原图校读")
        box = Box.read(value.get("area"), width, height, name="校读图框", minimum=8)
        require(box.area <= 3_200_000, "校读图框最多 320 万像素")
        aim = choice(value.get("curve", "soft"), "调光曲线", CURVES)
        low = optional_real(value.get("low_percentile"), "暗端百分位", 0.7, 0, 45)
        high = optional_real(value.get("high_percentile"), "亮端百分位", 99.3, 55, 100)
        return cls(
            box, aim, low, high, optional_real(value.get("gamma"), "曲线中间调", 0.88, 0.15, 4),
            optional_real(value.get("intensity"), "校读强度", 0.75, 0, 1),
            truth(value.get("balance"), "保留原纸颜色", True),
            optional_real(value.get("paper_limit"), "白纸噪声保护", 0.6, 0, 1),
        )

    def serial(self) -> dict:
        return {
            "area": self.area.serial(), "curve": self.curve, "low_percentile": self.low_percentile,
            "high_percentile": self.high_percentile, "gamma": self.gamma, "intensity": self.intensity,
            "balance": self.balance, "paper_limit": self.paper_limit,
        }


def _masked_filter(value: np.ndarray, keep: np.ndarray, sigma: float) -> np.ndarray:
    weighted = gaussian_filter(np.where(keep, value, 0), sigma, mode="nearest")
    coverage = gaussian_filter(keep.astype(np.float32), sigma, mode="nearest")
    return np.divide(weighted, coverage, out=value.copy(), where=coverage >= 0.07)


def _soft_bound(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    inner = (x - lower) / (upper - lower)
    low = 0.1 * np.exp(np.clip(inner * 8, -45, 0))
    high = 1 - 0.1 * np.exp(np.clip((1 - inner) * 8, -45, 0))
    return np.where(inner < 0, low, np.where(inner > 1, high, inner * 0.8 + 0.1))


def _adjust(gray: np.ndarray, support: np.ndarray, config: Contrast,
            lo: float, hi: float) -> tuple[np.ndarray, dict]:
    require(hi - lo >= 0.008, "原图在选定百分位内几乎没有明暗差，宜扩大取样框")
    target = _soft_bound(gray, lo, hi)
    if config.curve == "levels":
        target = np.clip((gray - lo) / (hi - lo), 0, 1)
    elif config.curve == "local":
        sigma = max(2.2, min(42, min(gray.shape) / 32))
        vicinity = _masked_filter(gray, support, sigma=sigma)
        block = max(3, min(11, int(sigma) * 2 + 1))
        local_min = minimum_filter(np.where(support, gray, 1), size=block, mode="nearest")
        local_max = maximum_filter(np.where(support, gray, 0), size=block, mode="nearest")
        local_range = np.clip(local_max - local_min, 0, 1)
        normalized = (gray - vicinity) / np.maximum(local_range, 0.08)
        expanded = np.clip(target + 0.41 * normalized, 0, 1)
        weight = np.clip((local_range - 0.04) / 0.20, 0, 1)
        target = (1 - weight) * target + weight * expanded
    lifted = target ** config.gamma
    probable_paper = np.clip((gray - (lo + 0.55 * (hi - lo))) / (0.45 * (hi - lo)), 0, 1)
    allowed = config.intensity * (1 - config.paper_limit * probable_paper**1.6)
    shaped = np.where(support, gray * (1 - allowed) + lifted * allowed, gray)
    return shaped, {"estimated_dark": round(lo, 6), "estimated_light": round(hi, 6),
                    "paper_weight_mean": round(float(allowed[support].mean()), 6)}


def _tone_color(rgb: np.ndarray, gray: np.ndarray, adjusted: np.ndarray, maintain: bool) -> np.ndarray:
    dest = adjusted[:, :, None]
    if not maintain:
        return np.repeat(dest * 255, 3, axis=2)
    float_rgb = rgb.astype(np.float32) / 255
    denom = np.maximum(gray, 1e-6)[:, :, None]
    shrink = dest / denom
    lift_scale = (1 - dest) / np.maximum(1 - gray, 1e-6)[:, :, None]
    dark_colors = float_rgb * shrink
    light_colors = 1 - (1 - float_rgb) * lift_scale
    corrected = np.where(dest <= gray[:, :, None], dark_colors, light_colors)
    return 255 * corrected


def _quantiles(gray: np.ndarray, valid: np.ndarray) -> list[float]:
    return [float(value) for value in np.around(np.quantile(gray[valid], [0.01, 0.10, 0.50, 0.90, 0.99]), 6)]


def develop(image: Image.Image, annotations: list[dict], config: Contrast) -> tuple[dict, Image.Image, Image.Image]:
    box = config.area
    crop = image.crop(box.rect())
    rgb, covered = rgb_arrays(crop)
    blocked = uncovered_mask(image, annotations)[box.top:box.bottom, box.left:box.right]
    support = covered & ~blocked
    source_gray = luminance(rgb)
    require(int(support.sum()) >= max(20, int(source_gray.size * 0.05)), "纸况未覆盖足够原扫")
    lo, hi = np.percentile(source_gray[support], [config.low_percentile, config.high_percentile])
    adjusted, explanation = _adjust(source_gray, support, config, float(lo), float(hi))
    corrected = raster_artifact(crop, _tone_color(rgb, source_gray, adjusted, config.balance), support)
    delta = adjusted - source_gray
    color = np.repeat(source_gray[:, :, None], 3, axis=2)
    signs = np.where(delta[:, :, None] < 0, [0.18, 0.38, 0.61], [0.73, 0.39, 0.13])
    weight = np.clip(np.abs(delta)[:, :, None] * 3, 0, 0.82)
    visual = raster_artifact(crop, (color * (1 - weight) + signs * weight) * 255, support)
    return {
        "settings": config.serial(),
        "summary": {
            **explanation, "source_quantiles": _quantiles(source_gray, support),
            "output_quantiles": _quantiles(adjusted, support),
            "covered": int(support.sum()), "non_source": int(support.size - support.sum()),
            "adjusted_pixels": int((support & (np.abs(delta) > 0.02)).sum()),
            "source_shadow_fraction": round(float((source_gray[support] <= 0.025).mean()), 6),
            "output_shadow_fraction": round(float((adjusted[support] <= 0.025).mean()), 6),
        },
    }, corrected, visual
