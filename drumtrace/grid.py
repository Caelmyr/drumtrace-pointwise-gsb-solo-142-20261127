from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .digitize import luminance, raster_artifact, rgb_arrays
from .errors import require
from .values import Point, choice, integer, optional_real, obj, truth

GRID_PRESETS = {"red": (186, 113, 106), "blue": (112, 146, 189), "green": (111, 171, 129)}


@dataclass(frozen=True)
class Grid:
    pigment: str
    sample: tuple[int, int, int]
    tolerance: float
    strength: float
    preserve: float
    balance: bool

    @classmethod
    def read(cls, incoming) -> Grid:
        value = obj(incoming, "退格设置")
        pigment = choice(value.get("pigment", "red"), "格线颜色", [*GRID_PRESETS, "sample", "none"])
        triple = value.get("sample", GRID_PRESETS.get(pigment, GRID_PRESETS["red"]))
        require(isinstance(triple, (list, tuple)) and len(triple) == 3, "颜色样点需有三个通道")
        sample = tuple(integer(num, "格线色", 0, 255) for num in triple)
        return cls(pigment, sample,
                   optional_real(value.get("tolerance"), "颜色容差", 0.24, 0.01, 0.85),
                   optional_real(value.get("strength"), "退格", 0.85, 0, 1),
                   optional_real(value.get("preserve"), "深墨保护", 0.36, 0, 0.85),
                   truth(value.get("balance"), "背景均衡", False))

    def serial(self) -> dict:
        return {
            "pigment": self.pigment, "sample": self.sample, "tolerance": self.tolerance,
            "strength": self.strength, "preserve": self.preserve, "balance": self.balance,
        }


def color_sample(image: Image.Image, point: Point, radius: int) -> dict:
    point.bounded(image.width, image.height)
    x, y = int(point.x), int(point.y)
    cropped = image.crop((max(0, x - radius), max(0, y - radius),
                          min(image.width, x + radius + 1), min(image.height, y + radius + 1)))
    pixels, covered = rgb_arrays(cropped)
    samples = pixels[covered]
    require(samples.size > 0, "样点内没有原扫")
    chroma = np.ptp(samples.astype(np.int16), axis=1)
    usable = samples[chroma >= np.quantile(chroma, 0.6)]
    center = np.rint(np.median(usable, axis=0)).astype(int)
    return {
        "source": point.serial(), "radius": radius, "sample": center.tolist(),
        "pixels": samples.shape[0], "chroma": int(np.ptp(center)),
        "gray_warning": bool(np.ptp(center) < 14),
    }


def chromatic_vectors(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = rgb - rgb.mean(axis=-1, keepdims=True)
    return centered, np.linalg.norm(centered, axis=-1)


def smoothstep(values: np.ndarray, begin: float, end: float) -> np.ndarray:
    x = np.clip((values - begin) / max(end - begin, 1e-6), 0, 1)
    return x * x * (3 - 2 * x)


def paper_field(gray: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    clipped = np.maximum(gray, 0.50)
    weights = gaussian_filter(valid.astype(np.float32), sigma, mode="nearest")
    total = gaussian_filter(np.where(valid, clipped, 0), sigma, mode="nearest")
    return np.where(weights > 0.03, total / np.maximum(weights, 1e-5), 0.92)


def matching(rgb: np.ndarray, settings: Grid) -> tuple[np.ndarray, np.ndarray]:
    value = rgb.astype(np.float32) / 255
    vector, strength = chromatic_vectors(value)
    target = np.array(settings.sample, dtype=np.float32) / 255
    target = target - target.mean()
    magnitude = np.linalg.norm(target)
    if settings.pigment == "none" or magnitude < 0.045:
        return np.zeros(strength.shape, dtype=np.float32), strength
    cosine = np.sum(vector * target, axis=2) / np.maximum(strength * magnitude, 1e-6)
    hues = smoothstep(cosine, 1 - settings.tolerance, 1 - 0.32 * settings.tolerance)
    return hues * smoothstep(strength, 0.033, max(0.07, 0.5 * magnitude)), strength


@dataclass(frozen=True)
class InkView:
    image: Image.Image
    ink: np.ndarray
    covered: np.ndarray
    removal: np.ndarray

    def report(self) -> dict:
        n = int(np.count_nonzero(self.covered))
        marked = int(np.count_nonzero((self.removal > 0.28) & self.covered))
        retained = int(np.count_nonzero((self.ink >= 0.4) & self.covered))
        return {
            "covered_pixels": n,
            "color_suppressed_pixels": marked,
            "remaining_dark_pixels": retained,
            "suppressed_fraction": round(marked / n, 5) if n else None,
        }


def prepare(image: Image.Image, settings: Grid) -> InkView:
    rgb, valid = rgb_arrays(image)
    gray = luminance(rgb)
    match, _ = matching(rgb, settings)
    ink_protection = smoothstep(gray, settings.preserve, settings.preserve + 0.24)
    removal = match * ink_protection * settings.strength
    sigma = max(5, min(32, min(gray.shape) / 30))
    paper = paper_field(gray, valid, sigma)
    lightened = gray + removal * np.maximum(0, paper - gray)
    neutral = lightened
    if settings.balance:
        neutral = lightened * (0.94 / np.maximum(0.5, paper))
    neutral = np.clip(neutral, 0, 1)
    working = raster_artifact(image, np.repeat(neutral[:, :, None] * 255, 3, axis=2))
    ink = np.clip((paper - lightened) / np.maximum(paper, 0.3), 0, 1)
    return InkView(working, np.where(valid, ink, 0), valid, np.where(valid, removal, 0))


def diagnostic(view: InkView) -> Image.Image:
    gray = np.asarray(view.image.convert("L"), dtype=float) / 255
    alpha = view.removal ** 0.65 * 0.8
    overlay = np.array([0.17, 0.52, 0.56])
    colored = gray[:, :, None] * (1 - alpha[:, :, None]) + overlay * alpha[:, :, None]
    return raster_artifact(view.image, colored * 255)
