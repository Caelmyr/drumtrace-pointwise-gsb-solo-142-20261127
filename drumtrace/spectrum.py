from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, sqrt
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import detrend, find_peaks

from .cards import fit_line, font
from .errors import require
from .profile import Wave, continuous_blocks
from .values import Interval, choice, obj, optional_real


@dataclass(frozen=True)
class SpectrumPlan:
    window: Interval
    frequency: Interval
    frame_seconds: float
    overlap: float
    taper: str
    clock_step: float | None

    @classmethod
    def read(cls, body: Any) -> SpectrumPlan:
        data = obj(body, "波谱读片")
        limits = Interval.read(data.get("frequency"), "波谱频段")
        require(limits.start >= 0 and limits.stop <= 500, "频段须在 0 到 500 Hz 内")
        window = Interval.read(data.get("window"), "谱图取样")
        frame_seconds = optional_real(data.get("frame_seconds"), "窗长秒", 2, 0.05, 150)
        clock_step = data.get("clock_step")
        return cls(
            window, limits, frame_seconds, optional_real(data.get("overlap"), "复用前窗", 0.5, 0, 0.85),
            choice(data.get("taper", "hann"), "谱裙", ("hann", "blackman", "box")),
            optional_real(clock_step, "谱取样秒", 0.02, 0.0002, 10) if clock_step else None,
        )

    def serial(self) -> dict:
        return {
            "window": self.window.serial(), "frequency": self.frequency.serial(), "frame_seconds": self.frame_seconds,
            "overlap": self.overlap, "taper": self.taper, "clock_step": self.clock_step,
        }


def _taper(plan: SpectrumPlan, sample_count: int) -> np.ndarray:
    if plan.taper == "hann":
        return np.hanning(sample_count)
    if plan.taper == "blackman":
        return np.blackman(sample_count)
    return np.ones(sample_count)


def _resample(wave: Wave, region: Interval, step: float) -> list[dict]:
    usable = wave.within(region)
    selected = continuous_blocks(usable, wave.step_hint)
    output = []
    for block in selected:
        if len(block) < 5:
            continue
        a, b = block[0]["seconds"], block[-1]["seconds"]
        start = ceil((a - region.start) / step - 1e-8)
        stop = floor((b - region.start) / step + 1e-8)
        axis = region.start + np.arange(start, stop+1) * step
        if axis.size < 5:
            continue
        current = np.array([row["seconds"] for row in block])
        amplitude = np.array([row["mm"] for row in block])
        samples = np.interp(axis, current, amplitude)
        output.append({"first": block[0], "last": block[-1], "time": axis, "samples": samples})
    return output


def _windows(reconstructed: list[dict], pack: int, hop: int, weights: np.ndarray, step: float):
    factor = step / max(1e-8, float(np.dot(weights, weights)))
    for segment_number, band in enumerate(reconstructed, start=1):
        maximum = band["time"].size - pack + 1
        for i in range(0, maximum, hop):
            a, b = i, i + pack
            wave = band["samples"][a:b]
            cleaned = detrend(wave, type="linear") * weights
            spec = np.abs(np.fft.rfft(cleaned)) ** 2 * factor
            spec[1:-1] *= 2
            if pack % 2 == 1:
                spec[-1] *= 2
            first, last = band["time"][a], band["time"][b - 1]
            yield (float(first), float(last), segment_number, spec)


def _label_power(value: float) -> float:
    return float(10 * np.log10(max(1e-13, value)))


def _discover(time_lanes: list[dict], axis: np.ndarray, selected: np.ndarray, average: np.ndarray) -> list[dict]:
    if selected.size < 3 or float(average.max()) < 1e-12:
        return []
    peaks, props = find_peaks(average, prominence=max(float(average.max()) * .08, 1e-9))
    strong = sorted(peaks, key=lambda pos: average[pos], reverse=True)[:8]
    hits = []
    for i in strong:
        col = selected[i]
        best = max(time_lanes, key=lambda item: item["power"][col])
        hits.append({
            "hertz": float(axis[col]), "mean_db": _label_power(average[i]),
            "highest_window": {"from": best["start"], "to": best["stop"], "segment": best["segment"]},
        })
    return hits


def _viz(report: dict, frames: list[dict], selected: np.ndarray, config: SpectrumPlan) -> Image.Image:
    w, h = 1040, 448
    image = Image.new("RGB", (w, h), "#f6f1e3")
    draw = ImageDraw.Draw(image)
    draw.text((22, 21), "Wave period fingerprint", font=font(26, True), fill="#23483c")
    left, top, right, bottom = 75, 86, 1004, 378
    draw.rectangle((left, top, right, bottom), fill="#e6dfc8")
    if not frames or not selected.size:
        draw.text((left, top + 14), "No continuous source window fits this scale", font=font(17), fill="#535343")
        return image
    db = np.array([10 * np.log10(np.maximum(1e-13, record["power"][selected])) for record in frames], dtype=float)
    high = float(np.quantile(db, 0.97))
    low = min(high - 14, float(np.quantile(db, 0.15)))
    denominator = max(0.1, high - low)
    region, frequency = config.window, config.frequency
    for record, power in zip(frames, db):
        x0 = left + round((record["start"] - region.start) / region.length * (right - left))
        x1 = left + round((record["stop"] - region.start) / region.length * (right - left))
        x1 = min(x1, x0 + max(4, round(report["step_seconds"] * report["hop_samples"] / region.length * (right - left))))
        for i, (value, hz) in enumerate(zip(power, report["frequency_bins"])):
            y1 = bottom - round((hz - frequency.start) / frequency.length * (bottom - top))
            next_hz = report["frequency_bins"][i+1] if i+1 < len(power) else hz + report["frequency_resolution"]
            y0 = max(top, bottom - round((next_hz - frequency.start) / frequency.length * (bottom - top)))
            light = float(np.clip((value - low) / denominator, 0, 1))
            color = (int(36 + light * 196), int(69 + light * 92), int(65 + light * 12))
            draw.rectangle((x0, min(y0,y1), max(x0+1,x1), y1), fill=color)
    for i in range(6):
        t = region.start + region.length * i / 5
        x = left + i * (right - left) / 5
        draw.line((x, bottom, x, bottom + 5), fill="#625c4c")
        draw.text((x-12, bottom+9), f"{t:.4g} s", fill="#625c4c", font=font(12))
    for i in range(5):
        hz = frequency.start + frequency.length * i / 4
        y = bottom - i * (bottom - top) / 4
        draw.line((left - 6, y, left, y), fill="#625c4c")
        draw.text((10, y - 5), f"{hz:.3g} Hz", fill="#625c4c", font=font(12))
    title, face = fit_line(draw, f"{len(frames)} windows · {len(selected)} frequency bands · preserved source gaps",
                           "#625c4c", 13, right - left)
    draw.text((left, h - 24), title, fill="#625c4c", font=face)
    return image


def process(trace: dict, options: SpectrumPlan) -> tuple[dict, Image.Image]:
    wave = Wave.from_trace(trace)
    step = options.clock_step or wave.step_hint
    require(step >= wave.step_hint / 2.5, "频谱取样密度不得大幅超过扫描原线")
    require(options.window.length / step <= 42000, "谱图取样量超过 4.2 万位置")
    count = round(options.frame_seconds / step)
    require(6 <= count <= 2400, "每个谱窗需要六到 2400 个复采样位置")
    hop = max(1, round(count * (1 - options.overlap)))
    require(options.window.length / step / hop <= 760, "窗口过多，缩短走时或降低窗重合")
    freqs = np.fft.rfftfreq(count, step)
    subset = np.flatnonzero((freqs >= options.frequency.start - 1e-9) & (freqs <= options.frequency.stop + 1e-9))
    require(subset.size > 0, "给定频段没有离散频率格，请加宽频段或增大窗长")
    blocks = _resample(wave, options.window, step)
    items = [{"start": a, "stop": b, "segment": segment, "power": power}
             for a, b, segment, power in _windows(blocks, count, hop, _taper(options, count), step)]
    mean = np.mean([row["power"][subset] for row in items], axis=0) if items else np.zeros(subset.shape)
    peak = _discover(items, freqs, subset, mean)
    data = {
        "settings": options.serial(), "step_seconds": step, "hop_samples": hop,
        "frequency_resolution": 1 / (count * step), "frequency_bins": freqs[subset].tolist(),
        "mean_db": [_label_power(float(value)) for value in mean] if items else [],
        "observed_windows": [{"start": item["start"], "stop": item["stop"], "segment": item["segment"]} for item in items],
        "blocks": [{"first": item["first"]["seconds"], "last": item["last"]["seconds"],
                    "sample_positions": int(item["time"].size)} for item in blocks],
        "peaks": peak, "summary": {
            "frames": len(items), "usable_blocks": len(blocks), "frequency_cap": float(freqs[-1]),
            "main_peak_hz": peak[0]["hertz"] if peak else None,
        },
    }
    return data, _viz(data, items, subset, options)
