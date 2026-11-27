from __future__ import annotations

import json
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw

DEMO = Path(__file__).resolve().parents[1] / "demo"
W, H = 1024, 360


def value(x: int, origin: int, local_random: random.Random) -> float:
    t = (x - origin) / 16
    low = 1.2 * math.sin(t * 4.7) + 0.7 * math.cos(t * 2.3)
    if t < 24.26:
        return low + local_random.uniform(-0.21, 0.21)
    if t < 25:
        return low - 20 * (t - 24.26) / 0.74
    if t < 26.1:
        return low - 20 + math.sin((t - 25) * 3) * 2
    rise = t - 26.1
    return low - 21 * math.exp(-rise / 12) * math.cos(rise * 3) + 9 * math.exp(-rise / 7) * math.sin(rise * 6)


def sheet(name: str, seed: int, missing: tuple[int, int], dark: tuple = (36, 43, 40)):
    rng = random.Random(seed)
    raster = Image.new("RGB", (W, H))
    color = []
    for y in range(H):
        for x in range(W):
            grain = rng.gauss(0, 2.1) + 3.1 * math.sin(x / 158) * math.cos(y / 66)
            stain = -12 * math.exp(-(((x - 660) / 150) ** 2 + ((y - 270) / 44) ** 2))
            color.append(tuple(min(255, max(0, int(base + grain + stain))) for base in (244, 231, 197)))
    raster.putdata(color)
    draw = ImageDraw.Draw(raster)
    left = 32 if seed == 11 else 36
    grid = (202, 141, 124) if seed != 21 else (114, 148, 177)
    for x in range(left, W - 30, 16):
        draw.line((x, 48, x, H - 39), fill=grid, width=1)
    for y in range(52, H - 31, 17):
        draw.line((30, y, W - 31, y + (0 if seed == 11 else 2)), fill=grid, width=1)
    draw.rectangle((30, 48, W - 31, H - 39), outline=grid)
    draw.text((39, 23), name + "   |   DT-07 TRAINING PLATE", fill=(75, 65, 52))
    draw.text((792, 24), "SYNTHETIC   /   1964-10-21", fill=(102, 80, 63))
    for i, x in enumerate(range(left + 16, W - 32, 16)):
        if i in (6, 38):
            continue
        amount = 10 if i % 5 else 19
        draw.line((x, 66, x, 66 + amount), fill=dark, width=3 if i % 5 else 4)
        if i % 10 == 0:
            draw.text((x - 3, 92), f"{i+1}", fill=(105, 70, 56))
    vectors = [[], []]
    compact = random.Random(81)
    for x in range(left, W - 31):
        wave = value(x, left, compact)
        shade = ((x - left) / 620) if seed == 21 else 0
        vectors[0].append((x, 173 + wave + shade))
        spur = 0.5 * wave + 4 * math.sin(x / 23.0) - 4 * math.cos(x / 102.0)
        vectors[1].append((x, 246 + spur))
    for pos, line in enumerate(vectors):
        if pos == 0 and missing:
            for chunk in (line[:missing[0]], line[missing[1]:]):
                draw.line(chunk, fill=dark, width=3)
        else:
            draw.line(line, fill=dark, width=3)
    if missing:
        x = left + missing[0]
        draw.line((x, 111, x + 7, 210), fill=(227, 198, 165), width=4)
        draw.line((x + 3, 111, x + 10, 207), fill=(199, 162, 130), width=1)
    if seed == 12:
        # 一条亮于纸底、略有弯折的细疑裂，绘制在格线之后以保持连续，供疑裂分幅练习。
        crack_x = left + 246
        points = []
        for y in range(108, 300):
            wobble = 2.5 * math.sin((y - 108) / 16.0) + (1.2 if y > 214 else 0.0)
            points.append((crack_x + wobble, y))
        draw.line(points, fill=(252, 246, 226), width=1)
        draw.line([(px + 1, py) for px, py in points], fill=(248, 240, 218), width=1)
    draw.line((42, 330, 122, 330), fill=(102, 77, 51), width=2)
    draw.text((130, 323), "5 mm", fill=(102, 77, 51))
    raster.save(DEMO / name, format="PNG", dpi=(240, 240), compress_level=8)


def main():
    rows = [
        ("drum-west.png", 11, (), (42, 40, 38), "西台站 · 标准鼓段", "合成训练纸带。上方秒齿，下面两道书写线；演示寻读范围 22 至 33 秒。"),
        ("drum-repeat.png", 12, (354, 367), (55, 47, 42), "西台站 · 复扫鼓段",
         "合成复扫。首道的 22 秒附近带折痕和短缺笔，x≈282 处有一条亮于纸底的弯折疑裂。"),
        ("drum-blue.png", 21, (698, 726), (112, 104, 80), "蓝格鼓段 · 褪色样", "合成蓝格薄纸。深笔较浅，后半段有断笔，便于检查原扫色和覆盖。"),
    ]
    for name, seed, missing, dark, _, _ in rows:
        sheet(name, seed, missing, dark)
    manifest = [
        {"file": name, "title": title, "date": "1964-10-21", "note": note}
        for name, _, _, _, title, note in rows
    ]
    (DEMO / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
