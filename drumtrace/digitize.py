from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .errors import ArchiveError, require
from .values import Box, Point, integer

ACCEPTED = {"PNG": "image/png", "JPEG": "image/jpeg", "TIFF": "image/tiff", "WEBP": "image/webp"}
MAX_FILE = 35 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_EDGE = 12_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


@dataclass
class Digitized:
    raster: Image.Image
    format: str
    media_type: str
    page: int
    pages: int
    dpi_x: float | None
    dpi_y: float | None
    profile: str
    orientation: int

    def metadata(self) -> dict:
        return {
            "format": self.format,
            "media_type": self.media_type,
            "width": self.raster.width,
            "height": self.raster.height,
            "pages": self.pages,
            "page": self.page,
            "dpi_x": self.dpi_x,
            "dpi_y": self.dpi_y,
        }

    def png(self) -> bytes:
        return png(self.raster)


def png(image: Image.Image) -> bytes:
    result = BytesIO()
    image.save(result, format="PNG", compress_level=3)
    return result.getvalue()


def jpeg(image: Image.Image, quality: int = 88) -> bytes:
    result = BytesIO()
    image.convert("RGB").save(result, format="JPEG", quality=quality, optimize=True)
    return result.getvalue()


def _dpi(info: dict) -> tuple[float | None, float | None]:
    values = info.get("dpi")
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        return None, None
    try:
        x, y = (float(value) for value in values)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return None, None
    return ((round(x, 3), round(y, 3))
            if 8 <= x <= 40_000 and 8 <= y <= 40_000 else (None, None))


def _normalize(image: Image.Image) -> tuple[Image.Image, str]:
    raw = image.info.get("icc_profile")
    if image.mode.startswith("I;16"):
        values = np.asarray(image, dtype=np.float64)
        rgb = Image.fromarray(np.rint(values / 257).astype(np.uint8)).convert("RGB")
        return rgb, "16bit-gray"
    if image.mode == "I":
        values = np.asarray(image, dtype=np.float64)
        ceiling = 65535 if float(values.max()) > 255 else 255
        scaled = np.clip(np.rint(values * 255 / ceiling), 0, 255).astype(np.uint8)
        return Image.fromarray(scaled).convert("RGB"), "integer-gray"
    alpha = None
    if "A" in image.getbands() or "transparency" in image.info:
        alpha = image.convert("RGBA").getchannel("A")
    basic = image if image.mode in {"RGB", "CMYK", "L", "LAB"} else image.convert("RGB")
    status = "mode-conversion"
    if raw:
        try:
            source = ImageCms.ImageCmsProfile(BytesIO(raw))
            dest = ImageCms.createProfile("sRGB")
            base = ImageCms.profileToProfile(basic, source, dest, outputMode="RGB")
            status = "srgb-from-icc"
        except (ImageCms.PyCMSError, OSError, ValueError, TypeError):
            base = basic.convert("RGB")
            status = "icc-fallback"
    else:
        base = basic.convert("RGB")
    if alpha is not None:
        base.putalpha(alpha)
    return base, status


def digitize(body: bytes, page: int = 1) -> Digitized:
    require(0 < len(body) <= MAX_FILE, "原文件需在 35 MiB 以内且不能为空")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(body)) as original:
                format = original.format
                require(format in ACCEPTED, "只接受 PNG、JPEG、TIFF、WebP 扫描")
                pages = getattr(original, "n_frames", 1)
                page = integer(page, "页码", 1, pages)
                original.seek(page - 1)
                width, height = original.size
                require(width >= 16 and height >= 16, "扫描小于 16×16")
                require(width * height <= MAX_PIXELS and max(width, height) <= MAX_EDGE,
                        "扫描超过 2000 万像素或最长边 12000 px")
                orientation = original.getexif().get(274, 1)
                dpi_x, dpi_y = _dpi(original.info)
                if orientation in {5, 6, 7, 8}:
                    dpi_x, dpi_y = dpi_y, dpi_x
                adjusted = ImageOps.exif_transpose(original)
                raster, profile = _normalize(adjusted)
                raster.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ArchiveError("文件解码预计超过像素预算") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError) as exc:
        raise ArchiveError("扫描无法解码", code="decode_error") from exc
    return Digitized(raster, format, ACCEPTED[format], page, pages, dpi_x, dpi_y, profile, orientation)


def open_raster(body: bytes) -> Image.Image:
    with Image.open(BytesIO(body)) as image:
        image.load()
        return image.copy()


def rgb_arrays(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    if image.mode == "RGBA":
        values = np.asarray(image, dtype=np.uint8)
        return values[:, :, :3], values[:, :, 3] >= 128
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb, np.ones(rgb.shape[:2], dtype=bool)


def evidence_mask(image: Image.Image, excluded: list[Box] | tuple[Box, ...] = ()) -> np.ndarray:
    _, coverage = rgb_arrays(image)
    coverage = coverage.copy()
    for box in excluded:
        coverage[box.top:box.bottom, box.left:box.right] = False
    return coverage


def luminance(rgb: np.ndarray) -> np.ndarray:
    work = rgb.astype(np.float32)
    return (0.2126 * work[:, :, 0] + 0.7152 * work[:, :, 1] + 0.0722 * work[:, :, 2]) / 255


def thumbnail(image: Image.Image, size: int, background: tuple = (245, 241, 227)) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((size, size), resample=Image.Resampling.LANCZOS)
    if copy.mode != "RGBA":
        return copy.convert("RGB")
    canvas = Image.new("RGB", copy.size, background)
    canvas.paste(copy, (0, 0), copy.getchannel("A"))
    return canvas


def patch_rgb(image: Image.Image, point: Point, radius: int) -> tuple[Box, np.ndarray, np.ndarray]:
    point.bounded(image.width, image.height)
    x, y = int(point.x), int(point.y)
    box = Box(max(0, x - radius), max(0, y - radius),
              min(image.width, x + radius + 1), min(image.height, y + radius + 1))
    rgb, coverage = rgb_arrays(image.crop(box.rect()))
    return box, rgb, coverage


def raster_artifact(image: Image.Image, data: np.ndarray, mask: np.ndarray | None = None) -> Image.Image:
    require(data.ndim == 3 and data.shape[2] == 3, "处理图的色彩通道无效")
    data = np.clip(np.rint(data), 0, 255).astype(np.uint8)
    output = Image.fromarray(data)
    if mask is not None:
        output.putalpha(Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)))
    elif image.mode == "RGBA":
        output.putalpha(image.getchannel("A"))
    return output
