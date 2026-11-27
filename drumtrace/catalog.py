from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import ceil, log10
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .cards import fit_line, font
from .database import Database
from .digitize import digitize, jpeg, open_raster, png, thumbnail
from .errors import Conflict, require
from .values import choice, filename, integer, obj, text

ORIGINS = {
    "scan": "馆藏平扫", "microfilm": "缩微胶卷", "photograph": "翻拍",
    "digitized_copy": "二次数字化", "synthetic": "合成练习",
}
WORK_KINDS = ("trace", "arrival", "measures", "ticks", "image-audit", "compare", "board", "band", "rectify")


def work_search(query: Any) -> dict:
    options = obj(query, "馆藏检索")
    origin = text(options.get("origin"), "扫描来源", limit=32)
    if origin:
        choice(origin, "来源", ORIGINS)
    return {
        "term": text(options.get("q"), "检索字词", limit=96), "source": origin,
        "latest": integer(options.get("limit", 180), "结果条数", 1, 300),
    }


def read_collection(body: Any) -> dict:
    value = obj(body, "馆藏组")
    return {
        "accession": text(value.get("accession"), "组登录号", required=True, limit=48),
        "name": text(value.get("name"), "组名", required=True, limit=80),
        "description": text(value.get("description"), "调阅说明", limit=1500),
        "station": text(value.get("station"), "台站标记", limit=48),
    }


def event_date(value: Any) -> str:
    datestring = text(value, "记录日期", limit=10)
    if not datestring:
        return ""
    try:
        return date.fromisoformat(datestring).isoformat()
    except ValueError as exc:
        raise Conflict("事件日期需为公历 YYYY-MM-DD") from exc


def read_scan(body: Any) -> dict:
    value = obj(body, "扫描信息")
    return {
        "title": text(value.get("title"), "扫描名", required=True, limit=96),
        "origin": choice(value.get("origin", "scan"), "来源", ORIGINS),
        "event_date": event_date(value.get("event_date")),
        "note": text(value.get("note"), "原件备注", limit=1500),
    }


@dataclass
class Catalog:
    db: Database

    def import_scan(self, body: bytes, upload_name: str, page: int, collection_id: str, metadata: Any) -> dict:
        user_meta = read_scan(metadata)
        self.db.collection(collection_id)
        existing = self.db.matching_scan(collection_id, sha256(body).hexdigest(), page)
        if existing:
            raise Conflict("同一张原扫已归入这组", scan_id=existing["id"])
        decoded = digitize(body, page)
        original = self.db.blobs.save(body)
        normalized = self.db.blobs.save(decoded.png())
        return self.db.add_scan(collection_id, {
            **decoded.metadata(), **user_meta, "original_name": filename(upload_name),
            "original_digest": original.digest, "raster_digest": normalized.digest,
        })

    def image(self, scan: dict) -> Image.Image:
        return open_raster(self.db.blobs.read(scan["raster_digest"]))

    def grid_assets(self, collection_id: str) -> dict:
        collection = self.db.collection(collection_id)
        found = self.db.scans(collection_id, latest=300)
        by_origin = Counter(scan["origin"] for scan in found)
        by_year = defaultdict(list)
        for scan in found:
            year = scan["event_date"][:4] or "日期待确认"
            by_year[year].append(scan["id"])
        layer = {
            "collection": collection,
            "scans": found, "scans_by_origin": dict(by_origin),
            "dates": [{"year": year, "count": len(ids), "scans": ids} for year, ids in sorted(by_year.items())],
        }
        return layer

    def preview(self, scan_id: str, width: int) -> bytes:
        scan = self.db.scan(scan_id)
        return jpeg(thumbnail(self.image(scan), width), quality=86)

    def original(self, scan_id: str) -> tuple[bytes, str, str]:
        scan = self.db.scan(scan_id)
        return self.db.blobs.read(scan["original_digest"]), scan["media_type"], scan["original_name"]

    def original_audit(self, scan_id: str) -> dict:
        scan = self.db.scan(scan_id)
        original = self.db.blobs.read(scan["original_digest"])
        status = sha256(original).hexdigest() == scan["original_digest"]
        if not status:
            return {"scan": scan_id, "original_match": False, "raster_match": None,
                    "reason": "original_digest_changed"}
        stored_raster = self.db.blobs.read(scan["raster_digest"])
        rerun = digitize(original, scan["page"])
        encoded = rerun.png()
        # Byte comparisons diagnose the stored derivative; pixel comparisons also work across PNG encoders.
        normalized = open_raster(stored_raster)
        same_pixels = normalized.mode == rerun.raster.mode and normalized.size == rerun.raster.size
        same_pixels = same_pixels and normalized.tobytes() == rerun.raster.tobytes()
        return {
            "scan": scan_id, "original_match": True, "pages": rerun.pages, "selected_page": rerun.page,
            "original_bytes": len(original), "detected_format": rerun.format, "profile_status": rerun.profile,
            "exif_orientation": rerun.orientation, "source_dpi": [rerun.dpi_x, rerun.dpi_y],
            "raster_match": same_pixels, "raster_storage_matches": sha256(stored_raster).hexdigest() == scan["raster_digest"],
            "encoder_bytes_match": encoded == stored_raster,
        }

    def contact(
        self, collection_id: str, selected: list[str], columns: int, labels: str,
    ) -> tuple[dict, Image.Image]:
        collection = self.db.collection(collection_id)
        require(0 < len(selected) <= 12, "接触样请选一到十二张扫描")
        require(len(set(selected)) == len(selected), "接触样不得重复同一扫描")
        rows = [self.db.scan(id) for id in selected]
        require(all(row["collection_id"] == collection_id for row in rows), "扫描不在同一个馆藏组")
        canvas = _contact_render(collection, [(row, self.image(row)) for row in rows], columns, labels)
        return {
            "collection": collection["id"], "selection": selected, "columns": columns,
            "labels": labels, "image_width": canvas.width, "image_height": canvas.height,
        }, canvas


def _contact_render(collection: dict, scans: list[tuple], columns: int, labels: str) -> Image.Image:
    cols = min(columns, len(scans))
    rows = ceil(len(scans) / cols)
    margin, gutter, heading = 34, 14, 79
    tw, th = 326, 168
    width = margin * 2 + cols * tw + (cols - 1) * gutter
    height = margin + heading + rows * th + (rows - 1) * gutter
    output = Image.new("RGB", (width, height), "#eee7d6")
    paint = ImageDraw.Draw(output)
    title, typeface = fit_line(paint, f"{collection['accession']} · Plate contact", "#163733", 25, width - 2 * margin)
    paint.text((margin, 24), title, font=typeface, fill="#163733")
    station, face = fit_line(paint, collection["station"], "#57675f", 14, width - 2 * margin)
    paint.text((margin, 56), station, font=face, fill="#57675f")
    for index, (row, original) in enumerate(scans):
        x = margin + (index % cols) * (tw + gutter)
        y = heading + (index // cols) * (th + gutter)
        paint.rounded_rectangle((x, y, x + tw, y + th), 4, fill="#fbf6e9", outline="#b9b4a2", width=1)
        shot = thumbnail(original, tw - 18)
        shot.thumbnail((tw - 18, th - 55), Image.Resampling.LANCZOS)
        left = x + (tw - shot.width) // 2
        output.paste(shot, (left, y + 6 + (th - 50 - shot.height) // 2))
        if labels == "accession":
            info = f"{row['event_date'] or 'date unknown'}   {row['original_digest'][:12]}"
        elif labels == "dimension":
            info = f"{row['width']} × {row['height']} px   /   page {row['page']}/{row['pages']}"
        else:
            info = row["original_name"]
        for i, mark in enumerate((row["title"], info)):
            display, size = fit_line(paint, mark, "#163733", 14 if i == 0 else 11, tw - 18)
            paint.text((x + 9, y + th - 38 + 16 * i), display, font=size,
                       fill="#163733" if i == 0 else "#57675f")
    return output


def load_demo(catalog: Catalog, root: Path, manifest: list[dict]) -> dict:
    demo = catalog.db.collection_by_accession("DEMO-DRUM")
    if not demo:
        try:
            demo = catalog.db.add_collection({
                "accession": "DEMO-DRUM", "name": "合成训练纸带", "station": "DT-07",
                "description": "人工合成的纸带、走时齿、深色笔迹与折损区，仅用于流程练习。",
            })
        except Conflict:
            demo = catalog.db.collection_by_accession("DEMO-DRUM")
            if demo is None:
                raise
    scan_ids = {}
    for sample in manifest:
        body = (root / sample["file"]).read_bytes()
        try:
            scan = catalog.import_scan(body, sample["file"], 1, demo["id"], {
                "title": sample["title"], "origin": "synthetic", "event_date": sample["date"], "note": sample["note"],
            })
            scan_ids[sample["file"]] = scan["id"]
        except Conflict as exc:
            if "scan_id" not in exc.details:
                raise
            scan_ids[sample["file"]] = exc.details["scan_id"]
    return {"collection": demo, "files": scan_ids, "synthetic": True}
