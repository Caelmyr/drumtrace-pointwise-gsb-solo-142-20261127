from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import PurePosixPath
from typing import Any
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import csv
import json

from .database import Database, canonical
from . import packet_index
from .errors import ArchiveError, require
from .values import choice, identifier, obj
from .witness import summarize, validity

VERSION = "drumtrace-package-1"
MAX_ARCHIVE = 80 * 1024 * 1024
MAX_UNPACK = 145 * 1024 * 1024
MAX_FILES = 150
MANIFEST = "manifest.json"
MEDIA = "application/zip"


@dataclass(frozen=True)
class Entry:
    path: str
    body: bytes
    kind: str

    def line(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "size": len(self.body), "sha256": sha256(self.body).hexdigest()}


def csv_bytes(header, data) -> bytes:
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(data)
    return out.getvalue().encode("utf-8")


def csv_of_result(result: dict) -> bytes | None:
    body = result["payload"]
    kind = result["kind"]
    if kind == "trace":
        return csv_bytes(
            ["seconds", "mm", "raw_x", "raw_y", "confidence", "evidence"],
            ((sample["seconds"], sample["mm"], sample["pixel"]["x"], sample["pixel"]["y"],
              sample["confidence"], sample["state"]) for sample in body["samples"]),
        )
    if kind == "ticks":
        return csv_bytes(
            ["stamp", "seconds", "raw_x", "raw_y", "prominence"],
            ((item["clock"], item["seconds"], item["pixel"]["x"], item["pixel"]["y"],
              item["prominence"]) for item in body["ticks"]),
        )
    if kind == "compare":
        return csv_bytes(
            ["start_seconds", "stop_seconds", "paired_fraction", "strong_difference"],
            ((item["start"], item["stop"], item["paired_fraction"], item["strong_difference"])
             for item in body["intervals"]),
        )
    if kind == "image-audit":
        return csv_bytes(
            ["row", "column", "coverage", "white_clip", "black_clip", "local_spread", "states"],
            ((item["row"], item["column"], item["observed_fraction"], item["white_clip"], item["black_clip"],
              item["spread"], ",".join(item["statuses"])) for item in body["cells"]),
        )
    if kind == "signal":
        return csv_bytes(
            ["seconds", "direction", "offset_mm", "prominence_mm", "raw_x", "raw_y"],
            ((row["seconds"], row["polarity"], row["offset_mm"], row["prominence_mm"], row["raw"]["x"],
              row["raw"]["y"]) for row in body["peaks"]),
        )
    if kind == "tonal":
        return csv_bytes(
            ["patch", "luma", "color_cast", "observed_fraction", "status"],
            ((index, row["luma"], row["cast"], row["sampled_fraction"], row["status"])
             for index, row in enumerate(body["patches"], start=1)),
        )
    if kind == "splice":
        return csv_bytes(
            ["station_seconds", "mm", "raw_x", "raw_y", "source_scan", "home_seconds", "confidence", "evidence"],
            ((sample["seconds"], sample["mm"], sample["pixel"]["x"], sample["pixel"]["y"],
              sample.get("scan", ""), sample.get("home_seconds", ""), sample["confidence"], sample["state"])
             for sample in body["merged"]["samples"]),
        )
    return None


def _json(entry: dict) -> bytes:
    return (canonical(entry) + "\n").encode("utf-8")


def _raw_extension(scan: dict) -> str:
    return {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tif", "WEBP": ".webp"}[scan["format"]]


def _source_entries(db: Database, scan: dict, source_mode: str) -> list[Entry]:
    root = f"plates/{scan['id']}"
    output = [
        Entry(f"{root}/metadata.json", _json({
            "scan": scan, "settings": db.settings(scan["id"]),
            "annotations": db.annotations(scan["id"]),
        }), "scan_metadata"),
    ]
    if source_mode == "metadata":
        return output
    raw = db.blobs.read(scan["original_digest"])
    output.append(Entry(f"{root}/original{_raw_extension(scan)}", raw, "original"))
    if source_mode == "both":
        output.append(Entry(f"{root}/normalized.png", db.blobs.read(scan["raster_digest"]), "normalized"))
    return output


def _work_entries(db: Database, row: dict) -> list[Entry]:
    root = f"work/{row['id']}"
    entries = [
        Entry(f"{root}/reading.json", _json({
            "record": row, "identity": summarize(row),
            "review": db.reviews(row["id"]), "source_state": validity(db, row),
        }), "record"),
    ]
    csv = csv_of_result(row)
    if csv is not None:
        entries.append(Entry(f"{root}/observations.csv", csv, "readings_csv"))
    for key, extension in (("preview_digest", "png"), ("pdf_digest", "pdf"), ("density_digest", "png")):
        if key in row["payload"]:
            entries.append(Entry(f"{root}/{key.removesuffix('_digest')}.{extension}",
                                 db.blobs.read(row["payload"][key]), key.removesuffix("_digest")))
    return entries


def make(db: Database, scan: dict, payload: Any) -> tuple[bytes, dict]:
    row = obj(payload, "归档附件")
    source_mode = choice(row.get("sources", "both"), "原扫留存方式", ("both", "original", "metadata"))
    selected = row.get("records", [])
    require(isinstance(selected, list) and len(selected) <= 15, "一次最多选择十五项工作成果")
    record_ids = [identifier(id, "工作成果编号") for id in selected]
    require(len(set(record_ids)) == len(record_ids), "同一成果无需归档两次")
    work = [db.result(id) for id in record_ids]
    require(all(item["scan_id"] == scan["id"] for item in work), "工作成果不属于当前扫描")
    sources = {scan["id"]: scan}
    for record in work:
        for source in record["sources"]:
            if source["scan"] not in sources:
                sources[source["scan"]] = db.scan(source["scan"])
    entries = []
    total = 0
    for plate in sources.values():
        group = _source_entries(db, plate, source_mode)
        total += sum(len(item.body) for item in group)
        require(total <= MAX_UNPACK, "原扫汇总超过 145 MiB；请改选元数据归档或减少原扫")
        entries.extend(group)
    for record in work:
        group = _work_entries(db, record)
        total += sum(len(item.body) for item in group)
        require(total <= MAX_UNPACK, "成果汇总超过 145 MiB")
        entries.extend(group)
    used_snapshots = sorted({source["snapshot"] for record in work for source in record["sources"] if source.get("snapshot")})
    for digest in used_snapshots:
        data = db.blobs.read(digest)
        total += len(data)
        require(total <= MAX_UNPACK, "原扫及读带快照超过 145 MiB")
        entries.append(Entry(f"snapshots/{digest}.json", data, "settings_snapshot"))
    require(len(entries) < MAX_FILES, "档案附件数超过验证上限")
    table = {
        "version": VERSION, "accession": scan["accession"], "primary": scan["id"],
        "source_mode": source_mode, "sources": sorted(sources), "records": record_ids,
        "entries": [entry.line() for entry in entries],
    }
    table["content_sha256"] = sha256(_json(table)).hexdigest()
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        archive.writestr(MANIFEST, _json(table))
        for entry in entries:
            archive.writestr(entry.path, entry.body)
    data = output.getvalue()
    require(len(data) <= MAX_ARCHIVE, "成包超过 80 MiB；请缩小原扫和成果")
    return data, table


def _valid_name(path: str) -> bool:
    key = PurePosixPath(path)
    return bool(path and not key.is_absolute() and path == key.as_posix() and chr(92) not in path
                and all(part not in ("", ".", "..") for part in key.parts))


def _manifest(data: bytes) -> dict:
    require(len(data) <= 120_000, "归档清单过大")
    try:
        record = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ArchiveError("无法读取归档清单") from exc
    require(isinstance(record, dict) and record.get("version") == VERSION, "归档清单版本不符")
    entries = record.get("entries")
    require(isinstance(entries, list) and 1 <= len(entries) < MAX_FILES, "归档清单条目数异常")
    declared = record.get("content_sha256")
    without_hash = {key: value for key, value in record.items() if key != "content_sha256"}
    try:
        manifest_ok = sha256(_json(without_hash)).hexdigest() == declared
    except (ValueError, TypeError, RecursionError):
        manifest_ok = False
    require(manifest_ok, "归档清单的内容摘要不符")
    names = set()
    for row in entries:
        require(isinstance(row, dict) and isinstance(row.get("path"), str) and _valid_name(row["path"]),
                "归档清单含异常路径")
        require(row["path"] != MANIFEST and row["path"] not in names, "归档清单包含重复条目")
        require(type(row.get("size")) is int and 0 <= row["size"] <= MAX_UNPACK, "归档附件大小异常")
        require(isinstance(row.get("sha256"), str) and len(row["sha256"]) == 64, "归档附件摘要异常")
        names.add(row["path"])
    return record


def _summary(info, actual: dict, archive, remaining: int) -> dict:
    name, size = info["path"], info["size"]
    base = {"path": name, "expected_size": size}
    if name not in actual:
        return {**base, "status": "missing"}
    if actual[name].file_size != size or size > remaining:
        return {**base, "status": "size_changed", "observed_size": actual[name].file_size}
    with archive.open(name) as stream:
        digest = sha256()
        while chunk := stream.read(128 * 1024):
            digest.update(chunk)
    check = digest.hexdigest()
    return {**base, "status": "ok" if check == info["sha256"] else "digest_changed",
            "observed_size": size, "actual_sha256": check}


def verify(payload: bytes) -> dict:
    require(0 < len(payload) <= MAX_ARCHIVE, "归档 ZIP 须为空间预算 80 MiB 内的文件")
    try:
        with ZipFile(BytesIO(payload)) as archive:
            entries = archive.infolist()
            require(0 < len(entries) <= MAX_FILES, "压缩包内条目数量异常")
            table = {row.filename: row for row in entries}
            require(len(table) == len(entries) and all(_valid_name(path) for path in table), "压缩包有重复或异常路径")
            require(sum(row.file_size for row in entries) <= MAX_UNPACK, "解开内容超过检查预算")
            require(MANIFEST in table and table[MANIFEST].file_size <= 120_000, "缺少有效归档清单")
            manifest = _manifest(archive.read(MANIFEST))
            remaining = MAX_UNPACK
            checks = []
            for row in manifest["entries"]:
                status = _summary(row, table, archive, remaining)
                remaining -= status.get("observed_size", 0)
                checks.append(status)
            unknown = sorted(set(table) - {row["path"] for row in checks} - {MANIFEST})
            integrity = not unknown and all(row["status"] == "ok" for row in checks)
            domain = packet_index.inspect(archive, manifest) if integrity else None
    except (BadZipFile, NotImplementedError, RuntimeError, OSError, EOFError) as exc:
        raise ArchiveError("归档压缩包不可读取", code="archive_invalid") from exc
    return {
        "version": VERSION, "accession": manifest.get("accession"), "content_sha256": manifest["content_sha256"],
        "valid": integrity and domain["valid"], "readings": domain,
        "entries": checks, "extra_files": unknown, "checked": len(checks),
    }
