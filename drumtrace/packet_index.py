from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from typing import Any
from zipfile import ZipFile

from .database import canonical

SHA = re.compile(r"^[0-9a-f]{64}$")
ID = re.compile(r"^[0-9a-f]{24}$")


def _id(value: Any) -> bool:
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _digest(value: Any) -> bool:
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _safe_json(archive: ZipFile, name: str, maximum: int) -> dict | None:
    if name not in archive.namelist() or archive.getinfo(name).file_size > maximum:
        return None
    try:
        data = json.loads(archive.read(name))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class Inspection:
    archive: ZipFile
    items: dict[str, dict]
    manifest: dict
    problems: list[dict] = field(default_factory=list)
    scan_rows: dict = field(default_factory=dict)
    works: dict = field(default_factory=dict)
    consistency_counts: Counter = field(default_factory=Counter)

    def flag(self, category: str, path: str, reason: str):
        if len(self.problems) < 170:
            self.problems.append({"category": category, "path": path, "reason": reason})
        self.consistency_counts[reason] += 1

    def jar(self, name: str, maximum: int, category: str) -> dict | None:
        data = _safe_json(self.archive, name, maximum)
        if data is None:
            self.flag(category, name, "invalid_json")
        return data

    def index(self) -> list[str]:
        def bounded_ids(value):
            return isinstance(value, list) and all(_id(x) for x in value) and len(set(value)) == len(value)
        sources, work = self.manifest.get("sources"), self.manifest.get("records")
        if not bounded_ids(sources):
            self.flag("index", "manifest.json", "invalid_source_set")
            sources = []
        if not bounded_ids(work):
            self.flag("index", "manifest.json", "invalid_record_set")
            work = []
        active = self.manifest.get("primary")
        if not _id(active) or active not in sources:
            self.flag("index", "manifest.json", "primary_scan_missing")
        for id in sources:
            self.read_source(id)
        for id in work:
            self.read_work(id)
        return sources

    def read_source(self, id: str):
        name = f"plates/{id}/metadata.json"
        info = self.jar(name, 500_000, "plate")
        if info is None:
            return
        row = info.get("scan")
        if not isinstance(row, dict) or row.get("id") != id:
            self.flag("plate", name, "scan_identity_changed")
            return
        if not _digest(row.get("original_digest")) or not _digest(row.get("raster_digest")):
            self.flag("plate", name, "invalid_source_digest")
        if type(row.get("page")) is not int or type(row.get("pages")) is not int or not 1 <= row["page"] <= row["pages"]:
            self.flag("plate", name, "invalid_page")
        if type(row.get("width")) is not int or type(row.get("height")) is not int or min(row["width"], row["height"]) < 16:
            self.flag("plate", name, "invalid_dimensions")
        self.scan_rows[id] = row
        self._source_attachments(id, row)

    def _source_attachments(self, id: str, row: dict):
        root = f"plates/{id}"
        mode = self.manifest.get("source_mode")
        originals = {k: v for k, v in self.items.items() if k.startswith(f"{root}/original.")}
        if mode not in ("metadata", "original", "both"):
            self.flag("index", "manifest.json", "invalid_archive_mode")
            return
        normalized = f"{root}/normalized.png"
        if mode == "metadata" and (originals or normalized in self.items):
            self.flag("plate", root, "unexpected_raster")
        if mode in ("original", "both"):
            if len(originals) != 1:
                self.flag("plate", root, "missing_or_duplicate_original")
            elif next(iter(originals.values())).get("sha256") != row.get("original_digest"):
                self.flag("plate", root, "original_not_bound")
        if mode == "both":
            if normalized not in self.items or self.items[normalized].get("sha256") != row.get("raster_digest"):
                self.flag("plate", normalized, "normalized_not_bound")
        if mode == "original" and normalized in self.items:
            self.flag("plate", normalized, "unexpected_normalized")

    def read_work(self, id: str):
        name = f"work/{id}/reading.json"
        data = self.jar(name, 15_000_000, "work")
        if data is None:
            return
        record = data.get("record")
        if not isinstance(record, dict) or record.get("id") != id:
            self.flag("work", name, "work_identity_changed")
            return
        if record.get("scan_id") != self.manifest.get("primary"):
            self.flag("work", name, "wrong_primary")
        source = record.get("sources")
        if not isinstance(source, list) or not source or not all(isinstance(row, dict) for row in source):
            self.flag("work", name, "invalid_source_rows")
            return
        body = record.get("payload")
        if not isinstance(body, dict):
            self.flag("work", name, "result_payload_missing")
            return
        self.works[id] = record
        for row in source:
            self._work_source(row, name)
        for key in ("preview", "density", "pdf"):
            checksum = body.get(key + "_digest")
            if checksum is None:
                continue
            asset = f"work/{id}/{key}.{ 'pdf' if key == 'pdf' else 'png'}"
            if asset not in self.items or self.items[asset].get("sha256") != checksum:
                self.flag("work", asset, "work_attachment_not_bound")

    def _work_source(self, row: dict, name: str):
        id = row.get("scan")
        if not _id(id) or id not in self.scan_rows:
            self.flag("work", name, "unindexed_source")
            return
        scan = self.scan_rows[id]
        if row.get("original") != scan.get("original_digest") or row.get("raster") != scan.get("raster_digest"):
            self.flag("work", name, "source_digests_disagree")
        digest = row.get("snapshot")
        if digest is None:
            return
        if not _digest(digest):
            self.flag("snapshot", name, "invalid_snapshot_digest")
            return
        path = f"snapshots/{digest}.json"
        item = self.items.get(path)
        if not item or item.get("sha256") != digest:
            self.flag("snapshot", path, "snapshot_not_bound")
            return
        snapshot = self.jar(path, 1_000_000, "snapshot")
        if snapshot is None:
            return
        if any(snapshot.get(key) != row.get(key) for key in ("scan", "raster", "original")):
            self.flag("snapshot", path, "snapshot_source_disagrees")
        assigned = snapshot.get("settings")
        expected = row.get("settings")
        if not isinstance(assigned, dict) or not isinstance(expected, dict) or expected.keys() != assigned.keys():
            self.flag("snapshot", path, "snapshot_settings_incomplete")
            return
        for key, metadata in expected.items():
            try:
                ok = isinstance(metadata, dict) and metadata.get("sha256") == sha256(canonical(assigned[key]).encode()).hexdigest()
            except (ValueError, TypeError, RecursionError):
                ok = False
            if not ok:
                self.flag("snapshot", path, "snapshot_setting_not_bound")

    def cross_reference(self):
        for id, record in self.works.items():
            for source in record["sources"]:
                linked = source.get("linked")
                if linked and (not _id(linked) or linked == id):
                    self.flag("work", f"work/{id}/reading.json", "invalid_predecessor")
                if _id(linked) and linked in self.works and self.works[linked]["scan_id"] != source["scan"]:
                    self.flag("work", f"work/{id}/reading.json", "conflicting_predecessor")
        for name in self.items:
            if name.startswith("plates/") and name.split("/")[1] not in self.scan_rows:
                self.flag("index", name, "attachment_without_scan")
            elif name.startswith("work/") and name.split("/")[1] not in self.works:
                self.flag("index", name, "attachment_without_record")

    def report(self) -> dict:
        return {
            "valid": not self.problems,
            "checked_sources": len(self.scan_rows), "checked_records": len(self.works),
            "problems": self.problems, "counts": dict(self.consistency_counts),
        }


def inspect(archive: ZipFile, manifest: dict) -> dict:
    state = Inspection(archive, {entry["path"]: entry for entry in manifest["entries"]}, manifest)
    state.index()
    state.cross_reference()
    return state.report()
