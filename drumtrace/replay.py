from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

from PIL import Image

from . import (arrival, bands, cards, compare, conform, cutouts, dossiers, landmarks, outline,
               paper_findings, profile, restoration, signal_review, spectrum, splice, ticks, tonal, trace)
from .database import Database, canonical
from .digitize import open_raster, png
from .errors import ArchiveError, Conflict, require
from .grid import Grid
from .scale import PlateScale
from .witness import hash_json

NON_NUMERIC = {"preview_digest", "density_digest", "pdf_digest"}


@dataclass
class Source:
    scan: dict
    image: Image.Image
    settings: dict
    paper: list[dict]

    def scale(self) -> PlateScale:
        require("scale" in self.settings, "这份存档没有标尺快照", code="snapshot_unavailable")
        return PlateScale.read(self.settings["scale"], self.scan["width"], self.scan["height"])

    def grid(self) -> Grid:
        return Grid.read(self.settings.get("grid", {}))

    def dimensions(self) -> tuple[int, int]:
        return self.scan["width"], self.scan["height"]

    @property
    def annotations(self) -> list[dict]:
        return self.paper


@dataclass
class Readback:
    values: dict
    picture: Image.Image | None = None
    secondary: Image.Image | None = None


def capture(db: Database, witness: dict, scan: dict, settings: dict[str, Any], paper: list[dict] | None):
    payload = {
        "scan": witness["scan"], "raster": witness["raster"], "original": witness["original"],
        "settings": {key: value["data"] for key, value in settings.items()},
        "paper": paper, "scan_record": scan,
    }
    body = canonical(payload).encode("utf-8")
    return db.blobs.save(body).digest


def open_snapshot(db: Database, source: dict) -> Source:
    digest = source.get("snapshot")
    if not digest:
        raise Conflict("工作早于读带快照，不能重算")
    raw = db.blobs.read(digest)
    require(sha256(raw).hexdigest() == digest, "读带快照的摘要无效", code="snapshot_changed")
    incoming = json.loads(raw)
    require(all(incoming[key] == source[key] for key in ("scan", "raster", "original")),
            "快照不对应这份工作来源", code="snapshot_wrong_source")
    settings = incoming["settings"]
    for key, metadata in source["settings"].items():
        require(key in settings and metadata["sha256"] == hash_json(settings[key]),
                "快照里的设置摘要不对应记录", code="snapshot_wrong_calibration", section=key)
    scan = incoming.get("scan_record") or db.scan(source["scan"])
    require(scan["id"] == source["scan"] and scan["raster_digest"] == source["raster"]
            and scan["original_digest"] == source["original"], "快照内的原图元数据不一致")

    image_data = db.blobs.read(source["raster"])
    require(sha256(image_data).hexdigest() == source["raster"],
            "标准扫描变化，不能用它核对旧结果", code="snapshot_raster_changed")
    return Source(scan, open_raster(image_data), settings, incoming.get("paper") or [])


def _strip_assets(data: dict) -> dict:
    return {key: value for key, value in data.items() if key not in NON_NUMERIC}


def _approx(a: Any, b: Any, location: str = "", limit: int = 16) -> list[dict]:
    drift = []

    def compare_values(first, second, path: str):
        if len(drift) >= limit:
            return
        if isinstance(first, dict) and isinstance(second, dict):
            for key in sorted(first.keys() | second.keys()):
                if key not in first or key not in second:
                    drift.append({"path": f"{path}.{key}", "state": "missing_field"})
                else:
                    compare_values(first[key], second[key], f"{path}.{key}")
        elif isinstance(first, list) and isinstance(second, list):
            if len(first) != len(second):
                drift.append({"path": path, "state": "length_changed", "archived": len(first), "computed": len(second)})
            else:
                for i, (x, y) in enumerate(zip(first, second)):
                    compare_values(x, y, f"{path}[{i}]")
        elif type(first) in (float, int) and type(second) in (float, int):
            if abs(first - second) > 1e-7 + 1e-8 * abs(first):
                drift.append({"path": path, "state": "number_changed", "archived": first, "computed": second})
        elif first != second:
            drift.append({"path": path, "state": "value_changed", "archived": first, "computed": second})

    compare_values(a, b, location or "$")
    return drift


def _paired(first: Source, second: Source, record: dict) -> Readback:
    plane = compare.Plane.read(record["payload"]["plane"])
    archive_a = (first.image, first.scale(), first.paper)
    archive_b = (second.image, second.scale(), second.paper)
    values, preview = compare.compare(plane, archive_a, archive_b)
    values["other"] = second.scan["id"]
    return Readback(values, preview)


def _trace(first: Source, data: dict) -> Readback:
    lane = trace.Lane.read(data["lane"], *first.dimensions())
    values = trace.path_trace(first.image, lane, first.grid(), first.scale(), first.paper)
    picture = trace.trace_overlay(first.image, values, cropped=True)
    return Readback(values, picture)


def _image_work(first: Source, kind: str, data: dict) -> Readback:
    image = first.image
    paper = first.paper
    dims = first.dimensions()
    settings = data.get("settings")
    if kind == "ticks":
        config = ticks.TickRequest.read(settings, *dims)
        values = ticks.inspect(image, config, first.grid(), first.scale(), paper)
        return Readback(values, ticks.overlay(image, values))
    if kind == "image-audit":
        config = conform.Audit.read(data["config"], *dims)
        values = conform.audit(image, paper, config)
        return Readback(values, conform.audit_overlay(image, values), conform.density_view(image, paper, config))
    if kind == "band":
        values, preview = bands.band_report(image, bands.Bands.read(settings, *dims), first.grid(), paper)
        return Readback(values, preview)
    if kind == "rectify":
        values, preview = bands.rectify(image, bands.Rectify.read(settings), first.scale(), paper)
        return Readback(values, preview)
    if kind == "paper-findings":
        values, preview = paper_findings.detect(image, paper, paper_findings.Detection.read(settings, *dims))
        return Readback(values, preview)
    if kind == "restoration":
        values, preview, diagnostic = restoration.develop(image, paper, restoration.Contrast.read(settings, *dims))
        return Readback(values, preview, diagnostic)
    if kind == "cutout":
        clip = cutouts.Cutout.read(settings, *dims)
        scale = first.scale() if clip.rulers == "physical" else None
        values, preview = cutouts.zoomed(image, first.scan, paper, clip, scale)
        return Readback(values, preview)
    if kind == "tonal":
        values, preview = tonal.measure(image, paper, tonal.GrayRamp.read(settings, *dims))
        return Readback(values, preview)
    if kind == "outline":
        values, preview, corrected = outline.estimate(image, paper, outline.Border.read(settings, *dims))
        return Readback(values, preview, corrected)
    if kind == "board":
        preview, values = cards.render(cards.Sheet.read(settings, *dims), first.scan, image, paper)
        return Readback(values, preview)
    raise ArchiveError("尚无这个成果的重算入口", code="replay_unavailable")


def _linked(db: Database, record: dict, first: Source, kind: str) -> Readback:
    source = record["sources"][0]
    stored = record["payload"]
    predecessor = db.result(source["linked"])
    kind_of_previous = "arrival" if kind == "dossiers" else "trace"
    require(predecessor["kind"] == kind_of_previous and predecessor["scan_id"] == first.scan["id"],
            "依存记录与原扫描不一致", code="replay_wrong_predecessor")
    traced = predecessor["payload"]
    if kind == "arrival":
        plan = arrival.Reading.read(stored["settings"])
        return Readback(arrival.pick(traced, plan, first.scale()))
    if kind == "measures":
        return Readback(profile.measurements({"window": stored["window"], "quantile": stored["absolute_quantile"]}, traced))
    if kind == "signal":
        values, preview = signal_review.process(traced, signal_review.SignalPlan.read(stored["settings"]))
        return Readback(values, preview)
    if kind == "spectrum":
        values, preview = spectrum.process(traced, spectrum.SpectrumPlan.read(stored["settings"]))
        return Readback(values, preview)
    if kind == "dossiers":
        trace_record = db.result(predecessor["sources"][0]["linked"], "trace")
        ticket = dossiers.Ticket.read(stored["settings"])
        data, art, _ = dossiers.create(first.image, first.scan, first.paper, first.scale(),
                                       trace_record["payload"], traced, ticket)
        return Readback(data, art)
    raise ArchiveError("未知的依存结果", code="replay_unavailable")


def _splice(db: Database, record: dict, sources: list) -> Readback:
    require(len(sources) == 2, "换片拼接缺少第二张原扫快照")
    first, second = open_snapshot(db, sources[0]), open_snapshot(db, sources[1])
    payload = record["payload"]
    trace_a = db.result(payload["first"]["trace"], "trace")
    trace_b = db.result(payload["second"]["trace"], "trace")
    plan = splice.SplicePlan.read({**payload["settings"], "second": second.scan["id"]})
    junction = payload["junction"]["station_seconds"]
    data, art = splice.build_splice(first, second, trace_a, trace_b, plan, junction)
    return Readback(data, art)


def _splice_arrival(db: Database, record: dict, first: Source) -> Readback:
    splice_record = db.result(record["sources"][0]["linked"], "splice")
    payload = splice_record["payload"]
    trace_a = db.result(payload["first"]["trace"], "trace")
    trace_b = db.result(payload["second"]["trace"], "trace")
    second = open_snapshot(db, next(row for row in splice_record["sources"]
                                    if row["scan"] == payload["second"]["scan"]))
    shift = payload["clock_offset_seconds"]
    traces = {
        trace_a["scan_id"]: {**trace_a, "_shift": 0.0, "_title": payload["first"]["title"]},
        trace_b["scan_id"]: {**trace_b, "_shift": shift, "_title": payload["second"]["title"]},
    }
    scales = {first.scan["id"]: first.scale(), second.scan["id"]: second.scale()}
    reader = arrival.Reading.read(record["payload"]["settings"])
    values = splice.pick_splice(payload["merged"], traces, scales, reader, first.scale())
    return Readback(values)


def _bootstrap(db: Database, record: dict) -> Readback:
    sources = record["sources"]
    require(bool(sources), "无来源清单可供重算")
    first = open_snapshot(db, sources[0])
    kind = record["kind"]
    if kind in ("arrival", "measures", "signal", "spectrum", "dossiers"):
        return _linked(db, record, first, kind)
    if kind == "splice-arrival":
        return _splice_arrival(db, record, first)
    if kind == "trace":
        return _trace(first, record["payload"])
    if kind in ("compare", "landmarks"):
        require(len(sources) == 2, "复扫结果缺少第二张原扫快照")
        other = open_snapshot(db, sources[1])
        if kind == "compare":
            return _paired(first, other, record)
        plan = landmarks.LandmarkPlan.read(record["payload"]["settings"], first.image.size, other.image.size)
        values, preview, diff = landmarks.report(plan, first.image, other.image, first.paper, other.paper)
        values["other"] = other.scan["id"]
        return Readback(values, preview, diff)
    if kind == "splice":
        return _splice(db, record, sources)
    return _image_work(first, kind, record["payload"])


def audit(db: Database, record: dict) -> dict:
    actual = _bootstrap(db, record)
    saved = record["payload"]
    left = _strip_assets(saved)
    right = _strip_assets(actual.values)
    discrepancy = _approx(left, right)
    pictures = []
    for field, pic in (("preview_digest", actual.picture), ("density_digest", actual.secondary)):
        if field not in saved and pic is None:
            continue
        new = sha256(png(pic)).hexdigest() if pic is not None else None
        old = saved.get(field)
        put = (old == new) if old and new else False
        pictures.append({"artifact": field.removesuffix("_digest"), "stored": old, "computed": new, "equal": put})
    dependencies = [source["linked"] for source in record["sources"] if source.get("linked")]
    return {
        "record": record["id"], "kind": record["kind"], "values_match": not discrepancy,
        "visual_match": all(row["equal"] for row in pictures),
        "differences": discrepancy, "images": pictures,
        "snapshot_digests": [row["snapshot"] for row in record["sources"]],
        "dependencies": dependencies, "pdf_comparison": "excluded_time_metadata" if "pdf_digest" in saved else None,
        "valid": not discrepancy and all(row["equal"] for row in pictures),
    }
