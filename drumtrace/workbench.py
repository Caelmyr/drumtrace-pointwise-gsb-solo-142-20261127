from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image

from . import (arrival, bands, cards, compare, conform, cutouts, dossiers, landmarks, marks, outline, packets,
               paper_findings, profile, replay, restoration, signal_review, spectrum, splice, ticks, tonal, trace,
               witness)
from .catalog import Catalog
from .database import Database
from .digitize import jpeg, png, thumbnail
from .errors import Missing, require
from .grid import Grid, color_sample, diagnostic, prepare
from .scale import PlateScale, read_probe
from .values import Box, Interval, Point, choice, identifier, integer, obj, real, text

IMAGE_VIEWS = ("original", "marked", "ink", "grid")
TOOLS = {
    "trace": "纸道描迹",
    "arrival": "到时读签",
    "measures": "区间量读",
    "ticks": "秒齿巡检",
    "image-audit": "扫描质检",
    "compare": "复扫比绘",
    "board": "裁片复核板",
    "band": "纸道导览",
    "rectify": "校正副本", "paper-findings": "纸况巡检", "restoration": "褪色原图校读",
    "cutout": "放大取读", "signal": "振幅复算", "dossiers": "读签见证卡",
    "tonal": "扫描灰阶校验", "outline": "纸边取景", "spectrum": "波谱读片", "landmarks": "刻痕套准",
    "splice": "双扫换片拼接", "splice-arrival": "拼接到时读签",
}
ASSET_FIELDS = {"preview": ("preview_digest", "image/png"), "density": ("density_digest", "image/png"),
                "pdf": ("pdf_digest", "application/pdf")}
RESULT_TOOLS = tuple(TOOLS)


@dataclass
class Context:
    db: Database
    scan: dict
    image: Image.Image
    annotations: list[dict]
    settings: dict[str, dict]

    def scale(self) -> PlateScale:
        current = self.settings.get("scale")
        require(current is not None, "先用三个原图位置保存纸张标尺", code="scale_required")
        return PlateScale.read(current["data"], self.scan["width"], self.scan["height"])

    def grid(self) -> Grid:
        saved = self.settings.get("grid")
        return Grid.read(saved["data"] if saved else {})

    def source(self, *, scale: bool = False, grid: bool = False, paper: bool = False) -> dict:
        selected = {}
        if scale and "scale" in self.settings:
            selected["scale"] = self.settings["scale"]
        if grid:
            selected["grid"] = self.settings.get("grid", {"revision": 0, "data": self.grid().serial()})
        paper_rows = self.annotations if paper else None
        identity = witness.source(self.scan, settings=selected, paper=paper_rows)
        identity["snapshot"] = replay.capture(self.db, identity, self.scan, selected, paper_rows)
        return identity

    def comparison_tuple(self) -> tuple:
        return self.image, self.scale(), self.annotations


@dataclass
class Computation:
    kind: str
    data: dict
    sources: list[dict]
    name: str = ""

    def include_image(self, db: Database, image: Image.Image, *, field: str = "preview_digest") -> Computation:
        self.data[field] = db.blobs.save(png(image)).digest
        return self

    def include_document(self, db: Database, document: bytes) -> Computation:
        self.data["pdf_digest"] = db.blobs.save(document).digest
        return self

    def save(self, db: Database, scan_id: str, payload: dict) -> dict:
        display = text(payload.get("name"), "成果名", limit=100) or self.name or TOOLS[self.kind]
        return db.add_result(scan_id, self.kind, display, self.data, self.sources)


class Workbench:
    def __init__(self, db: Database):
        self.db = db
        self.catalog = Catalog(db)

    def context(self, scan_id: str) -> Context:
        scan = self.db.scan(scan_id)
        settings = self.db.settings(scan_id)
        annotations = self.db.annotations(scan_id)
        return Context(self.db, scan, self.catalog.image(scan), annotations, settings)

    def state(self, scan_id: str) -> dict:
        context = self.context(scan_id)
        body = {
            "scan": context.scan,
            "settings": context.settings,
            "annotations": context.annotations,
            "paper": marks.mark_summary(context.annotations, context.image),
            "results": witness.describe(self.db, self.db.results(scan_id)),
            "suggested_scale": PlateScale.suggest(context.scan["width"], context.scan["height"],
                                                  context.scan["dpi_y"]).serial(),
            "suggested_grid": Grid.read({}).serial(),
        }
        return body

    def edit_settings(self, scan_id: str, section: str, body: Any) -> dict:
        incoming = obj(body, "保存设置")
        scan = self.db.scan(scan_id)
        revision = incoming.get("revision")
        expected = integer(revision, "当前版本", 0, 2_000_000_000) if revision is not None else None
        data = incoming.get("data")
        if section == "scale":
            prepared = PlateScale.read(data, scan["width"], scan["height"])
            saved = self.db.set(scan_id, section, prepared.serial(), expected)
            return {**saved, "summary": prepared.summary()}
        if section == "grid":
            prepared = Grid.read(data)
            return self.db.set(scan_id, section, prepared.serial(), expected)
        raise Missing("设置", section)

    def point(self, scan_id: str, body: Any) -> dict:
        context = self.context(scan_id)
        return read_probe(body, context.scale(), context.scan["width"], context.scan["height"])

    def sample(self, scan_id: str, body: Any) -> dict:
        value = obj(body, "原像素点读")
        context = self.context(scan_id)
        scale = context.scale() if "scale" in context.settings else None
        return conform.sample_point(context.image, Point.read(value), integer(value.get("radius", 3), "样点半径", 0, 32),
                                    context.annotations, scale)

    def pigment(self, scan_id: str, body: Any) -> dict:
        value = obj(body, "纸格颜色取样")
        context = self.context(scan_id)
        return color_sample(context.image, Point.read(value), integer(value.get("radius", 2), "样点半径", 0, 20))

    def render(self, scan_id: str, layer: str, maximum: int) -> tuple[bytes, dict]:
        context = self.context(scan_id)
        choice(layer, "预览图层", IMAGE_VIEWS)
        coverage = marks.mark_summary(context.annotations, context.image)
        if layer == "original":
            image = context.image
        elif layer == "marked":
            image = marks.draw_marks(context.image, context.annotations)
        else:
            view = prepare(context.image, context.grid())
            image = view.image if layer == "ink" else diagnostic(view)
            coverage = {**coverage, **view.report()}
        if max(image.size) > maximum:
            image = thumbnail(image, maximum)
        return png(image), coverage

    def add_mark(self, scan_id: str, body: Any) -> dict:
        scan = self.db.scan(scan_id)
        return self.db.annotate(scan_id, marks.read_mark(body, scan["width"], scan["height"]))

    def saved_trace(self, current: Context, body: dict) -> dict:
        id = identifier(body.get("trace"), "所选描迹")
        record = self.db.result(id, "trace")
        require(record["scan_id"] == current.scan["id"], "请选择当前扫描的描迹")
        witness.need_current(self.db, record)
        return record

    def compute(self, scan_id: str, tool: str, payload: Any) -> dict:
        body = obj(payload, TOOLS.get(tool, "读带操作"))
        context = self.context(scan_id)
        operations = {
            "trace": self._trace, "arrival": self._arrival, "measures": self._measures,
            "ticks": self._ticks, "image-audit": self._audit, "compare": self._compare,
            "board": self._board, "band": self._bands, "rectify": self._rectify,
            "signal": self._signal, "cutout": self._cutout, "restoration": self._restore,
            "paper-findings": self._paper_findings, "tonal": self._tonal, "outline": self._outline,
            "dossiers": self._dossiers, "spectrum": self._spectrum, "landmarks": self._landmarks,
            "splice": self._splice, "splice-arrival": self._splice_arrival,
        }
        if tool not in operations:
            raise Missing("工作工具", tool)
        result = operations[tool](context, body)
        return result.save(self.db, scan_id, body)

    def _trace(self, context: Context, body: dict) -> Computation:
        lane = trace.Lane.read(body, context.scan["width"], context.scan["height"])
        result = trace.path_trace(context.image, lane, context.grid(), context.scale(), context.annotations)
        return Computation("trace", result, [context.source(scale=True, grid=True, paper=True)],
                           lane.name).include_image(self.db, trace.trace_overlay(context.image, result, cropped=True))

    def _arrival(self, context: Context, body: dict) -> Computation:
        traced = self.saved_trace(context, body)
        reader = arrival.Reading.read(body)
        looked = arrival.pick(traced["payload"], reader, context.scale())
        return Computation("arrival", looked, witness.next_source(self.db, traced, traced["id"]), reader.label)

    def _measures(self, context: Context, body: dict) -> Computation:
        traced = self.saved_trace(context, body)
        readout = profile.measurements(body, traced["payload"])
        return Computation("measures", readout, witness.next_source(self.db, traced, traced["id"]))

    def _ticks(self, context: Context, body: dict) -> Computation:
        config = ticks.TickRequest.read(body, context.scan["width"], context.scan["height"])
        report = ticks.inspect(context.image, config, context.grid(), context.scale(), context.annotations)
        return Computation("ticks", report, [context.source(scale=True, grid=True, paper=True)]).include_image(
            self.db, ticks.overlay(context.image, report))

    def _audit(self, context: Context, body: dict) -> Computation:
        config = conform.Audit.read(body, context.scan["width"], context.scan["height"])
        report = conform.audit(context.image, context.annotations, config)
        claim = Computation("image-audit", report, [context.source(paper=True)])
        claim.include_image(self.db, conform.audit_overlay(context.image, report))
        claim.include_image(self.db, conform.density_view(context.image, context.annotations, config),
                            field="density_digest")
        return claim

    def _compare(self, context: Context, body: dict) -> Computation:
        other_id = identifier(body.get("other"), "对照扫描")
        require(other_id != context.scan["id"], "请选择另一张扫描作为比绘对照")
        second = self.context(other_id)
        require(context.scan["collection_id"] == second.scan["collection_id"], "请在同一馆藏组内选对照")
        plane = compare.Plane.read(body)
        outcome, art = compare.compare(plane, context.comparison_tuple(), second.comparison_tuple())
        outcome["other"] = other_id
        return Computation("compare", outcome, [context.source(scale=True, paper=True),
                                                second.source(scale=True, paper=True)]).include_image(self.db, art)

    def _board(self, context: Context, body: dict) -> Computation:
        sheet = cards.Sheet.read(body, context.scan["width"], context.scan["height"])
        artifact, data = cards.render(sheet, context.scan, context.image, context.annotations)
        return Computation("board", data, [context.source(paper=True)], sheet.name).include_image(
            self.db, artifact).include_document(self.db, cards.to_pdf(artifact, sheet.density))

    def _bands(self, context: Context, body: dict) -> Computation:
        selection = bands.Bands.read(body, context.scan["width"], context.scan["height"])
        outcome, art = bands.band_report(context.image, selection, context.grid(), context.annotations)
        return Computation("band", outcome, [context.source(grid=True, paper=True)]).include_image(self.db, art)

    def _rectify(self, context: Context, body: dict) -> Computation:
        selection = bands.Rectify.read(body)
        output, art = bands.rectify(context.image, selection, context.scale(), context.annotations)
        return Computation("rectify", output, [context.source(scale=True, paper=True)]).include_image(self.db, art)

    def _landmarks(self, context: Context, body: dict) -> Computation:
        other_id = identifier(body.get("other"), "复扫图编号")
        require(other_id != context.scan["id"], "两张套准图应是独立的扫描")
        other = self.context(other_id)
        require(other.scan["collection_id"] == context.scan["collection_id"], "复扫图不在同一馆藏组")
        plan = landmarks.LandmarkPlan.read(body, context.image.size, other.image.size)
        data, blended, difference = landmarks.report(plan, context.image, other.image,
                                                    context.annotations, other.annotations)
        data["other"] = other_id
        result = Computation("landmarks", data, [context.source(paper=True), other.source(paper=True)])
        result.include_image(self.db, blended)
        return result.include_image(self.db, difference, field="density_digest")

    def _splice_traces(self, context: Context, body: dict) -> tuple[Context, dict, dict]:
        plan = splice.SplicePlan.read(body)
        first_trace = self.saved_trace(context, {"trace": body.get("first_trace")})
        second_context = self.context(plan.second_id)
        require(second_context.scan["collection_id"] == context.scan["collection_id"], "两张原扫需在同一馆藏组内")
        second_trace = self.db.result(identifier(body.get("second_trace"), "后一张描迹"), "trace")
        require(second_trace["scan_id"] == plan.second_id, "后一张描迹不属于所选的后一张原扫")
        witness.need_current(self.db, second_trace)
        return second_context, first_trace, second_trace

    def _splice(self, context: Context, body: dict) -> Computation:
        plan = splice.SplicePlan.read(body)
        second_context, first_trace, second_trace = self._splice_traces(context, body)
        selected = body.get("junction_seconds")
        junction = real(selected, "选定接点秒", -86400, 172800) if selected not in (None, "") else None
        data, art = splice.build_splice(context, second_context, first_trace, second_trace, plan, junction)
        sources = [context.source(scale=True, grid=True, paper=True),
                   second_context.source(scale=True, grid=True, paper=True)]
        return Computation("splice", data, sources, "双扫换片拼接").include_image(self.db, art)

    def _splice_arrival(self, context: Context, body: dict) -> Computation:
        splice_id = identifier(body.get("splice"), "换片拼接")
        record = self.db.result(splice_id, "splice")
        require(record["scan_id"] == context.scan["id"], "拼接成果不属于当前原扫")
        witness.need_current(self.db, record)
        payload = record["payload"]
        first_trace = self.db.result(payload["first"]["trace"], "trace")
        second_context = self.context(payload["second"]["scan"])
        second_trace = self.db.result(payload["second"]["trace"], "trace")
        shift = payload["clock_offset_seconds"]
        traces = {
            first_trace["scan_id"]: {**first_trace, "_shift": 0.0, "_title": payload["first"]["title"]},
            second_trace["scan_id"]: {**second_trace, "_shift": shift, "_title": payload["second"]["title"]},
        }
        scales = {context.scan["id"]: context.scale(), second_context.scan["id"]: second_context.scale()}
        reader = arrival.Reading.read(body)
        looked = splice.pick_splice(payload["merged"], traces, scales, reader, context.scale())
        sources = witness.next_source(self.db, record, splice_id)
        return Computation("splice-arrival", looked, sources, reader.label)

    def splice_probe(self, id: str, payload: Any) -> dict:
        item = self.db.result(id, "splice")
        witness.need_current(self.db, item)
        value = obj(payload, "接点回看")
        station = real(value.get("station_seconds"), "接点台站秒", -86400, 172800)
        body = item["payload"]
        require(abs(body["junction"]["station_seconds"] - station) <= 1e-6, "只支持回看当前保存的接点")
        outcome = {"station_seconds": station, "sources": {}}
        for label, side, info in (
            ("a", body["junction"]["left"], body["first"]),
            ("b", body["junction"]["right"], body["second"]),
        ):
            scale_ctx = self.context(info["scan"])
            point = Point(**side["pixel"])
            physical = marks.point_evidence(scale_ctx.image, scale_ctx.annotations, point.x, point.y, blended=True)
            outcome["sources"][label] = {
                "scan": info["scan"], "title": info["title"],
                "pixel": point.serial(), "home_seconds": side["home_seconds"],
                "mm": side["mm"], "clock": side["clock"], "status": physical["state"],
                "eligible": physical["state"] == "observed", "linked_marks": physical["masks"],
            }
        return outcome

    def landmarks_probe(self, id: str, payload: Any) -> dict:
        item = self.db.result(id, "landmarks")
        witness.need_current(self.db, item)
        main = self.context(item["scan_id"])
        other = self.context(item["payload"]["other"])
        plan = landmarks.LandmarkPlan.read(item["payload"]["settings"], main.image.size, other.image.size)
        point = Point.read(payload).bounded(*main.image.size)
        return landmarks.probe(plan, item["payload"], point, other.image, other.annotations)

    def _spectrum(self, context: Context, body: dict) -> Computation:
        record = self.saved_trace(context, body)
        options = spectrum.SpectrumPlan.read(body)
        data, rendering = spectrum.process(record["payload"], options)
        return Computation("spectrum", data, witness.next_source(self.db, record, record["id"])).include_image(self.db, rendering)

    def replay(self, id: str) -> dict:
        return replay.audit(self.db, self.db.result(id))

    def _signal(self, context: Context, body: dict) -> Computation:
        record = self.saved_trace(context, body)
        plan = signal_review.SignalPlan.read(body)
        analyzed, preview = signal_review.process(record["payload"], plan)
        return Computation("signal", analyzed, witness.next_source(self.db, record, record["id"])).include_image(self.db, preview)

    def _cutout(self, context: Context, body: dict) -> Computation:
        box = cutouts.Cutout.read(body, context.scan["width"], context.scan["height"])
        needs_scale = box.rulers == "physical"
        scale = context.scale() if needs_scale else None
        explanation, rendering = cutouts.zoomed(context.image, context.scan, context.annotations, box, scale)
        return Computation("cutout", explanation, [context.source(scale=needs_scale, paper=True)]).include_image(self.db, rendering)

    def _restore(self, context: Context, body: dict) -> Computation:
        selection = restoration.Contrast.read(body, context.scan["width"], context.scan["height"])
        data, image, contrast = restoration.develop(context.image, context.annotations, selection)
        state = Computation("restoration", data, [context.source(paper=True)])
        state.include_image(self.db, contrast, field="density_digest")
        return state.include_image(self.db, image)

    def _paper_findings(self, context: Context, body: dict) -> Computation:
        option = paper_findings.Detection.read(body, context.scan["width"], context.scan["height"])
        report, image = paper_findings.detect(context.image, context.annotations, option)
        return Computation("paper-findings", report, [context.source(paper=True)]).include_image(self.db, image)

    def _tonal(self, context: Context, body: dict) -> Computation:
        option = tonal.GrayRamp.read(body, context.scan["width"], context.scan["height"])
        report, image = tonal.measure(context.image, context.annotations, option)
        return Computation("tonal", report, [context.source(paper=True)]).include_image(self.db, image)

    def _outline(self, context: Context, body: dict) -> Computation:
        option = outline.Border.read(body, context.scan["width"], context.scan["height"])
        report, contour, corrected = outline.estimate(context.image, context.annotations, option)
        result = Computation("outline", report, [context.source(paper=True)]).include_image(self.db, contour)
        return result if corrected is None else result.include_image(self.db, corrected, field="density_digest")

    def _dossiers(self, context: Context, body: dict) -> Computation:
        arrival_id = identifier(body.get("arrival"), "到时读签")
        saved = self.db.result(arrival_id, "arrival")
        require(saved["scan_id"] == context.scan["id"], "读签不在当前原扫内")
        witness.need_current(self.db, saved)
        traced = self.db.result(saved["sources"][0]["linked"], "trace")
        option = dossiers.Ticket.read(body)
        report, image, pdf = dossiers.create(context.image, context.scan, context.annotations, context.scale(),
                                             traced["payload"], saved["payload"], option)
        sources = witness.next_source(self.db, saved, arrival_id)
        return Computation("dossiers", report, sources, option.name).include_image(self.db, image).include_document(self.db, pdf)

    def detail(self, id: str) -> dict:
        item = self.db.result(id)
        return {**item, "validity": witness.validity(self.db, item), "reviews": self.db.reviews(id)}

    def asset(self, id: str, kind: str) -> tuple[bytes, str, str]:
        item = self.db.result(id)
        if kind == "csv":
            body = packets.csv_of_result(item)
            if body is None:
                raise Missing("表格", id)
            return body, "text/csv; charset=utf-8", f"{item['kind']}-{id[:8]}.csv"
        if kind not in ASSET_FIELDS:
            raise Missing("导出", kind)
        key, content_type = ASSET_FIELDS[kind]
        digest = item["payload"].get(key)
        if digest is None:
            raise Missing("成果附件", kind)
        return self.db.blobs.read(digest), content_type, f"{item['kind']}-{id[:8]}.{content_type.rsplit('/', 1)[-1]}"

    def wave_envelope(self, id: str, body: Any) -> dict:
        record = self.db.result(id, "trace")
        value = obj(body, "走时缩略")
        sample = value.get("window")
        if sample is None:
            interval = profile.Wave.from_trace(record["payload"]).range
        else:
            interval = Interval.read(sample, "走时缩略范围")
        buckets = integer(value.get("buckets", 200), "列数", 10, 1200)
        return profile.envelope(record["payload"], interval, buckets)

    def compare_probe(self, id: str, body: Any) -> dict:
        item = self.db.result(id, "compare")
        witness.need_current(self.db, item)
        value = obj(body, "比绘原点读")
        plane = compare.Plane.read(item["payload"]["plane"])
        second = item["payload"]["other"]
        seconds = real(value.get("seconds"), "比绘走时", plane.time.start, plane.time.stop)
        mm = real(value.get("mm"), "比绘振幅", plane.amplitude.start, plane.amplitude.stop)
        return compare.locate(self.context(item["scan_id"]).comparison_tuple(),
                              self.context(second).comparison_tuple(), plane, seconds, mm)

    def packet(self, scan_id: str, body: Any) -> tuple[bytes, dict]:
        return packets.make(self.db, self.db.scan(scan_id), body)
