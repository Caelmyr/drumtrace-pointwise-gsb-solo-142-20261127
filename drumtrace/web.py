from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
from typing import Any

from flask import Blueprint, Flask, Response, current_app, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge

from . import chronology, ink_ledger, marks, packets, witness
from .catalog import Catalog, ORIGINS, load_demo, read_collection, read_scan, work_search
from .database import Database
from .digitize import MAX_FILE, png
from .errors import ArchiveError, Missing, require
from .values import choice, identifier, integer, obj, sequence
from .workbench import TOOLS, Workbench

HOME = Path(__file__).resolve().parents[1]
api = Blueprint("api", __name__, url_prefix="/api")


def workspace() -> Workbench:
    return current_app.extensions["drumtrace"]


def document() -> dict[str, Any]:
    value = request.get_json(silent=False)
    return obj(value, "请求")


def attached(data: bytes, content_type: str, name: str, download: bool = False):
    return send_file(BytesIO(data), mimetype=content_type, as_attachment=download,
                     download_name=name, max_age=0, conditional=False)


def upload(field: str, limit: int) -> tuple[str, bytes]:
    upload = request.files.get(field)
    require(upload is not None, "请选择要上传的文件")
    body = upload.stream.read(limit + 1)
    require(0 < len(body) <= limit, f"填入的文件需要在 {limit // 1024 // 1024} MiB 内")
    return upload.filename or "scan", body


@api.get("/overview")
def overview():
    lab = workspace()
    return jsonify({"collections": lab.db.collections(), "origins": ORIGINS, "tools": TOOLS})


@api.get("/collections")
def collections():
    return jsonify(workspace().db.collections())


@api.post("/collections")
def add_collection():
    value = workspace().db.add_collection(read_collection(document()))
    return jsonify(value), 201


@api.get("/collections/<id>")
def collection(id):
    return jsonify(workspace().catalog.grid_assets(id))


@api.post("/collections/<id>/chronology")
def collection_chronology(id):
    options = chronology.CalendarScope.read(document())
    return jsonify(chronology.analyze(workspace().db, id, options))


@api.post("/collections/<id>/ink-ledger")
def ink_coverage(id):
    plan = ink_ledger.InkScope.read(document())
    return jsonify(ink_ledger.report(workspace().db, id, plan))


@api.post("/collections/<id>/ink-ledger/csv")
def ink_coverage_download(id):
    plan = ink_ledger.InkScope.read(document())
    report = ink_ledger.report(workspace().db, id, plan)
    return attached(ink_ledger.table(report), "text/csv; charset=utf-8", f"ink-ledger-{id[:8]}.csv", True)


@api.post("/collections/<id>/chronology/plot")
def collection_chronology_plot(id):
    options = chronology.CalendarScope.read(document())
    report = chronology.analyze(workspace().db, id, options)
    graph = png(chronology.draw_report(report))
    return attached(graph, "image/png", f"chronology-{id[:8]}.png", True)


@api.post("/collections/<id>/contact")
def contacts(id):
    body = document()
    selected = sequence(body.get("selected"), "选片", maximum=12, minimum=1)
    selected = [identifier(value, "选片") for value in selected]
    cols = integer(body.get("columns", 3), "接触样列数", 1, 4)
    labels = choice(body.get("labels", "accession"), "接触样说明", ("dimension", "accession", "filename"))
    outcome, output = workspace().catalog.contact(id, selected, cols, labels)
    response = attached(png(output), "image/png", f"contact-{id[:8]}.png", True)
    response.headers["X-Contact-Count"] = str(len(outcome["selection"]))
    return response


@api.get("/training-preview")
def demo_image():
    return send_from_directory(current_app.config["DEMO_ROOT"], "drum-west.png", max_age=3600)


@api.post("/demo")
def demo():
    folder = current_app.config["DEMO_ROOT"]
    samples = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    result = load_demo(workspace().catalog, folder, samples)
    return jsonify(result)


@api.get("/scans")
def scans():
    scope = request.args.get("collection") or None
    return jsonify(workspace().db.scans(scope, **work_search(request.args.to_dict())))


@api.post("/scans")
def ingest():
    name, data = upload("file", MAX_FILE)
    form = request.form.to_dict()
    collection_id = identifier(form.get("collection"), "馆藏编号")
    page = integer(form.get("page", 1), "原文件页码", 1, 4096)
    record = workspace().catalog.import_scan(data, name, page, collection_id, form)
    return jsonify(record), 201


@api.patch("/scans/<id>")
def edit_scan(id):
    body = document()
    version = integer(body.get("version"), "扫描元数据版本", 1, 2_000_000_000)
    result = workspace().db.edit_scan(id, version, read_scan(body))
    return jsonify(result)


@api.get("/scans/<id>")
def scan(id):
    return jsonify(workspace().state(id))


@api.get("/scans/<id>/thumbnail")
def scan_thumbnail(id):
    size = integer(request.args.get("size", 320), "缩略图边长", 64, 1024)
    image = workspace().catalog.preview(id, size)
    result = attached(image, "image/jpeg", f"thumbnail-{id[:8]}.jpg")
    result.cache_control.public = True
    result.cache_control.max_age = 3600
    return result


@api.get("/scans/<id>/original")
def original(id):
    data, media, name = workspace().catalog.original(id)
    return attached(data, media, name, True)


@api.get("/scans/<id>/original-audit")
def original_audit(id):
    return jsonify(workspace().catalog.original_audit(id))


@api.get("/scans/<id>/raster")
def raster(id):
    view = request.args.get("view", "original")
    size = integer(request.args.get("size", 2800), "显示尺寸", 64, 12000)
    image, summary = workspace().render(id, view, size)
    result = attached(image, "image/png", f"{view}-{id[:8]}.png", request.args.get("download") == "1")
    result.headers["X-Observed-Fraction"] = str(summary["usable_fraction"])
    if "color_suppressed_pixels" in summary:
        result.headers["X-Grid-Suppressed"] = str(summary["color_suppressed_pixels"])
    return result


@api.put("/scans/<id>/settings/<section>")
def setting(id, section):
    return jsonify(workspace().edit_settings(id, section, document()))


@api.post("/scans/<id>/scale-probe")
def point(id):
    return jsonify(workspace().point(id, document()))


@api.post("/scans/<id>/pixel-probe")
def pixel(id):
    return jsonify(workspace().sample(id, document()))


@api.post("/scans/<id>/grid-color")
def pigment(id):
    return jsonify(workspace().pigment(id, document()))


@api.post("/scans/<id>/annotations")
def mark(id):
    return jsonify(workspace().add_mark(id, document())), 201


@api.get("/scans/<id>/annotations/<note>/crop")
def mark_crop(id, note):
    lab = workspace()
    context = lab.context(id)
    image, dimensions = marks.annotation_crop(context.image, context.annotations, note)
    raw = attached(png(image), "image/png", f"paper-{note[:8]}.png", request.args.get("download") == "1")
    raw.headers["X-Paper-Excluded-Pixels"] = str(dimensions["paper_excluded_pixels"])
    return raw


@api.delete("/scans/<id>/annotations/<note>")
def remove_mark(id, note):
    workspace().db.remove_annotation(id, note)
    return Response(status=204)


@api.post("/scans/<id>/tools/<tool>")
def compute(id, tool):
    return jsonify(workspace().compute(id, tool, document())), 201


@api.post("/scans/<id>/archive")
def create_archive(id):
    data, report = workspace().packet(id, document())
    result = attached(data, "application/zip", f"drumtrace-{id[:8]}.zip", True)
    result.headers["X-Archive-Digest"] = report["content_sha256"]
    return result


@api.post("/archive/verify")
def verify_archive():
    _, data = upload("file", packets.MAX_ARCHIVE)
    return jsonify(packets.verify(data))


@api.get("/results/<id>")
def details(id):
    return jsonify(workspace().detail(id))


@api.get("/results/<id>/asset/<kind>")
def asset(id, kind):
    data, media, name = workspace().asset(id, kind)
    download = kind in {"pdf", "csv"} or request.args.get("download") == "1"
    result = attached(data, media, name, download)
    result.cache_control.private = True
    result.cache_control.max_age = 3600
    return result


@api.post("/results/<id>/replay")
def replay_result(id):
    return jsonify(workspace().replay(id))


@api.post("/results/<id>/reviews")
def review(id):
    workbench = workspace()
    item = workbench.db.result(id)
    return jsonify(witness.review(workbench.db, item, document())), 201


@api.post("/results/<id>/envelope")
def envelope(id):
    return jsonify(workspace().wave_envelope(id, document()))


@api.post("/results/<id>/landmarks-probe")
def landmarks_probe(id):
    return jsonify(workspace().landmarks_probe(id, document()))


@api.post("/results/<id>/compare-probe")
def compare_probe(id):
    return jsonify(workspace().compare_probe(id, document()))


@api.post("/results/<id>/print-check")
def print_check(id):
    _, data = upload("file", MAX_FILE)
    return jsonify(workspace().print_check(id, request.form.to_dict(), data))


def create_app(data: str | Path | None = None) -> Flask:
    archive_dir = Path(data or os.environ.get("DRUMTRACE_DATA", HOME / "runtime-data"))
    app = Flask(__name__, static_folder=str(HOME / "static"), static_url_path="/static")
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    app.config.update(MAX_CONTENT_LENGTH=packets.MAX_ARCHIVE + 1024 * 1024, DEMO_ROOT=HOME / "demo")
    app.extensions["drumtrace"] = Workbench(Database(archive_dir))
    app.register_blueprint(api)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html", max_age=0)

    @app.get("/health")
    def health():
        return jsonify(workspace().db.readiness())

    @app.errorhandler(ArchiveError)
    def report_user_error(error):
        return jsonify(error.payload()), error.status

    @app.errorhandler(RequestEntityTooLarge)
    def report_large_request(_):
        return jsonify({"error": "上传超过项目的单次文件预算", "code": "file_too_large"}), 413

    @app.errorhandler(HTTPException)
    def report_request_error(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "无法读取请求" if isinstance(error, BadRequest) else error.description,
                            "code": error.name.lower().replace(" ", "_")}), error.code
        return error

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    return app


def main():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    port = int(os.environ.get("DRUMTRACE_PORT", "18445"))
    create_app().run(host=os.environ.get("DRUMTRACE_HOST", "0.0.0.0"), port=port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
