from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

from .database import Database, canonical
from .errors import Conflict, require
from .values import choice, obj, text

TITLES = {
    "trace": "纸道描迹", "arrival": "到时读签", "measures": "量读",
    "ticks": "秒齿巡检", "image-audit": "扫描质检", "compare": "复扫比绘",
    "board": "裁片复核板", "band": "纸带导览", "rectify": "校正副本",
    "signal": "振幅复算", "cutout": "放大取读", "tonal": "扫描灰阶校验", "outline": "纸边取景",
    "restoration": "褪色校读", "landmarks": "刻痕套准", "spectrum": "波谱读片", "paper-findings": "纸况巡检", "dossiers": "见证卡",
    "splice": "双扫换片拼接", "splice-arrival": "拼接到时读签",
}
DECISIONS = ("confirmed", "unreadable", "return")
PAPER_KEYS = ("id", "kind", "region")


def hash_json(value: Any) -> str:
    return sha256(canonical(value).encode()).hexdigest()


def _project_marks(marks: list[dict]) -> str:
    evidence = [{key: mark[key] for key in PAPER_KEYS} for mark in marks if mark["kind"] in ("missing", "fold", "tear")]
    return hash_json(sorted(evidence, key=lambda row: row["id"]))


def source(
    scan: dict, *, settings: dict[str, dict] | None = None,
    paper: list[dict] | None = None, linked: str | None = None,
) -> dict:
    items = {}
    if settings:
        for key, row in settings.items():
            items[key] = {"revision": row["revision"], "sha256": hash_json(row["data"])}
    return {
        "scan": scan["id"], "title": scan["title"],
        "raster": scan["raster_digest"], "original": scan["original_digest"],
        "settings": items,
        "paper": _project_marks(paper) if paper is not None else None, "linked": linked,
    }


def source_check(db: Database, row: dict) -> dict:
    scan = db.scan(row["scan"])
    causes = []
    if scan["raster_digest"] != row["raster"]:
        causes.append("raster")
    if scan["original_digest"] != row["original"]:
        causes.append("original")
    for key, saved in row["settings"].items():
        live = db.setting(scan["id"], key)
        if key == "grid" and not live and saved["revision"] == 0:
            from .grid import Grid
            live = {"revision": 0, "data": Grid.read({}).serial()}
        if not live or live["revision"] != saved["revision"] or hash_json(live["data"]) != saved["sha256"]:
            causes.append(key)
    if row.get("paper") and _project_marks(db.annotations(scan["id"])) != row["paper"]:
        causes.append("paper")
    return {"scan": row["scan"], "title": scan["title"], "valid": not causes, "changed": causes}


def validity(db: Database, record: dict) -> dict:
    rows = [source_check(db, row) for row in record["sources"]]
    return {"current": all(row["valid"] for row in rows), "sources": rows}


def need_current(db: Database, record: dict):
    state = validity(db, record)
    if not state["current"]:
        raise Conflict("参考的标尺、退格或纸况已变化，请重新生成结果", sources=state["sources"])


def describe(db: Database, matches: list[dict]) -> list[dict]:
    if not matches:
        return []
    newest = {row["result_id"]: row for row in db.latest_reviews(matches[0]["scan_id"])}
    output = []
    for record in matches:
        row = {
            **record, "label": TITLES.get(record["kind"], record["kind"]),
            "validity": validity(db, record), "review": newest.get(record["id"]),
        }
        output.append(row)
    return output


def read_review(incoming: Any) -> dict[str, str]:
    row = obj(incoming, "复核")
    decision = choice(row.get("decision"), "复核结果", DECISIONS)
    return {
        "decision": decision,
        "reviewer": text(row.get("reviewer"), "复核人", required=True, limit=60),
        "reason": text(row.get("reason"), "复核备注", required=decision != "confirmed", limit=300),
    }


def review(db: Database, record: dict, body: Any) -> dict:
    candidate = read_review(body)
    if candidate["decision"] == "confirmed":
        need_current(db, record)
        require(record["kind"] not in ("arrival", "splice-arrival") or record["payload"]["can_enter"],
                "这张读签缺少可登记到时，不能确认")
    return db.review(record["id"], candidate)


def next_source(db: Database, original: dict, trace_id: str) -> list[dict]:
    rows = deepcopy(original["sources"])
    for row in rows:
        row["linked"] = trace_id
    return rows


def summarize(record: dict) -> dict:
    kind = record["kind"]
    body = record["payload"]
    if kind == "arrival":
        keys = ["settings", "reference", "reading", "status", "can_enter"]
    elif kind == "splice-arrival":
        keys = ["settings", "reference", "reading", "status", "can_enter"]
    elif kind == "splice":
        keys = ["settings", "clock_offset_seconds", "coverage", "candidate_count", "junction", "merged"]
    elif kind == "trace":
        keys = ["lane", "summary", "gaps"]
    elif kind == "compare":
        keys = ["plane", "effective_offset_seconds", "summary"]
    elif kind == "board":
        keys = ["settings", "expected_mm", "tiles", "measurement_bar"]
    elif kind == "image-audit":
        keys = ["config", "global", "watch_cells"]
    elif kind == "ticks":
        keys = ["settings", "summary"]
    elif kind in ("band", "rectify", "signal", "cutout", "tonal", "outline", "restoration", "paper-findings", "dossiers", "spectrum", "landmarks"):
        keys = ["settings", "summary"]
    else:
        keys = ["window", "minimum_mm", "maximum_mm", "observed", "peak_to_peak_mm"]
    return {
        "id": record["id"], "scan": record["scan_id"], "kind": kind, "name": record["name"],
        "assets": {key: body[key] for key in ("preview_digest", "pdf_digest") if key in body},
        "captured": record["added"], "data": {key: body.get(key) for key in keys},
        "sources": record["sources"],
    }
