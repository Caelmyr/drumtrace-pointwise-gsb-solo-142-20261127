from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import secrets
import sqlite3
import tempfile
from typing import Any, Iterator, Sequence

from .errors import Conflict, Missing, require
from .values import identifier, utc_now


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    accession TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    station TEXT NOT NULL,
    added TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(id),
    title TEXT NOT NULL,
    origin TEXT NOT NULL,
    event_date TEXT NOT NULL,
    note TEXT NOT NULL,
    original_name TEXT NOT NULL,
    format TEXT NOT NULL,
    media_type TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    pages INTEGER NOT NULL,
    page INTEGER NOT NULL,
    original_digest TEXT NOT NULL,
    raster_digest TEXT NOT NULL,
    dpi_x REAL,
    dpi_y REAL,
    version INTEGER NOT NULL DEFAULT 1,
    added TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS scans_original_page ON scans(collection_id, original_digest, page);
CREATE INDEX IF NOT EXISTS scans_by_collection ON scans(collection_id, event_date, id);
CREATE TABLE IF NOT EXISTS settings (
    scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    data TEXT NOT NULL,
    revision INTEGER NOT NULL,
    changed TEXT NOT NULL,
    PRIMARY KEY (scan_id, section)
);
CREATE TABLE IF NOT EXISTS results (
    id TEXT PRIMARY KEY,
    scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    payload TEXT NOT NULL,
    sources TEXT NOT NULL,
    revision INTEGER NOT NULL,
    added TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS results_by_scan ON results(scan_id, kind, added, id);
CREATE TABLE IF NOT EXISTS annotations (
    id TEXT PRIMARY KEY,
    scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    region TEXT NOT NULL,
    notes TEXT NOT NULL,
    added TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS annotations_by_scan ON annotations(scan_id, kind, added, id);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    decision TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL,
    added TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_by_result ON reviews(result_id, added, id);
"""


def key() -> str:
    return secrets.token_hex(12)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def decode(row: sqlite3.Row | None, *encoded: str) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    for field in encoded:
        result[field] = json.loads(result[field])
    return result


@dataclass(frozen=True)
class Blob:
    digest: str
    path: Path
    bytes: int


class Blobs:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, digest: str) -> Path:
        require(len(digest) == 64 and all(char in "abcdef0123456789" for char in digest), "原件摘要无效")
        return self.root / digest[:2] / digest

    def save(self, body: bytes) -> Blob:
        digest = sha256(body).hexdigest()
        path = self.path(digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                candidate = Path(temp.name)
                try:
                    temp.write(body)
                    temp.flush()
                    os.fsync(temp.fileno())
                    os.replace(candidate, path)
                finally:
                    candidate.unlink(missing_ok=True)
        return Blob(digest, path, len(body))

    def read(self, digest: str) -> bytes:
        path = self.path(digest)
        if not path.is_file():
            raise Missing("图像附件", digest)
        return path.read_bytes()


class Database:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.file = root / "archive.sqlite"
        self.blobs = Blobs(root / "objects")
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.file, timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            if write:
                connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def readiness(self) -> dict[str, Any]:
        with self.connect() as db:
            count = db.execute("SELECT count(*) FROM collections").fetchone()[0]
        return {"status": "ok", "collections": count}

    def collections(self) -> list[dict[str, Any]]:
        sql = """
            SELECT c.*, COUNT(s.id) AS scans
            FROM collections c LEFT JOIN scans s ON c.id = s.collection_id
            GROUP BY c.id ORDER BY c.accession COLLATE NOCASE, c.id
        """
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql)]

    def collection(self, id: str) -> dict[str, Any]:
        identifier(id)
        with self.connect() as db:
            row = db.execute("SELECT * FROM collections WHERE id = ?", (id,)).fetchone()
        if row is None:
            raise Missing("馆藏组", id)
        return dict(row)

    def add_collection(self, record: dict[str, str]) -> dict[str, Any]:
        result = {"id": key(), **record, "added": utc_now()}
        try:
            with self.connect(write=True) as db:
                db.execute("""INSERT INTO collections(id, accession, name, description, station, added)
                              VALUES(:id, :accession, :name, :description, :station, :added)""", result)
        except sqlite3.IntegrityError as exc:
            raise Conflict("同一个登录号已在馆藏中", accession=result["accession"]) from exc
        return result

    def collection_by_accession(self, accession: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return decode(db.execute("SELECT * FROM collections WHERE accession = ?", (accession,)).fetchone())

    def scans(self, collection_id: str | None = None, *, term: str = "", source: str = "",
              latest: int = 180) -> list[dict[str, Any]]:
        where = []
        args: list[Any] = []
        if collection_id:
            identifier(collection_id, "馆藏编号")
            where.append("s.collection_id = ?")
            args.append(collection_id)
        if term:
            term = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("(s.title LIKE ? ESCAPE '\\' OR c.accession LIKE ? ESCAPE '\\' OR s.note LIKE ? ESCAPE '\\')")
            args += [f"%{term}%"] * 3
        if source:
            where.append("s.origin = ?")
            args.append(source)
        constraint = " WHERE " + " AND ".join(where) if where else ""
        sql = ("SELECT s.*, c.accession, c.station, c.name AS collection_name "
               "FROM scans s JOIN collections c ON s.collection_id = c.id"
               + constraint + " ORDER BY s.event_date DESC, s.added DESC, s.id LIMIT ?")
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, (*args, latest))]

    def scan(self, id: str, db: sqlite3.Connection | None = None) -> dict[str, Any]:
        identifier(id, "扫描编号")
        if db is None:
            with self.connect() as connection:
                return self.scan(id, connection)
        row = db.execute(
            "SELECT s.*, c.station, c.accession FROM scans s JOIN collections c ON s.collection_id=c.id WHERE s.id = ?",
            (id,),
        ).fetchone()
        if row is None:
            raise Missing("扫描", id)
        return dict(row)

    def add_scan(self, collection_id: str, record: dict[str, Any]) -> dict[str, Any]:
        self.collection(collection_id)
        result = {"id": key(), "collection_id": collection_id, **record, "added": utc_now()}
        with self.connect(write=True) as db:
            existing = db.execute("SELECT id FROM scans WHERE collection_id=? AND original_digest=? AND page=?",
                                  (collection_id, result["original_digest"], result["page"])).fetchone()
            if existing:
                raise Conflict("同一张原扫已归入这组", scan_id=existing["id"])
            db.execute("""
                INSERT INTO scans(id, collection_id, title, origin, event_date, note, original_name,
                    format, media_type, width, height, pages, page, original_digest, raster_digest, dpi_x, dpi_y, added)
                VALUES(:id, :collection_id, :title, :origin, :event_date, :note, :original_name,
                    :format, :media_type, :width, :height, :pages, :page, :original_digest, :raster_digest, :dpi_x, :dpi_y, :added)
            """, result)
        return self.scan(result["id"])

    def matching_scan(self, collection_id: str, original_digest: str, page: int) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM scans WHERE collection_id = ? AND original_digest = ? AND page = ?",
                             (collection_id, original_digest, page)).fetchone()
        return decode(row)

    def edit_scan(self, id: str, version: int, data: dict[str, str]) -> dict[str, Any]:
        with self.connect(write=True) as db:
            current = self.scan(id, db)
            if current["version"] != version:
                raise Conflict("扫描醒目标记已改动，请刷新再保存", current=current["version"])
            db.execute("UPDATE scans SET title=?, origin=?, event_date=?, note=?, version=version+1 WHERE id=?",
                       (data["title"], data["origin"], data["event_date"], data["note"], id))
            return self.scan(id, db)

    def settings(self, scan_id: str) -> dict[str, dict[str, Any]]:
        self.scan(scan_id)
        with self.connect() as db:
            rows = db.execute("SELECT section, data, revision, changed FROM settings WHERE scan_id=?", (scan_id,))
            return {row["section"]: decode(row, "data") for row in rows}

    def setting(self, scan_id: str, section: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT data, revision, changed FROM settings WHERE scan_id=? AND section=?",
                             (scan_id, section)).fetchone()
        return decode(row, "data")

    def set(self, scan_id: str, section: str, data: dict[str, Any],
            expected: int | None = None) -> dict[str, Any]:
        with self.connect(write=True) as db:
            self.scan(scan_id, db)
            row = db.execute("SELECT revision, data FROM settings WHERE scan_id=? AND section=?",
                             (scan_id, section)).fetchone()
            previous = row["revision"] if row else 0
            if expected is not None and previous != expected:
                raise Conflict(f"{section} 已经更新，请刷新", current=previous)
            body = canonical(data)
            if row is None or row["data"] != body:
                db.execute("""
                    INSERT INTO settings(scan_id, section, data, revision, changed) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (scan_id, section) DO UPDATE
                    SET data = excluded.data, revision = excluded.revision, changed = excluded.changed
                """, (scan_id, section, body, previous + 1, utc_now()))
        return self.setting(scan_id, section)

    def add_result(self, scan_id: str, kind: str, name: str, payload: dict[str, Any],
                   sources: list[dict[str, Any]]) -> dict[str, Any]:
        result = {"id": key(), "scan_id": scan_id, "kind": kind, "name": name, "payload": payload,
                  "sources": sources, "revision": 1, "added": utc_now()}
        with self.connect(write=True) as db:
            self.scan(scan_id, db)
            db.execute("""
                INSERT INTO results(id, scan_id, kind, name, payload, sources, revision, added)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            """, (result["id"], scan_id, kind, name, canonical(payload), canonical(sources), 1, result["added"]))
        return result

    def result(self, id: str, kind: str | None = None) -> dict[str, Any]:
        identifier(id, "结果编号")
        with self.connect() as db:
            row = db.execute("SELECT * FROM results WHERE id=?", (id,)).fetchone()
        if row is None or (kind and row["kind"] != kind):
            raise Missing("结果", id)
        return decode(row, "payload", "sources")

    def results(self, scan_id: str, kinds: Sequence[str] = (), *, detail: bool = False) -> list[dict[str, Any]]:
        self.scan(scan_id)
        selection = "*" if detail else "id, scan_id, kind, name, revision, added, sources"
        values = {"marks": ",".join("?" for _ in kinds)}
        filter_by = f" AND kind IN ({values['marks']})" if kinds else ""
        sql = f"SELECT {selection} FROM results WHERE scan_id=?{filter_by} ORDER BY added DESC, id LIMIT 250"
        encoded = ("payload", "sources") if detail else ("sources",)
        with self.connect() as db:
            return [decode(row, *encoded) for row in db.execute(sql, (scan_id, *kinds))]

    def annotate(self, scan_id: str, data: dict[str, Any]) -> dict[str, Any]:
        result = {"id": key(), "scan_id": scan_id, **data, "added": utc_now()}
        with self.connect(write=True) as db:
            self.scan(scan_id, db)
            amount = db.execute("SELECT count(*) FROM annotations WHERE scan_id=?", (scan_id,)).fetchone()[0]
            require(amount < 180, "单张扫描的纸况标记最多 180 项")
            db.execute("""INSERT INTO annotations(id, scan_id, kind, title, region, notes, added)
                          VALUES(?, ?, ?, ?, ?, ?, ?)""",
                       (result["id"], scan_id, data["kind"], data["title"], canonical(data["region"]),
                        data["notes"], result["added"]))
        return result

    def annotations(self, scan_id: str) -> list[dict[str, Any]]:
        self.scan(scan_id)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM annotations WHERE scan_id=? ORDER BY added, id", (scan_id,))
            return [decode(row, "region") for row in rows]

    def remove_annotation(self, scan_id: str, id: str):
        identifier(id, "标注编号")
        with self.connect(write=True) as db:
            cursor = db.execute("DELETE FROM annotations WHERE scan_id=? AND id=?", (scan_id, id))
            if cursor.rowcount != 1:
                raise Missing("标注", id)

    def review(self, result_id: str, data: dict[str, str]) -> dict[str, Any]:
        self.result(result_id)
        result = {"id": key(), "result_id": result_id, **data, "added": utc_now()}
        with self.connect(write=True) as db:
            db.execute("""INSERT INTO reviews(id, result_id, decision, reviewer, reason, added)
                          VALUES(:id, :result_id, :decision, :reviewer, :reason, :added)""", result)
        return result

    def reviews(self, result_id: str) -> list[dict[str, Any]]:
        self.result(result_id)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM reviews WHERE result_id=? ORDER BY added DESC, id", (result_id,))
            return [dict(row) for row in rows]

    def latest_reviews(self, scan_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT * FROM (
                SELECT v.*, r.kind, r.name, r.scan_id,
                       row_number() OVER(PARTITION BY v.result_id ORDER BY v.added DESC, v.id DESC) AS recency
                FROM reviews v JOIN results r ON v.result_id=r.id WHERE r.scan_id=?
            ) WHERE recency=1 ORDER BY added DESC, id
        """
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, (scan_id,))]
