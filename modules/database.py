"""Persistance SQLite des analyses SafeSite AI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class AnalysisDatabase:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    original_path TEXT NOT NULL,
                    annotated_path TEXT NOT NULL,
                    inference_ms REAL NOT NULL DEFAULT 0,
                    report_json TEXT NOT NULL,
                    detections_json TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def add(
        self,
        *,
        created_at: str,
        filename: str,
        media_type: str,
        original_path: Path,
        annotated_path: Path,
        inference_ms: float,
        report: dict[str, Any],
        detections: list[dict[str, Any]],
    ) -> int:
        with self._connect() as con:
            cur = con.execute(
                """INSERT INTO analyses
                (created_at, filename, media_type, original_path, annotated_path,
                 inference_ms, report_json, detections_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    created_at,
                    filename,
                    media_type,
                    str(original_path),
                    str(annotated_path),
                    float(inference_ms),
                    json.dumps(report, ensure_ascii=False),
                    json.dumps(detections, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def list(self, limit: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM analyses ORDER BY created_at DESC, id DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)
        with self._connect() as con:
            rows = con.execute(query, params).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, analysis_id: int) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return self._decode(row) if row else None

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["report"] = json.loads(item.pop("report_json"))
        item["detections"] = json.loads(item.pop("detections_json"))
        return item
