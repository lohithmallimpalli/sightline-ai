"""Lightweight SQLite persistence layer for Sightline AI analysis history.

Stores structured results, metadata, and compact JPEG thumbnails locally.
Never stores API keys or unvalidated raw binary uploads.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, ensure_directories
from src.response_parser import AnalysisResult


@dataclass(frozen=True)
class HistoryRecord:
    """Summary and full payload for a persisted analysis session."""

    id: int
    title: str
    created_at: str
    analysis_type: str
    user_prompt: str
    model_used: str
    media_resolution: str
    image_filename: str
    image_dimensions: str
    image_size_bytes: int
    thumbnail_jpeg: bytes | None
    summary: str
    confidence_status: str
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    uncertain_count: int
    missing_count: int
    result_dict: dict[str, Any]


@dataclass(frozen=True)
class WorkspaceStats:
    """Aggregate statistics computed strictly from real persisted analyses."""

    total_analyses: int
    high_confidence: int
    medium_confidence: int
    low_confidence: int
    total_uncertain_fields: int
    total_missing_fields: int
    analyses_by_mode: dict[str, int]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    analysis_type TEXT NOT NULL,
    user_prompt TEXT NOT NULL,
    model_used TEXT NOT NULL,
    media_resolution TEXT NOT NULL,
    image_filename TEXT NOT NULL,
    image_dimensions TEXT NOT NULL,
    image_size_bytes INTEGER NOT NULL,
    thumbnail_jpeg BLOB,
    summary TEXT NOT NULL,
    confidence_status TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    uncertain_count INTEGER NOT NULL DEFAULT 0,
    missing_count INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses (analysis_type);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path else DB_PATH
    if target == DB_PATH:
        ensure_directories()
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        conn.commit()


def _row_to_record(row: sqlite3.Row) -> HistoryRecord:
    try:
        result_dict = json.loads(row["result_json"])
    except (json.JSONDecodeError, TypeError):
        result_dict = {}

    return HistoryRecord(
        id=int(row["id"]),
        title=str(row["title"]),
        created_at=str(row["created_at"]),
        analysis_type=str(row["analysis_type"]),
        user_prompt=str(row["user_prompt"]),
        model_used=str(row["model_used"]),
        media_resolution=str(row["media_resolution"]),
        image_filename=str(row["image_filename"]),
        image_dimensions=str(row["image_dimensions"]),
        image_size_bytes=int(row["image_size_bytes"]),
        thumbnail_jpeg=bytes(row["thumbnail_jpeg"]) if row["thumbnail_jpeg"] else None,
        summary=str(row["summary"]),
        confidence_status=str(row["confidence_status"]),
        latency_ms=int(row["latency_ms"]),
        input_tokens=int(row["input_tokens"]) if row["input_tokens"] is not None else None,
        output_tokens=int(row["output_tokens"]) if row["output_tokens"] is not None else None,
        total_tokens=int(row["total_tokens"]) if row["total_tokens"] is not None else None,
        uncertain_count=int(row["uncertain_count"]),
        missing_count=int(row["missing_count"]),
        result_dict=result_dict,
    )


def save_analysis(
    result: AnalysisResult,
    *,
    user_prompt: str,
    model_used: str,
    media_resolution: str,
    image_filename: str,
    image_dimensions: str,
    image_size_bytes: int,
    thumbnail_jpeg: bytes | None,
    latency_ms: int,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    created_at: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Persist a completed analysis and return its row ID."""
    init_db(db_path)
    timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    canonical_json = json.dumps(result.to_full_dict(), ensure_ascii=False)

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                title, created_at, analysis_type, user_prompt, model_used,
                media_resolution, image_filename, image_dimensions, image_size_bytes,
                thumbnail_jpeg, summary, confidence_status, latency_ms,
                input_tokens, output_tokens, total_tokens,
                uncertain_count, missing_count, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.title[:160],
                timestamp,
                result.analysis_type,
                user_prompt[:2000],
                model_used,
                media_resolution,
                image_filename[:160],
                image_dimensions[:80],
                int(image_size_bytes),
                thumbnail_jpeg,
                result.summary,
                result.confidence_status,
                int(latency_ms),
                input_tokens,
                output_tokens,
                total_tokens,
                len(result.uncertain_fields),
                len(result.missing_fields),
                canonical_json,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid or 0)


def list_analyses(
    *,
    limit: int = 100,
    mode_filter: str | None = None,
    search_query: str | None = None,
    db_path: Path | None = None,
) -> list[HistoryRecord]:
    """Return recent saved analyses ordered newest first."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if mode_filter and mode_filter != "all":
        clauses.append("analysis_type = ?")
        params.append(mode_filter)

    if search_query and search_query.strip():
        pattern = f"%{search_query.strip()}%"
        clauses.append("(title LIKE ? OR summary LIKE ? OR image_filename LIKE ? OR user_prompt LIKE ?)")
        params.extend([pattern, pattern, pattern, pattern])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 500)))

    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM analyses {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [_row_to_record(r) for r in rows]


def get_analysis(analysis_id: int, db_path: Path | None = None) -> HistoryRecord | None:
    """Fetch a single saved analysis by primary key."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (int(analysis_id),)).fetchone()
    return _row_to_record(row) if row else None


def delete_analysis(analysis_id: int, db_path: Path | None = None) -> bool:
    """Delete a saved analysis row by ID. Returns True if a row was removed."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (int(analysis_id),))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_analyses(db_path: Path | None = None) -> int:
    """Remove all saved analyses from the local SQLite database."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses")
        conn.commit()
        return int(cursor.rowcount or 0)


def get_workspace_stats(db_path: Path | None = None) -> WorkspaceStats:
    """Compute real aggregate metrics strictly from persisted database rows."""
    init_db(db_path)
    with _connect(db_path) as conn:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN confidence_status = 'high' THEN 1 ELSE 0 END) AS high_c,
                SUM(CASE WHEN confidence_status = 'medium' THEN 1 ELSE 0 END) AS med_c,
                SUM(CASE WHEN confidence_status = 'low' THEN 1 ELSE 0 END) AS low_c,
                COALESCE(SUM(uncertain_count), 0) AS uncertain_total,
                COALESCE(SUM(missing_count), 0) AS missing_total
            FROM analyses
            """
        ).fetchone()

        mode_rows = conn.execute(
            "SELECT analysis_type, COUNT(*) AS cnt FROM analyses GROUP BY analysis_type"
        ).fetchall()

    return WorkspaceStats(
        total_analyses=int(summary_row["total"] or 0),
        high_confidence=int(summary_row["high_c"] or 0),
        medium_confidence=int(summary_row["med_c"] or 0),
        low_confidence=int(summary_row["low_c"] or 0),
        total_uncertain_fields=int(summary_row["uncertain_total"] or 0),
        total_missing_fields=int(summary_row["missing_total"] or 0),
        analyses_by_mode={str(r["analysis_type"]): int(r["cnt"]) for r in mode_rows},
    )
