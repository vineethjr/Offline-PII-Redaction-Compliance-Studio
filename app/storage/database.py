"""Privacy-safe SQLite audit database (Phase 9).

Stores only document hashes, counts, category summaries, timing, and
verification status. NEVER stores raw PII, file names, or document contents.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from app.config import AUDIT_DB_PATH
from app.schemas import AuditRecord


class AuditDatabase:
    """Local SQLite store for privacy-preserving redaction audit logs."""

    def __init__(self, db_path: Path = AUDIT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    document_id TEXT PRIMARY KEY,
                    document_sha256 TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    detected_count INTEGER NOT NULL,
                    approved_count INTEGER NOT NULL,
                    rejected_count INTEGER NOT NULL,
                    categories_json TEXT NOT NULL,
                    processing_duration_sec REAL NOT NULL,
                    export_status TEXT NOT NULL,
                    leakage_check_passed INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_record(self, record: AuditRecord) -> None:
        """Insert or replace an AuditRecord."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_logs (
                    document_id, document_sha256, page_count,
                    detected_count, approved_count, rejected_count,
                    categories_json, processing_duration_sec,
                    export_status, leakage_check_passed, timestamp_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.document_id,
                    record.document_sha256,
                    record.page_count,
                    record.detected_count,
                    record.approved_count,
                    record.rejected_count,
                    json.dumps(record.categories_detected, sort_keys=True),
                    record.processing_duration_sec,
                    record.export_status,
                    1 if record.leakage_check_passed else 0,
                    record.timestamp_utc,
                ),
            )
            conn.commit()

    def list_records(self, limit: int = 100) -> List[AuditRecord]:
        """Return recent AuditRecord entries ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT document_id, document_sha256, page_count,
                       detected_count, approved_count, rejected_count,
                       categories_json, processing_duration_sec,
                       export_status, leakage_check_passed, timestamp_utc
                FROM audit_logs
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [self._row_to_record(r) for r in rows]

    def get_record(self, document_id: str) -> Optional[AuditRecord]:
        """Fetch a single AuditRecord by document_id."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT document_id, document_sha256, page_count,
                       detected_count, approved_count, rejected_count,
                       categories_json, processing_duration_sec,
                       export_status, leakage_check_passed, timestamp_utc
                FROM audit_logs
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    @staticmethod
    def _row_to_record(row: tuple) -> AuditRecord:
        return AuditRecord(
            document_id=row[0],
            document_sha256=row[1],
            page_count=int(row[2]),
            detected_count=int(row[3]),
            approved_count=int(row[4]),
            rejected_count=int(row[5]),
            categories_detected=json.loads(row[6]),
            processing_duration_sec=float(row[7]),
            export_status=row[8],
            leakage_check_passed=bool(row[9]),
            timestamp_utc=row[10],
        )
