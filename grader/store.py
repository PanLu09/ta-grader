"""SQLite storage. A single process writes the database (single-writer design)."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id               TEXT PRIMARY KEY,
    text             TEXT NOT NULL,
    reference_answer TEXT NOT NULL,
    max_score        REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rubric_points (
    question_id TEXT NOT NULL REFERENCES questions(id),
    point_id    TEXT NOT NULL,
    points      REAL NOT NULL,
    criterion   TEXT NOT NULL,
    PRIMARY KEY (question_id, point_id)
);
CREATE TABLE IF NOT EXISTS answers (
    id            TEXT PRIMARY KEY,
    question_id   TEXT NOT NULL REFERENCES questions(id),
    idx           INTEGER NOT NULL,
    text          TEXT NOT NULL,
    human_grader1 REAL,
    human_grader2 REAL,
    human_average REAL
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                   TEXT NOT NULL,
    run_id               TEXT,
    purpose              TEXT NOT NULL,
    tier                 TEXT NOT NULL,
    model                TEXT,
    ok                   INTEGER NOT NULL,
    error                TEXT,
    latency_ms           INTEGER,
    prompt_tokens        INTEGER,
    completion_tokens    INTEGER,
    reasoning_tokens     INTEGER,
    billed_output_tokens INTEGER,
    usage_json           TEXT
);
CREATE TABLE IF NOT EXISTS drafts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    answer_id  TEXT NOT NULL REFERENCES answers(id),
    run_id     TEXT,
    created_at TEXT NOT NULL,
    total      REAL,
    items_json TEXT NOT NULL,
    feedback   TEXT,
    tier       TEXT,
    model      TEXT
);
CREATE TABLE IF NOT EXISTS batches (
    id               TEXT PRIMARY KEY,
    question_id      TEXT NOT NULL REFERENCES questions(id),
    created_at       TEXT NOT NULL,
    status           TEXT NOT NULL,
    groups_json      TEXT,
    adjustments_json TEXT,
    events_json      TEXT
);
CREATE TABLE IF NOT EXISTS review_items (
    batch_id         TEXT NOT NULL REFERENCES batches(id),
    answer_id        TEXT NOT NULL REFERENCES answers(id),
    draft_id         INTEGER NOT NULL REFERENCES drafts(id),
    tier             TEXT NOT NULL,
    decision         TEXT,
    final_total      REAL,
    final_items_json TEXT,
    reason           TEXT,
    mode             TEXT,
    decided_at       TEXT,
    PRIMARY KEY (batch_id, answer_id)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    batch_id    TEXT,
    answer_id   TEXT,
    action      TEXT NOT NULL,
    detail_json TEXT
);
CREATE TABLE IF NOT EXISTS precedents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id  TEXT NOT NULL REFERENCES questions(id),
    batch_id     TEXT,
    answer_id    TEXT,
    created_at   TEXT NOT NULL,
    changes_json TEXT NOT NULL,
    reason       TEXT NOT NULL,
    excerpt      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS released (
    batch_id    TEXT NOT NULL REFERENCES batches(id),
    answer_id   TEXT NOT NULL REFERENCES answers(id),
    total       REAL NOT NULL,
    items_json  TEXT NOT NULL,
    feedback    TEXT,
    mode        TEXT NOT NULL,
    released_at TEXT NOT NULL,
    PRIMARY KEY (batch_id, answer_id)
);
"""

# Columns added after the first schema version; added to an existing database on open.
ADDED_COLUMNS = {
    "questions": {"attempt_credit": "REAL NOT NULL DEFAULT 0"},
    "batches": {"review_state_json": "TEXT", "answer_ids_json": "TEXT"},
    "llm_calls": {"reasoning_effort": "TEXT"},
    "review_items": {"busy_since": "TEXT", "busy_precedent": "INTEGER", "precedent_check_json": "TEXT"},
    "precedents": {"flagged_json": "TEXT"},
    "drafts": {"points_total": "REAL", "on_topic": "INTEGER", "floor_applied": "INTEGER",
               "plan_json": "TEXT", "history_json": "TEXT", "status": "TEXT", "flags_json": "TEXT",
               "revisions": "INTEGER", "group_id": "TEXT"},
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        # Answers are graded in parallel threads that share this connection; every access holds the lock.
        self._lock = threading.RLock()
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        with self._lock, self.conn:
            for table, columns in ADDED_COLUMNS.items():
                existing = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}
                for name, decl in columns.items():
                    if name not in existing:
                        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    # ---- generic access (every use holds the lock) ---------------------------------------------

    @contextmanager
    def tx(self):
        """Lock and transaction for a group of writes."""
        with self._lock, self.conn:
            yield self.conn

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def audit(self, batch_id: str | None, answer_id: str | None, action: str, detail: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute("INSERT INTO audit_log (ts, batch_id, answer_id, action, detail_json) VALUES (?, ?, ?, ?, ?)",
                         (utcnow(), batch_id, answer_id, action, json.dumps(detail)))

    def precedent_count(self, question_id: str) -> int:
        """Number of TA precedents for a question."""
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM precedents WHERE question_id = ?",
                                         (question_id,)).fetchone()[0])

    # ---- course data -------------------------------------------------------------------------

    def upsert_question(self, q: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO questions (id, text, reference_answer, max_score, attempt_credit) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET text=excluded.text, "
                "reference_answer=excluded.reference_answer, max_score=excluded.max_score, "
                "attempt_credit=excluded.attempt_credit",
                (q["id"], q["text"], q["reference_answer"], q["max_score"], q.get("attempt_credit", 0.0)),
            )

    def replace_rubric(self, question_id: str, points: list[dict[str, Any]]) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM rubric_points WHERE question_id = ?", (question_id,))
            self.conn.executemany(
                "INSERT INTO rubric_points (question_id, point_id, points, criterion) VALUES (?, ?, ?, ?)",
                [(question_id, p["id"], p["points"], p["criterion"]) for p in points],
            )

    def upsert_answer(self, a: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO answers (id, question_id, idx, text, human_grader1, human_grader2, human_average) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET text=excluded.text, "
                "human_grader1=excluded.human_grader1, human_grader2=excluded.human_grader2, "
                "human_average=excluded.human_average",
                (a["id"], a["question_id"], a["index"], a["text"],
                 a["human_grader1"], a["human_grader2"], a["human_average"]),
            )

    def get_question(self, question_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown question {question_id}")
            return dict(row)

    def get_rubric(self, question_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT point_id, points, criterion FROM rubric_points WHERE question_id = ? ORDER BY point_id",
                (question_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_answer(self, answer_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM answers WHERE id = ?", (answer_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown answer {answer_id}")
            return dict(row)

    def answers_for(self, question_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM answers WHERE question_id = ? ORDER BY idx", (question_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- logs and drafts ---------------------------------------------------------------------

    def log_llm_call(self, rec: dict[str, Any]) -> None:
        usage = rec.get("usage") or {}
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO llm_calls (ts, run_id, purpose, tier, model, ok, error, latency_ms, "
                "prompt_tokens, completion_tokens, reasoning_tokens, billed_output_tokens, usage_json, "
                "reasoning_effort) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (utcnow(), rec.get("run_id"), rec["purpose"], rec["tier"], rec.get("model"),
                 int(rec["ok"]), rec.get("error"), rec.get("latency_ms"),
                 usage.get("prompt_tokens"), usage.get("completion_tokens"),
                 usage.get("reasoning_tokens"), usage.get("billed_output_tokens"),
                 json.dumps(usage.get("raw")) if usage else None, rec.get("reasoning_effort")),
            )

    def save_draft(self, answer_id: str, run_id: str | None, total: float, items: list[dict[str, Any]],
                   feedback: str, tier: str, model: str, *, points_total: float | None = None,
                   on_topic: bool | None = None, floor_applied: bool | None = None,
                   plan: list[dict[str, Any]] | None = None, history: list[dict[str, Any]] | None = None,
                   status: str | None = None, flags: list[str] | None = None,
                   revisions: int | None = None, group_id: str | None = None) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO drafts (answer_id, run_id, created_at, total, items_json, feedback, tier, model, "
                "points_total, on_topic, floor_applied, plan_json, history_json, status, flags_json, revisions, "
                "group_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (answer_id, run_id, utcnow(), total, json.dumps(items), feedback, tier, model,
                 points_total, None if on_topic is None else int(on_topic),
                 None if floor_applied is None else int(floor_applied),
                 json.dumps(plan) if plan is not None else None,
                 json.dumps(history) if history is not None else None,
                 status, json.dumps(flags) if flags is not None else None, revisions, group_id),
            )
            return int(cur.lastrowid)

    def set_batch_status(self, batch_id: str, question_id: str, status: str) -> None:
        with self.tx() as conn:
            conn.execute("INSERT INTO batches (id, question_id, created_at, status) VALUES (?, ?, ?, ?) "
                         "ON CONFLICT(id) DO UPDATE SET status=excluded.status",
                         (batch_id, question_id, utcnow(), status))

    def create_batch(self, batch_id: str, question_id: str, answer_ids: list[str]) -> None:
        """A new web batch in status grading, with the answers it covers (each answer is graded once)."""
        with self.tx() as conn:
            conn.execute("INSERT INTO batches (id, question_id, created_at, status, answer_ids_json) "
                         "VALUES (?, ?, ?, 'grading', ?)", (batch_id, question_id, utcnow(), json.dumps(answer_ids)))

    def save_batch(self, batch_id: str, question_id: str, status: str, groups: list[dict[str, Any]],
                   adjustments: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO batches (id, question_id, created_at, status, groups_json, adjustments_json, "
                "events_json) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET status=excluded.status, "
                "groups_json=excluded.groups_json, adjustments_json=excluded.adjustments_json, "
                "events_json=excluded.events_json",
                (batch_id, question_id, utcnow(), status, json.dumps(groups), json.dumps(adjustments),
                 json.dumps(events)),
            )
