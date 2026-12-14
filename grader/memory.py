"""Long-term memory: TA precedents.

A precedent is written only when the TA changes a score (approval.change_score calls record()); the
model has no tool that writes memory. A precedent stores which rubric points changed and from what to
what, the TA's reason, and an excerpt of the student answer. The excerpt is student text: it is
treated as untrusted, and whenever it goes into a prompt it is wrapped in delimiters; only the TA's
reason is presented as guidance. Precedents are rows in the SQLite database on disk, so they survive a
restart of the server and are read again by every later grading of the same question.
"""

from __future__ import annotations

import json
from typing import Any

from .guardrails import sanitize_student_text
from .store import Store, utcnow

EXCERPT_CHARS = 400
PROMPT_LIMIT = 10


def changed_points(old_items: list[dict[str, Any]], new_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old = {str(i.get("point_id")): float(i.get("awarded") or 0) for i in old_items}
    out = []
    for item in new_items:
        pid, value = str(item.get("point_id")), float(item.get("awarded") or 0)
        if old.get(pid) != value:
            out.append({"point_id": pid, "from": old.get(pid), "to": value})
    return out


def record(store: Store, *, question_id: str, batch_id: str, answer_id: str, answer_text: str,
           old_items: list[dict[str, Any]], new_items: list[dict[str, Any]], reason: str,
           flagged: list[str] | tuple[str, ...] = ()) -> int | None:
    """Store a TA change as a precedent. Returns its id, or None if no rubric point changed.
    flagged: sentences input screening flagged in this answer; kept with the precedent and removed from
    the excerpt wherever it is shown (guardrails.clean_excerpt)."""
    changes = changed_points(old_items, new_items)
    if not changes:
        return None
    excerpt = sanitize_student_text(answer_text.strip())[:EXCERPT_CHARS]
    with store.tx() as conn:
        cur = conn.execute("INSERT INTO precedents (question_id, batch_id, answer_id, created_at, changes_json, "
                           "reason, excerpt, flagged_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (question_id, batch_id, answer_id, utcnow(), json.dumps(changes), reason.strip(), excerpt,
                            json.dumps([q for q in flagged if q])))
        precedent_id = int(cur.lastrowid)
    store.audit(batch_id, answer_id, "precedent_written", {"precedent_id": precedent_id, "changes": changes})
    return precedent_id


def _row(r: dict[str, Any]) -> dict[str, Any]:
    r["changes"] = json.loads(r.pop("changes_json") or "[]")
    r["flagged"] = json.loads(r.pop("flagged_json", None) or "[]")
    return r


def for_question(store: Store, question_id: str, limit: int | None = PROMPT_LIMIT) -> list[dict[str, Any]]:
    """Newest first. Grading prompts take the newest PROMPT_LIMIT."""
    sql = "SELECT * FROM precedents WHERE question_id = ? ORDER BY id DESC"
    rows = store.query(sql + (f" LIMIT {int(limit)}" if limit else ""), (question_id,))
    return [_row(r) for r in rows]


def get(store: Store, precedent_id: int) -> dict[str, Any] | None:
    row = store.query_one("SELECT * FROM precedents WHERE id = ?", (precedent_id,))
    return _row(row) if row else None
