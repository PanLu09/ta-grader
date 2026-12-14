"""TA approval rules. Every rule here is enforced in code; the model has no way to release grades.

Tiers:
- must_review: answers the pipeline could not settle (failed checks, disagreement with the group
  after a re-check, far from the group median, grading failure, suspected injection);
- spot_check: a random sample of the rest (10%, at least 3; 30% while the question has no precedents);
- remaining: approved in one action (or one pile of PILE_SIZE at a time) once must_review and
  spot_check are done;
- precedent: remaining answers whose score a TA precedent changed; the TA accepts them together per
  precedent (they are the consequences of the TA's own decision, so this is not blocked by the other tiers).

Spot-check escalation: if the TA changes a spot-checked score by more than one point, as many again
are sampled from the remaining answers; if it happens again, every remaining answer becomes
must_review. Release checks that every answer in the batch has a TA decision.

Precedents (memory.py): a TA score change with a reason is stored as a precedent (the reason is
optional; without one only that answer changes), and the undecided answers of the same group are graded
again with it (runner.py). While an answer is being graded again it is locked: approve, change and
grade-again are refused, and so are bulk approvals and release for the batch. A remaining answer whose
score the precedent changed moves to the precedent tier; must-review and spot-check answers keep their
tier and show the change on their card.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from . import memory
from .grading import compute_total
from .store import Store, utcnow

MUST_REVIEW_FLAGS = {"verification_failed", "group_spread", "split_from_group", "injection_suspected",
                     "feedback_leak", "budget_exceeded"}
SPOT_CHECK_RATE = 0.10
SPOT_CHECK_RATE_NO_PRECEDENTS = 0.30
SPOT_CHECK_MIN = 3
ESCALATION_GAP = 1.0
PILE_SIZE = 5          # answers per pile in the precedent and remaining tiers of the review page
MIN_REASON = 5
STEP = 0.25


class ApprovalError(ValueError):
    """A TA action that the rules do not allow; the message says why."""


def must_review_reasons(result: dict[str, Any]) -> list[str]:
    reasons = [f for f in result.get("flags", []) if f in MUST_REVIEW_FLAGS]
    if result.get("status") != "graded":
        reasons.append(result.get("status") or "not_graded")
    return reasons


def assign_tiers(results: dict[str, dict[str, Any]], batch_id: str, precedents: int) -> tuple[dict[str, str], dict[str, Any]]:
    must = sorted(a for a, r in results.items() if must_review_reasons(r))
    rest = sorted(a for a in results if a not in must)
    rate = SPOT_CHECK_RATE_NO_PRECEDENTS if precedents == 0 else SPOT_CHECK_RATE
    size = min(len(rest), max(SPOT_CHECK_MIN, math.ceil(rate * len(rest))))
    spot = sorted(random.Random(batch_id).sample(rest, size)) if rest else []
    tiers = {a: "must_review" for a in must}
    tiers.update({a: "spot_check" if a in spot else "remaining" for a in rest})
    state = {"spot_check_rate": rate, "spot_check_size": size, "escalation_round": 0, "full_review": False}
    return tiers, state


def init_review(store: Store, batch_id: str, draft_ids: dict[str, int], tiers: dict[str, str],
                review_state: dict[str, Any]) -> None:
    with store.tx() as conn:
        conn.execute("DELETE FROM review_items WHERE batch_id = ?", (batch_id,))
        conn.executemany("INSERT INTO review_items (batch_id, answer_id, draft_id, tier) VALUES (?, ?, ?, ?)",
                         [(batch_id, aid, draft_ids[aid], tier) for aid, tier in tiers.items()])
        conn.execute("UPDATE batches SET review_state_json = ? WHERE id = ?", (json.dumps(review_state), batch_id))
    store.audit(batch_id, None, "tiers_assigned", {"counts": _counts(tiers), **review_state})


def _counts(tiers: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in tiers.values():
        out[t] = out.get(t, 0) + 1
    return out


def review_items(store: Store, batch_id: str) -> list[dict[str, Any]]:
    rows = store.query(
        "SELECT r.*, d.total AS draft_total, d.items_json, d.feedback, d.flags_json, d.history_json, d.status, "
        "d.group_id, d.floor_applied, d.on_topic, d.revisions, a.text, a.idx, a.human_average "
        "FROM review_items r JOIN drafts d ON d.id = r.draft_id JOIN answers a ON a.id = r.answer_id "
        "WHERE r.batch_id = ? ORDER BY a.idx", (batch_id,))
    for r in rows:
        r["items"] = json.loads(r.pop("items_json") or "[]")
        r["flags"] = json.loads(r.pop("flags_json") or "[]")
        r["history"] = json.loads(r.pop("history_json") or "[]")
        r["final_items"] = json.loads(r["final_items_json"]) if r.get("final_items_json") else None
    return rows


def review_state(store: Store, batch_id: str) -> dict[str, Any]:
    row = store.query_one("SELECT review_state_json FROM batches WHERE id = ?", (batch_id,))
    return json.loads(row["review_state_json"]) if row and row["review_state_json"] else {}


def _item(store: Store, batch_id: str, answer_id: str) -> dict[str, Any]:
    row = store.query_one("SELECT r.*, d.total AS draft_total, d.items_json, d.feedback, d.on_topic, "
                          "d.status AS draft_status FROM review_items r JOIN drafts d ON d.id = r.draft_id "
                          "WHERE r.batch_id = ? AND r.answer_id = ?", (batch_id, answer_id))
    if row is None:
        raise ApprovalError(f"{answer_id} is not part of batch {batch_id}")
    return row


def _batch_open(store: Store, batch_id: str) -> None:
    row = store.query_one("SELECT status FROM batches WHERE id = ?", (batch_id,))
    if row is None or row["status"] != "awaiting_approval":
        raise ApprovalError("this batch is not waiting for approval")


def _not_busy(item: dict[str, Any]) -> None:
    if item.get("busy_since"):
        raise ApprovalError(f"{item['answer_id']} is being graded again; it is locked until that finishes.")


def approve(store: Store, batch_id: str, answer_id: str) -> None:
    _batch_open(store, batch_id)
    item = _item(store, batch_id, answer_id)
    _not_busy(item)
    with store.tx() as conn:
        conn.execute("UPDATE review_items SET decision='approved', final_total=?, final_items_json=?, reason=NULL, "
                     "mode='individual', decided_at=? WHERE batch_id=? AND answer_id=?",
                     (item["draft_total"], item["items_json"], utcnow(), batch_id, answer_id))
    store.audit(batch_id, answer_id, "approve", {"total": item["draft_total"]})


def change_score(store: Store, batch_id: str, answer_id: str, awards: dict[str, float], reason: str) -> dict[str, Any]:
    """TA override: new per-point awards and a required reason. The change is stored as a precedent
    (the only place where memory is written). Returns what happened."""
    _batch_open(store, batch_id)
    reason = (reason or "").strip()
    if 0 < len(reason) < MIN_REASON:
        raise ApprovalError("Write a few more words for the reason, or leave it empty to change only this answer.")
    item = _item(store, batch_id, answer_id)
    _not_busy(item)
    answer = store.get_answer(answer_id)
    question = store.get_question(answer["question_id"])
    rubric = {p["point_id"]: float(p["points"]) for p in store.get_rubric(question["id"])}
    old_items = {str(i.get("point_id")): i for i in json.loads(item["items_json"])}
    new_items = []
    for pid, maximum in rubric.items():
        if pid not in awards:
            raise ApprovalError(f"Enter a score for {pid}.")
        value = float(awards[pid])
        if not 0 <= value <= maximum or abs(value / STEP - round(value / STEP)) > 1e-9:
            raise ApprovalError(f"{pid} must be between 0 and {maximum:g} in steps of {STEP:g}.")
        base = dict(old_items.get(pid, {"point_id": pid, "rationale": "", "quote": ""}))
        if float(base.get("awarded") or 0) != value:
            base.update(awarded=value, rationale=f"Changed by the TA: {reason}" if reason else "Changed by the TA.",
                        changed_by_ta=True)
            base.pop("precedent_id", None)
        new_items.append(base)
    total = compute_total(question, new_items, bool(item["on_topic"]))["total"]
    with store.tx() as conn:
        conn.execute("UPDATE review_items SET decision='overridden', final_total=?, final_items_json=?, reason=?, "
                     "mode='individual', decided_at=? WHERE batch_id=? AND answer_id=?",
                     (total, json.dumps(new_items), reason or None, utcnow(), batch_id, answer_id))
    store.audit(batch_id, answer_id, "change_score", {"from": item["draft_total"], "to": total, "reason": reason})
    precedent_id = None
    if reason:  # only a change with a reason becomes a precedent
        history = json.loads((store.query_one("SELECT history_json FROM drafts WHERE id = ?", (item["draft_id"],))
                              or {}).get("history_json") or "[]")
        flagged = [e["quote"] for e in history if e.get("step") == "screen" and e.get("flagged") and e.get("quote")]
        precedent_id = memory.record(store, question_id=question["id"], batch_id=batch_id, answer_id=answer_id,
                                     answer_text=answer["text"], old_items=list(old_items.values()),
                                     new_items=new_items, reason=reason, flagged=flagged)
    escalation = None
    if item["tier"] == "spot_check" and abs(total - item["draft_total"]) > ESCALATION_GAP:
        escalation = _escalate(store, batch_id)
    return {"total": total, "escalation": escalation, "precedent_id": precedent_id}


def _escalate(store: Store, batch_id: str) -> str:
    state = review_state(store, batch_id)
    pending = [r["answer_id"] for r in store.query(
        "SELECT answer_id FROM review_items WHERE batch_id = ? AND tier = 'remaining' AND decision IS NULL "
        "ORDER BY answer_id", (batch_id,))]
    state["escalation_round"] = state.get("escalation_round", 0) + 1
    if state["escalation_round"] == 1 and pending:
        extra = sorted(random.Random(f"{batch_id}-extra").sample(pending, min(len(pending), state.get("spot_check_size", 3))))
        tier, moved, message = "spot_check", extra, f"A spot-checked score changed by more than {ESCALATION_GAP:g} point, so {len(extra)} more answers were added to the spot check."
    else:
        state["full_review"] = True
        pending += [r["answer_id"] for r in store.query(
            "SELECT answer_id FROM review_items WHERE batch_id = ? AND tier = 'precedent' AND decision IS NULL "
            "ORDER BY answer_id", (batch_id,))]
        tier, moved, message = "must_review", pending, "Spot checks found large errors twice, so every remaining answer now needs individual review."
    with store.tx() as conn:
        conn.executemany("UPDATE review_items SET tier = ? WHERE batch_id = ? AND answer_id = ?",
                         [(tier, batch_id, aid) for aid in moved])
        conn.execute("UPDATE batches SET review_state_json = ? WHERE id = ?", (json.dumps(state), batch_id))
    store.audit(batch_id, None, "spot_check_escalation", {"round": state["escalation_round"], "moved": moved, "to": tier})
    return message


def same_group_pending(store: Store, batch_id: str, answer_id: str) -> list[str]:
    """Undecided, unlocked answers of the batch in the same group as answer_id (not answer_id itself)."""
    row = store.query_one("SELECT d.group_id FROM review_items r JOIN drafts d ON d.id = r.draft_id "
                          "WHERE r.batch_id = ? AND r.answer_id = ?", (batch_id, answer_id))
    if not row or not row["group_id"]:
        return []
    rows = store.query("SELECT r.answer_id FROM review_items r JOIN drafts d ON d.id = r.draft_id "
                       "JOIN answers a ON a.id = r.answer_id WHERE r.batch_id = ? AND d.group_id = ? "
                       "AND r.answer_id != ? AND r.decision IS NULL AND r.busy_since IS NULL ORDER BY a.idx",
                       (batch_id, row["group_id"], answer_id))
    return [r["answer_id"] for r in rows]


def check_regrade(store: Store, batch_id: str, answer_id: str, clear_screening: bool) -> None:
    """An answer held back by input screening is graded only after the TA clears the flag explicitly."""
    item = _item(store, batch_id, answer_id)
    if item["draft_status"] == "screened" and not clear_screening:
        raise ApprovalError(f"{answer_id} was held back because it may contain instructions to the grader. "
                            "Grade it yourself, or clear the flag to let the grader grade it.")
    if clear_screening and item["draft_status"] != "screened":
        raise ApprovalError(f"{answer_id} is not held back by the screening check.")


def lock_for_regrade(store: Store, batch_id: str, answer_ids: list[str], precedent_id: int | None) -> None:
    """Lock answers that are about to be graded again (with a new precedent, or by "Grade again").
    The lock is a column in the database, so it survives a restart and the runner resumes the work."""
    _batch_open(store, batch_id)
    for aid in answer_ids:
        _not_busy(_item(store, batch_id, aid))
    with store.tx() as conn:
        conn.executemany("UPDATE review_items SET busy_since = ?, busy_precedent = ? WHERE batch_id = ? AND answer_id = ?",
                         [(utcnow(), precedent_id, batch_id, aid) for aid in answer_ids])
    store.audit(batch_id, None, "regrade_started", {"answers": answer_ids, "precedent_id": precedent_id})


def precedent_merge(old_items: list[dict[str, Any]], new_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Take a new entry only where the grader says it followed a precedent and the award differs;
    every other point keeps its earlier entry. Grading the same answer twice differs a little from run
    to run (seen on 2026-12-06: 8.7.17 and 8.7.8 lost 0.5 and 0.25 on P1 without citing anything), and
    that noise must not be reported as the effect of a precedent."""
    new_by_point = {str(i.get("point_id")): i for i in new_items}
    merged, applied = [], []
    for old in old_items:
        pid = str(old.get("point_id"))
        new = new_by_point.get(pid)
        if new and new.get("precedent_id") and float(new.get("awarded") or 0) != float(old.get("awarded") or 0):
            merged.append(new)
            applied.append(pid)
        else:
            merged.append(old)
    return merged, applied


def apply_regrade(store: Store, batch_id: str, answer_id: str, result: dict[str, Any] | None,
                  precedent_id: int | None, error: str | None = None) -> dict[str, Any]:
    """Store the outcome of grading an answer again and unlock it.

    With a precedent: only the points where the grader followed a precedent change (precedent_merge).
    If the total changed, the answer moves to must_review and the card says which precedent changed it.
    Without one ("Grade again" by the TA): the new draft replaces the old one and any decision is cleared.
    A failed attempt keeps the old draft and records the error."""
    item = _item(store, batch_id, answer_id)
    check: dict[str, Any] = {"precedent_id": precedent_id, "from": item["draft_total"]}
    earlier = json.loads(item["precedent_check_json"]) if item.get("precedent_check_json") else {}
    if earlier.get("moved_by"):  # keep the reason this answer is in must_review across later re-grades
        check["moved_by"] = earlier["moved_by"]
    draft_id, tier = item["draft_id"], item["tier"]
    if result is None:
        check.update(error=error or "grading failed", to=item["draft_total"], changed=False)
    elif precedent_id is None:
        draft_id = result["draft_id"]
        check.update(to=result["total"], changed=abs(result["total"] - item["draft_total"]) > 1e-9)
    else:
        old = store.query_one("SELECT * FROM drafts WHERE id = ?", (item["draft_id"],))
        merged, applied = precedent_merge(json.loads(old["items_json"]), result["items"])
        check.update(applied=applied, raw_draft_id=result["draft_id"])
        if applied:
            question = store.get_question(store.get_answer(answer_id)["question_id"])
            totals = compute_total(question, merged, bool(old["on_topic"]))
            history = [*json.loads(old["history_json"] or "[]"),
                       {"step": "precedent", "precedent_id": precedent_id, "points": applied,
                        "raw_draft_id": result["draft_id"]}]
            draft_id = store.save_draft(answer_id, batch_id, totals["total"], merged, result["feedback"],
                                        result["tier"], result["model"], points_total=totals["points_total"],
                                        on_topic=bool(old["on_topic"]), floor_applied=totals["floor_applied"],
                                        history=history, status=old["status"],
                                        flags=json.loads(old["flags_json"] or "[]"), revisions=old["revisions"],
                                        group_id=old["group_id"])
            check.update(to=totals["total"], changed=abs(totals["total"] - item["draft_total"]) > 1e-9)
        else:
            check.update(to=item["draft_total"], changed=False)
        if check["changed"]:
            check["moved_by"] = precedent_id
            if item["tier"] == "remaining":
                tier = "precedent"
    check["tier_before"] = item["tier"]
    with store.tx() as conn:
        if draft_id != item["draft_id"]:
            conn.execute("UPDATE review_items SET draft_id=?, tier=?, decision=NULL, final_total=NULL, "
                         "final_items_json=NULL, reason=NULL, mode=NULL, decided_at=NULL, busy_since=NULL, "
                         "busy_precedent=NULL, precedent_check_json=? WHERE batch_id=? AND answer_id=?",
                         (draft_id, tier, json.dumps(check), batch_id, answer_id))
        else:
            conn.execute("UPDATE review_items SET tier=?, busy_since=NULL, busy_precedent=NULL, precedent_check_json=? "
                         "WHERE batch_id=? AND answer_id=?", (tier, json.dumps(check), batch_id, answer_id))
    store.audit(batch_id, answer_id, "regrade_finished", check)
    return check


def busy_answers(store: Store, batch_id: str) -> list[dict[str, Any]]:
    return store.query("SELECT answer_id, busy_precedent, busy_since FROM review_items WHERE batch_id = ? "
                       "AND busy_since IS NOT NULL ORDER BY answer_id", (batch_id,))


def _busy_blocker(store: Store, batch_id: str) -> list[str]:
    n = len(busy_answers(store, batch_id))
    return [f"{n} answer{'s are' if n != 1 else ' is'} being graded again"] if n else []


def bulk_approval_blockers(store: Store, batch_id: str) -> list[str]:
    rows = store.query("SELECT tier, COUNT(*) n FROM review_items WHERE batch_id = ? AND decision IS NULL "
                       "AND tier IN ('must_review', 'spot_check') GROUP BY tier", (batch_id,))
    names = {"must_review": "must-review", "spot_check": "spot-check"}
    return [f"{r['n']} {names[r['tier']]} answer{'s' if r['n'] != 1 else ''} still need a decision"
            for r in rows] + _busy_blocker(store, batch_id)


def approve_remaining(store: Store, batch_id: str) -> int:
    _batch_open(store, batch_id)
    blockers = bulk_approval_blockers(store, batch_id)
    if blockers:
        raise ApprovalError("Approve remaining is not available yet: " + "; ".join(blockers) + ".")
    now = utcnow()
    with store.tx() as conn:
        cur = conn.execute(
            "UPDATE review_items SET decision='approved', mode='bulk', decided_at=?, "
            "final_total=(SELECT total FROM drafts WHERE drafts.id = review_items.draft_id), "
            "final_items_json=(SELECT items_json FROM drafts WHERE drafts.id = review_items.draft_id) "
            "WHERE batch_id=? AND tier='remaining' AND decision IS NULL", (now, batch_id))
        count = cur.rowcount
    store.audit(batch_id, None, "approve_remaining", {"count": count})
    return count


def accept_precedent(store: Store, batch_id: str, precedent_id: int, answer_ids: list[str] | None = None) -> int:
    """Approve together the answers a precedent changed (precedent tier, undecided); answer_ids limits it
    to one pile."""
    _batch_open(store, batch_id)
    rows = [r for r in store.query("SELECT answer_id, busy_since, precedent_check_json FROM review_items "
                                   "WHERE batch_id = ? AND tier = 'precedent' AND decision IS NULL", (batch_id,))
            if json.loads(r["precedent_check_json"] or "{}").get("moved_by") == precedent_id
            and (answer_ids is None or r["answer_id"] in answer_ids)]
    if any(r["busy_since"] for r in rows):
        raise ApprovalError("Some of these answers are being graded again; accept them when that finishes.")
    ids = [r["answer_id"] for r in rows]
    _approve_many(store, batch_id, ids, "precedent")
    store.audit(batch_id, None, "accept_precedent", {"precedent_id": precedent_id, "answers": ids})
    return len(ids)


def approve_pile(store: Store, batch_id: str, answer_ids: list[str]) -> int:
    """Approve one pile of remaining answers. Same rule as approving all of them: must-review and
    spot-check answers need a decision first."""
    _batch_open(store, batch_id)
    blockers = bulk_approval_blockers(store, batch_id)
    if blockers:
        raise ApprovalError("Approving remaining answers is not available yet: " + "; ".join(blockers) + ".")
    if len(answer_ids) > PILE_SIZE:
        raise ApprovalError(f"A pile has at most {PILE_SIZE} answers.")
    marks = ",".join("?" * len(answer_ids))
    ids = [r["answer_id"] for r in store.query(
        f"SELECT answer_id FROM review_items WHERE batch_id = ? AND tier = 'remaining' AND decision IS NULL "
        f"AND answer_id IN ({marks})", (batch_id, *answer_ids))] if answer_ids else []
    _approve_many(store, batch_id, ids, "bulk")
    store.audit(batch_id, None, "approve_pile", {"answers": ids})
    return len(ids)


def _approve_many(store: Store, batch_id: str, answer_ids: list[str], mode: str) -> None:
    now = utcnow()
    with store.tx() as conn:
        conn.executemany(
            "UPDATE review_items SET decision='approved', mode=?, decided_at=?, "
            "final_total=(SELECT total FROM drafts WHERE drafts.id = review_items.draft_id), "
            "final_items_json=(SELECT items_json FROM drafts WHERE drafts.id = review_items.draft_id) "
            "WHERE batch_id=? AND answer_id=? AND decision IS NULL", [(mode, now, batch_id, a) for a in answer_ids])


def change_attempt_credit(store: Store, question_id: str, credit: float) -> dict[str, Any]:
    """The TA changes a question's attempt credit. The model only judged "on topic"; the credit is applied
    in code (grading.compute_total), so every score not yet published is recalculated without any model
    call: the current draft of each answer and, where the TA already decided, the decided total.
    Published grades keep the credit they were published with. Refused while the question is being
    graded or re-graded, because those runs already hold the old value."""
    question = store.get_question(question_id)
    if not 0 <= credit < float(question["max_score"]):
        raise ApprovalError(f"Attempt credit must be at least 0 and below the maximum score ({question['max_score']:g}).")
    batches = store.query("SELECT id, status FROM batches WHERE question_id = ? AND status IN "
                          "('grading', 'awaiting_approval')", (question_id,))
    if any(b["status"] == "grading" for b in batches):
        raise ApprovalError("This question is being graded. Change the attempt credit when grading has finished.")
    open_ids = [b["id"] for b in batches]
    for bid in open_ids:
        if busy_answers(store, bid):
            raise ApprovalError("Some answers are being graded again. Change the attempt credit when that has finished.")
    old = float(question["attempt_credit"] or 0)
    new_question = {**question, "attempt_credit": credit}
    changed: list[dict[str, Any]] = []
    with store.tx() as conn:
        conn.execute("UPDATE questions SET attempt_credit = ? WHERE id = ?", (credit, question_id))
        for bid in open_ids:
            rows = conn.execute(
                "SELECT r.answer_id, r.draft_id, r.final_items_json, r.final_total, d.items_json, d.on_topic, d.total "
                "FROM review_items r JOIN drafts d ON d.id = r.draft_id WHERE r.batch_id = ?", (bid,)).fetchall()
            for r in rows:
                if r["on_topic"] is None:  # held back or not graded: no total to recalculate
                    continue
                on_topic = bool(r["on_topic"])
                draft = compute_total(new_question, json.loads(r["items_json"]), on_topic)
                conn.execute("UPDATE drafts SET total = ?, points_total = ?, floor_applied = ? WHERE id = ?",
                             (draft["total"], draft["points_total"], int(draft["floor_applied"]), r["draft_id"]))
                final = None
                if r["final_items_json"] is not None:
                    final = compute_total(new_question, json.loads(r["final_items_json"]), on_topic)["total"]
                    conn.execute("UPDATE review_items SET final_total = ? WHERE batch_id = ? AND answer_id = ?",
                                 (final, bid, r["answer_id"]))
                if draft["total"] != r["total"] or (final is not None and final != r["final_total"]):
                    changed.append({"batch_id": bid, "answer_id": r["answer_id"], "draft_from": r["total"],
                                    "draft_to": draft["total"], "decided_from": r["final_total"], "decided_to": final})
    store.audit(None, None, "attempt_credit_changed", {"question_id": question_id, "from": old, "to": credit,
                                                       "batches": open_ids, "changed": changed})
    published = store.query_one("SELECT COUNT(*) n FROM batches WHERE question_id = ? AND status = 'released'",
                                (question_id,))["n"]
    return {"from": old, "to": credit, "changed": len(changed), "open_batches": len(open_ids), "published_batches": published}


def release_blockers(store: Store, batch_id: str) -> list[str]:
    row = store.query_one("SELECT COUNT(*) n FROM review_items WHERE batch_id = ? AND decision IS NULL", (batch_id,))
    undecided = [f"{row['n']} answer{'s' if row['n'] != 1 else ''} still need a decision"] if row and row["n"] else []
    return undecided + _busy_blocker(store, batch_id)


def release(store: Store, batch_id: str) -> int:
    """Publish the batch. Every answer must carry a TA decision; anything else is refused."""
    _batch_open(store, batch_id)
    blockers = release_blockers(store, batch_id)
    if blockers:
        raise ApprovalError("Grades were not published: " + "; ".join(blockers) + ".")
    rows = store.query("SELECT r.answer_id, r.final_total, r.final_items_json, r.mode, d.feedback "
                       "FROM review_items r JOIN drafts d ON d.id = r.draft_id WHERE r.batch_id = ?", (batch_id,))
    now = utcnow()
    with store.tx() as conn:
        conn.executemany("INSERT OR REPLACE INTO released (batch_id, answer_id, total, items_json, feedback, mode, "
                         "released_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [(batch_id, r["answer_id"], r["final_total"], r["final_items_json"], r["feedback"],
                           r["mode"], now) for r in rows])
        conn.execute("UPDATE batches SET status = 'released' WHERE id = ?", (batch_id,))
    store.audit(batch_id, None, "release", {"count": len(rows)})
    return len(rows)
