"""Approval rules enforced in code: release, bulk approval, precedents, locks, screening, grade once."""

from __future__ import annotations

import pytest

from grader import approval, memory
from grader.approval import ApprovalError
from grader.runner import answers_to_grade

from .conftest import QID, items


def decide_all(store, bid, tiers=("must_review", "spot_check")):
    for r in store.query("SELECT answer_id FROM review_items WHERE batch_id = ? AND decision IS NULL "
                         f"AND tier IN ({','.join('?' * len(tiers))})", (bid, *tiers)):
        approval.approve(store, bid, r["answer_id"])


def test_release_needs_a_decision_on_every_answer(store, batch):
    with pytest.raises(ApprovalError):
        approval.release(store, batch)
    assert store.query("SELECT * FROM released") == []
    decide_all(store, batch)
    approval.approve_remaining(store, batch)
    assert approval.release(store, batch) == 10


def test_bulk_approval_waits_for_must_review_and_spot_check(store, batch):
    with pytest.raises(ApprovalError):
        approval.approve_remaining(store, batch)
    with pytest.raises(ApprovalError):
        approval.approve_pile(store, batch, [f"{QID}.4"])
    decide_all(store, batch)
    assert approval.approve_pile(store, batch, [f"{QID}.4", f"{QID}.5"]) == 2
    assert approval.approve_remaining(store, batch) == 4


def test_reason_is_optional_and_only_a_reason_writes_a_precedent(store, batch):
    out = approval.change_score(store, batch, f"{QID}.0", {"P1": 3, "P2": 0}, "")
    assert out["precedent_id"] is None and store.precedent_count(QID) == 0
    with pytest.raises(ApprovalError):
        approval.change_score(store, batch, f"{QID}.1", {"P1": 3, "P2": 0}, "ok")
    out = approval.change_score(store, batch, f"{QID}.1", {"P1": 3, "P2": 0}, "Both ends tracked earns P1.")
    assert memory.get(store, out["precedent_id"])["changes"] == [{"point_id": "P1", "from": 2.0, "to": 3.0}]


def test_scores_out_of_range_are_refused(store, batch):
    with pytest.raises(ApprovalError):
        approval.change_score(store, batch, f"{QID}.0", {"P1": 3.1, "P2": 0}, "")
    with pytest.raises(ApprovalError):
        approval.change_score(store, batch, f"{QID}.0", {"P1": 4, "P2": 0}, "")


def test_locked_answers_refuse_every_action(store, batch):
    aid = f"{QID}.5"
    approval.lock_for_regrade(store, batch, [aid], None)
    for action in (lambda: approval.approve(store, batch, aid),
                   lambda: approval.change_score(store, batch, aid, {"P1": 3, "P2": 0}, ""),
                   lambda: approval.lock_for_regrade(store, batch, [aid], None)):
        with pytest.raises(ApprovalError):
            action()
    assert any("graded again" in b for b in approval.release_blockers(store, batch))


def test_precedent_regrade_takes_only_cited_points():
    old = items(2, 0)
    merged, applied = approval.precedent_merge(old, items(3, 1, precedent=7))
    assert applied == ["P1"] and [i["awarded"] for i in merged] == [3, 0]
    assert approval.precedent_merge(old, items(1.5, 0))[1] == []  # change without a citation is ignored


def test_precedent_change_moves_a_remaining_answer_to_the_precedent_pile(store, batch):
    aid = f"{QID}.6"
    approval.lock_for_regrade(store, batch, [aid], 1)
    new = store.save_draft(aid, batch, 3.0, items(3, 0, precedent=1), "fb", "fake", "fake", on_topic=True)
    check = approval.apply_regrade(store, batch, aid, {"draft_id": new, "total": 3.0, "items": items(3, 0, precedent=1),
                                                       "feedback": "fb", "tier": "fake", "model": "fake"}, 1)
    assert check["changed"] and check["applied"] == ["P1"]
    row = store.query_one("SELECT tier, busy_since FROM review_items WHERE batch_id = ? AND answer_id = ?", (batch, aid))
    assert row == {"tier": "precedent", "busy_since": None}
    assert approval.accept_precedent(store, batch, 1) == 1


def test_screened_answer_is_graded_only_after_the_ta_clears_it(store, batch):
    aid = f"{QID}.7"
    draft = store.save_draft(aid, batch, 0.0, [], "", "-", "-", status="screened", flags=["injection_suspected"])
    with store.tx() as conn:
        conn.execute("UPDATE review_items SET draft_id = ? WHERE batch_id = ? AND answer_id = ?", (draft, batch, aid))
    with pytest.raises(ApprovalError):
        approval.check_regrade(store, batch, aid, clear_screening=False)
    approval.check_regrade(store, batch, aid, clear_screening=True)


def test_large_spot_check_change_adds_more_spot_checks(store, batch):
    out = approval.change_score(store, batch, f"{QID}.2", {"P1": 3, "P2": 2}, "")
    assert out["escalation"]
    assert store.query_one("SELECT COUNT(*) n FROM review_items WHERE batch_id = ? AND tier = 'spot_check'",
                           (batch,))["n"] == 4


def test_each_answer_is_graded_once(store, batch):
    assert answers_to_grade(store, QID) == []
    store.set_batch_status(batch, QID, "failed")
    assert len(answers_to_grade(store, QID)) == 10


def test_attempt_credit_change_recalculates_unpublished_scores(store, batch):
    approval.approve(store, batch, f"{QID}.0")                                        # decided at 2.0
    approval.change_score(store, batch, f"{QID}.1", {"P1": 3, "P2": 0}, "")            # decided at 3.0
    out = approval.change_attempt_credit(store, QID, 2.5)                              # was 1.5
    assert out["from"] == 1.5 and out["to"] == 2.5
    totals = {r["answer_id"]: (r["draft_total"], r["final_total"]) for r in approval.review_items(store, batch)}
    assert totals[f"{QID}.0"] == (2.5, 2.5)        # on topic, earned 2: the new credit applies
    assert totals[f"{QID}.1"] == (2.5, 3.0)        # the TA's 3 points are above the credit
    assert totals[f"{QID}.5"] == (2.5, None)       # undecided: only the draft changes
    with pytest.raises(ApprovalError):
        approval.change_attempt_credit(store, QID, 5)
    with pytest.raises(ApprovalError):
        approval.change_attempt_credit(store, QID, -1)


def test_attempt_credit_waits_for_grading_and_regrades(store, batch):
    approval.lock_for_regrade(store, batch, [f"{QID}.5"], None)
    with pytest.raises(ApprovalError):
        approval.change_attempt_credit(store, QID, 2.0)
    store.set_batch_status(batch, QID, "grading")
    with pytest.raises(ApprovalError):
        approval.change_attempt_credit(store, QID, 2.0)


def test_attempt_credit_leaves_published_grades_alone(store, batch):
    decide_all(store, batch)
    approval.approve_remaining(store, batch)
    approval.release(store, batch)
    out = approval.change_attempt_credit(store, QID, 2.5)
    assert out["published_batches"] == 1 and out["changed"] == 0
    assert {r["total"] for r in store.query("SELECT total FROM released")} == {2.0}
