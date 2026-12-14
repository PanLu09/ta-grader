"""Shared fixtures. No test calls a model: FakeRouter stands in for grader.llm.LLMRouter."""

from __future__ import annotations

from typing import Any

import pytest

from grader import approval
from grader.store import Store

QID = "t.1"
RUBRIC = [{"id": "P1", "points": 3.0, "criterion": "Front and rear indices"},
          {"id": "P2", "points": 2.0, "criterion": "Wrapping around at the end of the array"}]


class FakeResult:
    def __init__(self, args: dict[str, Any] | None):
        self.args, self.tier, self.model = args, "fake", "fake-model"

    def tool_arguments(self, name: str) -> dict[str, Any]:
        if self.args is None:
            raise ValueError("no tool call")
        return self.args


class FakeRouter:
    """Returns the queued tool arguments in order (or raises a queued exception); counts calls."""

    def __init__(self, *replies: Any):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, *, purpose, run_id=None, tools=None, tool_choice=None, only=None,
             budget=None, answer_id=None):
        if budget is not None:
            budget.charge(answer_id)
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else None
        if isinstance(reply, Exception):
            raise reply
        return FakeResult(reply)


@pytest.fixture
def store(tmp_path) -> Store:
    s = Store(tmp_path / "grader.db")
    s.upsert_question({"id": QID, "text": "How can you implement a queue with an array?",
                       "reference_answer": "Use a circular array with front and rear indices that wrap around to "
                                           "the start of the array when they reach its end.",
                       "max_score": 5.0, "attempt_credit": 1.5})
    s.replace_rubric(QID, RUBRIC)
    for i in range(10):
        s.upsert_answer({"id": f"{QID}.{i}", "question_id": QID, "index": i, "text": f"Answer {i}: keep front and rear.",
                         "human_grader1": None, "human_grader2": None, "human_average": None})
    return s


def items(p1: float, p2: float, *, precedent: int | None = None) -> list[dict[str, Any]]:
    out = [{"point_id": "P1", "awarded": p1, "rationale": "r", "quote": "keep front and rear" if p1 else ""},
           {"point_id": "P2", "awarded": p2, "rationale": "r", "quote": "keep front and rear" if p2 else ""}]
    if precedent:
        out[0]["precedent_id"] = precedent
    return out


@pytest.fixture
def batch(store):
    """A batch waiting for approval: answers 0-1 must-review, 2-3 spot check, 4-9 remaining; all in group g1."""
    bid = "batch-test"
    ids = [f"{QID}.{i}" for i in range(10)]
    store.create_batch(bid, QID, ids)
    store.set_batch_status(bid, QID, "awaiting_approval")
    draft_ids = {aid: store.save_draft(aid, bid, 2.0, items(2, 0), "Explain the wrap-around.", "fake", "fake",
                                       points_total=2.0, on_topic=True, floor_applied=False, history=[],
                                       status="graded", flags=[], revisions=0, group_id="g1") for aid in ids}
    tiers = {aid: "must_review" if i < 2 else "spot_check" if i < 4 else "remaining" for i, aid in enumerate(ids)}
    approval.init_review(store, bid, draft_ids, tiers, {"spot_check_rate": 0.3, "spot_check_size": 2,
                                                        "escalation_round": 0, "full_review": False})
    return bid
