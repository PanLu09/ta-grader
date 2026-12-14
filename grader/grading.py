"""Grading of a single answer outside a batch (no group plan): runs the answer graph and stores the draft."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

from .llm import LLMRouter
from .store import Store


class GradingError(RuntimeError):
    pass


def compute_total(question: dict[str, Any], items: list[dict[str, Any]], on_topic: bool) -> dict[str, Any]:
    """Totals are computed in code, never taken from the model.

    Attempt credit: the TA sets a fixed value in the rubric. The model only says whether the answer is
    on topic; the same value is applied to every on-topic answer that earned less than it.
    """
    points_total = round(sum(float(item.get("awarded") or 0) for item in items), 2)
    attempt_credit = float(question.get("attempt_credit") or 0)
    floor_applied = on_topic and points_total < attempt_credit
    return {"total": attempt_credit if floor_applied else points_total, "points_total": points_total,
            "floor_applied": floor_applied}


@lru_cache(maxsize=4)
def _graph(router: LLMRouter):
    from .graph import build_answer_graph  # local import: graph.py imports this module's peers
    return build_answer_graph(router)


def grade_answer(router: LLMRouter, store: Store, answer_id: str, *, run_id: str | None = None,
                 only: Iterable[str] | None = None, precedents: list[dict[str, Any]] | None = None,
                 group_id: str | None = None, carry_flags: Iterable[str] = (), budget: Any = None) -> dict[str, Any]:
    """precedents: TA precedents to show the grader (the web app passes them; evaluations do not).
    group_id and carry_flags keep the batch-level context of an answer that is graded again."""
    answer = store.get_answer(answer_id)
    question = store.get_question(answer["question_id"])
    rubric = store.get_rubric(question["id"])
    if not rubric:
        raise GradingError(f"no rubric loaded for question {question['id']}")

    state = _graph(router).invoke({
        "question": question, "rubric": rubric, "answer_text": answer["text"],
        "run_id": run_id, "only": list(only) if only else None, "precedents": precedents,
        "answer_id": answer_id, "budget": budget,
    })
    flags = [*state["flags"], *(f for f in carry_flags if f not in state["flags"])]
    totals = compute_total(question, state["items"], state["on_topic"])
    draft_id = store.save_draft(
        answer_id, run_id, totals["total"], state["items"], state["feedback"], state["tier"], state["model"],
        points_total=totals["points_total"], on_topic=state["on_topic"], floor_applied=totals["floor_applied"],
        history=state["history"], status=state["status"], flags=flags, revisions=state["revisions"],
        group_id=group_id,
    )
    return {
        "draft_id": draft_id, "answer_id": answer_id, **totals, "on_topic": state["on_topic"],
        "items": state["items"], "feedback": state["feedback"], "status": state["status"],
        "flags": flags, "revisions": state["revisions"], "history": state["history"],
        "tier": state["tier"], "model": state["model"],
    }
