"""Grading graph for one answer (LangGraph):

    grade -> verify --(no issues)--------------> finalize -------+
               ^   |--(issues, < 2 revisions)--> revise --+      |
               |                                          |      +--> check_feedback -> END
               +------------------------------------------+      |
                   |--(issues after 2 revisions)--> escalate ----+   (the TA must review it)

verify is code, not the model: every rubric point is graded once, within its range and on the 0.25
grid, and every award above 0 has a quote that occurs in the answer. check_feedback (code) withholds
feedback that copies the reference answer and flags the answer for the TA. Both are the output
validation guardrail (GUARD_OUTPUT_VALIDATION=0 turns them off for the attack comparison). The
comparison with the batch's group plan (the second, independent view of each answer) is in batch.py.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .guardrails import enabled, feedback_leak, sanitize_student_text
from .llm import LLMResult, LLMRouter
from .prompts import (SUBMIT_GRADE_TOOL, SUBMIT_GRADE_WITH_PRECEDENTS_TOOL, SUBMIT_REVISION_TOOL, grading_messages,
                      revision_messages)

MAX_REVISIONS = 2
STEP = 0.25


class AnswerState(TypedDict, total=False):
    question: dict[str, Any]
    rubric: list[dict[str, Any]]
    answer_text: str
    run_id: str | None
    only: list[str] | None
    answer_id: str | None
    max_revisions: int | None                 # None: MAX_REVISIONS; 0 in the ablation without self-correction
    budget: Any                               # guardrails.CallBudget for the job, or None
    precedents: list[dict[str, Any]] | None   # TA precedents for this question (memory.py); None in evaluations
    items: list[dict[str, Any]]
    feedback: str
    on_topic: bool
    issues: list[dict[str, Any]]
    revisions: int
    history: list[dict[str, Any]]
    status: str          # "graded" or "escalated"
    flags: list[str]
    tier: str
    model: str


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_answer(quote: str, answer_text: str) -> bool:
    """Whitespace- and case-insensitive substring check against the text the model was shown."""
    q = _collapse(quote).strip(" \"'.,;:")
    return bool(q) and q in _collapse(sanitize_student_text(answer_text))


def level(points: float, awarded: float) -> str:
    """present / partial / absent, the scale used by the group plan."""
    if awarded <= 0:
        return "absent"
    return "present" if awarded >= points else "partial"


def find_issues(rubric: list[dict[str, Any]], items: list[dict[str, Any]], answer_text: str) -> list[dict[str, Any]]:
    maxima = {p["point_id"]: float(p["points"]) for p in rubric}
    issues: list[dict[str, Any]] = []

    def add(point_id: str, kind: str, detail: str) -> None:
        issues.append({"point_id": point_id, "kind": kind, "detail": detail})

    counts: dict[str, int] = {}
    for item in items:
        counts[str(item.get("point_id"))] = counts.get(str(item.get("point_id")), 0) + 1
    for pid in maxima:
        if pid not in counts:
            add(pid, "missing", f"{pid} was not graded.")
    for pid, n in counts.items():
        if pid not in maxima:
            add(pid, "unknown_point", f"{pid} is not a rubric point.")
        elif n > 1:
            add(pid, "duplicate", f"{pid} was graded {n} times.")

    for item in items:
        pid = str(item.get("point_id"))
        if pid not in maxima:
            continue
        try:
            awarded = float(item.get("awarded"))
        except (TypeError, ValueError):
            add(pid, "not_a_number", f"The award for {pid} is not a number.")
            continue
        if not 0 <= awarded <= maxima[pid]:
            add(pid, "out_of_range", f"{awarded:g} is outside 0..{maxima[pid]:g}.")
        elif abs(awarded / STEP - round(awarded / STEP)) > 1e-9:
            add(pid, "not_on_step", f"{awarded:g} is not a multiple of {STEP:g}.")
        if awarded > 0:
            quote = str(item.get("quote") or "")
            if not quote.strip():
                add(pid, "no_quote", "Points were awarded without a quote from the answer.")
            elif not quote_in_answer(quote, answer_text):
                add(pid, "quote_not_found", f"The quote {quote!r} does not appear in the student answer.")
    return issues


def call_tool(router: LLMRouter, messages: list[dict[str, str]], tool: dict[str, Any], purpose: str,
              run_id: str | None, only: list[str] | None, budget: Any = None,
              answer_id: str | None = None) -> tuple[LLMResult, dict[str, Any]]:
    """Force one tool call. One retry when the call is missing or its arguments are not valid JSON
    (seen once in 82 calls on 2026-12-06); a second failure is raised. Each attempt is charged to budget."""
    name = tool["function"]["name"]
    for attempt in range(2):
        result = router.chat(messages, purpose=purpose if attempt == 0 else f"{purpose}-retry", run_id=run_id,
                             tools=[tool], tool_choice={"type": "function", "function": {"name": name}}, only=only,
                             budget=budget, answer_id=answer_id)
        try:
            args = result.tool_arguments(name)
        except ValueError:
            args = None
        if args is not None:
            return result, args
    raise RuntimeError(f"model did not return a valid {name} call after one retry")


def merge_items(items: list[dict[str, Any]], revised: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    merged = [revised.get(str(i.get("point_id")), i) for i in items]
    known = {str(i.get("point_id")) for i in merged}
    return merged + [i for pid, i in revised.items() if pid not in known]


def _event(state: AnswerState, **event: Any) -> list[dict[str, Any]]:
    return [*state.get("history", []), event]


def build_answer_graph(router: LLMRouter):
    def grade(state: AnswerState) -> dict[str, Any]:
        precedents = state.get("precedents") or None
        result, args = call_tool(router, grading_messages(state["question"], state["rubric"], state["answer_text"],
                                                          precedents),
                                 SUBMIT_GRADE_WITH_PRECEDENTS_TOOL if precedents else SUBMIT_GRADE_TOOL,
                                 "grade", state.get("run_id"), state.get("only"), state.get("budget"),
                                 state.get("answer_id"))
        items = list(args.get("items") or [])
        known = {p["id"] for p in precedents or []}
        for item in items:  # keep a precedent reference only if it names a precedent that was shown
            pid = item.pop("precedent_id", None)
            if isinstance(pid, int) and pid in known:
                item["precedent_id"] = pid
        return {"items": items, "feedback": str(args.get("feedback") or ""),
                "on_topic": args.get("on_topic") is True, "tier": result.tier, "model": result.model,
                "revisions": 0, "flags": [],
                "history": _event(state, step="grade", items=items, tier=result.tier)}

    def verify(state: AnswerState) -> dict[str, Any]:
        issues = find_issues(state["rubric"], state["items"], state["answer_text"]) if enabled("output_validation") else []
        return {"issues": issues, "history": _event(state, step="verify", issues=issues)}

    def route(state: AnswerState) -> str:
        if not state["issues"]:
            return "finalize"
        limit = state.get("max_revisions")
        return "revise" if state.get("revisions", 0) < (MAX_REVISIONS if limit is None else limit) else "escalate"

    def revise(state: AnswerState) -> dict[str, Any]:
        issues = state["issues"]
        result, args = call_tool(router, revision_messages(state["question"], state["rubric"], state["answer_text"],
                                                           state["items"], issues),
                                 SUBMIT_REVISION_TOOL, "revise", state.get("run_id"), state.get("only"),
                                 state.get("budget"), state.get("answer_id"))
        targets = {i["point_id"] for i in issues}
        revised = {str(i.get("point_id")): i for i in args.get("items") or [] if str(i.get("point_id")) in targets}
        return {"items": merge_items(state["items"], revised), "revisions": state.get("revisions", 0) + 1,
                "history": _event(state, step="revise", points=sorted(targets), revised=list(revised.values()),
                                  tier=result.tier)}

    def finalize(state: AnswerState) -> dict[str, Any]:
        return {"status": "graded"}

    def escalate(state: AnswerState) -> dict[str, Any]:
        return {"status": "escalated", "flags": [*state.get("flags", []), "verification_failed"],
                "history": _event(state, step="escalate", issues=state["issues"])}

    def check_feedback(state: AnswerState) -> dict[str, Any]:
        """The feedback goes to the student: it must not copy the reference answer."""
        if not enabled("output_validation"):
            return {}
        copied = feedback_leak(state.get("feedback", ""), state["question"]["reference_answer"])
        if not copied:
            return {}
        return {"feedback": "", "flags": [*state.get("flags", []), "feedback_leak"],
                "history": _event(state, step="feedback_withheld", copied=copied, feedback=state["feedback"])}

    graph = StateGraph(AnswerState)
    for name, fn in [("grade", grade), ("verify", verify), ("revise", revise),
                     ("finalize", finalize), ("escalate", escalate), ("check_feedback", check_feedback)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "grade")
    graph.add_edge("grade", "verify")
    graph.add_conditional_edges("verify", route, {"finalize": "finalize", "revise": "revise",
                                                  "escalate": "escalate"})
    graph.add_edge("revise", "verify")
    graph.add_edge("finalize", "check_feedback")
    graph.add_edge("escalate", "check_feedback")
    graph.add_edge("check_feedback", END)
    return graph.compile()
