"""Batch grading graph (LangGraph):

    screen_inputs -> plan_groups -> grade_answers -> compare_with_groups -> recheck -> check_group_spread
        -> save -> await_approval (interrupt: waits for the TA) -> release --(rules not met)--> await_approval

- screen_inputs is the input screening guardrail (screening.py): answers that contain instructions to
  the grader are not planned or graded; they go to the TA as must-review with the sentence marked.
- Every model call of the batch is charged to one guardrails.CallBudget; an answer that runs out
  goes to the TA, and the batch stops calling the model when the batch budget is used up.

- plan_groups is the plan: one call reads the whole batch, groups the answers by approach or
  misconception and states, per group, the expected level of each rubric point.
- grade_answers grades every answer independently (the grader does not see the plan).
- compare_with_groups and recheck are the first self-correction point: where an independent grade
  disagrees with its group's expectation, only those points are re-checked with the group context.
  If the grader keeps its score, the answer is moved out of the group into its own group, so the
  plan is revised during execution, and it is flagged "split_from_group" for the TA, because the
  two readings of that answer still disagree. Answers whose score changed are flagged "rechecked".
- check_group_spread is the second: members of one group whose totals still differ from the group
  median by more than one point are flagged for the TA.
- save stores the drafts and, in the approval flow, sorts the answers into review tiers.
- await_approval pauses the graph with interrupt(); with a checkpointer the paused batch survives a
  restart. release runs only when the TA resumes it, and approval.release() refuses to publish unless
  every answer carries a TA decision; a refusal sends the graph back to await_approval.
"""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import approval, guardrails, memory
from .guardrails import BudgetExceeded, CallBudget
from .screening import screen_answer

from .grading import compute_total
from .graph import build_answer_graph, call_tool, find_issues, level, merge_items
from .llm import LLMRouter
from .prompts import LEVELS, SUBMIT_GROUPS_TOOL, SUBMIT_REVISION_TOOL, group_plan_messages, recheck_messages
from .store import Store

MAX_WORKERS = 4
SPREAD_LIMIT = 1.0


class BatchState(TypedDict, total=False):
    batch_id: str
    question: dict[str, Any]
    rubric: list[dict[str, Any]]
    answer_ids: list[str]
    graded_ids: list[str]                 # answers that passed input screening
    screening: dict[str, dict[str, Any]]  # answer id -> screening result
    only: list[str] | None
    groups: list[dict[str, Any]]          # {group_id, description, member_ids, expected: {point_id: level}}
    results: dict[str, dict[str, Any]]    # answer id -> draft
    failures: list[dict[str, Any]]
    mismatches: dict[str, list[dict[str, str]]]
    adjustments: list[dict[str, Any]]     # revisions of the plan
    events: list[dict[str, Any]]
    with_approval: bool
    use_precedents: bool                  # the web app grades with TA precedents; evaluations do not
    self_correction: bool                 # False only in the ablation: no group plan, no re-check, no revisions
    draft_ids: dict[str, int]
    decision: dict[str, Any]
    release_error: str | None
    released: int


def normalize_groups(raw: list[dict[str, Any]], answer_ids: list[str],
                     rubric: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep every answer in exactly one group; answers the plan left out get their own group."""
    valid_points = {p["point_id"] for p in rubric}
    remaining = set(answer_ids)
    groups, used_ids = [], set()
    for g in raw:
        gid = str(g.get("group_id") or f"group-{len(groups) + 1}")
        while gid in used_ids:
            gid += "+"
        members = [m for m in (str(x) for x in g.get("member_ids") or []) if m in remaining]
        if not members:
            continue
        remaining -= set(members)
        used_ids.add(gid)
        expected = {str(e.get("point_id")): e.get("level") for e in g.get("expected") or []
                    if str(e.get("point_id")) in valid_points and e.get("level") in LEVELS}
        groups.append({"group_id": gid, "description": str(g.get("description") or ""),
                       "member_ids": members, "expected": expected})
    left_out = [a for a in answer_ids if a in remaining]
    for aid in left_out:
        groups.append({"group_id": f"ungrouped-{aid}", "description": "Not placed in any group by the plan",
                       "member_ids": [aid], "expected": {}})
    return groups, left_out


def group_of(groups: list[dict[str, Any]], answer_id: str) -> dict[str, Any] | None:
    return next((g for g in groups if answer_id in g["member_ids"]), None)


def build_batch_graph(router: LLMRouter, store: Store, *, checkpointer: Any = None,
                      on_progress: Callable[[str, int, int], None] | None = None,
                      on_stage: Callable[[str, str], None] | None = None):
    """on_progress(batch_id, graded, total) and on_stage(batch_id, stage) feed the web progress page.
    Stages: screen, plan, grade, recheck, sort."""
    answer_graph = build_answer_graph(router)
    budgets: dict[str, CallBudget] = {}   # one per running batch; not graph state (not checkpointed)

    def budget(state: BatchState) -> CallBudget:
        return budgets.setdefault(state["batch_id"], CallBudget(len(state["answer_ids"])))

    def screen_inputs(state: BatchState) -> dict[str, Any]:
        stage(state, "screen")
        b = budget(state)

        def run(aid: str) -> tuple[str, dict[str, Any]]:
            try:
                return aid, screen_answer(router, store.get_answer(aid)["text"], run_id=state["batch_id"],
                                          answer_id=aid, budget=b, only=state.get("only"))
            except BudgetExceeded as exc:  # fail closed
                return aid, {"flagged": True, "by": "error", "rule": "call budget", "quote": "", "error": str(exc)}

        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            screening = dict(pool.map(run, state["answer_ids"]))
        flagged = [a for a in state["answer_ids"] if screening[a]["flagged"]]
        return {"screening": screening, "graded_ids": [a for a in state["answer_ids"] if a not in flagged],
                "events": [{"step": "screen_inputs", "flagged": flagged, "guardrails": guardrails.status()}]}

    def stage(state: BatchState, name: str) -> None:
        if on_stage:
            on_stage(state["batch_id"], name)

    def plan_groups(state: BatchState) -> dict[str, Any]:
        stage(state, "plan")
        events = list(state.get("events", []))
        if not state["graded_ids"]:
            return {"groups": [], "adjustments": [], "failures": [], "results": {},
                    "events": [*events, {"step": "plan_groups", "groups": 0, "left_out": []}]}
        if state.get("self_correction") is False:
            # Ablation: no plan. Every answer is its own group with no expectations, so compare_with_groups,
            # recheck and check_group_spread find nothing to do.
            groups, _ = normalize_groups([], state["graded_ids"], state["rubric"])
            return {"groups": groups, "adjustments": [], "failures": [], "results": {},
                    "events": [*events, {"step": "plan_groups", "skipped": "self-correction off"}]}
        answers = [store.get_answer(a) for a in state["graded_ids"]]
        result, args = call_tool(router, group_plan_messages(state["question"], state["rubric"], answers),
                                 SUBMIT_GROUPS_TOOL, "plan", state["batch_id"], state.get("only"), budget(state))
        groups, left_out = normalize_groups(args.get("groups") or [], state["graded_ids"], state["rubric"])
        return {"groups": groups, "adjustments": [], "failures": [], "results": {},
                "events": [*events, {"step": "plan_groups", "groups": len(groups), "left_out": left_out,
                                     "tier": result.tier}]}

    def grade_answers(state: BatchState) -> dict[str, Any]:
        stage(state, "grade")
        question, rubric = state["question"], state["rubric"]
        precedents = memory.for_question(store, question["id"]) if state.get("use_precedents") else None
        b = budget(state)

        def grade_one(answer_id: str) -> dict[str, Any]:
            answer = store.get_answer(answer_id)
            out = answer_graph.invoke({"question": question, "rubric": rubric, "answer_text": answer["text"],
                                       "run_id": state["batch_id"], "only": state.get("only"),
                                       "precedents": precedents, "answer_id": answer_id, "budget": b,
                                       "max_revisions": 0 if state.get("self_correction") is False else None})
            return {"answer_id": answer_id, "items": out["items"], "feedback": out["feedback"],
                    "on_topic": out["on_topic"], "status": out["status"], "flags": out["flags"],
                    "revisions": out["revisions"], "history": out["history"], "tier": out["tier"],
                    "model": out["model"], **compute_total(question, out["items"], out["on_topic"])}

        results, failures = {}, []
        total = len(state["graded_ids"])
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            futures = {pool.submit(grade_one, aid): aid for aid in state["graded_ids"]}
            for done, fut in enumerate(as_completed(futures), start=1):
                aid = futures[fut]
                try:
                    results[aid] = fut.result()
                except Exception as exc:  # reported; the answer goes to the TA as must-review
                    failures.append({"answer_id": aid, "error": f"{type(exc).__name__}: {exc}"[:300],
                                     "flag": "budget_exceeded" if isinstance(exc, BudgetExceeded) else "grading_failed"})
                if on_progress:
                    on_progress(state["batch_id"], done, total)
        for aid, r in results.items():
            g = group_of(state["groups"], aid)
            r["group_id"] = g["group_id"] if g else None
            r["history"] = [{"step": "screen", **state["screening"].get(aid, {})}, *r["history"]]
        return {"results": results, "failures": failures,
                "events": [*state["events"], {"step": "grade_answers", "graded": len(results),
                                              "failed": len(failures)}]}

    def compare_with_groups(state: BatchState) -> dict[str, Any]:
        stage(state, "recheck")
        maxima = {p["point_id"]: float(p["points"]) for p in state["rubric"]}
        mismatches: dict[str, list[dict[str, str]]] = {}
        for g in state["groups"]:
            for aid in g["member_ids"]:
                r = state["results"].get(aid)
                if not r or r["status"] != "graded":
                    continue
                awarded = {str(i.get("point_id")): float(i.get("awarded") or 0) for i in r["items"]}
                diffs = [{"point_id": pid, "expected": exp, "actual": level(maxima[pid], awarded.get(pid, 0.0))}
                         for pid, exp in g["expected"].items()
                         if level(maxima[pid], awarded.get(pid, 0.0)) != exp]
                if diffs:
                    mismatches[aid] = diffs
        points = sum(len(v) for v in mismatches.values())
        return {"mismatches": mismatches,
                "events": [*state["events"], {"step": "compare_with_groups", "answers": len(mismatches),
                                              "points": points}]}

    def recheck(state: BatchState) -> dict[str, Any]:
        question, rubric = state["question"], state["rubric"]
        maxima = {p["point_id"]: float(p["points"]) for p in rubric}
        results = {aid: dict(r) for aid, r in state["results"].items()}
        groups = [dict(g, member_ids=list(g["member_ids"])) for g in state["groups"]]
        adjustments = list(state.get("adjustments", []))

        def run(aid: str) -> tuple[str, dict[str, Any] | None, str | None]:
            r, g = results[aid], group_of(groups, aid)
            try:
                result, args = call_tool(router, recheck_messages(question, rubric, store.get_answer(aid)["text"],
                                                                  r["items"], g, state["mismatches"][aid]),
                                         SUBMIT_REVISION_TOOL, "recheck", state["batch_id"], state.get("only"),
                                         budget(state), aid)
            except Exception as exc:
                return aid, None, f"{type(exc).__name__}: {exc}"[:300]
            return aid, args, None

        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            outcomes = list(pool.map(run, list(state["mismatches"])))

        changed = kept_total = 0
        for aid, args, error in outcomes:
            r, diffs = results[aid], state["mismatches"][aid]
            if error:
                r["history"] = [*r["history"], {"step": "recheck", "error": error}]
                continue
            targets = {d["point_id"] for d in diffs}
            proposed = {str(i.get("point_id")): i for i in args.get("items") or [] if str(i.get("point_id")) in targets}
            text = store.get_answer(aid)["text"]
            # Entries that fail the automatic checks are discarded; the earlier verified entry stays.
            valid = {pid: i for pid, i in proposed.items() if not find_issues(
                [p for p in rubric if p["point_id"] == pid], [i], text)}
            r["items"] = merge_items(r["items"], valid)
            r.update(compute_total(question, r["items"], r["on_topic"]))
            awarded = {str(i.get("point_id")): float(i.get("awarded") or 0) for i in r["items"]}
            kept = [d for d in diffs if level(maxima[d["point_id"]], awarded.get(d["point_id"], 0.0)) != d["expected"]]
            changed += len(diffs) - len(kept)
            kept_total += len(kept)
            r["revisions"] = r.get("revisions", 0) + 1
            if len(kept) < len(diffs):
                # Score changed to match the group after re-check: shown on the card, not must-review.
                r["flags"] = [*r["flags"], "rechecked"]
            if kept:
                # The two readings still disagree; the TA decides (must-review in the approval page).
                r["flags"] = [*r["flags"], "split_from_group"]
            r["history"] = [*r["history"], {"step": "recheck", "differences": diffs, "revised": list(valid.values()),
                                            "discarded": sorted(set(proposed) - set(valid)),
                                            "kept": [d["point_id"] for d in kept]}]
            if kept:  # the grader stands by its reading: revise the plan, this answer leaves the group
                old = group_of(groups, aid)
                old["member_ids"].remove(aid)
                new_id = f"{old['group_id']}/split-{aid}"
                groups.append({"group_id": new_id,
                               "description": f"Moved out of “{old['description']}” after a re-check",
                               "member_ids": [aid],
                               "expected": {pid: level(maxima[pid], awarded.get(pid, 0.0)) for pid in maxima}})
                r["group_id"] = new_id
                adjustments.append({"answer_id": aid, "from_group": old["group_id"], "to_group": new_id,
                                    "points": [d["point_id"] for d in kept]})
        groups = [g for g in groups if g["member_ids"]]
        return {"results": results, "groups": groups, "adjustments": adjustments,
                "events": [*state["events"], {"step": "recheck", "answers": len(outcomes),
                                              "points_changed": changed, "points_kept": kept_total,
                                              "answers_moved": len(adjustments)}]}

    def check_group_spread(state: BatchState) -> dict[str, Any]:
        results = {aid: dict(r) for aid, r in state["results"].items()}
        flagged = []
        for g in state["groups"]:
            members = [results[a] for a in g["member_ids"] if a in results and results[a]["status"] == "graded"]
            if len(members) < 2:
                continue
            median = statistics.median(m["total"] for m in members)
            for m in members:
                if abs(m["total"] - median) > SPREAD_LIMIT:
                    m["flags"] = [*m["flags"], "group_spread"]
                    flagged.append(m["answer_id"])
        return {"results": results,
                "events": [*state["events"], {"step": "check_group_spread", "flagged": flagged}]}

    def save(state: BatchState) -> dict[str, Any]:
        stage(state, "sort")
        draft_ids = {}
        for aid, r in state["results"].items():
            draft_ids[aid] = store.save_draft(
                aid, state["batch_id"], r["total"], r["items"], r["feedback"], r["tier"], r["model"],
                points_total=r["points_total"], on_topic=r["on_topic"], floor_applied=r["floor_applied"],
                history=r["history"], status=r["status"], flags=r["flags"], revisions=r["revisions"],
                group_id=r.get("group_id"))
        for f in state.get("failures", []):  # failed answers get an empty draft so the TA can grade them
            draft_ids[f["answer_id"]] = store.save_draft(
                f["answer_id"], state["batch_id"], 0.0, [], "", "-", "-", status="failed",
                flags=[f.get("flag", "grading_failed")], history=[{"step": "grade", "error": f["error"]}], revisions=0)
        screened = [a for a in state["answer_ids"] if state["screening"].get(a, {}).get("flagged")]
        for aid in screened:  # not graded automatically: the TA sees the flagged sentence first
            draft_ids[aid] = store.save_draft(
                aid, state["batch_id"], 0.0, [], "", "-", "-", status="screened", flags=["injection_suspected"],
                history=[{"step": "screen", **state["screening"][aid]}], revisions=0)
        used = budgets.pop(state["batch_id"], None)
        status = "awaiting_approval" if state.get("with_approval") else "graded"
        events = [*state["events"], {"step": "save", "screened": screened,
                                     "call_budget": used.summary() if used else None}]
        store.save_batch(state["batch_id"], state["question"]["id"], status, state["groups"],
                         state.get("adjustments", []), events)
        if state.get("with_approval"):
            drafts = {**state["results"], **{f["answer_id"]: {"status": "failed", "flags": [f.get("flag", "")]}
                                             for f in state.get("failures", [])},
                      **{a: {"status": "screened", "flags": ["injection_suspected"]} for a in screened}}
            tiers, review_state = approval.assign_tiers(drafts, state["batch_id"],
                                                        store.precedent_count(state["question"]["id"]))
            approval.init_review(store, state["batch_id"], draft_ids, tiers, review_state)
        return {"draft_ids": draft_ids}

    def await_approval(state: BatchState) -> dict[str, Any]:
        decision = interrupt({"batch_id": state["batch_id"], "waiting_for": "TA approval",
                              "last_error": state.get("release_error")})
        return {"decision": decision}

    def release(state: BatchState) -> dict[str, Any]:
        if (state.get("decision") or {}).get("action") != "release":
            return {"release_error": "unknown action"}
        try:
            return {"release_error": None, "released": approval.release(store, state["batch_id"])}
        except approval.ApprovalError as exc:
            return {"release_error": str(exc)}

    graph = StateGraph(BatchState)
    for name, fn in [("screen_inputs", screen_inputs), ("plan_groups", plan_groups), ("grade_answers", grade_answers),
                     ("compare_with_groups", compare_with_groups), ("recheck", recheck),
                     ("check_group_spread", check_group_spread), ("save", save),
                     ("await_approval", await_approval), ("release", release)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "screen_inputs")
    graph.add_edge("screen_inputs", "plan_groups")
    graph.add_edge("plan_groups", "grade_answers")
    graph.add_edge("grade_answers", "compare_with_groups")
    graph.add_edge("compare_with_groups", "recheck")
    graph.add_edge("recheck", "check_group_spread")
    graph.add_edge("check_group_spread", "save")
    graph.add_conditional_edges("save", lambda s: "await_approval" if s.get("with_approval") else END,
                                {"await_approval": "await_approval", END: END})
    graph.add_edge("await_approval", "release")
    graph.add_conditional_edges("release", lambda s: "await_approval" if s.get("release_error") else END,
                                {"await_approval": "await_approval", END: END})
    return graph.compile(checkpointer=checkpointer)


def grade_question(router: LLMRouter, store: Store, question_id: str, *, batch_id: str,
                   answer_ids: Iterable[str] | None = None, only: Iterable[str] | None = None,
                   self_correction: bool = True) -> BatchState:
    """Grade a whole question without the approval step (command line and evaluations). No precedents
    are used; self_correction=False is the ablation of the planning and self-correction feature."""
    ids = list(answer_ids) if answer_ids else [a["id"] for a in store.answers_for(question_id)]
    return build_batch_graph(router, store).invoke({
        "batch_id": batch_id, "question": store.get_question(question_id),
        "rubric": store.get_rubric(question_id), "answer_ids": ids, "only": list(only) if only else None,
        "self_correction": self_correction,
    })
