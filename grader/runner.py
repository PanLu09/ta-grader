"""Runs batches for the web app: grading in a background thread, then resuming the paused graph when
the TA publishes. The LangGraph checkpointer is a SQLite file next to the main database, so a batch
waiting for approval survives a restart of the server.

Each answer is graded in one web batch only: "Grade" takes the answers of the question that are not in
a batch yet. A batch that failed gives its answers back. A batch that was still grading when the server
stopped has no thread any more; it is marked failed at startup so its answers can be graded again.

Grading again (after a TA score change creates a precedent, or when the TA clicks "Grade again") runs
in one background worker. The answers are locked in the database first (approval.lock_for_regrade);
answers still locked at startup were interrupted by a restart, and the worker grades them again."""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import uuid
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import approval, memory
from .batch import MAX_WORKERS, build_batch_graph
from .config import Settings
from .grading import grade_answer
from .guardrails import CallBudget
from .llm import LLMRouter
from .store import Store

ACTIVE_STATUSES = ("grading", "awaiting_approval", "released")


class AlreadyGraded(ValueError):
    """Every answer of the question is already in a batch; batch_id is the latest one."""

    def __init__(self, message: str, batch_id: str | None):
        super().__init__(message)
        self.batch_id = batch_id


def answers_to_grade(store: Store, question_id: str) -> list[str]:
    """Answers of the question that no active web batch covers. Batches created before the answer list
    was stored covered the whole question."""
    all_ids = [a["id"] for a in store.answers_for(question_id)]
    taken: set[str] = set()
    for b in store.query("SELECT answer_ids_json FROM batches WHERE question_id = ? AND status IN (?, ?, ?)",
                         (question_id, *ACTIVE_STATUSES)):
        taken |= set(json.loads(b["answer_ids_json"])) if b["answer_ids_json"] else set(all_ids)
    return [a for a in all_ids if a not in taken]


def latest_batch(store: Store, question_id: str) -> dict[str, Any] | None:
    return store.query_one("SELECT * FROM batches WHERE question_id = ? AND status IN (?, ?, ?) "
                           "ORDER BY created_at DESC LIMIT 1", (question_id, *ACTIVE_STATUSES))


class BatchRunner:
    def __init__(self, settings: Settings, store: Store):
        self.store = store
        self.router = LLMRouter(settings, store)
        conn = sqlite3.connect(settings.data_dir / "checkpoints.db", check_same_thread=False)
        self.checkpointer = SqliteSaver(conn)
        self.graph = build_batch_graph(self.router, store, checkpointer=self.checkpointer,
                                       on_progress=self._progress, on_stage=self._stage)
        self.progress: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._mark_orphans()
        self._jobs: queue.Queue[tuple[str, list[str], int | None]] = queue.Queue()
        threading.Thread(target=self._work, name="regrade-worker", daemon=True).start()
        self._resume_locked()

    def _mark_orphans(self) -> None:
        """Grading threads do not survive a restart: a batch still marked grading is marked failed."""
        for b in self.store.query("SELECT id, question_id FROM batches WHERE status = 'grading'"):
            self.store.set_batch_status(b["id"], b["question_id"], "failed")
            self.store.audit(b["id"], None, "batch_failed",
                             {"error": "The server stopped while this batch was being graded."})

    def _progress(self, batch_id: str, done: int, total: int) -> None:
        with self._lock:
            self.progress.setdefault(batch_id, {}).update(graded=done, total=total)

    def _stage(self, batch_id: str, stage: str) -> None:
        with self._lock:
            self.progress.setdefault(batch_id, {}).update(stage=stage)

    def _config(self, batch_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": batch_id}}

    def start(self, question_id: str) -> str:
        """Start a batch with the answers not graded yet. Two quick clicks cannot start two batches:
        the check and the insert happen under one lock."""
        with self._start_lock:
            if not self.store.answers_for(question_id):
                raise ValueError("This question has no student answers yet.")
            ids = answers_to_grade(self.store, question_id)
            if not ids:
                latest = latest_batch(self.store, question_id)
                raise AlreadyGraded(f"Every answer of {question_id} is already in a batch.",
                                    latest["id"] if latest else None)
            batch_id = f"batch-{question_id}-{uuid.uuid4().hex[:6]}"
            self.store.create_batch(batch_id, question_id, ids)
        with self._lock:
            self.progress[batch_id] = {"graded": 0, "total": len(ids), "error": None, "stage": "screen",
                                       "started": time.time()}

        def run() -> None:
            try:
                self.graph.invoke({
                    "batch_id": batch_id, "question": self.store.get_question(question_id),
                    "rubric": self.store.get_rubric(question_id), "answer_ids": ids, "with_approval": True,
                    "use_precedents": True,
                }, self._config(batch_id))
            except Exception as exc:  # shown on the progress page
                self.store.set_batch_status(batch_id, question_id, "failed")
                self.store.audit(batch_id, None, "batch_failed", {"error": f"{type(exc).__name__}: {exc}"[:300]})
                with self._lock:
                    self.progress[batch_id]["error"] = f"{type(exc).__name__}: {exc}"[:300]

        threading.Thread(target=run, name=batch_id, daemon=True).start()
        return batch_id

    def publish(self, batch_id: str) -> str | None:
        """Resume the paused graph with the TA's release decision. Returns the refusal reason, if any."""
        state = self.graph.get_state(self._config(batch_id))
        if not state.next or "await_approval" not in state.next:
            return "This batch is not waiting for approval."
        self.graph.invoke(Command(resume={"action": "release"}), self._config(batch_id))
        after = self.graph.get_state(self._config(batch_id))
        return after.values.get("release_error") if after.next else None

    def waiting_for_approval(self, batch_id: str) -> bool:
        state = self.graph.get_state(self._config(batch_id))
        return bool(state.next) and "await_approval" in state.next

    # ---- grading again with precedents --------------------------------------------------------

    def propagate(self, batch_id: str, answer_id: str, precedent_id: int) -> list[str]:
        """After a TA change on answer_id: lock and grade again the undecided answers of its group."""
        targets = approval.same_group_pending(self.store, batch_id, answer_id)
        if targets:
            approval.lock_for_regrade(self.store, batch_id, targets, precedent_id)
            self._jobs.put((batch_id, targets, precedent_id))
        return targets

    def regrade(self, batch_id: str, answer_id: str, clear_screening: bool = False) -> None:
        """The TA's "Grade again": same queue and lock, no specific precedent (all are shown).
        clear_screening: the TA says a flagged answer contains no instructions; it is graded normally."""
        approval.check_regrade(self.store, batch_id, answer_id, clear_screening)
        if clear_screening:
            self.store.audit(batch_id, answer_id, "screening_cleared", {"by": "TA"})
        approval.lock_for_regrade(self.store, batch_id, [answer_id], None)
        self._jobs.put((batch_id, [answer_id], None))

    def _resume_locked(self) -> None:
        rows = self.store.query("SELECT r.batch_id, r.answer_id, r.busy_precedent FROM review_items r "
                                "JOIN batches b ON b.id = r.batch_id WHERE r.busy_since IS NOT NULL "
                                "AND b.status = 'awaiting_approval' ORDER BY r.batch_id, r.answer_id")
        jobs: dict[tuple[str, int | None], list[str]] = {}
        for r in rows:
            jobs.setdefault((r["batch_id"], r["busy_precedent"]), []).append(r["answer_id"])
        for (batch_id, precedent_id), ids in jobs.items():
            self.store.audit(batch_id, None, "regrade_resumed", {"answers": ids, "precedent_id": precedent_id})
            self._jobs.put((batch_id, ids, precedent_id))

    def _work(self) -> None:
        while True:
            batch_id, answer_ids, precedent_id = self._jobs.get()
            try:
                self._regrade_all(batch_id, answer_ids, precedent_id)
            except Exception as exc:  # never leave answers locked
                for aid in answer_ids:
                    try:
                        approval.apply_regrade(self.store, batch_id, aid, None, precedent_id,
                                               f"{type(exc).__name__}: {exc}"[:300])
                    except Exception:
                        pass

    def _regrade_all(self, batch_id: str, answer_ids: list[str], precedent_id: int | None) -> None:
        batch = self.store.query_one("SELECT question_id FROM batches WHERE id = ?", (batch_id,))
        precedents = memory.for_question(self.store, batch["question_id"])
        context = {r["answer_id"]: r for r in approval.review_items(self.store, batch_id)}
        keep = ("split_from_group", "group_spread")
        budget = CallBudget(len(answer_ids))

        def one(aid: str) -> None:
            item = context[aid]
            # A screened answer is only locked for grading after the TA cleared it (approval.check_regrade).
            carry = [f for f in item["flags"] if f in keep] + (["screening_cleared"] if item["status"] == "screened" else [])
            try:
                result = grade_answer(self.router, self.store, aid, run_id=batch_id, precedents=precedents,
                                      group_id=item.get("group_id"), carry_flags=carry, budget=budget)
            except Exception as exc:
                approval.apply_regrade(self.store, batch_id, aid, None, precedent_id, f"{type(exc).__name__}: {exc}"[:300])
                return
            approval.apply_regrade(self.store, batch_id, aid, result, precedent_id)

        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            list(pool.map(one, answer_ids))
