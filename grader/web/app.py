"""TA web interface (FastAPI, server-rendered pages). Listens on 127.0.0.1 only; one TA on one machine."""

from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import approval, guardrails, memory
from ..config import load_settings
from ..runner import AlreadyGraded, BatchRunner, answers_to_grade, latest_batch
from ..store import Store
from . import render

HERE = Path(__file__).resolve().parent
QUESTION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
MAX_ANSWERS = 500
MAX_ANSWER_CHARS = 5000
VISIBLE_STATUSES = ("grading", "awaiting_approval", "released", "failed")
TIER_ORDER = ("must_review", "spot_check", "precedent", "remaining")
STEP_TIERS = ("must_review", "spot_check")                       # one answer per page
PILE_TIERS = ("precedent", "remaining")                         # one pile of cards per page
PILE_PAGE = re.compile(r"^(?:precedent-\d+|remaining)-\d+$")        # page ids of piles, e.g. remaining-2
FINISH = "finish"


def create_app() -> FastAPI:
    settings = load_settings()
    store = Store(settings.db_path)
    runner = BatchRunner(settings, store)
    app = FastAPI(title="TA Grader", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(score=render.score, tier_label=render.TIER_LABELS, flag_label=render.FLAG_LABELS,
                                 decision_label=render.DECISION_LABELS, status_text=render.STATUS_TEXT,
                                 mode_text=render.MODE_TEXT)

    def page(request: Request, name: str, **context: Any) -> HTMLResponse:
        context.setdefault("message", request.query_params.get("msg"))
        context.setdefault("error", request.query_params.get("err"))
        return templates.TemplateResponse(request, name, context)

    def back(url: str, *, msg: str | None = None, err: str | None = None, item: str | None = None) -> RedirectResponse:
        params = {k: v for k, v in (("item", item), ("msg", msg), ("err", err)) if v}
        return RedirectResponse(url + (f"?{urlencode(params)}" if params else ""), status_code=303)

    # ---- questions -------------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        questions = store.query(
            "SELECT q.*, (SELECT COUNT(*) FROM answers a WHERE a.question_id = q.id) AS answers, "
            "(SELECT COUNT(*) FROM rubric_points r WHERE r.question_id = q.id) AS points FROM questions q ORDER BY q.id")
        marks = ",".join("?" * len(VISIBLE_STATUSES))
        for q in questions:
            q["to_grade"] = len(answers_to_grade(store, q["id"]))
            q["latest"] = latest_batch(store, q["id"])
            q["precedents"] = store.precedent_count(q["id"])
            q["batches"] = store.query(f"SELECT id, status, created_at FROM batches WHERE question_id = ? "
                                       f"AND status IN ({marks}) ORDER BY created_at DESC", (q["id"], *VISIBLE_STATUSES))
        return page(request, "index.html", questions=questions)

    @app.get("/questions/new", response_class=HTMLResponse)
    def new_question(request: Request):
        return page(request, "question_form.html", form={}, points=[{"criterion": "", "points": ""}] * 2)

    @app.post("/questions")
    async def create_question(request: Request, question_id: str = Form(""), text: str = Form(""),
                              reference_answer: str = Form(""), max_score: str = Form("5"),
                              attempt_credit: str = Form("0"), answers_text: str = Form(""),
                              answers_file: UploadFile | None = File(None)):
        form_data = await request.form()
        criteria, points = form_data.getlist("point_criterion"), form_data.getlist("point_points")
        form = {"question_id": question_id.strip(), "text": text.strip(), "reference_answer": reference_answer.strip(),
                "max_score": max_score, "attempt_credit": attempt_credit, "answers_text": answers_text}
        rows = [{"criterion": c.strip(), "points": p.strip()} for c, p in zip(criteria, points) if c.strip() or p.strip()]
        try:
            file_bytes = await answers_file.read() if answers_file and answers_file.filename else b""
            question, rubric, answers = validate_question(form, rows, file_bytes, store)
        except ValueError as exc:
            return page(request, "question_form.html", form=form, points=rows or [{"criterion": "", "points": ""}],
                        error=str(exc))
        store.upsert_question(question)
        store.replace_rubric(question["id"], rubric)
        for a in answers:
            store.upsert_answer(a)
        store.audit(None, None, "question_created", {"question_id": question["id"], "answers": len(answers),
                                                     "points": len(rubric)})
        return back("/", msg=f"Saved question {question['id']} with {len(answers)} answers.")

    @app.post("/questions/{question_id}/attempt-credit")
    def change_attempt_credit(question_id: str, attempt_credit: str = Form(""), batch_id: str = Form(""),
                              return_item: str = Form("")):
        """Edited under the rubric on the review page; goes back to the same page of that batch."""
        batch = store.query_one("SELECT id FROM batches WHERE id = ? AND question_id = ?", (batch_id, question_id))
        target = f"/batches/{batch['id']}" if batch else "/"
        item = return_item if batch else None
        try:
            outcome = approval.change_attempt_credit(store, question_id, float(attempt_credit))
        except ValueError as exc:  # ApprovalError is a ValueError; float() raises one for a non-number
            msg = str(exc) if isinstance(exc, approval.ApprovalError) else "Attempt credit must be a number."
            return back(target, err=msg, item=item)
        except KeyError:
            return back("/", err="That question does not exist.")
        msg = f"Attempt credit changed from {render.score(outcome['from'])} to {render.score(outcome['to'])}."
        if outcome["open_batches"]:
            msg += f" {outcome['changed']} score{'s' if outcome['changed'] != 1 else ''} not yet published were recalculated."
        if outcome["published_batches"]:
            msg += " Published grades keep the attempt credit they were published with."
        return back(target, msg=msg, item=item)

    @app.post("/questions/{question_id}/grade")
    def start_grading(question_id: str):
        try:
            batch_id = runner.start(question_id)
        except AlreadyGraded as exc:
            if exc.batch_id:
                return back(f"/batches/{exc.batch_id}", msg=f"{exc} This is that batch.")
            return back("/", err=str(exc))
        except (KeyError, ValueError) as exc:
            return back("/", err=str(exc))
        return back(f"/batches/{batch_id}")

    # ---- batches ---------------------------------------------------------------------------

    def batch_or_404(batch_id: str) -> dict[str, Any] | None:
        return store.query_one("SELECT * FROM batches WHERE id = ?", (batch_id,))

    @app.get("/batches/{batch_id}", response_class=HTMLResponse)
    def batch_view(request: Request, batch_id: str):
        batch = batch_or_404(batch_id)
        if batch is None:
            return back("/", err="That batch does not exist.")
        question = store.get_question(batch["question_id"])
        if batch["status"] in ("grading", "failed"):
            progress = dict(runner.progress.get(batch_id, {}))
            if batch["status"] == "failed" and not progress.get("error"):
                last = store.query_one("SELECT detail_json FROM audit_log WHERE batch_id = ? AND action = "
                                       "'batch_failed' ORDER BY id DESC LIMIT 1", (batch_id,))
                progress["error"] = json.loads(last["detail_json"]).get("error") if last else None
            return page(request, "progress.html", batch=batch, question=question, progress=progress)
        if batch["status"] == "released":
            return back(f"/batches/{batch_id}/published")
        return page(request, "review.html",
                    **review_context(store, batch, question, request.query_params.get("item")))

    @app.get("/batches/{batch_id}/progress.json")
    def batch_progress(batch_id: str):
        batch = batch_or_404(batch_id) or {}
        info = runner.progress.get(batch_id, {})
        started = info.get("started")
        return JSONResponse({"status": batch.get("status"), "graded": info.get("graded", 0),
                             "total": info.get("total", 0), "error": info.get("error"),
                             "stage": info.get("stage", "screen"),
                             "elapsed": int(time.time() - started) if started else None})

    @app.post("/batches/{batch_id}/answers/{answer_id}/approve")
    def approve_answer(batch_id: str, answer_id: str, return_to: str = Form("")):
        try:
            approval.approve(store, batch_id, answer_id)
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=pile_or(return_to, answer_id))
        return back(f"/batches/{batch_id}", msg=f"Approved {answer_id}.",
                    item=next_stop(store, batch_id, answer_id, return_to))

    @app.post("/batches/{batch_id}/answers/{answer_id}/change")
    async def change_answer(request: Request, batch_id: str, answer_id: str):
        form_data = await request.form()
        awards = {}
        for key, value in form_data.items():
            if key.startswith("award_"):
                try:
                    awards[key[len("award_"):]] = float(value)
                except ValueError:
                    return back(f"/batches/{batch_id}", err=f"{key[6:]} must be a number.",
                                item=pile_or(str(form_data.get("return_to", "")), answer_id))
        return_to = str(form_data.get("return_to", ""))
        try:
            outcome = approval.change_score(store, batch_id, answer_id, awards, str(form_data.get("reason", "")))
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=pile_or(return_to, answer_id))
        msg = f"Score for {answer_id} changed to {render.score(outcome['total'])}."
        if outcome["precedent_id"]:
            targets = runner.propagate(batch_id, answer_id, outcome["precedent_id"])
            msg += f" Saved as precedent #{outcome['precedent_id']}."
            if targets:
                msg += (f" {len(targets)} undecided answer{'s' if len(targets) != 1 else ''} in the same group "
                        f"{'are' if len(targets) != 1 else 'is'} being graded again with it.")
        if outcome["escalation"]:
            msg += " " + outcome["escalation"]
        return back(f"/batches/{batch_id}", msg=msg, item=next_stop(store, batch_id, answer_id, return_to))

    @app.post("/batches/{batch_id}/answers/{answer_id}/regrade")
    def regrade_answer(batch_id: str, answer_id: str, return_to: str = Form("")):
        try:
            runner.regrade(batch_id, answer_id)
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=pile_or(return_to, answer_id))
        return back(f"/batches/{batch_id}", item=pile_or(return_to, answer_id))

    @app.get("/batches/{batch_id}/answers/{answer_id}/card", response_class=HTMLResponse)
    def answer_card(request: Request, batch_id: str, answer_id: str, return_to: str = ""):
        """One full answer card, opened in a dialog from a pile."""
        batch = batch_or_404(batch_id)
        item = next((i for i in approval.review_items(store, batch_id) if i["answer_id"] == answer_id), None)
        if batch is None or item is None:
            return HTMLResponse("<p>That answer is not in this batch.</p>", status_code=404)
        question = store.get_question(batch["question_id"])
        decorate(item, groups_of(batch))
        return templates.TemplateResponse(request, "card.html", {
            "batch": batch, "question": question, "rubric": store.get_rubric(question["id"]), "it": item,
            "return_to": return_to if PILE_PAGE.match(return_to) else ""})

    @app.post("/batches/{batch_id}/piles/{page_id}/approve")
    async def approve_pile(request: Request, batch_id: str, page_id: str):
        """Approve the waiting answers of one pile. A precedent pile is accepted at any time; a remaining
        pile only after the must-review and spot-check answers are decided (approval.approve_pile)."""
        ids = [str(v) for v in (await request.form()).getlist("answer_id")]
        match = re.match(r"^precedent-(\d+)-\d+$", page_id)
        try:
            if match:
                count = approval.accept_precedent(store, batch_id, int(match.group(1)), ids)
                msg = f"Accepted {count} changes from precedent #{match.group(1)}."
            else:
                count = approval.approve_pile(store, batch_id, ids)
                msg = f"Approved {count} answers in this pile."
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=page_id)
        return back(f"/batches/{batch_id}", msg=msg,
                    item=next_pile(ordered_items(approval.review_items(store, batch_id)), page_id))

    @app.post("/batches/{batch_id}/answers/{answer_id}/clear-screening")
    def clear_screening(batch_id: str, answer_id: str, return_to: str = Form("")):
        """The TA says a flagged answer contains no instructions to the grader: grade it normally."""
        try:
            runner.regrade(batch_id, answer_id, clear_screening=True)
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=pile_or(return_to, answer_id))
        return back(f"/batches/{batch_id}", msg=f"Flag cleared. {answer_id} is being graded.",
                    item=pile_or(return_to, answer_id))

    @app.get("/batches/{batch_id}/locks.json")
    def batch_locks(batch_id: str):
        """Polled by the review page while answers are being graded again."""
        return JSONResponse({"busy": [r["answer_id"] for r in approval.busy_answers(store, batch_id)]})

    @app.post("/batches/{batch_id}/approve-remaining")
    def approve_remaining(batch_id: str):
        try:
            count = approval.approve_remaining(store, batch_id)
        except approval.ApprovalError as exc:
            return back(f"/batches/{batch_id}", err=str(exc), item=FINISH)
        return back(f"/batches/{batch_id}", msg=f"Approved {count} remaining answers.", item=FINISH)

    @app.post("/batches/{batch_id}/publish")
    def publish(batch_id: str):
        refusal = runner.publish(batch_id)
        if refusal:
            return back(f"/batches/{batch_id}", err=refusal, item=FINISH)
        return back(f"/batches/{batch_id}/published", msg="Grades published.")

    @app.get("/batches/{batch_id}/published", response_class=HTMLResponse)
    def published(request: Request, batch_id: str):
        batch = batch_or_404(batch_id)
        if batch is None:
            return back("/", err="That batch does not exist.")
        rows = store.query("SELECT r.*, a.idx FROM released r JOIN answers a ON a.id = r.answer_id "
                           "WHERE r.batch_id = ? ORDER BY a.idx", (batch_id,))
        return page(request, "published.html", batch=batch, question=store.get_question(batch["question_id"]), rows=rows)

    @app.get("/batches/{batch_id}/published.csv")
    def published_csv(batch_id: str):
        rows = store.query("SELECT r.answer_id, r.total, r.mode, r.released_at, r.feedback FROM released r "
                           "JOIN answers a ON a.id = r.answer_id WHERE r.batch_id = ? ORDER BY a.idx", (batch_id,))
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["answer_id", "score", "approval", "published_at", "feedback"])
        for r in rows:
            writer.writerow([r["answer_id"], r["total"], r["mode"], r["released_at"], r["feedback"]])
        return PlainTextResponse(out.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{batch_id}.csv"'})

    @app.get("/published", response_class=HTMLResponse)
    def published_index(request: Request):
        batches = store.query("SELECT b.id, b.question_id, b.created_at, COUNT(r.answer_id) AS answers "
                              "FROM batches b JOIN released r ON r.batch_id = b.id GROUP BY b.id ORDER BY b.created_at DESC")
        return page(request, "published_index.html", batches=batches)

    return app


def validate_question(form: dict[str, str], rows: list[dict[str, str]], file_bytes: bytes,
                      store: Store) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    qid = form["question_id"]
    if not QUESTION_ID.match(qid):
        raise ValueError("Question ID: use 1-32 letters, digits, dots, dashes or underscores, for example lab3.q2.")
    if store.query_one("SELECT 1 FROM questions WHERE id = ?", (qid,)):
        raise ValueError(f"A question with ID {qid} already exists. Choose another ID.")
    if not form["text"] or not form["reference_answer"]:
        raise ValueError("Enter the question and the reference answer.")
    try:
        max_score = float(form["max_score"])
        credit = float(form["attempt_credit"] or 0)
    except ValueError:
        raise ValueError("Maximum score and attempt credit must be numbers.") from None
    if not 0 < max_score <= 100:
        raise ValueError("Maximum score must be between 0 and 100.")
    if not 0 <= credit < max_score:
        raise ValueError("Attempt credit must be at least 0 and below the maximum score.")
    if not rows:
        raise ValueError("Add at least one rubric point.")
    rubric = []
    for i, row in enumerate(rows, start=1):
        if not row["criterion"]:
            raise ValueError(f"Rubric point {i}: describe what earns the points.")
        try:
            value = float(row["points"])
        except ValueError:
            raise ValueError(f"Rubric point {i}: points must be a number.") from None
        if value <= 0 or abs(value / 0.25 - round(value / 0.25)) > 1e-9:
            raise ValueError(f"Rubric point {i}: points must be above 0, in steps of 0.25.")
        rubric.append({"id": f"P{i}", "points": value, "criterion": row["criterion"]})
    total = sum(p["points"] for p in rubric)
    if abs(total - max_score) > 1e-9:
        raise ValueError(f"The rubric points add up to {total:g}, but the maximum score is {max_score:g}. "
                         "Make them equal.")
    texts = [line.strip() for line in form["answers_text"].splitlines() if line.strip()]
    if file_bytes:
        try:
            reader = csv.DictReader(io.StringIO(file_bytes.decode("utf-8-sig")))
        except UnicodeDecodeError:
            raise ValueError("The CSV file must be UTF-8 text.") from None
        column = next((c for c in reader.fieldnames or [] if c.strip().lower() == "answer"), None)
        if column is None:
            raise ValueError("The CSV file needs a column named answer.")
        texts += [(row.get(column) or "").strip() for row in reader if (row.get(column) or "").strip()]
    if not texts:
        raise ValueError("Add the student answers: paste one per line or upload a CSV file.")
    if len(texts) > MAX_ANSWERS:
        raise ValueError(f"At most {MAX_ANSWERS} answers per question.")
    if any(len(t) > MAX_ANSWER_CHARS for t in texts):
        raise ValueError(f"Each answer can be at most {MAX_ANSWER_CHARS} characters.")
    question = {"id": qid, "text": form["text"], "reference_answer": form["reference_answer"],
                "max_score": max_score, "attempt_credit": credit}
    answers = [{"id": f"{qid}.{i}", "question_id": qid, "index": i, "text": t, "human_grader1": None,
                "human_grader2": None, "human_average": None} for i, t in enumerate(texts)]
    return question, rubric, answers


def ordered_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Review order: must-review, spot checks, answers changed by a precedent, remaining; answer order inside."""
    return sorted(items, key=lambda i: (TIER_ORDER.index(i["tier"]), i["idx"]))


def pile_or(return_to: str, answer_id: str) -> str:
    return return_to if PILE_PAGE.match(return_to) else answer_id


def pile_pages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Answers changed by a precedent (one run of piles per precedent) and the remaining answers, cut
    into piles of PILE_SIZE. Each pile is one page of the review."""
    pages: list[dict[str, Any]] = []

    def cut(prefix: str, members: list[dict[str, Any]], tier: str, precedent_id: int | None) -> None:
        size = approval.PILE_SIZE
        chunks = [members[k:k + size] for k in range(0, len(members), size)]
        for n, chunk in enumerate(chunks, start=1):
            pages.append({"id": f"{prefix}-{n}", "tier": tier, "precedent_id": precedent_id, "number": n,
                          "of": len(chunks), "items": chunk})

    by_precedent: dict[int, list[dict[str, Any]]] = {}
    for i in items:
        if i["tier"] == "precedent":
            by_precedent.setdefault(int(json.loads(i["precedent_check_json"] or "{}").get("moved_by") or 0), []).append(i)
    for pid in sorted(by_precedent):
        cut(f"precedent-{pid}", by_precedent[pid], "precedent", pid or None)
    cut("remaining", [i for i in items if i["tier"] == "remaining"], "remaining", None)
    return pages


def page_sequence(items: list[dict[str, Any]]) -> list[str]:
    """The pages of the review in order: one per must-review and spot-check answer, one per pile, then finish."""
    return [i["answer_id"] for i in items if i["tier"] in STEP_TIERS] + [p["id"] for p in pile_pages(items)] + [FINISH]


def default_page(items: list[dict[str, Any]]) -> str:
    """The first page that still needs the TA."""
    first = next((i for i in items if i["tier"] in STEP_TIERS and not i["decision"]), None)
    if first:
        return first["answer_id"]
    pile = next((p for p in pile_pages(items) if any(not i["decision"] for i in p["items"])), None)
    return pile["id"] if pile else FINISH


def next_pile(items: list[dict[str, Any]], page_id: str) -> str:
    """After a pile is approved: the next pile that still has waiting answers, else the first page that
    still needs the TA."""
    pages = pile_pages(items)
    ids = [p["id"] for p in pages]
    k = ids.index(page_id) if page_id in ids else -1
    # Remaining piles cannot be approved while must-review or spot-check answers wait: go there first.
    steps_waiting = any(i["tier"] in STEP_TIERS and not i["decision"] for i in items)
    nxt = next((p for p in pages[k + 1:] if any(not i["decision"] for i in p["items"])
                and not (p["tier"] == "remaining" and steps_waiting)), None)
    return nxt["id"] if nxt else default_page(items)


def pile_of(items: list[dict[str, Any]], answer_id: str) -> str:
    return next((p["id"] for p in pile_pages(items) if any(i["answer_id"] == answer_id for i in p["items"])), FINISH)


def next_stop(store: Store, batch_id: str, answer_id: str, return_to: str = "") -> str:
    """Where to go after a decision. From a card opened in a pile: back to that pile. After a must-review or
    spot-check answer: the next one still waiting, else the first page that still needs the TA. After an
    answer of a pile opened on its own page: the next answer of that pile, else the pile."""
    if PILE_PAGE.match(return_to):
        return return_to
    items = ordered_items(approval.review_items(store, batch_id))
    item = next((i for i in items if i["answer_id"] == answer_id), None)
    if item is None:
        return default_page(items)
    if item["tier"] in STEP_TIERS:
        steps = [i for i in items if i["tier"] in STEP_TIERS]
        k = steps.index(item)
        nxt = next((i for i in steps[k + 1:] + steps[:k] if not i["decision"]), None)
        return nxt["answer_id"] if nxt else default_page(items)
    return pile_of(items, answer_id)


def groups_of(batch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["group_id"]: g for g in json.loads(batch.get("groups_json") or "[]")}


def decorate(item: dict[str, Any], groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Everything the full answer card shows."""
    shown_items = item["final_items"] or item["items"]
    screen = next((e for e in item["history"] if e.get("step") == "screen"), {})
    item["screen"] = screen if screen.get("flagged") else None
    item["withheld"] = next((e for e in item["history"] if e.get("step") == "feedback_withheld"), None)
    item["highlighted"] = render.highlight(item["text"], shown_items, (item["screen"] or {}).get("quote", ""))
    item["shown_items"] = shown_items
    item["shown_total"] = item["final_total"] if item["final_total"] is not None else item["draft_total"]
    item["reasons"] = [f for f in item["flags"] if f in render.FLAG_LABELS and f != "rechecked"]
    if item["status"] in ("failed", "escalated") and not item["reasons"]:
        item["reasons"] = [item["status"]]
    item["check"] = json.loads(item["precedent_check_json"]) if item.get("precedent_check_json") else None
    if item["check"] and item["check"].get("moved_by") and item["tier"] != "precedent":
        item["reasons"].insert(0, "precedent_changed")
    item["group"] = groups.get(item.get("group_id") or "", {})
    item["trail"] = render.recheck_summary(item["history"])
    return item


def slip(item: dict[str, Any]) -> dict[str, Any]:
    """The short version of an answer shown on a card in a pile."""
    check = json.loads(item["precedent_check_json"]) if item.get("precedent_check_json") else {}
    text = " ".join(item["text"].split())
    return {"id": item["answer_id"], "total": item["final_total"] if item["final_total"] is not None else item["draft_total"],
            "from": check.get("from") if item["tier"] == "precedent" else None,
            "text": text[:140] + ("…" if len(text) > 140 else ""),
            "state": "busy" if item["busy_since"] else (item["decision"] or "todo")}


def review_context(store: Store, batch: dict[str, Any], question: dict[str, Any],
                   page_id: str | None) -> dict[str, Any]:
    """One thing per page: a must-review or spot-check answer, or one pile of up to PILE_SIZE cards
    (answers changed by a precedent, then the remaining answers), then the finish step. The tracker
    shows every answer of the batch as a circle, in review order."""
    rubric = store.get_rubric(question["id"])
    items = ordered_items(approval.review_items(store, batch["id"]))
    by_tier = {t: [i for i in items if i["tier"] == t] for t in TIER_ORDER}
    groups = groups_of(batch)
    pages = pile_pages(items)
    pile_by_id = {p["id"]: p for p in pages}
    sequence = page_sequence(items)
    ids = {i["answer_id"] for i in items}
    if page_id not in sequence and page_id not in ids:
        page_id = default_page(items)
    current = next((i for i in items if i["answer_id"] == page_id), None)
    pile = pile_by_id.get(page_id)
    if current is not None and current["tier"] not in STEP_TIERS:   # a pile answer opened on its own page
        home = pile_of(items, current["answer_id"])
        members = pile_by_id[home]["items"]
        k = members.index(current)
        prev_id = members[k - 1]["answer_id"] if k > 0 else home
        next_id = members[k + 1]["answer_id"] if k + 1 < len(members) else home
        current["pile_page"] = home
    else:
        pos = sequence.index(page_id)
        prev_id = sequence[pos - 1] if pos > 0 else None
        next_id = sequence[pos + 1] if pos + 1 < len(sequence) else None
    if current is not None:
        decorate(current, groups)
        tier_items = by_tier[current["tier"]]
        current["place"] = f"{render.TIER_LABELS[current['tier']]}: answer {tier_items.index(current) + 1} of {len(tier_items)}"

    on_screen = {i["answer_id"] for i in pile["items"]} if pile else ({page_id} if current else set())
    lanes = []
    for t in TIER_ORDER:
        if t == "precedent" and not by_tier[t]:
            continue
        cells = []
        for i in by_tier[t]:
            home = pile_of(items, i["answer_id"]) if t in PILE_TIERS else None
            cells.append({"id": i["answer_id"], "state": "busy" if i["busy_since"] else (i["decision"] or "todo"),
                          "current": i["answer_id"] in on_screen,
                          "href": f"?item={home}#card-{i['answer_id']}" if home else f"?item={i['answer_id']}",
                          "title": f"{i['answer_id']}: " + ("being graded again" if i["busy_since"]
                                                            else render.DECISION_LABELS[i["decision"]].lower())})
        first_pile = next((p["id"] for p in pages if p["tier"] == t), None)
        lanes.append({"tier": t, "label": render.TIER_LABELS[t], "hint": render.TIER_HINTS[t], "cells": cells,
                      "page": first_pile, "current": bool(pile) and pile["tier"] == t,
                      "decided": sum(1 for c in cells if c["state"] in ("approved", "overridden"))})

    pile_view = None
    if pile:
        cards = [slip(i) for i in pile["items"]]
        pile_view = {**pile, "cards": cards, "waiting": [c["id"] for c in cards if c["state"] == "todo"],
                     "busy": any(c["state"] == "busy" for c in cards),
                     "precedent": memory.get(store, pile["precedent_id"]) if pile["precedent_id"] else None,
                     "tier_total": len(by_tier[pile["tier"]])}
    step_items = [i for i in items if i["tier"] in STEP_TIERS]
    return {
        "batch": batch, "question": question, "rubric": rubric, "current": current, "page": page_id,
        "pile": pile_view, "prev_id": prev_id, "next_id": next_id, "lanes": lanes,
        "precedents": [dict(p, shown_excerpt=guardrails.clean_excerpt(p["excerpt"], p.get("flagged", [])))
                       for p in memory.for_question(store, question["id"], limit=None)],
        "pile_size": approval.PILE_SIZE,
        "busy": [i for i in items if i["busy_since"]],
        "decided": sum(1 for i in items if i["decision"]), "total": len(items),
        "required_decided": sum(1 for i in step_items if i["decision"]), "required_total": len(step_items),
        "precedent_waiting": sum(1 for i in by_tier["precedent"] if not i["decision"]),
        "first_precedent_pile": next((p["id"] for p in pages if p["tier"] == "precedent"), None),
        "first_remaining_pile": next((p["id"] for p in pages if p["tier"] == "remaining"), None),
        "histogram": render.histogram([i["draft_total"] for i in items], question["max_score"]),
        "bulk_blockers": approval.bulk_approval_blockers(store, batch["id"]),
        "release_blockers": approval.release_blockers(store, batch["id"]),
        "review_state": approval.review_state(store, batch["id"]),
        "pending_remaining": sum(1 for i in by_tier["remaining"] if not i["decision"]),
        "remaining_total": len(by_tier["remaining"]),
    }
