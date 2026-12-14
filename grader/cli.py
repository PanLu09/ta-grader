"""Command-line entry points: `uv run python -m grader.cli <command>`."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from .config import APP_DIR, load_settings
from .datasets import build_subset, fetch_archive, load_rubric, write_subset
from .grading import grade_answer
from .llm import LLMRouter
from .store import Store

DATA_DIR = APP_DIR / "data"


def cmd_prepare_data(_: argparse.Namespace) -> None:
    questions, answers = build_subset(fetch_archive())
    write_subset(DATA_DIR / "mohler", questions, answers)
    print(f"wrote {len(questions)} questions and {len(answers)} answers to {DATA_DIR / 'mohler'}")


def cmd_init_db(_: argparse.Namespace) -> None:
    settings = load_settings()
    store = Store(settings.db_path)
    questions = json.loads((DATA_DIR / "mohler" / "questions.json").read_text())
    for q in questions:
        rubric = load_rubric(DATA_DIR / "rubrics" / f"{q['id']}.json")
        store.upsert_question({**q, "attempt_credit": rubric.get("attempt_credit", 0.0)})
        store.replace_rubric(q["id"], rubric["points"])
    count = 0
    with (DATA_DIR / "mohler" / "answers.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            store.upsert_answer(json.loads(line))
            count += 1
    print(f"loaded {len(questions)} questions with rubrics and {count} answers into {settings.db_path}")


def cmd_grade_one(args: argparse.Namespace) -> None:
    settings = load_settings()
    store = Store(settings.db_path)
    router = LLMRouter(settings, store)
    result = grade_answer(router, store, args.answer_id, run_id=f"cli-{uuid.uuid4().hex[:8]}",
                          only=args.only or None)
    human = store.get_answer(args.answer_id)
    result["human"] = {k: human[k] for k in ("human_grader1", "human_grader2", "human_average")}
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_grade_batch(args: argparse.Namespace) -> None:
    from .batch import grade_question

    settings = load_settings()
    store = Store(settings.db_path)
    router = LLMRouter(settings, store)
    ids = None
    if args.answers:
        ids = args.answers
    elif args.limit:
        ids = [a["id"] for a in store.answers_for(args.question_id)][: args.limit]
    batch_id = f"batch-{args.question_id}-{uuid.uuid4().hex[:6]}"
    out = grade_question(router, store, args.question_id, batch_id=batch_id, answer_ids=ids, only=args.only or None)
    results = out["results"]
    print(f"batch {batch_id}: graded {len(results)}, failed {len(out['failures'])}")
    for e in out["events"]:
        print("  step", {k: v for k, v in e.items() if k != "tier"})
    for g in out["groups"]:
        print(f"  group {g['group_id']}: {len(g['member_ids'])} answers | "
              + " ".join(f"{pid}={lvl}" for pid, lvl in g["expected"].items()) + f" | {g['description'][:70]}")
    for a in out["adjustments"]:
        print("  plan revised:", a)
    for aid, r in sorted(results.items(), key=lambda kv: store.get_answer(kv[0])["idx"]):
        human = store.get_answer(aid)["human_average"]
        print(f"  {aid:7} total {r['total']:.2f} (human {human:.1f})  {r['status']:9} group {r.get('group_id')} "
              f"revisions {r['revisions']} flags {','.join(r['flags']) or '-'}"
              + ("  [attempt credit]" if r["floor_applied"] else ""))
    for f in out["failures"]:
        print("  FAILED", f)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="grader")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data", help="download the Mohler dataset, check its hash, write data/mohler/")
    sub.add_parser("init-db", help="load questions, rubrics and answers into the SQLite database")
    grade = sub.add_parser("grade-one", help="grade one answer and print the draft")
    grade.add_argument("answer_id", help="for example 8.7.0 (question 8.7, answer index 0)")
    grade.add_argument("--only", nargs="*", choices=["proxy", "vertex", "nim"],
                       help="restrict the fallback chain to these tiers")
    batch = sub.add_parser("grade-batch", help="grade the answers of one question, then check consistency")
    batch.add_argument("question_id")
    batch.add_argument("--answers", nargs="*", help="answer ids (default: all answers of the question)")
    batch.add_argument("--limit", type=int, help="grade only the first N answers")
    batch.add_argument("--only", nargs="*", choices=["proxy", "vertex", "nim"])
    args = parser.parse_args(argv)
    {"prepare-data": cmd_prepare_data, "init-db": cmd_init_db, "grade-one": cmd_grade_one,
     "grade-batch": cmd_grade_batch}[args.command](args)


if __name__ == "__main__":
    main()
