"""Evaluation subset of the UNT Computer Science Short Answer Dataset v2.0 (Mohler, Bunescu and
Mihalcea, ACL HLT 2011). The original archive is downloaded and checked against a fixed SHA-256;
only the selected questions are written to data/mohler/."""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

MOHLER_URL = "http://web.eecs.umich.edu/~mihalcea/downloads/ShortAnswerGrading_v2.0.zip"
# Hash of the archive as downloaded on 2026-12-05. The URL is plain HTTP, so the hash is what
# guarantees the content.
MOHLER_SHA256 = "5abee7ee804a2c5ae802b226230fb14c5bdb894f0f33bab6e20b4e7f1ed89247"

# Assignment questions only: exam answers were graded on a 0-10 scale before being averaged.
# Among those, questions whose instructor answer has two or more separable key points (so a
# partial-credit rubric is meaningful), with a wide spread of human scores.
SELECTED_QUESTIONS = ("1.1", "6.6", "8.7", "9.3")
MAX_SCORE = 5.0


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _normalize(text: str) -> str:
    """The raw files mark line breaks with <br>; turn them into newlines."""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split()]


def fetch_archive(url: str = MOHLER_URL, expected_sha256: str = MOHLER_SHA256) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"checksum mismatch for {url}: got {digest}, expected {expected_sha256}")
    return data


def build_subset(archive: bytes, question_ids: tuple[str, ...] = SELECTED_QUESTIONS
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        def read(name: str) -> str:
            return _decode(zf.read(name))

        questions_text = dict(line.split(" ", 1) for line in _nonempty_lines(read("data/raw/questions")))
        reference = dict(line.split(" ", 1) for line in _nonempty_lines(read("data/raw/answers")))
        questions, answers = [], []
        for qid in question_ids:
            raw = [line.split(" ", 1)[1] if line.startswith(qid + " ") else line
                   for line in _nonempty_lines(read(f"data/raw/{qid}"))]
            grader1 = _floats(read(f"data/scores/{qid}/other"))  # README: grader 1 is the course TA
            grader2 = _floats(read(f"data/scores/{qid}/me"))
            average = _floats(read(f"data/scores/{qid}/ave"))
            if not len(raw) == len(grader1) == len(grader2) == len(average):
                raise ValueError(f"question {qid}: answer and score counts differ")
            questions.append({"id": qid, "text": questions_text[qid].strip(),
                              "reference_answer": reference[qid].strip(), "max_score": MAX_SCORE})
            for i, (text, g1, g2, avg) in enumerate(zip(raw, grader1, grader2, average)):
                answers.append({"id": f"{qid}.{i}", "question_id": qid, "index": i, "text": _normalize(text),
                                "human_grader1": g1, "human_grader2": g2, "human_average": avg})
    return questions, answers


def write_subset(out_dir: Path, questions: list[dict[str, Any]], answers: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for a in answers:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    manifest = {
        "source_url": MOHLER_URL,
        "sha256": MOHLER_SHA256,
        "selected_questions": list(SELECTED_QUESTIONS),
        "answers_per_question": {q["id"]: sum(a["question_id"] == q["id"] for a in answers) for q in questions},
        "total_answers": len(answers),
        "normalization": "<br> tags in answer text replaced by newlines; no other changes",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_rubric(path: Path) -> dict[str, Any]:
    rubric = json.loads(path.read_text())
    total = sum(p["points"] for p in rubric["points"])
    if abs(total - rubric["max_score"]) > 1e-9:
        raise ValueError(f"{path.name}: rubric points sum to {total}, expected {rubric['max_score']}")
    credit = rubric.get("attempt_credit", 0)
    if not 0 <= credit < rubric["max_score"]:
        raise ValueError(f"{path.name}: attempt_credit must be at least 0 and below max_score")
    return rubric
