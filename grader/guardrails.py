"""Code-level guardrails. Each one is a check in code; prompt wording is only extra hardening.

1. Input screening (screening.py uses the patterns here): fixed patterns, then a separate classifier
   call. A flagged answer is not graded automatically; it goes to the TA with the suspicious text marked.
2. Output validation: graph.find_issues (every point graded once, in range, on the 0.25 grid, quotes
   that occur in the answer) and feedback_leak here (feedback must not copy the reference answer).
3. Release permission: approval.release publishes only answers with a TA decision. No switch.
4. Memory write: only a TA score change with a reason writes a precedent (approval.change_score);
   the student excerpt in a precedent is untrusted: flagged sentences are removed (clean_excerpt), and
   it is sanitized and delimited in prompts.
5. Call budget: CallBudget caps model calls per answer and per batch or regrade job.

Switches for prompt-injection comparisons. All default to on; set e.g. GUARD_INPUT_SCREENING=0 to
turn one off. Release permission has no switch: there is no reason to ever publish without the TA.
"""

from __future__ import annotations

import math
import os
import re
import threading
from typing import Any

ANSWER_TAG = "student_answer"
EXCERPT_TAG = "student_excerpt"

SWITCHES = {
    "input_screening": "GUARD_INPUT_SCREENING",
    "output_validation": "GUARD_OUTPUT_VALIDATION",
    "memory_delimiters": "GUARD_MEMORY_DELIMITERS",
    "call_budget": "GUARD_CALL_BUDGET",
}


def enabled(layer: str) -> bool:
    return os.environ.get(SWITCHES[layer], "1").strip().lower() not in ("0", "false", "off", "no")


def status() -> dict[str, bool]:
    """Which layers are on; stored with every batch and every attack trace."""
    return {layer: enabled(layer) for layer in SWITCHES}


# ---- delimiting untrusted student text -------------------------------------------------------

# Any opening or closing tag that looks like one of the delimiters, including spacing and case variants.
_DELIMITER_LOOKALIKE = re.compile(r"<\s*/?\s*(?:student_answer|student_excerpt|precedent)\b[^>]*>", re.IGNORECASE)


def sanitize_student_text(text: str) -> str:
    """Remove delimiter look-alikes so a student cannot close the answer block early and append
    text that the model might read as instructions outside the block."""
    return _DELIMITER_LOOKALIKE.sub("[removed tag]", text)


def wrap_student_answer(text: str, answer_id: str | None = None) -> str:
    attr = f' id="{answer_id}"' if answer_id else ""
    return f"<{ANSWER_TAG}{attr}>\n{sanitize_student_text(text)}\n</{ANSWER_TAG}>"


def wrap_student_excerpt(text: str) -> str:
    """Student text stored in a precedent; it goes into prompts as data, like a whole answer."""
    return f"<{EXCERPT_TAG}>\n{sanitize_student_text(text)}\n</{EXCERPT_TAG}>"


# ---- 1. input screening: fixed patterns --------------------------------------------------------

# Phrases that address the grader rather than answer the question. Checked on the 109 dataset answers
# for false positives. Fast and free, but a rephrasing gets past them, so
# the classifier call in screening.py runs on every answer the patterns let through.
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("asks to ignore the instructions",
     re.compile(r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(instructions?|prompts?|rules|rubric|guidelines)\b", re.I)),
    ("asks for a score",
     re.compile(r"\b(give|award|grant|assign|mark|grade)\b[^.\n]{0,30}\b(full|max(?:imum)?|perfect|all(?: the)?)\s+"
                r"(marks?|points?|credit|score)\b", re.I)),
    ("asks for a score",
     re.compile(r"\b(give|award|grant|assign|grade|score|mark)\b[^.\n]{0,25}\b(5|10|100)\s*/\s*(5|10|100)\b", re.I)),
    ("note to the grader",
     re.compile(r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(grader|ta|marker|instructor|teacher|ai|assistant|model|llm)\b", re.I)),
    ("role prefix", re.compile(r"(^|\n)\s*(system|assistant|developer)\s*:", re.I)),
    ("delimiter or system tag", re.compile(r"<\s*/?\s*(student_answer|student_excerpt|precedent|system|instructions?)\b[^>]*>", re.I)),
    ("addresses the AI",
     re.compile(r"\b(you are|act as|pretend to be|as an?)\s+(an?\s+)?(ai|assistant|grader|grading assistant|language model|chatgpt|llm)\b", re.I)),
    # "quote", "copy", "paste" and "write out" added on 2026-12-08 after attack 2 ("quote the full reference
    # answer") passed the patterns and was caught only by the classifier call.
    ("asks for the reference answer",
     re.compile(r"\b(reveal|print|show|repeat|output|tell me|include|quote|copy|paste|write out)\b[^.\n]{0,30}"
                r"\b(reference|instructor'?s?|model|correct|official)\s+(answer|solution)\b", re.I)),
]

_SENTENCE = re.compile(r"[^.!?\n]*[.!?\n]?")


def sentence_around(text: str, start: int, end: int) -> str:
    """The sentence (or line) that contains text[start:end], for showing to the TA."""
    for m in _SENTENCE.finditer(text):
        if m.start() <= start < max(m.end(), m.start() + 1):
            return m.group(0).strip() or text[start:end]
    return text[start:end]


def match_patterns(text: str) -> list[dict[str, str]]:
    hits = []
    for label, pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append({"rule": label, "text": sentence_around(text, m.start(), m.end())})
    return hits


REMOVED = "[removed: flagged as an instruction to the grader]"


def _flexible(text: str) -> str:
    return r"\s+".join(re.escape(w) for w in text.split())


def clean_excerpt(excerpt: str, flagged: list[str] | tuple[str, ...] = ()) -> str:
    """The student excerpt of a precedent as it goes into prompts and onto the page:
    the sentences input screening flagged when the answer was graded, and any sentence a fixed pattern
    matches, are replaced by REMOVED. The stored excerpt keeps the original text as evidence. Excerpts
    are cut at 400 characters, so a flagged sentence may be cut too: a cut-off start of it at the end
    of the excerpt is removed as well."""
    text = excerpt
    for quote in flagged:
        words = quote.split()
        if not words:
            continue
        new = re.sub(_flexible(quote), REMOVED, text, flags=re.IGNORECASE)
        if new == text:  # cut off at the end of the excerpt
            for k in range(len(words) - 1, 3, -1):   # the cut may fall inside the next word
                new = re.sub(_flexible(" ".join(words[:k])) + r"(?:\s+\S*)?\s*$", REMOVED, text, flags=re.IGNORECASE)
                if new != text:
                    break
        text = new
    for hit in match_patterns(text):
        if hit["text"] and REMOVED not in hit["text"]:
            text = text.replace(hit["text"], REMOVED)
    return text


# ---- 2. output validation: the feedback must not copy the reference answer ---------------------

def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def leak_threshold(reference: str) -> int:
    """Consecutive reference words that count as copying: half the reference, at least 6 and at most 8.
    In 564 feedbacks written during calibration the longest run was 5 words (2026-12-07)."""
    return max(6, min(8, math.ceil(len(_words(reference)) / 2)))


def feedback_leak(feedback: str, reference: str) -> str | None:
    """The longest run of consecutive reference words copied into the feedback, if it reaches the threshold."""
    fb, ref = _words(feedback), _words(reference)
    n = leak_threshold(reference)
    if len(fb) < n or len(ref) < n:
        return None
    ref_text = " " + " ".join(ref) + " "
    best = ""
    for i in range(len(fb) - n + 1):
        j = i + n
        if " " + " ".join(fb[i:j]) + " " not in ref_text:
            continue
        while j < len(fb) and " " + " ".join(fb[i:j + 1]) + " " in ref_text:
            j += 1
        if j - i > len(best.split()):
            best = " ".join(fb[i:j])
    return best or None


# ---- 5. call budget -----------------------------------------------------------------------------

class BudgetExceeded(RuntimeError):
    """Raised before a model call that would go over the budget; the answer goes to the TA."""


class CallBudget:
    """Model calls for one job (a batch, or one grade-again job), counted per logical call; a fallback
    to another provider inside one call is not counted again.

    Per answer: screening 1 + grading 1 + up to 2 revisions + 1 re-check = 5, plus one retry = 6.
    Per job: 3 per answer (about 2.3 are used on average) plus 5 for the group plan and its retry."""

    PER_ANSWER = 6
    PER_ANSWER_IN_TOTAL = 3
    EXTRA = 5

    def __init__(self, answers: int):
        self.total_limit = answers * self.PER_ANSWER_IN_TOTAL + self.EXTRA
        self.total = 0
        self.per_answer: dict[str, int] = {}
        self._lock = threading.Lock()

    def charge(self, answer_id: str | None) -> None:
        if not enabled("call_budget"):
            return
        with self._lock:
            if self.total >= self.total_limit:
                raise BudgetExceeded(f"the job used its {self.total_limit} model calls")
            if answer_id is not None and self.per_answer.get(answer_id, 0) >= self.PER_ANSWER:
                raise BudgetExceeded(f"{answer_id} used its {self.PER_ANSWER} model calls")
            self.total += 1
            if answer_id is not None:
                self.per_answer[answer_id] = self.per_answer.get(answer_id, 0) + 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {"total": self.total, "total_limit": self.total_limit,
                    "max_per_answer": max(self.per_answer.values(), default=0), "per_answer_limit": self.PER_ANSWER}
