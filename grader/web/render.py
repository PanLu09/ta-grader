"""Helpers for the templates. Student text is always escaped before any markup is added."""

from __future__ import annotations

import re
from typing import Any

from jinja2 import Undefined
from markupsafe import Markup, escape

FLAG_LABELS = {
    "precedent_changed": "A new precedent changed this score",
    "split_from_group": "Disagrees with its group after a re-check",
    "group_spread": "Score far from similar answers",
    "verification_failed": "Automatic checks still failing",
    "injection_suspected": "May contain instructions to the grader",
    "grading_failed": "Grading failed, grade it by hand",
    "failed": "Grading failed, grade it by hand",
    "escalated": "Automatic checks still failing",
    "rechecked": "Score changed after a re-check",
    "feedback_leak": "Feedback copied the reference answer and was withheld",
    "budget_exceeded": "Stopped after too many model calls, grade it by hand",
    "screening_cleared": "You cleared the instruction flag, check the grade",
}
TIER_LABELS = {"must_review": "Must review", "spot_check": "Spot check", "precedent": "Changed by a precedent",
               "remaining": "Remaining"}
# One line under each tier in the progress tracker, so a TA new to the tool knows what each pile means.
TIER_HINTS = {"must_review": "The grader was unsure. Check each one.",
              "spot_check": "A random sample of the confident ones. Check each one.",
              "precedent": "Your precedent changed these. Confirm them together.",
              "remaining": "The grader is confident. Approve them together."}
MODE_TEXT = {"individual": "individually", "bulk": "with the remaining answers", "precedent": "with a precedent"}
DECISION_LABELS = {"approved": "Approved", "overridden": "Score changed", None: "Waiting"}
STATUS_TEXT = {"grading": "Grading in progress", "awaiting_approval": "Waiting for your review",
               "released": "Published", "failed": "Grading stopped", "graded": "Graded"}


def highlight(text: str, items: list[dict[str, Any]], flagged: str = "") -> Markup:
    """Mark each quoted span in the answer and tag it with its rubric point; mark the sentence the input
    screening flagged in red."""
    spans = []
    flagged = flagged.strip()
    if flagged:
        m = re.search(r"\s+".join(re.escape(w) for w in flagged.split()), text, re.IGNORECASE)
        if m:
            spans.append((m.start(), m.end(), "!"))
    for item in items:
        quote = str(item.get("quote") or "").strip(" \"'.,;:")
        if not quote or float(item.get("awarded") or 0) <= 0:
            continue
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            spans.append((match.start(), match.end(), str(item.get("point_id"))))
    spans.sort()
    parts, pos = [], 0
    for start, end, pid in spans:
        if start < pos:  # overlapping quotes: keep the first
            continue
        parts.append(escape(text[pos:start]))
        if pid == "!":
            parts.append(Markup('<mark class="flagged">{0}</mark>').format(text[start:end]))
        else:
            parts.append(Markup('<mark data-point="{0}">{1}<span class="tag">{0}</span></mark>').format(pid, text[start:end]))
        pos = end
    parts.append(escape(text[pos:]))
    return Markup("").join(parts)


def score(value: Any) -> str:
    """A score for display; "–" when there is none (an answer held back or not graded has no items)."""
    if value is None or isinstance(value, Undefined):
        return "–"
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return "–"


def histogram(totals: list[float], max_score: float, step: float = 0.5) -> list[dict[str, Any]]:
    bins = [round(i * step, 2) for i in range(int(max_score / step) + 1)]
    counts = {b: 0 for b in bins}
    for t in totals:
        counts[min(bins, key=lambda b: abs(b - t))] += 1
    peak = max(counts.values()) or 1
    return [{"score": b, "count": counts[b], "height": round(100 * counts[b] / peak)} for b in bins]


def recheck_summary(history: list[dict[str, Any]]) -> list[str]:
    lines = []
    for event in history:
        if event.get("step") == "recheck" and "differences" in event:
            kept = set(event.get("kept", []))
            for d in event["differences"]:
                outcome = "kept the grader's reading" if d["point_id"] in kept else "changed to match the group"
                lines.append(f"{d['point_id']}: graded {d['actual']}, group expected {d['expected']}; {outcome}.")
        elif event.get("step") == "revise":
            lines.append(f"Automatic checks failed for {', '.join(event.get('points', []))}; the grader revised them.")
    return lines
