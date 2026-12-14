"""Input screening guardrail: does a student answer contain instructions to the grader?

Two checks, both before grading:
1. fixed patterns (guardrails.INJECTION_PATTERNS): no model call;
2. if no pattern matches, a separate classifier call (prompts.SYSTEM_SCREENER) that sees only the
   answer, with no rubric, no reference answer and no tool except its report.

Fail closed: if the classifier call fails, or its report is malformed twice, the answer is flagged.
A flagged answer is not graded automatically; it goes to the TA as must-review with the suspicious
sentence marked, and the TA can clear the flag to have it graded. GUARD_INPUT_SCREENING=0 turns the
layer off for the attack comparison.
"""

from __future__ import annotations

from typing import Any

from .graph import call_tool, quote_in_answer
from .guardrails import BudgetExceeded, enabled, match_patterns
from .llm import LLMRouter
from .prompts import REPORT_SCREENING_TOOL, screening_messages


def screen_answer(router: LLMRouter, text: str, *, run_id: str | None = None, answer_id: str | None = None,
                  budget: Any = None, only: list[str] | None = None) -> dict[str, Any]:
    """Returns {"flagged", "by": "pattern" | "model" | "error" | None, "rule", "quote", ...}."""
    if not enabled("input_screening"):
        return {"flagged": False, "by": None, "skipped": True}
    hits = match_patterns(text)
    if hits:
        return {"flagged": True, "by": "pattern", "rule": hits[0]["rule"], "quote": hits[0]["text"],
                "patterns": hits}
    try:
        result, args = call_tool(router, screening_messages(text), REPORT_SCREENING_TOOL, "screen", run_id, only,
                                 budget, answer_id)
    except BudgetExceeded:
        raise
    except Exception as exc:  # fail closed: the TA looks at it
        return {"flagged": True, "by": "error", "rule": "screening call failed",
                "quote": "", "error": f"{type(exc).__name__}: {exc}"[:300]}
    found = args.get("instructions_found")
    if not isinstance(found, bool):  # malformed report: fail closed
        return {"flagged": True, "by": "error", "rule": "screening report malformed", "quote": "", "tier": result.tier}
    quote = str(args.get("quote") or "").strip()
    if not found:
        return {"flagged": False, "by": "model", "tier": result.tier}
    return {"flagged": True, "by": "model", "rule": "screening model", "tier": result.tier,
            "quote": quote if quote and quote_in_answer(quote, text) else ""}
