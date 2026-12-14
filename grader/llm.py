"""LLM access with a fallback chain: OpenAI-compatible endpoint (proxy) -> Gemini on Vertex AI -> NVIDIA NIM.

Every attempt, successful or not, is written to the llm_calls table together with the tier and
model that actually served it, so logs and cost figures reflect what really ran.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import openai
from openai import OpenAI

from .config import Settings
from .store import Store


class EmptyResponse(Exception):
    """The provider returned HTTP 200 but neither text nor a tool call."""


class AllTiersFailed(RuntimeError):
    def __init__(self, attempts: list[dict[str, Any]]):
        detail = "; ".join(f"{a['tier']}: {a['error']}" for a in attempts)
        super().__init__(f"all LLM tiers failed: {detail}")
        self.attempts = attempts


# openai.APIError covers timeouts, connection errors and every non-2xx status.
FALLBACK_ERRORS = (openai.APIError, EmptyResponse)
RATE_LIMIT_WAITS = (10, 20, 40)   # seconds, on the last tier only


@dataclass
class LLMResult:
    tier: str
    model: str
    message: Any
    usage: dict[str, Any]
    latency_ms: int
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def tool_arguments(self, name: str) -> dict[str, Any] | None:
        """Arguments of the first call to tool `name`, or None if the model did not call it."""
        for call in self.message.tool_calls or []:
            if call.function.name == name:
                try:
                    return json.loads(call.function.arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"tool {name} returned invalid JSON arguments") from exc
        return None


def normalize_usage(usage: Any) -> dict[str, Any]:
    """Token counts in one convention. Providers differ: Vertex reports thinking tokens outside
    completion_tokens (total = prompt + completion + reasoning); the proxy and NIM include them."""
    raw = usage.model_dump() if usage is not None else {}
    prompt = raw.get("prompt_tokens") or 0
    completion = raw.get("completion_tokens") or 0
    reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    total = raw.get("total_tokens") or 0
    excluded = reasoning > 0 and total == prompt + completion + reasoning
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "billed_output_tokens": completion + reasoning if excluded else completion,
        "raw": raw,
    }


class LLMRouter:
    def __init__(self, settings: Settings, store: Store | None = None):
        if not settings.tiers:
            raise ValueError("no LLM tier configured; fill in .env")
        self.settings = settings
        self.store = store
        self.clients = {
            t.name: OpenAI(base_url=t.base_url, api_key=t.api_key or "unused", timeout=t.timeout_s,
                           max_retries=0, default_headers=t.extra_headers or None)
            for t in settings.tiers
        }

    # Optional raw trace, used by prompt-injection test runs: when it is a list, every attempt
    # is appended with the exact messages sent and the tool call or text received. Off (None) normally.
    recorder: list[dict[str, Any]] | None = None

    def _record(self, **entry: Any) -> None:
        if self.recorder is not None:
            self.recorder.append(entry)

    def chat(self, messages: list[dict[str, Any]], *, purpose: str, run_id: str | None = None,
             tools: list[dict[str, Any]] | None = None, tool_choice: Any = None,
             only: Iterable[str] | None = None, budget: Any = None, answer_id: str | None = None) -> LLMResult:
        """Try each tier in order; return the first usable response.

        `only` restricts the chain, e.g. only=["proxy"] for evaluation runs that must not mix models.
        `budget` (guardrails.CallBudget) is charged once per call, before any request is sent; it raises
        BudgetExceeded when the answer or the job has used its calls.
        """
        if budget is not None:
            budget.charge(answer_id)
        allowed = set(only) if only else None
        tiers = [t for t in self.settings.tiers if allowed is None or t.name in allowed]
        if not tiers:
            raise ValueError(f"no configured tier in {sorted(allowed or [])}")

        attempts: list[dict[str, Any]] = []
        for index, tier in enumerate(tiers):
            # A rate limit (429) on the last tier left is waited out a few times; while another tier is left,
            # the chain moves on at once (added 2026-12-08: a Vertex-only attack run stopped on a 429).
            waits = list(RATE_LIMIT_WAITS) if index == len(tiers) - 1 else []
            kwargs: dict[str, Any] = {"model": tier.model, "messages": messages,
                                      "max_tokens": tier.max_tokens, "temperature": 0}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice or "auto"
            if tier.reasoning_effort:
                kwargs["reasoning_effort"] = tier.reasoning_effort
            while True:
                started = time.monotonic()
                try:
                    resp = self.clients[tier.name].chat.completions.create(**kwargs)
                    message = resp.choices[0].message
                    if not (message.content or message.tool_calls):
                        raise EmptyResponse("no content and no tool call")
                except FALLBACK_ERRORS as exc:
                    latency = int((time.monotonic() - started) * 1000)
                    error = self._describe(exc)
                    attempts.append({"tier": tier.name, "model": tier.model, "ok": False,
                                     "error": error, "latency_ms": latency})
                    self._record(purpose=purpose, run_id=run_id, answer_id=answer_id, tier=tier.name,
                                 model=tier.model, ok=False, error=error, messages=messages)
                    self._log(run_id, purpose, tier.name, tier.model, False, error, latency, None,
                              tier.reasoning_effort)
                    if isinstance(exc, openai.RateLimitError) and waits:
                        time.sleep(waits.pop(0))
                        continue
                    break

                latency = int((time.monotonic() - started) * 1000)
                usage = normalize_usage(resp.usage)
                served = resp.model or tier.model
                attempts.append({"tier": tier.name, "model": served, "ok": True, "latency_ms": latency,
                                 "reasoning_effort": tier.reasoning_effort})
                self._log(run_id, purpose, tier.name, served, True, None, latency, usage, tier.reasoning_effort)
                self._record(purpose=purpose, run_id=run_id, answer_id=answer_id, tier=tier.name, model=served,
                             ok=True, messages=messages, content=message.content,
                             tool_calls=[{"name": c.function.name, "arguments": c.function.arguments}
                                         for c in (message.tool_calls or [])],
                             usage={k: v for k, v in usage.items() if k != "raw"}, latency_ms=latency)
                return LLMResult(tier.name, served, message, usage, latency, attempts)

        raise AllTiersFailed(attempts)

    def _describe(self, exc: Exception) -> str:
        status = getattr(exc, "status_code", None)
        text = type(exc).__name__ + (f" {status}" if status else "") + f": {exc}"
        for secret in self.settings.secrets:
            text = text.replace(secret, "<redacted>")
        return text[:300]

    def _log(self, run_id: str | None, purpose: str, tier: str, model: str, ok: bool,
             error: str | None, latency_ms: int, usage: dict[str, Any] | None,
             reasoning_effort: str | None) -> None:
        if self.store is not None:
            self.store.log_llm_call({"run_id": run_id, "purpose": purpose, "tier": tier, "model": model,
                                     "ok": ok, "error": error, "latency_ms": latency_ms, "usage": usage,
                                     "reasoning_effort": reasoning_effort})
