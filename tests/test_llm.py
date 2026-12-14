"""Fallback chain: a rate limit is waited out only on the last tier left."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai

from grader import llm
from grader.config import Settings, Tier


def _rate_limit() -> openai.RateLimitError:
    request = httpx.Request("POST", "http://test/v1/chat/completions")
    return openai.RateLimitError("429", response=httpx.Response(429, request=request), body=None)


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        message = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None, model="fake")


def router_with(tmp_path, outcomes_by_tier):
    tiers = [Tier(name=n, base_url="http://test", model="m", timeout_s=5, max_tokens=10, api_key="k")
             for n in outcomes_by_tier]
    router = llm.LLMRouter(Settings(data_dir=tmp_path, tiers=tiers))
    fakes = {n: FakeCompletions(o) for n, o in outcomes_by_tier.items()}
    router.clients = {n: SimpleNamespace(chat=SimpleNamespace(completions=f)) for n, f in fakes.items()}
    return router, fakes


def test_rate_limit_on_last_tier_is_retried(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    router, fakes = router_with(tmp_path, {"only": [_rate_limit(), _rate_limit(), "ok"]})
    assert router.chat([{"role": "user", "content": "x"}], purpose="t").tier == "only"
    assert fakes["only"].calls == 3 and slept == [10, 20]


def test_rate_limit_moves_on_when_another_tier_is_left(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    router, fakes = router_with(tmp_path, {"first": [_rate_limit()], "second": ["ok"]})
    assert router.chat([{"role": "user", "content": "x"}], purpose="t").tier == "second"
    assert slept == [] and fakes["first"].calls == 1
