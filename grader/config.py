"""Runtime settings read from .env. API keys are kept out of repr() and log output."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent
# Levels the backend accepts for the proxy model (it rejects "minimal").
PROXY_REASONING_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Tier:
    """One LLM provider in the fallback chain, reached through an OpenAI-compatible API."""

    name: str
    base_url: str = field(repr=False)
    model: str
    timeout_s: float
    max_tokens: int
    api_key: str = field(repr=False)
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)
    reasoning_effort: str | None = None  # sent as `reasoning_effort` when set


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    tiers: tuple[Tier, ...]

    @property
    def db_path(self) -> Path:
        return self.data_dir / "grader.db"

    @property
    def secrets(self) -> tuple[str, ...]:
        """Values that must never appear in logs or error messages."""
        values = [t.api_key for t in self.tiers]
        values += [v for t in self.tiers for v in t.extra_headers.values()]
        return tuple(v for v in values if v and v != "unused")


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or APP_DIR / ".env", override=False)
    env = os.environ.get
    max_tokens = int(env("LLM_MAX_TOKENS", "4096"))
    tiers: list[Tier] = []

    # Tier 1: any OpenAI-compatible endpoint, for example a local proxy.
    # The reasoning level is set explicitly: without it the backend default applies, and measured
    # behaviour did not match the default listed in the model catalog.
    if env("LLM_PROXY_BASE_URL") and env("LLM_PROXY_MODEL"):
        effort = env("LLM_PROXY_REASONING_EFFORT", "medium") or None
        if effort not in (None, *PROXY_REASONING_LEVELS):
            raise ValueError(f"LLM_PROXY_REASONING_EFFORT must be one of {PROXY_REASONING_LEVELS}")
        tiers.append(Tier(
            name="proxy",
            base_url=env("LLM_PROXY_BASE_URL"),
            model=env("LLM_PROXY_MODEL"),
            timeout_s=float(env("LLM_PROXY_TIMEOUT_S", "90")),
            max_tokens=max_tokens,
            api_key=env("LLM_PROXY_API_KEY", ""),
            reasoning_effort=effort,
        ))

    # Tier 2: Gemini on Vertex AI. The OpenAI-compatible endpoint rejects an API key sent as a
    # Bearer token (HTTP 401) but accepts it in the x-goog-api-key header, so the Bearer value
    # is a placeholder.
    project = env("GOOGLE_CLOUD_PROJECT", "")
    if env("VERTEX_API_KEY") and project:
        location = env("GOOGLE_CLOUD_LOCATION", "global")
        tiers.append(Tier(
            name="vertex",
            base_url=(f"https://aiplatform.googleapis.com/v1/projects/{project}"
                      f"/locations/{location}/endpoints/openapi"),
            model="google/" + env("VERTEX_MODEL", "gemini-3.8-flash"),
            timeout_s=float(env("VERTEX_TIMEOUT_S", "60")),
            max_tokens=max_tokens,
            api_key="unused",
            extra_headers={"x-goog-api-key": env("VERTEX_API_KEY")},
        ))

    # Tier 3: NVIDIA NIM. Longer timeout: under load its first token can take 30-45 s.
    if env("NIM_API_KEY"):
        tiers.append(Tier(
            name="nim",
            base_url=env("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            model=env("NIM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            timeout_s=float(env("NIM_TIMEOUT_S", "120")),
            max_tokens=max_tokens,
            api_key=env("NIM_API_KEY"),
        ))

    data_dir = Path(env("GRADER_DATA_DIR", str(APP_DIR / "var")))
    return Settings(data_dir=data_dir, tiers=tuple(tiers))
