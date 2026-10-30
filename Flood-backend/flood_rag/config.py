"""Settings, read from environment variables and Flood-backend/.env."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))  # where embedding models are downloaded

# Free OpenAI-compatible endpoints: base URL, default model, and the .env variable that holds the API key.
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", "GEMINI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "llama3.2:3b", None),
    "anthropic": (None, "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),  # Anthropic SDK, not an OpenAI-compatible endpoint
    "none": (None, "dry-run", None),  # no LLM: shows the retrieved posts and prompt only
}


@dataclass(frozen=True)
class Settings:
    data_path: Path
    qdrant_url: str | None  # a Qdrant server; None uses local mode, stored in Flood-backend/qdrant_data
    collection: str
    embedding_model: str
    hybrid: bool  # dense search fused with keyword search; False is dense only, as in the senior project
    provider: str
    model: str
    temperature: float  # not sent to Claude, which rejects it
    max_tokens: int
    effort: str  # Claude's thinking effort: low, medium, high, xhigh or max
    top_k: int

    @property
    def qdrant_path(self) -> Path:
        return ROOT / "qdrant_data"

    @property
    def llm(self) -> str:
        return f"{self.provider}:{self.model}"

    def with_llm(self, spec: str) -> Settings:
        """A copy that uses another LLM, given as "provider" or "provider:model" (e.g. gemini:gemini-2.5-flash)."""
        provider, _, model = spec.partition(":")
        return replace(self, provider=check_provider(provider), model=model or PROVIDERS[provider][1])


def check_provider(provider: str) -> str:
    if provider not in PROVIDERS:
        raise SystemExit(f"Unknown LLM provider {provider!r}; use one of: {', '.join(PROVIDERS)}")
    return provider


def load_settings() -> Settings:
    env = os.environ.get
    provider = check_provider(env("LLM_PROVIDER", "none").lower())
    return Settings(
        data_path=ROOT / env("DATA_PATH", "gold_sample_100_caption_datetime_flood_image.csv"),
        qdrant_url=env("QDRANT_URL") or None,
        collection=env("QDRANT_COLLECTION", "flood_posts"),
        embedding_model=env("EMBEDDING_MODEL", "sentence-transformers/paraphrase-xlm-r-multilingual-v1"),
        hybrid=env("HYBRID", "true").lower() in ("1", "true", "yes"),
        provider=provider,
        model=env("LLM_MODEL") or PROVIDERS[provider][1],
        temperature=float(env("LLM_TEMPERATURE", "0")),
        max_tokens=int(env("LLM_MAX_TOKENS", "500")),
        effort=env("LLM_EFFORT", "low").strip().strip('"').lower(),
        top_k=int(env("TOP_K", "5")),
    )
