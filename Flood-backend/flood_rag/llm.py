"""Chat completions from Claude, an OpenAI-compatible endpoint (Groq, Gemini or Ollama), or a dry run without an LLM."""

from __future__ import annotations

import os
from collections import Counter
from typing import Callable

from openai import OpenAI

from .config import PROVIDERS, Settings
from .prompts import QUESTION

Chat = Callable[[list[dict]], str]  # messages -> reply
DRY_RUN = "(dry run: no LLM was called. Set LLM_PROVIDER in .env to get answers.)"
USAGE = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
CACHE_MIN_CHARS = 30_000  # the baseline's 100 posts are 59K-143K characters; RAG's five at most about 13K


def chat_client(settings: Settings) -> Chat:
    if settings.provider == "none":
        return lambda messages: DRY_RUN
    if settings.provider == "anthropic":
        return claude_client(settings)
    base_url, _, key_name = PROVIDERS[settings.provider]
    api_key = os.environ.get(key_name) if key_name else "ollama"  # Ollama ignores the key but the client needs one
    if not api_key:
        raise SystemExit(f"LLM_PROVIDER={settings.provider} needs {key_name} in Flood-backend/.env")
    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=6, timeout=120)  # retries also wait out rate limits

    def chat(messages: list[dict]) -> str:
        reply = client.chat.completions.create(model=settings.model, messages=messages,
                                               temperature=settings.temperature, max_tokens=settings.max_tokens)
        return (reply.choices[0].message.content or "").strip()

    return chat


def claude_client(settings: Settings) -> Chat:
    """Claude through the Anthropic SDK. Thinking depth is set by effort (LLM_EFFORT); Claude takes no temperature.
    A request its safety classifiers decline is re-run on Anthropic's recommended fallback model. chat.usage adds up
    the tokens of every request."""
    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY in Flood-backend/.env")
    client = anthropic.Anthropic(max_retries=6, timeout=300)  # the baseline sends every post
    usage = Counter()

    def chat(messages: list[dict]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        reply = client.beta.messages.create(
            model=settings.model, max_tokens=settings.max_tokens, system=system,
            messages=[cache_posts(m) for m in messages if m["role"] != "system"],
            output_config={"effort": settings.effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        usage.update({field: getattr(reply.usage, field) or 0 for field in USAGE})
        if reply.stop_reason == "refusal":
            return "(refused by the model)"
        text = "".join(block.text for block in reply.content if block.type == "text").strip()
        return text + (" [cut off at LLM_MAX_TOKENS]" if reply.stop_reason == "max_tokens" else "")

    chat.usage = usage
    return chat


def cache_posts(message: dict) -> dict:
    """Split a user message before its question and mark long posts for Anthropic's prompt cache. The baseline sends
    the same 100 posts with every question, so from the second question on they cost a tenth of the input price. RAG's
    few posts change with every question; caching them would only add the 25% write price."""
    posts, separator, question = message["content"].rpartition(QUESTION)
    if not separator or len(posts) < CACHE_MIN_CHARS:
        return message
    return {"role": message["role"], "content": [
        {"type": "text", "text": posts, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": separator.lstrip() + question}]}
