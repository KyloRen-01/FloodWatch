"""One answer under one test condition: the baseline (No RAG: the question alone, or every post with no search) or RAG
(the retrieved posts), in one modality."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .llm import Chat
from .posts import Post
from .prompts import MUST_ANSWER, messages
from .store import Index

MODES = ("baseline", "rag")
NO_MODALITY = "-"  # a question-only baseline sees no posts, so it has no modality and runs once per question


@dataclass(frozen=True)
class Answer:
    question: str
    mode: str
    modality: str
    must_answer: bool  # whether the prompt forbade "I don't know"
    text: str
    prompt: list[dict]
    hits: list[tuple[Post, float]]  # the retrieved posts; empty for the baseline
    seconds: float


def condition(mode: str, modality: str) -> str:
    """The name MUST_ANSWER and --must-answer use: "baseline", or the RAG modality."""
    return "baseline" if mode == "baseline" else modality


def answer(question: str, mode: str, modality: str, *, chat: Chat, index: Index | None, top_k: int,
           posts: list[Post] | None = None, must_answer: bool | None = None) -> Answer:
    """posts: every post, shown to the baseline; None makes the baseline question-only. must_answer: None follows
    MUST_ANSWER."""
    start = time.perf_counter()
    rag = mode == "rag"
    modality = modality if rag or posts is not None else NO_MODALITY
    must_answer = condition(mode, modality) in MUST_ANSWER if must_answer is None else must_answer
    hits = index.search(question, modality, top_k) if rag else []
    prompt = messages(question, [post for post, _ in hits] if rag else posts, modality, must_answer)
    return Answer(question, mode, modality, must_answer, chat(prompt), prompt, hits, time.perf_counter() - start)


def conditions(modalities: list[str], baseline: bool = True, rag: bool = True,
               every_post: bool = False) -> list[tuple[str, str]]:
    """The test grid: the baseline once (in each modality, if it sees every post), then RAG in each modality."""
    base = [("baseline", modality) for modality in modalities] if every_post else [("baseline", NO_MODALITY)]
    return (base if baseline else []) + ([("rag", modality) for modality in modalities] if rag else [])
