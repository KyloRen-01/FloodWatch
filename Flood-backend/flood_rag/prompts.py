"""Prompts. Every condition gets the same instructions: answer directly, with only what the question asks. The baseline
(No RAG) gets the question alone, or with --every-post every post; RAG gets the retrieved posts. Posts are shown as
one modality sees them. The conditions in MUST_ANSWER must also always give an answer; the others may say that they do
not know."""

from __future__ import annotations

from .posts import Post

MUST_ANSWER = ("baseline", "text", "image", "multimodal")  # every condition, as in the final Pilot_Final_testing run
QUESTION = "\n\nQuestion: "  # ends the posts; llm.py caches the prompt up to here

SYSTEM = (
    "You are FloodWatch Davao, an assistant that answers questions about floods in the Davao Region, Philippines. "
    "Reply in the language of the question (English, Filipino or Cebuano). Answer directly with only what the question "
    "asks, without reasoning, explanation or advice: asked \"Where were the floods on July 24, 2026?\", give only the "
    "places."
)
GROUNDING = (
    "Answer from the flood posts below. Photo labels: severity is the flood level in that photo (no_flood, minor, "
    "moderate, major, or not_assessable when the depth cannot be judged), and Post severity is the highest among the "
    "post's photos. road says which vehicles could pass in that photo: passable_all_vehicles means all vehicles; "
    "not_passable_light_vehicles means cars and motorcycles could not, but larger vehicles such as trucks and buses "
    "could; not_passable_all_vehicles means no vehicle could; no_road_visible or not_assessable means the photo does "
    "not show it."
)
ANSWER_ALONE = "Always give an answer from your own knowledge, even when you are not sure: never reply that you do not know."
ANSWER_POSTS = (
    "Always give an answer: use the posts, and where they do not cover the question, answer from your own knowledge. "
    "Never reply that you do not know or that the posts do not say."
)


def messages(question: str, posts: list[Post] | None, modality: str, must_answer: bool = False) -> list[dict]:
    """posts: the posts to show (every post for the baseline, the retrieved ones for RAG), as one modality sees them;
    None for a question-only baseline. must_answer adds the rule that forbids "I don't know"."""
    if posts is None:
        return [{"role": "system", "content": SYSTEM + (f"\n\n{ANSWER_ALONE}" if must_answer else "")},
                {"role": "user", "content": question}]
    shown = "\n\n".join(f"[{post.id}]\n{post.describe(modality)}" for post in posts)
    return [{"role": "system", "content": f"{SYSTEM}\n\n{GROUNDING}" + (f"\n\n{ANSWER_POSTS}" if must_answer else "")},
            {"role": "user", "content": f"Flood posts:\n\n{shown}{QUESTION}{question}"}]
