"""Offline tests: a word-hashing embedder stands in for the sentence model, and Qdrant runs in memory."""

import argparse
import csv
import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from flood_rag.__main__ import forced, llms
from flood_rag.config import load_settings
from flood_rag.llm import DRY_RUN, cache_posts
from flood_rag.posts import load_posts
from flood_rag.prompts import ANSWER_ALONE, ANSWER_POSTS, GROUNDING, SYSTEM, messages
from flood_rag.rag import NO_MODALITY, answer, conditions
from flood_rag.sheet import tab_name
from flood_rag.store import Index, unit


def fake_embed(texts: list[str]) -> np.ndarray:
    """Bag of words hashed into 64 dimensions: texts that share words get similar vectors."""
    vectors = np.full((len(texts), 64), 1e-6)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.strip(".,:;[]()").encode()) % 64] += 1
    return unit(vectors)


def photo(description: str, valid: bool = True, severity: str = "moderate") -> dict:
    return {"is_valid_flood_evidence": valid, "flood_presence": valid, "visual_severity": severity,
            "post_visual_severity": "major", "infrastructure_accessibility": "not_passable_light_vehicles",
            "visual_description": description}


POSTS = [
    ("P001", "baha sa matina davao city", "Matina (barangay)",
     [photo("Brown water reaches the doorsteps of houses."), photo("A rainfall advisory card.", valid=False)]),
    ("P002", "flood along the toril highway", "Toril (barangay)",
     [photo("A jeepney stuck in knee deep water on a highway.", severity="major")]),
    ("P003", "rainfall advisory for davao region", "REGION XI (DAVAO REGION) (region)", []),
    ("P004", "baha sa matina davao city", "Matina (barangay)", [photo("Brown water reaches the doorsteps of houses.")]),
]  # P004 reposts P001's story


def write_csv(path: Path, with_ids: bool = True) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ["post_id", "page_source", "text_content", "datetime", "location",
                                         "image_classification", "url"])
        writer.writeheader()
        for post_id, caption, location, photos in POSTS:
            writer.writerow({"post_id": post_id if with_ids else "", "page_source": "SunStar Davao",
                             "text_content": caption, "datetime": "July 24, 2026", "location": location,
                             "image_classification": json.dumps(photos), "url": f"https://example.com/{post_id}"})
    return path


class RagTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.posts = load_posts(write_csv(Path(self.temp.name) / "posts.csv"))
        self.index = Index(QdrantClient(":memory:"), "test", fake_embed)
        self.index.build(self.posts)

    def tearDown(self):
        self.temp.cleanup()

    def test_loading_keeps_only_valid_photos_and_falls_back_to_file_row_ids(self):
        self.assertEqual([post.id for post in self.posts], ["P001", "P002", "P003", "P004"])
        self.assertEqual([len(post.photos) for post in self.posts], [1, 1, 0, 1])
        self.assertEqual((self.posts[0].severity, self.posts[2].severity), ("major", "not_assessable"))
        unnamed = load_posts(write_csv(Path(self.temp.name) / "classified.csv", with_ids=False))
        self.assertEqual(unnamed[1].id, "classified#2")

    def test_each_modality_shows_only_its_own_information(self):
        post = self.posts[0]
        self.assertIn("Matina", post.describe("text"))
        self.assertNotIn("doorsteps", post.describe("text"))
        self.assertIn("doorsteps", post.describe("image"))
        for hidden in ("matina", "Matina", "July", "SunStar"):
            self.assertNotIn(hidden, post.describe("image"))
        self.assertTrue(all(part in post.describe("multimodal") for part in ("Matina", "doorsteps")))

    def test_search_uses_the_vector_of_the_chosen_modality(self):
        self.assertEqual(self.index.search("jeepney knee deep water", "image", 1)[0][0].id, "P002")
        self.assertIn(self.index.search("baha sa matina", "text", 1)[0][0].id, {"P001", "P004"})  # same story
        found, _ = self.index.search("toril highway jeepney", "multimodal", 1)[0]
        self.assertEqual(found, self.posts[1])  # the payload rebuilds the same post

    def test_reposts_of_a_story_are_returned_once(self):
        ids = [post.id for post, _ in self.index.search("baha sa matina", "text", 4)]
        self.assertEqual(len(ids), 3)
        self.assertEqual(len({"P001", "P004"} & set(ids)), 1)

    def test_dense_only_search_matches_the_senior_setup(self):
        dense = Index(QdrantClient(":memory:"), "dense", fake_embed, hybrid=False)
        dense.build(self.posts)
        self.assertEqual(dense.search("jeepney knee deep water", "image", 1)[0][0].id, "P002")

    def test_prompt_shows_the_posts_as_one_modality_sees_them(self):
        hits = self.index.search("matina", "image", 2)
        prompt = messages("May baha ba sa Matina?", [post for post, _ in hits], "image")
        self.assertEqual(prompt[0]["content"], f"{SYSTEM}\n\n{GROUNDING}")
        self.assertIn(f"[{hits[0][0].id}]", prompt[-1]["content"])
        self.assertNotIn("baha sa matina davao city", prompt[-1]["content"])  # captions stay out of image-only
        self.assertTrue(prompt[-1]["content"].endswith("\n\nQuestion: May baha ba sa Matina?"))

    def test_baseline_sees_every_post_or_the_question_alone_and_rag_the_retrieved_posts(self):
        prompts = []
        chat = lambda prompt: prompts.append(prompt) or "ok"  # noqa: E731
        every = answer("q", "baseline", "image", chat=chat, index=None, top_k=2, posts=self.posts)
        alone = answer("q", "baseline", "image", chat=chat, index=None, top_k=2)
        rag = answer("q", "rag", "image", chat=chat, index=self.index, top_k=2)
        self.assertEqual((every.modality, every.hits), ("image", []))
        self.assertTrue(all(f"[{post.id}]" in prompts[0][-1]["content"] for post in self.posts))
        self.assertNotIn("baha sa matina", prompts[0][-1]["content"])  # every post, but in the image view
        self.assertEqual((alone.modality, alone.hits), (NO_MODALITY, []))
        self.assertEqual(prompts[1], [{"role": "system", "content": f"{SYSTEM}\n\n{ANSWER_ALONE}"},
                                      {"role": "user", "content": "q"}])
        self.assertEqual((rag.modality, len(rag.hits), rag.text), ("image", 2, "ok"))
        self.assertEqual(sum(f"[{post.id}]" in prompts[2][-1]["content"] for post in self.posts), 2)

    def test_every_condition_must_answer_unless_told_otherwise(self):
        system = lambda prompt: prompt[0]["content"]  # noqa: E731
        ask = lambda mode, modality, **rule: answer("q", mode, modality, chat=system, index=self.index,  # noqa: E731
                                                    top_k=1, **rule)
        for result in (ask("rag", "text"), ask("rag", "image"), ask("rag", "multimodal")):
            self.assertEqual((result.must_answer, result.text), (True, f"{SYSTEM}\n\n{GROUNDING}\n\n{ANSWER_POSTS}"))
        self.assertEqual(ask("baseline", "-").text, f"{SYSTEM}\n\n{ANSWER_ALONE}")
        self.assertEqual((ask("rag", "multimodal", must_answer=False).must_answer,
                          ask("rag", "multimodal", must_answer=False).text), (False, f"{SYSTEM}\n\n{GROUNDING}"))
        self.assertEqual(ask("rag", "text", must_answer=False).text, f"{SYSTEM}\n\n{GROUNDING}")
        self.assertIn(ANSWER_POSTS, ask("rag", "multimodal", must_answer=True).text)

    def test_must_answer_flag_names_the_forced_conditions(self):
        flag = lambda *names: argparse.Namespace(must_answer=list(names))  # noqa: E731
        self.assertIsNone(forced(argparse.Namespace(must_answer=None), "rag", "text"))  # no flag: MUST_ANSWER
        self.assertFalse(forced(flag(), "baseline", NO_MODALITY))  # the flag alone forces nobody
        self.assertTrue(forced(flag("baseline", "multimodal"), "baseline", NO_MODALITY))
        self.assertEqual([forced(flag("multimodal"), "rag", m) for m in ("text", "multimodal")], [False, True])

    def test_conditions_run_the_baseline_and_rag_in_each_modality(self):
        self.assertEqual(conditions(["text", "image"]), [("baseline", NO_MODALITY), ("rag", "text"), ("rag", "image")])
        self.assertEqual(conditions(["text", "image"], every_post=True),
                         [("baseline", "text"), ("baseline", "image"), ("rag", "text"), ("rag", "image")])
        self.assertEqual(conditions(["multimodal"], baseline=False), [("rag", "multimodal")])
        self.assertEqual(conditions(["multimodal"], rag=False, every_post=True), [("baseline", "multimodal")])

    def test_claude_caches_the_baselines_posts_but_not_rags_or_the_question(self):
        long = messages("q", self.posts * 400, "multimodal")[-1]  # as long as the baseline's 100 real posts
        posts, question = cache_posts(long)["content"]
        self.assertEqual(posts["cache_control"], {"type": "ephemeral"})
        self.assertEqual((question["text"], f"{posts['text']}\n\n{question['text']}"), ("Question: q", long["content"]))
        short = messages("q", self.posts, "multimodal")[-1]  # a RAG prompt's few posts
        self.assertEqual(cache_posts(short), short)


class ModelChoiceTests(unittest.TestCase):
    def test_model_specs_name_a_provider_and_optionally_a_model(self):
        settings = load_settings()
        self.assertEqual(settings.with_llm("ollama:llama3.2:3b").llm, "ollama:llama3.2:3b")
        self.assertEqual(settings.with_llm("groq").llm, "groq:llama-3.3-70b-versatile")
        with self.assertRaises(SystemExit):
            settings.with_llm("chatgpt")

    def test_each_requested_model_gets_its_own_client(self):
        models = llms(["none", "none:other"], load_settings())
        self.assertEqual([llm for llm, _ in models], ["none:dry-run", "none:other"])
        self.assertEqual(models[0][1]([{"role": "user", "content": "q"}]), DRY_RUN)

    def test_rating_tabs_name_the_condition(self):
        self.assertEqual(tab_name("anthropic:claude-sonnet-5-5", "baseline", NO_MODALITY, False), "Baseline (No RAG)")
        self.assertEqual(tab_name("anthropic:claude-sonnet-5-5", "baseline", "image", False), "No RAG image")
        self.assertEqual(tab_name("anthropic:claude-sonnet-5-5", "rag", "multimodal", False), "RAG multimodal")
        self.assertEqual(tab_name("ollama:llama3.2:3b", "rag", "text", True), "RAG text 3b")


if __name__ == "__main__":
    unittest.main()


class CaptionPieceTests(unittest.TestCase):
    def test_long_captions_are_split_and_averaged(self):
        from flood_rag.posts import Post
        from flood_rag.store import CHUNK_WORDS, caption_pieces, post_vectors
        words = [f"w{n}" for n in range(130)]
        post = Post("P001", "page", "", " ".join(words), "July 24, 2026", "DAVAO CITY (citymun)", "major", ())
        pieces = caption_pieces(post)
        self.assertEqual(pieces[0], post.header())
        self.assertEqual(len(pieces), 4)  # header + words 0-59, 50-109, 100-129
        self.assertTrue(pieces[1].endswith(f"w{CHUNK_WORDS - 1}") and "w50" in pieces[2] and "w129" in pieces[3])
        short = Post("P002", "page", "", "baha sa matina", "", "", "minor", ())
        self.assertEqual(len(caption_pieces(short)), 2)
        embed = lambda texts: unit(np.array([[len(t), 1.0] for t in texts]))  # noqa: E731
        vectors = post_vectors([post, short], embed)
        expected = unit(embed(pieces).mean(axis=0))
        np.testing.assert_allclose(vectors["text"][0], expected)
