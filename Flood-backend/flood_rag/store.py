"""Embeddings and the Qdrant index: one point per post, with a dense and a keyword vector for each modality."""

from __future__ import annotations

import re
import uuid
import zlib
from typing import Callable

import numpy as np
from qdrant_client import QdrantClient, models

from .config import Settings
from .posts import CAPTION_LIMIT, MODALITIES, Post

Embed = Callable[[list[str]], np.ndarray]  # texts -> one unit-length vector per text
NO_PHOTO = "No usable flood photo."
CHUNK_WORDS, OVERLAP_WORDS = 60, 10  # caption words per text piece: at most 108 tokens on the final dataset
WORD = re.compile(r"\w+")
# English, Filipino and Cebuano function words. Without them, "May baha ba sa Matina?" would match posts on the
# rare-looking "may", "ba" and "sa" rather than on "Matina".
STOPWORDS = frozenset("""
a an and are as at be by can did do does for from has have how in is it no not of on or that the there this to was
were what when where which who why will with yes
ang at ay ba bakit dito doon iyan kailan may mayroon mga na ng ni paano po saan sa si sino wala yan
asa diay didto dinhi kanus kay kinsa kini kana lang naa nga ngano niini og ra ug unsa usab
""".split())


def sentence_embedder(model_name: str) -> Embed:
    from sentence_transformers import SentenceTransformer  # imported here because it takes a few seconds

    model = SentenceTransformer(model_name, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def keywords(text: str) -> models.SparseVector:
    """The distinct words of a text as a sparse vector. Qdrant weights rare words, such as place names, higher (IDF)."""
    ids = sorted({zlib.crc32(word.encode()) for word in WORD.findall(text.lower()) if word not in STOPWORDS})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))


def caption_pieces(post: Post) -> list[str]:
    """The post's text in pieces the embedding model reads whole (it stops at 128 tokens): the header (source, date,
    location), then CHUNK_WORDS caption words per piece, overlapping by OVERLAP_WORDS so no sentence is lost at a cut.
    The header is its own piece because a long location list can take most of the 128 tokens."""
    words = post.caption[:CAPTION_LIMIT].split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    starts = range(0, max(len(words) - OVERLAP_WORDS, 1), step)
    return [post.header()] + [f"Caption: {' '.join(words[start:start + CHUNK_WORDS])}" for start in starts]


def mean_vectors(groups: list[list[str]], embed: Embed) -> np.ndarray:
    """One unit vector per group of texts: the mean of the texts' vectors."""
    flat = embed([text for texts in groups for text in texts])
    ends = np.cumsum([len(texts) for texts in groups])
    return unit(np.stack([flat[end - len(texts):end].mean(axis=0) for texts, end in zip(groups, ends)]))


def post_vectors(posts: list[Post], embed: Embed) -> dict[str, np.ndarray]:
    """Text: the mean of the caption pieces' vectors, and image: the mean of the photos' vectors, so nothing is cut
    off by the model's input limit. Multimodal: text and image averaged."""
    text = mean_vectors([caption_pieces(post) for post in posts], embed)
    image = mean_vectors([[photo.describe() for photo in post.photos] or [NO_PHOTO] for post in posts], embed)
    return {"text": text, "image": image, "multimodal": unit(text + image)}


class Index:
    def __init__(self, client: QdrantClient, collection: str, embed: Embed, hybrid: bool = True):
        self.client, self.collection, self.embed, self.hybrid = client, collection, embed, hybrid

    def build(self, posts: list[Post]) -> None:
        """Replace the collection with these posts."""
        dense = post_vectors(posts, self.embed)
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        size = dense["text"].shape[1]
        self.client.create_collection(
            self.collection,
            vectors_config={m: models.VectorParams(size=size, distance=models.Distance.COSINE) for m in MODALITIES},
            sparse_vectors_config={f"{m}_words": models.SparseVectorParams(modifier=models.Modifier.IDF)
                                   for m in MODALITIES})
        self.client.upsert(self.collection, [
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, post.id)), payload=post.payload(),
                               vector={**{m: dense[m][i].tolist() for m in MODALITIES},
                                       **{f"{m}_words": keywords(post.describe(m)) for m in MODALITIES}})
            for i, post in enumerate(posts)])

    def search(self, question: str, modality: str, top_k: int) -> list[tuple[Post, float]]:
        """The top posts in one modality: by meaning, fused with keyword matches when hybrid. Reposts of a story
        that is already in the results are skipped."""
        dense = self.embed([question])[0].tolist()
        limit = 3 * top_k  # room to skip reposts
        if self.hybrid:
            result = self.client.query_points(
                self.collection, limit=limit, query=models.FusionQuery(fusion=models.Fusion.RRF),
                prefetch=[models.Prefetch(query=dense, using=modality, limit=limit),
                          models.Prefetch(query=keywords(question), using=f"{modality}_words", limit=limit)])
        else:
            result = self.client.query_points(self.collection, query=dense, using=modality, limit=limit)
        hits, seen = [], set()
        for point in result.points:
            post = Post.from_payload(point.payload)
            if post.caption[:200] not in seen:
                seen.add(post.caption[:200])
                hits.append((post, point.score))
        return hits[:top_k]


def open_index(settings: Settings) -> Index:
    client = (QdrantClient(url=settings.qdrant_url) if settings.qdrant_url
              else QdrantClient(path=str(settings.qdrant_path)))
    return Index(client, settings.collection, sentence_embedder(settings.embedding_model), settings.hybrid)
