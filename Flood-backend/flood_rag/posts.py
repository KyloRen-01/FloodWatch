"""Flood posts from the pipeline's CSV files, and what each modality shows of them."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

MODALITIES = ("text", "image", "multimodal")
CAPTION_LIMIT = 1200  # characters of a caption shown to the LLM

csv.field_size_limit(10_000_000)


@dataclass(frozen=True)
class Photo:
    number: int  # position in the post
    flood: bool
    severity: str
    road: str
    description: str

    def describe(self) -> str:
        water = "floodwater" if self.flood else "no floodwater"
        return f"Photo {self.number}: {water}; severity {self.severity}; road {self.road}. {self.description}"


@dataclass(frozen=True)
class Post:
    id: str
    source: str
    url: str
    caption: str
    datetime: str
    location: str
    severity: str  # post_visual_severity: the highest severity among the post's photos
    photos: tuple[Photo, ...]  # only photos the classifier judged valid flood evidence

    def header(self) -> str:
        """What NER read from the post, shown before its caption."""
        return f"Source: {self.source}\nDate: {self.datetime}\nLocation: {self.location}"

    def describe(self, modality: str) -> str:
        """The post as one modality sees it. Text: the caption and what NER read from it. Image: the photo labels."""
        text = f"{self.header()}\nCaption: {self.caption[:CAPTION_LIMIT]}"
        image = "\n".join([f"Post severity: {self.severity}"] + [photo.describe() for photo in self.photos])
        return {"text": text, "image": image, "multimodal": f"{text}\n{image}"}[modality]

    def payload(self) -> dict:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict) -> Post:
        return cls(**{**payload, "photos": tuple(Photo(**photo) for photo in payload["photos"])})


def load_posts(path: Path) -> list[Post]:
    """Posts from one CSV, or from every CSV in a folder: the gold sample or data/image_classified."""
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    posts = []
    for file in files:
        with file.open(encoding="utf-8-sig", newline="") as stream:
            posts += [_post(row, f"{file.stem}#{number}") for number, row in enumerate(csv.DictReader(stream), 1)]
    return posts


def _post(row: dict, fallback_id: str) -> Post:
    records = json.loads(row.get("image_classification") or "[]")
    photos = tuple(Photo(number, record["flood_presence"] is True, record["visual_severity"],
                         record["infrastructure_accessibility"], record["visual_description"])
                   for number, record in enumerate(records, 1) if record["is_valid_flood_evidence"] is True)
    return Post(
        id=row.get("post_id") or fallback_id,
        source=row.get("page_source", ""),
        url=row.get("url", ""),
        caption=" ".join(row["text_content"].split()),
        datetime=row.get("datetime", ""),
        location=row.get("location", ""),
        severity=records[0]["post_visual_severity"] if records else "not_assessable",
        photos=photos,
    )
