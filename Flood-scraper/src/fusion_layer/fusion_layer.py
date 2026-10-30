#!/usr/bin/env python3
"""Fusion layer: combine each post's caption, NER datetime and location, and photo labels into one checked record
with a confidence score. Deterministic: word lists and the PSGC reference tables only, no model or API calls.

Run (from Flood-scraper):
    python src/fusion_layer/fusion_layer.py --sheet <rated sheet .xlsx> [--sheet <another rater's sheet>]
        [--posts <pipeline posts CSV>] [--labels <folder with *_evidence.jsonl> ...]
        [--weights 0.25 0.25 0.25 0.25] [--output-dir data/GOLD_DATA/fusion] [--overwrite]

Inputs
- The validation sheet, one row per photo. Only Post (the caption), Datetime, Location, Image, Flood presence,
  Visual severity and Post visual severity are loaded; rater "(1/0)" columns, Visual description, Infrastructure
  accessibility and Picture never are. Post-level cells merged over a post's rows are forward-filled within the
  post, and the post ID is the Image name without its photo number (P001_2 -> P001, fb_<hash>_01.jpg -> fb_<hash>).
  Several sheets (one per rater) must hold the same values in these columns.
- The pipeline's posts CSV (post_id, text_content, datetime, location, image_classification) is preferred when
  given: it lists every photo of a post, while a rating sheet lists only the photos that show floodwater. Every
  sheet value is checked against it, and the Opus label log (*_evidence.jsonl), when given, against its photos.
- data/reference: the PSGC barangays of DAVAO CITY (refcitymun.csv + refbrgy.csv).
Labels are normalised before matching: case, spaces, hyphens and underscores ("Not assessable" = not_assessable).

Formula, as implemented
    C_fused = sum(w_i * x_i) / sum(w_i) over the components x_i available for the post, with w = --weights for
    (GeoMatch, TimeMatch, Validity_img, Agreement), 0.25 each by default; with equal weights this is
    C_fused = (GeoMatch + TimeMatch + Validity_img + Agreement) / number of components available.
    A missing component is skipped, not counted as 0. Only Agreement can be missing.

    GeoMatch (Location): 1.0 = a Davao City barangay from the PSGC list and no other city or municipality;
        0.5 = Davao City without one of its barangays, or a Davao City barangay alongside another city or
        municipality; 0.0 = no place, or only places outside Davao City (a region or province alone is no place).
    TimeMatch (Datetime): 1.0 = the post has a datetime; 0.5 = it has none, but the caption has a relative time
        word (kanina, karon, this morning); 0.0 = neither.
    Validity_img (Flood presence): the share of the post's assessable photos (visual severity no_flood, minor,
        moderate or major) with flood presence = yes; 0.0 when no photo is assessable.
    Agreement (caption vs Post visual severity): with no_flood = 0, minor = 1/3, moderate = 2/3, major = 1 and
        S_img = Post visual severity, 1 - |S_txt - S_img| when the caption gives a level S_txt; when it claims
        flooding without one, 1.0 if S_img isn't no_flood, else 0.0. Missing when there is no S_img (not_assessable)
        or the caption neither claims flooding nor gives a level.

    S_txt is the highest level among the caption's depth and impact phrases (CAPTION_LEVELS) and its
    "<number> cm/in/ft/m deep" readings, skipping numbers right after a wave word; if there is none, no_flood when
    the caption says there is no flood (NO_FLOOD) and claims none; otherwise there is no S_txt. The caption claims
    flooding when it has a FLOOD_CLAIM word or a level above no_flood.

fused_severity and conflict_status never use the weights:
    fused_severity = S_img when there is one; otherwise S_txt; otherwise "unknown".
    conflict_status, first rule that fits:
        no S_img                                      -> unverified_text_only
        no S_txt and the caption claims no flooding   -> image_only
        no S_txt and the caption claims flooding      -> photo_confirms (not_supported_by_photo if S_img = no_flood)
        S_txt = S_img                                 -> consistent
        S_img = no_flood                              -> not_supported_by_photo
        S_txt > S_img                                 -> text_exaggerated
        S_txt < S_img                                 -> visual_override

Outputs in --output-dir: fusion.csv (post_id, fused_severity, conflict_status, fused_confidence, 2 decimals) and
fusion_audit.csv (every component, S_txt with the caption words behind it, S_img, photo counts and the checks).
Post visual severity is also checked against the worst assessable photo's visual severity. With --dataset <CSV with
post_id>, also <dataset name>_fused.csv: the dataset unchanged, plus MERGED_COLUMNS after its own columns.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = PROJECT / "data/reference"
DEFAULT_OUTPUT = PROJECT / "data/GOLD_DATA/fusion"
COMPONENTS = ("geo_match", "time_match", "validity_img", "agreement")
DEFAULT_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
LEVELS = {"no_flood": 0.0, "minor": 1 / 3, "moderate": 2 / 3, "major": 1.0}
MISSING = {"", "unknown", "none", "null", "nan", "nat", "n/a"}
NEAR_CONSTANT = 0.9  # a component with one value for this share of posts is flagged in the summary

# The only sheet columns read, and their names here. Never: rater "(1/0)" columns, Visual description,
# Infrastructure accessibility, Picture.
SHEET_COLUMNS = {"Post": "caption", "Datetime": "datetime", "Location": "location", "Image": "image",
                 "Flood presence": "flood_presence", "Visual severity": "visual_severity",
                 "Post visual severity": "post_visual_severity"}
POST_FIELDS = ["caption", "datetime", "location", "post_visual_severity"]  # one value per post, merged in sheets
MERGED_COLUMNS = [*COMPONENTS, "fused_confidence", "fused_severity", "conflict_status"]  # added by --dataset


def _phrases(text: str) -> list[str]:
    return [phrase.strip() for phrase in text.split(",") if phrase.strip()]


# Caption word lists (English, Tagalog, Bisaya). A phrase matches whole words of the caption, lower-cased with
# punctuation and hyphens read as spaces ("knee-deep" = "knee deep"), and the longest phrase at a position wins,
# so "half knee" is not also read as "knee" and "flood control" is not a flood claim.
FLOOD_CLAIM = _phrases("""
flood, floods, flooded, flooding, floodwater, floodwaters, flash flood, flashflood, street flooding, streetflooding,
inundated, inundation, submerged, underwater, overflow, overflowed, overflowing, rising water,
baha, bumaha, binaha, binabaha, nagbaha, nagbabaha, pagbaha, binahaan, nabahaan, nibaha, gibaha, mibaha,
tubig baha, lunop, nalunop, gilunop, milunop, lubog, nalubog, gilubog, apaw, miapaw, niapaw, umapaw, umaapaw
""")
# Mentions of floods that don't say one is happening.
NOT_A_CLAIM = _phrases("""
flood control, flood controls, flood prone, flood risk, flood warning, flood alert, flood advisory, flood monitoring,
flood mitigation, flood management, flood drill, flood insurance, flood free, flood capital, flood hazard, flood map,
bahaon, bahaonon, dili bahaon, layo sa baha
""")
# The caption says there is no flood (any more).
NO_FLOOD = _phrases("""
no flood, no flooding, no floods, not flooded, no floodwater, flood has subsided, floodwaters have subsided,
floodwaters subsided, flood subsided, floodwaters receded, flood receded, subsided, receded,
walang baha, wala nang baha, wala ng baha, wala na ang baha, humupa na ang baha, bumaba na ang baha, humupa na,
humupa, walay baha, wala nay baha, wala na y baha, nihubas na ang baha, mihubas na ang baha, nihubas na,
mihubas na, nihubas, mihubas, nahubas
""")
# "Subsided" and the like don't mean "no flood" after a negation: "has not subsided", "wala pa nihubas".
ENDED = _phrases("subsided, receded, humupa, humupa na, nihubas, mihubas, nahubas, nihubas na, mihubas na")
NEGATIONS = {"not", "never", "yet", "hindi", "di", "dili", "wala", "hasnt", "havent", "hadnt", "didnt", "isnt",
             "wasnt"}
# Depth and impact phrases, on the same scale as the image rubric: ankle or mid-shin = minor, knee = moderate,
# thigh, waist, chest or higher = major, and the rubric's major impacts (people rescued or trapped, swept away,
# boats, water inside homes, roofs) = major. Intensity words alone ("grabe", "severe") give no level.
CAPTION_LEVELS = {
    "minor": _phrases("""
        ankle, ankles, ankle deep, ankle high, ankle level, bukung bukong, bukong bukong, bukungbukong, buolbuol,
        buol buol, lulod, shin, mid shin, half knee, half the knee, below the knee, below knee, kalahati ng tuhod,
        kalahating tuhod, tunga sa tuhod, ubos sa tuhod, gutter deep, shallow flood, shallow floodwater, shallow water
    """),
    "moderate": _phrases("""
        knee, knees, knee deep, knee high, knee level, tuhod, hanggang tuhod, abot tuhod, hangtod tuhod
    """),
    "major": _phrases("""
        waist, waist deep, waist high, waist level, baywang, bewang, beywang, hangtod hawak, abot hawak,
        abot sa hawak, hangtod sa hawak, thigh, thighs, thigh deep, hita, above the knee, above knee, lampas tuhod,
        labaw sa tuhod, ibabaw ng tuhod, chest, chest deep, chest high, dibdib, dughan, neck, neck deep, leeg, liog,
        lampas tao, lampas ulo, roof, roofs, rooftop, rooftops, bubong, second floor, 2nd floor, ikaduhang andana,
        ikalawang palapag, rescue, rescued, rescues, rescuing, rescuer, rescuers, gi rescue, na rescue, nag rescue,
        pa rescue, nagpa rescue, sinagip, nasagip, pagsagip, swept away, washed away, carried away, naanod, inanod,
        gianod, nanganod, boat, boats, rubber boat, bangka, balsa, raft, nalunod, nalumos, drowned, drowning, trapped,
        inside the house, inside houses, inside their homes, inside homes, pasok sa balay, sulod sa balay,
        pumasok sa bahay, loob ng bahay
    """),
}
# Used for TimeMatch only when the post has no datetime.
RELATIVE_TIME = _phrases("""
now, right now, just now, currently, today, tonight, this morning, this afternoon, this evening, earlier, yesterday,
last night, as of now, kanina, kaninang umaga, kaninang hapon, ngayon, ngayong gabi, ngayong umaga, ngayong hapon,
kagabi, kahapon, karon, karong buntag, karong udto, karong hapon, karong gabii, ganina, ganinang buntag, gahapon,
kagabii
""")
# "<number> <unit> deep" readings, in cm; never right after a wave word ("waves 2 meters").
DEPTH_UNITS = {"cm": 1, "centimeter": 1, "centimeters": 1, "inch": 2.54, "inches": 2.54, "ft": 30.48, "foot": 30.48,
               "feet": 30.48, "m": 100, "meter": 100, "meters": 100, "metre": 100, "metres": 100, "metro": 100,
               "metros": 100}
DEPTH_WORDS = {"deep", "depth", "lalim", "kalalim", "giladmon", "kahiladmon"}
WAVE_WORDS = {"wave", "waves", "alon", "balod", "swell", "swells"}
DEPTH_LEVELS = ((40, "minor"), (70, "moderate"))  # below 40 cm minor, below 70 cm moderate, else major


def tokens(text) -> list[str]:
    """Lower-case words and numbers without accents; punctuation and hyphens split words ("Knee-deep" -> knee, deep)."""
    text = unicodedata.normalize("NFKD", str(text if text is not None else "").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+", text)


def _phrase_index() -> dict[tuple[str, ...], tuple[str, str | None]]:
    index = {}
    groups = [("not_claim", None, NOT_A_CLAIM), ("no_flood", None, NO_FLOOD), ("claim", None, FLOOD_CLAIM),
              ("time", None, RELATIVE_TIME)] + [("level", level, words) for level, words in CAPTION_LEVELS.items()]
    for kind, value, phrases in groups:
        for phrase in phrases:
            key = tuple(tokens(phrase))
            if key in index and index[key] != (kind, value):
                raise ValueError(f"Caption phrase in two lists: {phrase!r}")
            index[key] = (kind, value)
    return index


PHRASES = _phrase_index()
LONGEST = max(map(len, PHRASES))
ENDED_KEYS = {tuple(tokens(phrase)) for phrase in ENDED}


def label(value) -> str | None:
    """A label written the same way: "Not assessable", "not-assessable", "NOT_ASSESSABLE" -> not_assessable."""
    text = re.sub(r"[\s\-_]+", "_", str(value if value is not None else "").strip().casefold()).strip("_")
    return None if text in MISSING else text


def as_bool(value) -> bool | None:
    """Flood presence as yes (True), no (False) or unknown (None)."""
    if isinstance(value, bool):
        return value
    text = label(value)
    return True if text in ("true", "yes", "1", "1.0") else False if text in ("false", "no", "0", "0.0") else None


def has_value(value) -> bool:
    return label(value) is not None


# ---- Caption -------------------------------------------------------------------------------------------------------

def scan(words: list[str]) -> list[tuple[int, int, str, str | None]]:
    """(start, end, kind, level) for each list phrase in the words, left to right, the longest phrase first."""
    hits, start = [], 0
    while start < len(words):
        for end in range(min(len(words), start + LONGEST), start, -1):
            found = PHRASES.get(tuple(words[start:end]))
            if found:
                hits.append((start, end, *found))
                start = end
                break
        else:
            start += 1
    return hits


def depth_readings(words: list[str]) -> list[tuple[str, str]]:
    """(caption words, level) for "<number> <unit> deep" or "<number> <unit> ang lalim", unless a wave word comes
    within four words before the number."""
    readings = []
    for i in range(len(words) - 2):
        if not re.fullmatch(r"\d+(?:\.\d+)?", words[i]) or words[i + 1] not in DEPTH_UNITS:
            continue
        if not DEPTH_WORDS & set(words[i + 2:i + 4]) or WAVE_WORDS & set(words[max(0, i - 4):i]):
            continue
        cm = float(words[i]) * DEPTH_UNITS[words[i + 1]]
        level = next((name for limit, name in DEPTH_LEVELS if cm < limit), "major")
        readings.append((" ".join(words[i:i + 3]), level))
    return readings


def read_caption(caption) -> dict:
    """S_txt, whether the caption claims flooding, and the caption words behind each."""
    words = tokens(caption)
    hits = scan(words)
    text = lambda start, end: " ".join(words[start:end])  # noqa: E731
    levels = [(text(s, e), value) for s, e, kind, value in hits if kind == "level"] + depth_readings(words)
    claims = [text(s, e) for s, e, kind, _ in hits if kind == "claim"]
    no_flood = [text(s, e) for s, e, kind, _ in hits if kind == "no_flood"
                and not (tuple(words[s:e]) in ENDED_KEYS and NEGATIONS & set(words[max(0, s - 3):s]))]
    if levels:
        s_txt = max((level for _, level in levels), key=LEVELS.get)
        behind = [phrase for phrase, level in levels if level == s_txt]
    elif no_flood and not claims:
        s_txt, behind = "no_flood", no_flood
    else:
        s_txt, behind = None, []
    return {"s_txt": s_txt, "s_txt_words": behind, "claim_words": claims,
            "claims_flood": bool(claims) or any(level != "no_flood" for _, level in levels),
            "time_words": [text(s, e) for s, e, kind, _ in hits if kind == "time"]}


# ---- Components ----------------------------------------------------------------------------------------------------

LOCATION_ENTRY = re.compile(r"^(?P<name>.*?)\s*\((?P<level>region|province|citymun|city/municipality|barangay)\)$",
                            re.IGNORECASE)


def name_key(name) -> str:
    return " ".join(tokens(name))


def places(location) -> list[tuple[str, str]]:
    """"Bangkal (barangay); DAVAO CITY (citymun)" -> [("bangkal", "barangay"), ("davao city", "citymun")]."""
    entries = []
    for part in str(location if location is not None else "").split(";"):
        match = LOCATION_ENTRY.match(part.strip())
        if match:
            level = match["level"].casefold()
            entries.append((name_key(match["name"]), "citymun" if level == "city/municipality" else level))
    return entries


def geo_match(location, davao_city_barangays: set[str]) -> float:
    """1.0 a Davao City barangay and no other city or municipality; 0.5 Davao City without one of its barangays,
    or a Davao City barangay alongside another city or municipality; 0.0 otherwise."""
    entries = places(location)
    cities = {name for name, level in entries if level == "citymun"}
    in_davao_city = any(level == "barangay" and name in davao_city_barangays for name, level in entries)
    if in_davao_city and not cities - {"davao city"}:
        return 1.0
    return 0.5 if in_davao_city or "davao city" in cities else 0.0


def time_match(datetime, caption: dict) -> float:
    """1.0 the post has a datetime; 0.5 none, but a relative time word in the caption; 0.0 neither."""
    return 1.0 if has_value(datetime) else 0.5 if caption["time_words"] else 0.0


def photo_evidence(photos: list[dict]) -> dict:
    """Validity_img and the counts behind it; the worst assessable visual severity."""
    assessable = [photo for photo in photos if photo["visual_severity"] in LEVELS]
    flooded = sum(photo["flood_presence"] is True for photo in assessable)
    return {"validity_img": flooded / len(assessable) if assessable else 0.0, "photos_total": len(photos),
            "photos_assessable": len(assessable), "photos_flood_yes": flooded,
            "worst_photo_severity": max((p["visual_severity"] for p in assessable), key=LEVELS.get, default=None)}


def agreement(s_txt: str | None, claims_flood: bool, s_img: str | None) -> float | None:
    if s_img is None:
        return None
    if s_txt is not None:
        return 1 - abs(LEVELS[s_txt] - LEVELS[s_img])
    if claims_flood:
        return 1.0 if s_img != "no_flood" else 0.0
    return None


def conflict_status(s_txt: str | None, claims_flood: bool, s_img: str | None) -> str:
    if s_img is None:
        return "unverified_text_only"
    if s_txt is None:
        if not claims_flood:
            return "image_only"
        return "photo_confirms" if s_img != "no_flood" else "not_supported_by_photo"
    if s_txt == s_img:
        return "consistent"
    if s_img == "no_flood":
        return "not_supported_by_photo"
    return "text_exaggerated" if LEVELS[s_txt] > LEVELS[s_img] else "visual_override"


def fused_confidence(values: dict, weights: dict) -> float | None:
    """sum(w_i * x_i) / sum(w_i) over the available components; None when no weighted component is available."""
    used = [(weights[name], value) for name, value in values.items() if value is not None]
    total = sum(weight for weight, _ in used)
    return sum(weight * value for weight, value in used) / total if total else None


def fuse_post(post: dict, davao_city_barangays: set[str], weights: dict) -> dict:
    """The fused record and its audit for one post: caption, datetime, location, post_visual_severity and photos
    (each with flood_presence and visual_severity)."""
    caption = read_caption(post["caption"])
    photos = photo_evidence(post["photos"])
    s_img = post["post_visual_severity"] if post["post_visual_severity"] in LEVELS else None
    values = {"geo_match": geo_match(post["location"], davao_city_barangays),
              "time_match": time_match(post["datetime"], caption), "validity_img": photos["validity_img"],
              "agreement": agreement(caption["s_txt"], caption["claims_flood"], s_img)}
    confidence = fused_confidence(values, weights)
    worst = photos["worst_photo_severity"]
    return {"post_id": post["post_id"], **values,
            "components_used": sum(value is not None for value in values.values()),
            "c_fused": confidence, "fused_confidence": None if confidence is None else round(confidence, 2),
            "fused_severity": s_img or caption["s_txt"] or "unknown",
            "conflict_status": conflict_status(caption["s_txt"], caption["claims_flood"], s_img),
            "s_txt": caption["s_txt"], "s_txt_words": "; ".join(caption["s_txt_words"]),
            "caption_claims_flood": caption["claims_flood"], "flood_claim_words": "; ".join(caption["claim_words"]),
            "relative_time_words": "; ".join(caption["time_words"]), "s_img": s_img,
            "post_visual_severity": post["post_visual_severity"], **{k: photos[k] for k in
            ("photos_total", "photos_assessable", "photos_flood_yes", "worst_photo_severity")},
            "post_severity_check": "ok" if post["post_visual_severity"] == (worst or "not_assessable") else "differs",
            "location": post["location"], "datetime_present": has_value(post["datetime"]),
            "photo_source": post["photo_source"]}


def fuse(posts: dict[str, dict], davao_city_barangays: set[str], weights=DEFAULT_WEIGHTS) -> pd.DataFrame:
    """The audit table, one row per post, in post order."""
    named = dict(zip(COMPONENTS, weights))
    return pd.DataFrame([fuse_post({**post, "post_id": post_id}, davao_city_barangays, named)
                         for post_id, post in posts.items()])


# ---- Inputs --------------------------------------------------------------------------------------------------------

def post_id_of(image) -> str:
    """"P001_2" -> P001, "fb_6dfeca24215cf9de_01.jpg" -> fb_6dfeca24215cf9de."""
    return re.sub(r"_\d+$", "", Path(str(image).strip()).stem)


def photo_number(image) -> int | None:
    match = re.search(r"_(\d+)$", Path(str(image).strip()).stem)
    return int(match[1]) if match else None


def load_sheet(path: Path) -> pd.DataFrame:
    """The sheet's photo rows with only SHEET_COLUMNS loaded, post-level cells filled down within each post, labels
    normalised, and post_id and photo_number taken from Image."""
    with pd.ExcelFile(path) as book:
        sheet = "Rating" if "Rating" in book.sheet_names else book.sheet_names[0]
        for header in range(5):  # the header row may sit under a title row
            frame = pd.read_excel(book, sheet_name=sheet, header=header, dtype=object,
                                  usecols=lambda column: str(column).strip() in SHEET_COLUMNS)
            frame.columns = [SHEET_COLUMNS[str(column).strip()] for column in frame.columns]
            if set(SHEET_COLUMNS.values()) <= set(frame.columns):
                break
        else:
            raise ValueError(f"{path}: no header row with the columns {', '.join(SHEET_COLUMNS)}")
    frame = frame[frame["image"].map(has_value)].copy()
    frame["post_id"] = frame["image"].map(post_id_of)
    frame["photo_number"] = frame["image"].map(photo_number)
    frame[POST_FIELDS] = frame.groupby("post_id", sort=False)[POST_FIELDS].ffill()
    frame["flood_presence"] = frame["flood_presence"].map(as_bool)
    for column in ("visual_severity", "post_visual_severity"):
        frame[column] = frame[column].map(label)
    return frame.reset_index(drop=True)


def posts_from_sheet(frame: pd.DataFrame) -> dict[str, dict]:
    posts = {}
    for post_id, rows in frame.groupby("post_id", sort=False):
        first = rows.iloc[0]
        posts[post_id] = {**{field: first[field] for field in POST_FIELDS}, "photo_source": "sheet",
                          "photos": [{"number": row.photo_number, "flood_presence": row.flood_presence,
                                      "visual_severity": row.visual_severity, "image_path": ""}
                                     for row in rows.itertuples()]}
    return posts


def load_posts_csv(path: Path) -> dict[str, dict]:
    """Posts from the pipeline's CSV with every photo; only flood presence and visual severities are read from the
    photo labels."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"post_id", "text_content", "datetime", "location", "image_classification"}
    if not required <= set(frame.columns):
        raise ValueError(f"{path}: expected the columns {', '.join(sorted(required))}")
    posts = {}
    for row in frame.itertuples(index=False):
        records = json.loads(row.image_classification or "[]")
        posts[row.post_id] = {
            "caption": row.text_content, "datetime": row.datetime, "location": row.location, "photo_source": "posts_csv",
            "post_visual_severity": label(records[0].get("post_visual_severity")) if records else None,
            "photos": [{"number": number, "flood_presence": as_bool(record.get("flood_presence")),
                        "visual_severity": label(record.get("visual_severity")),
                        "image_path": str(record.get("image_path", "")).replace("\\", "/")}
                       for number, record in enumerate(records, 1)]}
    return posts


def _same_location(a, b) -> bool:
    return places(a) == places(b)


def compare_with_sheet(posts: dict[str, dict], sheet_posts: dict[str, dict]) -> list[str]:
    """Every difference between the posts CSV and the sheet, for the sheet's posts and photos."""
    problems = []
    for post_id, sheet_post in sheet_posts.items():
        post = posts.get(post_id)
        if post is None:
            problems.append(f"{post_id}: in the sheet but not in the posts CSV")
            continue
        if " ".join(str(post["caption"]).split()) != " ".join(str(sheet_post["caption"]).split()):
            problems.append(f"{post_id}: caption differs")
        if str(post["datetime"]).strip() != str(sheet_post["datetime"] if has_value(sheet_post["datetime"]) else "").strip():
            problems.append(f"{post_id}: datetime differs")
        if not _same_location(post["location"], sheet_post["location"]):
            problems.append(f"{post_id}: location differs")
        if post["post_visual_severity"] != sheet_post["post_visual_severity"]:
            problems.append(f"{post_id}: post visual severity differs")
        photos = {photo["number"]: photo for photo in post["photos"]}
        for photo in sheet_post["photos"]:
            match = photos.get(photo["number"])
            if match is None or (match["flood_presence"], match["visual_severity"]) != (
                    photo["flood_presence"], photo["visual_severity"]):
                problems.append(f"{post_id}_{photo['number']}: photo labels differ")
    problems += [f"{post_id}: in the posts CSV but not in the sheet" for post_id in posts if post_id not in sheet_posts]
    return problems


def compare_with_labels(posts: dict[str, dict], label_dirs: list[Path]) -> tuple[int, list[str]]:
    """Photos checked against the Opus label log (*_evidence.jsonl), and the differences. Only image_path, flood
    presence and visual severity are read from each logged record."""
    logged = defaultdict(set)
    for folder in label_dirs:
        for file in sorted(Path(folder).glob("*_evidence.jsonl")):
            with file.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line).get("record") or {}
                    logged[str(record.get("image_path", "")).replace("\\", "/")].add(
                        (as_bool(record.get("flood_presence")), label(record.get("visual_severity"))))
    checked, problems = 0, []
    for post_id, post in posts.items():
        for photo in post["photos"]:
            seen = logged.get(photo["image_path"])
            if not seen:
                problems.append(f"{post_id}_{photo['number']}: not in the label log")
            elif (photo["flood_presence"], photo["visual_severity"]) not in seen:
                problems.append(f"{post_id}_{photo['number']}: labels differ from the label log")
            checked += bool(seen)
    return checked, problems


def davao_city_barangays(reference_dir: Path = REFERENCE_DIR) -> set[str]:
    """Name keys of the PSGC barangays of DAVAO CITY in refcitymun.csv and refbrgy.csv."""
    towns = pd.read_csv(Path(reference_dir) / "refcitymun.csv", dtype=str)
    codes = set(towns.loc[towns["citymunDesc"].str.casefold() == "davao city", "citymunCode"])
    barangays = pd.read_csv(Path(reference_dir) / "refbrgy.csv", dtype=str)
    return {name_key(name) for name in barangays.loc[barangays["citymunCode"].isin(codes), "brgyDesc"]}


# ---- Outputs -------------------------------------------------------------------------------------------------------

def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write through a temporary file in the same folder, so a failed run leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def merge_into_dataset(dataset: pd.DataFrame, audit: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The dataset with MERGED_COLUMNS after its own (older fusion columns are replaced), every row and value kept,
    and the post IDs the fusion has no record for."""
    if "post_id" not in dataset.columns:
        raise ValueError("--dataset needs a post_id column")
    fusion = audit[["post_id", *MERGED_COLUMNS]].round({name: 4 for name in COMPONENTS})
    fusion["fused_confidence"] = fusion["fused_confidence"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    kept = dataset.drop(columns=[column for column in MERGED_COLUMNS if column in dataset.columns])
    merged = kept.merge(fusion, on="post_id", how="left", validate="one_to_one")
    return merged, merged.loc[merged["fused_severity"].isna(), "post_id"].tolist()


def summary(audit: pd.DataFrame, checks: list[str]) -> str:
    lines = [f"Posts fused: {len(audit)}", "conflict_status:"]
    lines += [f"  {status}: {count}" for status, count in audit["conflict_status"].value_counts().items()]
    lines += ["fused_severity: " + ", ".join(f"{k} {v}" for k, v in audit["fused_severity"].value_counts().items()),
              f"Mean C_fused: {audit['c_fused'].mean():.3f}", "Components (missing for / most common value):"]
    for component in COMPONENTS:
        values = audit[component].dropna().round(4)
        common, count = Counter(values).most_common(1)[0] if len(values) else (None, 0)
        flag = "  <- nearly the same for every post" if len(values) and count / len(values) >= NEAR_CONSTANT else ""
        lines.append(f"  {component}: missing for {audit[component].isna().sum()} posts; "
                     f"{common} for {count} of {len(values)}{flag}")
    differs = audit.loc[audit["post_severity_check"] == "differs"]
    lines.append(f"Post visual severity differs from the worst assessable photo in {len(differs)} posts" +
                 (": " + ", ".join(f"{r.post_id} ({r.post_visual_severity} vs {r.worst_photo_severity})"
                                   for r in differs.itertuples()) if len(differs) else ""))
    return "\n".join(lines + checks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", type=Path, action="append", required=True,
                        help="Validation sheet (.xlsx); repeat for each rater's copy.")
    parser.add_argument("--posts", type=Path, help="The pipeline's posts CSV; preferred over the sheet when given.")
    parser.add_argument("--labels", type=Path, nargs="*", default=[], help="Folders with the Opus *_evidence.jsonl.")
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--weights", type=float, nargs=4, default=DEFAULT_WEIGHTS,
                        metavar=("GEO", "TIME", "VALIDITY", "AGREEMENT"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", type=Path,
                        help="Dataset CSV with post_id: also write <output-dir>/<name>_fused.csv with the fusion columns.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing fusion outputs.")
    args = parser.parse_args(argv)
    outputs = (args.output_dir / "fusion.csv", args.output_dir / "fusion_audit.csv")
    if args.dataset:
        outputs += (args.output_dir / f"{args.dataset.stem}_fused.csv",)
    try:
        if any(weight < 0 for weight in args.weights) or not sum(args.weights):
            raise ValueError("--weights must be non-negative and not all 0")
        if not args.overwrite and any(path.exists() for path in outputs):
            raise FileExistsError(f"{args.output_dir} already has fusion outputs; use --overwrite to replace them.")
        sheets = [load_sheet(path) for path in args.sheet]
        checks = []
        for path, other in zip(args.sheet[1:], sheets[1:]):
            if not other.equals(sheets[0]):
                raise ValueError(f"{path.name} differs from {args.sheet[0].name} in the columns the fusion reads")
            checks.append(f"{path.name}: same values as {args.sheet[0].name} in the columns the fusion reads")
        sheet_posts = posts_from_sheet(sheets[0])
        print(f"Sheet: {len(sheet_posts)} posts, {len(sheets[0])} photo rows")
        if args.posts:
            posts = load_posts_csv(args.posts)
            problems = compare_with_sheet(posts, sheet_posts)
            checks.append(f"Posts CSV vs sheet: {len(problems)} differences" +
                          ("".join(f"\n  {p}" for p in problems[:20]) if problems else ""))
        else:
            posts = sheet_posts
            checks.append("No posts CSV: photos come from the sheet, which lists only photos with floodwater, "
                          "so Validity_img can only be 1.0 or 0.0.")
        if args.labels:
            checked, problems = compare_with_labels(posts, args.labels)
            checks.append(f"Label log: {checked} photos checked, {len(problems)} differences" +
                          ("".join(f"\n  {p}" for p in problems[:20]) if problems else ""))
        barangays = davao_city_barangays(args.reference_dir)
        if not barangays:
            checks.append("No PSGC Davao City barangay list found: GeoMatch can be at most 0.5.")
        audit = fuse(posts, barangays, args.weights)
        fused = audit[["post_id", "fused_severity", "conflict_status", "fused_confidence"]].copy()
        fused["fused_confidence"] = fused["fused_confidence"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        merged = None
        if args.dataset:
            dataset = pd.read_csv(args.dataset, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            merged, unmatched = merge_into_dataset(dataset, audit)
            checks.append(f"Dataset: {len(merged)} rows, fusion columns added to {len(merged) - len(unmatched)}" +
                          (f"; no fusion record for {', '.join(unmatched)}" if unmatched else ""))
        write_csv(fused, outputs[0])
        write_csv(audit.round({name: 4 for name in COMPONENTS + ("c_fused",)}), outputs[1])
        if merged is not None:
            write_csv(merged, outputs[2])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    print(summary(audit, checks))
    print("\n".join(f"Wrote {path}" for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
