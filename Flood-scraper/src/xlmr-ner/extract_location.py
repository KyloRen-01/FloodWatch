#!/usr/bin/env python3
"""XLM-RoBERTa location extraction and normalization using data/reference CSVs.

The reference tables cover Davao Region only. As in the senior project's
extract_location.py (drop_empty=True), posts without a matched location are
dropped from the stage output; their evidence is kept in
_metadata/<output>_dropped.csv. Reference files are not verified event places.
A Davao name that also names a place elsewhere (SHARED_NAMES, e.g. Barangay
Pampanga or Barangay Luzon) counts only when the post shows it is about Davao.

Since 2026-10-27 the stage also applies the caption rules (missed_places): the
model finds a barangay only when it tags it as a place, and the reference helper
scans for region, province and city/municipality names only, so the caption is
also scanned for every province, city/municipality and barangay name, and the
ones the post shows it means are added (location_source "caption_rules"). Names
the rules hold back stay in location_candidates with the reason.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import ner_utils as u

COLUMNS = ["location_entities", "location_mentions_raw", "location_raw", "location_candidates", "location",
           "location_source", "location_status", "location_review_required"]
TABLES = [("refregion.csv", "regDesc", "region", "regCode"),
          ("refprovince.csv", "provDesc", "province", "provCode"),
          ("refcitymun.csv", "citymunDesc", "citymun", "citymunCode"),
          ("refbrgy.csv", "brgyDesc", "barangay", "brgyCode")]
# Common names that the tables spell differently. Plain "Davao" or "Dabaw" can
# mean the city, a province, or the region, so it maps to the region, which
# contains all of them.
ALIASES = {"gensan": "general santos", "metro manila": "national capital region", "maynila": "city of manila",
           "davao region": "region xi", "ncr": "national capital region", "davao": "region xi", "dabaw": "region xi",
           "compostela valley": "davao de oro", "samal": "island garden city of samal",
           "igacos": "island garden city of samal"}
# Davao place names that also name a region, province, city or municipality elsewhere in the
# Philippines (the nationwide PSGC tables in ../disaster-scraper/data/lookup), or Luzon. A post
# naming only these is not evidence of a Davao place; see extract_row. The ALIASES above are
# deliberate Davao readings ("Samal" is the island city, not Samal, Bataan) and are left out.
SHARED_NAMES = frozenset(name.strip() for name in """
aguinaldo, alegria, aurora, bacungan, bagumbayan, bato, bayabas, baybay, binondo, binuangan, bobon, bongabong,
bonifacio, buenavista, bulacan, bunawan, camalig, caraga, carmen, cawayan, compostela, concepcion, consolacion,
dagohoy, danao, el salvador, esperanza, hagonoy, iba, imelda, jovellar, kapatagan, katipunan, kauswagan,
la libertad, la paz, la union, lantawan, libertad, luna, luzon, mabini, mabuhay, magsaysay, mahayag, mainit,
malinao, mercedes, naga, pampanga, pasig, prosperidad, quezon, quiapo, rizal, roxas, sabangan, san agustin,
san antonio, san francisco, san guillermo, san isidro, san jose, san juan, san luis, san miguel, san nicolas,
san pedro, san rafael, san remigio, san roque, san vicente, santa cruz, santa fe, santa maria, santiago,
santo niño, santo tomas, sarangani, sibulan, siocon, talisay, teresa, tigbao, tubod
""".split(",") if name.strip())
DAVAO_WORD = re.compile(r"davao|dabaw", re.IGNORECASE)
BARANGAY_BEFORE = re.compile(r"\b(?:brgy|barangay)\.?\s*$", re.IGNORECASE)

# Caption rules (missed_places). Abbreviations are written out the same way in captions and reference names.
ABBREVIATIONS = {"sta": "santa", "sto": "santo", "gov": "governor", "gen": "general", "kap": "kapitan",
                 "brgy": "barangay", "bgy": "barangay"}
# A word after a name, or after a run of names, that makes them a road name: "roxas avenue",
# "cabantian indangan road", "asuncion kapalong national highway".
ROAD_WORDS = frozenset("""
avenue avenues ave street streets st road roads rd boulevard blvd highway highways drive extension ext bridge bridges
flyover overpass underpass
""".split())
# A word right after a name that makes it a feature's name: "tugbok district", "lipadas river", "magsaysay park".
FEATURE_WORDS = frozenset("district districts river rivers creek creeks dike park plaza".split())
# After a barangay name, also a building, housing area or town: "gov vicente duterte national high school",
# "quezon city". After a town name these still point to the town ("davao city national high school").
BUILDING_OR_TOWN = frozenset("""
national high elementary school college university hospital church chapel parish gym gymnasium mall market
terminal hotel subdivision subd village homes heights estates compound city province
""".split())
NOT_A_PLACE_BEFORE = frozenset({"sitio", "purok"})  # names below barangay level
CONNECTORS = frozenset({"and", "ug", "at"})  # "sasa and panacan": places in a list are next to each other
# Davao City's districts share their names with a barangay. A bare "toril" or "in buhangin davao city" means the
# district, so the barangay needs "barangay" before it or "proper" after it ("talomo proper").
DAVAO_CITY_DISTRICTS = frozenset("agdao baguio buhangin bunawan calinan marilog paquibato poblacion talomo toril "
                                 "tugbok".split())
# Part of the location recipe, so editing any rule makes earlier outputs stale.
CAPTION_RULES = dict(version=1, abbreviations=ABBREVIATIONS, road_words=sorted(ROAD_WORDS),
                     feature_words=sorted(FEATURE_WORDS), building_or_town=sorted(BUILDING_OR_TOWN),
                     not_a_place_before=sorted(NOT_A_PLACE_BEFORE), connectors=sorted(CONNECTORS),
                     davao_city_districts=sorted(DAVAO_CITY_DISTRICTS))


def key(text):
    return " ".join(re.findall(r"\w+", u.normalized(text)))


def padded(value, width):
    return value.zfill(width) if value.isdigit() else value


def words(text) -> list[str]:
    """Lower-case words without accents or punctuation, abbreviations written out: "Sto. Niño" -> santo, nino."""
    plain = unicodedata.normalize("NFKD", u.normalized(text))
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return [ABBREVIATIONS.get(word, word) for word in re.findall(r"\w+", plain)]


SHARED_WORDS = {tuple(words(name)) for name in SHARED_NAMES}


def entry(record) -> str:
    """A place as the location column writes it: "Ma-a (barangay)", "DAVAO CITY (citymun)"."""
    return f"{record['matched_name']} ({record['level']})"


def name_variants(name) -> set[tuple[str, ...]]:
    """Ways a caption writes a reference name: without its notes in parentheses ("Talomo (Pob.)"), "Sr." or hyphens
    ("Ma-a" as "ma a" or "maa")."""
    core = re.sub(r"\([^)]*\)", " ", name)
    variants = set()
    for form in (core, core.replace("-", "")):
        tokens = words(form)
        while tokens and tokens[-1] in ("sr", "jr"):
            tokens.pop()
        if tokens:
            variants.add(tuple(tokens))
    return variants


def other_names(name) -> set[tuple[str, ...]]:
    """A barangay's other name in parentheses: "Alejandra Navarro (Lasang)" -> lasang, but not "(Pob.)"."""
    return {tuple(words(note)) for note in re.findall(r"\(([^)]*)\)", name)
            if words(note) and words(note) not in (["pob"], ["poblacion"])}


class Gazetteer:
    def __init__(self, lookup_dir=u.LOOKUP):
        self.index = defaultdict(list)
        self.hashes, helpers = {}, set()
        for filename, name_column, level, code_column in TABLES:
            path = Path(lookup_dir) / filename
            if not path.exists():
                if level != "barangay":
                    raise ValueError(f"Required location reference not found: {path}")
                self.hashes[filename] = "missing_optional"
                continue
            self.hashes[filename] = u.digest(path.read_bytes())
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or not {name_column, code_column}.issubset(reader.fieldnames):
                    raise ValueError(f"Invalid geographic reference schema: {path}")
                for row in reader:
                    record = dict(matched_name=row[name_column], level=level,
                        code=padded(row.get("psgcCode", row[code_column]), 9),
                        region_code=padded(row.get("regCode", ""), 2),
                        province_code=padded(row.get("provCode", ""), 4),
                        citymun_code=padded(row.get("citymunCode", ""), 6))
                    core = key(re.sub(r"\([^)]*\)", "", row[name_column]))
                    aliases = {key(row[name_column]), core}
                    if core.startswith("city of "):
                        aliases.update({core[8:], core[8:] + " city"})
                    if level == "region":
                        parens = re.search(r"\(([^)]+)\)", row[name_column])
                        if parens:
                            aliases.add(key(parens[1]))
                        romans = {"i": "1", "ii": "2", "iii": "3", "iv a": "4a", "iv b": "4b", "v": "5",
                                  "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10", "xi": "11", "xii": "12", "xiii": "13"}
                        if core.startswith("region ") and core[7:] in romans:
                            aliases.add("region " + romans[core[7:]])
                    for alias in aliases - {""}:
                        if not any(r["code"] == record["code"] and r["level"] == level for r in self.index[alias]):
                            self.index[alias].append(record)
                        if level != "barangay" and len(alias) > 3:
                            helpers.add(alias)
        for alias, official in ALIASES.items():
            if official in self.index:
                self.index[alias] = self.index[official][:]
                if len(alias) > 3:
                    helpers.add(alias)
        self.helper = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n).replace(r"\ ", r"[\s-]+")
                               for n in sorted(helpers, key=lambda n: (-len(n), n))) + r")(?!\w)", re.I)
        self._index_words()

    def _index_words(self):
        """Every place by the word sequences a caption can name it with, for the caption rules."""
        self.words_index, self.by_entry, records = defaultdict(list), defaultdict(list), {}
        for alias, matches in self.index.items():
            for record in matches:
                records[record["level"], record["code"]] = record
                self._add_words(tuple(words(alias)), record)
        for record in records.values():
            self.by_entry[entry(record)].append(record)
            for variant in name_variants(record["matched_name"]):
                self._add_words(variant, record)
        main_names = set(self.words_index)
        for record in records.values():
            if record["level"] == "barangay":
                for variant in other_names(record["matched_name"]):
                    self._add_words(variant, record)
        # Names that are only a barangay's other name, such as Lasang, which also names the Lasang River.
        self.second_names = set(self.words_index) - main_names
        self.towns = {r["citymun_code"]: r["matched_name"] for r in records.values() if r["level"] == "citymun"}
        self.longest = max(map(len, self.words_index), default=1)

    def _add_words(self, name, record):
        if name and all((r["level"], r["code"]) != (record["level"], record["code"]) for r in self.words_index[name]):
            self.words_index[name].append(record)

    def names_in(self, tokens):
        """(start, end, records) for each place name in the words, left to right, the longest name first."""
        start = 0
        while start < len(tokens):
            for end in range(min(len(tokens), start + self.longest), start, -1):
                if tuple(tokens[start:end]) in self.words_index:
                    yield start, end, self.words_index[tuple(tokens[start:end])]
                    start = end
                    break
            else:
                start += 1

    def candidates(self, text):
        name = key(text)
        barangay = re.match(r"^(?:brgy|barangay)\s+(.+)$", name)
        if barangay:
            return [r for r in self.index.get(barangay[1], []) if r["level"] == "barangay"]
        records = self.index.get(name, [])
        # Municipal names can also name many barangays; do not let those shadow
        # an unqualified higher-level mention. Same-level duplicates stay ambiguous.
        return [r for r in records if r["level"] != "barangay"] or records

    def mentions(self, text, entities):
        result = [{"text": e["text"], "start": e["start"], "end": e["end"], "source": "model"} for e in entities]
        for match in self.helper.finditer(text):
            if not any(match.start() < e["end"] and e["start"] < match.end() for e in result):
                result.append(dict(text=match[0], start=match.start(), end=match.end(), source="reference_rules"))
        return sorted(result, key=lambda m: m["start"])


def shared_name(mention, text):
    """A Davao name that also names a place elsewhere, unless written as "Brgy./Barangay <name>"."""
    return key(mention["text"]) in SHARED_NAMES and not BARANGAY_BEFORE.search(text[:mention["start"]])


def missed_places(text, location, references):
    """The places the caption names that the location doesn't list yet, as (record, caption words) in caption order,
    and the names held back, as (caption words, reason). Provinces, cities/municipalities and barangays only; the
    region stays as found. A name is added only when the caption shows it means that place:
    - A barangay must lie in a city or municipality the post names, in the caption or the location. When the post
      names none, it is added only if the post mentions Davao and no other town in the region has a barangay of that
      name.
    - A one-word barangay name, or one in SHARED_NAMES, needs "barangay"/"brgy" before it or another town or barangay
      name next to it ("dumoy davao city", "sasa and panacan", "talomo proper"): many are everyday words ("ang ilang
      residente", "malabog nga tubig").
    - A Davao City district name ("toril", "in buhangin davao city") counts as the barangay of that name only with
      "barangay" before it or "proper" after it.
    - A name in a road, feature, building or housing-area name ("roxas avenue", "cabantian indangan road", "tugbok
      district", "gov vicente duterte national high school") or after "sitio"/"purok" is not added. A barangay named
      after a river ("Talomo River"), or written only by its other name in parentheses ("Lasang", also a river),
      needs "barangay" before it.
    - A province or city/municipality name in SHARED_NAMES needs the post to mention Davao and another place name next
      to it ("sta cruz davao del sur", not "magsaysay ponce roxas ext")."""
    tokens = words(text)
    listed = [part.strip() for part in location.split(";") if part.strip()]
    found = list(references.names_in(tokens))
    # Where each town or barangay name starts and ends. A bare region name ("davao") doesn't count as a neighbor.
    spans = {start: end for start, end, records in found if any(r["level"] != "region" for r in records)}
    ends = set(spans.values())
    davao = any(token.startswith(("davao", "dabaw")) for token in tokens)
    # Like extract_row: a shared name counts when the post mentions Davao or names a Davao place that isn't shared.
    davao_context = davao or any(len(records) == 1 and tuple(tokens[start:end]) not in SHARED_WORDS
                                 for start, end, records in found)
    towns = {r["citymun_code"] for name in listed for r in references.by_entry.get(name, []) if r["level"] == "citymun"}

    def word_after(end):
        """The first word after a run of place names, past "national": "cabantian indangan [road]"."""
        while end in spans:
            end = spans[end]
        if end < len(tokens) and tokens[end] == "national":
            end += 1
        return end, tokens[end] if end < len(tokens) else ""

    def next_to_place(start, end):
        """Another town or barangay name right before or after it, or with "and"/"ug"/"at" between; or "proper"."""
        after = end + (end < len(tokens) and tokens[end] in CONNECTORS)
        before = start - (start > 0 and tokens[start - 1] in CONNECTORS)
        return after in spans or before in ends or (end < len(tokens) and tokens[end] == "proper")

    added, held, barangays, town_names = [], [], [], []
    for start, end, records in found:
        before = tokens[start - 1] if start else ""
        after = tokens[end] if end < len(tokens) else ""
        records = ([r for r in records if r["level"] == "barangay"] if before == "barangay"
                   else [r for r in records if r["level"] != "barangay"] or records)
        if not records or records[0]["level"] == "region" or any(entry(r) in listed for r in records):
            continue
        name = " ".join(tokens[start:end])
        stop, road = word_after(end)
        if road in ROAD_WORDS:
            held.append((name, f"part of a road name: '{' '.join(tokens[start:stop + 1])}'"))
        elif after in FEATURE_WORDS:
            held.append((name, f"part of a name: '{name} {after}'"))
        elif records[0]["level"] == "barangay":
            barangays.append((start, end, name, before, after, records))
        elif len(records) > 1:
            held.append((name, "names more than one place"))
        elif tuple(name.split()) in SHARED_WORDS and not (davao_context and next_to_place(start, end)):
            held.append((name, "also a place outside Davao; needs another place name next to it"))
        else:
            town_names.append((start, name, records[0]))
    towns |= {record["citymun_code"] for _, _, record in town_names if record["level"] == "citymun"}
    for start, name, record in town_names:
        # "carmen" is a municipality and also a barangay of Davao City; a post about Davao City may mean either.
        also = [r for r in references.words_index[tuple(name.split())] if r["level"] == "barangay"
                and r["citymun_code"] in towns - {record["citymun_code"]}]
        if also:
            held.append((name, f"also a barangay of {references.towns[also[0]['citymun_code']]}"))
        else:
            added.append((start, record, name))
    for start, end, name, before, after, records in barangays:
        prefixed = before == "barangay"
        if before in NOT_A_PLACE_BEFORE:
            reason = f"sitio or purok name: '{before} {name}'"
        elif after in BUILDING_OR_TOWN:
            reason = f"part of a name: '{name} {after}'"
        elif tuple(name.split()) in references.second_names and not prefixed:
            reason = "only the barangay's other name in parentheses; needs 'barangay' before it"
        elif tokens[end - 1] == "river" and not prefixed:
            reason = "a river name; needs 'barangay' before it"
        elif (end - start == 1 or tuple(name.split()) in SHARED_WORDS) and not prefixed and not next_to_place(start, end):
            reason = "one-word or shared name with no 'barangay' before it or place name next to it"
        else:
            in_towns = [r for r in records if r["citymun_code"] in towns]
            if len(in_towns) == 1 or (not towns and davao and len({r["citymun_code"] for r in records}) == 1):
                record = (in_towns or records)[0]
                if (name in DAVAO_CITY_DISTRICTS and references.towns.get(record["citymun_code"]) == "DAVAO CITY"
                        and not prefixed and after != "proper"):
                    reason = "also a Davao City district; needs 'barangay' before it or 'proper' after it"
                else:
                    added.append((start, record, name))
                    continue
            else:
                reason = ("a barangay of more than one town the post names" if in_towns else
                          f"in {', '.join(sorted({references.towns.get(r['citymun_code'], '?') for r in records}))}, "
                          "which the post doesn't name")
        held.append((name, reason))
    seen, result = set(listed), []
    for _, record, name in sorted(added, key=lambda item: item[0]):
        if entry(record) not in seen:
            seen.add(entry(record))
            result.append((record, name))
    # A name held back in one place but added from another ("buhangin look ... buhangin davao city") isn't listed.
    return result, [(name, reason) for name, reason in held if name not in {text for _, text in result}]


def extract_row(row, model, references):
    text = row["ner_input_text"]
    entities = [e for e in (model(text) if text.strip() else []) if e["label"] in {"LOC", "GPE"}]
    mentions = references.mentions(text, entities)
    preliminary = [(m, references.candidates(m["text"])) for m in mentions]
    # A shared name counts only when the post shows it is about Davao: it names another Davao
    # place (the word Davao included), or its author's name says Davao. Otherwise it is held.
    context = bool(DAVAO_WORD.search(row.get("user") or "")) or any(
        len(matches) == 1 and not shared_name(mention, text) for mention, matches in preliminary)
    held = {index for index, (mention, matches) in enumerate(preliminary)
            if matches and not context and shared_name(mention, text)}
    unique = [matches[0] for index, (_, matches) in enumerate(preliminary) if len(matches) == 1 and index not in held]
    provinces = {r["province_code"] for r in unique if r["province_code"]}
    cities = {r["citymun_code"] for r in unique if r["citymun_code"]}
    resolved, candidates, seen = [], [], set()
    ambiguous = unmatched = 0
    for index, (mention, matches) in enumerate(preliminary):
        if index in held:
            candidates.append({**mention, "status": "needs_davao_context", "candidates": matches})
            continue
        choices = matches
        if len(choices) > 1 and len(cities) == 1 and all(r["level"] == "barangay" for r in choices):
            choices = [r for r in choices if r["citymun_code"] in cities]
        elif len(choices) > 1 and len(provinces) == 1:
            choices = [r for r in choices if r["province_code"] in provinces]
        candidates.append({**mention, "status": "matched" if len(choices) == 1 else "ambiguous" if choices else "unmatched",
                           "candidates": choices or matches})
        if len(choices) != 1:
            ambiguous += bool(choices)
            unmatched += not bool(choices)
            continue
        record = choices[0]
        identity = (record["level"], record["code"])
        if identity not in seen:
            seen.add(identity)
            resolved.append({**record, "entity": mention["text"], "source": mention["source"],
                             "start": mention["start"], "end": mention["end"]})
    # The caption rules add the places the model and the reference helper missed, mostly barangays.
    added, held_names = missed_places(text, "; ".join(entry(r) for r in resolved), references)
    resolved += [{**record, "entity": name, "source": "caption_rules", "start": None, "end": None}
                 for record, name in added]
    candidates += [{"text": name, "source": "caption_rules", "status": "held", "reason": reason}
                   for name, reason in held_names]
    status = ("no_text" if not text.strip() else "partial" if resolved and (ambiguous or unmatched) else "matched" if resolved
              else "needs_davao_context" if held else "ambiguous" if ambiguous
              else "unmatched_entities" if mentions else "not_found")
    sources = {m["source"] for m in mentions} | ({"caption_rules"} if added else set())
    source = "+".join(sorted(sources)) or "none"
    return dict(zip(COLUMNS, [u.dumps(entities), u.dumps(mentions), u.dumps(resolved), u.dumps(candidates),
        "; ".join(entry(r) for r in resolved), source, status,
        str(status != "matched" or "model" not in sources).lower()]))


def process_files(*, input_dir=u.INPUT, output_dir=u.OUTPUT, lookup_dir=u.LOOKUP, revision="main", device="cpu",
                  offline=False, overwrite=False, files=None, recognizer=None):
    references = Gazetteer(lookup_dir)
    model = recognizer if recognizer is not None else u.Recognizer(u.LOC_MODEL, {"LOC", "GPE"}, revision=revision, device=device, offline=offline)
    settings = dict(model=u.LOC_MODEL, revision=revision, lookup_dir=str(Path(lookup_dir).resolve()),
                    lookup_hashes=references.hashes, aliases=ALIASES, shared_names=sorted(SHARED_NAMES),
                    caption_rules=CAPTION_RULES, recognizer="test" if recognizer is not None else "xlmr")
    return u.process("locations", COLUMNS, lambda row: extract_row(row, model, references), model, settings,
                     input_dir=input_dir, output_dir=output_dir, overwrite=overwrite, files=files,
                     keep=lambda row: bool(row["location"].strip()))


def main(args):
    if args.download_only:
        u.Recognizer(u.LOC_MODEL, {"LOC"}, revision=args.location_revision,
                     device=args.device, offline=args.local_files_only).load()
        return
    for source in u.discover(args.input_dir) if args.next else [None]:
        result = process_files(input_dir=args.input_dir, output_dir=args.output_dir, lookup_dir=args.lookup_dir,
            revision=args.location_revision, device=args.device, offline=args.local_files_only, overwrite=args.overwrite,
            files=[source] if source else None)
        if result:
            break


if __name__ == "__main__":
    raise SystemExit(u.cli(main, __doc__))
