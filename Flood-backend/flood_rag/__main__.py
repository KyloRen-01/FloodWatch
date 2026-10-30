"""Flood RAG pilot.

  python -m flood_rag ingest [--data PATH]
  python -m flood_rag ask "May baha ba sa Matina?" [--mode rag|baseline] [--modality text|image|multimodal]
  python -m flood_rag run questions.csv [--modalities text image multimodal] [--no-baseline | --no-rag]

The baseline (No RAG) gets the question alone, so it runs once per question, not per modality; with --every-post it gets
every post in each modality's view, with no search. ask and run take --models PROVIDER[:MODEL] ... to compare several
LLMs (default: LLM_PROVIDER in .env), and --must-answer CONDITION ... to choose which conditions must always answer
instead of saying they don't know (default: all four; --must-answer alone: none).
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import ROOT, Settings, load_settings
from .llm import Chat, chat_client
from .posts import MODALITIES, load_posts
from .prompts import MUST_ANSWER, QUESTION
from .rag import MODES, Answer, answer, condition, conditions
from .sheet import write_rating_sheet
from .store import open_index

RESULT_COLUMNS = ["id", "question", "model", "mode", "modality", "must_answer", "top_k", "retrieved", "answer",
                  "seconds", "reference_answer", "prompt"]


def ingest(args: argparse.Namespace, settings: Settings) -> None:
    posts = load_posts(args.data or settings.data_path)
    open_index(settings).build(posts)
    photos = sum(len(post.photos) for post in posts)
    print(f"Indexed {len(posts)} posts ({photos} photos) in '{settings.collection}' at "
          f"{settings.qdrant_url or settings.qdrant_path}")


def ask(args: argparse.Namespace, settings: Settings) -> None:
    rag = args.mode == "rag"
    index = open_index(settings) if rag else None
    posts = load_posts(settings.data_path) if args.every_post and not rag else None
    for llm, chat in llms(args.models, settings):
        result = answer(args.question, args.mode, args.modality, chat=chat, index=index, top_k=settings.top_k,
                        posts=posts, must_answer=forced(args, args.mode, args.modality))
        show(result, llm, show_prompt=args.show_prompt)


def run(args: argparse.Namespace, settings: Settings) -> None:
    questions = read_questions(args.questions)
    grid = conditions(args.modalities, baseline=not args.no_baseline, rag=not args.no_rag,
                      every_post=args.every_post)
    models = llms(args.models, settings)
    index = open_index(settings) if any(mode == "rag" for mode, _ in grid) else None
    every_post = args.every_post and any(mode == "baseline" for mode, _ in grid)
    posts = load_posts(settings.data_path) if every_post else None
    out = args.out or ROOT / "results" / f"run_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rated = []  # (llm, mode, modality, question id, answer) for the rating workbook
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, RESULT_COLUMNS)
        writer.writeheader()
        for question in questions:
            for llm, chat in models:
                for mode, modality in grid:
                    rag = mode == "rag"
                    result = answer(question["question"], mode, modality, chat=chat, index=index,
                                    top_k=settings.top_k, posts=None if rag else posts,
                                    must_answer=forced(args, mode, modality))
                    show(result, f"{question['id']} | {llm}")
                    shown = f"all {len(posts)} posts ({modality} view)" if posts and not rag else ""
                    writer.writerow({
                        "id": question["id"], "question": result.question, "model": llm, "mode": mode,
                        "modality": modality, "must_answer": "yes" if result.must_answer else "no",
                        "top_k": settings.top_k if rag else "",
                        "retrieved": ("; ".join(f"{post.id}:{score:.3f}" for post, score in result.hits) if rag
                                      else shown or "none (question only)"),
                        "answer": result.text, "seconds": round(result.seconds, 2),
                        "reference_answer": question.get("reference_answer", ""),
                        # every post is the same each time and too long for a spreadsheet cell
                        "prompt": "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in result.prompt[:-1])
                                  + "\n\n[user]\n" + (f"Flood posts: {shown}{QUESTION}{result.question}" if shown
                                                         else result.prompt[-1]["content"]),
                    })
                    stream.flush()  # finished answers are kept if the run stops early
                    rated.append((llm, mode, modality, question["id"], result.text))
    sheet = out.with_name(f"{out.stem}_rating.xlsx")
    write_rating_sheet(sheet, questions, rated)
    print(f"\n{len(questions) * len(models) * len(grid)} answers saved to {out}\nRating sheet: {sheet}")
    for llm, chat in models:
        if usage := getattr(chat, "usage", None):
            print(f"{llm} tokens: " + ", ".join(f"{field} {count:,}" for field, count in usage.items()))


def forced(args: argparse.Namespace, mode: str, modality: str) -> bool | None:
    """Whether --must-answer forces this condition to answer; None without the flag, to follow prompts.MUST_ANSWER."""
    return None if args.must_answer is None else condition(mode, modality) in args.must_answer


def llms(specs: list[str] | None, settings: Settings) -> list[tuple[str, Chat]]:
    """A chat client per requested LLM, all created up front so a missing API key stops the run before it starts."""
    variants = [settings.with_llm(spec) for spec in specs] if specs else [settings]
    return [(variant.llm, chat_client(variant)) for variant in variants]


def show(result: Answer, label: str, show_prompt: bool = False) -> None:
    rule = "must answer" if result.must_answer else "may say it does not know"
    print(f"\n== {label} | {result.mode} | {result.modality} | {rule} | {result.seconds:.1f} s")
    for post, score in result.hits:
        print(f"   [{post.id}] {score:.2f}  {post.source} | {post.datetime} | {post.location} | {post.severity}")
    if show_prompt:
        for message in result.prompt:
            print(f"--- {message['role']} ---\n{message['content']}")
    print(result.text)


def read_questions(path: Path) -> list[dict]:
    """A CSV with a 'question' column, and optionally 'id' and 'reference_answer'."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "question" not in rows[0]:
        raise SystemExit(f"{path} needs a 'question' column.")
    return [{**row, "id": row.get("id") or f"Q{number:02d}"} for number, row in enumerate(rows, 1)]


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(errors="replace")  # answers may hold characters the console cannot show
    parser = argparse.ArgumentParser(prog="python -m flood_rag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = commands.add_parser("ingest", help="embed the posts and rebuild the Qdrant collection")
    ingest_cmd.add_argument("--data", type=Path, help="a CSV file or a folder of CSVs (default: DATA_PATH)")
    ingest_cmd.set_defaults(handler=ingest)

    ask_cmd = commands.add_parser("ask", help="answer one question")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--mode", choices=MODES, default="rag")
    ask_cmd.add_argument("--modality", choices=MODALITIES, default="multimodal")
    ask_cmd.add_argument("--show-prompt", action="store_true", help="also print what the LLM receives")
    ask_cmd.set_defaults(handler=ask)

    run_cmd = commands.add_parser("run", help="answer every question in a CSV under each condition")
    run_cmd.add_argument("questions", type=Path)
    run_cmd.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    run_cmd.add_argument("--no-baseline", action="store_true", help="skip the baseline (No RAG)")
    run_cmd.add_argument("--no-rag", action="store_true", help="run only the baseline")
    run_cmd.add_argument("--out", type=Path, help="results CSV (default: results/run_<time>.csv)")
    run_cmd.set_defaults(handler=run)

    for command in (ask_cmd, run_cmd):
        command.add_argument("--models", nargs="+", metavar="PROVIDER[:MODEL]",
                             help="LLMs to compare, e.g. groq gemini:gemini-2.5-flash (default: LLM_PROVIDER)")
        command.add_argument("--top-k", type=int, help="posts to retrieve (default: TOP_K, 5)")
        command.add_argument("--every-post", action="store_true",
                             help="the baseline gets every post in each modality's view, with no search, instead of "
                                  "the question alone")
        command.add_argument("--must-answer", nargs="*", choices=("baseline", *MODALITIES), metavar="CONDITION",
                             help="conditions that must always answer instead of saying they don't know: baseline, "
                                  f"text, image, multimodal (default: {' '.join(MUST_ANSWER)}; the flag alone: none)")

    args = parser.parse_args(argv)
    settings = load_settings()
    if getattr(args, "top_k", None):
        settings = replace(settings, top_k=args.top_k)
    args.handler(args, settings)


if __name__ == "__main__":
    main()
