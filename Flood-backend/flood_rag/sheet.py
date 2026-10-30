"""The rating workbook written after every run: one tab per condition, one row per question, with blank 1/0 columns
for the raters."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

COLUMNS = [("Question", 45), ("Reference PostID", 26), ("LLM Response", 90),
           ("Accuracy (1 = correct, 0 = wrong)", 18), ("Hallucination (1 = none, 0 = hallucinated)", 20)]
HEADER = PatternFill("solid", fgColor="D9D9D9")
RATING = PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")


def tab_name(llm: str, mode: str, modality: str, several_models: bool) -> str:
    """"No RAG text", "RAG multimodal", ...; a question-only baseline (no modality) is "Baseline (No RAG)"."""
    if mode == "baseline":
        name = "Baseline (No RAG)" if modality == "-" else f"No RAG {modality}"
    else:
        name = f"RAG {modality}"
    return (f"{name} {llm.split(':')[-1]}" if several_models else name)[:31]  # Excel's limit for tab names


def write_rating_sheet(path: Path, questions: list[dict], answers: list[tuple[str, str, str, str, str]]) -> None:
    """answers: (llm, mode, modality, question id, answer text), in run order."""
    book = Workbook()
    several = len({llm for llm, *_ in answers}) > 1
    tabs: dict[str, object] = {}
    for llm, mode, modality, question_id, text in answers:
        name = tab_name(llm, mode, modality, several)
        if name not in tabs:
            sheet = book.create_sheet(name)
            for column, (header, width) in enumerate(COLUMNS, 1):
                cell = sheet.cell(1, column, header)
                cell.font, cell.fill, cell.alignment = Font(bold=True), HEADER, WRAP
                sheet.column_dimensions[cell.column_letter].width = width
            rating = DataValidation(type="list", formula1='"1,0"', allow_blank=True)
            rating.add("D2:E1000")
            sheet.add_data_validation(rating)
            sheet.freeze_panes = "A2"
            tabs[name] = sheet
        sheet = tabs[name]
        question = next((q for q in questions if q["id"] == question_id), {})
        expected = question.get("expected_posts", "")
        row = sheet.max_row + 1
        for column, value in enumerate([question.get("question", question_id), expected or "(none)",
                                        text, None, None], 1):
            cell = sheet.cell(row, column, value)
            cell.alignment = WRAP
            if column > 3:
                cell.fill = RATING
    guide = book.active
    guide.title = "Questions"
    for column, (header, width) in enumerate([("QuestionNumber", 16), ("Question", 60), ("Reference answer", 90),
                                              ("Reference PostID", 26), ("Should do best", 16)], 1):
        cell = guide.cell(1, column, header)
        cell.font, cell.fill, cell.alignment = Font(bold=True), HEADER, WRAP
        guide.column_dimensions[cell.column_letter].width = width
    for question in questions:
        guide.append([question["id"], question["question"], question.get("reference_answer", ""),
                      question.get("expected_posts", ""), question.get("best_condition", "")])
        for cell in guide[guide.max_row]:
            cell.alignment = WRAP
    book.save(path)
