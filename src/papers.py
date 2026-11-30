"""Reading the source PDFs and sampling passages from their body text."""
from __future__ import annotations

import csv
import random
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "data" / "papers" / "papers"
DOCS_CSV = ROOT / "data" / "documents.csv"


def load_documents() -> list[dict]:
    with DOCS_CSV.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["file_num"] = int(r["file_num"])
    return rows


def _clean(t: str) -> str:
    t = re.sub(r"-\n(?=[a-z])", "", t)  # de-hyphenate line breaks
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=256)
def page_texts(file_name: str) -> tuple[str, ...]:
    import fitz  # pymupdf

    fitz.TOOLS.mupdf_display_errors(False)  # damaged objects in some PDFs only produce noise

    with fitz.open(PAPERS_DIR / file_name) as doc:
        return tuple(_clean(p.get_text()) for p in doc)


_REF_PAT = re.compile(r"et al\.|arXiv|\(\d{4}[a-z]?\)|, \d{4}\.|\b(?:19|20)\d{2}\. |Proceedings|Conference|https?://|doi")


def ref_density(text: str) -> float:
    """Citation-like patterns per 1000 characters (reference-list pages score > ~7)."""
    return 1000 * len(_REF_PAT.findall(text)) / max(len(text), 1)


def body_pages(pages: tuple[str, ...]) -> tuple[list[int], list[int]]:
    """Return (main-text pages, appendix pages), skipping reference lists and near-empty pages."""
    usable = [i for i, t in enumerate(pages) if len(t) > 1200 and ref_density(t) < 6]
    if not usable:
        usable = [i for i, t in enumerate(pages) if len(t) > 300] or list(range(len(pages)))
    dense = [i for i, t in enumerate(pages) if ref_density(t) >= 6 and i >= 2]
    first_ref = dense[0] if dense else len(pages)
    main = [i for i in usable if i < first_ref]
    appendix = [i for i in usable if i > first_ref]
    return (main or usable), appendix


def sample_passage(file_name: str, rng: random.Random, max_chars: int = 3000) -> dict:
    pages = page_texts(file_name)
    main, appendix = body_pages(pages)
    # Mostly main text (what developers ask about), sometimes appendix details.
    idx = rng.choice(appendix if appendix and rng.random() < 0.2 else main)
    text = pages[idx]
    if len(text) > max_chars:
        start = rng.randrange(0, len(text) - max_chars)
        dot = text.find(". ", start)
        start = dot + 2 if 0 <= dot < start + 300 else start
        text = text[start:start + max_chars]
    return {"page": idx + 1, "passage": text}
