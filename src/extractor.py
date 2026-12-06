"""Step 1: PDF & Text Extraction module using PyMuPDF (fitz) and pdfplumber."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import BinaryIO


@dataclass
class ExtractionResult:
    """Structured result from document text extraction."""

    text: str
    engine_used: str
    page_count: int
    char_count: int
    word_count: int


def clean_extracted_text(raw_text: str) -> str:
    """Normalize raw extracted PDF/text content while preserving structure."""
    if not raw_text:
        return ""

    # Fix hyphenated line breaks (e.g. "optimi-\nzation" -> "optimization")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw_text)
    # Replace non-breaking spaces and tabs with regular spaces
    text = text.replace("\xa0", " ").replace("\t", " ")
    # Normalize bullet symbols to standard dash
    text = re.sub(r"[•●▪▫◦‣⁃]", "- ", text)
    # Remove non-printable control characters except newlines
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    # Collapse multiple spaces on the same line
    text = re.sub(r"[ ]{2,}", " ", text)
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def _extract_with_pymupdf(file_bytes: bytes) -> tuple[str, int]:
    import pymupdf

    pages_text: list[str] = []
    with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        for page in doc:
            pages_text.append(page.get_text("text") or "")
    return "\n".join(pages_text), page_count


def _extract_with_pdfplumber(file_bytes: bytes) -> tuple[str, int]:
    import pdfplumber

    pages_text: list[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text), page_count


def extract_text_from_pdf(
    file_source: bytes | BinaryIO,
    engine: str = "auto",
) -> ExtractionResult:
    """Extract clean text from a PDF using PyMuPDF, pdfplumber, or auto fallback.

    Args:
        file_source: Raw PDF bytes or a binary file-like object.
        engine: 'auto' (PyMuPDF with pdfplumber fallback), 'pymupdf', or 'pdfplumber'.
    """
    file_bytes = file_source if isinstance(file_source, (bytes, bytearray)) else file_source.read()
    if not file_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    engine_norm = engine.lower().strip()
    raw_text = ""
    page_count = 0
    engine_used = ""

    if engine_norm in ("auto", "pymupdf"):
        try:
            raw_text, page_count = _extract_with_pymupdf(bytes(file_bytes))
            engine_used = "PyMuPDF (fitz)"
        except Exception:
            if engine_norm == "pymupdf":
                raise

    if (not raw_text.strip() and engine_norm == "auto") or engine_norm == "pdfplumber":
        raw_text, page_count = _extract_with_pdfplumber(bytes(file_bytes))
        engine_used = "pdfplumber"

    cleaned = clean_extracted_text(raw_text)
    words = cleaned.split()
    return ExtractionResult(
        text=cleaned,
        engine_used=engine_used,
        page_count=page_count,
        char_count=len(cleaned),
        word_count=len(words),
    )


def extract_from_plain_text(text: str) -> ExtractionResult:
    """Wrap pasted or plain-text input into an ExtractionResult."""
    cleaned = clean_extracted_text(text)
    return ExtractionResult(
        text=cleaned,
        engine_used="Direct Text Input",
        page_count=1,
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
    )
