"""
Tests for the document → text extractor (cascade/api/document_text.py).
Pure — no FastAPI, no client. Builds .docx / blank-PDF fixtures in-memory.
"""

from __future__ import annotations

import io

import pytest

from cascade.api import document_text as dt
from cascade.api.document_text import extract_text


def _docx_bytes(*paragraphs: str) -> bytes:
    import docx
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _blank_pdf_bytes() -> bytes:
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


# ── happy paths ───────────────────────────────────────────────────────────────

def test_docx_roundtrip():
    text, truncated = extract_text("brief.docx", _docx_bytes("Free transit passes.", "Second line."))
    assert "Free transit passes." in text and "Second line." in text
    assert truncated is False


def test_txt_and_md_decode():
    text, _ = extract_text("note.txt", b"Hello world")
    assert text == "Hello world"
    md, _ = extract_text("README.md", b"# Title\n\nBody")
    assert "Title" in md and "Body" in md


def test_whitespace_is_normalised():
    text, _ = extract_text("note.txt", b"a\t\t  b\n\n\n\n\nc")
    assert text == "a b\n\nc"


# ── rejections (each carries a user-facing message) ───────────────────────────

def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text("data.csv", b"a,b,c")


def test_empty_file_raises():
    with pytest.raises(ValueError, match="empty"):
        extract_text("note.txt", b"")


def test_whitespace_only_doc_raises():
    with pytest.raises(ValueError, match="No readable text"):
        extract_text("note.txt", b"   \n\t  ")


def test_scanned_pdf_raises():
    # A PDF with no embedded text (image/scanned analogue) is rejected, not
    # returned empty. pypdf ships in the [pdf] extra, so skip without it.
    pytest.importorskip("pypdf")
    with pytest.raises(ValueError, match="scanned or image-only"):
        extract_text("scan.pdf", _blank_pdf_bytes())


def test_oversized_raises(monkeypatch):
    monkeypatch.setattr(dt, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(ValueError, match="too large"):
        extract_text("note.txt", b"123456789")


# ── truncation flag ───────────────────────────────────────────────────────────

def test_truncation_sets_flag(monkeypatch):
    monkeypatch.setattr(dt, "MAX_CHARS", 30)
    long = "word " * 50
    text, truncated = extract_text("note.txt", long.encode())
    assert truncated is True
    assert len(text) <= 30
