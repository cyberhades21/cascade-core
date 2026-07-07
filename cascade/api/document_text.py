"""
Document → text extraction for the upload-to-prompt feature.

Pure helper (no FastAPI): turns an uploaded ``.pdf`` / ``.docx`` / ``.txt`` / ``.md``
file into plain text the Simulation / Council / War Room forms can use as input.
Server-side and pure-Python (pypdf + python-docx) — no OCR, no system deps.

The single entry point is :func:`extract_text`. It raises ``ValueError`` with a
human-readable message for every rejectable case (unsupported type, encrypted,
empty, or scanned/image PDF) so the router can surface it verbatim.
"""

from __future__ import annotations

import io
import re

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_CHARS = 20_000                   # cap so a huge doc can't blow up the prompt
SUPPORTED_EXTS = (".pdf", ".docx", ".txt", ".md")

_WS = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def _ext(filename: str) -> str:
    name = (filename or "").strip().lower()
    dot = name.rfind(".")
    return name[dot:] if dot != -1 else ""


def _normalise(text: str) -> str:
    """Collapse runs of spaces/tabs and 3+ blank lines; strip trailing space."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WS.sub(" ", line).rstrip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many PDFs are encrypted with an empty owner password — try that once.
            try:
                reader.decrypt("")
            except Exception:
                pass
            if reader.is_encrypted:
                raise ValueError("This PDF is password-protected — remove the password and try again.")
        parts = [page.extract_text() or "" for page in reader.pages]
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:  # corrupt / not a real PDF
        raise ValueError(f"Could not read this PDF ({exc}). Try re-saving or exporting it again.") from exc

    text = "\n\n".join(p for p in parts if p.strip())
    if not text.strip():
        raise ValueError(
            "No selectable text found — this looks like a scanned or image-only PDF. "
            "OCR isn't supported; paste the text in directly instead."
        )
    return text


def _extract_docx(data: bytes) -> str:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Could not read this Word file ({exc}). Note: legacy .doc isn't supported — save as .docx.") from exc

    blocks = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return "\n".join(b for b in blocks if b.strip())


def _extract_txt(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def extract_text(filename: str, data: bytes) -> tuple[str, bool]:
    """Extract plain text from an uploaded document.

    Returns ``(text, truncated)`` where ``truncated`` is True when the text was
    clipped to ``MAX_CHARS``. Raises ``ValueError`` (with a user-facing message)
    for unsupported types, oversized input, and empty/scanned documents.
    """
    if data is None or len(data) == 0:
        raise ValueError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File is too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    ext = _ext(filename)
    if ext == ".pdf":
        raw = _extract_pdf(data)
    elif ext == ".docx":
        raw = _extract_docx(data)
    elif ext in (".txt", ".md"):
        raw = _extract_txt(data)
    else:
        raise ValueError(
            f"Unsupported file type {ext or '(none)'!r}. Upload a PDF, Word (.docx), or text file."
        )

    text = _normalise(raw)
    if not text:
        raise ValueError("No readable text found in this document.")

    truncated = len(text) > MAX_CHARS
    if truncated:
        # Clip on a whitespace boundary near the cap so we don't cut mid-word.
        clip = text.rfind(" ", 0, MAX_CHARS)
        text = text[: clip if clip > MAX_CHARS - 200 else MAX_CHARS].rstrip()
    return text, truncated
