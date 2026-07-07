"""
Document ingestion — turn an uploaded PDF/Word/text file into prompt text.

``POST /api/extract`` accepts a single file and returns its extracted text, used
by the New Simulation / Council / War Room forms to fill the prompt or context
field. The parsing heart lives in ``cascade.api.document_text`` (pure, tested);
this router only handles the HTTP envelope and error mapping.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from cascade.api.document_text import MAX_UPLOAD_BYTES, extract_text
from cascade.api.schemas import ExtractResponse

router = APIRouter()


@router.post("/api/extract", response_model=ExtractResponse)
async def extract_document(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    try:
        text, truncated = extract_text(file.filename or "", data)
    except ValueError as exc:
        msg = str(exc)
        # Unsupported file type is a 415; everything else the extractor rejects
        # (empty, scanned/image PDF, encrypted, corrupt) is unprocessable content.
        status = 415 if msg.startswith("Unsupported file type") else 422
        raise HTTPException(status_code=status, detail=msg) from exc

    return {
        "filename": file.filename or "document",
        "chars": len(text),
        "truncated": truncated,
        "text": text,
    }
