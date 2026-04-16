"""
api.py
------
Lightweight FastAPI server exposing a ``/transcribe`` endpoint.

Run::

    uvicorn api:app --host 0.0.0.0 --port 8000

Then POST an audio file::

    curl -X POST http://localhost:8000/transcribe \
         -F "file=@interview.mp3" \
         -F "model=base" \
         -F "task=transcribe"
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from config import AVAILABLE_MODELS, DEFAULT_MODEL, SUPPORTED_EXTENSIONS
from transcriber import Transcriber, TranscriptionResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Speech-to-Text API",
    description="Transcribe audio files using faster-whisper.",
    version="1.0.0",
)

# Cache loaded models so we don't reload on every request.
_model_cache: dict[str, Transcriber] = {}


def _get_transcriber(model_size: str) -> Transcriber:
    """Return a (possibly cached) ``Transcriber`` for the given model."""
    if model_size not in _model_cache:
        logger.info("Loading model '%s' (first request) …", model_size)
        _model_cache[model_size] = Transcriber(model_size=model_size)
    return _model_cache[model_size]


@app.get("/health")
async def health():
    """Simple health-check endpoint."""
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_endpoint(
    file: UploadFile = File(..., description="Audio file to transcribe."),
    model: str = Form(DEFAULT_MODEL, description="Model size."),
    language: Optional[str] = Form(None, description="ISO-639-1 language code."),
    task: str = Form("transcribe", description="'transcribe' or 'translate'."),
):
    """
    Accept an audio file upload and return the transcription as JSON.

    The response body contains:
    - ``text``: full plain-text transcript
    - ``language``: detected language
    - ``segments``: list of ``{start, end, text}``
    """
    # --- Validate model ---
    if model not in AVAILABLE_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model '{model}'. Choose from: {AVAILABLE_MODELS}",
        )

    # --- Validate task ---
    if task not in ("transcribe", "translate"):
        raise HTTPException(
            status_code=400,
            detail="task must be 'transcribe' or 'translate'.",
        )

    # --- Validate file extension ---
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported format '{suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    # --- Write upload to a temp file ---
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = Path(tmp.name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File save error: {exc}")

    # --- Transcribe ---
    try:
        transcriber = _get_transcriber(model)
        result: TranscriptionResult = transcriber.transcribe(
            tmp_path,
            language=language,
            task=task,
        )
        return JSONResponse(content=result.to_dict())

    except Exception as exc:
        logger.exception("Transcription failed.")
        raise HTTPException(status_code=500, detail=f"Transcription error: {exc}")

    finally:
        # Clean up temp file
        tmp_path.unlink(missing_ok=True)
