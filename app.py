"""
app.py
------
Flask web server with real-time progress tracking for audio transcription.

Run::
    python app.py

Then open http://localhost:5000 in your browser.
"""

from __future__ import annotations

import logging
import tempfile
import os
import uuid
import threading
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
)

from config import AVAILABLE_MODELS, DEFAULT_MODEL, SUPPORTED_EXTENSIONS
from transcriber import Transcriber, ProgressInfo

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max

# Model cache
_model_cache: dict[str, Transcriber] = {}

# Active jobs: job_id -> { "progress": ProgressInfo, "result": dict | None, "error": str | None }
_jobs: dict[str, dict] = {}


def _get_transcriber(model_size: str) -> Transcriber:
    """Return a cached Transcriber for the given model size."""
    if model_size not in _model_cache:
        logger.info("Loading model '%s' …", model_size)
        _model_cache[model_size] = Transcriber(model_size=model_size)
    return _model_cache[model_size]


def _run_transcription(job_id: str, tmp_path: Path, model_size: str,
                       language: str | None, task: str, timestamps: bool):
    """
    Background worker that runs the actual transcription.
    Updates _jobs[job_id] in real-time.
    """
    job = _jobs[job_id]
    progress: ProgressInfo = job["progress"]

    try:
        # Update progress: loading model
        progress.status = "loading"
        progress.message = "جاري تحميل الموديل…"
        progress.percent = 1.0

        transcriber = _get_transcriber(model_size)

        # Run transcription — progress object is updated inside transcribe()
        result = transcriber.transcribe(
            tmp_path,
            language=language,
            task=task,
            progress=progress,
        )

        # Build response data
        segments = []
        for seg in result.segments:
            seg_data = {"text": seg.text.strip()}
            if timestamps:
                seg_data["start"] = seg.start
                seg_data["end"] = seg.end
            segments.append(seg_data)

        job["result"] = {
            "success": True,
            "language": result.language,
            "language_probability": round(result.language_probability, 4),
            "processing_seconds": round(result.duration, 2),
            "text": result.text,
            "segments": segments,
        }

    except Exception as exc:
        logger.exception("Transcription failed for job %s", job_id)
        progress.status = "error"
        progress.message = f"فشل التحويل: {exc}"
        job["error"] = str(exc)

    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Render the upload page."""
    return render_template(
        "index.html",
        models=AVAILABLE_MODELS,
        default_model=DEFAULT_MODEL,
    )


@app.route("/transcribe", methods=["POST"])
def transcribe_route():
    """
    Accept file upload, start background transcription, return a job_id.
    The frontend polls /progress/<job_id> for updates.
    """
    # --- Validate file ---
    if "file" not in request.files:
        return jsonify({"error": "لم يتم رفع أي ملف"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "لم يتم اختيار ملف"}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return jsonify({
            "error": f"صيغة '{suffix}' غير مدعومة. الصيغ المدعومة: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        }), 400

    # --- Read form options ---
    model_size = request.form.get("model", DEFAULT_MODEL)
    if model_size not in AVAILABLE_MODELS:
        return jsonify({"error": f"موديل '{model_size}' غير موجود"}), 400

    language = request.form.get("language", "").strip() or None
    task = request.form.get("task", "transcribe")
    if task not in ("transcribe", "translate"):
        task = "transcribe"
    timestamps = request.form.get("timestamps", "true") == "true"

    # --- Save to temp file ---
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        file.save(tmp)
        tmp.close()
        tmp_path = Path(tmp.name)
    except Exception as exc:
        return jsonify({"error": f"فشل حفظ الملف: {exc}"}), 500

    # --- Create job and start background thread ---
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {
        "progress": ProgressInfo(status="queued", message="في الانتظار…"),
        "result": None,
        "error": None,
    }

    thread = threading.Thread(
        target=_run_transcription,
        args=(job_id, tmp_path, model_size, language, task, timestamps),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/progress/<job_id>")
def progress_route(job_id: str):
    """
    Return current progress for a job.
    The frontend polls this every second.
    """
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    progress: ProgressInfo = job["progress"]
    response = progress.to_dict()

    # If done, include the result
    if progress.status == "done" and job["result"]:
        response["result"] = job["result"]
        # Clean up job after delivering result (with small delay for re-polls)
        # In production you'd use a TTL cache
    elif progress.status == "error":
        response["error"] = job["error"]

    return jsonify(response)


@app.route("/cleanup/<job_id>", methods=["POST"])
def cleanup_route(job_id: str):
    """Remove a completed job from memory."""
    _jobs.pop(job_id, None)
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
