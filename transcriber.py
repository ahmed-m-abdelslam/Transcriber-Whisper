"""
transcriber.py
--------------
Core transcription engine built on top of faster-whisper.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from faster_whisper import WhisperModel

from config import (
    AVAILABLE_MODELS,
    DEFAULT_BEAM_SIZE,
    DEFAULT_MODEL,
    DEFAULT_VAD_FILTER,
    OUTPUT_DIR,
)
from utils import (
    cleanup_chunks,
    format_segments,
    get_audio_duration,
    save_transcript,
    split_audio,
    validate_audio_file,
)

logger = logging.getLogger(__name__)


# ===================================================================
# Data classes
# ===================================================================

@dataclass
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass
class TranscriptionResult:
    file: str
    language: str
    language_probability: float
    duration: float
    segments: list[Segment] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "processing_seconds": round(self.duration, 2),
            "text": self.text,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass
class ProgressInfo:
    """Mutable progress state — shared between transcriber thread and Flask."""
    status: str = "idle"
    percent: float = 0.0
    elapsed_seconds: float = 0.0
    estimated_remaining: float = 0.0
    current_segment: int = 0
    total_duration: float = 0.0
    processed_duration: float = 0.0
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "percent": round(self.percent, 1),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "estimated_remaining": round(max(0, self.estimated_remaining), 1),
            "current_segment": self.current_segment,
            "total_duration": round(self.total_duration, 1),
            "processed_duration": round(self.processed_duration, 1),
            "message": self.message,
        }


# ===================================================================
# Device detection
# ===================================================================

def _detect_device() -> tuple[str, str]:
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("CUDA GPU detected – using float16.")
            return "cuda", "float16"
    except ImportError:
        pass
    logger.info("No GPU detected – falling back to CPU with int8 quantization.")
    return "cpu", "int8"


# ===================================================================
# Transcriber
# ===================================================================

class Transcriber:

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
    ):
        if model_size not in AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown model '{model_size}'. Choose from: {AVAILABLE_MODELS}"
            )

        auto_device, auto_compute = _detect_device()
        self.device = device or auto_device
        self.compute_type = compute_type or auto_compute
        self.model_size = model_size

        # --- VRAM safety check for small GPUs ---
        if self.device == "cuda":
            try:
                import torch
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                vram_needed = {
                    "tiny": 1.0, "base": 1.5, "small": 2.5,
                    "medium": 5.0, "large-v3": 10.0,
                }
                needed = vram_needed.get(model_size, 5.0)
                if needed > vram_gb:
                    logger.warning(
                        "Model '%s' needs ~%.1fGB VRAM but GPU has %.1fGB — falling back to CPU.",
                        model_size, needed, vram_gb,
                    )
                    self.device = "cpu"
                    self.compute_type = "int8"
            except Exception:
                pass

        logger.info("Loading model '%s' on %s (%s)…", model_size, self.device, self.compute_type)

        try:
            self.model = WhisperModel(
                model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:
            if self.device == "cuda":
                logger.warning("GPU failed: %s — retrying on CPU…", exc)
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = WhisperModel(
                    model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            else:
                raise RuntimeError(f"Failed to load model '{model_size}': {exc}") from exc

        logger.info("Model loaded on %s successfully. (%s)", self.device.upper(), self.compute_type)


    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        beam_size: int = DEFAULT_BEAM_SIZE,
        vad_filter: bool = DEFAULT_VAD_FILTER,
        chunk_long_audio: bool = False,
        progress: Optional[ProgressInfo] = None,
    ) -> TranscriptionResult:

        audio_path = validate_audio_file(audio_path)
        logger.info("Transcribing: %s", audio_path.name)

        # -------------------------------------------------------
        # Step 1: Get audio duration FIRST (critical for progress)
        # -------------------------------------------------------
        total_audio_duration = get_audio_duration(audio_path)
        logger.info("Audio duration: %.1fs", total_audio_duration)

        if progress:
            progress.status = "detecting"
            progress.message = "جاري تحليل الملف الصوتي…"
            progress.total_duration = total_audio_duration
            progress.percent = 2.0

        t0 = time.perf_counter()
        all_segments: list[Segment] = []
        detected_lang = ""
        lang_prob = 0.0
        time_offset = 0.0

        # Chunking
        files_to_process: list[Path]
        is_chunked = False
        if chunk_long_audio:
            files_to_process = split_audio(audio_path)
            is_chunked = len(files_to_process) > 1
        else:
            files_to_process = [audio_path]

        try:
            for chunk_path in files_to_process:

                if progress:
                    progress.status = "transcribing"
                    progress.message = "جاري تحويل الصوت إلى نص…"

                segments_iter, info = self.model.transcribe(
                    str(chunk_path),
                    language=language,
                    task=task,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                )

                if not detected_lang:
                    detected_lang = info.language
                    lang_prob = info.language_probability
                    logger.info("Detected language: %s (%.2f%%)", detected_lang, lang_prob * 100)

                    if progress:
                        progress.message = f"اللغة: {detected_lang} — جاري التحويل…"
                        progress.percent = 5.0

                # -------------------------------------------------------
                # Step 2: Consume segments and update progress EACH TIME
                # -------------------------------------------------------
                for seg in segments_iter:
                    seg_end = seg.end + time_offset

                    all_segments.append(
                        Segment(
                            start=seg.start + time_offset,
                            end=seg_end,
                            text=seg.text,
                        )
                    )

                    # --- PROGRESS UPDATE (on every single segment) ---
                    if progress:
                        elapsed = time.perf_counter() - t0
                        progress.elapsed_seconds = elapsed
                        progress.current_segment = len(all_segments)
                        progress.processed_duration = seg_end

                        # Percentage: 5% reserved for init, 95% for transcription
                        if total_audio_duration > 0:
                            ratio = min(seg_end / total_audio_duration, 1.0)
                            progress.percent = 5.0 + (ratio * 93.0)  # cap at 98%

                            # Time remaining estimate
                            if seg_end > 0:
                                # How many wall-clock seconds per audio second
                                processing_speed = elapsed / seg_end
                                remaining_audio = total_audio_duration - seg_end
                                progress.estimated_remaining = remaining_audio * processing_speed
                            else:
                                progress.estimated_remaining = 0

                        progress.message = (
                            f"اللغة: {detected_lang} — "
                            f"تم {int(seg_end)}s من {int(total_audio_duration)}s"
                        )

                        logger.debug(
                            "Progress: %.1f%% | %ds/%ds | ETA: %.0fs | Seg #%d",
                            progress.percent, int(seg_end), int(total_audio_duration),
                            progress.estimated_remaining, len(all_segments),
                        )

                if is_chunked and all_segments:
                    time_offset = all_segments[-1].end

        finally:
            if is_chunked:
                cleanup_chunks(files_to_process)

        elapsed = time.perf_counter() - t0
        plain_text = " ".join(s.text.strip() for s in all_segments)

        if progress:
            progress.status = "done"
            progress.percent = 100.0
            progress.elapsed_seconds = elapsed
            progress.estimated_remaining = 0.0
            progress.processed_duration = total_audio_duration
            progress.message = "تم التحويل بنجاح!"

        result = TranscriptionResult(
            file=str(audio_path),
            language=detected_lang,
            language_probability=lang_prob,
            duration=elapsed,
            segments=all_segments,
            text=plain_text,
        )

        logger.info("Finished in %.2fs – %d segments", elapsed, len(all_segments))
        return result

    def transcribe_batch(self, audio_paths: list[str | Path], **kwargs) -> list[TranscriptionResult]:
        results: list[TranscriptionResult] = []
        total = len(audio_paths)
        for idx, path in enumerate(audio_paths, 1):
            logger.info("=== Batch [%d/%d]: %s ===", idx, total, path)
            try:
                result = self.transcribe(path, **kwargs)
                results.append(result)
            except Exception as exc:
                logger.error("Failed to transcribe %s: %s", path, exc)
                results.append(
                    TranscriptionResult(file=str(path), language="", language_probability=0.0, duration=0.0, text=f"[ERROR] {exc}")
                )
        return results


def save_result(result: TranscriptionResult, output_dir: Path = OUTPUT_DIR, timestamps: bool = True) -> Path:
    seg_dicts = [s.to_dict() for s in result.segments]
    formatted = format_segments(seg_dicts, include_timestamps=timestamps)
    header = (
        f"File:     {result.file}\n"
        f"Language: {result.language} ({result.language_probability:.2%})\n"
        f"Time:     {result.duration:.2f}s\n"
        f"{'-' * 60}\n\n"
    )
    stem = Path(result.file).stem
    out_path = output_dir / f"{stem}_transcript.txt"
    save_transcript(header + formatted, out_path)
    return out_path
