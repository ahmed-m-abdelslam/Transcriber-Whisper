"""
utils.py
--------
Audio file validation, chunking, duration detection, and output formatting.
"""

from __future__ import annotations

import logging
import subprocess
import shutil
import struct
import tempfile
from pathlib import Path
from typing import List

from config import SUPPORTED_EXTENSIONS, CHUNK_DURATION_SEC

logger = logging.getLogger(__name__)


# ===================================================================
# Validation
# ===================================================================

def validate_audio_file(path: str | Path) -> Path:
    """
    Ensure *path* points to an existing file with a supported extension.
    Returns a resolved ``Path`` or raises a clear error.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{p.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return p


def validate_audio_files(paths: list[str | Path]) -> list[Path]:
    """Validate a list of paths, returning resolved ``Path`` objects."""
    return [validate_audio_file(p) for p in paths]


# ===================================================================
# Duration detection — multiple methods with fallbacks
# ===================================================================

def _duration_via_ffprobe(path: Path) -> float | None:
    """Try to get duration using ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        val = result.stdout.strip()
        if val and val != "N/A":
            return float(val)
    except Exception as exc:
        logger.debug("ffprobe failed: %s", exc)
    return None


def _duration_via_ffmpeg(path: Path) -> float | None:
    """Try to get duration by running ffmpeg -i and parsing stderr."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    try:
        result = subprocess.run(
            [ffmpeg, "-i", str(path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        # Parse "Duration: HH:MM:SS.xx" from stderr
        for line in result.stderr.split("\n"):
            if "Duration:" in line:
                # Example: "  Duration: 00:02:35.42, start: ..."
                part = line.split("Duration:")[1].split(",")[0].strip()
                parts = part.split(":")
                if len(parts) == 3:
                    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
                    return h * 3600 + m * 60 + s
    except Exception as exc:
        logger.debug("ffmpeg duration parse failed: %s", exc)
    return None


def _duration_via_wav_header(path: Path) -> float | None:
    """Try to read duration from WAV file header directly (no dependencies)."""
    try:
        with open(path, "rb") as f:
            header = f.read(44)
            if len(header) < 44 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return None
            # Bytes 24-27: sample rate (little-endian uint32)
            # Bytes 28-31: byte rate (little-endian uint32)
            # Bytes 40-43: data chunk size (little-endian uint32)
            byte_rate = struct.unpack("<I", header[28:32])[0]
            data_size = struct.unpack("<I", header[40:44])[0]
            if byte_rate > 0:
                return data_size / byte_rate
    except Exception:
        pass
    return None


def _duration_estimate_from_filesize(path: Path) -> float:
    """
    Last resort: rough estimate based on file size and format.
    Very approximate but better than 0.
    """
    size_bytes = path.stat().st_size
    ext = path.suffix.lower()

    # Rough average bitrates
    bitrate_map = {
        ".mp3":  128_000,   # 128 kbps
        ".m4a":  128_000,
        ".aac":  128_000,
        ".ogg":  112_000,
        ".wma":  128_000,
        ".flac": 800_000,   # ~800 kbps for CD quality
        ".wav":  1_411_200, # 16-bit 44.1kHz stereo
    }

    bitrate = bitrate_map.get(ext, 128_000)
    duration = (size_bytes * 8) / bitrate
    return max(duration, 1.0)


def get_audio_duration(path: Path) -> float:
    """
    Return audio duration in seconds. Tries multiple methods:
    1. ffprobe (most accurate)
    2. ffmpeg -i parsing
    3. WAV header reading
    4. File size estimate (last resort)

    Never returns 0 — always returns a positive value.
    """
    # Method 1: ffprobe
    dur = _duration_via_ffprobe(path)
    if dur and dur > 0:
        logger.debug("Duration via ffprobe: %.2fs", dur)
        return dur

    # Method 2: ffmpeg parse
    dur = _duration_via_ffmpeg(path)
    if dur and dur > 0:
        logger.debug("Duration via ffmpeg: %.2fs", dur)
        return dur

    # Method 3: WAV header
    dur = _duration_via_wav_header(path)
    if dur and dur > 0:
        logger.debug("Duration via WAV header: %.2fs", dur)
        return dur

    # Method 4: file size estimate
    dur = _duration_estimate_from_filesize(path)
    logger.warning(
        "Could not detect exact duration for %s — estimated %.0fs from file size.",
        path.name, dur,
    )
    return dur


# ===================================================================
# FFmpeg helpers
# ===================================================================

def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def split_audio(path: Path, chunk_sec: int = CHUNK_DURATION_SEC) -> list[Path]:
    """Split *path* into WAV chunks of *chunk_sec* seconds using ffmpeg."""
    if not _ffmpeg_available():
        logger.warning("ffmpeg not available – returning file unsplit.")
        return [path]

    duration = get_audio_duration(path)
    if duration <= chunk_sec:
        return [path]

    tmp_dir = Path(tempfile.mkdtemp(prefix="whisper_chunks_"))
    chunks: list[Path] = []
    idx = 0
    start = 0.0

    while start < duration:
        out = tmp_dir / f"chunk_{idx:04d}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-t", str(chunk_sec),
                "-i", str(path),
                "-ar", "16000",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                str(out),
            ],
            capture_output=True,
            timeout=600,
        )
        if out.exists():
            chunks.append(out)
        start += chunk_sec
        idx += 1

    logger.info("Split %s into %d chunks in %s", path.name, len(chunks), tmp_dir)
    return chunks


def cleanup_chunks(chunks: list[Path]) -> None:
    """Remove temporary chunk files and their parent temp directory."""
    for c in chunks:
        try:
            c.unlink(missing_ok=True)
        except OSError:
            pass
    if chunks:
        parent = chunks[0].parent
        if parent.name.startswith("whisper_chunks_"):
            shutil.rmtree(parent, ignore_errors=True)


# ===================================================================
# Formatting
# ===================================================================

def format_timestamp(seconds: float) -> str:
    """Convert *seconds* to ``HH:MM:SS.mmm`` string."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def format_segments(segments: list[dict], include_timestamps: bool = True) -> str:
    """Build a human-readable transcript string from segment dicts."""
    lines: list[str] = []
    for seg in segments:
        if include_timestamps:
            ts = f"[{format_timestamp(seg['start'])} -> {format_timestamp(seg['end'])}]"
            lines.append(f"{ts}  {seg['text'].strip()}")
        else:
            lines.append(seg["text"].strip())
    return "\n".join(lines)


def save_transcript(text: str, output_path: Path) -> Path:
    """Write *text* to *output_path*, creating parent dirs as needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    logger.info("Transcript saved to %s", output_path)
    return output_path
