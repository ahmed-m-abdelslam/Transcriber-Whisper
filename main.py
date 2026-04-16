#!/usr/bin/env python3
"""
main.py
-------
Command-line interface for the speech-to-text system.

Examples::

    # Single file
    python main.py --file audio.mp3 --model base

    # Multiple files (batch)
    python main.py --file a.mp3 b.wav c.m4a --model small

    # Translate to English
    python main.py --file foreign.mp3 --translate

    # Disable timestamps, large model, force language
    python main.py --file call.wav --model large-v3 --language en --no-timestamps
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import AVAILABLE_MODELS, DEFAULT_MODEL, OUTPUT_DIR
from transcriber import Transcriber, save_result
from utils import format_segments


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Speech-to-Text transcription using faster-whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --file interview.mp3\n"
            "  python main.py --file a.mp3 b.wav --model small --translate\n"
        ),
    )
    p.add_argument(
        "--file", "-f",
        nargs="+",
        required=True,
        help="One or more audio files to transcribe.",
    )
    p.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        choices=AVAILABLE_MODELS,
        help=f"Whisper model size (default: {DEFAULT_MODEL}).",
    )
    p.add_argument(
        "--language", "-l",
        default=None,
        help="Force language (ISO-639-1, e.g. 'en'). Default: auto-detect.",
    )
    p.add_argument(
        "--translate",
        action="store_true",
        help="Translate speech to English.",
    )
    p.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Omit timestamps from output.",
    )
    p.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero-VAD filter.",
    )
    p.add_argument(
        "--chunk",
        action="store_true",
        help="Split very long files before processing (rarely needed).",
    )
    p.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for transcript files (default: {OUTPUT_DIR}).",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    # --- Logging setup ---
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # --- Build transcriber ---
    try:
        transcriber = Transcriber(model_size=args.model)
    except (ValueError, RuntimeError) as exc:
        logging.error("Initialization failed: %s", exc)
        sys.exit(1)

    # --- Transcription kwargs ---
    task = "translate" if args.translate else "transcribe"
    kwargs = dict(
        language=args.language,
        task=task,
        vad_filter=not args.no_vad,
        chunk_long_audio=args.chunk,
    )

    # --- Run ---
    if len(args.file) == 1:
        results = [transcriber.transcribe(args.file[0], **kwargs)]
    else:
        results = transcriber.transcribe_batch(args.file, **kwargs)

    # --- Output ---
    show_ts = not args.no_timestamps
    for result in results:
        # Print to terminal
        print(f"\n{'=' * 60}")
        print(f"  File:     {result.file}")
        print(f"  Language: {result.language} ({result.language_probability:.2%})")
        print(f"  Time:     {result.duration:.2f}s")
        print(f"{'=' * 60}\n")

        seg_dicts = [s.to_dict() for s in result.segments]
        formatted = format_segments(seg_dicts, include_timestamps=show_ts)
        print(formatted)

        # Save to file
        out = save_result(result, output_dir=args.output_dir, timestamps=show_ts)
        print(f"\n>> Saved: {out}")


if __name__ == "__main__":
    main()
