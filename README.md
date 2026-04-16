# Whisper Speech-to-Text System

Production-ready speech-to-text built on **faster-whisper** (CTranslate2 backend).

## Quick Start

### 1. Prerequisites

- Python 3.10+
- **FFmpeg** installed and on PATH ([ffmpeg.org](https://ffmpeg.org/download.html))
  ```bash
  # Ubuntu / Debian
  sudo apt update && sudo apt install ffmpeg

  # macOS
  brew install ffmpeg

  # Windows – download from ffmpeg.org and add to PATH
  ```

### 2. Install dependencies

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

### 3. Run — CLI

```bash
# Basic transcription
python main.py --file audio.mp3

# Choose a larger model for better accuracy
python main.py --file audio.mp3 --model large-v3

# Batch process multiple files
python main.py --file a.mp3 b.wav c.m4a --model small

# Translate foreign speech to English
python main.py --file german_speech.mp3 --translate

# Force a known language (skips detection, faster)
python main.py --file audio.mp3 --language en

# Disable timestamps, verbose logging
python main.py --file audio.mp3 --no-timestamps --verbose

# Custom output directory
python main.py --file audio.mp3 --output-dir ./results
```

### 4. Run — API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Then send a request:

```bash
curl -X POST http://localhost:8000/transcribe \
     -F "file=@interview.mp3" \
     -F "model=base" \
     -F "task=transcribe"
```

Response:

```json
{
  "file": "/tmp/tmp_xyz.mp3",
  "language": "en",
  "language_probability": 0.9873,
  "processing_seconds": 4.21,
  "text": "Hello, welcome to the interview ...",
  "segments": [
    {"start": 0.0, "end": 3.52, "text": " Hello, welcome to the interview."},
    {"start": 3.52, "end": 7.84, "text": " Thank you for having me."}
  ]
}
```

## Model Sizes

| Model     | Parameters | English-only | Multilingual | Relative Speed | VRAM  |
|-----------|-----------|--------------|--------------|----------------|-------|
| tiny      | 39 M      | Good         | Fair         | ~32×           | ~1 GB |
| base      | 74 M      | Good         | Good         | ~16×           | ~1 GB |
| small     | 244 M     | Great        | Good         | ~6×            | ~2 GB |
| medium    | 769 M     | Great        | Great        | ~2×            | ~5 GB |
| large-v3  | 1550 M    | Excellent    | Excellent    | 1×             | ~10 GB|

## Project Structure

```
├── main.py           CLI entry point
├── transcriber.py    Whisper transcription engine
├── utils.py          Audio validation, chunking, formatting
├── api.py            FastAPI server
├── config.py         All configuration constants
├── requirements.txt  Python dependencies
└── output/           Default transcript output directory
```

## GPU vs CPU

The system auto-detects CUDA GPUs. On GPU it uses **float16**; on CPU it
uses **int8 quantization** via CTranslate2 for maximum throughput.  No
configuration is needed — just install the CUDA-enabled version of PyTorch
if you have a GPU.
