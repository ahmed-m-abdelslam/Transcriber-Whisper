from pathlib import Path

AVAILABLE_MODELS = ("tiny", "base", "small", "medium", "large-v3")
DEFAULT_MODEL = "small"

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma", ".aac"}
CHUNK_DURATION_SEC = 30 * 60

DEFAULT_BEAM_SIZE = 5
DEFAULT_VAD_FILTER = True

OUTPUT_DIR = Path("output")
