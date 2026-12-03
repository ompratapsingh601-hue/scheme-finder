"""Central configuration, read from environment variables (or a .env file)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Minimal .env loader so we don't need python-dotenv."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DATA_PATH = Path(os.getenv("SCHEMES_PATH", ROOT / "data" / "schemes.json"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / ".cache"))

# "BAAI/bge-m3" (best quality, ~2 GB) | "intfloat/multilingual-e5-small" (fast, ~470 MB)
# | "hashing" (offline fallback, no download)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

# "anthropic" | "ollama" | "none" | "auto" (anthropic if a key is set, else none)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

TOP_K = int(os.getenv("TOP_K", "5"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
