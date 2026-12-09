"""Environment and API key configuration loader (zero external dependencies)."""

import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv(ROOT_DIR / ".env")

NASA_API_KEY: str = os.environ.get("NASA_API_KEY", "DEMO_KEY").strip() or "DEMO_KEY"
OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "").strip()
PORT: int = int(os.environ.get("PORT", "5050"))


def get_api_key_status() -> dict[str, Any]:
    """Return safe status summary of API keys without exposing full secret tokens."""
    is_demo = NASA_API_KEY.upper() == "DEMO_KEY"
    masked = "DEMO_KEY" if is_demo else (NASA_API_KEY[:4] + "..." + NASA_API_KEY[-4:] if len(NASA_API_KEY) >= 8 else "SET")
    return {
        "nasa_key_mode": "DEMO_KEY (Built-in Public Key)" if is_demo else "Custom Key Configured",
        "masked_key": masked,
        "paid_keys_needed": False,
        "noaa_key_needed": False,
        "gfz_key_needed": False,
        "llm_cloud_key_needed": False,
    }
