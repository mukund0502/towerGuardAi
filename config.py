import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_KEY_FRAMES = int(os.getenv("MAX_KEY_FRAMES", "6"))

# vLLM OpenAI-compatible endpoints (all open-source models)
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")

# Vision model — image specialist + thermal specialist
VLLM_VISION_BASE_URL = os.getenv("VLLM_VISION_BASE_URL", "http://localhost:8000/v1")
VLLM_VISION_MODEL = os.getenv(
    "VLLM_VISION_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"
)

# Optional separate thermal vision endpoint; falls back to vision endpoint
VLLM_THERMAL_BASE_URL = os.getenv("VLLM_THERMAL_BASE_URL", VLLM_VISION_BASE_URL)
VLLM_THERMAL_MODEL = os.getenv("VLLM_THERMAL_MODEL", VLLM_VISION_MODEL)

# Text model — geospatial analyst + anomaly coordinator
VLLM_TEXT_BASE_URL = os.getenv("VLLM_TEXT_BASE_URL", "http://localhost:8001/v1")
VLLM_TEXT_MODEL = os.getenv("VLLM_TEXT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
