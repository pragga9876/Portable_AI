"""Centralized zero-footprint path and environment configuration for Portable Local AI Tutor.

All paths resolve dynamically relative to the USB root directory. Environment variables
for temp files, Python caches, and model caches are redirected onto the USB drive's
`/data` directory so zero artifacts are written to the host OS.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Resolve USB root dynamically: <USB_ROOT>/backend/config.py -> <USB_ROOT>
USB_ROOT: Path = Path(__file__).resolve().parent.parent

BIN_DIR: Path = USB_ROOT / "bin"
MODELS_DIR: Path = USB_ROOT / "models"
EMBEDDINGS_DIR: Path = MODELS_DIR / "embeddings"
BACKEND_DIR: Path = USB_ROOT / "backend"
FRONTEND_DIR: Path = USB_ROOT / "frontend"
STUDY_MATERIALS_DIR: Path = USB_ROOT / "study_materials"
VECTOR_STORE_DIR: Path = USB_ROOT / "vector_store"

DATA_DIR: Path = USB_ROOT / "data"
CHATS_DIR: Path = DATA_DIR / "chats"
CACHE_DIR: Path = DATA_DIR / "cache"
TMP_DIR: Path = DATA_DIR / "tmp"
LOGS_DIR: Path = DATA_DIR / "logs"

# Ports & Networking (strictly loopback, never exposed on LAN)
HOST: str = "127.0.0.1"
BACKEND_PORT: int = int(os.environ.get("TUTOR_PORT", "8420"))
LLM_SERVER_PORT: int = int(os.environ.get("TUTOR_LLM_PORT", "8421"))
EMBED_SERVER_PORT: int = int(os.environ.get("TUTOR_EMBED_PORT", "8422"))

# RAG & Generation Defaults
RAG_TEMPERATURE: float = 0.1
RAG_TOP_P: float = 0.9
RAG_REPEAT_PENALTY: float = 1.1
RAG_CHUNK_SIZE: int = 600
RAG_CHUNK_OVERLAP: int = 120
RAG_TOP_K: int = 6
RAG_MIN_RELEVANCE_SCORE: float = 0.18

SUPPORTED_DOC_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md")


@dataclass(frozen=True)
class ModelProfile:
    """Metadata and resource thresholds for a quantized GGUF model."""

    tier: str  # "low", "mid", "high"
    display_name: str
    filename_patterns: tuple[str, ...]
    min_ram_gb: float
    min_vram_gb: float
    estimated_ram_gb: float
    default_ctx: int
    recommended_gpu_layers: int
    description: str


# Ordered from highest capability to lowest so router picks the best fit
MODEL_CATALOG: tuple[ModelProfile, ...] = (
    ModelProfile(
        tier="high",
        display_name="Qwen3 14B (Q4_K_M)",
        filename_patterns=("qwen3-14b", "qwen3_14b"),
        min_ram_gb=22.0,
        min_vram_gb=8.0,
        estimated_ram_gb=10.5,
        default_ctx=8192,
        recommended_gpu_layers=99,
        description="High-reasoning 14B model for workstations (>=24 GB RAM or >=8 GB VRAM).",
    ),
    ModelProfile(
        tier="high",
        display_name="Gemma 3 12B IT (Q4_K_M)",
        filename_patterns=("gemma-3-12b", "gemma3-12b", "gemma-3-12b-it"),
        min_ram_gb=20.0,
        min_vram_gb=8.0,
        estimated_ram_gb=9.2,
        default_ctx=8192,
        recommended_gpu_layers=99,
        description="High-reasoning 12B model for workstations (>=24 GB RAM or >=8 GB VRAM).",
    ),
    ModelProfile(
        tier="mid",
        display_name="Qwen3 8B (Q4_K_M)",
        filename_patterns=("qwen3-8b", "qwen3_8b", "llama-3.1-8b", "llama3-8b"),
        min_ram_gb=12.0,
        min_vram_gb=5.0,
        estimated_ram_gb=6.2,
        default_ctx=8192,
        recommended_gpu_layers=99,
        description="Balanced 8B model for mid-spec laptops (16 GB RAM or entry GPU).",
    ),
    ModelProfile(
        tier="low",
        display_name="Phi-4 Mini Instruct (Q4_K_M)",
        filename_patterns=("phi-4-mini", "phi4-mini", "phi-3.5-mini"),
        min_ram_gb=4.5,
        min_vram_gb=0.0,
        estimated_ram_gb=3.2,
        default_ctx=4096,
        recommended_gpu_layers=0,
        description="Fast 3.8B reasoning model for low-spec PCs (<=8 GB RAM, CPU-only).",
    ),
    ModelProfile(
        tier="low",
        display_name="Qwen3 1.7B (Q4_K_M)",
        filename_patterns=("qwen3-1.7b", "qwen3_1.7b", "qwen2.5-1.5b", "qwen3-0.6b"),
        min_ram_gb=2.5,
        min_vram_gb=0.0,
        estimated_ram_gb=1.8,
        default_ctx=4096,
        recommended_gpu_layers=0,
        description="Ultra-light 1.7B model for low-spec PCs (<=8 GB RAM, CPU-only).",
    ),
)


def enforce_usb_isolation() -> None:
    """Create USB directories and redirect all OS/library temp & cache paths to USB `/data`."""
    for directory in (
        BIN_DIR,
        MODELS_DIR,
        EMBEDDINGS_DIR,
        STUDY_MATERIALS_DIR,
        VECTOR_STORE_DIR,
        DATA_DIR,
        CHATS_DIR,
        CACHE_DIR,
        TMP_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    tmp_str = str(TMP_DIR)
    cache_str = str(CACHE_DIR)

    os.environ["TMP"] = tmp_str
    os.environ["TEMP"] = tmp_str
    os.environ["TMPDIR"] = tmp_str
    os.environ["XDG_CACHE_HOME"] = cache_str
    os.environ["XDG_DATA_HOME"] = str(DATA_DIR)
    os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
    os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
    os.environ["FASTEMBED_CACHE_PATH"] = str(EMBEDDINGS_DIR)
    os.environ["CHROMA_CACHE_DIR"] = str(CACHE_DIR / "chroma")
    os.environ["PYTHONPYCACHEPREFIX"] = str(CACHE_DIR / "pycache")
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["DO_NOT_TRACK"] = "1"
