"""One-time USB Provisioning Utility for Portable Local AI Tutor.

Run this script on an internet-connected machine to download and stage:
1. Portable `llama.cpp` (`llama-server`) binaries into `bin/<platform>/`
2. Quantized GGUF models into `models/` (by tier: low, mid, high, or all)
3. Pre-cached offline `BAAI/bge-small-en-v1.5` embeddings into `models/embeddings/`

Note: This script is NOT needed at runtime on target PCs (target PCs run 100% offline).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

USB_ROOT = Path(__file__).resolve().parent
BIN_DIR = USB_ROOT / "bin"
MODELS_DIR = USB_ROOT / "models"
EMBED_DIR = MODELS_DIR / "embeddings"
MANIFEST_PATH = MODELS_DIR / "models_manifest.json"


def stage_directories() -> None:
    for rel in (
        "bin/win-x64",
        "bin/linux-x64",
        "bin/macos-arm64",
        "bin/macos-x64",
        "models/embeddings",
        "study_materials",
        "vector_store",
        "data/chats",
        "data/cache",
        "data/tmp",
        "data/logs",
    ):
        (USB_ROOT / rel).mkdir(parents=True, exist_ok=True)
    print(f"[OK] Verified USB directory skeleton under {USB_ROOT}")


def download_gguf(repo: str, filename: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.exists():
        print(f"[SKIP] Already exists: {target}")
        return target

    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"[DOWN] {url} -> {target}")
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
        )
        return Path(downloaded)
    except ImportError:
        urllib.request.urlretrieve(url, target)
        return target


def download_latest_llama_cpp_win(dest_dir: Path) -> None:
    """Fetch latest llama.cpp Windows x64 Vulkan/CPU release archive into bin/win-x64."""
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    req = urllib.request.Request(api_url, headers={"User-Agent": "portable-ai-tutor-setup"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    preferred = next(
        (
            a
            for a in assets
            if "bin-win-vulkan-x64.zip" in a["name"]
            or "bin-win-avx2-x64.zip" in a["name"]
        ),
        None,
    )
    if preferred is None:
        print("[WARN] Could not auto-locate Windows llama-server asset; download manually from ggml-org/llama.cpp releases.")
        return

    print(f"[DOWN] Fetching {preferred['name']}...")
    with urllib.request.urlopen(preferred["browser_download_url"], timeout=120) as r:
        data = r.read()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest_dir)
    print(f"[OK] Extracted {preferred['name']} into {dest_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Portable Local AI Tutor onto USB")
    parser.add_argument(
        "--tier",
        choices=("none", "low", "mid", "high", "all"),
        default="none",
        help="Which GGUF model tier(s) to download into /models",
    )
    parser.add_argument(
        "--fetch-win-llama",
        action="store_true",
        help="Download latest llama.cpp Windows x64 binaries into bin/win-x64",
    )
    parser.add_argument(
        "--fetch-embed",
        action="store_true",
        help="Download nomic-embed-text-v1.5.Q4_K_M.gguf into models/embeddings",
    )
    args = parser.parse_args()

    stage_directories()

    if args.fetch_win_llama:
        download_latest_llama_cpp_win(BIN_DIR / "win-x64")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["recommended_models"]

    if args.fetch_embed:
        emb = manifest["embeddings"][0]
        download_gguf(emb["repo"], emb["name"], EMBED_DIR)

    if args.tier != "none":
        tiers = ("low", "mid", "high") if args.tier == "all" else (args.tier,)
        for t in tiers:
            for item in manifest.get(t, []):
                download_gguf(item["repo"], item["name"], MODELS_DIR)

    return 0


if __name__ == "__main__":
    sys.exit(main())
