"""Cross-platform Hardware Profiler & Dynamic Model Router for Portable Local AI Tutor.

Detects host CPU (cores, AVX2/AVX-512/NEON), RAM, and GPU/VRAM (NVIDIA CUDA,
Apple Metal, Vulkan/AMD/Intel) without leaving any footprint on the host PC,
then selects the optimal quantized GGUF model from `/models` and spawns
`llama-server` (or `llamafile`) with USB-optimized `--mmap` flags.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

try:
    import psutil
except ImportError:  # pragma: no cover - fallback when psutil isn't bundled yet
    psutil = None  # type: ignore[assignment]

from config import (
    BIN_DIR,
    EMBEDDINGS_DIR,
    EMBED_SERVER_PORT,
    HOST,
    LLM_SERVER_PORT,
    LOGS_DIR,
    MODEL_CATALOG,
    MODELS_DIR,
    ModelProfile,
)

logger = logging.getLogger("portable_tutor.hardware")

EMBEDDING_NAME_MARKERS = ("embed", "bge-", "nomic-embed", "e5-", "minilm")


@dataclass
class GPUInfo:
    name: str
    vendor: str  # "nvidia", "apple", "amd", "intel", "unknown"
    backend: str  # "cuda", "metal", "vulkan", "cpu"
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    unified_memory: bool = False


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    platform_tag: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    avx2: bool
    avx512: bool
    fma: bool
    neon: bool
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GPUInfo] = field(default_factory=list)
    primary_backend: str = "cpu"
    effective_vram_gb: float = 0.0
    tier: str = "low"  # "low", "mid", "high"
    tier_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gpus"] = [asdict(g) for g in self.gpus]
        return data


@dataclass
class ModelCandidate:
    filename: str
    path: str
    size_gb: float
    tier: str
    display_name: str
    description: str
    estimated_ram_gb: float
    recommended_ctx: int
    recommended_gpu_layers: int
    fits_hardware: bool
    is_recommended: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_platform_tag() -> str:
    """Map current OS and architecture to the `/bin/<tag>` folder name."""
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    is_arm64 = machine in ("arm64", "aarch64")

    if sys_name == "windows":
        return "win-arm64" if is_arm64 else "win-x64"
    if sys_name == "darwin":
        return "macos-arm64" if is_arm64 else "macos-x64"
    return "linux-arm64" if is_arm64 else "linux-x64"


def _run_quiet(cmd: list[str], timeout: float = 3.0) -> str:
    """Run a host inspection command safely with no shell and short timeout."""
    try:
        creationflags = 0
        if platform.system() == "Windows" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=creationflags,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def _detect_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb)."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)

    sys_name = platform.system()
    if sys_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return (
                round(stat.ullTotalPhys / (1024**3), 2),
                round(stat.ullAvailPhys / (1024**3), 2),
            )
    elif sys_name == "Linux" and Path("/proc/meminfo").exists():
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        total_kb = avail_kb = 0
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        return round(total_kb / (1024**2), 2), round(avail_kb / (1024**2), 2)
    elif sys_name == "Darwin":
        total_str = _run_quiet(["sysctl", "-n", "hw.memsize"])
        if total_str.isdigit():
            total_gb = round(int(total_str) / (1024**3), 2)
            return total_gb, round(total_gb * 0.65, 2)

    return 8.0, 4.0


def _detect_cpu() -> tuple[str, int, int, bool, bool, bool, bool]:
    """Return (cpu_model, physical_cores, logical_cores, avx2, avx512, fma, neon)."""
    logical = os.cpu_count() or 4
    physical = (
        psutil.cpu_count(logical=False) if psutil is not None else None
    ) or max(1, logical // 2)
    cpu_model = platform.processor() or platform.machine() or "Unknown CPU"

    avx2 = avx512 = fma = neon = False
    sys_name = platform.system()
    machine = platform.machine().lower()

    if machine in ("arm64", "aarch64"):
        neon = True

    if sys_name == "Windows":
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 43
            avx2 = bool(k32.IsProcessorFeaturePresent(40))
            avx512 = bool(k32.IsProcessorFeaturePresent(43))
            fma = avx2  # x86-64 CPUs with AVX2 virtually all ship with FMA3
        except Exception:
            pass
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    cpu_model = str(name).strip()
        except OSError:
            pass

    elif sys_name == "Linux" and Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            lower = line.lower()
            if lower.startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
            elif lower.startswith(("flags", "features")) and ":" in line:
                flags = set(lower.split(":", 1)[1].split())
                avx2 = "avx2" in flags
                avx512 = "avx512f" in flags
                fma = "fma" in flags
                neon = neon or ("asimd" in flags) or ("neon" in flags)
                break

    elif sys_name == "Darwin":
        brand = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu_model = brand
        features = (
            _run_quiet(["sysctl", "-n", "machdep.cpu.features"])
            + " "
            + _run_quiet(["sysctl", "-n", "machdep.cpu.leaf7_features"])
        ).lower()
        avx2 = "avx2" in features
        avx512 = "avx512f" in features
        fma = "fma" in features

    return cpu_model, physical, logical, avx2, avx512, fma, neon


def _detect_gpus(ram_total_gb: float) -> list[GPUInfo]:
    """Detect NVIDIA CUDA, Apple Metal, and Vulkan/AMD/Intel GPUs."""
    gpus: list[GPUInfo] = []
    sys_name = platform.system()

    # 1. NVIDIA via nvidia-smi
    smi_out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.5,
    )
    if smi_out:
        for line in smi_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    total_gb = round(float(parts[1]) / 1024.0, 2)
                    free_gb = round(float(parts[2]) / 1024.0, 2)
                except ValueError:
                    total_gb, free_gb = 0.0, 0.0
                gpus.append(
                    GPUInfo(
                        name=parts[0],
                        vendor="nvidia",
                        backend="cuda",
                        vram_total_gb=total_gb,
                        vram_free_gb=free_gb,
                    )
                )

    # 2. Apple Silicon Metal (Unified Memory)
    if sys_name == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        brand = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon GPU"
        # Metal allows ~70% of unified memory for GPU buffers
        usable_metal_gb = round(ram_total_gb * 0.70, 2)
        gpus.append(
            GPUInfo(
                name=f"{brand} (Metal)",
                vendor="apple",
                backend="metal",
                vram_total_gb=usable_metal_gb,
                vram_free_gb=usable_metal_gb,
                unified_memory=True,
            )
        )

    # 3. Vulkan / AMD / Intel fallback if no CUDA/Metal found
    if not gpus:
        vulkan_out = _run_quiet(["vulkaninfo", "--summary"], timeout=3.0)
        if vulkan_out:
            for match in re.finditer(r"deviceName\s*=\s*(.+)", vulkan_out):
                name = match.group(1).strip()
                if "llvmpipe" in name.lower() or "swiftshader" in name.lower():
                    continue
                lower = name.lower()
                vendor = (
                    "amd"
                    if any(k in lower for k in ("amd", "radeon"))
                    else "intel"
                    if "intel" in lower
                    else "unknown"
                )
                gpus.append(
                    GPUInfo(
                        name=name,
                        vendor=vendor,
                        backend="vulkan",
                        vram_total_gb=0.0,
                        vram_free_gb=0.0,
                    )
                )

    # 4. Linux sysfs VRAM check for AMD dGPU if vulkaninfo wasn't present
    if not gpus and sys_name == "Linux":
        for vram_file in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
            try:
                vram_bytes = int(vram_file.read_text().strip())
                vram_gb = round(vram_bytes / (1024**3), 2)
                if vram_gb >= 1.0:
                    gpus.append(
                        GPUInfo(
                            name=f"Linux DRM GPU ({vram_file.parent.parent.name})",
                            vendor="amd",
                            backend="vulkan",
                            vram_total_gb=vram_gb,
                            vram_free_gb=vram_gb,
                        )
                    )
            except (OSError, ValueError):
                continue

    return gpus


def profile_hardware() -> HardwareProfile:
    """Inspect the host machine and classify its AI tier (`low`, `mid`, `high`)."""
    ram_total_gb, ram_avail_gb = _detect_ram_gb()
    cpu_model, physical, logical, avx2, avx512, fma, neon = _detect_cpu()
    gpus = _detect_gpus(ram_total_gb)

    primary_backend = "cpu"
    effective_vram = 0.0
    for gpu in gpus:
        if gpu.backend in ("cuda", "metal") and gpu.vram_total_gb > effective_vram:
            primary_backend = gpu.backend
            effective_vram = gpu.vram_total_gb
        elif primary_backend == "cpu" and gpu.backend == "vulkan":
            primary_backend = "vulkan"
            effective_vram = max(effective_vram, gpu.vram_total_gb)

    if effective_vram >= 7.5 or ram_total_gb >= 22.0:
        tier = "high"
        reason = (
            f"High-spec host ({ram_total_gb} GB RAM, "
            f"{effective_vram} GB VRAM via {primary_backend.upper()}) -> 12B-14B tier."
        )
    elif effective_vram >= 4.5 or ram_total_gb >= 11.5:
        tier = "mid"
        reason = (
            f"Mid-spec host ({ram_total_gb} GB RAM, "
            f"{effective_vram} GB VRAM via {primary_backend.upper()}) -> 7B-8B tier."
        )
    else:
        tier = "low"
        reason = (
            f"Low-spec host ({ram_total_gb} GB RAM, CPU-only) -> 1.5B-3.8B ultra-light tier."
        )

    return HardwareProfile(
        os_name=platform.system(),
        arch=platform.machine(),
        platform_tag=get_platform_tag(),
        cpu_model=cpu_model,
        physical_cores=physical,
        logical_cores=logical,
        avx2=avx2,
        avx512=avx512,
        fma=fma,
        neon=neon,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        gpus=gpus,
        primary_backend=primary_backend,
        effective_vram_gb=effective_vram,
        tier=tier,
        tier_reason=reason,
    )


def _match_catalog_profile(filename: str) -> ModelProfile | None:
    lower = filename.lower()
    for profile in MODEL_CATALOG:
        if any(pat in lower for pat in profile.filename_patterns):
            return profile
    return None


def _estimate_gguf_metadata(gguf_path: Path) -> tuple[str, str, str, float, int, int]:
    """Return (tier, display_name, description, est_ram_gb, ctx, gpu_layers)."""
    size_gb = round(gguf_path.stat().st_size / (1024**3), 2)
    matched = _match_catalog_profile(gguf_path.name)
    if matched is not None:
        return (
            matched.tier,
            matched.display_name,
            matched.description,
            max(matched.estimated_ram_gb, round(size_gb * 1.22, 2)),
            matched.default_ctx,
            matched.recommended_gpu_layers,
        )

    # Heuristic for custom user-dropped GGUF files
    est_ram = round(max(1.2, size_gb * 1.28), 2)
    if size_gb >= 6.5:
        tier, ctx, ngl = "high", 8192, 99
    elif size_gb >= 3.8:
        tier, ctx, ngl = "mid", 8192, 99
    else:
        tier, ctx, ngl = "low", 4096, 0

    return (
        tier,
        gguf_path.stem,
        f"Custom GGUF model ({size_gb:.2f} GB on USB)",
        est_ram,
        ctx,
        ngl,
    )


def discover_models(hw: HardwareProfile, models_dir: Path = MODELS_DIR) -> list[ModelCandidate]:
    """Scan `/models` for GGUF files, score hardware compatibility, and mark the best fit."""
    if not models_dir.exists():
        return []

    gguf_files = sorted(
        p
        for p in models_dir.glob("*.gguf")
        if not any(marker in p.name.lower() for marker in EMBEDDING_NAME_MARKERS)
    )

    # Usable memory budget: mmap allows OS page cache sharing, so 78% of total RAM
    # or 90% of dedicated VRAM is a safe ceiling without OOM thrashing.
    ram_budget = max(hw.ram_available_gb * 0.92, hw.ram_total_gb * 0.78)
    memory_budget = max(ram_budget, hw.effective_vram_gb * 0.92)

    tier_rank = {"low": 1, "mid": 2, "high": 3}
    target_rank = tier_rank.get(hw.tier, 1)

    candidates: list[ModelCandidate] = []
    for path in gguf_files:
        size_gb = round(path.stat().st_size / (1024**3), 2)
        tier, display_name, desc, est_ram, ctx, ngl = _estimate_gguf_metadata(path)
        fits = est_ram <= memory_budget
        candidates.append(
            ModelCandidate(
                filename=path.name,
                path=str(path),
                size_gb=size_gb,
                tier=tier,
                display_name=display_name,
                description=desc,
                estimated_ram_gb=est_ram,
                recommended_ctx=ctx,
                recommended_gpu_layers=ngl,
                fits_hardware=fits,
                is_recommended=False,
            )
        )

    if not candidates:
        return []

    # Pick highest-tier model that fits hardware and does not exceed target tier
    eligible = [
        c for c in candidates if c.fits_hardware and tier_rank[c.tier] <= target_rank
    ]
    if not eligible:
        eligible = [c for c in candidates if c.fits_hardware] or candidates

    best = max(eligible, key=lambda c: (tier_rank[c.tier], c.size_gb))
    best.is_recommended = True
    return sorted(
        candidates,
        key=lambda c: (not c.is_recommended, -tier_rank[c.tier], -c.size_gb),
    )


def find_llama_binary(platform_tag: str | None = None) -> Path | None:
    """Locate portable `llama-server` or `llamafile` inside USB `/bin`."""
    tag = platform_tag or get_platform_tag()
    is_win = tag.startswith("win")
    names = (
        ("llama-server.exe", "llamafile.exe")
        if is_win
        else ("llama-server", "llamafile")
    )

    search_dirs = [
        BIN_DIR / tag,
        BIN_DIR / tag / "llama",
        BIN_DIR,
    ]
    for directory in search_dirs:
        for exe_name in names:
            candidate = directory / exe_name
            if candidate.is_file():
                if not is_win and not os.access(candidate, os.X_OK):
                    try:
                        candidate.chmod(candidate.stat().st_mode | 0o755)
                    except OSError:
                        pass
                return candidate

    # Last-resort check on PATH if user pre-installed llama-server
    for exe_name in names:
        found = shutil.which(exe_name)
        if found:
            return Path(found)
    return None


def find_embedding_gguf(embeddings_dir: Path = EMBEDDINGS_DIR) -> Path | None:
    """Locate a portable embedding GGUF model (e.g., nomic-embed-text) on USB."""
    if not embeddings_dir.exists():
        return None
    for p in sorted(embeddings_dir.glob("*.gguf")):
        return p
    for p in sorted(MODELS_DIR.glob("*.gguf")):
        if any(marker in p.name.lower() for marker in EMBEDDING_NAME_MARKERS):
            return p
    return None


def compute_gpu_layers(hw: HardwareProfile, candidate: ModelCandidate) -> int:
    """Compute optimal `-ngl` GPU offload layers given VRAM and model size."""
    if hw.primary_backend == "cpu" or hw.effective_vram_gb < 1.5:
        return 0
    if hw.primary_backend == "metal":
        return 99 if hw.effective_vram_gb >= candidate.estimated_ram_gb else 20
    # Discrete CUDA / Vulkan GPU
    if hw.effective_vram_gb >= candidate.estimated_ram_gb:
        return 99
    if hw.effective_vram_gb >= candidate.size_gb * 0.5:
        ratio = hw.effective_vram_gb / max(candidate.estimated_ram_gb, 0.1)
        return max(8, min(32, int(ratio * 32)))
    return 0


def build_llama_server_command(
    binary_path: Path,
    model: ModelCandidate,
    hw: HardwareProfile,
    port: int = LLM_SERVER_PORT,
) -> list[str]:
    """Build the optimal `llama-server` CLI command tuned for USB 3.2 `--mmap` I/O."""
    threads = max(2, min(hw.physical_cores, 16))
    batch_threads = max(threads, min(hw.logical_cores, 16))
    ngl = compute_gpu_layers(hw, model)
    ctx_size = model.recommended_ctx
    if hw.ram_total_gb <= 8.0:
        ctx_size = min(ctx_size, 4096)

    cmd = [
        str(binary_path),
        "-m",
        model.path,
        "--host",
        HOST,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-t",
        str(threads),
        "-tb",
        str(batch_threads),
        "-ngl",
        str(ngl),
        "-b",
        "512",
        "-ub",
        "256",
        "--mmap",
        "--no-mlock",
        "--jinja",
    ]
    if ngl > 0:
        cmd.extend(["-fa", "on"])
    return cmd


class InferenceServerManager:
    """Manages lifecycle, health checks, and hot-swapping of `llama-server`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.hardware: HardwareProfile = profile_hardware()
        self.models: list[ModelCandidate] = discover_models(self.hardware)
        self.active_model: ModelCandidate | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.embed_process: subprocess.Popen[bytes] | None = None
        self.binary_path: Path | None = find_llama_binary(self.hardware.platform_tag)
        self.last_error: str | None = None
        self.last_command: list[str] = []
        atexit.register(self.stop_all)

    def refresh_catalog(self) -> list[ModelCandidate]:
        self.hardware = profile_hardware()
        self.models = discover_models(self.hardware)
        return self.models

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _wait_for_health(self, port: int, timeout_s: float = 45.0) -> bool:
        deadline = time.monotonic() + timeout_s
        url = f"http://{HOST}:{port}/health"
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                return False
            try:
                r = httpx.get(url, timeout=1.5)
                if r.status_code == 200:
                    data = r.json()
                    if data.get("status") in ("ok", "no slot available", None):
                        return True
            except Exception:
                pass
            time.sleep(0.4)
        return False

    def start(self, model_filename: str | None = None) -> dict[str, Any]:
        """Start (or restart) `llama-server` with either the selected or recommended model."""
        with self._lock:
            self.refresh_catalog()
            self.binary_path = find_llama_binary(self.hardware.platform_tag)

            if self.binary_path is None:
                self.last_error = (
                    f"Inference binary `llama-server` not found under `bin/{self.hardware.platform_tag}/`. "
                    "Run `setup_usb.py` or copy llama.cpp binaries onto the USB drive."
                )
                logger.warning(self.last_error)
                return {"started": False, "error": self.last_error}

            if not self.models:
                self.last_error = (
                    f"No GGUF models found in `{MODELS_DIR}`. "
                    "Add at least one .gguf model (e.g. Qwen3-1.7B-Q4_K_M.gguf)."
                )
                logger.warning(self.last_error)
                return {"started": False, "error": self.last_error}

            chosen: ModelCandidate | None = None
            if model_filename:
                chosen = next((m for m in self.models if m.filename == model_filename), None)
                if chosen is None:
                    return {"started": False, "error": f"Model '{model_filename}' not found in /models."}
            else:
                chosen = next((m for m in self.models if m.is_recommended), self.models[0])

            self._stop_llm_locked()
            cmd = build_llama_server_command(self.binary_path, chosen, self.hardware, LLM_SERVER_PORT)
            self.last_command = cmd

            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_file = open(LOGS_DIR / "llama_server.log", "wb")

            creationflags = 0
            if platform.system() == "Windows" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                creationflags = subprocess.CREATE_NO_WINDOW

            logger.info("Launching llama-server: %s", " ".join(cmd))
            try:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.binary_path.parent),
                    creationflags=creationflags,
                )
            except OSError as exc:
                log_file.close()
                self.last_error = f"Failed to launch llama-server: {exc}"
                logger.error(self.last_error)
                return {"started": False, "error": self.last_error}

            ready = self._wait_for_health(LLM_SERVER_PORT, timeout_s=60.0)
            if not ready:
                self.last_error = (
                    "llama-server exited or timed out during startup. Check data/logs/llama_server.log."
                )
                self._stop_llm_locked()
                return {"started": False, "error": self.last_error}

            self.active_model = chosen
            self.last_error = None
            return {
                "started": True,
                "model": chosen.to_dict(),
                "command": cmd,
            }

    def start_embedding_server(self) -> bool:
        """Start secondary lightweight `llama-server --embedding` if an embedding GGUF exists."""
        if self.embed_process is not None and self.embed_process.poll() is None:
            return True

        binary = self.binary_path or find_llama_binary(self.hardware.platform_tag)
        embed_gguf = find_embedding_gguf()
        if binary is None or embed_gguf is None:
            return False

        cmd = [
            str(binary),
            "-m",
            str(embed_gguf),
            "--host",
            HOST,
            "--port",
            str(EMBED_SERVER_PORT),
            "--embedding",
            "-t",
            str(max(2, min(self.hardware.physical_cores, 8))),
            "-ngl",
            "0",
            "--mmap",
            "--no-mlock",
        ]
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = open(LOGS_DIR / "llama_embed.log", "wb")
        creationflags = 0
        if platform.system() == "Windows" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        try:
            self.embed_process = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=str(binary.parent),
                creationflags=creationflags,
            )
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if self.embed_process.poll() is not None:
                    return False
                try:
                    if httpx.get(f"http://{HOST}:{EMBED_SERVER_PORT}/health", timeout=1.0).status_code == 200:
                        return True
                except Exception:
                    pass
                time.sleep(0.3)
        except OSError:
            log_file.close()
        return False

    def _stop_llm_locked(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None
            self.active_model = None

    def stop_all(self) -> None:
        with self._lock:
            self._stop_llm_locked()
            if self.embed_process is not None:
                if self.embed_process.poll() is None:
                    self.embed_process.terminate()
                    try:
                        self.embed_process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.embed_process.kill()
                self.embed_process = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_running(),
            "binary_found": self.binary_path is not None,
            "binary_path": str(self.binary_path) if self.binary_path else None,
            "llm_url": f"http://{HOST}:{LLM_SERVER_PORT}",
            "active_model": self.active_model.to_dict() if self.active_model else None,
            "last_error": self.last_error,
            "last_command": self.last_command,
            "hardware": self.hardware.to_dict(),
            "available_models": [m.to_dict() for m in self.models],
        }


if __name__ == "__main__":
    import json

    hw = profile_hardware()
    models = discover_models(hw)
    print(json.dumps({"hardware": hw.to_dict(), "models": [m.to_dict() for m in models]}, indent=2))
