"""Automated verification tests for Portable Local AI Tutor."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import config  # noqa: E402
from hardware_router import (  # noqa: E402
    GPUInfo,
    HardwareProfile,
    build_llama_server_command,
    compute_gpu_layers,
    discover_models,
)
from rag_engine import (  # noqa: E402
    PortableRAGStore,
    build_llm_payload,
    build_rag_messages,
)


def _make_hw(ram_gb: float, vram_gb: float = 0.0, backend: str = "cpu") -> HardwareProfile:
    gpus = (
        [
            GPUInfo(
                name="Test GPU",
                vendor="nvidia" if backend == "cuda" else "apple",
                backend=backend,
                vram_total_gb=vram_gb,
                vram_free_gb=vram_gb,
                unified_memory=(backend == "metal"),
            )
        ]
        if vram_gb > 0
        else []
    )
    tier = "high" if (ram_gb >= 22 or vram_gb >= 7.5) else "mid" if (ram_gb >= 11.5 or vram_gb >= 4.5) else "low"
    return HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        platform_tag="win-x64",
        cpu_model="Test CPU",
        physical_cores=6,
        logical_cores=12,
        avx2=True,
        avx512=False,
        fma=True,
        neon=False,
        ram_total_gb=ram_gb,
        ram_available_gb=round(ram_gb * 0.75, 2),
        gpus=gpus,
        primary_backend=backend,
        effective_vram_gb=vram_gb,
        tier=tier,
        tier_reason=f"Tier {tier}",
    )


class TestUSBIsolation(unittest.TestCase):
    def test_usb_env_redirection(self) -> None:
        config.enforce_usb_isolation()
        usb_str = str(config.USB_ROOT)
        for key in ("TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "PYTHONPYCACHEPREFIX"):
            self.assertTrue(
                os.environ[key].startswith(usb_str),
                f"{key} ({os.environ[key]}) must stay inside USB_ROOT ({usb_str})",
            )


class TestHardwareRouter(unittest.TestCase):
    def _create_dummy_models(self, models_dir: Path) -> None:
        specs = {
            "Qwen3-1.7B-Q4_K_M.gguf": 1_300_000_000,
            "Qwen3-8B-Q4_K_M.gguf": 5_000_000_000,
            "Qwen3-14B-Q4_K_M.gguf": 9_000_000_000,
            "nomic-embed-text-v1.5.Q4_K_M.gguf": 80_000_000,
        }
        for name, fake_size in specs.items():
            p = models_dir / name
            with open(p, "wb") as f:
                f.seek(fake_size - 1)
                f.write(b"\0")

    def test_tier_routing_low_mid_high(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            self._create_dummy_models(models_dir)

            low_hw = _make_hw(ram_gb=8.0, vram_gb=0.0, backend="cpu")
            low_models = discover_models(low_hw, models_dir=models_dir)
            # Embedding model must be excluded from chat models
            self.assertEqual(len(low_models), 3)
            rec_low = next(m for m in low_models if m.is_recommended)
            self.assertEqual(rec_low.filename, "Qwen3-1.7B-Q4_K_M.gguf")

            mid_hw = _make_hw(ram_gb=16.0, vram_gb=0.0, backend="cpu")
            mid_models = discover_models(mid_hw, models_dir=models_dir)
            rec_mid = next(m for m in mid_models if m.is_recommended)
            self.assertEqual(rec_mid.filename, "Qwen3-8B-Q4_K_M.gguf")

            high_hw = _make_hw(ram_gb=32.0, vram_gb=12.0, backend="cuda")
            high_models = discover_models(high_hw, models_dir=models_dir)
            rec_high = next(m for m in high_models if m.is_recommended)
            self.assertEqual(rec_high.filename, "Qwen3-14B-Q4_K_M.gguf")
            self.assertEqual(compute_gpu_layers(high_hw, rec_high), 99)

            cmd = build_llama_server_command(
                Path("/usb/bin/win-x64/llama-server.exe"),
                rec_high,
                high_hw,
            )
            self.assertIn("--mmap", cmd)
            self.assertIn("--no-mlock", cmd)
            self.assertIn("127.0.0.1", cmd)
            self.assertIn("-ngl", cmd)


class TestRAGEngine(unittest.TestCase):
    def test_hybrid_retrieval_and_zero_hallucination_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study_dir = root / "study_materials"
            vector_dir = root / "vector_store"
            study_dir.mkdir()
            vector_dir.mkdir()

            notes = study_dir / "Cellular_Biology.md"
            notes.write_text(
                "# Chapter 1: Mitochondria and ATP\n\n"
                "Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP), "
                "used as a source of chemical energy. Oxidative phosphorylation takes place across "
                "the inner mitochondrial membrane via the electron transport chain.\n\n"
                "# Chapter 2: Photosynthesis\n\n"
                "Chloroplasts capture light energy in the thylakoid membranes using chlorophyll a.",
                encoding="utf-8",
            )

            store = PortableRAGStore(study_dir=study_dir, vector_dir=vector_dir)
            sync_res = store.sync_directory()
            self.assertEqual(sync_res["indexed_files"], 1)
            self.assertGreaterEqual(sync_res["total_chunks"], 1)

            hits = store.retrieve("How does the cell produce ATP in mitochondria?", top_k=3)
            self.assertTrue(hits)
            self.assertEqual(hits[0].chunk.source, "Cellular_Biology.md")
            self.assertIn("Mitochondria", hits[0].chunk.chapter)
            self.assertEqual(hits[0].chunk.page, 1)

            messages, has_evidence = build_rag_messages(
                "How does the cell produce ATP in mitochondria?",
                hits,
                study_mode=True,
            )
            self.assertTrue(has_evidence)
            self.assertIn("<retrieved_context>", messages[0]["content"])
            self.assertIn("Cellular_Biology.md", messages[0]["content"])
            self.assertIn("Conflict Handling", messages[0]["content"])

            payload = build_llm_payload(messages, stream=True, study_mode=True)
            self.assertEqual(payload["temperature"], 0.1)

            # Out-of-corpus query should fail evidence gate
            unrelated_hits = store.retrieve("What was the GDP of Portugal in 1998?", top_k=3)
            _, unrelated_evidence = build_rag_messages(
                "What was the GDP of Portugal in 1998?",
                unrelated_hits,
                study_mode=True,
            )
            self.assertFalse(unrelated_evidence)


if __name__ == "__main__":
    unittest.main(verbosity=2)
