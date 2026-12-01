# Portable Local AI Tutor (Zero-Install USB 3.2 Edition)

A complete, cross-platform (**Windows, Linux, macOS**) local AI tutor designed to run directly from an **exFAT-formatted USB 3.2 flash drive / portable SSD** with **zero installation** and **zero leftover footprint** on the host PC.

## USB Directory Tree

```text
USB_ROOT/
├── start_win.bat              # Zero-install Windows launcher (sets USB-only TEMP/cache + opens browser)
├── start_linux_mac.sh         # Zero-install Linux/macOS launcher (handles exFAT noexec check + browser)
├── setup_usb.py               # One-time provisioning helper to stage binaries, Python & GGUFs onto USB
├── README.md
├── bin/                       # Cross-platform portable binaries (no host install)
│   ├── README.md
│   ├── win-x64/               # llama-server.exe (+ DLLs) & portable Python
│   ├── linux-x64/             # llama-server (+ .so) & standalone Python
│   ├── macos-arm64/           # llama-server (Metal) & standalone Python
│   └── macos-x64/             # llama-server (Intel) & standalone Python
├── models/                    # Quantized GGUF models (loaded with --mmap for fast USB 3.2 sequential reads)
│   ├── models_manifest.json
│   ├── Qwen3-1.7B-Q4_K_M.gguf         # Low-spec tier (<= 8 GB RAM, CPU-only)
│   ├── Phi-4-mini-instruct-Q4_K_M.gguf # Low-spec STEM tier
│   ├── Qwen3-8B-Q4_K_M.gguf           # Mid-spec tier (16 GB RAM or entry GPU)
│   ├── Gemma-3-12B-it-Q4_K_M.gguf     # High-spec tier (>= 24 GB RAM or >= 8 GB VRAM)
│   ├── Qwen3-14B-Q4_K_M.gguf          # High-spec tier
│   └── embeddings/                    # Offline embedding models (nomic-embed-text GGUF / fastembed ONNX)
├── backend/                   # FastAPI + Hardware Router + Hybrid RAG Engine
│   ├── config.py
│   ├── hardware_router.py
│   ├── rag_engine.py
│   ├── main.py
│   └── requirements.txt
├── frontend/                  # Self-contained offline single-page Web UI (no external CDNs)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── study_materials/           # Drop textbooks, lecture notes, PDFs, .txt, .md here
├── vector_store/              # Persistent FAISS / ChromaDB + NumPy + BM25 index + manifest.json
├── data/                      # Strictly USB-contained runtime state (zero host writes)
│   ├── chats/                 # Saved study sessions (JSON)
│   ├── cache/                 # Redirected PYCACHE, HF_HOME, XDG_CACHE_HOME
│   ├── tmp/                   # Redirected TEMP / TMP / TMPDIR
│   └── logs/                  # backend.log, llama_server.log
└── tests/
    └── test_tutor.py
```

## Key Engineering Highlights

1. **Zero Leftover Host Footprint**: `start_win.bat`, `start_linux_mac.sh`, and `backend/config.py` (`enforce_usb_isolation()`) override `TEMP`, `TMP`, `TMPDIR`, `XDG_CACHE_HOME`, `HF_HOME`, `FASTEMBED_CACHE_PATH`, `PYTHONPYCACHEPREFIX`, and `PYTHONNOUSERSITE=1` before any libraries load.
2. **USB 3.2 exFAT I/O Optimization**: `hardware_router.py` launches `llama-server` with `--mmap --no-mlock`, avoiding unnecessary host RAM duplication while leveraging sequential USB 3.2 read speeds and OS page cache.
3. **Dynamic Hardware Routing**: Inspects RAM, physical/logical CPU cores, AVX2/AVX-512/NEON flags, NVIDIA VRAM (`nvidia-smi`), Apple Silicon Metal unified memory, and Vulkan/DRM GPUs to pick the ideal model tier (`low` / `mid` / `high`) and `-t` / `-ngl` / `-c` flags automatically, with a live manual switcher dropdown in the UI.
4. **Zero-Hallucination Study Mode**: Extracts PDFs page-by-page (`PyMuPDF` primary, `pypdf` fallback), tracks `(source, chapter, page)` metadata, combines dense embeddings + `BM25Okapi` via Reciprocal Rank Fusion (RRF), enforces `temperature=0.1`, and refuses to guess when evidence is absent from `/study_materials`.

5. 
