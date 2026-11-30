# Binaries Directory (`/bin`)

Place portable, zero-install `llama.cpp` (`llama-server`) and standalone Python
runtimes inside the platform subfolder matching each target host OS:

- `win-x64/`
  - `llama-server.exe` (+ `ggml-*.dll`, `llama.dll` from the `llama.cpp` Windows x64 Vulkan/AVX2 release)
  - `python/` (Windows Embeddable Python 3.12+ with `pip` packages installed into `Lib/site-packages`)
- `linux-x64/`
  - `llama-server` (+ `.so` shared libs from `llama.cpp` Ubuntu/Linux x64 release)
  - `python/` (Relocatable `python-build-standalone` runtime with dependencies)
- `macos-arm64/`
  - `llama-server` (Apple Silicon Metal build from `llama.cpp` macOS arm64 release)
  - `python/` (Relocatable `python-build-standalone` arm64 runtime)
- `macos-x64/`
  - `llama-server` (Intel macOS x64 build)
  - `python/` (Relocatable `python-build-standalone` x64 runtime)

Tip: Run `python setup_usb.py --help` on a connected machine to stage binaries and models onto your USB drive automatically.
