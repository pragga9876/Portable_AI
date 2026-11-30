#!/usr/bin/env sh
# ============================================================================
# Portable Local AI Tutor - Zero-Install Linux & macOS USB Launcher
# Zero leftover footprint: all temp files, caches, vectors & chats stay on USB
# ============================================================================

set -eu

USB_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
TUTOR_PORT="${TUTOR_PORT:-8420}"
TUTOR_URL="http://127.0.0.1:${TUTOR_PORT}"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

case "${OS_NAME}:${ARCH_NAME}" in
  Linux:x86_64|Linux:amd64)   PLATFORM_TAG="linux-x64" ;;
  Linux:aarch64|Linux:arm64)  PLATFORM_TAG="linux-arm64" ;;
  Darwin:arm64|Darwin:aarch64) PLATFORM_TAG="macos-arm64" ;;
  Darwin:x86_64)              PLATFORM_TAG="macos-x64" ;;
  *)
    echo "[ERROR] Unsupported platform: ${OS_NAME} ${ARCH_NAME}"
    exit 1
    ;;
esac

# Create USB-only data/cache directories
mkdir -p \
  "${USB_ROOT}/data/tmp" \
  "${USB_ROOT}/data/cache/pycache" \
  "${USB_ROOT}/data/logs" \
  "${USB_ROOT}/study_materials" \
  "${USB_ROOT}/vector_store"

# Redirect all temp/cache paths strictly to USB
export TMP="${USB_ROOT}/data/tmp"
export TEMP="${USB_ROOT}/data/tmp"
export TMPDIR="${USB_ROOT}/data/tmp"
export XDG_CACHE_HOME="${USB_ROOT}/data/cache"
export XDG_DATA_HOME="${USB_ROOT}/data"
export HF_HOME="${USB_ROOT}/data/cache/huggingface"
export TORCH_HOME="${USB_ROOT}/data/cache/torch"
export FASTEMBED_CACHE_PATH="${USB_ROOT}/models/embeddings"
export PYTHONPYCACHEPREFIX="${USB_ROOT}/data/cache/pycache"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export ANONYMIZED_TELEMETRY=False
export DO_NOT_TRACK=1

# Check for Linux exFAT `noexec` mount flag which blocks executing binaries off USB
if [ "${OS_NAME}" = "Linux" ] && command -v findmnt >/dev/null 2>&1; then
  MNT_OPTS="$(findmnt -n -o OPTIONS -T "${USB_ROOT}" 2>/dev/null || true)"
  case ",${MNT_OPTS}," in
    *,noexec,*)
      echo "[WARN] This USB drive is mounted with 'noexec' (${MNT_OPTS})."
      echo "       Run: sudo mount -o remount,exec \"$(findmnt -n -o TARGET -T "${USB_ROOT}")\""
      ;;
  esac
fi

# Ensure bundled binaries are marked executable where filesystem allows
for bin_candidate in \
  "${USB_ROOT}/bin/${PLATFORM_TAG}/llama-server" \
  "${USB_ROOT}/bin/${PLATFORM_TAG}/llamafile" \
  "${USB_ROOT}/bin/${PLATFORM_TAG}/python/bin/python3"
do
  if [ -f "${bin_candidate}" ] && [ ! -x "${bin_candidate}" ]; then
    chmod +x "${bin_candidate}" 2>/dev/null || true
  fi
done

# Locate portable Python runtime
PY_EXE=""
if [ -x "${USB_ROOT}/bin/${PLATFORM_TAG}/python/bin/python3" ]; then
  PY_EXE="${USB_ROOT}/bin/${PLATFORM_TAG}/python/bin/python3"
elif [ -x "${USB_ROOT}/bin/${PLATFORM_TAG}/venv/bin/python3" ]; then
  PY_EXE="${USB_ROOT}/bin/${PLATFORM_TAG}/venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY_EXE="$(command -v python3)"
  echo "[INFO] Portable Python not found in bin/${PLATFORM_TAG}/python; using host python3."
else
  echo "[ERROR] No Python 3 runtime found in bin/${PLATFORM_TAG}/python or PATH."
  exit 1
fi

echo "============================================================================"
echo "  Portable Local AI Tutor (Zero-Footprint USB Edition)"
echo "  Platform : ${PLATFORM_TAG}"
echo "  USB Root : ${USB_ROOT}"
echo "  Python   : ${PY_EXE}"
echo "  Web UI   : ${TUTOR_URL}"
echo "============================================================================"
echo "[INFO] Starting backend... Press Ctrl+C to shut down cleanly before ejecting."

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ""
    echo "[INFO] Stopping Portable AI Tutor (PID ${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

"${PY_EXE}" -B "${USB_ROOT}/backend/main.py" &
SERVER_PID=$!

# Wait for FastAPI health endpoint then launch default browser
i=0
while [ $i -lt 90 ]; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[ERROR] Backend exited prematurely. Check ${USB_ROOT}/data/logs/backend.log"
    exit 1
  fi
  if "${PY_EXE}" -c "import urllib.request; urllib.request.urlopen('${TUTOR_URL}/api/health', timeout=1)" >/dev/null 2>&1; then
    if [ "${OS_NAME}" = "Darwin" ]; then
      open "${TUTOR_URL}" >/dev/null 2>&1 || true
    elif command -v xdg-open >/dev/null 2>&1; then
      xdg-open "${TUTOR_URL}" >/dev/null 2>&1 || true
    fi
    break
  fi
  i=$((i + 1))
  sleep 0.5
done

wait "${SERVER_PID}"
