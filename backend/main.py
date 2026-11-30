"""FastAPI Backend for Zero-Install Portable Local AI Tutor.

Serves the single-page web UI, manages hardware-routed `llama-server` lifecycle,
provides hybrid offline RAG endpoints, and persists all chats & caches strictly
inside the USB drive's `/data` and `/vector_store` directories.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

# Ensure `backend/` is importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    BACKEND_PORT,
    CHATS_DIR,
    FRONTEND_DIR,
    HOST,
    LLM_SERVER_PORT,
    LOGS_DIR,
    STUDY_MATERIALS_DIR,
    SUPPORTED_DOC_EXTENSIONS,
    USB_ROOT,
    enforce_usb_isolation,
)

enforce_usb_isolation()

import httpx  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from hardware_router import InferenceServerManager  # noqa: E402
from rag_engine import (  # noqa: E402
    PortableRAGStore,
    ZERO_HALLUCINATION_FALLBACK,
    build_llm_payload,
    build_rag_messages,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "backend.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("portable_tutor.api")

server_manager = InferenceServerManager()
rag_store = PortableRAGStore()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Portable AI Tutor booting from USB root: %s", USB_ROOT)
    # Start lightweight embedding server first if an embedding GGUF is present
    server_manager.start_embedding_server()
    sync_result = rag_store.sync_directory(force=False)
    logger.info("Study materials synced: %s", sync_result)
    start_res = server_manager.start()
    if not start_res.get("started"):
        logger.warning("LLM server did not auto-start: %s", start_res.get("error"))
    try:
        yield
    finally:
        logger.info("Shutting down inference child processes cleanly...")
        server_manager.stop_all()


app = FastAPI(
    title="Portable Local AI Tutor",
    version="1.0.0",
    lifespan=lifespan,
)


class SwitchModelRequest(BaseModel):
    filename: str = Field(..., min_length=1)


class ReindexRequest(BaseModel):
    force: bool = False


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    chat_id: str | None = None
    study_mode: bool = True
    selected_sources: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=15)


def _safe_chat_path(chat_id: str) -> Path:
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "", chat_id)
    if not clean_id:
        raise HTTPException(status_code=400, detail="Invalid chat_id")
    return CHATS_DIR / f"{clean_id}.json"


def _load_chat(chat_id: str) -> dict[str, Any]:
    path = _safe_chat_path(chat_id)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "chat_id": path.stem,
        "title": "New Study Session",
        "created_at": int(time.time()),
        "updated_at": int(time.time()),
        "messages": [],
    }


def _save_chat(chat_data: dict[str, Any]) -> None:
    chat_data["updated_at"] = int(time.time())
    path = _safe_chat_path(chat_data["chat_id"])
    path.write_text(json.dumps(chat_data, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    status = server_manager.status()
    return {
        "status": "ok",
        "usb_root": str(USB_ROOT),
        "llm_running": status["running"],
        "active_model": status["active_model"],
        "last_error": status["last_error"],
        "indexed_documents": len(rag_store.manifest),
        "indexed_chunks": len(rag_store.chunks),
        "vector_backend": rag_store.vector_backend,
        "embed_backend": rag_store.embedder.backend_name,
    }


@app.get("/api/hardware")
def api_hardware() -> dict[str, Any]:
    return server_manager.status()


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    models = server_manager.refresh_catalog()
    return {
        "active_model": server_manager.active_model.to_dict()
        if server_manager.active_model
        else None,
        "running": server_manager.is_running(),
        "last_error": server_manager.last_error,
        "hardware_tier": server_manager.hardware.tier,
        "models": [m.to_dict() for m in models],
    }


@app.post("/api/models/switch")
def api_switch_model(req: SwitchModelRequest) -> dict[str, Any]:
    res = server_manager.start(model_filename=req.filename)
    if not res.get("started"):
        raise HTTPException(status_code=400, detail=res.get("error", "Failed to switch model"))
    return res


@app.get("/api/documents")
def api_list_documents() -> dict[str, Any]:
    return {
        "study_dir": str(STUDY_MATERIALS_DIR),
        "documents": rag_store.list_documents(),
        "total_chunks": len(rag_store.chunks),
        "vector_backend": rag_store.vector_backend,
        "embed_backend": rag_store.embedder.backend_name,
    }


@app.post("/api/documents/upload")
async def api_upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_DOC_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(SUPPORTED_DOC_EXTENSIONS)}",
        )

    STUDY_MATERIALS_DIR.mkdir(parents=True, exist_ok=True)
    dest = STUDY_MATERIALS_DIR / safe_name

    # Stream directly to USB drive in 1 MB chunks (zero host temp file)
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)

    sync_res = rag_store.sync_directory(force=False)
    return {
        "uploaded": safe_name,
        "sync": sync_res,
        "documents": rag_store.list_documents(),
    }


@app.post("/api/documents/reindex")
def api_reindex_documents(req: ReindexRequest) -> dict[str, Any]:
    sync_res = rag_store.sync_directory(force=req.force)
    return {
        "sync": sync_res,
        "documents": rag_store.list_documents(),
    }


@app.delete("/api/documents/{filename}")
def api_delete_document(filename: str) -> dict[str, Any]:
    deleted = rag_store.delete_document(filename)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
    return {
        "deleted": Path(filename).name,
        "documents": rag_store.list_documents(),
    }


@app.get("/api/chats")
def api_list_chats() -> dict[str, Any]:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in CHATS_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "chat_id": data.get("chat_id", p.stem),
                    "title": data.get("title", "Study Session"),
                    "updated_at": data.get("updated_at", 0),
                    "message_count": len(data.get("messages", [])),
                }
            )
        except Exception:
            continue
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return {"chats": items}


@app.get("/api/chats/{chat_id}")
def api_get_chat(chat_id: str) -> dict[str, Any]:
    path = _safe_chat_path(chat_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chat session not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.delete("/api/chats/{chat_id}")
def api_delete_chat(chat_id: str) -> dict[str, Any]:
    path = _safe_chat_path(chat_id)
    if path.exists():
        path.unlink()
    return {"deleted": path.stem}


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> StreamingResponse:
    chat_id = req.chat_id or uuid.uuid4().hex[:12]
    chat_data = _load_chat(chat_id)
    if not chat_data["messages"]:
        chat_data["title"] = req.query.strip()[:52] + ("..." if len(req.query) > 52 else "")

    retrieved = rag_store.retrieve(
        query=req.query,
        top_k=req.top_k,
        selected_sources=req.selected_sources,
    )
    citations = [item.to_citation_dict(i + 1) for i, item in enumerate(retrieved)]
    messages, has_evidence = build_rag_messages(
        query=req.query,
        retrieved=retrieved,
        history=chat_data["messages"],
        study_mode=req.study_mode,
    )

    async def event_stream() -> AsyncGenerator[str, None]:
        yield _sse_event(
            "meta",
            {
                "chat_id": chat_id,
                "study_mode": req.study_mode,
                "has_evidence": has_evidence,
                "citations": citations,
            },
        )

        # Zero-hallucination guard when Study Mode is active and no materials match
        if req.study_mode and (not rag_store.chunks or not has_evidence):
            refusal = ZERO_HALLUCINATION_FALLBACK
            yield _sse_event("token", {"text": refusal})
            chat_data["messages"].append({"role": "user", "content": req.query})
            chat_data["messages"].append(
                {"role": "assistant", "content": refusal, "citations": citations}
            )
            _save_chat(chat_data)
            yield _sse_event("done", {"chat_id": chat_id, "grounded": True})
            return

        if not server_manager.is_running():
            err_msg = (
                server_manager.last_error
                or "Inference server is not running. Verify `/bin` and `/models` on the USB drive."
            )
            yield _sse_event("error", {"message": err_msg})
            return

        payload = build_llm_payload(messages=messages, stream=True, study_mode=req.study_mode)
        url = f"http://{HOST}:{LLM_SERVER_PORT}/v1/chat/completions"
        full_reply: list[str] = []

        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        yield _sse_event(
                            "error",
                            {"message": f"llama-server error ({resp.status_code}): {body.decode('utf-8', 'ignore')}"},
                        )
                        return

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        delta = (
                            chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if delta:
                            full_reply.append(delta)
                            yield _sse_event("token", {"text": delta})
        except Exception as exc:
            yield _sse_event("error", {"message": f"Inference stream failed: {exc}"})
            return

        assistant_text = "".join(full_reply).strip()
        chat_data["messages"].append({"role": "user", "content": req.query})
        chat_data["messages"].append(
            {"role": "assistant", "content": assistant_text, "citations": citations}
        )
        _save_chat(chat_data)
        yield _sse_event("done", {"chat_id": chat_id, "grounded": req.study_mode})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=HOST,
        port=BACKEND_PORT,
        log_level="info",
    )
