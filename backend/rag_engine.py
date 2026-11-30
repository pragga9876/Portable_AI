"""Offline Hybrid RAG Engine for Zero-Hallucination Student Study Mode.

Features:
- Page-by-page PDF extraction (`PyMuPDF` primary, `pypdf` fallback) plus `.txt`/`.md`.
- Chapter / section heading detection and strict `(source, chapter, page)` metadata.
- Incremental SHA-256 manifest indexing so unchanged textbooks load instantaneously.
- Pluggable offline embeddings (`fastembed` ONNX -> `llama-server` GGUF -> hashing fallback).
- Hybrid retrieval combining dense vector search (FAISS / ChromaDB / NumPy) + BM25Okapi via RRF.
- Strict `temperature=0.1` prompt injection with inline page citations and refusal gating.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from config import (
    EMBEDDINGS_DIR,
    EMBED_SERVER_PORT,
    HOST,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_MIN_RELEVANCE_SCORE,
    RAG_REPEAT_PENALTY,
    RAG_TEMPERATURE,
    RAG_TOP_K,
    RAG_TOP_P,
    STUDY_MATERIALS_DIR,
    SUPPORTED_DOC_EXTENSIONS,
    VECTOR_STORE_DIR,
)

logger = logging.getLogger("portable_tutor.rag")

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    faiss = None

try:
    import chromadb  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    chromadb = None

try:
    from fastembed import TextEmbedding  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    TextEmbedding = None


CHAPTER_REGEX = re.compile(
    r"^(?:chapter|unit|module|part|section)\s+(?:\d+|[ivxlcdm]+)(?:\.\d+)*\s*[:.\-–]?\s*.*$",
    re.IGNORECASE,
)
WORD_REGEX = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)?", re.IGNORECASE)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "had", "has", "have", "he", "her", "his", "how", "i", "in", "is", "it",
        "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
        "there", "these", "they", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    chapter: str
    page: int
    chunk_index: int
    text: str
    file_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    rrf_score: float
    dense_score: float
    bm25_score: float

    def to_citation_dict(self, rank: int) -> dict[str, Any]:
        snippet = self.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:257].rstrip() + "..."
        return {
            "rank": rank,
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "chapter": self.chunk.chapter,
            "page": self.chunk.page,
            "score": round(self.rrf_score, 4),
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "snippet": snippet,
        }


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer filtering common English stopwords."""
    tokens = [t.lower() for t in WORD_REGEX.findall(text)]
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    """Self-contained BM25Okapi lexical retriever with zero host dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freqs: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.avg_dl: float = 0.0

    def build(self, texts: list[str]) -> None:
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        n_docs = len(self.doc_tokens)
        if n_docs == 0:
            self.idf = {}
            self.avg_dl = 0.0
            return

        self.avg_dl = sum(len(t) for t in self.doc_tokens) / n_docs
        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            df.update(counts.keys())

        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        if not self.doc_tokens:
            return np.zeros(0, dtype=np.float32)

        q_tokens = tokenize(query)
        scores = np.zeros(len(self.doc_tokens), dtype=np.float32)
        if not q_tokens or self.avg_dl <= 0:
            return scores

        for idx, (toks, freqs) in enumerate(zip(self.doc_tokens, self.doc_freqs)):
            dl = len(toks)
            if dl == 0:
                continue
            norm_dl = 1.0 - self.b + self.b * (dl / self.avg_dl)
            score = 0.0
            for qt in q_tokens:
                if qt not in freqs:
                    continue
                tf = freqs[qt]
                idf = self.idf.get(qt, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_dl)
            scores[idx] = score
        return scores


class LocalEmbedder:
    """Offline embedding provider cached strictly on the USB drive."""

    def __init__(self, embed_port: int = EMBED_SERVER_PORT) -> None:
        self.embed_port = embed_port
        self.backend_name: str = "uninitialized"
        self.dim: int = 384
        self._fastembed_model: Any = None
        self._lock = threading.Lock()

    def _init_fastembed(self) -> bool:
        if TextEmbedding is None:
            return False
        try:
            EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
            self._fastembed_model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5",
                cache_dir=str(EMBEDDINGS_DIR),
                local_files_only=self._has_cached_fastembed(),
            )
            self.backend_name = "fastembed:BAAI/bge-small-en-v1.5"
            self.dim = 384
            return True
        except Exception as exc:
            logger.info("fastembed unavailable locally (%s); checking fallbacks.", exc)
            return False

    @staticmethod
    def _has_cached_fastembed() -> bool:
        if not EMBEDDINGS_DIR.exists():
            return False
        return any(EMBEDDINGS_DIR.rglob("*.onnx"))

    def _llama_embed_available(self) -> bool:
        try:
            r = httpx.get(f"http://{HOST}:{self.embed_port}/health", timeout=0.8)
            return r.status_code == 200
        except Exception:
            return False

    def _embed_via_llama_server(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        batch_size = 16
        url = f"http://{HOST}:{self.embed_port}/v1/embeddings"
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = httpx.post(url, json={"input": batch}, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = arr.shape[1]
        return _l2_normalize(arr)

    def _embed_hashed_projection(self, texts: list[str]) -> np.ndarray:
        """Deterministic 384-d feature hashing fallback when no neural embedder is staged."""
        dim = 384
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            for tok in tokens:
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % dim
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                mat[row, idx] += sign
            # Add character 4-grams for morphological/technical term matching
            lower = re.sub(r"\s+", " ", text.lower())
            for i in range(max(0, len(lower) - 3)):
                gram = lower[i : i + 4]
                h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).hexdigest(), 16)
                mat[row, h % dim] += 0.35 if ((h >> 8) & 1) == 0 else -0.35
        self.dim = dim
        return _l2_normalize(mat)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        with self._lock:
            if self._fastembed_model is not None or (
                self.backend_name == "uninitialized" and self._init_fastembed()
            ):
                vecs = list(self._fastembed_model.embed(texts))
                arr = np.asarray(vecs, dtype=np.float32)
                self.dim = arr.shape[1]
                return _l2_normalize(arr)

            if self._llama_embed_available():
                try:
                    self.backend_name = "llama-server:gguf-embeddings"
                    return self._embed_via_llama_server(texts)
                except Exception as exc:
                    logger.warning("llama-server embedding failed (%s); falling back.", exc)

            self.backend_name = "hashed-ngram-fallback"
            return self._embed_hashed_projection(texts)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def _compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _detect_heading_in_text(text: str, current_chapter: str) -> str:
    for line in text.splitlines()[:12]:
        stripped = line.strip()
        if not stripped or len(stripped) > 110:
            continue
        if CHAPTER_REGEX.match(stripped):
            return stripped
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                return heading
    return current_chapter


def extract_pages(file_path: Path) -> list[tuple[int, str, str]]:
    """Extract `(page_number, chapter_heading, text)` tuples from PDF, TXT, or MD."""
    ext = file_path.suffix.lower()
    pages: list[tuple[int, str, str]] = []
    current_chapter = "General / Introduction"

    if ext == ".pdf":
        if fitz is not None:
            with fitz.open(file_path) as doc:
                for idx, page in enumerate(doc, start=1):
                    # Inspect blocks for largest font lines to detect chapter headers
                    text = page.get_text("text") or ""
                    try:
                        page_dict = page.get_text("dict")
                        max_span_size = 0.0
                        candidate_title = ""
                        for block in page_dict.get("blocks", []):
                            for line in block.get("lines", []):
                                line_text = "".join(
                                    s.get("text", "") for s in line.get("spans", [])
                                ).strip()
                                line_size = max(
                                    (s.get("size", 0.0) for s in line.get("spans", [])),
                                    default=0.0,
                                )
                                if (
                                    line_text
                                    and 4 <= len(line_text) <= 95
                                    and line_size >= max_span_size
                                    and line_size >= 14.5
                                ):
                                    max_span_size = line_size
                                    candidate_title = line_text
                        if candidate_title and (
                            CHAPTER_REGEX.match(candidate_title) or max_span_size >= 16.5
                        ):
                            current_chapter = candidate_title
                    except Exception:
                        pass

                    current_chapter = _detect_heading_in_text(text, current_chapter)
                    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
                    if cleaned:
                        pages.append((idx, current_chapter, cleaned))
            return pages

        if PdfReader is not None:
            reader = PdfReader(str(file_path))
            for idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                current_chapter = _detect_heading_in_text(text, current_chapter)
                cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
                if cleaned:
                    pages.append((idx, current_chapter, cleaned))
            return pages

        raise RuntimeError(
            "Neither PyMuPDF (`fitz`) nor `pypdf` is installed to extract PDF text."
        )

    # Plaintext / Markdown study notes
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    virtual_page = 1
    buf: list[str] = []
    buf_len = 0
    for para in paragraphs:
        detected = _detect_heading_in_text(para, current_chapter)
        if detected != current_chapter and buf:
            pages.append((virtual_page, current_chapter, "\n\n".join(buf)))
            virtual_page += 1
            buf = []
            buf_len = 0
        current_chapter = detected
        buf.append(para)
        buf_len += len(para)
        if buf_len >= 2200:
            pages.append((virtual_page, current_chapter, "\n\n".join(buf)))
            virtual_page += 1
            buf = []
            buf_len = 0
    if buf:
        pages.append((virtual_page, current_chapter, "\n\n".join(buf)))
    return pages


def _split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sentence-aware sliding window chunker preserving exact page boundary."""
    if len(text) <= chunk_size:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > chunk_size:
            # Flush buffer first, then hard-split oversized block
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            step = max(100, chunk_size - overlap)
            for start in range(0, len(sent), step):
                piece = sent[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        if current_len + len(sent) + 1 > chunk_size and current:
            joined = " ".join(current)
            chunks.append(joined)
            # Carry tail sentences for overlap
            tail: list[str] = []
            tail_len = 0
            for prev_sent in reversed(current):
                if tail_len + len(prev_sent) + 1 > overlap:
                    break
                tail.insert(0, prev_sent)
                tail_len += len(prev_sent) + 1
            current = tail
            current_len = tail_len

        current.append(sent)
        current_len += len(sent) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(
    file_path: Path,
    chunk_size: int = RAG_CHUNK_SIZE,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> tuple[list[DocumentChunk], int, str]:
    """Extract and chunk a study document. Returns (chunks, page_count, file_hash)."""
    file_hash = _compute_file_hash(file_path)
    pages = extract_pages(file_path)
    chunks: list[DocumentChunk] = []

    for page_num, chapter, page_text in pages:
        for idx, piece in enumerate(_split_into_chunks(page_text, chunk_size, overlap)):
            cid = hashlib.sha1(
                f"{file_path.name}:{file_hash[:12]}:{page_num}:{idx}".encode("utf-8")
            ).hexdigest()[:16]
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    source=file_path.name,
                    chapter=chapter,
                    page=page_num,
                    chunk_index=idx,
                    text=piece,
                    file_hash=file_hash,
                )
            )
    return chunks, len(pages), file_hash


class PortableRAGStore:
    """Persistent USB-only hybrid vector + BM25 index stored in `/vector_store`."""

    def __init__(
        self,
        study_dir: Path = STUDY_MATERIALS_DIR,
        vector_dir: Path = VECTOR_STORE_DIR,
    ) -> None:
        self.study_dir = study_dir
        self.vector_dir = vector_dir
        self.manifest_path = vector_dir / "manifest.json"
        self.chunks_path = vector_dir / "chunks.json"
        self.vectors_path = vector_dir / "vectors.npy"
        self.faiss_path = vector_dir / "index.faiss"

        self._lock = threading.RLock()
        self.embedder = LocalEmbedder()
        self.bm25 = BM25Index()
        self.chunks: list[DocumentChunk] = []
        self.vectors: np.ndarray = np.zeros((0, 384), dtype=np.float32)
        self.manifest: dict[str, dict[str, Any]] = {}
        self._faiss_index: Any = None
        self._chroma_collection: Any = None
        self.vector_backend: str = "numpy"

        self.study_dir.mkdir(parents=True, exist_ok=True)
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self._load_persisted()

    def _init_chroma_if_available(self) -> None:
        if chromadb is None or faiss is not None:
            return
        try:
            client = chromadb.PersistentClient(path=str(self.vector_dir / "chroma"))
            self._chroma_collection = client.get_or_create_collection(
                name="study_materials",
                metadata={"hnsw:space": "cosine"},
            )
            self.vector_backend = "chromadb"
        except Exception as exc:
            logger.debug("ChromaDB unavailable (%s); using NumPy vector store.", exc)

    def _load_persisted(self) -> None:
        with self._lock:
            if self.manifest_path.exists():
                try:
                    self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    self.manifest = {}

            if self.chunks_path.exists():
                try:
                    raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                    self.chunks = [DocumentChunk(**c) for c in raw_chunks]
                except Exception:
                    self.chunks = []

            if self.vectors_path.exists() and self.chunks:
                try:
                    self.vectors = np.load(self.vectors_path)
                except Exception:
                    self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)

            if len(self.vectors) != len(self.chunks):
                self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)

            self.bm25.build([c.text for c in self.chunks])
            self._rebuild_vector_accelerator()

    def _rebuild_vector_accelerator(self) -> None:
        if faiss is not None and len(self.vectors) > 0:
            dim = self.vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(np.ascontiguousarray(self.vectors, dtype=np.float32))
            self._faiss_index = index
            self.vector_backend = "faiss"
            try:
                faiss.write_index(index, str(self.faiss_path))
            except Exception:
                pass
            return

        self._faiss_index = None
        self._init_chroma_if_available()
        if self._chroma_collection is None:
            self.vector_backend = "numpy"

    def _persist(self) -> None:
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self.manifest, indent=2), encoding="utf-8"
        )
        self.chunks_path.write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(self.vectors_path, self.vectors)

        if self._chroma_collection is not None:
            try:
                existing = self._chroma_collection.get()
                if existing and existing.get("ids"):
                    self._chroma_collection.delete(ids=existing["ids"])
                if self.chunks:
                    self._chroma_collection.add(
                        ids=[c.chunk_id for c in self.chunks],
                        embeddings=self.vectors.tolist(),
                        documents=[c.text for c in self.chunks],
                        metadatas=[
                            {
                                "source": c.source,
                                "chapter": c.chapter,
                                "page": c.page,
                            }
                            for c in self.chunks
                        ],
                    )
            except Exception as exc:
                logger.warning("Failed syncing ChromaDB collection: %s", exc)

        self._rebuild_vector_accelerator()

    def sync_directory(self, force: bool = False) -> dict[str, Any]:
        """Scan `/study_materials` and incrementally index added/changed files."""
        t0 = time.perf_counter()
        with self._lock:
            disk_files = {
                p.name: p
                for p in sorted(self.study_dir.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
            }

            if force:
                self.manifest = {}
                self.chunks = []
                self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)

            # Prune deleted files
            removed = [name for name in list(self.manifest.keys()) if name not in disk_files]
            if removed:
                keep_indices = [i for i, c in enumerate(self.chunks) if c.source not in removed]
                self.chunks = [self.chunks[i] for i in keep_indices]
                if len(self.vectors) > 0:
                    self.vectors = (
                        self.vectors[keep_indices]
                        if keep_indices
                        else np.zeros((0, self.vectors.shape[1]), dtype=np.float32)
                    )
                for name in removed:
                    self.manifest.pop(name, None)

            added_or_updated: list[str] = []
            errors: list[dict[str, str]] = []
            embed_backend_changed = (
                bool(self.manifest)
                and any(
                    meta.get("embed_backend") != self.embedder.backend_name
                    for meta in self.manifest.values()
                )
            )

            for fname, fpath in disk_files.items():
                file_hash = _compute_file_hash(fpath)
                prev = self.manifest.get(fname)
                if (
                    not force
                    and prev is not None
                    and prev.get("file_hash") == file_hash
                    and not embed_backend_changed
                ):
                    continue

                # Remove stale chunks for updated file
                if fname in self.manifest:
                    keep_indices = [i for i, c in enumerate(self.chunks) if c.source != fname]
                    self.chunks = [self.chunks[i] for i in keep_indices]
                    if len(self.vectors) > 0:
                        self.vectors = (
                            self.vectors[keep_indices]
                            if keep_indices
                            else np.zeros((0, self.vectors.shape[1]), dtype=np.float32)
                        )

                try:
                    new_chunks, page_count, file_hash = chunk_document(fpath)
                    if new_chunks:
                        new_vecs = self.embedder.embed([c.text for c in new_chunks])
                        self.chunks.extend(new_chunks)
                        if len(self.vectors) == 0 or self.vectors.shape[1] != new_vecs.shape[1]:
                            self.vectors = new_vecs
                        else:
                            self.vectors = np.vstack([self.vectors, new_vecs])
                    self.manifest[fname] = {
                        "file_hash": file_hash,
                        "size_bytes": fpath.stat().st_size,
                        "pages": page_count,
                        "chunks": len(new_chunks),
                        "indexed_at": int(time.time()),
                        "embed_backend": self.embedder.backend_name,
                    }
                    added_or_updated.append(fname)
                except Exception as exc:
                    logger.exception("Error indexing %s", fname)
                    errors.append({"file": fname, "error": str(exc)})

            if removed or added_or_updated or force:
                self.bm25.build([c.text for c in self.chunks])
                self._persist()

            return {
                "indexed_files": len(self.manifest),
                "total_chunks": len(self.chunks),
                "added_or_updated": added_or_updated,
                "removed": removed,
                "errors": errors,
                "vector_backend": self.vector_backend,
                "embed_backend": self.embedder.backend_name,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            docs: list[dict[str, Any]] = []
            for p in sorted(self.study_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in SUPPORTED_DOC_EXTENSIONS:
                    continue
                meta = self.manifest.get(p.name)
                docs.append(
                    {
                        "filename": p.name,
                        "size_bytes": p.stat().st_size,
                        "extension": p.suffix.lower(),
                        "indexed": meta is not None,
                        "pages": meta.get("pages", 0) if meta else 0,
                        "chunks": meta.get("chunks", 0) if meta else 0,
                        "indexed_at": meta.get("indexed_at") if meta else None,
                    }
                )
            return docs

    def delete_document(self, filename: str) -> bool:
        safe_name = Path(filename).name
        target = self.study_dir / safe_name
        existed = False
        if target.exists() and target.is_file():
            target.unlink()
            existed = True
        self.sync_directory(force=False)
        return existed

    def retrieve(
        self,
        query: str,
        top_k: int = RAG_TOP_K,
        selected_sources: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid dense + BM25 search fused with Reciprocal Rank Fusion (RRF)."""
        with self._lock:
            if not self.chunks or not query.strip():
                return []

            allowed_mask = np.ones(len(self.chunks), dtype=bool)
            if selected_sources:
                allowed_set = {Path(s).name for s in selected_sources}
                allowed_mask = np.array(
                    [c.source in allowed_set for c in self.chunks], dtype=bool
                )
                if not allowed_mask.any():
                    return []

            # 1. Dense semantic similarity
            q_vec = self.embedder.embed([query])
            if len(self.vectors) == len(self.chunks) and self.vectors.shape[1] == q_vec.shape[1]:
                if self._faiss_index is not None and not selected_sources:
                    k_fetch = min(len(self.chunks), top_k * 4)
                    sims, idxs = self._faiss_index.search(q_vec, k_fetch)
                    dense_scores = np.zeros(len(self.chunks), dtype=np.float32)
                    for score, idx in zip(sims[0], idxs[0]):
                        if idx >= 0:
                            dense_scores[idx] = float(score)
                else:
                    dense_scores = (self.vectors @ q_vec[0]).astype(np.float32)
            else:
                dense_scores = np.zeros(len(self.chunks), dtype=np.float32)

            # 2. BM25 lexical similarity
            bm25_scores = self.bm25.score_all(query)

            eligible_indices = np.where(allowed_mask)[0]
            dense_ranked = sorted(
                eligible_indices, key=lambda i: float(dense_scores[i]), reverse=True
            )
            bm25_ranked = sorted(
                eligible_indices, key=lambda i: float(bm25_scores[i]), reverse=True
            )

            rrf_k = 60.0
            rrf_scores: dict[int, float] = {}
            pool_limit = min(len(eligible_indices), top_k * 5)

            for rank, idx in enumerate(dense_ranked[:pool_limit], start=1):
                if dense_scores[idx] > 0:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

            for rank, idx in enumerate(bm25_ranked[:pool_limit], start=1):
                if bm25_scores[idx] > 0:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.15 / (rrf_k + rank)

            # Normalize RRF scores into [0, 1] relative to theoretical max
            max_possible_rrf = (1.0 / (rrf_k + 1)) + (1.15 / (rrf_k + 1))
            ranked_indices = sorted(
                rrf_scores.keys(),
                key=lambda i: (rrf_scores[i], float(dense_scores[i]), float(bm25_scores[i])),
                reverse=True,
            )[:top_k]

            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rrf_score=min(1.0, rrf_scores[idx] / max_possible_rrf),
                    dense_score=float(dense_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                )
                for idx in ranked_indices
            ]


ZERO_HALLUCINATION_FALLBACK = (
    "I cannot find the answer to this in your uploaded books/PDFs. "
    "Please upload the relevant chapter or check another document."
)

STRICT_STUDY_SYSTEM_PROMPT_TEMPLATE = """You are an offline Academic Study Assistant running locally for a student. Your highest priority is factual accuracy grounded strictly in the provided study materials.

### STRICT GROUNDING RULES:
1. **Source-Only Answers:** Answer the student's question using ONLY the facts explicitly stated in the `<retrieved_context>` blocks below. Do NOT use outside knowledge, assumptions, or extrapolations.
2. **Zero Hallucination Fallback:** If the `<retrieved_context>` does not contain enough information to answer the question completely, reply immediately with:
   *"I cannot find the answer to this in your uploaded books/PDFs. Please upload the relevant chapter or check another document."*
   Do NOT attempt to guess or fill in missing details.
3. **Mandatory Inline Citations:** Every claim, definition, or formula you state MUST end with its source filename and page number in brackets, e.g., `[Compiler_Design.pdf, p. 142]`.
4. **Conflict Handling:** If two uploaded documents state different facts, explicitly point out the discrepancy and cite both sources.
5. **Student-Friendly Clarity:** Keep explanations structured, concise, and easy to revise (use bullet points and bold key terms), while preserving exact technical definitions and formulas from the text.

<retrieved_context>
{retrieved_context}
</retrieved_context>"""


GENERAL_TUTOR_SYSTEM_PROMPT_TEMPLATE = """You are a helpful Portable Local AI Tutor. When `<retrieved_context>` is present, prioritize and cite facts inline as `[filename, p. page]`. If answering beyond the excerpts, clearly distinguish general explanation from textbook citations.

<retrieved_context>
{retrieved_context}
</retrieved_context>"""


def build_rag_messages(
    query: str,
    retrieved: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
    study_mode: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Construct strict grounded chat messages and return `(messages, has_sufficient_evidence)`."""
    has_evidence = any(
        r.dense_score >= RAG_MIN_RELEVANCE_SCORE or r.bm25_score >= 0.45
        for r in retrieved
    )

    excerpt_blocks: list[str] = []
    for i, item in enumerate(retrieved, start=1):
        c = item.chunk
        excerpt_blocks.append(
            f"[EXCERPT {i} | Source: {c.source} | Chapter: {c.chapter} | Page: {c.page}]\n{c.text}"
        )

    context_section = "\n\n".join(excerpt_blocks) if excerpt_blocks else "NO RETRIEVED EXCERPTS FOUND."
    template = STRICT_STUDY_SYSTEM_PROMPT_TEMPLATE if study_mode else GENERAL_TUTOR_SYSTEM_PROMPT_TEMPLATE
    system_prompt = template.format(retrieved_context=context_section)

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if history:
        # Keep only the last 4 turns to stay concise within low-spec 4K context windows
        for msg in history[-8:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": query})
    return messages, has_evidence


def build_llm_payload(
    messages: list[dict[str, str]],
    stream: bool = True,
    study_mode: bool = True,
) -> dict[str, Any]:
    """Build deterministic low-temperature OpenAI-compatible payload for `llama-server`."""
    return {
        "messages": messages,
        "temperature": RAG_TEMPERATURE if study_mode else 0.4,
        "top_p": RAG_TOP_P,
        "repeat_penalty": RAG_REPEAT_PENALTY,
        "max_tokens": 1024,
        "stream": stream,
    }
