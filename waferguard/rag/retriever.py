"""Hybrid SOP & 8D RAG Retriever: FAISS IndexFlatIP + BM25 (PRD Sec 3.1 & Week 3)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from waferguard.config import get_settings

EMBED_MODEL = "all-MiniLM-L6-v2"


class HybridSOPRetriever:
    """Combines L2-normalised dense FAISS cosine search with BM25 lexical matching."""

    def __init__(self, index_dir: Path | None = None) -> None:
        settings = get_settings()
        self.index_dir = index_dir or (settings.artifacts_dir / "index")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks: list[dict[str, Any]] = []
        self.faiss_index: Any = None
        self.bm25: BM25Okapi | None = None
        self._embedder: SentenceTransformer | None = None

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def build_and_save(self, corpus_path: Path | None = None) -> int:
        """Chunk fab_8d_manuals.json by section, build FAISS + BM25, and persist."""
        settings = get_settings()
        src = corpus_path or (settings.data_sop_dir / "fab_8d_manuals.json")
        docs = json.loads(src.read_text(encoding="utf-8"))

        chunks: list[dict[str, Any]] = []
        for doc in docs:
            for sec in doc["sections"]:
                chunks.append(
                    {
                        "doc_id": sec["section_id"],
                        "parent_doc_id": doc["doc_id"],
                        "doc_type": doc["doc_type"],
                        "module": doc["module"],
                        "title": doc["title"],
                        "text": sec["text"],
                        "signatures": sec.get("signatures", []),
                        "sensors": sec.get("sensors", []),
                        "actions": sec.get("actions", []),
                    }
                )

        texts = [f"{c['doc_id']} {c['module']} {c['title']} {c['text']}" for c in chunks]
        embedder = self._get_embedder()
        vecs = embedder.encode(texts, normalize_embeddings=True).astype(np.float32)

        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)

        faiss.write_index(index, str(self.index_dir / "sop_faiss.index"))
        (self.index_dir / "sop_chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")

        self.chunks = chunks
        self.faiss_index = index
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])
        return len(chunks)

    def load(self) -> None:
        """Load persisted FAISS index and chunk metadata."""
        self.chunks = json.loads((self.index_dir / "sop_chunks.json").read_text(encoding="utf-8"))
        self.faiss_index = faiss.read_index(str(self.index_dir / "sop_faiss.index"))
        texts = [f"{c['doc_id']} {c['module']} {c['title']} {c['text']}" for c in self.chunks]
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])

    def valid_doc_ids(self) -> set[str]:
        """Return all valid section and parent doc IDs for citation verification."""
        if not self.chunks:
            self.load()
        ids: set[str] = set()
        for c in self.chunks:
            ids.add(str(c["doc_id"]))
            ids.add(str(c["parent_doc_id"]))
        return ids

    def search(
        self, query: str, module: str | None = None, signature: str | None = None, k: int = 4
    ) -> tuple[list[dict[str, Any]], float]:
        """Hybrid dense + BM25 search with module/signature metadata boosting."""
        if self.faiss_index is None or self.bm25 is None:
            self.load()
        embedder = self._get_embedder()

        t0 = time.perf_counter()
        q_vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        dense_scores, dense_ids = self.faiss_index.search(q_vec, len(self.chunks))
        dense_map = {int(i): float(s) for i, s in zip(dense_ids[0], dense_scores[0])}

        bm25_raw = self.bm25.get_scores(query.lower().split())
        bm25_max = float(np.max(bm25_raw)) if np.max(bm25_raw) > 0 else 1.0

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, ch in enumerate(self.chunks):
            d_s = dense_map.get(idx, 0.0)
            b_s = float(bm25_raw[idx] / bm25_max)
            score = 0.65 * d_s + 0.35 * b_s
            if module and ch["module"] == module:
                score += 0.15
            if signature and signature in ch.get("signatures", []):
                score += 0.15
            scored.append((score, ch))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [
            {
                "doc_id": ch["doc_id"],
                "parent_doc_id": ch["parent_doc_id"],
                "module": ch["module"],
                "score": round(float(sc), 4),
                "text": ch["text"],
                "actions": ch.get("actions", []),
            }
            for sc, ch in scored[:k]
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, latency_ms


if __name__ == "__main__":
    retriever = HybridSOPRetriever()
    n = retriever.build_and_save()
    hits, ms = retriever.search("edge ring after poly etch RF instability", module="ETCH", signature="Edge-Ring", k=4)
    print(f"[OK] Indexed {n} SOP/8D sections | Sample query latency: {ms} ms")
    for h in hits:
        print(f"  - {h['doc_id']} (score={h['score']}): {h['text'][:85]}...")