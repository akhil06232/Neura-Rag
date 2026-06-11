from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

from langchain_community.vectorstores import FAISS

from config import TOP_K
from rag.ingest import load_index


@dataclass
class RetrievedDoc:
    source: str
    page: int | None
    score: float
    text: str


def retrieve(vs: FAISS, query: str, k: int = TOP_K) -> tuple[list[RetrievedDoc], float]:
    t0 = time.time()
    hits = vs.similarity_search_with_score(query, k=k)
    elapsed_ms = (time.time() - t0) * 1000
    docs = [
        RetrievedDoc(
            source=d.metadata.get("source", "?"),
            page=d.metadata.get("page"),
            score=float(s),
            text=d.page_content,
        )
        for d, s in hits
    ]
    return docs, elapsed_ms


def format_context(docs: list[RetrievedDoc]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        tag = f"[{i}] {d.source}" + (f" p.{d.page+1}" if d.page is not None else "")
        parts.append(f"{tag}\n{d.text}")
    return "\n\n---\n\n".join(parts)


def answer(query: str, k: int = TOP_K) -> dict:
    from rag.llm import generate  # lazy: torch/transformers only loaded when generating
    vs = load_index()
    if vs is None:
        raise RuntimeError("FAISS index missing. Ingest documents first.")
    docs, retr_ms = retrieve(vs, query, k=k)
    ctx = format_context(docs)
    t0 = time.time()
    text = generate(query, ctx)
    gen_ms = (time.time() - t0) * 1000
    return {
        "answer": text,
        "sources": docs,
        "retrieval_ms": retr_ms,
        "generation_ms": gen_ms,
    }


def answer_stream(query: str, k: int = TOP_K) -> tuple[Iterator[str], list[RetrievedDoc], float]:
    from rag.llm import stream
    vs = load_index()
    if vs is None:
        raise RuntimeError("FAISS index missing. Ingest documents first.")
    docs, retr_ms = retrieve(vs, query, k=k)
    ctx = format_context(docs)
    return stream(query, ctx), docs, retr_ms
