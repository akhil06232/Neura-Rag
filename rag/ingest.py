from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, INDEX_DIR


_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def load_pdfs(paths: Iterable[Path]):
    docs = []
    for p in paths:
        loader = PyPDFLoader(str(p))
        for d in loader.load():
            d.metadata["source"] = p.name
            docs.append(d)
    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_index(pdf_paths: list[Path], persist: bool = True) -> FAISS:
    t0 = time.time()
    docs = load_pdfs(pdf_paths)
    chunks = chunk_documents(docs)
    if not chunks:
        raise ValueError("No text extracted from provided PDFs.")
    vs = FAISS.from_documents(chunks, get_embeddings())
    if persist:
        vs.save_local(str(INDEX_DIR))
    print(f"[ingest] {len(pdf_paths)} pdf -> {len(chunks)} chunks in {time.time()-t0:.1f}s")
    return vs


def load_index() -> FAISS | None:
    idx_file = INDEX_DIR / "index.faiss"
    if not idx_file.exists():
        return None
    return FAISS.load_local(
        str(INDEX_DIR),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


if __name__ == "__main__":
    import sys
    from config import DATA_DIR

    args = sys.argv[1:]
    pdfs = [Path(a) for a in args] if args else sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found. Drop files into {DATA_DIR} or pass paths.")
        sys.exit(1)
    build_index(pdfs)
