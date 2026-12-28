"""Azure embeddings + FAISS retrieval."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings

load_dotenv()

DEFAULT_CACHE_DIR = ".faiss_cache"


def get_embeddings() -> AzureOpenAIEmbeddings:
    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        azure_deployment=os.getenv("OPENAI_EMBEDDING_DEPLOYMENT"),
        api_version="2024-12-01-preview",
        chunk_size=16,
    )


def _chunks_to_documents(chunks: list[dict]) -> list[Document]:
    return [
        Document(page_content=chunk["text"], metadata=dict(chunk.get("metadata", {})))
        for chunk in chunks
    ]


def build_index(chunks: list[dict], cache_dir: str = DEFAULT_CACHE_DIR):
    embeddings = get_embeddings()
    store = FAISS.from_documents(_chunks_to_documents(chunks), embeddings)
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    return store


def load_or_build_index(chunks: list[dict], cache_dir: str = DEFAULT_CACHE_DIR):
    embeddings = get_embeddings()
    path = Path(cache_dir)
    if (path / "index.faiss").exists():
        return FAISS.load_local(
            str(path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return build_index(chunks, cache_dir)


def retrieve(store, query: str, k: int = 5) -> list[dict]:
    hits = store.similarity_search_with_score(query, k=k)
    retrieved: list[dict] = []
    for rank, (doc, score) in enumerate(hits, start=1):
        retrieved.append(
            {
                "text": doc.page_content,
                "metadata": dict(doc.metadata),
                "score": float(score),
                "rank": rank,
            }
        )
    return retrieved


def format_evidence_block(retrieved: list[dict]) -> str:
    lines = ["RETRIEVED RESUME EVIDENCE:", ""]
    for item in retrieved:
        meta = item.get("metadata", {})
        lines.append(
            f'[{item["rank"]}] Section: {meta.get("section", "unknown")} | '
            f'Title: {meta.get("title", "Untitled")}'
        )
        lines.append(f'"{item["text"].strip()}"')
        lines.append("")
    return "\n".join(lines).strip()


def format_all_chunks_summary(chunks: list[dict]) -> str:
    lines = [
        "RESUME SECTION INDEX (for targeting edits — do not invent beyond evidence):",
        "",
    ]
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        preview = chunk["text"].strip().replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:117] + "..."
        lines.append(
            f"- Chunk {i} | {meta.get('section', '?')} | "
            f"{meta.get('title', 'Untitled')}: {preview}"
        )
    return "\n".join(lines)
