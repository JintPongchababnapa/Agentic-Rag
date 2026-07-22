"""Chunking, embedding, and semantic search over knowledge_base.txt.

This module is the RAG mechanism. It is intentionally self-contained and needs
no LLM / API key: chunking is plain Python, embeddings come from a local
sentence-transformers model, and search is cosine similarity in numpy.

`search_kb` (plain function) can be imported and called directly for testing.
`search_kb_tool` is the same logic wrapped as an OpenAI Agents SDK function tool,
for the Data Retriever agent to call.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents import function_tool

from src.agent.state import Snippet

# repo_root/data/raw/knowledge_base.txt  (this file lives at src/rag/retriever.py)
KB_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "knowledge_base.txt"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass
class Chunk:
    """One retrievable unit: a section from knowledge_base.txt."""

    section: str
    text: str
    source_line: int


def load_chunks(kb_path: Path = KB_PATH) -> list[Chunk]:
    """Split knowledge_base.txt into section-level chunks.

    The KB uses Markdown-ish `## Section Title` headings. Each chunk is the
    heading plus its body paragraph(s), which keeps related sentences (e.g. a
    whole player profile or a whole match report) together for retrieval,
    rather than splitting mid-thought.
    """
    raw = kb_path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    chunks: list[Chunk] = []
    current_section: str | None = None
    current_lines: list[str] = []
    current_start_line = 0

    def flush() -> None:
        if current_section is None:
            return
        body = "\n".join(current_lines).strip()
        if not body:
            return
        chunks.append(
            Chunk(
                section=current_section,
                text=f"{current_section}\n{body}",
                source_line=current_start_line,
            )
        )

    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("## "):
            flush()
            current_section = stripped[3:].strip()
            current_lines = []
            current_start_line = i
        elif stripped.startswith("# "):
            # Top-level document title - not a retrievable chunk.
            continue
        else:
            current_lines.append(line)
    flush()

    return chunks


# --- Embedding model: loaded once, lazily, and reused for every query. ---

_model_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


class KnowledgeBaseIndex:
    """Chunks + their embeddings, held in memory for cosine-similarity search."""

    def __init__(self, kb_path: Path = KB_PATH):
        self.chunks = load_chunks(kb_path)
        if not self.chunks:
            raise ValueError(f"No chunks parsed from {kb_path}. Check the file format.")

        model = _get_model()
        embeddings = model.encode(
            [c.text for c in self.chunks],
            normalize_embeddings=True,  # so dot product == cosine similarity
            show_progress_bar=False,
        )
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

    def search(self, query: str, k: int = 4) -> list[Snippet]:
        model = _get_model()
        q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        scores = self.embeddings @ q_emb  # cosine similarity (both are L2-normalized)
        k = max(1, min(k, len(self.chunks)))
        top_idx = np.argsort(-scores)[:k]

        return [
            Snippet(
                text=self.chunks[i].text,
                score=float(scores[i]),
                source_line=self.chunks[i].source_line,
                section=self.chunks[i].section,
            )
            for i in top_idx
        ]


_index: KnowledgeBaseIndex | None = None
_index_lock = threading.Lock()


def get_index() -> KnowledgeBaseIndex:
    """Lazily build (once) and return the process-wide knowledge base index."""
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:
                _index = KnowledgeBaseIndex()
    return _index


def search_kb(query: str, k: int = 4) -> list[Snippet]:
    """Semantic search over the football knowledge base.

    Embeds `query` with the same local sentence-transformers model used to
    index the knowledge base, scores every chunk by cosine similarity, and
    returns the top `k` as `Snippet` objects (text, score, section, source_line).

    This is plain Python - no agent runtime and no API key required, so it can
    be imported and exercised directly (see the __main__ block below).
    """
    return get_index().search(query, k)


# The same retrieval logic, exposed as an OpenAI Agents SDK function tool for
# the Data Retriever agent to call.
search_kb_tool = function_tool(search_kb)


if __name__ == "__main__":
    # Standalone retrieval smoke test - no LLM / API key needed.
    test_queries = [
        "Messi playing style",
        "2005 Champions League final",
        "Liverpool Manchester United rivalry",
    ]
    for q in test_queries:
        print(f"\n=== Query: {q!r} ===")
        for snip in search_kb(q, k=3):
            preview = snip.text.replace("\n", " ")[:140]
            print(f"  [{snip.score:.3f}] (line {snip.source_line}) {snip.section}: {preview}...")
