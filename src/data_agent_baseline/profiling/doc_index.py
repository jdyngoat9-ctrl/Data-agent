from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {".md", ".txt", ".csv.txt", ".json.txt"}
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True, slots=True)
class DocChunk:
    path: str
    chunk_id: int
    start: int
    end: int
    text: str


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def chunk_text(text: str, *, chunk_chars: int = 2400, overlap_chars: int = 300) -> list[tuple[int, int, str]]:
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        chunks.append((start, end, text[start:end]))
        if end == len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def iter_text_files(context_root: Path) -> list[Path]:
    files = []
    for path in sorted(context_root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES or path.name.lower() == "knowledge.md":
            files.append(path)
    return files


def build_doc_chunks(
    context_root: Path,
    *,
    chunk_chars: int = 2400,
    overlap_chars: int = 300,
) -> list[DocChunk]:
    chunks: list[DocChunk] = []
    for path in iter_text_files(context_root):
        rel_path = path.relative_to(context_root).as_posix()
        text = path.read_text(errors="replace")
        for chunk_id, (start, end, chunk) in enumerate(
            chunk_text(text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        ):
            chunks.append(DocChunk(path=rel_path, chunk_id=chunk_id, start=start, end=end, text=chunk))
    return chunks


def search_doc_index(
    context_root: Path,
    *,
    query: str,
    max_chunks: int = 8,
    chunk_chars: int = 2400,
    overlap_chars: int = 300,
) -> dict[str, Any]:
    query_terms = tokenize(query)
    if not query_terms:
        raise ValueError("query must contain at least one searchable term.")
    chunks = build_doc_chunks(context_root, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    if not chunks:
        return {"query": query, "matches": [], "chunk_count": 0}

    chunk_tokens = [tokenize(chunk.text) for chunk in chunks]
    doc_freq: Counter[str] = Counter()
    for tokens in chunk_tokens:
        doc_freq.update(set(tokens))
    total_chunks = len(chunks)

    scored = []
    for chunk, tokens in zip(chunks, chunk_tokens, strict=True):
        counts = Counter(tokens)
        score = 0.0
        for term in query_terms:
            if counts[term] == 0:
                continue
            idf = math.log((1 + total_chunks) / (1 + doc_freq[term])) + 1.0
            score += counts[term] * idf
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)

    return {
        "query": query,
        "chunk_count": total_chunks,
        "matches": [
            {
                "path": chunk.path,
                "chunk_id": chunk.chunk_id,
                "start": chunk.start,
                "end": chunk.end,
                "score": round(score, 4),
                "snippet": chunk.text,
            }
            for score, chunk in scored[:max_chunks]
        ],
    }
