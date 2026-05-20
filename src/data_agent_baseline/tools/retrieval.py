from __future__ import annotations

from pathlib import Path
from typing import Any

from data_agent_baseline.profiling.doc_index import search_doc_index


def retrieve_context_chunks(
    *,
    context_root: Path,
    query: str,
    max_chunks: int = 8,
    chunk_chars: int = 2400,
) -> dict[str, Any]:
    return search_doc_index(
        context_root,
        query=query,
        max_chunks=max_chunks,
        chunk_chars=chunk_chars,
    )
