"""OBJECT 1, the core product: semantic search + link-graph expansion.

No LLM import, call, or dependency anywhere in this file. Fully usable as
standalone semantic search.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable

from .config import Config
from .models import Chunk, RetrievedChunk
from .parser import discover_files, parse_vault
from .store import Store

Embedder = Callable[[list[str]], list[list[float]]]

_EMBED_BATCH = 32  # chunks per embedder call, granularity of progress reports


@dataclass
class IndexStats:
    files: int
    changed_files: int
    chunks: int
    embedded_chunks: int


class FastEmbedEmbedder:
    """Default embedder: ONNX via fastembed, lazily loaded."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return [vec.tolist() for vec in self._model.embed(texts)]


class Retriever:
    def __init__(self, config: Config, embedder: Embedder | None = None):
        self.config = config
        self.embedder = embedder or FastEmbedEmbedder(config.embed_model)
        self.store = Store(config.db_path)

    def index(
        self,
        rebuild: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> IndexStats:
        """parse_vault → embed → store. Incremental: unchanged files (by
        content hash) keep their vectors. The title_index is global, so the
        whole vault is re-parsed each run (cheap), but only changed files
        are re-embedded (expensive part).

        on_progress, if given, is called as on_progress(done, total) after
        each embedded batch of chunks.
        """
        if rebuild:
            self.store.clear()
        chunks = parse_vault(self.config)
        current_hashes = {
            rel: hashlib.sha1(
                (self.config.vault_path / rel).read_bytes()
            ).hexdigest()
            for rel in discover_files(self.config)
        }
        stored_hashes = self.store.file_hashes()
        changed = {
            rel for rel, h in current_hashes.items() if stored_hashes.get(rel) != h
        }

        to_embed = [c for c in chunks if c.file_path in changed]
        embeddings: dict[str, list[float]] = {}
        if to_embed:
            texts = [_embed_text(c) for c in to_embed]
            vectors: list[list[float]] = []
            for start in range(0, len(texts), _EMBED_BATCH):
                vectors.extend(self.embedder(texts[start : start + _EMBED_BATCH]))
                if on_progress:
                    on_progress(len(vectors), len(texts))
            self.store.ensure_vec_table(dim=len(vectors[0]))
            embeddings = {c.chunk_id: v for c, v in zip(to_embed, vectors)}

        self.store.upsert(chunks, embeddings)
        by_file: dict[str, set[str]] = {}
        for c in chunks:
            by_file.setdefault(c.file_path, set()).add(c.chunk_id)
        for rel in changed:
            self.store.delete_stale_chunks(rel, by_file.get(rel, set()))
        for rel in set(stored_hashes) - set(current_hashes):
            self.store.delete_file(rel)
        for rel, h in current_hashes.items():
            self.store.set_file_hash(rel, h)
        self.store.commit()
        return IndexStats(
            files=len(current_hashes),
            changed_files=len(changed),
            chunks=len(chunks),
            embedded_chunks=len(to_embed),
        )

    def query(
        self, text: str, k: int = 5, expand_graph: bool = True, hops: int = 1
    ) -> list[RetrievedChunk]:
        """Embed query → top-k vector hits; optionally pull linked and
        backlinked note chunks up to `hops` away. Vector hits rank first."""
        if not self.store.has_vec_table():
            raise RuntimeError("index is empty; run `org-rag index` first")
        query_vec = self.embedder([text])[0]
        results = [
            RetrievedChunk(chunk=chunk, score=1.0 - distance, via="vector")
            for chunk, distance in self.store.search(query_vec, k)
        ]
        if expand_graph:
            results.extend(self._expand(results, hops))
        return results

    def _expand(
        self, hits: list[RetrievedChunk], hops: int
    ) -> list[RetrievedChunk]:
        """Breadth-first over links + backlinks of the vector hits. Each
        newly reached node contributes its first (title/preamble) chunk."""
        visited = {h.chunk.node_id for h in hits if h.chunk.node_id}
        seen_chunks = {h.chunk.chunk_id for h in hits}
        frontier: Iterable[str] = list(visited)
        expanded: list[RetrievedChunk] = []
        for _ in range(hops):
            next_frontier = []
            for source in frontier:
                neighbors = self.links_of(source) + self.backlinks_of(source)
                for node_id in neighbors:
                    if node_id in visited:
                        continue
                    visited.add(node_id)
                    chunks = self.store.get_chunks_by_node(node_id)
                    if not chunks or chunks[0].chunk_id in seen_chunks:
                        continue
                    seen_chunks.add(chunks[0].chunk_id)
                    expanded.append(
                        RetrievedChunk(
                            chunk=chunks[0], score=0.0, via=f"link:{source}"
                        )
                    )
                    next_frontier.append(node_id)
            frontier = next_frontier
        return expanded

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self.store.get_chunk(chunk_id)

    def links_of(self, node_id: str) -> list[str]:
        """Outgoing links of a note (normalized node_ids)."""
        return self.store.links_of(node_id)

    def backlinks_of(self, node_id: str) -> list[str]:
        """Incoming links of a note (normalized node_ids)."""
        return self.store.backlinks_of(node_id)

    def chunks_of(self, node_id: str) -> list[Chunk]:
        """All chunks of a note, title/preamble chunk first."""
        return self.store.get_chunks_by_node(node_id)

    def node_title(self, node_id: str) -> str | None:
        chunks = self.chunks_of(node_id)
        return chunks[0].title if chunks else None


def _embed_text(chunk: Chunk) -> str:
    """Title + heading breadcrumb + body, so short chunks still carry
    their note's context in the vector."""
    parts = [chunk.title, " / ".join(chunk.heading_path), chunk.text]
    return "\n".join(p for p in parts if p)
