"""Core dataclasses shared across all org-rag layers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str  # stable hash of file_path + heading_path
    node_id: str | None  # resolver-derived canonical id (see resolvers.py)
    file_path: str  # vault-relative path
    title: str  # front-matter/#+title or nearest heading
    aliases: list[str] = field(default_factory=list)
    heading_path: list[str] = field(default_factory=list)
    text: str = ""  # cleaned body (link syntax reduced to description text)
    tags: list[str] = field(default_factory=list)
    links_to: list[str] = field(default_factory=list)  # normalized target node_ids
    todo_state: str | None = None
    scheduled: str | None = None
    deadline: str | None = None


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    via: str  # "vector" | "link:<source_node_id>"


@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk]
