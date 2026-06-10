"""OBJECT 2 (optional, extra: generate): single-shot RAG over a Retriever.

Composes over a Retriever; never re-implements retrieval. The Retriever
itself stays LLM-free.
"""

from __future__ import annotations

import httpx

from ..models import Answer, RetrievedChunk
from ..retriever import Retriever

DEFAULT_BASE_URL = "http://localhost:11434"

SYSTEM_PROMPT = (
    "You answer questions about the user's personal notes. Answer ONLY from "
    "the provided context chunks. Cite the chunks you used by their [n] "
    "number. If the context does not contain the answer, say so plainly; "
    "do not invent anything."
)


def ollama_chat(
    messages: list[dict], model: str, base_url: str = DEFAULT_BASE_URL
) -> str:
    """Minimal Ollama chat call, shared by the generate and agent layers."""
    try:
        response = httpx.post(
            f"{base_url}/api/chat",
            json={"model": model, "messages": messages, "stream": False},
            timeout=600.0,  # local CPU inference can take minutes
        )
        response.raise_for_status()
    except httpx.ConnectError as exc:
        raise RuntimeError(f"cannot reach Ollama at {base_url}; is it running?") from exc
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()["error"]
        except (ValueError, KeyError):
            detail = exc.response.text
        raise RuntimeError(f"Ollama error: {detail}") from exc
    return response.json()["message"]["content"]


def format_context(hits: list[RetrievedChunk]) -> str:
    blocks = []
    for i, hit in enumerate(hits, 1):
        heading = " > ".join(hit.chunk.heading_path)
        location = hit.chunk.title + (f" > {heading}" if heading else "")
        blocks.append(f"[{i}] {location}\n{hit.chunk.text}")
    return "\n\n".join(blocks)


class Generator:
    def __init__(
        self,
        retriever: Retriever,
        backend: str = "ollama",
        model: str = "llama3.2:3b",
        base_url: str = DEFAULT_BASE_URL,
    ):
        if backend != "ollama":
            raise ValueError(f"unsupported generate backend: {backend!r}")
        self.retriever = retriever
        self.model = model
        self.base_url = base_url

    def answer(self, question: str, k: int = 5) -> Answer:
        hits = self.retriever.query(question, k=k)
        user_prompt = (
            f"Context chunks from my notes:\n\n{format_context(hits)}\n\n"
            f"Question: {question}"
        )
        text = ollama_chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=self.model,
            base_url=self.base_url,
        )
        return Answer(text=text, sources=hits)
