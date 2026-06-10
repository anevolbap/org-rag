"""Optional (extra: agent): adaptive multi-hop traversal over the note graph.

A Corrective/Self-RAG loop specialized to the link graph: retrieve, let the
LLM grade sufficiency, expand along the most relevant links/backlinks,
repeat. Uses only Retriever.query/links_of/backlinks_of; never touches the
store or the parser directly.
"""

from __future__ import annotations

import json
import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from ..generate.generator import (
    DEFAULT_BASE_URL,
    SYSTEM_PROMPT,
    format_context,
    ollama_chat,
)
from ..models import Answer, RetrievedChunk
from ..retriever import Retriever

REFLECT_PROMPT = """\
You are deciding whether retrieved note chunks suffice to answer a question.

Question: {question}

Retrieved chunks:
{context}

Linked notes not yet visited (id: title):
{candidates}

Reply with ONLY a JSON object, no other text:
- {{"decision": "answer"}} if the chunks already contain the answer, or if
  no candidate looks relevant.
- {{"decision": "expand", "nodes": ["<id>", ...]}} naming the candidate ids
  worth fetching (only ids from the list above).
"""


class AgentState(TypedDict):
    question: str
    retrieved: list[RetrievedChunk]
    visited: list[str]  # node_ids already fetched
    hops: int
    max_hops: int
    decision: str  # "expand" | "answer"
    expand_nodes: list[str]
    answer: str


def build_agent(
    retriever: Retriever, model: str, base_url: str = DEFAULT_BASE_URL, k: int = 5
):
    def _neighbors(state: AgentState) -> dict[str, str]:
        """Unvisited linked/backlinked node_ids of everything retrieved."""
        candidates: dict[str, str] = {}
        for node_id in state["visited"]:
            for neighbor in retriever.links_of(node_id) + retriever.backlinks_of(node_id):
                if neighbor not in state["visited"] and neighbor not in candidates:
                    title = retriever.node_title(neighbor)
                    if title:
                        candidates[neighbor] = title
        return candidates

    def retrieve(state: AgentState) -> dict:
        hits = retriever.query(state["question"], k=k, expand_graph=False)
        visited = [h.chunk.node_id for h in hits if h.chunk.node_id]
        return {"retrieved": hits, "visited": list(dict.fromkeys(visited))}

    def reflect(state: AgentState) -> dict:
        candidates = _neighbors(state)
        if not candidates or state["hops"] >= state["max_hops"]:
            return {"decision": "answer", "expand_nodes": []}
        prompt = REFLECT_PROMPT.format(
            question=state["question"],
            context=format_context(state["retrieved"]),
            candidates="\n".join(f"{nid}: {t}" for nid, t in candidates.items()),
        )
        reply = ollama_chat(
            [{"role": "user", "content": prompt}], model=model, base_url=base_url
        )
        decision, nodes = _parse_reflection(reply, allowed=set(candidates))
        return {"decision": decision, "expand_nodes": nodes}

    def expand(state: AgentState) -> dict:
        new_hits = []
        visited = list(state["visited"])
        for node_id in state["expand_nodes"]:
            chunks = retriever.chunks_of(node_id)
            if chunks:
                new_hits.append(
                    RetrievedChunk(chunk=chunks[0], score=0.0, via="link:agent")
                )
            visited.append(node_id)
        return {
            "retrieved": state["retrieved"] + new_hits,
            "visited": visited,
            "hops": state["hops"] + 1,
        }

    def answer(state: AgentState) -> dict:
        user_prompt = (
            f"Context chunks from my notes:\n\n"
            f"{format_context(state['retrieved'])}\n\n"
            f"Question: {state['question']}"
        )
        text = ollama_chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=model,
            base_url=base_url,
        )
        return {"answer": text}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("reflect", reflect)
    graph.add_node("expand", expand)
    graph.add_node("answer", answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "reflect")
    graph.add_conditional_edges(
        "reflect",
        lambda s: "expand" if s["decision"] == "expand" and s["hops"] < s["max_hops"] else "answer",
        {"expand": "expand", "answer": "answer"},
    )
    graph.add_edge("expand", "reflect")
    graph.add_edge("answer", END)
    return graph.compile()


def _parse_reflection(reply: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Parse the LLM's JSON decision; fall back to answering on any noise."""
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return "answer", []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "answer", []
    nodes = [n for n in data.get("nodes", []) if n in allowed]
    if data.get("decision") == "expand" and nodes:
        return "expand", nodes
    return "answer", []


def run_agent(
    question: str,
    retriever: Retriever,
    model: str,
    max_hops: int = 3,
    base_url: str = DEFAULT_BASE_URL,
    k: int = 5,
) -> Answer:
    agent = build_agent(retriever, model=model, base_url=base_url, k=k)
    final = agent.invoke(
        {
            "question": question,
            "retrieved": [],
            "visited": [],
            "hops": 0,
            "max_hops": max_hops,
            "decision": "",
            "expand_nodes": [],
            "answer": "",
        }
    )
    return Answer(text=final["answer"], sources=final["retrieved"])
