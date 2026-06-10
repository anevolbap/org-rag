"""Agent graph mechanics with a scripted LLM (no Ollama needed).

Skipped unless the agent extra is installed.
"""

import json

import pytest

pytest.importorskip("langgraph")

from org_rag.agent import graph as agent_graph
from org_rag.retriever import Retriever

from conftest import make_config

COFFEE = "22222222-2222-2222-2222-222222222222"


@pytest.fixture
def retriever(tmp_path, embedder):
    r = Retriever(make_config("roam_vault", tmp_path), embedder=embedder)
    r.index()
    return r


def test_agent_expands_then_answers(retriever, monkeypatch):
    calls = []

    def scripted_llm(messages, model, base_url=None):
        calls.append(messages)
        prompt = messages[-1]["content"]
        if "deciding whether retrieved note chunks suffice" in prompt:
            if COFFEE in prompt:  # first reflection: ask for the coffee note
                return json.dumps({"decision": "expand", "nodes": [COFFEE]})
            return json.dumps({"decision": "answer"})
        return "Cut caffeine after midday [3]."

    monkeypatch.setattr(agent_graph, "ollama_chat", scripted_llm)
    answer = agent_graph.run_agent(
        "wind-down routine before bedtime", retriever, model="fake", max_hops=3, k=2
    )
    assert answer.text == "Cut caffeine after midday [3]."
    vias = [s.via for s in answer.sources]
    assert "link:agent" in vias  # the coffee note was fetched by the agent
    titles = {s.chunk.title for s in answer.sources}
    assert "Coffee and Sleep" in titles


def test_agent_respects_max_hops(retriever, monkeypatch):
    def greedy_llm(messages, model, base_url=None):
        prompt = messages[-1]["content"]
        if "deciding whether retrieved note chunks suffice" in prompt:
            # always demand expansion of every candidate offered
            candidates = [
                line.split(":", 1)[0].strip()
                for line in prompt.split("Linked notes not yet visited")[1].splitlines()
                if ": " in line and "decision" not in line
            ]
            return json.dumps({"decision": "expand", "nodes": candidates})
        return "final answer"

    monkeypatch.setattr(agent_graph, "ollama_chat", greedy_llm)
    answer = agent_graph.run_agent(
        "wind-down routine before bedtime", retriever, model="fake", max_hops=1, k=2
    )
    assert answer.text == "final answer"
    agent_fetches = [s for s in answer.sources if s.via == "link:agent"]
    # one hop fetched the direct neighbors, then the cap forced an answer
    assert agent_fetches
    assert {s.chunk.title for s in agent_fetches} == {"Coffee and Sleep", "Deep Work"}


def test_reflection_parser_is_defensive():
    assert agent_graph._parse_reflection("garbage", {"a"}) == ("answer", [])
    assert agent_graph._parse_reflection('{"decision": "expand"}', {"a"}) == ("answer", [])
    assert agent_graph._parse_reflection(
        'noise {"decision": "expand", "nodes": ["a", "z"]} noise', {"a"}
    ) == ("expand", ["a"])
