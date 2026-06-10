"""The defining feature: linked notes surface even when semantically distant.

The query shares vocabulary only with the Sleep Hygiene note. Coffee and
Sleep (outgoing link) and Deep Work (backlink) share none of the query's
words, so vector search alone cannot find them; graph expansion must.
"""

import pytest

from org_rag.retriever import Retriever

from conftest import VAULTS, make_config

QUERY = "wind-down routine before bedtime"
LINKED_TITLES = {"Coffee and Sleep", "Deep Work"}


@pytest.fixture(params=VAULTS)
def indexed(request, tmp_path, embedder):
    retriever = Retriever(make_config(request.param, tmp_path), embedder=embedder)
    retriever.index()
    return retriever


def test_linked_notes_absent_without_expansion(indexed):
    results = indexed.query(QUERY, k=2, expand_graph=False)
    titles = {r.chunk.title for r in results}
    assert not (titles & LINKED_TITLES)
    assert all(r.via == "vector" for r in results)


def test_linked_notes_surface_with_expansion(indexed):
    results = indexed.query(QUERY, k=2, expand_graph=True)
    titles = {r.chunk.title for r in results}
    assert LINKED_TITLES <= titles

    by_title = {r.chunk.title: r for r in results}
    sleep_node = by_title["Sleep Hygiene"].chunk.node_id
    for title in LINKED_TITLES:
        hit = by_title[title]
        assert hit.via == f"link:{sleep_node}"

    # vector hits rank before graph hits
    vias = [r.via for r in results]
    assert vias == sorted(vias, key=lambda v: v != "vector")


def test_second_hop_reaches_the_remedy(indexed):
    """The daily note holding the remedy is two hops away (sleep → coffee →
    daily) and shares no words with the query."""
    one_hop = {r.chunk.title for r in indexed.query(QUERY, k=2, hops=1)}
    two_hop_results = indexed.query(QUERY, k=2, hops=2)
    two_hop = {r.chunk.title for r in two_hop_results}
    daily = two_hop - one_hop
    assert len(daily) == 1  # exactly the daily note appeared
    daily_hit = next(r for r in two_hop_results if r.chunk.title in daily)
    assert daily_hit.via.startswith("link:")


def test_results_deduplicated(indexed):
    results = indexed.query(QUERY, k=5, expand_graph=True, hops=3)
    chunk_ids = [r.chunk.chunk_id for r in results]
    assert len(chunk_ids) == len(set(chunk_ids))
