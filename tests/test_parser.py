"""Two-pass vault parsing: identities, link resolution, text cleaning."""

import pytest

from org_rag.parser import parse_vault

from conftest import VAULTS, make_config

SLEEP_IDS = {
    "roam_vault": "11111111-1111-1111-1111-111111111111",
    "denote_vault": "20260110T080000",
    "obsidian_vault": "Sleep Hygiene",
}
COFFEE_IDS = {
    "roam_vault": "22222222-2222-2222-2222-222222222222",
    "denote_vault": "20260111T090000",
    "obsidian_vault": "Coffee and Sleep",
}


def _chunks_by_title(chunks):
    by_title = {}
    for c in chunks:
        by_title.setdefault(c.title, []).append(c)
    return by_title


@pytest.mark.parametrize("vault", VAULTS)
def test_links_resolve_to_canonical_node_ids(vault, tmp_path):
    chunks = parse_vault(make_config(vault, tmp_path))
    sleep = _chunks_by_title(chunks)["Sleep Hygiene"]
    assert sleep[0].node_id == SLEEP_IDS[vault]
    all_links = {target for c in sleep for target in c.links_to}
    assert COFFEE_IDS[vault] in all_links


@pytest.mark.parametrize("vault", VAULTS)
def test_backlink_source_resolves(vault, tmp_path):
    """Deep Work links to Sleep Hygiene in every vault (alias link in the
    obsidian one, markdown denote: link in the denote one)."""
    chunks = parse_vault(make_config(vault, tmp_path))
    deep = _chunks_by_title(chunks)["Deep Work"]
    all_links = {target for c in deep for target in c.links_to}
    assert SLEEP_IDS[vault] in all_links


def test_drawers_and_keywords_stripped(tmp_path):
    chunks = parse_vault(make_config("roam_vault", tmp_path))
    for c in chunks:
        assert ":PROPERTIES:" not in c.text
        assert ":ID:" not in c.text
        assert "#+title" not in c.text
        assert "SCHEDULED:" not in c.text


@pytest.mark.parametrize("vault", VAULTS)
def test_link_description_text_retained(vault, tmp_path):
    chunks = parse_vault(make_config(vault, tmp_path))
    sleep_preamble = next(
        c for c in chunks if c.title == "Sleep Hygiene" and not c.heading_path
    )
    assert "Coffee and Sleep" in sleep_preamble.text
    assert "[[" not in sleep_preamble.text
    assert "](" not in sleep_preamble.text


def test_chunk_metadata_roam(tmp_path):
    chunks = parse_vault(make_config("roam_vault", tmp_path))
    daily = next(c for c in chunks if c.todo_state)
    assert daily.todo_state == "TODO"
    assert daily.scheduled == "2026-01-16"
    assert daily.heading_path == ["Switch to decaf after lunch"]

    sleep = next(c for c in chunks if c.title == "Sleep Hygiene" and not c.heading_path)
    assert sleep.tags == ["health", "sleep"]
    assert sleep.file_path == "sleep-hygiene.org"


def test_chunk_metadata_obsidian_aliases(tmp_path):
    chunks = parse_vault(make_config("obsidian_vault", tmp_path))
    sleep = next(c for c in chunks if c.title == "Sleep Hygiene" and not c.heading_path)
    assert sleep.aliases == ["sleep habits"]
    assert "health" in sleep.tags


def test_denote_mixed_formats_share_one_graph(tmp_path):
    chunks = parse_vault(make_config("denote_vault", tmp_path))
    titles = {c.title for c in chunks}
    assert {"Sleep Hygiene", "Coffee and Sleep", "Deep Work"} <= titles
    coffee = next(c for c in chunks if c.title == "Coffee and Sleep")
    assert coffee.node_id == "20260111T090000"
    assert "20260112T100000" in coffee.links_to  # md → org link
    assert coffee.tags == ["health"]
