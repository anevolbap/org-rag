"""Index → query round trip and incremental indexing, on all three vaults."""

import shutil

import pytest

from org_rag.config import Config
from org_rag.retriever import Retriever

from conftest import FIXTURES, VAULTS, make_config


@pytest.mark.parametrize("vault", VAULTS)
def test_index_then_query_returns_expected_note(vault, tmp_path, embedder):
    retriever = Retriever(make_config(vault, tmp_path), embedder=embedder)
    stats = retriever.index()
    assert stats.files == 4
    assert stats.changed_files == 4
    assert stats.embedded_chunks == stats.chunks > 0

    results = retriever.query("wind-down routine before bedtime", k=2)
    assert results
    assert results[0].chunk.title == "Sleep Hygiene"
    assert results[0].via == "vector"
    assert 0.0 < results[0].score <= 1.0


def test_incremental_index_skips_unchanged(tmp_path, embedder):
    retriever = Retriever(make_config("roam_vault", tmp_path), embedder=embedder)
    first = retriever.index()
    assert first.embedded_chunks > 0

    second = retriever.index()
    assert second.changed_files == 0
    assert second.embedded_chunks == 0
    assert second.chunks == first.chunks

    rebuilt = retriever.index(rebuild=True)
    assert rebuilt.embedded_chunks == first.embedded_chunks


def test_index_detects_changed_and_deleted_files(tmp_path, embedder):
    vault = tmp_path / "vault"
    shutil.copytree(FIXTURES / "roam_vault", vault)
    config = Config(vault_path=vault, db_path=tmp_path / "index.db")
    retriever = Retriever(config, embedder=embedder)
    retriever.index()

    (vault / "deep-work.org").write_text(
        (vault / "deep-work.org").read_text() + "\nNew line about focus.\n"
    )
    (vault / "daily-2026-01-15.org").unlink()
    stats = retriever.index()
    assert stats.files == 3
    assert stats.changed_files == 1
    assert stats.embedded_chunks > 0
    # the deleted note is gone from the store
    assert retriever.store.get_chunks_by_node("33333333-3333-3333-3333-333333333333") == []


def test_index_reports_progress(tmp_path, embedder):
    retriever = Retriever(make_config("roam_vault", tmp_path), embedder=embedder)
    calls = []
    stats = retriever.index(on_progress=lambda done, total: calls.append((done, total)))
    assert calls
    assert all(total == stats.embedded_chunks for _, total in calls)
    assert [done for done, _ in calls] == sorted({done for done, _ in calls})
    assert calls[-1] == (stats.embedded_chunks, stats.embedded_chunks)

    calls.clear()
    retriever.index(on_progress=lambda done, total: calls.append((done, total)))
    assert calls == []  # nothing changed, nothing embedded, no reports


def test_query_before_index_raises(tmp_path, embedder):
    retriever = Retriever(make_config("roam_vault", tmp_path), embedder=embedder)
    with pytest.raises(RuntimeError, match="index"):
        retriever.query("anything")


def test_links_and_backlinks(tmp_path, embedder):
    retriever = Retriever(make_config("roam_vault", tmp_path), embedder=embedder)
    retriever.index()
    sleep = "11111111-1111-1111-1111-111111111111"
    coffee = "22222222-2222-2222-2222-222222222222"
    deep = "44444444-4444-4444-4444-444444444444"
    assert retriever.links_of(sleep) == [coffee]
    assert retriever.backlinks_of(sleep) == [deep]
    assert retriever.node_title(coffee) == "Coffee and Sleep"
