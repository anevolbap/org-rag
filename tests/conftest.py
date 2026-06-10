"""Shared fixtures: a deterministic offline embedder and config helpers."""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path

import pytest

from org_rag.config import Config

FIXTURES = Path(__file__).parent / "fixtures"

VAULTS = ["roam_vault", "denote_vault", "obsidian_vault"]


class HashEmbedder:
    """Deterministic bag-of-words embedder so tests run offline. Texts that
    share words land close in cosine space; texts that share none do not."""

    dim = 4096

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


@pytest.fixture
def embedder():
    return HashEmbedder()


def make_config(vault_name: str, tmp_path: Path) -> Config:
    return Config(
        vault_path=FIXTURES / vault_name,
        db_path=tmp_path / "index.db",
        note_backend="auto",
    )
