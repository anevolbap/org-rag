"""Configuration resolution.

Order (first wins): --vault flag → env ORG_RAG_VAULT → ./.org-rag.toml →
~/.config/org-rag/config.toml → default ~/org.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VAULT = "~/org"
DEFAULT_DB = "~/.local/share/org-rag/index.db"
DEFAULT_EXTENSIONS = (".org", ".md", ".markdown")
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BACKENDS = ("auto", "org-roam", "denote", "obsidian", "plain")


@dataclass
class Config:
    vault_path: Path
    db_path: Path = field(default_factory=lambda: Path(DEFAULT_DB).expanduser())
    file_extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    note_backend: str = "auto"
    embed_model: str = DEFAULT_EMBED_MODEL
    generate_model: str = "llama3.2:3b"
    generate_backend: str = "ollama"

    def __post_init__(self):
        self.vault_path = Path(self.vault_path).expanduser()
        self.db_path = Path(self.db_path).expanduser()
        if self.note_backend not in BACKENDS:
            raise ValueError(
                f"note_backend must be one of {BACKENDS}, got {self.note_backend!r}"
            )


def _read_config_files() -> dict:
    """Merge config files; the local ./.org-rag.toml wins over the user one."""
    merged: dict = {}
    for path in (
        Path.home() / ".config" / "org-rag" / "config.toml",
        Path.cwd() / ".org-rag.toml",
    ):
        if path.is_file():
            with open(path, "rb") as f:
                data = tomllib.load(f)
            generate = data.pop("generate", {})
            if "model" in generate:
                data["generate_model"] = generate["model"]
            if "backend" in generate:
                data["generate_backend"] = generate["backend"]
            merged.update(data)
    return merged


def load_config(vault: str | None = None, backend: str | None = None) -> Config:
    cfg = _read_config_files()
    vault_path = (
        vault
        or os.environ.get("ORG_RAG_VAULT")
        or cfg.pop("vault_path", None)
        or DEFAULT_VAULT
    )
    cfg.pop("vault_path", None)
    if backend:
        cfg["note_backend"] = backend
    if "file_extensions" in cfg:
        cfg["file_extensions"] = tuple(cfg["file_extensions"])
    return Config(vault_path=Path(vault_path), **cfg)
