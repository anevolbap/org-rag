"""Thin wrapper over one SQLite database with sqlite-vec loaded.

Tables: chunks (metadata, list fields as JSON), files (content hashes for
incremental indexing), vec_chunks (vec0 virtual table keyed by chunk_id).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import sqlite_vec

from .models import Chunk

_CHUNK_COLUMNS = (
    "chunk_id, node_id, file_path, title, aliases, heading_path, text, "
    "tags, links_to, todo_state, scheduled, deadline"
)


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path)
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                node_id TEXT,
                file_path TEXT NOT NULL,
                title TEXT NOT NULL,
                aliases TEXT NOT NULL,
                heading_path TEXT NOT NULL,
                text TEXT NOT NULL,
                tags TEXT NOT NULL,
                links_to TEXT NOT NULL,
                todo_state TEXT,
                scheduled TEXT,
                deadline TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_node ON chunks(node_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);
            CREATE TABLE IF NOT EXISTS files (
                file_path TEXT PRIMARY KEY,
                hash TEXT NOT NULL
            );
            """
        )

    def ensure_vec_table(self, dim: int) -> None:
        self._db.execute(
            f"""CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                chunk_id TEXT PRIMARY KEY,
                embedding FLOAT[{dim}] distance_metric=cosine
            )"""
        )

    def has_vec_table(self) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'"
        ).fetchone()
        return row is not None

    def clear(self) -> None:
        self._db.execute("DELETE FROM chunks")
        self._db.execute("DELETE FROM files")
        self._db.execute("DROP TABLE IF EXISTS vec_chunks")
        self._db.commit()

    def upsert(
        self, chunks: list[Chunk], embeddings: dict[str, list[float]]
    ) -> None:
        """Write chunk metadata; replace vectors only for chunk_ids present
        in `embeddings` (unchanged files keep their existing vectors)."""
        for chunk in chunks:
            self._db.execute(
                f"INSERT OR REPLACE INTO chunks ({_CHUNK_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunk.node_id,
                    chunk.file_path,
                    chunk.title,
                    json.dumps(chunk.aliases),
                    json.dumps(chunk.heading_path),
                    chunk.text,
                    json.dumps(chunk.tags),
                    json.dumps(chunk.links_to),
                    chunk.todo_state,
                    chunk.scheduled,
                    chunk.deadline,
                ),
            )
        for chunk_id, vector in embeddings.items():
            self._db.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk_id,))
            self._db.execute(
                "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(vector)),
            )
        self._db.commit()

    def delete_file(self, file_path: str) -> None:
        rows = self._db.execute(
            "SELECT chunk_id FROM chunks WHERE file_path = ?", (file_path,)
        ).fetchall()
        for (chunk_id,) in rows:
            self._db.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk_id,))
        self._db.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
        self._db.execute("DELETE FROM files WHERE file_path = ?", (file_path,))
        self._db.commit()

    def delete_stale_chunks(self, file_path: str, keep_chunk_ids: set[str]) -> None:
        """Drop chunks of a re-indexed file that no longer exist (e.g. a
        removed heading)."""
        rows = self._db.execute(
            "SELECT chunk_id FROM chunks WHERE file_path = ?", (file_path,)
        ).fetchall()
        for (chunk_id,) in rows:
            if chunk_id not in keep_chunk_ids:
                self._db.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk_id,))
                self._db.execute("DELETE FROM chunks WHERE chunk_id = ?", (chunk_id,))

    def search(self, embedding: list[float], k: int) -> list[tuple[Chunk, float]]:
        """Top-k nearest chunks with cosine distance."""
        rows = self._db.execute(
            f"""SELECT {_CHUNK_COLUMNS.replace('chunk_id', 'c.chunk_id')}, v.distance
                FROM (
                    SELECT chunk_id, distance FROM vec_chunks
                    WHERE embedding MATCH ? AND k = ?
                ) v JOIN chunks c ON c.chunk_id = v.chunk_id
                ORDER BY v.distance""",
            (sqlite_vec.serialize_float32(embedding), k),
        ).fetchall()
        return [(_row_to_chunk(row[:-1]), row[-1]) for row in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self._db.execute(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunks_by_node(self, node_id: str) -> list[Chunk]:
        rows = self._db.execute(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE node_id = ? ORDER BY rowid",
            (node_id,),
        ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def links_of(self, node_id: str) -> list[str]:
        rows = self._db.execute(
            """SELECT DISTINCT json_each.value
               FROM chunks, json_each(chunks.links_to)
               WHERE chunks.node_id = ?""",
            (node_id,),
        ).fetchall()
        return [r[0] for r in rows]

    def backlinks_of(self, node_id: str) -> list[str]:
        rows = self._db.execute(
            """SELECT DISTINCT chunks.node_id
               FROM chunks, json_each(chunks.links_to)
               WHERE json_each.value = ? AND chunks.node_id IS NOT NULL""",
            (node_id,),
        ).fetchall()
        return [r[0] for r in rows]

    def file_hashes(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT file_path, hash FROM files"))

    def set_file_hash(self, file_path: str, content_hash: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO files (file_path, hash) VALUES (?, ?)",
            (file_path, content_hash),
        )

    def commit(self) -> None:
        self._db.commit()

    def close(self) -> None:
        self._db.close()


def _row_to_chunk(row) -> Chunk:
    return Chunk(
        chunk_id=row[0],
        node_id=row[1],
        file_path=row[2],
        title=row[3],
        aliases=json.loads(row[4]),
        heading_path=json.loads(row[5]),
        text=row[6],
        tags=json.loads(row[7]),
        links_to=json.loads(row[8]),
        todo_state=row[9],
        scheduled=row[10],
        deadline=row[11],
    )
