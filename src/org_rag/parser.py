"""Vault orchestrator: files → format parse → two-pass link resolution → Chunks.

Pass 1 parses every file and assigns identity (node_id, title, aliases),
building a global title index. Pass 2 resolves link tokens against that
index and emits cleaned chunks. Two passes are required because wikilinks
resolve by title, which is only known once the whole vault is read.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .formats import BRACKET_LINK_RE, MD_LINK_RE, ParsedFile, parser_for
from .models import Chunk
from .resolvers import URI_SCHEME_RE, LinkResolver, resolvers_for

DRAWER_RE = re.compile(r"(?m)^[ \t]*:PROPERTIES:\n(?:.*\n)*?[ \t]*:END:[ \t]*\n?")
ORG_META_LINE_RE = re.compile(r"(?m)^(?:#\+\w+:.*|(?:SCHEDULED|DEADLINE|CLOSED):.*)\n?")


@dataclass
class NoteIdentity:
    node_id: str | None
    title: str
    aliases: list[str]
    tags: list[str]


def discover_files(config: Config) -> list[str]:
    """Vault-relative paths (posix) of all candidate note files."""
    paths = []
    for path in sorted(config.vault_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in config.file_extensions:
            continue
        rel = path.relative_to(config.vault_path).as_posix()
        if any(part.startswith(".") for part in rel.split("/")):
            continue
        paths.append(rel)
    return paths


def parse_vault(config: Config) -> list[Chunk]:
    parsed: dict[str, ParsedFile] = {}
    for rel in discover_files(config):
        fmt = parser_for(rel)
        if fmt is None:
            continue
        parsed[rel] = fmt.parse(str(config.vault_path / rel))

    resolvers = resolvers_for(config.note_backend, parsed)
    identities, title_index = _pass1_identity(parsed, resolvers)

    chunks: list[Chunk] = []
    for rel, pf in parsed.items():
        chunks.extend(_pass2_chunks(rel, pf, identities[rel], resolvers, title_index))
    return chunks


def _pass1_identity(
    parsed: dict[str, ParsedFile], resolvers: list[LinkResolver]
) -> tuple[dict[str, NoteIdentity], dict[str, str]]:
    identities: dict[str, NoteIdentity] = {}
    title_index: dict[str, str] = {}
    for rel, pf in parsed.items():
        node_id = next(
            (nid for r in resolvers if (nid := r.identifier(pf, rel))), None
        )
        stem = Path(rel).stem
        title = str(
            pf.front_matter.get("title")
            or next((n.heading_path[0] for n in pf.nodes if n.heading_path), None)
            or stem
        )
        aliases = _front_matter_aliases(pf)
        tags = sorted({t for r in resolvers for t in r.tags(pf, rel)})
        identities[rel] = NoteIdentity(node_id, title, aliases, tags)
        if node_id:
            for key in (title, stem, *aliases):
                title_index.setdefault(key.casefold(), node_id)
            title_index[rel] = node_id  # path key, used by PlainResolver
    return identities, title_index


def _front_matter_aliases(pf: ParsedFile) -> list[str]:
    raw = pf.front_matter.get("aliases") or pf.front_matter.get("roam_aliases")
    if raw is None:
        return []
    if isinstance(raw, str):  # org ROAM_ALIASES-style: space-separated, maybe quoted
        return [quoted or bare for quoted, bare in re.findall(r'"([^"]+)"|(\S+)', raw)]
    return [str(a) for a in raw]


def _pass2_chunks(
    rel: str,
    pf: ParsedFile,
    identity: NoteIdentity,
    resolvers: list[LinkResolver],
    title_index: dict[str, str],
) -> list[Chunk]:
    chunks = []
    for node in pf.nodes:
        links_to = []
        for resolver in resolvers:
            for raw_target in resolver.claim_links(node.raw_links, rel):
                target_id = resolver.normalize(raw_target, title_index)
                if target_id and target_id != identity.node_id and target_id not in links_to:
                    links_to.append(target_id)
        text = clean_text(node.raw_text)
        if not text and not links_to and not node.heading_path:
            continue  # empty preamble
        chunk_id = hashlib.sha1(
            f"{rel}\x00{'/'.join(node.heading_path)}".encode()
        ).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                node_id=identity.node_id,
                file_path=rel,
                title=identity.title,
                aliases=identity.aliases,
                heading_path=node.heading_path,
                text=text,
                tags=sorted(set(identity.tags) | set(node.tags)),
                links_to=links_to,
                todo_state=node.todo_state,
                scheduled=node.scheduled,
                deadline=node.deadline,
            )
        )
    return chunks


def _reduce_bracket_link(m: re.Match) -> str:
    target, desc = m.group(1), m.group(2)
    if desc:
        return desc
    if "|" in target:  # [[Title|alias]]
        return target.split("|", 1)[1]
    target = target.split("#", 1)[0].split("::", 1)[0]  # heading anchors
    return URI_SCHEME_RE.sub("", target)  # [[id:uuid]] → uuid


def clean_text(text: str) -> str:
    """Strip drawers and metadata lines; reduce link tokens to their
    description text."""
    text = DRAWER_RE.sub("", text)
    text = ORG_META_LINE_RE.sub("", text)
    text = BRACKET_LINK_RE.sub(_reduce_bracket_link, text)
    text = MD_LINK_RE.sub(lambda m: m.group(1) or m.group(2), text)
    return text.strip()
