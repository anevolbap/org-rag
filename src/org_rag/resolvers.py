"""Link/identity resolvers: one per note backend.

A LinkResolver knows how a note system assigns identity (org-roam :ID:,
Denote filename timestamp, Obsidian filename stem, plain file path) and
which link tokens belong to it. The graph machinery only ever sees the
normalized node_ids these produce.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Protocol

from .formats import BRACKET_LINK_RE, MD_LINK_RE, ParsedFile

DENOTE_ID_RE = re.compile(r"\d{8}T\d{6}")
DENOTE_FILENAME_RE = re.compile(r"^(\d{8}T\d{6})")
URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass(frozen=True)
class RawTarget:
    target: str  # the raw link target, scheme stripped where applicable
    source_path: str  # vault-relative path of the file containing the link


class LinkResolver(Protocol):
    name: str

    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None: ...

    def claim_links(self, raw_links: list[str], source_path: str) -> list[RawTarget]:
        """Pick the link tokens matching this scheme; return their raw targets."""
        ...

    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        """Map a raw target to a canonical node_id. title_index maps
        casefolded title/alias/stem (and vault-relative path) → node_id."""
        ...

    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]: ...


def link_target(token: str) -> str | None:
    """Extract the target from a raw link token of either syntax."""
    m = BRACKET_LINK_RE.fullmatch(token)
    if m:
        return m.group(1)
    m = MD_LINK_RE.fullmatch(token)
    if m:
        return m.group(2)
    return None


def _listify(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _org_filetags(front_matter: dict) -> list[str]:
    raw = front_matter.get("filetags", "")
    return [t for t in re.split(r"[:\s]+", raw) if t]


def _yaml_tags(front_matter: dict) -> list[str]:
    return _listify(front_matter.get("tags"))


class OrgRoamResolver:
    name = "org-roam"

    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None:
        return parsed.drawer.get("ID")

    def claim_links(self, raw_links: list[str], source_path: str) -> list[RawTarget]:
        out = []
        for token in raw_links:
            target = link_target(token)
            if target and target.startswith("id:"):
                out.append(RawTarget(target[3:], source_path))
        return out

    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        return target.target

    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]:
        return _org_filetags(parsed.front_matter)


class DenoteResolver:
    name = "denote"

    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None:
        m = DENOTE_FILENAME_RE.match(PurePosixPath(file_path).name)
        if m:
            return m.group(1)
        ident = parsed.front_matter.get("identifier")
        if ident and DENOTE_ID_RE.fullmatch(str(ident).strip()):
            return str(ident).strip()
        return None

    def claim_links(self, raw_links: list[str], source_path: str) -> list[RawTarget]:
        out = []
        for token in raw_links:
            target = link_target(token)
            if target and target.startswith("denote:"):
                out.append(RawTarget(target[len("denote:"):], source_path))
        return out

    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        return target.target

    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]:
        tags = _org_filetags(parsed.front_matter) + _yaml_tags(parsed.front_matter)
        stem = PurePosixPath(file_path).stem
        if "__" in stem:
            tags.extend(kw for kw in stem.split("__", 1)[1].split("_") if kw)
        return sorted(set(tags))


class WikilinkResolver:
    """Obsidian/Logseq-style [[Title]] links, resolved through the title
    index. Out of scope: block refs ((...)) and embeds ![[...]]."""

    name = "obsidian"

    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None:
        return PurePosixPath(file_path).stem

    def claim_links(self, raw_links: list[str], source_path: str) -> list[RawTarget]:
        out = []
        for token in raw_links:
            m = BRACKET_LINK_RE.fullmatch(token)
            if not m or m.group(2) is not None:  # [[t][d]] is org, not a wikilink
                continue
            target = m.group(1)
            if URI_SCHEME_RE.match(target):  # id:, denote:, file:, https:, ...
                continue
            out.append(RawTarget(target, source_path))
        return out

    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        # strip |alias and #heading
        bare = target.target.split("|")[0].split("#")[0].strip()
        return title_index.get(bare.casefold())

    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]:
        return _yaml_tags(parsed.front_matter)


class PlainResolver:
    """Always-on fallback: identity is the vault-relative file path; links
    are org [[file:...]] and markdown relative-path links."""

    name = "plain"

    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None:
        return file_path

    def claim_links(self, raw_links: list[str], source_path: str) -> list[RawTarget]:
        out = []
        for token in raw_links:
            m = BRACKET_LINK_RE.fullmatch(token)
            if m:
                target = m.group(1)
                if target.startswith("file:"):
                    out.append(RawTarget(target[len("file:"):], source_path))
                continue
            m = MD_LINK_RE.fullmatch(token)
            if m:
                target = m.group(2)
                if URI_SCHEME_RE.match(target) or target.startswith("#"):
                    continue
                out.append(RawTarget(target, source_path))
        return out

    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        path = target.target.split("::")[0].split("#")[0]
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(target.source_path), path)
        )
        return title_index.get(resolved)

    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]:
        return []


def resolvers_for(backend: str, parsed_files: dict[str, ParsedFile]) -> list[LinkResolver]:
    """Active resolvers in identity-priority order. Plain is always on."""
    by_name = {
        "org-roam": OrgRoamResolver(),
        "denote": DenoteResolver(),
        "obsidian": WikilinkResolver(),
    }
    if backend == "plain":
        return [PlainResolver()]
    if backend in by_name:
        return [by_name[backend], PlainResolver()]
    if backend == "auto":
        return detect_resolvers(parsed_files)
    raise ValueError(f"unknown note_backend: {backend!r}")


def detect_resolvers(parsed_files: dict[str, ParsedFile]) -> list[LinkResolver]:
    """Enable resolvers whose markers are present anywhere in the vault."""
    has_roam = has_denote = has_wiki = False
    wiki = WikilinkResolver()
    for path, parsed in parsed_files.items():
        if parsed.drawer.get("ID"):
            has_roam = True
        if DENOTE_FILENAME_RE.match(PurePosixPath(path).name):
            has_denote = True
        for node in parsed.nodes:
            for token in node.raw_links:
                target = link_target(token) or ""
                if target.startswith(("denote:", "id:denote")):
                    has_denote = True
            if wiki.claim_links(node.raw_links, path):
                has_wiki = True
    active: list[LinkResolver] = []
    if has_roam:
        active.append(OrgRoamResolver())
    if has_denote:
        active.append(DenoteResolver())
    if has_wiki:
        active.append(wiki)
    active.append(PlainResolver())
    return active
