"""File-format parsers: turn a single file into format-neutral structure.

A FormatParser knows how a file format encodes structure (front matter,
property drawers, headings) and where link tokens sit in the text. It does
NOT interpret link targets or assign identities; that is resolver territory
(see resolvers.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import orgparse
import yaml
from markdown_it import MarkdownIt

# [[target][desc]] (org) or [[target]] (org / wikilink)
BRACKET_LINK_RE = re.compile(r"\[\[([^\]\[]+)\](?:\[([^\]\[]*)\])?\]")
# [desc](target) (markdown)
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^()\s]+)\)")
FRONT_MATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n(?:---|\.\.\.)\r?\n", re.S)
ORG_KEYWORD_RE = re.compile(r"^#\+(\w+):\s*(.*)$")
INLINE_CODE_RE = re.compile(r"`[^`]*`")


@dataclass
class StructuralNode:
    heading_path: list[str]  # breadcrumb including own heading; [] = preamble
    raw_text: str
    raw_links: list[str]  # link tokens exactly as written
    tags: list[str] = field(default_factory=list)  # heading-local tags
    todo_state: str | None = None
    scheduled: str | None = None
    deadline: str | None = None


@dataclass
class ParsedFile:
    front_matter: dict  # YAML front matter or #+keyword lines
    drawer: dict  # top-level :PROPERTIES: drawer (org), {} otherwise
    nodes: list[StructuralNode]


class FormatParser(Protocol):
    extensions: tuple[str, ...]

    def parse(self, file_path: str) -> ParsedFile: ...


def _bracket_links(text: str) -> list[str]:
    return [m.group(0) for m in BRACKET_LINK_RE.finditer(text)]


class OrgParser:
    extensions: tuple[str, ...] = (".org",)

    def parse(self, file_path: str) -> ParsedFile:
        root = orgparse.load(file_path)
        preamble = root.get_body(format="raw") or ""
        front_matter = {}
        for line in preamble.splitlines():
            m = ORG_KEYWORD_RE.match(line)
            if m:
                front_matter[m.group(1).lower()] = m.group(2).strip()
        nodes = [StructuralNode([], preamble, _bracket_links(preamble))]
        for org_node in root[1:]:
            heading_path = [
                a.get_heading(format="raw") for a in _ancestry(org_node)
            ] + [org_node.get_heading(format="raw")]
            body = org_node.get_body(format="raw") or ""
            nodes.append(
                StructuralNode(
                    heading_path,
                    body,
                    _bracket_links(body),
                    tags=sorted(org_node.shallow_tags),
                    todo_state=org_node.todo,
                    scheduled=str(org_node.scheduled.start) if org_node.scheduled else None,
                    deadline=str(org_node.deadline.start) if org_node.deadline else None,
                )
            )
        return ParsedFile(front_matter, dict(root.properties), nodes)


def _ancestry(org_node) -> list:
    """Parent headline nodes, outermost first, excluding the file root."""
    chain = []
    parent = org_node.parent
    while parent is not None and parent.level > 0:
        chain.append(parent)
        parent = parent.parent
    return list(reversed(chain))


class MarkdownParser:
    extensions: tuple[str, ...] = (".md", ".markdown")

    def __init__(self):
        self._md = MarkdownIt()

    def parse(self, file_path: str) -> ParsedFile:
        text = Path(file_path).read_text(encoding="utf-8")
        front_matter: dict = {}
        m = FRONT_MATTER_RE.match(text)
        body = text
        if m:
            loaded = yaml.safe_load(m.group(1))
            if isinstance(loaded, dict):
                front_matter = loaded
            body = text[m.end():]

        tokens = self._md.parse(body)
        lines = body.splitlines()
        # (start_line, level, title) for each ATX heading
        headings = [
            (tok.map[0], int(tok.tag[1]), tokens[i + 1].content)
            for i, tok in enumerate(tokens)
            if tok.type == "heading_open" and tok.map
        ]
        links = self._collect_links(tokens)  # (line, raw_token)

        sections: list[tuple[list[str], int, int]] = []  # heading_path, start, end
        stack: list[tuple[int, str]] = []  # (level, title)
        prev_start = 0
        prev_path: list[str] = []
        for start_line, level, title in headings:
            sections.append((prev_path, prev_start, start_line))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            prev_path = [t for _, t in stack]
            prev_start = start_line + 1
        sections.append((prev_path, prev_start, len(lines)))

        nodes = []
        for heading_path, start, end in sections:
            raw_text = "\n".join(lines[start:end])
            raw_links = [tok for line, tok in links if start <= line < end]
            nodes.append(StructuralNode(heading_path, raw_text, raw_links))
        return ParsedFile(front_matter, {}, nodes)

    @staticmethod
    def _collect_links(tokens) -> list[tuple[int, str]]:
        """Link tokens with their source line, via the tokenizer so that
        headings/links inside code fences and inline code are ignored."""
        links: list[tuple[int, str]] = []
        for tok in tokens:
            if tok.type != "inline" or tok.map is None:
                continue
            line = tok.map[0]
            children = tok.children or []
            i = 0
            while i < len(children):
                child = children[i]
                if child.type == "link_open":
                    href = child.attrGet("href") or ""
                    desc_parts = []
                    i += 1
                    while i < len(children) and children[i].type != "link_close":
                        if children[i].type in ("text", "code_inline"):
                            desc_parts.append(children[i].content)
                        i += 1
                    links.append((line, f"[{''.join(desc_parts)}]({href})"))
                i += 1
            # wikilinks are plain text to markdown-it; scan the inline run
            # with code spans removed
            plain = INLINE_CODE_RE.sub("", tok.content)
            for m in BRACKET_LINK_RE.finditer(plain):
                links.append((line, m.group(0)))
        return links


FORMAT_PARSERS: tuple[FormatParser, ...] = (OrgParser(), MarkdownParser())


def parser_for(file_path: str) -> FormatParser | None:
    suffix = Path(file_path).suffix.lower()
    for parser in FORMAT_PARSERS:
        if suffix in parser.extensions:
            return parser
    return None
