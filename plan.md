# org-rag — Build Brief for Claude Code

## 0. What this is

`org-rag` is a **lightweight, graph-aware retrieval engine over a personal notes vault**, supporting both **Org and Markdown** files. It works across **org-roam, Denote, Obsidian/Logseq, and plain notes** via two orthogonal pluggable axes — a *format parser* (Org vs Markdown) and a *link resolver* (id / denote / wikilink / path). Optional layers add LLM answer-synthesis and agentic multi-hop traversal. It is a personal portfolio project: prioritize a clean, legible codebase that a reviewer can `pip install` and run in under a minute over feature breadth.

The defining feature is that retrieval **follows the note link graph** (`[[id:]]`, `[[denote:]]`/`denote:`, or `[[Wikilinks]]`), not just vector similarity — surfacing connected notes the way the author would navigate them.

## 1. Hard constraints (do not violate)

- **Lightweight by default.** The default install must NOT pull in PyTorch, ChromaDB, LangChain, or any heavy ML stack. Embeddings use ONNX via `fastembed`. Vector storage uses `sqlite-vec` (single file, no server).
- **The `Retriever` knows nothing about LLMs.** No LLM import, call, or dependency in the core/retrieval layer. Fully usable as standalone semantic search.
- **Format-neutral and backend-neutral.** File-format handling is delegated to a `FormatParser` (§5.0a), chosen by extension. Identity and link parsing are delegated to a `LinkResolver` (§5.0b), chosen by backend. The graph machinery, retriever, and agent operate only on normalized identifiers and never hardcode a syntax. The tool must NOT depend on `org-roam.db` or any external database.
- **Strict dependency direction:** `formats + resolvers → parser → Retriever → Generator → Agent`. Never the reverse.
- **No hardcoded paths.** Vault location is configurable (§6). Default `~/org`, but assume it will move.
- **Optional layers are genuinely optional** — installable via extras and skippable without breaking the core.

## 2. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Org parsing | `orgparse` | Pure Python, no Emacs required |
| Markdown parsing | `markdown-it-py` | CommonMark tokenizer; avoids false `#`/link matches in code fences |
| Front matter | `pyyaml` | YAML front matter for Markdown notes; small, pure Python |
| Embeddings | `fastembed` | ONNX, no PyTorch → small/fast install |
| Vector store | `sqlite-vec` | Single-file, no server |
| CLI | `typer` | Minimal, ergonomic |
| Generation (optional) | Ollama HTTP API (`httpx`) | Key-free local LLM, e.g. `llama3.2:3b` |
| Agent (optional) | `langgraph` + `langchain-core` | Only for the cyclic multi-hop layer |

Default embedding model: `BAAI/bge-small-en-v1.5`. Configurable.

## 3. Repository layout

```
org-rag/
├── pyproject.toml              # extras: [generate], [agent]
├── README.md
├── .org-rag.toml.example
├── src/org_rag/
│   ├── __init__.py
│   ├── config.py               # config resolution (§6)
│   ├── models.py               # dataclasses: Chunk, RetrievedChunk, Answer
│   ├── formats.py              # FormatParser + OrgParser/MarkdownParser (§5.0a)
│   ├── resolvers.py            # LinkResolver + OrgRoam/Denote/Wikilink/Plain (§5.0b)
│   ├── parser.py               # vault → Chunk[]; format dispatch + 2-pass link resolution
│   ├── store.py                # sqlite-vec read/write wrapper
│   ├── retriever.py            # OBJECT 1 — core product
│   ├── generate/               # OPTIONAL (extra: generate)
│   │   ├── __init__.py
│   │   └── generator.py        # OBJECT 2 — single-shot RAG
│   ├── agent/                  # OPTIONAL (extra: agent) — BUILD LAST
│   │   ├── __init__.py
│   │   └── graph.py            # LangGraph multi-hop traversal
│   └── cli.py                  # typer entrypoints
├── tests/
│   ├── fixtures/
│   │   ├── roam_vault/         # org-roam: .org + [[id:]] + :ID: drawers
│   │   ├── denote_vault/       # Denote: .org AND .md, [[denote:]] / denote: links
│   │   └── obsidian_vault/     # Markdown: [[Wikilink]] + YAML front matter
│   ├── test_formats.py
│   ├── test_resolvers.py
│   ├── test_parser.py
│   ├── test_retriever.py
│   └── test_graph_expansion.py
└── org-rag.el                  # OPTIONAL thin Emacs wrapper (§8)
```

## 4. Data model (`models.py`)

```python
@dataclass
class Chunk:
    chunk_id: str           # stable hash of file_path + heading_path
    node_id: str | None     # resolver-derived canonical id:
                            #   org-roam → :ID:; Denote → filename identifier;
                            #   Obsidian → filename stem; plain → file path
    file_path: str
    title: str              # front-matter/#+title or nearest heading
    aliases: list[str]      # for wikilink resolution (front-matter aliases, filename stem)
    heading_path: list[str] # breadcrumb of parent headings
    text: str               # CLEANED body (link syntax reduced to description text)
    tags: list[str]         # resolver-derived (#+filetags, YAML tags, Denote keywords)
    links_to: list[str]     # normalized target node_ids
    todo_state: str | None  # agenda metadata where present
    scheduled: str | None
    deadline: str | None

@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    via: str                # "vector" | "link:<source_node_id>"

@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk]
```

`node_id` / `links_to` live in one normalized namespace. org-roam UUIDs, Denote timestamps, and Obsidian filename-stems don't collide in practice; a mixed vault is safe.

## 5. Module specs

### 5.0a `formats.py` — file-format parsers (build FIRST, Phase 1)
```python
class FormatParser(Protocol):
    extensions: tuple[str, ...]
    def parse(self, file_path: str) -> ParsedFile:
        """→ front_matter: dict, drawer: dict, nodes: list[StructuralNode].
        Each StructuralNode has heading_path, raw_text, and raw_links
        (link tokens exactly as written)."""
```
- **`OrgParser`** (`.org`) — orgparse. Extracts `#+keywords`, top-level `:PROPERTIES:` drawer, headline tree (with tags + TODO/SCHEDULED/DEADLINE), and raw `[[target][desc]]` / `[[target]]` link tokens.
- **`MarkdownParser`** (`.md`, `.markdown`) — markdown-it-py. Parses YAML front matter (pyyaml) for title/tags/aliases/identifier; chunks by ATX (`#`) headings; extracts both `[desc](target)` and `[[wikilink]]` tokens. Use the tokenizer (not regex) so `#`/links inside code fences are ignored.

Format chosen by extension; unknown extensions skipped.

### 5.0b `resolvers.py` — link/identity resolvers (build FIRST, Phase 1)
```python
class LinkResolver(Protocol):
    name: str
    def identifier(self, parsed: ParsedFile, file_path: str) -> str | None: ...
    def claim_links(self, raw_links: list[str]) -> list[RawTarget]:
        """Pick the link tokens matching this scheme; return their raw targets."""
    def normalize(self, target: RawTarget, title_index: dict[str, str]) -> str | None:
        """Map a raw target to a canonical node_id. title_index maps
        title/alias/stem → node_id (needed for wikilinks)."""
    def tags(self, parsed: ParsedFile, file_path: str) -> list[str]: ...
```
Implementations:
- **`OrgRoamResolver`** — id from `:ID:` drawer; claims `[[id:UUID]]`; normalize is identity.
- **`DenoteResolver`** — id from filename `(\d{8}T\d{6})` (fallback `#+identifier:` / front-matter `identifier`); claims `[[denote:ID]]` (org) and `denote:ID` inside `[desc](denote:ID)` (markdown); normalize is identity; tags from `#+filetags`/YAML + filename `__kw` keywords.
- **`WikilinkResolver`** (Obsidian/Logseq) — id from filename stem; claims `[[Title]]`, `[[Title#heading]]`, `[[Title|alias]]` (strip `#heading` and alias); **normalize via `title_index`** (title/alias/stem → node_id); tags from YAML front matter. Out of scope v1: block refs `((…))`, embeds `![[…]]`.
- **`PlainResolver`** — id = file path; claims `[[file:…]]` (org) and relative `[desc](path)` (markdown); normalize resolves the path to the target file's node_id; always-on fallback.

Selection via config `note_backend`: `auto` (default) | `org-roam` | `denote` | `obsidian` | `plain`.
`auto` enables resolvers whose markers are present: `:ID:` drawers → org-roam; Denote-pattern filenames or `denote:` links → denote; non-id `[[Title]]` wikilinks → obsidian; plain always on. Multiple may be active; the union of claimed/normalized links forms the graph.

### 5.1 `parser.py` — orchestrator (two-pass)
- **Pass 1:** for each file, dispatch to the `FormatParser` by extension → `ParsedFile`; run the active resolver(s) to assign each note's `node_id`, `title`, `aliases`. Build `title_index` (title + aliases + filename stem → node_id).
- **Pass 2:** for each note, `claim_links` then `normalize` against `title_index` → `links_to`. Strip property drawers; reduce link tokens to their description text in `Chunk.text`; chunk by heading/subtree (granularity parameter, default heading-level).
- Expose `parse_vault(config) -> list[Chunk]`.

### 5.2 `store.py`
Thin wrapper over one SQLite DB with `sqlite-vec` loaded. Tables: `chunks` (fields, `links_to`/`tags`/`aliases` as JSON) + `vec_chunks` virtual table keyed by `chunk_id`. Methods: `upsert`, `search(embedding, k)`, `get_chunk`, `get_chunks_by_node`, `file_hashes()` (incremental indexing).

### 5.3 `retriever.py` — OBJECT 1 (the product)
```python
class Retriever:
    def __init__(self, config: Config): ...
    def index(self, rebuild: bool = False) -> IndexStats:
        """parse_vault → embed → store. Incremental: hash files, skip unchanged.
        NOTE: because link resolution is two-pass and global (wikilinks),
        incremental indexing re-parses changed files but rebuilds the
        title_index over the whole vault each run (cheap; filenames/titles only)."""
    def query(self, text, k=5, expand_graph=True, hops=1) -> list[RetrievedChunk]:
        """embed query → top-k vector hits; if expand_graph, pull linked/backlinked
        node chunks up to `hops` (via='link:<src>'); de-dup; rank vector-first."""
    def get_chunk(self, chunk_id) -> Chunk: ...
    def links_of(self, node_id) -> list[str]: ...      # outgoing
    def backlinks_of(self, node_id) -> list[str]: ...   # incoming
```
No LLM anywhere in this file.

### 5.4 `generate/generator.py` — OBJECT 2 (optional, extra: generate)
```python
class Generator:
    def __init__(self, retriever: Retriever, backend="ollama", model="llama3.2:3b"): ...
    def answer(self, question: str, k: int = 5) -> Answer:
        """retriever.query() → prompt with chunks + titles for citation →
        Ollama → Answer(text, sources). Model must answer ONLY from context."""
```
Composes over a `Retriever`; never re-implements retrieval.

### 5.5 `agent/graph.py` — OPTIONAL, **BUILD LAST** (extra: agent)
Adaptive multi-hop traversal (Corrective/Self-RAG, specialized to the note graph). Spec now, build last.

State: `question`, `retrieved`, `visited` (node_ids), `hops`, `max_hops`, `decision` (`expand`|`answer`), `answer`.
Nodes: `retrieve` (initial query, no expansion) → `reflect` (LLM grades sufficiency; if not, names relevant linked node_ids via `links_of`/`backlinks_of` minus `visited`) → `expand` (fetch those, update `visited`, `hops += 1`) → `answer`.
Edges: `retrieve→reflect`; `reflect→expand` (if `decision==expand` and `hops<max_hops`); `expand→reflect` (cycle); `reflect→answer` (sufficient or cap); `answer→END`.
Constraints: reuse `Retriever.query`/`links_of`/`backlinks_of` only; `max_hops` default 3 hard cap; `visited` prevents loops.

## 6. Config (`config.py`)
Resolution order (first wins): `--vault` flag → env `ORG_RAG_VAULT` → `./.org-rag.toml` → `~/.config/org-rag/config.toml` → default `~/org`.
Fields: `vault_path`, `db_path` (default `~/.local/share/org-rag/index.db`), `file_extensions` (default `[".org", ".md", ".markdown"]`), `note_backend` (`auto`/`org-roam`/`denote`/`obsidian`/`plain`, default `auto`), `embed_model`, `generate.model`, `generate.backend`. Ship `.org-rag.toml.example`.

## 7. CLI (`cli.py`, typer)
```
org-rag index   [--vault PATH] [--backend auto|org-roam|denote|obsidian|plain] [--rebuild]
org-rag query   "QUESTION" [-k N] [--no-expand] [--hops N]      # Retriever only
org-rag ask     "QUESTION" [-k N] [--model NAME]                # Generator (extra: generate)
org-rag agent   "QUESTION" [--max-hops N]                       # Agent (extra: agent)
org-rag config                                                  # print resolved config
```
`query` output: ranked list with score, title, file_path, snippet, and `↳ linked from <title>` for graph-expanded hits.

## 8. Emacs wrapper (`org-rag.el`, optional)
Shell out to the CLI; render results in a dedicated org buffer. Each result links back to its source: `[[id:…]]` (roam), `[[denote:…]]` (Denote-org), or `[[file:…]]` (Markdown/Obsidian notes, since Emacs opens them as files). Commands: `org-rag-query`, `org-rag-ask`, `org-rag-agent`. Display only.

## 9. Tests & fixtures
Three tiny fixture vaults so every (format × backend) path is exercised, all sharing the same cross-note synthesis scenario (e.g. `sleep-hygiene` ↔ `coffee-sleep` ↔ a dated daily note with a remedy ↔ a `deep-work` backlink):
- `roam_vault/` — `.org`, `:ID:` drawers, `[[id:]]` links.
- `denote_vault/` — mixed `.org` and `.md` Denote notes; `[[denote:]]` and `[desc](denote:ID)` links; `#+identifier:` / YAML `identifier`.
- `obsidian_vault/` — `.md` with YAML front matter (title, tags, aliases) and `[[Wikilink]]`, `[[Note|alias]]`, `[[Note#heading]]`.

Tests: `test_formats.py` (Org vs Markdown structural parsing, code-fence false-positive avoidance, YAML front matter); `test_resolvers.py` (each resolver claims/normalizes correctly; wikilink resolution via title_index; `auto` selection); `test_parser.py` (drawers stripped, two-pass resolution, link description retained in text); `test_retriever.py` (index→query returns expected note); `test_graph_expansion.py` (a semantically-distant but linked note appears when `expand_graph=True`, absent when `False` — verified on ALL THREE vaults).

## 10. README requirements
- Pitch + ASCII diagram of the tiers (formats/resolvers → core → generate → agent → elisp).
- 60-second quickstart (`pip install -e .`, `org-rag index`, `org-rag query "..."`).
- **"Supported note systems"**: org-roam (org), Denote (org + markdown), Obsidian/Logseq (markdown wikilinks), and plain org/markdown — via pluggable format parsers + link resolvers; database-free.
- **"When this is overkill"**: for a tiny vault just paste notes into an LLM; org-rag earns its keep at scale, and its real contribution is graph-aware retrieval that flat file access ignores.
- Note that LLM size is rarely the RAG bottleneck; retrieval quality is.
- Include the §11 "Prior art" content.

## 11. Prior art & how org-rag differs (put in README)
The org/markdown semantic-search space is active as of late 2025. Acknowledge it — it signals diligence and sharpens the contribution.

Existing work: **ELISA** (`s-kostyaev/elisa`, in-Emacs RAG, sqlite-vss + Ollama); **emacs-rag-libsql** / **org-db-v3** (`jkitchin/…`, Python server + thin elisp, semantic/FTS/hybrid + reranking + heading nav — the closest sibling); **rag-client** (`jwiegley/rag-client`); **Khoj** (multi-app, supports org + markdown, heavier); **lgmoneda's "Semantic Search for Org-roam"** (2023 DIY writeup).

How org-rag differs (lead with these):
1. **Graph-aware retrieval** — walks links + backlinks across `[[id:]]`/`denote:`/wikilinks, surfacing connected notes pure-similarity search misses.
2. **Agentic multi-hop traversal** (optional) — a question-driven adaptive graph walk, not a fixed hop count.
3. **Format- and backend-neutral, database-free** — one codebase covers Org and Markdown across org-roam, Denote, Obsidian/Logseq, and plain notes; builds its own index, so it needs no `org-roam.db` (and works for Denote/Obsidian, which have none).
4. **Lightweight** — ONNX embeddings (no PyTorch) + single-file `sqlite-vec`; runs in under a minute.

Honest note: vanilla semantic search over notes is effectively solved; org-rag's real contribution is the graph layer. Lean into traversal.

## 12. Build order
1. `models` + `config` + **`formats`** + **`resolvers`** + `parser` (two-pass) + `store`.
2. `Retriever` + `index`/`query` + CLI `index`/`query` + formats/resolvers/parser/retriever/graph tests on ALL THREE fixture vaults. **← ship-able product.**
3. `Generator` + CLI `ask` (extra: generate).
4. `org-rag.el` wrapper.
5. **`agent/graph.py` + CLI `agent` (extra: agent) — LAST.**

Each step leaves the project runnable and tested before moving on.
