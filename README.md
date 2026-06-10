# org-rag

Graph-aware retrieval over a personal notes vault. Works with Org and Markdown notes from org-roam, Denote, Obsidian/Logseq, or plain files.

The defining feature: retrieval **follows the note link graph** (`[[id:]]`, `denote:`, `[[Wikilinks]]`), not just vector similarity. A query surfaces connected notes the way you would navigate them yourself, including notes that share no vocabulary with the question.

```
┌─────────────────────────────────────────────────────────┐
│  org-rag.el (Emacs, optional)                            │
├─────────────────────────────────────────────────────────┤
│  Agent — adaptive multi-hop graph walk   [extra: agent]  │
├─────────────────────────────────────────────────────────┤
│  Generator — single-shot RAG          [extra: generate]  │
├─────────────────────────────────────────────────────────┤
│  Retriever — semantic search + link-graph expansion      │
│  (core product, no LLM anywhere)                         │
├─────────────────────────────────────────────────────────┤
│  formats: Org | Markdown      resolvers: id | denote |   │
│  (how files parse)            wikilink | path            │
│                               (how links resolve)        │
└─────────────────────────────────────────────────────────┘
```

## Quickstart (60 seconds)

```bash
pip install -e .
org-rag index --vault ~/org      # builds a local sqlite index
org-rag query "what did I write about deep work?"
```

That is the whole product. Optional layers:

```bash
pip install -e ".[generate]"     # org-rag ask  (needs a local Ollama)
pip install -e ".[agent]"        # org-rag agent (multi-hop traversal)
```

## Supported note systems

| System | Format | Identity | Links |
|---|---|---|---|
| org-roam | `.org` | `:ID:` property drawer | `[[id:UUID]]` |
| Denote | `.org` + `.md` | filename timestamp | `[[denote:ID]]`, `[desc](denote:ID)` |
| Obsidian / Logseq | `.md` | filename stem | `[[Wikilink]]`, `[[Note|alias]]`, `[[Note#heading]]` |
| Plain notes | `.org` + `.md` | file path | `[[file:...]]`, `[desc](path.md)` |

Two orthogonal pluggable axes make this work: a *format parser* (Org vs Markdown, chosen by extension) and a *link resolver* (chosen by backend, `auto` by default). The graph machinery never hardcodes a syntax. org-rag builds its own index, so it needs no `org-roam.db` and works for Denote and Obsidian, which have none. Mixed vaults are fine: identifiers from different systems do not collide.

## How it works

1. `org-rag index` parses the vault into chunks (one per heading/subtree), resolves every link to a canonical node id in two passes (wikilinks need a global title index), embeds the text with ONNX (`fastembed`, no PyTorch), and stores everything in a single `sqlite-vec` file. Incremental: unchanged files are not re-embedded.
2. `org-rag query` embeds the question, takes the top-k vector hits, then walks links *and backlinks* of those hits up to `--hops` away, pulling in connected notes that similarity alone would miss. Graph hits are marked `↳ linked from <note>`.
3. `org-rag ask` (optional) feeds retrieved chunks to a local LLM via Ollama and returns a cited answer. The retriever knows nothing about LLMs; this layer only composes over it.
4. `org-rag agent` (optional) runs an adaptive traversal: retrieve, let the LLM grade sufficiency, expand along the most relevant links, repeat up to `--max-hops`. A question-driven graph walk instead of a fixed hop count.

## Configuration

Resolution order (first wins): `--vault` flag → `ORG_RAG_VAULT` env var → `./.org-rag.toml` → `~/.config/org-rag/config.toml` → default `~/org`. See `.org-rag.toml.example` for all fields.

## When this is overkill

If your vault is small, skip the machinery: paste your notes into an LLM and ask. org-rag earns its keep at scale, when the vault no longer fits a context window and flat similarity search starts missing the connected note that actually holds the answer. Its real contribution is graph-aware retrieval, not semantic search. Relatedly: LLM size is rarely the RAG bottleneck. Retrieval quality is. A small local model with the right five chunks beats a frontier model with the wrong ones.

## Prior art

The org/markdown semantic-search space is active. Existing work worth knowing: [ELISA](https://github.com/s-kostyaev/elisa) (in-Emacs RAG, sqlite-vss + Ollama), John Kitchin's emacs-rag-libsql / org-db-v3 (Python server + thin elisp, semantic/FTS/hybrid search with reranking — the closest sibling), [rag-client](https://github.com/jwiegley/rag-client), [Khoj](https://github.com/khoj-ai/khoj) (multi-app, org + markdown, heavier), and lgmoneda's 2023 "Semantic Search for Org-roam" writeup.

How org-rag differs:

1. **Graph-aware retrieval.** It walks links and backlinks across `[[id:]]`, `denote:`, and wikilinks, surfacing connected notes pure-similarity search misses.
2. **Agentic multi-hop traversal** (optional). A question-driven adaptive graph walk, not a fixed hop count.
3. **Format- and backend-neutral, database-free.** One codebase covers Org and Markdown across org-roam, Denote, Obsidian/Logseq, and plain notes. It builds its own index, so no `org-roam.db` required.
4. **Lightweight.** ONNX embeddings (no PyTorch) plus single-file `sqlite-vec`. Installs and indexes in under a minute.

Honest note: vanilla semantic search over notes is effectively solved. The graph layer is the contribution here.

## Emacs

`org-rag.el` is a thin display-only wrapper that shells out to the CLI and renders results in an org buffer with clickable `[[file:]]` links back to the sources. Commands: `org-rag-query`, `org-rag-ask`, `org-rag-agent`.

## Development

```bash
uv sync --all-extras
uv run pytest
```

Tests run against three tiny fixture vaults (org-roam, Denote, Obsidian) that share the same cross-note scenario, so every format × backend path is exercised, including graph expansion. Tests inject a deterministic embedder, so they run offline.
