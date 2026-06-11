"""Typer CLI entrypoints."""

from __future__ import annotations

import dataclasses

import typer

from .config import load_config
from .retriever import Retriever

app = typer.Typer(no_args_is_help=True, add_completion=False)

_VAULT_OPT = typer.Option(None, "--vault", help="Vault directory (overrides config).")
_BACKEND_OPT = typer.Option(
    None, "--backend", help="Note backend: auto|org-roam|denote|obsidian|plain."
)


def _progress_bar(done: int, total: int) -> None:
    """Single-line embedding progress: bar, percentage, chunk counts."""
    width = 30
    filled = width * done // total
    typer.echo(
        f"\rembedding [{'#' * filled}{'.' * (width - filled)}] "
        f"{100 * done // total:3d}% ({done}/{total} chunks)",
        nl=done == total,
    )


def _fail_on_runtime_error(fn):
    """Expected operational failures (no index, Ollama down) exit with a
    short message instead of a traceback."""
    try:
        return fn()
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)


@app.command()
def index(
    vault: str = _VAULT_OPT,
    backend: str = _BACKEND_OPT,
    rebuild: bool = typer.Option(False, "--rebuild", help="Drop and re-embed everything."),
):
    """Index the vault into the local sqlite-vec database."""
    config = load_config(vault, backend)
    typer.echo(f"indexing {config.vault_path} ...")
    stats = Retriever(config).index(rebuild=rebuild, on_progress=_progress_bar)
    typer.echo(
        f"indexed {stats.files} files ({stats.changed_files} changed), "
        f"{stats.chunks} chunks ({stats.embedded_chunks} embedded)"
    )


@app.command()
def query(
    question: str,
    k: int = typer.Option(5, "-k", help="Number of vector hits."),
    no_expand: bool = typer.Option(False, "--no-expand", help="Disable graph expansion."),
    hops: int = typer.Option(1, "--hops", help="Graph expansion depth."),
    vault: str = _VAULT_OPT,
    backend: str = _BACKEND_OPT,
):
    """Semantic search with link-graph expansion. No LLM involved."""
    config = load_config(vault, backend)
    retriever = Retriever(config)
    results = _fail_on_runtime_error(
        lambda: retriever.query(question, k=k, expand_graph=not no_expand, hops=hops)
    )
    if not results:
        typer.echo("no results")
        raise typer.Exit()
    for i, hit in enumerate(results, 1):
        score = f"{hit.score:.3f}" if hit.via == "vector" else " --- "
        heading = " > ".join(hit.chunk.heading_path)
        location = hit.chunk.file_path + (f" :: {heading}" if heading else "")
        typer.echo(f"{i}. [{score}] {hit.chunk.title}  ({location})")
        if hit.via.startswith("link:"):
            source_title = retriever.node_title(hit.via[len("link:"):])
            typer.echo(f"   ↳ linked from {source_title or hit.via}")
        snippet = " ".join(hit.chunk.text.split())[:200]
        if snippet:
            typer.echo(f"   {snippet}")


@app.command()
def ask(
    question: str,
    k: int = typer.Option(5, "-k", help="Number of chunks to retrieve."),
    model: str = typer.Option(None, "--model", help="Ollama model name."),
    vault: str = _VAULT_OPT,
    backend: str = _BACKEND_OPT,
):
    """Answer a question from the vault with a local LLM (extra: generate)."""
    config = load_config(vault, backend)
    try:
        from .generate.generator import Generator
    except ImportError as exc:
        typer.echo(f"the generate layer is not installed: {exc}", err=True)
        typer.echo('install with: pip install "org-rag[generate]"', err=True)
        raise typer.Exit(1)
    generator = Generator(
        Retriever(config),
        backend=config.generate_backend,
        model=model or config.generate_model,
    )
    answer = _fail_on_runtime_error(lambda: generator.answer(question, k=k))
    typer.echo(answer.text)
    typer.echo("\nsources:")
    for hit in answer.sources:
        typer.echo(f"- {hit.chunk.title} ({hit.chunk.file_path})")


@app.command()
def agent(
    question: str,
    max_hops: int = typer.Option(3, "--max-hops", help="Hard cap on graph hops."),
    model: str = typer.Option(None, "--model", help="Ollama model name."),
    vault: str = _VAULT_OPT,
    backend: str = _BACKEND_OPT,
):
    """Adaptive multi-hop traversal over the note graph (extra: agent)."""
    config = load_config(vault, backend)
    try:
        from .agent.graph import run_agent
    except ImportError as exc:
        typer.echo(f"the agent layer is not installed: {exc}", err=True)
        typer.echo('install with: pip install "org-rag[agent]"', err=True)
        raise typer.Exit(1)
    answer = _fail_on_runtime_error(
        lambda: run_agent(
            question,
            Retriever(config),
            model=model or config.generate_model,
            max_hops=max_hops,
        )
    )
    typer.echo(answer.text)
    typer.echo("\nsources:")
    for hit in answer.sources:
        typer.echo(f"- {hit.chunk.title} ({hit.chunk.file_path}) [{hit.via}]")


@app.command()
def config(
    vault: str = _VAULT_OPT,
    backend: str = _BACKEND_OPT,
):
    """Print the resolved configuration."""
    resolved = load_config(vault, backend)
    for key, value in dataclasses.asdict(resolved).items():
        typer.echo(f"{key} = {value}")


if __name__ == "__main__":
    app()
