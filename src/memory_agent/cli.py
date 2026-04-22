"""Command-line interface for memory-agent."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from memory_agent import __version__
from memory_agent.agent import MemoryAgent
from memory_agent.config import Config, load_config

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )


def _load(config_path: Path | None) -> Config:
    if config_path:
        return load_config(config_path)
    default = Path("configs/default.yaml")
    return load_config(default) if default.exists() else Config()


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="memory-agent")
def main() -> None:
    """Knowledge bases & memory for agentic AI."""


@main.command()
@click.argument("folder", type=click.Path(exists=True, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--reset", is_flag=True, help="Clear the knowledge base before ingesting.")
@click.option("-v", "--verbose", is_flag=True)
def ingest(folder: Path, config: Path | None, reset: bool, verbose: bool) -> None:
    """Ingest a FOLDER (or file) of .txt / .md docs into the knowledge base."""
    _setup_logging(verbose)
    cfg = _load(config)
    agent = MemoryAgent(cfg)

    if reset:
        agent.reset_knowledge_base()
        console.print("[yellow]Knowledge base cleared.[/]")

    with console.status(f"Ingesting {folder}…"):
        n = agent.ingest_folder(folder)
    console.print(f"[bold green]✓ Indexed {n} chunk(s).[/] Store now holds {agent.store.count()}.")


@main.command()
@click.argument("question")
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--show-sources", is_flag=True, help="Print retrieved chunks.")
@click.option("-v", "--verbose", is_flag=True)
def ask(question: str, config: Path | None, show_sources: bool, verbose: bool) -> None:
    """Ask a single QUESTION."""
    _setup_logging(verbose)
    cfg = _load(config)
    agent = MemoryAgent(cfg)
    resp = agent.ask(question)

    tag = "LLM" if resp.used_llm else "extractive-fallback"
    console.print(Panel(resp.answer, title=f"Answer ({tag})", border_style="cyan"))

    if show_sources and resp.retrieved:
        table = Table(title="Retrieved Sources")
        table.add_column("#", style="dim")
        table.add_column("Source")
        table.add_column("Score", justify="right")
        table.add_column("Preview")
        for i, d in enumerate(resp.retrieved, 1):
            src = d.metadata.get("filename") or d.metadata.get("source") or "?"
            preview = (d.text[:80] + "…") if len(d.text) > 80 else d.text
            table.add_row(str(i), str(src), f"{d.score:.2f}", preview)
        console.print(table)


@main.command()
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-v", "--verbose", is_flag=True)
def chat(config: Path | None, verbose: bool) -> None:
    """Interactive chat loop that remembers across turns."""
    _setup_logging(verbose)
    cfg = _load(config)
    agent = MemoryAgent(cfg)

    console.print(
        Panel.fit(
            "[bold]memory-agent chat[/] — type [cyan]/help[/] for commands, "
            "[cyan]/exit[/] to quit.",
            border_style="green",
        )
    )
    if agent.store.count() == 0:
        console.print("[yellow]⚠ Knowledge base is empty. "
                      "Run `memory-agent ingest <folder>` first.[/]\n")

    while True:
        try:
            q = console.input("[bold cyan]you ›[/] ")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        q = q.strip()
        if not q:
            continue
        if q in ("/exit", "/quit"):
            break
        if q == "/help":
            console.print("  /exit           quit")
            console.print("  /clear          clear conversation memory")
            console.print("  /facts          list long-term facts")
            console.print("  /remember k=v   store a fact (key=value)")
            console.print("  /forget k       forget a fact")
            continue
        if q == "/clear":
            agent.conversation.clear()
            console.print("[dim]conversation cleared.[/]")
            continue
        if q == "/facts":
            facts = agent.long_term.all()
            if not facts:
                console.print("[dim]no facts stored.[/]")
            for f in facts:
                console.print(f"  • [cyan]{f.key}[/] = {f.value}")
            continue
        if q.startswith("/remember "):
            payload = q[len("/remember "):]
            if "=" not in payload:
                console.print("[red]usage: /remember key=value[/]")
                continue
            k, v = payload.split("=", 1)
            agent.remember_fact(k.strip(), v.strip())
            console.print(f"[dim]remembered {k.strip()}.[/]")
            continue
        if q.startswith("/forget "):
            k = q[len("/forget "):].strip()
            ok = agent.forget_fact(k)
            console.print(f"[dim]{'forgot' if ok else 'no such fact:'} {k}[/]")
            continue

        resp = agent.ask(q)
        tag = "LLM" if resp.used_llm else "extractive"
        console.print(f"[bold magenta]agent ({tag}) ›[/] {resp.answer}\n")


@main.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
def validate(config: Path) -> None:
    """Validate a config file."""
    try:
        cfg = load_config(config)
    except Exception as e:
        console.print(f"[bold red]✗ Invalid:[/] {e}")
        sys.exit(1)
    console.print("[bold green]✓ Config valid.[/]")
    console.print(f"  Store: {cfg.knowledge_base.store}  |  Embedder: {cfg.knowledge_base.embedder}")
    console.print(f"  LLM: {cfg.llm.provider} ({cfg.llm.model})")
    console.print(f"  Memory window: {cfg.memory.conversation_window}")


if __name__ == "__main__":  # pragma: no cover
    main()
