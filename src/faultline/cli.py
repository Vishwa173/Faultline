"""Command-line interface: ``faultline diagnose "symptom"``."""

import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from faultline.agent import AgentConfig, run_agent
from faultline.backends.openai_compat import OLLAMA_URL, OpenAICompatBackend
from faultline.executors import Executor, ExecutorError
from faultline.executors.local import LocalExecutor
from faultline.executors.podman import PodmanExecutor
from faultline.prompts import DEFAULT_PROMPT_ID
from faultline.tools import default_tools
from faultline.tracing import Event, Tracer

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console(stderr=True)

PREVIEW_LINES = 8


@app.callback()
def main() -> None:
    """Faultline: an AI agent that diagnoses Linux failures with read-only tools."""


def _show_event(event: Event) -> None:
    """Render agent progress as it happens."""
    kind = event["event"]
    if kind == "model_call":
        tokens = event["prompt_tokens"] + event["completion_tokens"]
        console.print(
            Text(f"[step {event['step']}] model {event['latency_s']:.1f}s, {tokens} tokens", "dim")
        )
        if event["content"] and event["content"].strip():
            console.print(Text(event["content"].strip(), "italic"))
        if not event["tool_calls"]:
            console.print(
                Text("  no tool call: the model is asked to submit or continue", "yellow")
            )
    elif kind == "tool_call":
        args = event["arguments"]
        if isinstance(args, dict):
            target = args.get("command") or args.get("path") or args.get("pattern") or ""
            reason = args.get("reason")
        else:
            target, reason = str(args), None
        console.print(Text.assemble(("→ ", "cyan"), (event["name"], "bold cyan"), f" {target}"))
        if event.get("skipped"):
            console.print(Text(f"  {event['output']}", "dim"))
            return
        if reason:
            console.print(Text(f"  {reason}", "dim"))
        lines = event["output"].splitlines()
        preview = "\n".join(f"  {line}" for line in lines[:PREVIEW_LINES])
        if len(lines) > PREVIEW_LINES:
            preview += f"\n  … {len(lines) - PREVIEW_LINES} more lines"
        console.print(Text(preview, "dim" if event["ok"] else "red"))


@app.command()
def diagnose(
    symptom: Annotated[str, typer.Argument(help="What is wrong, in plain words.")],
    model: Annotated[str, typer.Option(help="Model name on the server.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option(help="OpenAI-compatible API URL.")] = OLLAMA_URL,
    max_steps: Annotated[int, typer.Option(min=1, help="Tool-call rounds.")] = 15,
    max_context_tokens: Annotated[
        int, typer.Option(min=1000, help="Per-call conversation limit; keep below the window.")
    ] = 12_000,
    prompt: Annotated[str, typer.Option(help="System prompt version.")] = DEFAULT_PROMPT_ID,
    think: Annotated[bool, typer.Option(help="Let the model reason before each reply.")] = False,
    container: Annotated[
        str | None, typer.Option(help="Diagnose this running Podman container, not the host.")
    ] = None,
    as_user: Annotated[
        str, typer.Option(help="User that runs the agent's commands in the container.")
    ] = "faultline",
    trace_dir: Annotated[Path, typer.Option(help="Where to write JSONL traces.")] = Path("traces"),
    trace: Annotated[bool, typer.Option(help="Write a JSONL trace.")] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Print only the answer.")] = False,
) -> None:
    """Diagnose a problem on this machine, or in a container, with read-only tools."""
    backend = OpenAICompatBackend(
        model,
        base_url=base_url,
        api_key=os.environ.get("FAULTLINE_API_KEY", "ollama"),
        reasoning_effort=None if think else "none",
    )
    executor: Executor = LocalExecutor()
    if container:
        podman = PodmanExecutor(container, user=as_user)
        try:
            podman.check()
        except ExecutorError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1) from None
        executor = podman
    cfg = AgentConfig(max_steps=max_steps, max_context_tokens=max_context_tokens, prompt_id=prompt)
    listener = None if quiet else _show_event
    tracer = Tracer.to_dir(trace_dir, listener) if trace else Tracer(listener=listener)

    with tracer:
        result = run_agent(symptom, backend, default_tools(), executor, cfg, tracer)

    if result.answer and quiet:
        typer.echo(result.answer)
    elif result.diagnosis:
        title = f"Diagnosis ({result.diagnosis.confidence} confidence)"
        console.print(Panel(Markdown(result.answer or ""), title=title, border_style="green"))
    elif result.answer:
        title = "Unstructured answer (no valid submit_diagnosis)"
        console.print(Panel(Markdown(result.answer), title=title, border_style="yellow"))
    else:
        console.print(f"[red]No diagnosis: the run stopped ({result.stop_reason}).[/red]")

    if not quiet:
        summary = (
            f"stop: {result.stop_reason} · steps: {result.steps} · tool calls: "
            f"{result.tool_calls} ({result.tool_errors} errors) · tokens: {result.usage.total}"
        )
        if tracer.path:
            summary += f" · trace: {tracer.path}"
        console.print(Text(summary, "dim"))
    raise typer.Exit(0 if result.answer else 2)
