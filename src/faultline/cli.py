"""Command-line interface: ``faultline diagnose "symptom"``."""

import time
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from faultline.agent import AgentConfig, run_agent
from faultline.backends.factory import BackendConfigError, Provider, make_backend
from faultline.backends.openai_compat import OpenAICompatBackend
from faultline.bench.gen import Instance, TemplateError, generate
from faultline.executors import Executor, ExecutorError
from faultline.executors.local import LocalExecutor
from faultline.executors.podman import DEFAULT_IMAGE, PodmanExecutor, Sandbox, SandboxSpec
from faultline.prompts import DEFAULT_PROMPT_ID
from faultline.tools import default_tools
from faultline.tracing import Event, Tracer

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console(stderr=True)

PREVIEW_LINES = 8


def _make_backend(
    provider: Provider,
    model: str | None,
    base_url: str | None,
    think: bool | None,
    min_interval: float,
) -> OpenAICompatBackend:
    try:
        return make_backend(provider, model, base_url, think, min_interval)
    except BackendConfigError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None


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


def _inject(instance: Instance, sandbox: Sandbox, tracer: Tracer, quiet: bool) -> None:
    """Break the sandbox with a scenario instance, as root, before the agent starts."""
    t0 = time.monotonic()
    result = sandbox.executor(user=None).run(["bash", "-c", instance.inject], timeout=120)
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip()[-500:]
        raise ExecutorError(f"injecting {instance.template_id} failed: {detail}")
    tracer.emit(
        "scenario",
        template_id=instance.template_id,
        seed=instance.seed,
        split=instance.split,
        digest=instance.digest,
        inject_s=round(time.monotonic() - t0, 2),
    )
    if not quiet:
        console.print(
            Text(f"scenario {instance.template_id} seed {instance.seed}: injected", "dim")
        )


@app.command()
def diagnose(
    symptom: Annotated[
        str | None,
        typer.Argument(help="What is wrong, in plain words. Default with --scenario: its report."),
    ] = None,
    provider: Annotated[
        Provider, typer.Option(help="Model provider: local Ollama, or Gemini (needs a key).")
    ] = Provider.ollama,
    model: Annotated[
        str | None, typer.Option(help="Model name. Default: the provider's default model.")
    ] = None,
    base_url: Annotated[
        str | None, typer.Option(help="OpenAI-compatible API URL. Default: the provider's.")
    ] = None,
    max_steps: Annotated[int, typer.Option(min=1, help="Tool-call rounds.")] = 15,
    max_context_tokens: Annotated[
        int, typer.Option(min=1000, help="Per-call conversation limit; keep below the window.")
    ] = 12_000,
    prompt: Annotated[str, typer.Option(help="System prompt version.")] = DEFAULT_PROMPT_ID,
    think: Annotated[
        bool | None,
        typer.Option(
            help="Reasoning before each reply. Default: off on Ollama, the model's default "
            "on Gemini, which can only lower it."
        ),
    ] = None,
    min_interval: Annotated[
        float, typer.Option(min=0, help="Minimum seconds between model requests (rate limits).")
    ] = 0.0,
    container: Annotated[
        str | None, typer.Option(help="Diagnose this running Podman container, not the host.")
    ] = None,
    image: Annotated[
        str | None,
        typer.Option(
            help=f"Start a fresh sandbox container from this image (e.g. {DEFAULT_IMAGE}), "
            "diagnose it, then remove it."
        ),
    ] = None,
    keep: Annotated[
        bool, typer.Option(help="Keep the sandbox container after the run, for inspection.")
    ] = False,
    scenario: Annotated[
        str | None,
        typer.Option(
            help="Break a fresh sandbox with this scenario template, then diagnose it; "
            "the symptom defaults to the scenario's user report."
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the --scenario instance.")] = 0,
    allow_test: Annotated[
        bool,
        typer.Option(
            help="Allow a test-split scenario. Test results are for milestones only: looking "
            "at them while developing leaks the test set into your decisions."
        ),
    ] = False,
    as_user: Annotated[
        str, typer.Option(help="User that runs the agent's commands in the container.")
    ] = "faultline",
    trace_dir: Annotated[Path, typer.Option(help="Where to write JSONL traces.")] = Path("traces"),
    trace: Annotated[bool, typer.Option(help="Write a JSONL trace.")] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Print only the answer.")] = False,
) -> None:
    """Diagnose a problem on this machine, or in a container, with read-only tools."""
    if sum(x is not None for x in (container, image, scenario)) > 1:
        console.print("[red]Give only one of --container, --image and --scenario.[/red]")
        raise typer.Exit(1)
    instance = None
    if scenario:
        try:
            instance = generate(scenario, seed)
        except TemplateError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1) from None
        if instance.split == "test" and not allow_test:
            console.print(
                f"[red]{scenario} is in the test split; pass --allow-test to run it.[/red]"
            )
            raise typer.Exit(1)
        image = instance.image
        symptom = symptom or instance.user_report
    if not symptom:
        console.print("[red]Describe the problem, or give --scenario.[/red]")
        raise typer.Exit(1)
    backend = _make_backend(provider, model, base_url, think, min_interval)
    cfg = AgentConfig(max_steps=max_steps, max_context_tokens=max_context_tokens, prompt_id=prompt)
    listener = None if quiet else _show_event
    tracer = Tracer.to_dir(trace_dir, listener) if trace else Tracer(listener=listener)

    with ExitStack() as stack:
        stack.enter_context(tracer)
        executor: Executor = LocalExecutor()
        try:
            if image:
                sandbox = Sandbox(SandboxSpec(image=image), keep=keep)
                timing = stack.enter_context(sandbox).timing
                assert timing is not None
                tracer.emit("sandbox", container=sandbox.name, image=image, **vars(timing))
                if not quiet:
                    console.print(
                        Text(
                            f"sandbox {sandbox.name}: booted in {timing.booted_s:.2f}s "
                            f"({timing.state})",
                            "dim",
                        )
                    )
                container = sandbox.name
                if instance is not None:
                    _inject(instance, sandbox, tracer, quiet)
            if container:
                podman = PodmanExecutor(container, user=as_user)
                podman.check()
                executor = podman
        except ExecutorError as e:
            console.print(f"[red]{e}[/red]")
            tracer.close()
            # No run took place, so an empty trace file would only clutter the trace folder.
            if tracer.path and tracer.path.stat().st_size == 0:
                tracer.path.unlink()
            raise typer.Exit(1) from None
        result = run_agent(symptom, backend, default_tools(), executor, cfg, tracer)
        if image and keep:
            console.print(f"Kept container {container}; remove it with: podman rm -f {container}")

    if instance is not None and not quiet:
        gt = instance.ground_truth
        console.print(
            Panel(
                Text(f"{gt.root_cause}\n\nkey facts: {gt.key_facts}"),
                title=f"Ground truth: {instance.template_id} seed {instance.seed} "
                "(not shown to the agent)",
                border_style="blue",
            )
        )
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


@app.command()
def bench(
    config: Annotated[Path, typer.Argument(help="Benchmark config, e.g. bench/configs/x.yaml.")],
    out: Annotated[
        Path | None, typer.Option(help="Results folder. Default: runs/<config name>.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Run at most this many unfinished trials.")
    ] = None,
) -> None:
    """Run the agent on a config's scenario instances and grade every run (resumable)."""
    from faultline.bench import harness

    try:
        cfg = harness.load_config(config)
        out_dir = out or harness.RUNS_DIR / cfg.name
        results, errors = harness.run_bench(
            cfg, out_dir, progress=lambda line: console.print(Text(line, "dim")), limit=limit
        )
    except (ValueError, TemplateError, BackendConfigError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    typer.echo(harness.summary(results))
    typer.echo(harness.headline(results))
    if errors:
        console.print(
            f"[yellow]{len(errors)} trials hit infrastructure errors and were not recorded; "
            "run the same command again to retry them.[/yellow]"
        )
        raise typer.Exit(1)
