"""Command-line interface: ``faultline diagnose "symptom"``."""

import subprocess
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
from faultline.bench.gen import Instance, TemplateError, generate, replay_executor, sandbox_spec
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
        image = None if instance.replay else instance.image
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
            if instance is not None and instance.replay:
                executor = replay_executor(instance)
            elif image:
                spec = sandbox_spec(instance) if instance else SandboxSpec(image=image)
                sandbox = Sandbox(spec, keep=keep)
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
        except (ExecutorError, TemplateError) as e:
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


def _results_dir(config: Path) -> tuple[str, Path]:
    from faultline.bench import harness

    try:
        cfg = harness.load_config(config)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    return cfg.name, harness.RUNS_DIR / cfg.name


@app.command()
def judge(
    config: Annotated[Path, typer.Argument(help="The benchmark config whose runs to judge.")],
    provider: Annotated[Provider, typer.Option(help="Judge model provider.")] = Provider.gemini,
    model: Annotated[str | None, typer.Option(help="Judge model. Default: per provider.")] = None,
    prompt: Annotated[str, typer.Option(help="Judge prompt version.")] = "judge_v1",
    min_interval: Annotated[
        float, typer.Option(min=0, help="Seconds between judge requests (rate limits).")
    ] = 0.0,
) -> None:
    """Judge every finished trial of a config with an LLM, then report grader agreement."""
    from faultline.bench import harness
    from faultline.bench.graders.judge import judge_results
    from faultline.bench.labels import agreement_report, labels_path, load_labels

    name, out_dir = _results_dir(config)
    backend = _make_backend(provider, model, None, None, min_interval)
    judgements, errors = judge_results(
        out_dir, backend, prompt, progress=lambda line: console.print(Text(line, "dim"))
    )
    results = harness.load_results(out_dir)
    typer.echo(agreement_report(results, judgements, load_labels(labels_path(name))))
    for e in errors:
        console.print(f"[yellow]{e}[/yellow]")
    if errors:
        raise typer.Exit(1)


def _show_case(result, inst: Instance, trace_dir: Path) -> None:
    """Everything a labeller needs for one trial, and no grader's verdict."""
    import json

    console.rule(f"{result.template_id} seed {result.seed} trial {result.trial}")
    console.print(Panel(inst.user_report, title="User report", title_align="left"))
    trace = trace_dir / result.trace
    if trace.exists():
        for line in trace.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") != "tool_call" or event.get("name") == "submit_diagnosis":
                continue
            args = event.get("arguments") or {}
            shown = args.get("command") or args.get("path") or json.dumps(args)
            mark = "" if event.get("ok", True) else " [red](rejected)[/red]"
            console.print(f"  {event.get('step'):>2} {event.get('name')}: {shown}{mark}")
            output = (event.get("output") or "").strip().splitlines()
            for out in output[:PREVIEW_LINES]:
                console.print(Text(f"       {out[:150]}", "dim"))
            if len(output) > PREVIEW_LINES:
                console.print(Text(f"       ... {len(output) - PREVIEW_LINES} more lines", "dim"))
    gt = " ".join(inst.ground_truth.root_cause.split())
    console.print(Panel(gt, title="Ground truth", title_align="left", border_style="green"))
    d = result.diagnosis
    if d is None:
        console.print(Panel("(no diagnosis submitted)", title="Diagnosis", title_align="left"))
        return
    evidence = "\n".join(f'- {e["source"]}: "{e["quote"]}"' for e in d["evidence"])
    body = f"{d['root_cause']}\n\ncategory: {d['category']}\n\nevidence:\n{evidence}"
    console.print(Panel(body, title="Diagnosis", title_align="left", border_style="cyan"))


@app.command()
def label(
    config: Annotated[Path, typer.Argument(help="The benchmark config whose runs to label.")],
    n: Annotated[int, typer.Option(min=1, help="How many unlabelled trials to label.")] = 20,
    seed: Annotated[int, typer.Option(help="Seed for the order trials are shown in.")] = 0,
) -> None:
    """Hand-label trials, blind to every grader: did the diagnosis name the right root cause?"""
    from faultline.bench import harness
    from faultline.bench.labels import (
        Label,
        append_label,
        labels_path,
        load_labels,
        pick_unlabelled,
    )

    name, out_dir = _results_dir(config)
    path = labels_path(name)
    picked = pick_unlabelled(harness.load_results(out_dir), load_labels(path), n, seed)
    if not picked:
        console.print("Nothing left to label.")
        return
    console.print(
        f"{len(picked)} trials to label into {path}. Pass: the diagnosis names the same root "
        "cause as the ground truth (the fix does not matter). p = pass, f = fail, "
        "s = skip, q = quit."
    )
    for i, r in enumerate(picked, 1):
        try:
            inst = generate(r.template_id, r.seed)
        except TemplateError as e:
            console.print(f"[yellow]skipped: {e}[/yellow]")
            continue
        if inst.digest != r.instance_digest:
            console.print(f"[yellow]skipped {r.template_id} seed {r.seed}: template changed[/]")
            continue
        _show_case(r, inst, out_dir / r.template_id)
        answer = typer.prompt(f"[{i}/{len(picked)}] verdict (p/f/s/q)").strip().lower()
        while answer not in {"p", "f", "s", "q"}:
            answer = typer.prompt("p, f, s or q").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        note = typer.prompt("note (optional)", default="", show_default=False)
        append_label(
            path,
            Label(
                config=name,
                template_id=r.template_id,
                seed=r.seed,
                trial=r.trial,
                instance_digest=r.instance_digest,
                verdict="pass" if answer == "p" else "fail",
                note=note.strip(),
                root_cause=r.diagnosis["root_cause"] if r.diagnosis else None,
            ),
        )
    console.print(f"{len(load_labels(path))} labels in {path}")


@app.command()
def report(
    configs: Annotated[
        list[Path], typer.Argument(help="Benchmark configs; the first is the paired baseline.")
    ],
    judge: Annotated[
        str, typer.Option(help="Judge whose verdicts fill the judge column.")
    ] = "judge_v1-gemini-3.5-flash-lite",
    out: Annotated[Path | None, typer.Option(help="Also write the table to this file.")] = None,
) -> None:
    """The results table: rates with cluster bootstrap intervals, one row per config."""
    from faultline.bench import harness
    from faultline.bench.graders.judge import load_judgements
    from faultline.bench.report import ConfigRun, results_table

    runs = []
    for config in configs:
        name, out_dir = _results_dir(config)
        judgements = load_judgements(out_dir, judge)
        runs.append(
            ConfigRun(
                name, harness.load_results(out_dir), judgements, judge if judgements else None
            )
        )
    table = results_table(runs)
    typer.echo(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n")
        console.print(f"Written to {out}")


@app.command()
def cleanup(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Remove without asking.")] = False,
) -> None:
    """Remove sandbox containers left behind by a killed run (Ctrl+C on bench or diagnose)."""
    from faultline.executors.podman import leftover_sandboxes, remove_sandboxes

    try:
        names = leftover_sandboxes()
    except ExecutorError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    if not names:
        console.print("No sandboxes left over.")
        return
    console.print(f"{len(names)} sandbox(es): {', '.join(names)}")
    console.print("[yellow]A benchmark or diagnose still running would lose its sandboxes.[/]")
    if not yes and not typer.confirm("Remove them?"):
        raise typer.Exit(1)
    try:
        remove_sandboxes(names)
    except ExecutorError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    console.print(f"Removed {len(names)}.")


@app.command("sft-data")
def sft_data_cmd(
    configs: Annotated[list[Path], typer.Argument(help="Teacher collection configs.")],
    out: Annotated[Path, typer.Option(help="Output JSONL.")] = Path("data/sft/train.jsonl"),
    cap: Annotated[int, typer.Option(min=1, help="Most conversations per template.")] = 30,
) -> None:
    """Turn teacher runs into SFT conversations: verified, grounded, train seeds only, capped."""
    import json

    from faultline.train import sft_data

    dirs = [_results_dir(c)[1] for c in configs]
    stats = sft_data.build_many(dirs, out, cap)
    typer.echo(json.dumps(stats, indent=2))
    if not stats["selected"]:
        raise typer.Exit(1)


replay_app = typer.Typer(no_args_is_help=True, help="Log-replay recordings.")
app.add_typer(replay_app, name="replay")


@replay_app.command("record")
def replay_record(
    out: Annotated[Path, typer.Argument(help="New folder for the recording.")],
    boot: Annotated[
        str, typer.Option(help="Boot to record: 0 is this boot, -1 the previous one.")
    ] = "0",
    file: Annotated[
        list[str] | None, typer.Option(help="A file to include (repeatable), e.g. /etc/fstab.")
    ] = None,
    command: Annotated[
        list[str] | None,
        typer.Option(help="A command whose output to include (repeatable), e.g. 'lspci -k'."),
    ] = None,
    since: Annotated[str | None, typer.Option(help="Only entries after this time.")] = None,
    until: Annotated[str | None, typer.Option(help="Only entries before this time.")] = None,
) -> None:
    """Record a boot's journal on this machine, sanitised, for a log-replay scenario."""
    import getpass
    import socket

    from faultline.bench.recording import lint, record

    host, user = socket.gethostname(), getpass.getuser()
    try:
        counts = record(out, boot, file or [], command or [], host, user, since, until)
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    console.print(f"Recorded {counts.pop('entries')} journal entries to {out}.")
    if counts:
        console.print("Replaced: " + ", ".join(f"{n} {kind}" for kind, n in counts.items()))
    problems = lint(out, forbidden=[host, user])
    for problem in problems:
        console.print(f"[yellow]check: {problem}[/yellow]")
    console.print(
        "Read the recording before you publish it: sanitising is pattern-based "
        "and cannot know every private detail."
    )
    raise typer.Exit(1 if problems else 0)


gym_app = typer.Typer(no_args_is_help=True, help="Faultline-Gym: episodes over HTTP.")
app.add_typer(gym_app, name="gym")

GYM_TOKEN_ENV = "FAULTLINE_GYM_TOKEN"


@gym_app.command("serve")
def gym_serve(
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1 (expose it with a tunnel).")] = 8800,
    max_episodes: Annotated[int, typer.Option(min=1, help="Sandboxes at once.")] = 6,
    allow_test: Annotated[
        bool, typer.Option(help="Serve test-split configs (final evaluations only).")
    ] = False,
) -> None:
    """Serve scenario episodes to a remote agent. The token is read from FAULTLINE_GYM_TOKEN."""
    import os

    from faultline.gym.server import GymServer, serve

    token = os.environ.get(GYM_TOKEN_ENV, "")
    if len(token) < 32:
        console.print(
            f"[red]Set {GYM_TOKEN_ENV} to a random token of 32+ characters, e.g. "
            "$(python -c 'import secrets; print(secrets.token_hex(32))').[/red]"
        )
        raise typer.Exit(1)
    gym = GymServer(
        allow_test=allow_test,
        max_episodes=max_episodes,
        log=lambda line: console.print(Text(f"{time.strftime('%H:%M:%S')} {line}", "dim")),
    )
    console.print(
        f"Serving episodes on 127.0.0.1:{port} at commit {gym.commit}"
        + (" (test split allowed)" if allow_test else "")
        + ". Ctrl+C stops and removes every sandbox."
    )
    try:
        serve(gym, token, port=port)
    except KeyboardInterrupt:
        console.print("Stopped.")


@gym_app.command("run")
def gym_run(
    config: Annotated[Path, typer.Argument(help="Benchmark config, e.g. bench/configs/x.yaml.")],
    server: Annotated[str, typer.Option(help="The environment server's URL.")],
    traces: Annotated[
        Path | None, typer.Option(help="Where to keep local copies of the traces.")
    ] = None,
    limit: Annotated[int | None, typer.Option(min=1, help="Run at most this many trials.")] = None,
) -> None:
    """Run a config's trials with a local model, against a remote environment server.

    Token from FAULTLINE_GYM_TOKEN. Results are written by the server, on its machine."""
    import os

    from faultline.bench import harness
    from faultline.gym.client import GymClient, GymError, run_remote

    token = os.environ.get(GYM_TOKEN_ENV, "")
    if not token:
        console.print(f"[red]Set {GYM_TOKEN_ENV}.[/red]")
        raise typer.Exit(1)
    try:
        cfg = harness.load_config(config)
        client = GymClient(server, token)
        console.print(f"Server: {client.health()}")
        results, errors = run_remote(
            cfg,
            client,
            traces or Path("traces") / "remote" / cfg.name,
            progress=lambda line: console.print(Text(line, "dim")),
            limit=limit,
        )
    except (ValueError, GymError, BackendConfigError) as e:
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
