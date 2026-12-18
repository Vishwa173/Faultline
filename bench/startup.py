"""Measure how long a sandbox container takes to start, boot and be removed.

The numbers decide whether the benchmark needs a pool of pre-started containers.
Usage:  uv run python bench/startup.py --runs 20 --parallel 4 8
"""

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from faultline.executors.local import LocalExecutor
from faultline.executors.podman import DEFAULT_IMAGE, Sandbox, SandboxSpec


def one_start(spec: SandboxSpec) -> dict[str, float]:
    box = Sandbox(spec)
    timing = box.start()
    exec_s = _exec_overhead(box)
    t0 = time.monotonic()
    box.remove()
    return {
        "created_s": timing.created_s,
        "booted_s": timing.booted_s,
        "polls": timing.polls,
        "exec_s": exec_s,
        "removed_s": time.monotonic() - t0,
    }


def _exec_overhead(box: Sandbox) -> float:
    """Median wall time of a trivial command run the way the agent runs its commands."""
    ex = box.executor()
    samples = []
    for _ in range(5):
        t0 = time.monotonic()
        ex.run(["true"], timeout=10)
        samples.append(time.monotonic() - t0)
    return statistics.median(samples)


def idle_memory_mb(spec: SandboxSpec) -> float:
    """Memory charged to one booted, idle container."""
    with Sandbox(spec) as box:
        time.sleep(2)
        out = (
            LocalExecutor()
            .run(
                ["podman", "stats", "--no-stream", "--format", "{{.MemUsage}}", box.name],
                timeout=30,
            )
            .stdout
        )
    used = out.split("/")[0].strip()
    value, unit = float(used[:-2]), used[-2:]
    return value * {"kB": 1e-3, "MB": 1.0, "GB": 1e3}[unit]


def summarise(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))]
    return {
        "median": statistics.median(ordered),
        "p90": p90,
        "min": ordered[0],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--runs", type=int, default=20, help="sequential starts")
    parser.add_argument("--parallel", type=int, nargs="*", default=[4, 8], help="batch sizes")
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args()
    spec = SandboxSpec(image=args.image)

    one_start(spec)  # warm-up: the first start also loads the image layers into the page cache
    runs = [one_start(spec) for _ in range(args.runs)]
    results: dict = {
        "image": args.image,
        "runs": args.runs,
        "sequential": {
            key: summarise([r[key] for r in runs])
            for key in ("created_s", "booted_s", "exec_s", "removed_s")
        },
        "parallel": {},
        "idle_memory_mb": idle_memory_mb(spec),
    }
    for n in args.parallel:
        t0 = time.monotonic()
        with ThreadPoolExecutor(n) as pool:
            batch = list(pool.map(one_start, [spec] * n))
        results["parallel"][n] = {
            "wall_s": time.monotonic() - t0,
            "booted_s": summarise([r["booted_s"] for r in batch]),
        }

    json.dump(results, sys.stdout, indent=2)
    print()
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
