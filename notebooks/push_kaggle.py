"""Push ``kaggle_bench.py`` as a private Kaggle kernel on two T4s, with its parameters filled in.

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server https://x.trycloudflare.com \\
        bench/configs/dev-base-qwen4b.yaml bench/configs/dev-teacher-qwen35b.yaml

The kernel runs the commit at HEAD, which must be clean and pushed (the kernel clones it). The
Gym token is written into the private kernel's source, because the Kaggle API cannot attach
Secrets to a pushed kernel: use a fresh token for each run, and stop the server afterwards.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
REPO_URL = "https://github.com/Vishwa173/Faultline"
OLLAMA_VERSION = "0.40.22"  # the laptop's version
CONTEXT = 16384  # the laptop's OLLAMA_CONTEXT_LENGTH


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def kaggle_user() -> str:
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("could not read the Kaggle username from `kaggle config view`")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--server", required=True, help="the Gym server's public URL")
    parser.add_argument("--slug", default="faultline-bench")
    parser.add_argument("--parallel", type=int, default=4, help="Ollama slots per model")
    args = parser.parse_args()

    token = os.environ.get("FAULTLINE_GYM_TOKEN", "")
    if len(token) < 32:
        sys.exit("set FAULTLINE_GYM_TOKEN to the token the server uses")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("the work tree has uncommitted changes; commit and push first")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"{commit[:12]} is not on the remote; push it first")

    runs = []
    for path in args.configs:
        cfg = yaml.safe_load(path.read_text())
        rel = path.resolve().relative_to(ROOT)
        runs.append({"name": cfg["name"], "model": cfg["model"], "config": str(rel)})
    params = {
        "repo": REPO_URL,
        "commit": commit,
        "server": args.server,
        "token": token,
        "runs": runs,
        "ollama": OLLAMA_VERSION,
        "context": CONTEXT,
        "parallel": args.parallel,
    }
    BUILD.mkdir(exist_ok=True)
    source = (HERE / "kaggle_bench.py").read_text().replace("__PARAMS__", json.dumps(params))
    (BUILD / "run.py").write_text(source)
    (BUILD / "run.py").chmod(0o600)
    meta = {
        "id": f"{kaggle_user()}/{args.slug}",
        "title": args.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"pushing {meta['id']} at {commit[:12]}: {', '.join(r['name'] for r in runs)}")
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(BUILD), "--accelerator", "NvidiaTeslaT4"],
        check=True,
    )


if __name__ == "__main__":
    main()
