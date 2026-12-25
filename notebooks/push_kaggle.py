"""Push ``kaggle_bench.py`` or ``kaggle_train.py`` as a private Kaggle kernel on two T4s.

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server https://x.trycloudflare.com \\
        bench/configs/dev-base-qwen4b.yaml bench/configs/dev-teacher-qwen35b.yaml

    python notebooks/push_kaggle.py --train data/sft/train.jsonl [--smoke] \\
        [--server URL bench/configs/dev-sft-qwen4b-v3.yaml]

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server URL \\
        --gguf faultline-train bench/configs/dev-sft-qwen4b-v3.yaml

With ``--train`` the SFT data is uploaded as a private dataset (a new version each push) and the
kernel fine-tunes, builds the Ollama model, and runs the given configs (if any) as evaluations.
With ``--gguf KERNEL`` a bench kernel instead serves the model that a finished training kernel
left as output (``--model-name``), so evaluation can run in a session of its own.

The kernel runs the commit at HEAD, which must be clean and pushed (the kernel clones it). The
Gym token is written into the private kernel's source, because the Kaggle API cannot attach
Secrets to a pushed kernel: use a fresh token for each run, and stop the server afterwards.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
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


def upload_dataset(user: str, data: Path, slug: str = "faultline-sft-data") -> str:
    """Upload ``data`` as a private Kaggle dataset, as a new version if it exists. Returns its
    reference. The kernel reads it under /kaggle/input/<slug>/."""
    stage = BUILD / "dataset"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy(data, stage / data.name)
    ref = f"{user}/{slug}"
    meta = {"title": slug, "id": ref, "licenses": [{"name": "other"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True).returncode
    if exists == 0:
        cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", git("rev-parse", "HEAD")]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage)]  # private by default
    subprocess.run(cmd, check=True)
    # A kernel pushed while its dataset is still being processed starts without it.
    for _ in range(60):
        status = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True,
                                text=True).stdout.strip()  # fmt: skip
        if status == "ready":
            return ref
        time.sleep(10)
    sys.exit(f"dataset {ref} is not ready after 10 minutes (status: {status!r})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("configs", nargs="*", type=Path)
    parser.add_argument("--server", help="the Gym server's public URL")
    parser.add_argument("--slug", help="kernel slug (default faultline-bench or faultline-train)")
    parser.add_argument("--parallel", type=int, default=4, help="Ollama slots per model")
    parser.add_argument("--train", type=Path, help="SFT data (JSONL): fine-tune instead of bench")
    parser.add_argument("--smoke", action="store_true", help="with --train: a few steps only")
    parser.add_argument("--model-name", default="faultline-sft", help="the Ollama model built")
    parser.add_argument("--sft", default="{}", help="JSON overrides for SFTConfig")
    parser.add_argument("--gguf", help="bench: serve --model-name from this kernel's output")
    args = parser.parse_args()
    slug = args.slug or ("faultline-train" if args.train else "faultline-bench")

    token = os.environ.get("FAULTLINE_GYM_TOKEN", "")
    if args.configs and (not args.server or len(token) < 32):
        sys.exit("configs need --server and FAULTLINE_GYM_TOKEN set to the server's token")
    if not args.train and not args.configs:
        sys.exit("give configs to run, or --train DATA")
    if args.gguf and args.train:
        sys.exit("--gguf is for a bench kernel; a training kernel builds its own model")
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
        "token": token if args.configs else "",
        "runs": runs,
        "ollama": OLLAMA_VERSION,
        "context": CONTEXT,
        "parallel": args.parallel,
    }
    user = kaggle_user()
    datasets, kernels = [], []
    if args.gguf:
        kernels = [args.gguf if "/" in args.gguf else f"{user}/{args.gguf}"]
        params["imports"] = [args.model_name]
    if args.train:
        dataset = upload_dataset(user, args.train)
        datasets = [dataset]
        params |= {
            "data": args.train.name,
            "smoke": args.smoke,
            "sft": json.loads(args.sft),
            "model_name": args.model_name,
            "evals": runs,
        }
    BUILD.mkdir(exist_ok=True)
    template = "kaggle_train.py" if args.train else "kaggle_bench.py"
    source = (HERE / template).read_text().replace("__PARAMS__", json.dumps(params))
    (BUILD / "run.py").write_text(source)
    (BUILD / "run.py").chmod(0o600)
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": kernels,
        "model_sources": [],
    }
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    what = f"train on {args.train}" if args.train else ", ".join(r["name"] for r in runs)
    print(f"pushing {meta['id']} at {commit[:12]}: {what}")
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(BUILD), "--accelerator", "NvidiaTeslaT4"],
        check=True,
    )


if __name__ == "__main__":
    main()
