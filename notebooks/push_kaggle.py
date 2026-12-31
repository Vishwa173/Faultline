"""Push ``kaggle_bench.py``, ``kaggle_train.py`` or ``kaggle_rl.py`` as a private Kaggle kernel.

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server https://x.trycloudflare.com \\
        bench/configs/dev-base-qwen4b.yaml bench/configs/dev-teacher-qwen35b.yaml

    python notebooks/push_kaggle.py --train data/sft/train.jsonl [--smoke] \\
        [--server URL bench/configs/dev-sft-qwen4b-v3.yaml]

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server URL \\
        --gguf faultline-train bench/configs/dev-sft-qwen4b-v3.yaml

    FAULTLINE_GYM_TOKEN=... python notebooks/push_kaggle.py --server URL \\
        --rl bench/configs/rl-sft-v2.yaml [--plumbing] [--grpo '{"steps": 10}']

With ``--train`` the SFT data is uploaded as a private dataset (a new version each push) and the
kernel fine-tunes, builds the Ollama model, and runs the given configs (if any) as evaluations.
With ``--gguf KERNEL`` a bench kernel instead serves the model that a finished training kernel
left as output (``--model-name``), so evaluation can run in a session of its own.
With ``--rl`` the kernel runs GRPO on the SFT adapter of ``--sft-kernel``'s output, its
rollouts going through the Gym server, and leaves the RL model as a Q4_K_M GGUF. ``--resume
KERNEL --slug NEW`` continues an earlier RL kernel's adapter, numbering steps on from its last.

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
    parser.add_argument("--rl", type=Path, help="GRPO on SFT v2 with this RL bench config")
    parser.add_argument("--grpo", default="{}", help="with --rl: JSON overrides for GRPOConfig")
    parser.add_argument("--plumbing", action="store_true", help="with --rl: 2 tiny steps only")
    parser.add_argument(
        "--sft-kernel",
        default="faultline-train",
        help="with --rl: the training kernel whose SFT adapter is the RL base",
    )
    parser.add_argument(
        "--resume",
        help="with --rl: an earlier RL kernel whose grpo/adapter this run trains further",
    )
    args = parser.parse_args()
    if args.resume and (not args.rl or args.plumbing):
        sys.exit("--resume goes with --rl, and not with --plumbing")
    if args.resume and not args.slug:
        sys.exit("--resume needs its own --slug: a kernel cannot attach its own output")
    if args.rl and (args.train or args.gguf or args.configs):
        sys.exit("--rl runs on its own: no configs, --train or --gguf")
    default_slug = "faultline-rl" if args.rl else "faultline-bench"
    slug = args.slug or ("faultline-train" if args.train else default_slug)

    token = os.environ.get("FAULTLINE_GYM_TOKEN", "")
    if (args.configs or args.rl) and (not args.server or len(token) < 32):
        sys.exit("configs need --server and FAULTLINE_GYM_TOKEN set to the server's token")
    if not args.train and not args.configs and not args.rl:
        sys.exit("give configs to run, --train DATA or --rl CONFIG")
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
        "token": token if args.configs or args.rl else "",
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
    if args.rl:
        kernels = [args.sft_kernel if "/" in args.sft_kernel else f"{user}/{args.sft_kernel}"]
        if args.resume:
            kernels.append(args.resume if "/" in args.resume else f"{user}/{args.resume}")
        params |= {
            "bench": str(args.rl.resolve().relative_to(ROOT)),
            "grpo": json.loads(args.grpo),
            "plumbing": args.plumbing,
            "resume": bool(args.resume),
            "base_model": "Qwen/Qwen3.5-4B",
            "model_name": yaml.safe_load(args.rl.read_text())["model"],
        }
    BUILD.mkdir(exist_ok=True)
    template = (
        "kaggle_rl.py" if args.rl else ("kaggle_train.py" if args.train else "kaggle_bench.py")
    )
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
    if args.rl:
        what = f"GRPO with {args.rl}" + (" (plumbing)" if args.plumbing else "")
    print(f"pushing {meta['id']} at {commit[:12]}: {what}")
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(BUILD), "--accelerator", "NvidiaTeslaT4"],
        check=True,
    )


if __name__ == "__main__":
    main()
