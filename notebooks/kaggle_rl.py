"""Kaggle script kernel: GRPO on SFT v2, with rollouts served by llama.cpp through the laptop's Gym.

``push_kaggle.py --rl CONFIG`` fills in PARAMS and pushes this file as a private kernel, with
the SFT training kernel's output attached (its LoRA adapter). The kernel:

1. clones the repository at the pushed commit and installs the training libraries;
2. merges the SFT adapter into fp16 weights: the RL base (``faultline.train.grpo``);
3. builds llama.cpp with CUDA and quantizes the base to Q4_K_M, the format Ollama serves;
4. runs GRPO steps: rollouts by ``llama-server`` (GPU 1) with the latest RL adapter, through the
   Gym, then one policy update (the model split across both GPUs), then the adapter is
   converted to GGUF and the server restarted with it;
5. merges the final RL adapter and writes a Q4_K_M GGUF, which a bench kernel imports with
   ``--gguf`` to measure it on dev under the same serving as the base and SFT models.

``plumbing`` runs 2 small steps (the second serves a converted adapter) and every later stage:
it checks the whole chain before real GPU hours are spent on it.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PARAMS = json.loads("""__PARAMS__""")
WORK = Path("/kaggle/working")
REPO = WORK / "faultline"
SCRATCH = Path("/tmp/faultline")  # not saved as output, and not under the 20 GB output cap
LLAMA = SCRATCH / "llama.cpp"
SERVER_URL = "http://127.0.0.1:8080"


def sh(cmd: str, check: bool = True, env: dict | None = None) -> int:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, env=env).returncode


def stage(name: str, summary: dict, started: float) -> None:
    summary.setdefault("minutes", {})[name] = round((time.monotonic() - started) / 60, 1)
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"== {name}: {summary['minutes'][name]} min", flush=True)


def find_adapter(under: str = "sft", seconds: float = 600) -> Path:
    """An adapter in an attached kernel's output: ``sft/adapter`` (the SFT training kernel) or
    ``grpo/adapter`` (an earlier RL kernel, to resume from)."""
    deadline = time.monotonic() + seconds
    while True:
        found = [p.parent for p in Path("/kaggle/input").rglob("adapter_config.json")
                 if p.parent.name == "adapter" and p.parent.parent.name == under]  # fmt: skip
        if found:
            print(f"{under} adapter: {found[0]}", flush=True)
            return found[0]
        if time.monotonic() > deadline:
            sh("find /kaggle/input -maxdepth 5 | head -50", check=False)
            raise FileNotFoundError(f"no {under}/adapter under /kaggle/input")
        time.sleep(15)


def last_step(adapter: Path) -> int:
    """The last step of the run that saved ``adapter`` (its ``steps.jsonl`` sits beside it)."""
    lines = (adapter.parent / "steps.jsonl").read_text().splitlines()
    return json.loads(lines[-1])["step"]


def gguf_q4(merged: Path, dest: Path) -> None:
    """Convert merged fp16 weights to a Q4_K_M GGUF (the f16 intermediate is deleted)."""
    f16 = SCRATCH / "f16.gguf"
    sh(f"PYTHONPATH={LLAMA / 'gguf-py'} python {LLAMA / 'convert_hf_to_gguf.py'} {merged} "
       f"--outtype f16 --outfile {f16} > /dev/null")  # fmt: skip
    sh(f"{LLAMA / 'build' / 'bin' / 'llama-quantize'} {f16} {dest} Q4_K_M > /dev/null")
    f16.unlink()


class LlamaServer:
    """``llama-server`` on GPU 1, restarted with each new adapter.

    The server can rescale adapters it loaded at start-up but not load new files, so a new
    adapter means a restart (the Q4_K_M model reloads in seconds from the page cache)."""

    def __init__(self, model: Path, base: Path, slots: int, context: int):
        self.model, self.base, self.slots, self.context = model, base, slots, context
        self.proc: subprocess.Popen | None = None
        self.log = (WORK / "llama-server.log").open("a")
        self.n = 0

    def convert(self, adapter: Path) -> Path:
        self.n += 1
        out = SCRATCH / f"rl-lora-{self.n}.gguf"
        sh(f"PYTHONPATH={LLAMA / 'gguf-py'} python {LLAMA / 'convert_lora_to_gguf.py'} "
           f"{adapter} --base {self.base} --outtype f16 --outfile {out} > /dev/null")  # fmt: skip
        return out

    def serve(self, adapter: Path | None) -> None:
        lora = self.convert(adapter) if adapter else None
        self.stop()
        cmd = [
            str(LLAMA / "build" / "bin" / "llama-server"), "-m", str(self.model),
            "--host", "127.0.0.1", "--port", "8080", "-ngl", "99",
            "-c", str(self.context * self.slots), "--parallel", str(self.slots),
            "--no-webui",
        ]  # fmt: skip
        if lora:
            cmd += ["--lora", str(lora)]
        print("$", " ".join(cmd), flush=True)
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "1"}
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 600
        while True:
            try:
                urllib.request.urlopen(f"{SERVER_URL}/health", timeout=5).read()
                break
            except OSError:
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("llama-server did not start; see its log") from None
                time.sleep(2)
        if lora:
            loaded = json.loads(urllib.request.urlopen(f"{SERVER_URL}/lora-adapters").read())
            print("adapters:", json.dumps(loaded), flush=True)
            assert loaded and loaded[0]["scale"] == 1.0, "the RL adapter is not applied"
        for old in SCRATCH.glob("rl-lora-*.gguf"):
            if old != lora:
                old.unlink()

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=60)
            self.proc = None


def main() -> None:
    summary: dict = {"params": {k: v for k, v in PARAMS.items() if k != "token"}}
    t0 = time.monotonic()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh(f"git clone --quiet {PARAMS['repo']} {REPO}")
    sh(f"git -C {REPO} checkout --quiet {PARAMS['commit']}")
    sh("pip install --quiet -U transformers peft bitsandbytes accelerate flash-linear-attention")
    sh("pip install --quiet sentencepiece protobuf")
    sh(f"pip install --quiet -e {REPO}")
    sys.path.insert(0, str(REPO / "src"))
    stage("setup", summary, t0)

    from faultline.backends.llamacpp import LlamaCppBackend
    from faultline.bench.harness import instances, load_config
    from faultline.gym.client import GymClient, run_remote_trial
    from faultline.train import grpo
    from faultline.train.sft import merge

    t = time.monotonic()
    merged = SCRATCH / "merged"
    merge(PARAMS["base_model"], str(find_adapter("sft")), str(merged))
    stage("merge sft", summary, t)

    t = time.monotonic()
    sh(f"git clone --quiet --depth 1 https://github.com/ggml-org/llama.cpp {LLAMA}")
    # NO_VMM: Kaggle's CUDA toolkit has no libcuda to link (CMake: CUDA::cuda_driver not
    # found); without virtual memory management ggml needs only the runtime.
    flags = "-DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF"
    flags += " -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
    sh(f"cmake -S {LLAMA} -B {LLAMA / 'build'} {flags} > /dev/null")
    sh(f"cmake --build {LLAMA / 'build'} --target llama-server llama-quantize -j 4 > /dev/null")
    base_q4 = SCRATCH / "base-Q4_K_M.gguf"
    gguf_q4(merged, base_q4)
    stage("llama.cpp", summary, t)

    bench = load_config(REPO / PARAMS["bench"])
    cfg_args = {"merged": str(merged), "out_dir": str(WORK / "grpo"), **PARAMS["grpo"]}
    if PARAMS["plumbing"]:
        cfg_args |= {"steps": 2, "prompts_per_step": 2, "save_every": 1}
    if PARAMS.get("resume"):
        earlier = find_adapter("grpo")
        start = SCRATCH / "resume-adapter"  # /kaggle/input is read-only
        shutil.copytree(earlier, start)
        cfg_args |= {"init_adapter": str(start), "first_step": last_step(earlier) + 1}
    cfg = grpo.GRPOConfig(**cfg_args)
    summary["grpo"] = cfg_args

    client = GymClient(PARAMS["server"], PARAMS["token"])
    health = client.health()
    print("gym:", json.dumps(health), flush=True)
    if not PARAMS["commit"].startswith(health["git_commit"].removesuffix("-dirty")):
        raise SystemExit(f"the Gym server runs {health['git_commit']}, not {PARAMS['commit']}")

    t = time.monotonic()
    policy = grpo.Policy(cfg)
    server = LlamaServer(base_q4, merged, slots=bench.parallel, context=PARAMS["context"])
    traces = WORK / "traces"

    def backend(_cfg):
        return LlamaCppBackend(bench.model or "faultline-rl", SERVER_URL,
                               temperature=bench.temperature or 1.0)  # fmt: skip

    def run_trial(ref):
        return run_remote_trial(client, bench, ref, traces, backend)

    # Instances an earlier run (plumbing, pilot) already has results for: the Gym refuses them.
    plan = client.plan(bench, health["git_commit"])  # its own short form, checked above
    used = grpo.used_instances(plan, bench.trials, instances(bench))
    print(f"instances already used: {len(used)}", flush=True)
    summary["instances_used_before"] = len(used)

    rollout = grpo.remote_rollouts(run_trial, traces, bench.parallel)
    history = grpo.train(cfg, bench, rollout, policy, server.serve, used=used)
    server.stop()
    summary["steps"] = [{k: h[k] for k in ("step", "reward", "verified_fix", "root_cause")
                         if k in h} for h in history]  # fmt: skip
    stage("grpo", summary, t)

    adapter = WORK / "grpo" / "adapter"
    if adapter.exists():
        t = time.monotonic()
        del policy
        merged_rl = SCRATCH / "merged-rl"
        merge(str(merged), str(adapter), str(merged_rl))
        shutil.rmtree(merged, ignore_errors=True)
        gguf_q4(merged_rl, WORK / f"{PARAMS['model_name']}-Q4_K_M.gguf")
        shutil.rmtree(merged_rl, ignore_errors=True)
        stage("gguf", summary, t)

    shutil.rmtree(REPO, ignore_errors=True)
    stage("total", summary, t0)


if __name__ == "__main__":
    main()
