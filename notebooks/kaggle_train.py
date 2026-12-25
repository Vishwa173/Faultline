"""Kaggle script kernel: fine-tune the student on teacher conversations, then serve it with Ollama.

``push_kaggle.py train`` fills in PARAMS and pushes this file as a private kernel, with the SFT
data attached as a private dataset. The kernel:

1. clones the repository at the pushed commit and installs the training libraries;
2. trains a QLoRA adapter (``faultline.train.sft``), the model split across both GPUs;
3. merges it into fp16 weights, quantizes it to Q4_K_M with llama.cpp and imports it into
   Ollama with the base model's renderer, parser and sampling parameters, so base and SFT
   are measured under identical serving;
4. optionally runs dev configs through the laptop's Gym server, as the bench kernel does.

``smoke`` trains a few steps on a few conversations and still runs every later stage: it checks
the whole chain before real GPU hours are spent on it.
"""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

PARAMS = json.loads("""__PARAMS__""")
WORK = Path("/kaggle/working")
REPO = WORK / "faultline"
SCRATCH = Path("/tmp/faultline")  # not saved as output, and not under the 20 GB output cap
OLLAMA = "http://127.0.0.1:11434"

# The base model's serving settings, from `ollama show qwen3.5:4b --modelfile` (Ollama 0.40.22).
# kaggle_bench.py has the same, for a model imported from this kernel's output.
MODELFILE_TAIL = """RENDERER qwen3.5
PARSER qwen3.5
PARAMETER presence_penalty 1.5
PARAMETER temperature 1
PARAMETER top_k 20
PARAMETER top_p 0.95
"""


def sh(cmd: str, check: bool = True, env: dict | None = None) -> int:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, env=env).returncode


def wait_for(url: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            urllib.request.urlopen(url, timeout=5).read()
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def stage(name: str, summary: dict, started: float) -> None:
    summary.setdefault("minutes", {})[name] = round((time.monotonic() - started) / 60, 1)
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"== {name}: {summary['minutes'][name]} min", flush=True)


def build_ollama_model(merged: Path, name: str) -> dict:
    """Quantize the merged weights to Q4_K_M with llama.cpp and import the GGUF into Ollama.

    The base model is served as Q4_K_M; Ollama 0.40 can only quantize safetensors to its newer
    formats (int4, int8, ...) and cannot quantize a GGUF, so llama.cpp's converter and
    ``llama-quantize`` (built for the CPU, one target) produce the same format the base uses.
    Returns per-tensor type counts, to compare with the base model's (`ollama show --verbose`).
    """
    llama = WORK / "llama.cpp"
    sh(f"git clone --quiet --depth 1 https://github.com/ggml-org/llama.cpp {llama}")
    sh("pip install --quiet sentencepiece protobuf")
    # Intermediates go to /tmp: /kaggle/working (the saved output) is capped at 20 GB, and the
    # merged weights (~9 GB) and the f16 GGUF (~8 GB) do not fit there together.
    f16, q4 = SCRATCH / "sft-f16.gguf", WORK / f"{name}-Q4_K_M.gguf"
    sh(
        f"PYTHONPATH={llama / 'gguf-py'} python {llama / 'convert_hf_to_gguf.py'} {merged} "
        f"--outtype f16 --outfile {f16}"
    )
    shutil.rmtree(merged, ignore_errors=True)
    sh(f"df -h {SCRATCH} {WORK}", check=False)
    sh(
        f"cmake -S {llama} -B {llama / 'build'} -DGGML_CUDA=OFF -DLLAMA_CURL=OFF "
        "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > /dev/null"
    )
    sh(f"cmake --build {llama / 'build'} --target llama-quantize -j 4 > /dev/null")
    sh(f"{llama / 'build' / 'bin' / 'llama-quantize'} {f16} {q4} Q4_K_M > /dev/null")
    f16.unlink()
    types = subprocess.run(
        [
            "python", "-c",
            "import sys, json, collections; sys.path.insert(0, sys.argv[2]); "
            "from gguf import GGUFReader; r = GGUFReader(sys.argv[1]); "
            "print(json.dumps(collections.Counter(t.tensor_type.name for t in r.tensors)))",
            str(q4), str(llama / "gguf-py"),
        ],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    print("tensor types:", types, flush=True)
    (WORK / "Modelfile").write_text(f"FROM {q4}\n{MODELFILE_TAIL}")
    sh(f"ollama create {name} -f {WORK / 'Modelfile'}")
    return {"gguf": q4.name, "tensor_types": json.loads(types)}


def find_data(name: str, seconds: float = 600) -> Path:
    """The attached dataset's file, wherever Kaggle mounted it under /kaggle/input (the layout
    has changed between Kaggle versions), waiting for a mount that is still being prepared."""
    deadline = time.monotonic() + seconds
    while True:
        found = sorted(Path("/kaggle/input").rglob(name))
        if found:
            print(f"data: {found[0]}", flush=True)
            return found[0]
        if time.monotonic() > deadline:
            sh("find /kaggle/input -maxdepth 4 | head -50", check=False)
            raise FileNotFoundError(f"{name} is not under /kaggle/input")
        time.sleep(15)


def main() -> None:
    summary: dict = {"params": {k: v for k, v in PARAMS.items() if k != "token"}}
    t0 = time.monotonic()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh(f"git clone --quiet {PARAMS['repo']} {REPO}")
    sh(f"git -C {REPO} checkout --quiet {PARAMS['commit']}")
    sh("pip install --quiet -U transformers peft bitsandbytes accelerate flash-linear-attention")
    sh(f"pip install --quiet -e {REPO}")
    sh("pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|accelerate|flash)'")
    stage("setup", summary, t0)

    # Training: one process on GPU 0, the stats written next to the adapter.
    t = time.monotonic()
    data = find_data(PARAMS["data"])
    if PARAMS["smoke"]:
        # The longest conversations: if they fit in memory, every conversation does.
        lines = sorted(data.read_text().splitlines(), key=len, reverse=True)[:12]
        data = WORK / "smoke.jsonl"
        data.write_text("\n".join(lines) + "\n")
    sft_args = {"data": str(data), "out_dir": str(WORK / "sft"), **PARAMS["sft"]}
    if PARAMS["smoke"]:
        sft_args |= {"epochs": 1, "grad_accum": 2, "eval_fraction": 0.2}
    code = (
        "import json; from faultline.train.sft import SFTConfig, train; "
        f"s = train(SFTConfig(**json.loads({json.dumps(json.dumps(sft_args))}))); "
        "print(json.dumps({k: v for k, v in s.items() if k != 'log_history'}, indent=2))"
    )
    sh(f"python -c {json.dumps(code)}")  # both GPUs: the model is split across them
    stage("train", summary, t)

    for ckpt in (WORK / "sft").glob("checkpoint-*"):
        shutil.rmtree(ckpt, ignore_errors=True)  # the final adapter is kept, not the checkpoints
    t = time.monotonic()
    merged = SCRATCH / "merged"
    sh(f"df -h {SCRATCH} {WORK}", check=False)
    sh(
        'python -c "from faultline.train.sft import merge; '
        f"merge({PARAMS['sft'].get('base_model', 'Qwen/Qwen3.5-4B')!r}, "
        f'{str(WORK / "sft" / "adapter")!r}, {str(merged)!r})"'
    )
    stage("merge", summary, t)

    sh("command -v zstd || (apt-get update -qq && apt-get install -y -qq zstd)")
    sh(f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={PARAMS['ollama']} sh")
    ollama_env = os.environ | {
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_CONTEXT_LENGTH": str(PARAMS["context"]),
        "OLLAMA_NUM_PARALLEL": str(PARAMS["parallel"]),
        "OLLAMA_KEEP_ALIVE": "-1",
    }
    log = (WORK / "ollama.log").open("w")
    server = subprocess.Popen(
        ["ollama", "serve"], env=ollama_env, stdout=log, stderr=subprocess.STDOUT
    )
    wait_for(f"{OLLAMA}/api/version", 60)
    t = time.monotonic()
    summary["import"] = build_ollama_model(merged, PARAMS["model_name"])
    shutil.rmtree(merged, ignore_errors=True)
    sh(f"ollama show {PARAMS['model_name']}")
    stage("ollama", summary, t)

    # A one-question check that the served model answers and calls tools in the right format.
    probe = {
        "model": PARAMS["model_name"],
        "messages": [{"role": "user", "content": "List the files in /etc."}],
        "tools": [{"type": "function", "function": {
            "name": "run_command", "description": "Run a read-only command.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                           "required": ["command"]}}}],
        "reasoning_effort": "none", "temperature": 0, "max_tokens": 200,
    }  # fmt: skip
    req = urllib.request.Request(f"{OLLAMA}/v1/chat/completions", json.dumps(probe).encode(),
                                 {"Content-Type": "application/json"})  # fmt: skip
    reply = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]
    summary["probe"] = reply
    print("probe:", json.dumps(reply), flush=True)

    gym_env = os.environ | {"FAULTLINE_GYM_TOKEN": PARAMS.get("token", "")}
    for run in PARAMS["evals"]:
        t = time.monotonic()
        if run["model"] != PARAMS["model_name"]:
            sh(f"ollama pull {run['model']}")  # e.g. the base, to rerun its unfinished trials
        code = sh(
            f"cd {REPO} && faultline gym run {run['config']} --server {PARAMS['server']} "
            f"--traces {WORK / 'traces' / run['name']}",
            check=False,
            env=gym_env,
        )
        summary.setdefault("evals", {})[run["name"]] = code
        stage(f"eval {run['name']}", summary, t)

    server.terminate()
    log.close()
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.rmtree(WORK / "llama.cpp", ignore_errors=True)  # the Q4_K_M GGUF stays as output
    stage("total", summary, t0)


if __name__ == "__main__":
    main()
