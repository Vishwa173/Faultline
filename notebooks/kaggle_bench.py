"""Kaggle script kernel: run benchmark configs on Kaggle's GPUs against the laptop's Gym server.

``push_kaggle.py`` fills in PARAMS and pushes this file as a private kernel. The kernel clones
the repository at the exact commit the server runs, serves each config's model with Ollama (the
same server and version as the laptop, so local and Kaggle runs use the same weights and chat
template), and runs ``faultline gym run``. The server grades every trial and keeps the results;
the kernel keeps local copies of the traces in /kaggle/working.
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
OLLAMA = "http://127.0.0.1:11434"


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


def main() -> None:
    sh("nvidia-smi --query-gpu=name,memory.total,clocks.max.mem --format=csv")
    sh(f"git clone --quiet {PARAMS['repo']} {REPO}")
    sh(f"git -C {REPO} checkout --quiet {PARAMS['commit']}")
    sh("pip install --quiet uv")
    sh(f"cd {REPO} && uv sync --frozen --no-dev --quiet")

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

    gym_env = os.environ | {"FAULTLINE_GYM_TOKEN": PARAMS["token"]}
    summary = {}
    for run in PARAMS["runs"]:
        name, model = run["name"], run["model"]
        sh(f"ollama pull {model}")
        started = time.monotonic()
        code = sh(
            f"cd {REPO} && .venv/bin/faultline gym run {run['config']} "
            f"--server {PARAMS['server']} --traces {WORK / 'traces' / name}",
            check=False,
            env=gym_env,
        )
        summary[name] = {"exit": code, "minutes": round((time.monotonic() - started) / 60, 1)}
        print(f"== {name}: exit {code}, {summary[name]['minutes']} min", flush=True)
        sh(f"ollama stop {model}", check=False)
        sh("nvidia-smi --query-gpu=memory.used --format=csv", check=False)

    server.terminate()
    log.close()
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(REPO, ignore_errors=True)  # keep only traces, logs and the summary as output
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
