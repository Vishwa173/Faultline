"""The Kaggle kernel templates: bench and train serve a model the same way, the bench kernel
imports the training kernel's GGUF instead of pulling it, and the RL kernel serves its adapters."""

import ast
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def constant(path: Path, name: str):
    for node in ast.parse(path.read_text()).body:
        targets = [getattr(t, "id", None) for t in getattr(node, "targets", [])]
        if isinstance(node, ast.Assign) and name in targets:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def load(path: Path, params: str = "{}") -> dict:
    """Run a kernel template's definitions with PARAMS filled in, without calling main()."""
    source = (
        path.read_text()
        .replace("__PARAMS__", params)
        .replace('if __name__ == "__main__":', "if False:")
    )
    ns: dict = {"__name__": "kernel"}
    exec(compile(source, str(path), "exec"), ns)
    return ns


def test_bench_and_train_kernels_serve_with_the_same_settings():
    tail = constant(NOTEBOOKS / "kaggle_bench.py", "MODELFILE_TAIL")
    assert tail == constant(NOTEBOOKS / "kaggle_train.py", "MODELFILE_TAIL")
    assert "RENDERER qwen3.5\nPARSER qwen3.5\n" in tail


def test_import_gguf_finds_the_attached_file_and_creates_the_model(tmp_path):
    ns = load(NOTEBOOKS / "kaggle_bench.py")
    mounted = tmp_path / "input" / "faultline-train" / "faultline-sft-Q4_K_M.gguf"
    mounted.parent.mkdir(parents=True)
    mounted.write_bytes(b"GGUF")
    commands = []
    ns["WORK"] = tmp_path
    ns["sh"] = lambda cmd, check=True, env=None: commands.append(cmd) or 0
    real_path = ns["Path"]
    ns["Path"] = lambda p: real_path(str(p).replace("/kaggle/input", str(tmp_path / "input")))

    ns["import_gguf"]("faultline-sft")

    modelfile = tmp_path / "faultline-sft.Modelfile"
    assert modelfile.read_text() == f"FROM {mounted}\n{ns['MODELFILE_TAIL']}"
    assert commands == [
        f"ollama create faultline-sft -f {modelfile}",
        "ollama show faultline-sft",
    ]


def test_rl_kernel_finds_the_sft_adapter_in_the_training_output(tmp_path):
    ns = load(NOTEBOOKS / "kaggle_rl.py")
    adapter = tmp_path / "input" / "faultline-train" / "sft" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    other = tmp_path / "input" / "faultline-train" / "sft" / "checkpoint-74"
    other.mkdir()
    (other / "adapter_config.json").write_text("{}")
    real_path = ns["Path"]
    ns["Path"] = lambda p: real_path(str(p).replace("/kaggle/input", str(tmp_path / "input")))
    assert ns["find_adapter"](seconds=0) == adapter


def test_rl_kernel_resumes_from_the_earlier_rl_adapter_not_the_sft_one(tmp_path):
    ns = load(NOTEBOOKS / "kaggle_rl.py")
    sft = tmp_path / "input" / "faultline-train" / "sft" / "adapter"
    rl = tmp_path / "input" / "faultline-rl" / "grpo" / "adapter"
    for d in (sft, rl):
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
    (rl.parent / "steps.jsonl").write_text('{"step": 9}\n{"step": 10}\n')
    real_path = ns["Path"]
    ns["Path"] = lambda p: real_path(str(p).replace("/kaggle/input", str(tmp_path / "input")))
    assert ns["find_adapter"]("sft", seconds=0) == sft
    assert ns["find_adapter"]("grpo", seconds=0) == rl
    assert ns["last_step"](rl) == 10


class FakeProc:
    def __init__(self, cmd, env, **_kw):
        self.cmd, self.env = cmd, env

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout):
        return 0


def rl_server(tmp_path, adapters_reply):
    ns = load(NOTEBOOKS / "kaggle_rl.py")
    ns["WORK"], ns["SCRATCH"] = tmp_path, tmp_path
    commands, procs = [], []
    ns["sh"] = lambda cmd, check=True, env=None: commands.append(cmd) or 0

    def popen(cmd, env, **kw):
        procs.append(FakeProc(cmd, env))
        return procs[-1]

    class Reply:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

    def urlopen(url, timeout=None):
        return Reply(adapters_reply if url.endswith("/lora-adapters") else b"{}")

    ns["subprocess"] = type("S", (), {"Popen": staticmethod(popen), "STDOUT": -2})
    ns["urllib"] = type("U", (), {"request": type("R", (), {"urlopen": staticmethod(urlopen)})})
    server = ns["LlamaServer"](tmp_path / "base.gguf", tmp_path / "merged", slots=4, context=16384)
    return server, commands, procs


def test_rl_server_restarts_on_gpu_one_with_the_converted_adapter(tmp_path):
    server, commands, procs = rl_server(tmp_path, b'[{"id": 0, "scale": 1.0}]')
    server.serve(None)
    assert "--lora" not in procs[0].cmd and procs[0].env["CUDA_VISIBLE_DEVICES"] == "1"
    assert procs[0].cmd[procs[0].cmd.index("-c") + 1] == str(4 * 16384)
    server.serve(tmp_path / "adapter")
    assert "convert_lora_to_gguf.py" in commands[0] and "--base" in commands[0]
    assert procs[1].cmd[procs[1].cmd.index("--lora") + 1] == str(tmp_path / "rl-lora-1.gguf")


def test_rl_server_refuses_an_adapter_that_is_not_applied(tmp_path):
    import pytest

    server, _, _ = rl_server(tmp_path, b"[]")
    with pytest.raises(AssertionError, match="not applied"):
        server.serve(tmp_path / "adapter")
