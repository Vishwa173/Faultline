"""The Kaggle kernel templates: both serve a model the same way, and the bench kernel imports the
training kernel's GGUF instead of pulling it."""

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
