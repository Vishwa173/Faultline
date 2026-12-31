"""Faultline-Gym over real HTTP, with the sandbox and the model faked."""

import json
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest
from test_harness import CFG, INSTANCES, FakeBox, answer_for

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.bench import harness
from faultline.gym.client import GymClient, GymError, run_remote
from faultline.gym.protocol import TrialRef
from faultline.gym.server import GymServer, check_argv, make_handler
from faultline.safety.allowlist import UnsafeCommand
from faultline.tools.search_logs import SearchLogsArgs, build_argv
from faultline.tracing import read_trace

TOKEN = "t" * 40
COMMIT = "abc123def456"


class ToolThenSubmit:
    """Runs a command and reads a file, then submits the right answer."""

    model = "fake-model"

    def complete(self, messages, tools=None):
        report = messages[1]["content"]
        inst = next(i for i in INSTANCES if i.user_report in report)
        if not any(m["role"] == "tool" for m in messages):
            calls = [
                ToolCall(
                    "c1",
                    "run_command",
                    "",
                    {"command": "systemctl status webapp", "reason": "check the unit"},
                ),
                ToolCall("c2", "read_file", "", {"path": "/etc/webapp.conf"}),
            ]
        else:
            raw = json.dumps(answer_for(inst))
            calls = [ToolCall("s1", "submit_diagnosis", raw, json.loads(raw))]
        return ModelResponse(content=None, tool_calls=calls, usage=Usage(100, 20))


class Sandboxes:
    def __init__(self):
        self.boxes: list[FakeBox] = []
        self.closed = 0

    @contextmanager
    def __call__(self, inst):
        box = FakeBox(inst)
        self.boxes.append(box)
        try:
            yield box
        finally:
            self.closed += 1


@contextmanager
def served(tmp_path, **kwargs):
    sandboxes = Sandboxes()
    kwargs.setdefault("commit", COMMIT)
    gym = GymServer(tmp_path / "runs", sandbox=sandboxes, log=lambda _line: None, **kwargs)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gym, TOKEN))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield gym, GymClient(url, TOKEN, retries=0), sandboxes
    finally:
        httpd.shutdown()
        httpd.server_close()
        gym.close_all()


def test_check_argv_accepts_what_the_tools_send_and_nothing_else():
    check_argv(["systemctl", "status", "webapp"])
    check_argv(build_argv(SearchLogsArgs(pattern="denied|refused", unit="webapp.service")))
    for argv in (
        ["bash", "-c", "rm -rf /"],
        ["journalctl", "--follow"],
        ["journalctl", "--no-pager", "--quiet", "--output=short-iso", "--grep=x", "--follow"],
        ["systemctl", "status", "x|y"],
    ):
        with pytest.raises(UnsafeCommand):
            check_argv(argv)


def test_a_remote_run_is_graded_and_stored_like_a_local_one(tmp_path):
    with served(tmp_path) as (_gym, client, sandboxes):
        results, errors = run_remote(
            CFG, client, tmp_path / "local", lambda _cfg: ToolThenSubmit(), lambda _l: None,
            commit=COMMIT,
        )  # fmt: skip
    assert errors == [] and len(results) == len(INSTANCES)
    assert all(r.rules.passed and r.fix.verified for r in results)
    assert all(r.split == "train" and r.model == "fake-model" for r in results)
    assert sandboxes.closed == len(INSTANCES)  # every sandbox removed

    stored = harness.load_results(tmp_path / "runs" / CFG.name)
    assert sorted(r.template_id for r in stored) == sorted(r.template_id for r in results)
    trace = read_trace(tmp_path / "runs" / CFG.name / stored[0].template_id / stored[0].trace)
    assert trace[0]["event"] == "scenario" and trace[-1]["event"] == "grade"
    assert len({e["run_id"] for e in trace}) == 1
    names = [e["name"] for e in trace if e["event"] == "tool_call"]
    assert names[:2] == ["run_command", "read_file"]
    # The command reached the sandbox as the agent user, not as root.
    assert all(("faultline", ["systemctl", "status", "webapp"]) in b.ran for b in sandboxes.boxes)

    # The same instance, run locally, gets the same verdicts.
    local = harness.run_trial(
        CFG, INSTANCES[0], 0, tmp_path / "localrun", lambda _c: ToolThenSubmit(), Sandboxes()
    )
    remote = next(r for r in results if r.instance_digest == INSTANCES[0].digest)
    assert (local.rules, local.fix.verified) == (remote.rules, remote.fix.verified)


def test_a_finished_plan_is_empty(tmp_path):
    with served(tmp_path) as (_gym, client, _s):
        run_remote(CFG, client, tmp_path / "l", lambda _c: ToolThenSubmit(), lambda _l: None,
                   commit=COMMIT)  # fmt: skip
        plan = client.plan(CFG, COMMIT)
    assert plan.trials == [] and plan.done == len(INSTANCES)


def test_requests_without_the_token_are_refused(tmp_path):
    with served(tmp_path) as (_gym, client, _s):
        bad = GymClient(str(client.http.base_url), "wrong" * 10, retries=0)
        with pytest.raises(GymError, match="401"):
            bad.health()


@pytest.mark.parametrize("server_commit", [COMMIT + "-dirty", "fffffffffff0"])
def test_a_different_or_dirty_commit_is_refused(tmp_path, server_commit):
    with served(tmp_path, commit=server_commit) as (_gym, client, _s):
        with pytest.raises(GymError, match="409.*commit mismatch"):
            client.plan(CFG, COMMIT)


def test_test_configs_need_allow_test(tmp_path):
    cfg = harness.BenchConfig(name="t", split="test", templates=["res-tasksmax"], seeds="20000")
    with served(tmp_path) as (_gym, client, _s):
        with pytest.raises(GymError, match="403.*allow-test"):
            client.plan(cfg, COMMIT)
    with served(tmp_path, allow_test=True) as (_gym, client, _s):
        assert len(client.plan(cfg, COMMIT).trials) == 1


def test_instances_outside_the_config_cannot_be_opened(tmp_path):
    ref = TrialRef(template_id="svc-execstart-typo", seed=10000, trial=0)  # a dev seed
    with served(tmp_path) as (_gym, client, _s):
        with pytest.raises(GymError, match="400.*not a trial"):
            client.open(CFG, ref)


def test_the_server_rechecks_commands_and_paths(tmp_path):
    ref = TrialRef(template_id=INSTANCES[0].template_id, seed=INSTANCES[0].seed, trial=0)
    with served(tmp_path) as (_gym, client, sandboxes):
        status = client.open(CFG, ref)
        base = f"/episodes/{status.episode_id}"
        with pytest.raises(GymError, match="403"):
            client.request("POST", f"{base}/run", {"argv": ["bash", "-c", "id"], "timeout": 5})
        with pytest.raises(GymError, match="403"):
            client.request("POST", f"{base}/read", {"path": "/etc/shadow", "max_bytes": 10})
        assert not any(argv == ["bash", "-c", "id"] for _u, argv in sandboxes.boxes[0].ran)


def test_open_is_idempotent_and_capped(tmp_path):
    refs = [TrialRef(template_id=i.template_id, seed=i.seed, trial=0) for i in INSTANCES[:2]]
    with served(tmp_path, max_episodes=1) as (gym, client, sandboxes):
        body = {"episode_id": "a" * 32, "config": CFG.model_dump(mode="json"),
                "trial": refs[0].model_dump()}  # fmt: skip
        client.request("POST", "/episodes", body)
        client.request("POST", "/episodes", body)  # a retry opens nothing new
        client.wait("a" * 32, {"ready"}, 10)
        assert len(sandboxes.boxes) == 1
        with pytest.raises(GymError, match="429"):
            client.open(CFG, refs[1])


def test_idle_episodes_are_reaped(tmp_path):
    ref = TrialRef(template_id=INSTANCES[0].template_id, seed=INSTANCES[0].seed, trial=0)
    with served(tmp_path, idle_timeout_s=0.05) as (gym, client, sandboxes):
        status = client.open(CFG, ref)
        time.sleep(0.1)
        gym.reap()
        assert sandboxes.closed == 1
        with pytest.raises(GymError, match="404"):
            client.request("GET", f"/episodes/{status.episode_id}")


def test_a_truncated_reply_is_retried_then_reported(monkeypatch):
    import httpx

    monkeypatch.setattr("faultline.gym.client.time.sleep", lambda _s: None)
    replies = iter([httpx.Response(200, content=b""), httpx.Response(200, json={"ok": 1})])
    client = GymClient("http://gym", TOKEN, transport=httpx.MockTransport(lambda _r: next(replies)))
    assert client.request("GET", "/health") == {"ok": 1}
    empty = httpx.MockTransport(lambda _r: httpx.Response(200, content=b""))
    with pytest.raises(GymError, match="unreadable reply"):
        GymClient("http://gym", TOKEN, retries=1, transport=empty).request("GET", "/health")
