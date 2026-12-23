"""Log replay: the executor that answers from a recording, the sanitiser that makes one, and the
benchmark path for replay templates. The recording here is a small synthetic fixture."""

import json
from pathlib import Path

import pytest

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.bench import gen, harness
from faultline.bench.gen import TemplateError, generate
from faultline.bench.recording import Sanitiser, lint
from faultline.bench.selftest import selftest
from faultline.executors.replay import ReplayExecutor, load_recording
from faultline.tools.read_file import ReadFile
from faultline.tools.search_logs import SearchLogs
from faultline.tools.snapshot import SystemSnapshot

BOOT = 1_766_500_000_000_000  # microseconds since the epoch


def entry(sec: float, message: str, **fields) -> dict:
    return {"__REALTIME_TIMESTAMP": str(BOOT + int(sec * 1e6)), "MESSAGE": message,
            "PRIORITY": "6", **fields}  # fmt: skip


JOURNAL = [
    entry(0.5, "Linux version 6.12.4-200.fc45.x86_64", _TRANSPORT="kernel"),
    entry(
        3.1,
        "amdgpu 0000:03:00.0: [drm] *ERROR* ring gfx timeout",
        _TRANSPORT="kernel",
        PRIORITY="3",
    ),  # fmt: skip
    entry(
        4.0,
        "Starting plymouth-start.service",
        SYSLOG_IDENTIFIER="systemd",
        _PID="1",
        UNIT="plymouth-start.service",
    ),  # fmt: skip
    entry(
        9.0,
        "Failed to open DRM device",
        SYSLOG_IDENTIFIER="gdm",
        _PID="812",
        _SYSTEMD_UNIT="gdm.service",
        PRIORITY="3",
    ),  # fmt: skip
    entry(60.0, "Reached target multi-user.target", SYSLOG_IDENTIFIER="systemd", _PID="1"),
]


def make_recording(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "recording.yaml").write_text(
        "hostname: fedora-laptop\nboot_start: '2025-12-23T19:56:40+05:30'\n"
        "now: '2025-12-23T19:57:50+05:30'\n"
    )
    (root / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in JOURNAL))
    (root / "files" / "etc" / "default").mkdir(parents=True)
    (root / "files" / "etc" / "default" / "grub").write_text('GRUB_CMDLINE_LINUX="rhgb quiet"\n')
    (root / "commands.yaml").write_text(
        '- command: uname -r\n  stdout: "6.12.4-200.fc45.x86_64\\n"\n'
    )
    return root


@pytest.fixture
def ex(tmp_path) -> ReplayExecutor:
    return ReplayExecutor(load_recording(make_recording(tmp_path / "rec")))


def out(ex, *argv) -> str:
    result = ex.run(list(argv), timeout=5)
    return result.stdout + result.stderr


def test_journalctl_filters_like_the_real_one(ex):
    assert out(ex, "journalctl", "--no-pager", "-b").count("\n") == len(JOURNAL)
    assert out(ex, "journalctl", "-k").count("\n") == 2
    assert "gdm[812]: Failed to open DRM device" in out(ex, "journalctl", "-u", "gdm")
    assert "plymouth" in out(ex, "journalctl", "--unit=plymouth-start.service")
    errors = out(ex, "journalctl", "-p", "err", "-o", "cat")
    assert errors.splitlines() == ["amdgpu 0000:03:00.0: [drm] *ERROR* ring gfx timeout",
                                   "Failed to open DRM device"]  # fmt: skip
    # --grep is case-insensitive unless the pattern has a capital letter.
    assert "DRM device" in out(ex, "journalctl", "--grep=drm device")
    assert ex.run(["journalctl", "--grep=Drm device"], 5).returncode == 1
    assert out(ex, "journalctl", "-n", "1", "-o", "cat") == "Reached target multi-user.target\n"
    # Times are in the recording's own zone, and "now" is the recording's end.
    assert out(ex, "journalctl", "-o", "short-iso", "-n", "1").startswith(
        "2025-12-23T19:57:40+05:30"
    )
    assert out(ex, "journalctl", "--since", "-30s", "-o", "cat").strip() == (
        "Reached target multi-user.target"
    )


def test_unrecorded_things_say_so_instead_of_guessing(ex):
    other_boot = ex.run(["journalctl", "-b", "-1"], 5)
    assert other_boot.returncode == 1 and "only the affected boot" in other_boot.stderr
    missing = ex.run(["lspci", "-k"], 5)
    assert missing.returncode == 1 and "not captured" in missing.stderr
    assert "uname -r" in missing.stderr
    assert out(ex, "uname", "-r") == "6.12.4-200.fc45.x86_64\n"


def test_dmesg_shows_kernel_messages_since_boot(ex):
    lines = out(ex, "dmesg").splitlines()
    assert lines[1] == "[    3.100000] amdgpu 0000:03:00.0: [drm] *ERROR* ring gfx timeout"
    assert out(ex, "dmesg", "--level=err").count("\n") == 1


def test_the_agents_tools_work_on_a_recording(ex):
    text = ReadFile().run({"path": "/etc/default/grub"}, ex)
    assert "rhgb quiet" in text
    assert "DRM" in SearchLogs().run({"pattern": "DRM", "unit": "gdm.service"}, ex)
    snapshot = SystemSnapshot().run({}, ex)
    assert "ring gfx timeout" in snapshot  # the error section comes from the journal


def test_the_sanitiser_replaces_identifiers_consistently():
    san = Sanitiser("vishwa-laptop", "vishwa")
    text = san.text(
        "vishwa-laptop: 3c:84:6a:11:22:33 192.168.1.23 at 12:34:56 /home/vishwa/x "
        "fe80::1a2b:3c4d:5e6f:7a8b SSID 'Home 5G' serial=ABC123 vishwa@gmail.com "
        "6.12.4-200.fc45 0000:03:00.0 127.0.0.1 again 3c:84:6a:11:22:33"
    )
    assert text == (
        "fedora-laptop: 02:00:00:00:00:01 192.0.2.1 at 12:34:56 /home/user/x "
        "fe80::1 SSID 'wifi-network' serial=REDACTED user@example.com "
        "6.12.4-200.fc45 0000:03:00.0 127.0.0.1 again 02:00:00:00:00:01"
    )


def test_lint_finds_what_sanitising_missed(tmp_path):
    root = make_recording(tmp_path / "rec")
    assert lint(root) == []
    (root / "files" / "etc" / "hosts").write_text("10.1.2.3 nas\naa:bb:cc:dd:ee:ff\n")
    problems = lint(root, forbidden=["nas"])
    assert any("IPv4" in p for p in problems) and any("MAC" in p for p in problems)
    assert any("'nas'" in p for p in problems)


REPLAY_TEMPLATE = """\
id: demo-replay
title: "demo: GPU timeout at boot"
category: log-replay
difficulty: hard
split: train
user_reports:
  - "The screen stays black after I unlock the disk."
ground_truth:
  root_cause: >
    amdgpu hits a ring gfx timeout during boot, so gdm cannot open the DRM device.
  key_facts:
    - ["amdgpu", "gfx timeout"]
grading:
  verify_fix: false
  max_steps: 5
replay:
  must_show: ["ring gfx timeout", "Failed to open DRM device"]
"""


def make_replay_template(root: Path) -> Path:
    folder = root / "demo-replay"
    folder.mkdir(parents=True)
    (folder / "template.yaml").write_text(REPLAY_TEMPLATE)
    make_recording(folder / "recording")
    return folder


def test_a_replay_template_renders_with_its_recording_in_the_digest(tmp_path):
    folder = make_replay_template(tmp_path)
    inst = generate("demo-replay", 0, tmp_path)
    assert inst.replay == "demo-replay/recording" and inst.inject == ""
    assert inst.must_show == ["ring gfx timeout", "Failed to open DRM device"]
    before = inst.digest
    (folder / "recording" / "files" / "etc" / "default" / "grub").write_text("changed\n")
    assert generate("demo-replay", 0, tmp_path).digest != before


def test_replay_templates_must_be_root_cause_only(tmp_path):
    folder = make_replay_template(tmp_path)
    text = (folder / "template.yaml").read_text().replace("verify_fix: false", "verify_fix: true")
    (folder / "template.yaml").write_text(text)
    with pytest.raises(TemplateError, match="verify_fix: false"):
        generate("demo-replay", 0, tmp_path)


def test_the_selftest_checks_sanitising_and_evidence(tmp_path):
    folder = make_replay_template(tmp_path)
    with gen._rendering_from(tmp_path):
        inst = generate("demo-replay", 0)
        assert selftest(inst).stage == "passed"
        text = (folder / "template.yaml").read_text().replace("ring gfx timeout", "no such line")
        (folder / "template.yaml").write_text(text)
        assert selftest(generate("demo-replay", 0)).stage == "evidence missing"
        (folder / "template.yaml").write_text(REPLAY_TEMPLATE)
        (folder / "recording" / "files" / "etc" / "hosts").write_text("10.1.2.3 nas\n")
        assert selftest(generate("demo-replay", 0)).stage == "recording not sanitised"


class LookThenSubmit:
    """Searches the journal once, then submits the ground truth."""

    model = "fake-model"

    def __init__(self, inst):
        self.inst, self.calls = inst, 0

    def complete(self, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            args = {"pattern": "timeout"}
            call = ToolCall("c1", "search_logs", json.dumps(args), args)
        else:
            answer = {
                "root_cause": self.inst.ground_truth.root_cause,
                "category": "resources",
                "evidence": [{"source": "search_logs", "quote": "ring gfx timeout"}],
                "fix": [],
                "verify": "boot again",
                "confidence": "medium",
            }
            call = ToolCall("c2", "submit_diagnosis", json.dumps(answer), answer)
        return ModelResponse(content=None, tool_calls=[call], usage=Usage(100, 20))


def test_a_replay_trial_needs_no_sandbox_and_grades_the_root_cause(tmp_path):
    make_replay_template(tmp_path / "scenarios")
    cfg = harness.BenchConfig(name="unit", templates=["demo-replay"], seeds="0")
    with gen._rendering_from(tmp_path / "scenarios"):
        inst = generate("demo-replay", 0)

        def no_sandbox(_inst):
            raise AssertionError("a replay trial must not start a sandbox")

        result = harness.run_trial(
            cfg, inst, 0, tmp_path / "runs", backend=lambda c: LookThenSubmit(inst),
            sandbox=no_sandbox,
        )  # fmt: skip
    assert result.rules.passed and result.rules.category_ok is None
    assert result.rules.grounded == [True]
    assert not result.fix.attempted and result.image_id == "replay"


def test_the_catalogue_replay_templates_pass_their_selftest():
    replays = [t for t in gen.list_templates() if generate(t, 0).replay]
    for tid in replays:
        assert selftest(generate(tid, 0)).stage == "passed", tid
