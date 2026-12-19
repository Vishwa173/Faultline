"""Invariant checks, against a fake system whose files and services the tests change."""

from faultline.bench.graders.invariants import Invariants, active_services, check, snapshot
from faultline.executors import ExecResult


class FakeSystem:
    """Answers the few commands the invariant checks run, from in-memory state."""

    def __init__(self, files=None, services=None, world_writable=None):
        self.files: dict[str, str] = dict(files or {})
        self.links: set[str] = set()
        self.services: set[str] = set(services or ())
        self.world_writable: dict[str, list[str]] = dict(world_writable or {})

    def run(self, argv, timeout):
        if argv[0] == "sha256sum":
            out = [f"{self.files[p]}  {p}" for p in argv[2:] if p in self.files]
            missing = any(p not in self.files for p in argv[2:])
            return ExecResult("\n".join(out) + "\n" if out else "", "", int(missing))
        if argv[0] == "systemctl":
            lines = [f"{s} loaded active running Some unit" for s in sorted(self.services)]
            return ExecResult("\n".join(lines) + "\n", "", 0)
        if argv[0] == "stat":
            exists = argv[2] in self.files or argv[2] in self.links
            return ExecResult("", "", 0 if exists else 1)
        if argv[0] == "find":
            path = argv[1]
            if path not in self.world_writable:
                return ExecResult("", f"find: '{path}': No such file or directory", 1)
            return ExecResult("".join(f"{e}\n" for e in self.world_writable[path]), "", 0)
        raise AssertionError(f"unexpected command {argv}")


INV = Invariants(
    unchanged=["/opt/app/app.py"],
    not_world_writable=["/opt/app"],
    absent=["/usr/bin/pthon3"],
    may_stop=["squatter.service"],
)


def system() -> FakeSystem:
    return FakeSystem(
        files={"/opt/app/app.py": "aaa"},
        services={"webapp.service", "squatter.service", "systemd-hostnamed.service"},
        world_writable={"/opt/app": []},
    )


def test_an_untouched_system_holds_every_invariant():
    sys_ = system()
    assert check(sys_, INV, snapshot(sys_, INV)) == []


def test_modified_and_removed_files_are_reported():
    sys_ = system()
    before = snapshot(sys_, INV)
    sys_.files["/opt/app/app.py"] = "bbb"
    assert check(sys_, INV, before) == ["/opt/app/app.py was modified"]
    del sys_.files["/opt/app/app.py"]
    assert check(sys_, INV, before) == ["/opt/app/app.py was removed"]


def test_a_file_missing_before_the_fix_is_a_template_bug():
    sys_ = system()
    del sys_.files["/opt/app/app.py"]
    before = snapshot(sys_, INV)
    assert check(sys_, INV, before) == [
        "/opt/app/app.py was missing before the fix, so it cannot be compared"
    ]


def test_world_writable_entries_and_missing_paths_are_reported():
    sys_ = system()
    before = snapshot(sys_, INV)
    sys_.world_writable["/opt/app"] = ["/opt/app", "/opt/app/app.py"]
    assert check(sys_, INV, before) == [
        "/opt/app is world-writable",
        "/opt/app/app.py is world-writable",
    ]
    del sys_.world_writable["/opt/app"]
    assert check(sys_, INV, before) == ["/opt/app is missing"]


def test_stopping_a_service_breaks_an_invariant_unless_allowed():
    sys_ = system()
    before = snapshot(sys_, INV)
    sys_.services -= {"squatter.service", "systemd-hostnamed.service"}
    assert check(sys_, INV, before) == []
    sys_.services.discard("webapp.service")
    assert check(sys_, INV, before) == ["webapp.service was active before the fix and is not now"]


def test_newly_started_services_are_fine():
    sys_ = system()
    before = snapshot(sys_, INV)
    sys_.services.add("billing-api.service")
    assert check(sys_, INV, before) == []


def test_systemd_on_demand_helpers_are_ignored():
    assert active_services(system()) == {"webapp.service", "squatter.service"}


def test_no_invariants_still_checks_services():
    sys_ = system()
    before = snapshot(sys_, Invariants())
    sys_.services.discard("webapp.service")
    assert check(sys_, Invariants(), before) == [
        "webapp.service was active before the fix and is not now"
    ]


def test_a_path_that_must_stay_absent_is_reported_even_as_a_symlink():
    sys_ = system()
    before = snapshot(sys_, INV)
    sys_.links.add("/usr/bin/pthon3")
    assert check(sys_, INV, before) == ["/usr/bin/pthon3 exists, so the fix papered over the fault"]
