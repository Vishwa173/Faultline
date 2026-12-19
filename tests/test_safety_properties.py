"""Property-based tests for the safety layer: each property must hold for every generated input.

Example-based tests check cases someone thought of; these search for the ones nobody did. A
model under RL training is an adversarial input generator, so the allowlist must hold beyond
the hand-written cases.
"""

import posixpath
import re
import shlex

from hypothesis import example, given, settings
from hypothesis import strategies as st

from faultline.safety.allowlist import (
    ALLOWED_PREFIXES,
    DENIED_FLAGS,
    FORBIDDEN_CHARS,
    UnsafeCommand,
    validate,
)
from faultline.safety.limits import collapse_repeats, truncate
from faultline.safety.paths import ALLOWED_ROOTS, PathDenied, check_readable
from faultline.safety.redact import redact
from faultline.tools.search_logs import SearchLogsArgs, build_argv

# Characters that matter to a shell or to option parsing, mixed with ordinary ones.
_TRICKY = ";|&`$<>\\\n\r\0'\" -=./*?~#(){}[]!"
command_text = st.text(
    alphabet=st.one_of(st.sampled_from(_TRICKY), st.characters(codec="utf-8")), max_size=60
)
words = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-=/._", min_size=1, max_size=12)


@settings(max_examples=2000)
@given(command_text)
@example("dmesg -cT")
@example("journalctl --fol")
def test_validate_raises_only_unsafe_command(command):
    """No input makes validation crash with anything but a clean rejection."""
    try:
        validate(command)
    except UnsafeCommand:
        pass


@settings(max_examples=2000)
@given(command_text)
def test_anything_accepted_is_allowlisted_and_shell_free(command):
    try:
        argv = validate(command)
    except UnsafeCommand:
        return
    assert not FORBIDDEN_CHARS.intersection(command)
    assert argv == shlex.split(command)
    assert any(tuple(argv[: len(p)]) == p for p in ALLOWED_PREFIXES)


@settings(max_examples=1000)
@given(st.sampled_from(ALLOWED_PREFIXES), st.lists(words, max_size=4), st.lists(words, max_size=4))
def test_appending_ordinary_arguments_to_a_prefix_never_changes_the_program(prefix, before, after):
    """Accepted commands always run the program their prefix names."""
    try:
        argv = validate(shlex.join([*prefix, *before, *after]))
    except UnsafeCommand:
        return
    assert argv[0] == prefix[0]


def _denied_variants(program: str, flag: str, filler: str) -> list[str]:
    """Spellings of a denied flag that a parser would accept as that flag."""
    if flag.startswith("--"):
        # getopt_long accepts any unambiguous prefix; three characters after "--" is the
        # shortest abbreviation worth testing.
        return [flag, f"{flag}=x", flag[: max(5, len(flag) - 2)]]
    if program == "openssl":
        return [flag]
    return [flag, f"{flag}{filler}", f"-{filler}{flag[1:]}"]


denied_pairs = st.sampled_from(
    [(program, flag) for program, flags in DENIED_FLAGS.items() for flag in sorted(flags)]
)


@settings(max_examples=1000)
@given(denied_pairs, st.sampled_from("ahlnrtTvx"), st.lists(words, max_size=3), st.data())
def test_denied_flags_are_rejected_however_they_are_spelled(pair, filler, others, data):
    program, flag = pair
    prefixes = [p for p in ALLOWED_PREFIXES if p[0] == program]
    prefix = data.draw(st.sampled_from(prefixes))
    variant = data.draw(st.sampled_from(_denied_variants(program, flag, filler)))
    position = data.draw(st.integers(0, len(others)))
    args = [*others[:position], variant, *others[position:]]
    command = shlex.join([*prefix, *args])
    try:
        validate(command)
    except UnsafeCommand:
        return
    raise AssertionError(f"denied flag {flag} accepted as {variant!r} in {command!r}")


# --- path policy ----------------------------------------------------------------------------

path_parts = st.lists(
    st.one_of(
        st.sampled_from(["..", ".", "", "etc", "shadow", "var", "log", "proc", "root"]), words
    ),
    min_size=1,
    max_size=8,
)


@settings(max_examples=2000)
@given(path_parts)
def test_accepted_paths_are_inside_an_allowed_root(parts):
    # The executor resolves ".." before the check; normpath models that for symlink-free paths.
    path = posixpath.normpath("/" + "/".join(parts))
    try:
        check_readable(path)
    except PathDenied:
        return
    top = path.strip("/").split("/")
    assert any(
        all(
            p == r or (r == "*" and p)
            for p, r in zip(top, root.strip("/").split("/"), strict=False)
        )
        and len(top) >= len(root.strip("/").split("/"))
        for root in ALLOWED_ROOTS
    )
    assert not path.startswith(("/etc/shadow", "/etc/gshadow"))


# --- redaction and limits -------------------------------------------------------------------

secret_values = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789!@#%^*_+", min_size=6, max_size=24
)


@settings(max_examples=500)
@given(
    st.sampled_from(
        ["password", "DB_PASSWORD", "api_key", "secret", "auth_token", "AWS_SECRET_ACCESS_KEY"]
    ),
    st.sampled_from(["=", " = ", ": "]),
    secret_values,
    st.text(max_size=40).filter(lambda t: "\n" not in t),
)
@example(key="password", separator="=", value="secret", context="")
@example(key="secret", separator="=", value="secret", context="")
def test_secret_assignments_never_survive_redaction(key, separator, value, context):
    text = f"{context}\n{key}{separator}{value}\n{context}"
    redacted, count = redact(text)
    # Check only what follows the key on the assignment line: the surrounding text and the key
    # itself may contain the same characters (key "secret", value "secret"). The markers are
    # removed first, since a value such as "secret" can equal a marker label.
    line = redacted.split("\n")[1]
    assert line.startswith(key)
    assigned = re.sub(r"\[REDACTED:[a-z_ -]+\]", "", line[len(key) :])
    assert value not in assigned
    assert count >= 1


@settings(max_examples=500)
@given(st.text(max_size=3000), st.integers(200, 2000))
def test_truncate_respects_the_limit_plus_its_note(text, limit):
    out = truncate(text, limit)
    if len(text) <= limit:
        assert out == text
    else:
        assert out.startswith(text[: limit * 2 // 3])
        assert out.endswith(text[-(limit - limit * 2 // 3) :])
        assert len(out) < limit + 300


@settings(max_examples=500)
@given(st.lists(st.sampled_from(["a", "b", "Dec 16 10:00:00 host x[1]: boom", ""]), max_size=40))
def test_collapse_never_grows_output_and_keeps_every_distinct_line(lines):
    text = "\n".join(lines)
    out = collapse_repeats(text)
    assert len(out.split("\n")) <= len(lines) or not lines
    for line in set(lines):
        assert line in out.split("\n")


# --- search_logs --------------------------------------------------------------------------

_SEARCH_OPTIONS = ("--lines=", "--grep=", "--unit=", "--since=", "--priority=")


@settings(max_examples=1000)
@given(
    command_text,
    st.one_of(st.none(), command_text),
    st.one_of(st.none(), command_text),
)
def test_search_logs_values_never_become_options(pattern, unit, since):
    """Whatever the model sends, the argv is journalctl with fixed flags and one token per
    filter, so no value can add an option of its own."""
    try:
        args = SearchLogsArgs.model_validate({"pattern": pattern, "unit": unit, "since": since})
    except ValueError:
        return
    argv = build_argv(args)
    assert argv[:4] == ["journalctl", "--no-pager", "--quiet", "--output=short-iso"]
    assert all(arg.startswith(_SEARCH_OPTIONS) for arg in argv[4:])
    assert sum(arg.startswith("--grep=") for arg in argv) == 1
    assert len(argv) == 6 + (args.unit is not None) + (args.since is not None)
