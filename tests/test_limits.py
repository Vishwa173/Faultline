from faultline.safety.limits import collapse_repeats, prepare_output, truncate


def test_collapse_repeats_ignores_timestamps_and_pids():
    lines = [f"Dec 16 10:00:{s:02d} host app[{100 + s}]: connection refused" for s in range(10)]
    out = collapse_repeats("\n".join(["start", *lines, "end"])).split("\n")
    assert out == ["start", lines[0], "[... 8 similar lines omitted ...]", lines[-1], "end"]


def test_short_runs_and_distinct_lines_are_kept():
    text = "a\na\nb\nc"
    assert collapse_repeats(text) == text


def test_truncate_note_explains_how_to_see_more():
    out = truncate("x\n" * 5000, limit=600)
    assert "omitted" in out and "journalctl -n/-g/--since" in out


def test_prepare_output_collapses_before_truncating():
    noisy = "\n".join(f"2026-12-16T10:00:{s % 60:02d}Z same error" for s in range(2000))
    out = prepare_output(noisy)
    assert "similar lines omitted" in out
    assert "characters omitted" not in out  # collapsing alone brought it under the cap
