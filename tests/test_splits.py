from pathlib import Path

import pytest

from faultline.bench import splits
from faultline.bench.gen import list_templates, load_template

PROMPTS = Path(splits.__file__).resolve().parents[1] / "prompts"
TOOL_SCHEMAS = Path(__file__).parent / "snapshots" / "tool_schemas.json"


def test_manifest_agrees_with_every_template():
    splits.check_templates(splits.load())


def test_frozen_shape():
    s = splits.load()
    assert s.test.trials == 5 and len(s.test.seed_set) == 4
    assert len(s.test.templates) >= 15
    assert max(s.train.seed_set) < min(s.dev.seed_set)


def test_a_template_moved_in_one_place_only_is_caught(tmp_path):
    for tid in ("svc-user-missing", "res-tasksmax"):
        (tmp_path / tid).mkdir()
        meta = (splits.SPLITS_FILE.parents[1] / "scenarios" / tid / "template.yaml").read_text()
        (tmp_path / tid / "template.yaml").write_text(meta)
        (tmp_path / tid / "inject.sh.j2").write_text("true\n")
    manifest = splits.load().model_copy(
        update={"test": splits.load().test.model_copy(update={"templates": ["svc-user-missing"]})}
    )
    with pytest.raises(splits.SplitError, match="res-tasksmax") as e:
        splits.check_templates(manifest, tmp_path)
    assert "svc-user-missing" in str(e.value)


def test_overlapping_seed_ranges_are_refused(tmp_path):
    path = tmp_path / "splits.yaml"
    text = splits.SPLITS_FILE.read_text().replace('"10000-10004"', '"9999-10004"')
    path.write_text(text)
    with pytest.raises(splits.SplitError, match="overlap"):
        splits.load(path)


def test_test_template_ids_never_reach_the_agent():
    """Leakage check: no test template's ID appears in a prompt or a tool description."""
    test_ids = [t for t in list_templates() if load_template(t).split == "test"]
    texts = [p.read_text() for p in PROMPTS.glob("system_*.md")]
    texts.append(TOOL_SCHEMAS.read_text())
    for tid in test_ids:
        assert not any(tid in text for text in texts), tid
