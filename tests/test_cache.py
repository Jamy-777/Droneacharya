"""Feature caches: code edits recompute, moved raw data falls back to the recorded file, versions are never mixed."""
import json

import pytest

from droneacharya import cache, signal


def compute():
    return [{"x": 1}]


@pytest.fixture
def recorded(monkeypatch):
    """A recorded feature file made by an older version of the code."""
    site = cache.call_site(compute, {}, ["drff_r2"])
    entry = {"file": "x/x-oldoldoldold.json", "key": "oldoldoldold"}
    monkeypatch.setattr(cache, "_recorded", lambda: {site: entry})
    monkeypatch.setattr(cache, "code_key", lambda *a: "newnewnewnew")
    return entry


def test_changed_code_recomputes_when_the_raw_data_is_there(recorded, monkeypatch):
    monkeypatch.setattr(signal, "available", lambda d: True)
    assert cache.key(compute, {}, ["drff_r2"]) == "newnewnewnew"


def test_changed_code_uses_the_recorded_features_with_a_warning_when_it_is_not(recorded, monkeypatch):
    monkeypatch.setattr(signal, "available", lambda d: False)
    with pytest.warns(UserWarning, match="recorded features"):
        assert cache.key(compute, {}, ["drff_r2"]) == "oldoldoldold"


def test_an_edit_checked_to_keep_the_features_keeps_the_key(recorded, monkeypatch):
    recorded["same_features_as_code"] = "newnewnewnew"
    assert cache.key(compute, {}, ["drff_r2"]) == "oldoldoldold"


def test_two_versions_side_by_side_are_an_error(tmp_path):
    (tmp_path / "a-1.json").write_text("{}")
    assert cache.only_file(tmp_path, "a-*.json").name == "a-1.json"
    (tmp_path / "a-2.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        cache.only_file(tmp_path, "a-*.json")


def test_every_recorded_file_exists():
    root = cache.INDEX.parent / "results"
    if not root.exists():
        pytest.skip("data drive not attached")
    missing = [e["file"] for e in json.loads(cache.RECORDED.read_text(encoding="utf-8")).values() if not (root / e["file"]).exists()]
    assert not missing
