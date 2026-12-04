import numpy as np
import pytest

from droneacharya import signal, splits
from droneacharya.index import read
from droneacharya.paths import INDEX, RAW

needs_data = pytest.mark.skipif(not RAW.exists() or not (INDEX / "cardrf").exists(), reason="data drive or index missing")


def need_raw(dataset):
    if not signal.available(dataset):
        pytest.skip(f"{dataset}: raw data not on disk")


def first_capture(dataset, **match):
    for c in read(dataset, "captures").to_pylist():
        if all(c[k] == v for k, v in match.items()):
            return c
    raise LookupError(dataset)


# ---------------------------------------------------------------- splits
def test_group_kfold_keeps_groups_whole_and_balances_labels():
    captures = [{"capture_id": f"c{g}_{i}", "group_id": f"g{g}", "label_uas_present": g < 6} for g in range(10) for i in range(3)]
    assignment = splits.group_kfold(captures, k=2, seed=1)
    assert splits.leakage_problems(captures, assignment) == []
    per_fold = {f: sum(1 for c in captures if assignment[c["capture_id"]] == f and c["label_uas_present"]) for f in ("fold0", "fold1")}
    assert per_fold == {"fold0": 9, "fold1": 9}


def test_leakage_is_detected():
    captures = [{"capture_id": "a", "group_id": "g"}, {"capture_id": "b", "group_id": "g"}]
    assert splits.leakage_problems(captures, {"a": "train", "b": "test"})


@needs_data
def test_saved_splits_match_their_registry_and_never_leak():
    registry = __import__("json").loads(splits.REGISTRY.read_text(encoding="utf-8"))
    for split_id, entry in registry.items():
        assignment = splits.load(split_id)
        if entry["kind"] == "experiment":
            captures = [c for d in entry["datasets"] for c in splits.captures_of(d)]
            assert splits.leakage_problems(captures, assignment) == [], split_id


# ---------------------------------------------------------------- signal reader
@needs_data
@pytest.mark.parametrize("dataset,dtype,channels", [
    ("dronerf", np.float32, 2), ("cardrf", np.float32, 1), ("rma", np.complex64, 1), ("drff_r2", np.complex64, 1), ("rfuav", np.complex64, 1),
    ("noisy_rf", np.complex64, 1), ("esc50", np.float32, 1), ("svanstrom", np.float32, 2), ("uavirbase", np.float32, 8),
    ("miesikowska_uav", np.float32, 1), ("ddl", np.float32, 8),
])
def test_every_dataset_reads_a_window(dataset, dtype, channels):
    need_raw(dataset)
    capture = first_capture(dataset)
    s = signal.read(capture["capture_id"], start=100, count=2048)
    assert s.samples.shape == (channels, 2048)
    assert s.samples.dtype == dtype and np.isfinite(s.samples).all()


@needs_data
@pytest.mark.parametrize("dataset,boundary", [("rfuav", 100_000_000), ("ddl", 9600)])
def test_windows_across_stored_parts_equal_their_halves(dataset, boundary):
    need_raw(dataset)
    capture = next(c for c in read(dataset, "captures").to_pylist() if c["n_artifacts"] >= 2)
    whole = signal.read(capture["capture_id"], start=boundary - 500, count=1000).samples
    left = signal.read(capture["capture_id"], start=boundary - 500, count=500).samples
    right = signal.read(capture["capture_id"], start=boundary, count=500).samples
    np.testing.assert_array_equal(whole, np.concatenate([left, right], axis=1))


@needs_data
def test_windows_are_clipped_at_the_end_and_rejected_outside():
    need_raw("drff_r2")
    capture = first_capture("drff_r2")
    s = signal.read(capture["capture_id"], start=140_000_000 - 10, count=100)
    assert s.samples.shape == (1, 10)
    with pytest.raises(ValueError):
        signal.read(capture["capture_id"], start=140_000_000)


@needs_data
def test_dronenoise_event_stacks_its_microphones():
    need_raw("dronenoise")
    capture = next(c for c in read("dronenoise", "captures").to_pylist() if c["n_artifacts"] == 9)
    s = signal.read(capture["capture_id"], count=1000)
    assert s.samples.shape == (9, 1000) and s.channels == [f"M{i}" for i in range(1, 10)]


def test_wav_samples_start_at_the_data_chunk_not_at_the_word_data():
    import struct
    from droneacharya.index.acoustic import wav_header
    pcm = np.array([1000, -2000, 3000, -4000], "<i2")
    note = b"INFOICMTmetadata"                           # a comment chunk before the samples that contains b"data"
    chunks = (b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 48000, 96000, 2, 16) + b"LIST" + struct.pack("<I", len(note)) + note
              + b"data" + struct.pack("<I", pcm.nbytes) + pcm.tobytes())
    raw = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    np.testing.assert_array_equal(signal._decode_pcm(raw, wav_header(raw))[0] * 32768, pcm)


def test_rar_reads_never_come_back_short(tmp_path, monkeypatch):
    import io
    with pytest.raises(FileNotFoundError):
        signal._unrar_bytes(tmp_path / "moved.rar", "a.iq", 0, 8)

    class Truncated:
        def __init__(self, *a, **k):
            self.stdout = io.BytesIO(b"1234")

        def kill(self):
            pass

        wait = kill

    (tmp_path / "damaged.rar").write_bytes(b"x")
    monkeypatch.setattr(signal.subprocess, "Popen", Truncated)
    with pytest.raises(EOFError):
        signal._unrar_bytes(tmp_path / "damaged.rar", "a.iq", 0, 8)
