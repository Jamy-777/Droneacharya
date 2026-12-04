"""DRFF-R2 identification with the corrected emitter tracker and the whole of every capture.

Design fixed before any model is fitted (2026-12-04); its SHA-256 (LF line endings) is logged in
results/checks/design_hashes.json. Dataset 3 is development data: this can show that a fix helps or not, and cannot
upgrade a claim. The tracker was adjusted on synthetic signals only, and looked at on 10 real captures without fitting a
model.

  rows       v1, 4 windows     the recorded emitter features behind claims.md I-SNR (rf_emitters, 4 x 100 ms of 1.4 s)
             v2, 4 windows     rf_tracker on windows 0, 4, 9, 13 of 14 (nearly the same instants): the effect of the tracker
             v2, 14 windows    rf_tracker on all 14 consecutive 100 ms windows: the effect of using all the data
  features   emitter_vector of the 3 dominant emitters, unchanged; gbm, unchanged
  tests      I1a, I1b, I2, I3, D, D-rx exactly as scripts/check_drff_bandwidth_and_test_d.py
  metric     balanced accuracy per capture (mean class probabilities over its windows), so every row set is scored on
             the same captures; permutation null over units; intervals resample units
  paired     v2 (4) - v1 (4), v2 (14) - v2 (4) and v2 (14) - v1 (4), per capture, resampling units
  receiver   day 2, the units both receivers recorded: AUC for predicting the receiver, leave one unit out
  decisions  a test "works" if its interval's lower bound is above the null's 95th percentile and p < 0.05.
             "Transfers to another receiver" only if I2 works. A change "helps" only if its paired interval is above 0.

CPU: 3 workers for extraction (memory). Output: DroneacharyaData/results/checks/drff_tracker_v2.json
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_drff_snr_audit as DS  # noqa: E402
from droneacharya import evaluation as E  # noqa: E402
from droneacharya.cache import key, only_file  # noqa: E402

OUT = DS.OUT
WINDOWS, FOUR = 14, (0, 4, 9, 13)


def _rows(capture_id):
    with threadpool_limits(1):
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_rfuav_rma_identification import emitter_vector
        from droneacharya import rf_tracker, signal
        fs = signal.read(capture_id, count=1).sample_rate_hz
        n = int(DS.WINDOW_S * fs)
        return [emitter_vector(rf_tracker.analyse(signal.read(capture_id, start=w * n, count=n).samples[0], fs)[3])
                for w in range(WINDOWS)]


def features(captures):
    path = OUT / f"drff_tracker-{key(_rows, {'windows': WINDOWS}, ['drff_r2'], ('rf_tracker.py', 'rf_emitters.py'))}.json"
    if not path.exists():
        out = Parallel(n_jobs=3, verbose=5)(delayed(_rows)(c["capture_id"]) for c in captures)
        path.write_text(json.dumps(out), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def table(per_capture, meta):
    """per_capture: one list of window feature dicts per capture."""
    names = sorted(k for k in per_capture[0][0] if k != "snr_db")
    return {"X": np.array([[w[k] for k in names] for ws in per_capture for w in ws], float),
            **DS.expand(meta, len(per_capture[0]))}


def per_capture(r, folds):
    rows, P, _, classes = DS.run(r["X"], r["model"], folds)
    cap = r["capture"][rows]
    ids = np.unique(cap)
    first = [np.flatnonzero(cap == c)[0] for c in ids]
    pred = np.array([np.array(classes, object)[P[cap == c].mean(axis=0).argmax()] for c in ids], object)
    return pred, r["model"][rows][first], r["unit"][rows][first]


def main():
    start = time.time()
    captures, meta = DS.captures_and_meta()
    v2 = features(captures)
    if "--features-only" in sys.argv:
        return
    recorded = json.loads(only_file(OUT, "drff_emitters-*.json").read_text(encoding="utf-8"))
    v1 = [recorded[i:i + DS.WINDOWS] for i in range(0, len(recorded), DS.WINDOWS)]
    data = {"v1, 4 windows": table(v1, meta), "v2, 4 windows": table([[ws[w] for w in FOUR] for ws in v2], meta),
            "v2, 14 windows": table(v2, meta)}
    result = {"tests": {}, "receiver_auc": {}}
    for name in DS.D.splits_of(*(data["v1, 4 windows"][k] for k in ("unit", "model", "day", "rx"))):
        preds, out = {}, {}
        for rep, r in data.items():
            preds[rep], y, g = per_capture(r, DS.D.splits_of(r["unit"], r["model"], r["day"], r["rx"])[name])
            e = out[rep] = E.evaluate_external_labels(preds[rep], y, g)
            e["works"] = bool(e["ci95"][0] > e["permutation"]["null_95th"] and e["permutation"]["p_value"] < 0.05)
            print(f"{name:42} {rep:15} {e['balanced_accuracy']:.3f} {[round(v, 2) for v in e['ci95']]} null95 "
                  f"{e['permutation']['null_95th']:.2f} p={e['permutation']['p_value']:.4f} works={e['works']}", flush=True)
        for a, b in (("v2, 4 windows", "v1, 4 windows"), ("v2, 14 windows", "v2, 4 windows"), ("v2, 14 windows", "v1, 4 windows")):
            d = out[f"{a} - {b}"] = E.paired_label_difference(preds[a], preds[b], y, g)
            print(f"{'':42} {a} - {b}: {d['difference']:+.3f} {[round(v, 2) for v in d['ci95']]}", flush=True)
        result["tests"][name] = out
    for rep, r in data.items():
        rc = DS.receiver_check(r)
        result["receiver_auc"][rep] = {k: rc[k] for k in ("roc_auc", "ci95", "permutation")}
        print(f"receiver AUC {rep:15} {rc['roc_auc']:.3f} {[round(v, 2) for v in rc['ci95']]}", flush=True)
    result["transfers_to_another_receiver"] = result["tests"]["I2 u2 -> u1 (day 2)"]["v2, 14 windows"]["works"]
    result["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (OUT / "drff_tracker_v2.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
