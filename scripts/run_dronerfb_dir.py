"""DroneRFb-DIR: does it change what we can claim? Audit, shortcuts, the authors' protocol, honest identification,
cross-receiver detection with real background, and cross-dataset identification.

Design fixed before any model is fitted (2026-10-09, 03:00 IST). The user is asleep and runs git, so this file's
SHA-256 is written to results/checks/design_hashes.json before the run; commit it unchanged to check.

  data      DroneRFb-DIR: 6 DJI models (A Mavic 3 Pro, C Mini 2 SE, D Mini 4 Pro, E Mini 3, F Air 3, G Air 2S) x 3
            physical units; 4 recordings per unit (indoor S0, S1, S2 and OUT), 72 drone recordings cut into 50 ms
            slices; ONE background recording of 62 slices. 80 MS/s around 2.44 GHz (centre INFERRED). Features from
            scripts/inventory_dronerfb_dir.py. Groups = recordings; physical units for identification.
  Q1 audit  (descriptive) per-recording slice counts, MAT header times, RMS and noise floor (10th-percentile PSD
            bin), Wi-Fi bursts per slice; background versus drone recordings. Then, inside the dataset, no training:
            received power (log RMS of the 40 MHz tiles, direction fixed: more = drone) and the best single feature
            (optimistic) for drone versus background; and how predictable the recording is from one slice
            (recording identity, gbm, 5-fold over slices) as the size of the leakage in the authors' split.
  Q1b       the authors' protocol: their train/test split, 19 classes (18 units + background), gbm on emitter
            features and on tiles. Reported as the published-style number; it leaks (units 1-2 have slices of the
            same recordings on both sides), so it is never a claim.
  Q2 detect cross-receiver, both test classes from one receiver: models trained elsewhere, scored on every DIR slice
            (mean of the slice's tile scores):
              CardRF -> DIR   gbm on v1.2 40 MHz features (run_rf_cross.py), gbm and CNN on stage-2 14 MHz tiles
                              (run_rf_stage2.py recipe; CNN on the GPU, seed 0)
              UAVSig -> DIR   gbm on v1.2 features
              drones-only pool (RFUAV + RMA + DRFF-R2) -> DIR   kNN and GMM (run_merged_one_class.py)
            AUC with an interval resampling drone recordings (the background is ONE recording, so its variability is
            not in any interval and no permutation p is meaningful); accuracy, balanced accuracy, F1 at 0.5; paired
            difference against power inside DIR.
            decision: detection "transfers to DIR" only if the AUC interval is above 0.5 AND the paired difference
            against in-DIR power is above zero.
  Q3 ident  honest identification of the drone model (6-way), gbm, primary emitter features, secondary tiles:
              unseen unit       leave one physical unit out (18 folds), predictions pooled; per-slice and per-recording
              unseen condition  train on indoor recordings (S0-S2), test on OUT, and the reverse
            balanced accuracy, permutation p over units (2,000), interval over units; paired against bandwidth-only,
            SNR-only and power-only on the same folds.
            decision (as I-D): works if the interval's lower bound is above the permutation null's 95th percentile
            and p < 0.05; beyond each baseline if the paired interval is above zero.
  Q4 cross  DRFF-R2 (5.745 GHz, its receivers) -> DIR (2.4 GHz), the two models both hold: Mini 4 Pro and Air 2S.
            gbm on emitter features computed on 50 ms windows in both datasets (4 per DRFF-R2 capture), trained on
            all of DRFF-R2's 8 models, predicting DIR's D and G slices; share predicted correctly. Different band,
            receiver and site: descriptive only.

CPU for gbm (all cores), GPU for the CNN. Output: results/checks/dronerfb_dir.json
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

from droneacharya import evaluation as E  # noqa: E402
from droneacharya import splits  # noqa: E402
from droneacharya.paths import DATA_ROOT  # noqa: E402

IN = DATA_ROOT / "interim" / "dronerfb_dir"
OUT = DATA_ROOT / "results" / "checks"
RESULTS = DATA_ROOT / "results"
RF_PREFIX = ("shape_", "occupied", "active", "spectral", "duty", "transitions", "frame_", "centroid", "amplitude", "papr")
EM_META = {"position", "snr_db", "blobs", "wide_bursts", "wifi_bursts"}


# ---------------------------------------------------------------- data
def load():
    inv = sorted(json.loads((IN / "inventory.json").read_text(encoding="utf-8")), key=lambda r: r["position"])
    n = len(inv)
    v12 = json.loads((IN / "v12.json").read_text(encoding="utf-8"))
    s2 = json.loads((IN / "stage2.json").read_text(encoding="utf-8"))
    em = sorted(json.loads((IN / "emitters.json").read_text(encoding="utf-8")), key=lambda r: r["position"])
    meta = {k: np.array([r[k] if r[k] is not None else "" for r in inv]) for k in
            ("original", "split", "unit", "model", "env", "setting", "recording", "official_label")}
    meta["drone"] = meta["unit"] != ""
    meta["model"] = np.where(meta["drone"], meta["model"], "B")
    meta["unit"] = np.where(meta["drone"], meta["unit"], "B")
    meta["condition"] = np.where(meta["env"] == "OUT", "OUT", "IN")
    v12_names = sorted(k for k in v12[0] if k.startswith(RF_PREFIX))
    s2_names = sorted(k for k in s2[0] if k.startswith(RF_PREFIX))
    em_names = sorted(k for k in em[0] if k not in EM_META)
    return {"inv": inv, "n": n, "meta": meta, "v12": v12, "v12_names": v12_names, "s2": s2, "s2_names": s2_names,
            "em": em, "em_names": em_names, "psd": np.load(IN / "psd.npy"),
            "s2_tiles": np.load(IN / "stage2_tiles.npy", mmap_mode="r")}


def tile_matrix(rows, names, n, per):
    X = np.full((n, per, len(names)), np.nan)
    for r in rows:
        X[r["position"], r["tile"]] = [r[k] for k in names]
    return X


def slice_scores(tile_scores, per):
    return np.asarray(tile_scores).reshape(-1, per).mean(axis=1)


# ---------------------------------------------------------------- metrics
def binary(y, s, threshold=0.5):
    sys.path.insert(0, str(ROOT / "scripts"))
    from report_all_metrics import binary as B
    return B(y, s, threshold)


def auc_block(y, s, groups, with_threshold=True):
    s = np.asarray(s, float)
    r = E.subset_auc(s, y, groups, np.ones(len(y), bool))
    out = {"auc": r["roc_auc"], "ci95_resampling_drone_recordings": r["ci95"], "n": int(len(y)),
           "drone_slices": int(np.sum(y)), "background_slices": int(np.sum(~y))}
    if with_threshold:
        out["at_0.5"] = binary(y, s)
    return out


# ---------------------------------------------------------------- Q1
def audit(d):
    m, inv, psd = d["meta"], d["inv"], d["psd"]
    floor = np.percentile(psd, 10, axis=1)
    rms = np.array([r["rms"] for r in inv])
    wifi = np.array([e["wifi_bursts"] for e in d["em"]])
    headers = {}
    for r in inv:
        headers.setdefault(r["recording"], set()).add(r["header"].split("Created on: ")[-1].split(" HDF5")[0])
    per_rec = {}
    for rec in sorted(set(m["recording"])):
        sel = m["recording"] == rec
        per_rec[rec] = {"slices": int(sel.sum()), "rms_median": float(np.median(rms[sel])),
                        "noise_floor_log10_median": float(np.median(floor[sel])),
                        "wifi_bursts_per_slice": float(np.mean(wifi[sel])), "mat_header_times": sorted(headers[rec])}
    drone, bg = m["drone"], ~m["drone"]
    summary = {k: {"background": float(np.median(v[bg])), "drone_recordings_median": float(np.median(v[drone])),
                   "drone_recordings_p05_p95": [float(np.percentile(v[drone], 5)), float(np.percentile(v[drone], 95))]}
               for k, v in (("rms", rms), ("noise_floor_log10", floor), ("wifi_bursts_per_slice", wifi))}
    all_headers = sorted({h for v in headers.values() for h in v})
    return {"per_recording": per_rec, "background_vs_drone": summary, "distinct_mat_header_times": all_headers[:20],
            "n_distinct_mat_header_times": len(all_headers),
            "mean_psd_background": psd[bg].mean(axis=0).tolist(), "mean_psd_drone": psd[drone].mean(axis=0).tolist()}


def shortcuts(d):
    m = d["meta"]
    y, g = m["drone"], m["recording"]
    X12 = tile_matrix(d["v12"], d["v12_names"] + ["log_rms"], d["n"], 8)
    power = np.nanmean(X12[:, :, -1], axis=1)
    feats = np.nanmean(X12, axis=1)
    names = d["v12_names"] + ["log_rms"]
    aucs = {n: E.metric(y, feats[:, j]) for j, n in enumerate(names)}
    best = max(aucs, key=lambda n: abs(aucs[n] - 0.5))
    em = np.array([[e[k] for k in d["em_names"]] for e in d["em"]], float)
    em_aucs = {n: E.metric(y, np.nan_to_num(em[:, j], nan=np.nanmedian(em[:, j]))) for j, n in enumerate(d["em_names"])}
    em_best = max(em_aucs, key=lambda n: abs(em_aucs[n] - 0.5))
    folds = np.random.default_rng(0).integers(0, 5, d["n"])
    rec_pred = E.out_of_fold(feats, m["recording"].astype(object), folds, "gbm")
    return {"power_auc": auc_block(y, power, g, with_threshold=False),
            "best_single_tile_feature": {"feature": best, "auc_either_direction": abs(aucs[best] - 0.5) + 0.5},
            "best_single_emitter_feature": {"feature": em_best, "auc_either_direction": abs(em_aucs[em_best] - 0.5) + 0.5},
            "recording_identity_from_one_slice": {"balanced_accuracy": E.metric(m["recording"].astype(object), rec_pred),
                                                  "classes": int(len(set(m["recording"]))),
                                                  "chance": 1 / len(set(m["recording"]))},
            "_power": power}


def authors_protocol(d):
    m = d["meta"]
    tr, te = m["split"] == "train", m["split"] == "test"
    out = {}
    em = np.array([[e[k] for k in d["em_names"]] for e in d["em"]], float)
    X12 = np.nanmean(tile_matrix(d["v12"], d["v12_names"], d["n"], 8), axis=1)
    for name, X in (("emitters", em), ("tiles", X12)):
        pred = E.model("gbm").fit(X[tr], m["unit"][tr]).predict(X[te]).astype(object)
        out[name] = {"unit_balanced_accuracy_19_classes": E.metric(m["unit"][te].astype(object), pred),
                     "accuracy": float(np.mean(pred == m["unit"][te])),
                     "unseen_units_only (unit 3 of each model)": E.metric(
                         m["unit"][te & np.char.endswith(m["unit"], "3")].astype(object),
                         pred[np.char.endswith(m["unit"][te], "3")])}
    return out


# ---------------------------------------------------------------- Q2
def _scores_one_class(pool_X, test_X):
    import run_merged_one_class as M
    return M.one_class_scores(pool_X, test_X)


def detection(d, power):
    import run_merged_one_class as M
    m = d["meta"]
    y, g = m["drone"], m["recording"]
    out = {}
    # v1.2 40 MHz: CardRF and UAVSig training rows (run_rf_cross.py v1.2 caches)
    X12 = tile_matrix(d["v12"], d["v12_names"], d["n"], 8).reshape(-1, len(d["v12_names"]))
    for source in ("cardrf", "uavsig"):
        rows = json.loads(sorted((RESULTS / "rf_cross_v1.2").glob(f"{source}-*.features.json"))[-1].read_text(encoding="utf-8"))
        caps = {c["capture_id"]: c for c in splits.captures_of(source)}
        Xs = np.array([[r[k] for k in d["v12_names"]] for r in rows])
        ys = np.array([caps[r["capture_id"]]["label_uas_present"] for r in rows])
        s = slice_scores(E.positive_scores(E.model("gbm").fit(Xs, ys), X12), 8)
        out[f"{source} -> DIR (v1.2 gbm)"] = {**auc_block(y, s, g), "minus_power": E.paired_difference(s, power, y, g)}
    # stage-2 14 MHz: CardRF gbm and CNN
    ids, feats, tiles, meta = M.stage2_set("cardrf")
    c_y = np.array([meta[i]["label_uas_present"] for i in ids])
    c_X = np.array([[f[k] for k in d["s2_names"]] for f in feats])
    X2 = tile_matrix(d["s2"], d["s2_names"], d["n"], 4).reshape(-1, len(d["s2_names"]))
    s = slice_scores(E.positive_scores(E.model("gbm").fit(c_X, c_y), X2), 4)
    out["cardrf -> DIR (stage-2 gbm)"] = {**auc_block(y, s, g), "minus_power": E.paired_difference(s, power, y, g)}
    from droneacharya import cnn
    net = cnn.train(cnn.spectrograms(np.asarray(tiles)), c_y)
    dir_tiles = d["s2_tiles"].reshape(-1, d["s2_tiles"].shape[-1])
    p = np.concatenate([cnn.predict(net, cnn.spectrograms(np.asarray(dir_tiles[i:i + 8192]))) for i in range(0, len(dir_tiles), 8192)])
    s = slice_scores(p, 4)
    out["cardrf -> DIR (stage-2 CNN)"] = {**auc_block(y, s, g), "minus_power": E.paired_difference(s, power, y, g)}
    # drones-only pool (14 MHz features)
    pool = json.loads(sorted(M.OUT.glob("rf_pool-*.features.json"))[-1].read_text(encoding="utf-8"))
    names = M.names_of(pool)
    Xp = np.array([[r[k] for k in names] for r in pool])
    Xd = tile_matrix(d["s2"], names, d["n"], 4).reshape(-1, len(names))
    for model, sc in M.one_class_scores(Xp, Xd).items():
        s = slice_scores(sc, 4)
        out[f"drones-only pool -> DIR ({model})"] = {**auc_block(y, s, g, with_threshold=False),
                                                     "minus_power": E.paired_difference(s, power, y, g)}
    for k, v in out.items():
        v["transfers"] = bool(v["ci95_resampling_drone_recordings"][0] > 0.5 and v["minus_power"]["ci95"][0] > 0)
    return out


# ---------------------------------------------------------------- Q3
def _fit_classes(X_tr, y_tr, X_te):
    with threadpool_limits(1):
        fitted = E.model("gbm").fit(X_tr, y_tr)
        return list(fitted.classes_), fitted.predict_proba(X_te)


def pooled(X, y, folds):
    out = Parallel(n_jobs=8)(delayed(_fit_classes)(X[tr], y[tr], X[te]) for tr, te in folds)
    classes = sorted(set(y))
    rows = np.concatenate([np.flatnonzero(te) for _, te in folds])
    P = np.zeros((len(rows), len(classes)))
    at = 0
    for (fc, proba), (_, te) in zip(out, folds):
        n = int(te.sum())
        for j, c in enumerate(fc):
            P[at:at + n, classes.index(c)] = proba[:, j]
        at += n
    return rows, P, np.array(classes, object)[P.argmax(axis=1)], classes


def identification(d, power):
    m = d["meta"]
    drone = m["drone"]
    em = np.array([[e[k] for k in d["em_names"]] for e in d["em"]], float)
    snr = np.array([e["snr_db"] for e in d["em"]], float)
    X12 = np.nanmean(tile_matrix(d["v12"], d["v12_names"], d["n"], 8), axis=1)
    bw_em = [j for j, n in enumerate(d["em_names"]) if n.endswith("_log_bw")]
    units = sorted(set(m["unit"][drone]))
    tests = {
        "unseen unit (leave one physical unit out)": [(drone & (m["unit"] != u), drone & (m["unit"] == u)) for u in units],
        "unseen condition: indoor -> OUT": [(drone & (m["condition"] == "IN"), drone & (m["condition"] == "OUT"))],
        "unseen condition: OUT -> indoor": [(drone & (m["condition"] == "OUT"), drone & (m["condition"] == "IN"))],
    }
    out = {}
    for rep, X in (("emitters", em), ("tiles", X12)):
        for name, folds in tests.items():
            y = m["model"].astype(object)
            rows, P, pred, classes = pooled(X, y, folds)
            yt, gu, rec = y[rows], m["unit"][rows], m["recording"][rows]
            base = {}
            for bname, B in (("bandwidth", em[:, bw_em] if rep == "emitters" else X12[:, [d["v12_names"].index("occupied_bw_mhz")]]),
                             ("snr", snr[:, None]), ("power", power[:, None])):
                bp = pooled(B, y, folds)[2]
                base[bname] = {"balanced_accuracy": E.metric(yt, bp), "full_minus": E.paired_label_difference(pred, bp, yt, gu)}
            r = E.evaluate_external_labels(pred, yt, gu)
            recs = np.unique(rec)
            rec_pred = np.array([np.array(classes, object)[P[rec == c].mean(axis=0).argmax()] for c in recs], object)
            rec_y = np.array([yt[rec == c][0] for c in recs], object)
            rec_u = np.array([gu[rec == c][0] for c in recs])
            r.update({"chance": 1 / 6, "baselines": base, "per_recording": E.evaluate_external_labels(rec_pred, rec_y, rec_u),
                      "per_model_recall": {c: float(np.mean(pred[yt == c] == c)) for c in sorted(set(yt))}})
            r["works"] = bool(r["ci95"][0] > r["permutation"]["null_95th"] and r["permutation"]["p_value"] < 0.05)
            r["beyond"] = {k: bool(v["full_minus"]["ci95"][0] > 0) for k, v in base.items()}
            out[f"[{rep}] {name}"] = r
    return out


# ---------------------------------------------------------------- Q4
def _drff_50ms(capture_id):
    with threadpool_limits(1):
        sys.path.insert(0, str(ROOT / "scripts"))
        from inventory_dronerfb_dir import emitter_vector
        from droneacharya import rf_emitters as RE
        from droneacharya import signal
        fs = signal.read(capture_id, count=1).sample_rate_hz
        n = int(0.05 * fs)
        return [emitter_vector(RE.analyse(signal.read(capture_id, start=int(s), count=n).samples[0], fs)[3])
                for s in np.linspace(0, 140_000_000 - n, 4).astype(int)]


def cross_dataset(d):
    from droneacharya.index import read
    import check_drff_snr_audit as DS
    caps, meta = DS.captures_and_meta()
    path = OUT / "drff_emitters_50ms.json"
    if not path.exists():
        rows = Parallel(n_jobs=4)(delayed(_drff_50ms)(c["capture_id"]) for c in caps)
        path.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    X_tr = np.array([[w[k] for k in d["em_names"]] for ws in rows for w in ws], float)
    y_tr = np.array([m["model"] for m in meta for _ in range(4)], object)
    fitted = E.model("gbm").fit(X_tr, y_tr)
    em = np.array([[e[k] for k in d["em_names"]] for e in d["em"]], float)
    out = {}
    for letter, drff_model in (("D", "mini4PRO"), ("G", "mavicAir2s")):
        sel = d["meta"]["model"] == letter
        pred = fitted.predict(em[sel]).astype(object)
        values, counts = np.unique(pred, return_counts=True)
        out[f"DIR {letter} ({drff_model} in DRFF-R2)"] = {"share_correct": float(np.mean(pred == drff_model)),
                                                         "chance": 1 / 8, "slices": int(sel.sum()),
                                                         "predicted": {str(v): int(c) for v, c in zip(values, counts)}}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    d = load()
    print(f"  {d['n']} slices loaded", flush=True)
    result = {"audit": audit(d)}
    sc = shortcuts(d)
    power = sc.pop("_power")
    result["shortcuts"] = sc
    print("shortcuts:", json.dumps(sc, default=float)[:600], flush=True)
    result["authors_protocol"] = authors_protocol(d)
    print("authors' protocol:", result["authors_protocol"], flush=True)
    result["detection"] = detection(d, power)
    for k, v in result["detection"].items():
        print(f"detect {k:38} AUC {v['auc']:.3f} {[round(x, 2) for x in v['ci95_resampling_drone_recordings']]} "
              f"minus power {v['minus_power']['difference']:+.3f} {[round(x, 2) for x in v['minus_power']['ci95']]} "
              f"transfers={v['transfers']}", flush=True)
    result["identification"] = identification(d, power)
    for k, v in result["identification"].items():
        print(f"ident {k:52} {v['balanced_accuracy']:.3f} {[round(x, 2) for x in v['ci95']]} null95 "
              f"{v['permutation']['null_95th']:.3f} works={v['works']} beyond={v['beyond']} per-rec "
              f"{v['per_recording']['balanced_accuracy']:.3f}", flush=True)
    result["cross_dataset_identification"] = cross_dataset(d)
    print("cross-dataset:", result["cross_dataset_identification"], flush=True)
    result["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (OUT / "dronerfb_dir.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
