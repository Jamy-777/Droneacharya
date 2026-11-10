"""DroneRFb-DIR: one streaming pass over the 68 GB archive: inventory, CRC check, statistics and every feature set
our models use, without extracting the archive (the disk cannot hold it twice).

No model is fitted here. Per inner .mat file (one 50 ms slice of complex I/Q at 80 MS/s):
  inventory   name, original name (test files are renamed; test_labels.txt maps them), split, unit, model,
              environment, setting, slice, recording; sample count; MAT header creation time; DC, RMS, peak,
              saturation share, non-finite count
  psd         1,024-bin average power spectrum (log10), for comparing background and drone recordings
  v12         8 steered 40 MHz tiles (rf_common.steered_tile, as run_rf_cross.py v1.2) at even positions:
              log RMS before normalisation, centre, rf_features
  stage2      4 steered 14 MHz tiles (as run_rf_stage2.py): rf_features; the tiles themselves are kept
  emitters    rf_emitters.analyse on the whole 50 ms: the emitter vector of check_rfuav_rma_identification.py,
              the dominant emitter's SNR, and the number of bursts the 802.11 recogniser accepts

The main process only unwraps the outer volumes and frames the inner files; workers inflate, CRC-check, parse and
compute. Outputs: DroneacharyaData/interim/dronerfb_dir/ (inventory.json, v12.json, stage2.json,
stage2_tiles.npy, emitters.json, psd.npy, order.json).
"""
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from droneacharya.index import dronerfb_dir as DIR  # noqa: E402
from droneacharya.paths import DATA_ROOT  # noqa: E402

OUT = DATA_ROOT / "interim" / "dronerfb_dir"
FS, FC = DIR.SAMPLE_RATE_HZ, DIR.CENTER_FREQUENCY_HZ
SEARCH = (2.40e9, 2.48e9)           # the receiver's band (inside rf_common.SEARCH_24)
BLOCK = int(250e-6 * FS)            # 250 us
V12, STAGE2 = 8, 4
WORKERS, IN_FLIGHT = 4, 8           # free commit memory was 4.8 GB on 2026-10-09
LIMIT = int(os.environ.get("DIR_LIMIT", "0"))       # smoke test: first LIMIT files only

# Copied verbatim from scripts/check_rfuav_rma_identification.py (workers must not load scikit-learn: memory).
EMITTER_KEYS = ("log_bw", "log_burst", "hop_set", "span_mhz", "log_interval", "interval_cv", "duty", "continuous")


def emitter_vector(found):
    v = {"n_emitters_5": float(sum(e["blobs"] >= 5 for e in found))}
    for r in range(3):
        e = found[r] if r < len(found) else None
        values = (np.log10(e["bandwidth_hz"]), np.log10(e["burst_s"]), e["hop_set"], e["span_hz"] / 1e6,
                  np.log10(e["interval_s"]) if e["interval_s"] > 0 else np.nan, e["interval_cv"], e["duty"],
                  float(e["continuous"])) if e else (np.nan,) * len(EMITTER_KEYS)
        v.update({f"e{r}_{k}": float(x) for k, x in zip(EMITTER_KEYS, values)})
    return v


def work(name, method, crc, data):
    import h5py
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        from droneacharya import rf_common as R
        from droneacharya import rf_emitters as RE
        from droneacharya.rf_features import rf_tile_features
        raw = DIR.inflate(name, method, crc, data)
        header = raw[:116].decode("latin1")
        with h5py.File(io.BytesIO(raw), "r") as h:
            i, q = h["I"][()].ravel(), h["Q"][()].ravel()
        x = (i + 1j * q).astype(np.complex64)
        mag = np.abs(x)
        peak = float(mag.max())
        stats = {"n_samples": int(len(x)), "header": header.strip(), "dc_i": float(i.mean()), "dc_q": float(q.mean()),
                 "rms": float(np.sqrt(np.mean(mag.astype(np.float64) ** 2))), "peak": peak,
                 "saturated_share": float(np.mean(np.maximum(np.abs(i), np.abs(q)) >= 0.999 * max(np.abs(i).max(), np.abs(q).max()))),
                 "non_finite": int((~np.isfinite(i)).sum() + (~np.isfinite(q)).sum())}
        frames = x[: len(x) // 1024 * 1024].reshape(-1, 1024)
        psd = np.log10(np.mean(np.abs(np.fft.fftshift(np.fft.fft(frames * np.hanning(1024), axis=1), axes=1)) ** 2,
                               axis=0) + 1e-30).astype(np.float32)
        v12 = []
        for s in np.linspace(0, len(x) - BLOCK, V12).astype(int):
            block = x[s:s + BLOCK].astype(np.complex128)
            tile, centre = R.steered_tile(block, FS, FC, search=SEARCH, width=40e6)
            v12.append({"start": int(s), "centre_hz": centre,
                        "log_rms": float(np.log10(np.sqrt(np.mean(np.abs(tile.astype(np.complex128)) ** 2)) + 1e-12)),
                        **rf_tile_features(tile, 40e6)})
        s2_tiles, s2 = [], []
        for s in np.linspace(0, len(x) - BLOCK, STAGE2).astype(int):
            tile, centre = R.steered_tile(x[s:s + BLOCK].astype(np.complex128), FS, FC, search=SEARCH, width=R.STAGE2_WIDTH)
            s2_tiles.append(tile.astype(np.complex64))
            s2.append({"start": int(s), "centre_hz": centre, **rf_tile_features(tile, R.STAGE2_WIDTH)})
        spec, floor, found, emitters = RE.analyse(x, FS)
        wide = [b for b in found if 14e6 <= b.bandwidth <= 44e6][:60]
        em = {**emitter_vector(emitters), "snr_db": float(emitters[0]["snr_db"]) if emitters else float("nan"),
              "blobs": len(found), "wide_bursts": len(wide), "wifi_bursts": int(sum(RE.is_wifi(x, FS, b) for b in wide))}
        return name, stats, psd, v12, s2, np.stack(s2_tiles), em


def main():
    global OUT
    if LIMIT:
        OUT = OUT / "smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    zip_path = DIR.outer_zip()
    entries = DIR.central_directory(zip_path)
    names = DIR.labels(zip_path, entries)
    mats = [e["name"] for e in entries if e["name"].endswith(".mat")][: LIMIT or None]
    position = {}
    psd = np.zeros((len(mats), 1024), np.float32)
    tiles = np.lib.format.open_memmap(OUT / "stage2_tiles.npy", mode="w+", dtype=np.complex64, shape=(len(mats), STAGE2, BLOCK * 14 // 80))
    inventory, v12, stage2, emitters = [], [], [], []

    def collect(result):
        name, stats, p, t12, t2, arr, em = result
        k = position[name]
        original, split, label = names[name]
        meta = {"inner": name, "position": k, "original": original, "split": split, "official_label": label,
                **DIR.parse(original)}
        inventory.append({**meta, **stats})
        psd[k] = p
        tiles[k] = arr[:, : tiles.shape[2]]
        v12.extend({"position": k, "tile": j, **r} for j, r in enumerate(t12))
        stage2.extend({"position": k, "tile": j, **r} for j, r in enumerate(t2))
        emitters.append({"position": k, **em})

    with ProcessPoolExecutor(WORKERS) as pool:
        pending = set()
        for n, (name, method, crc, data) in enumerate(f for f in DIR.frames(zip_path) if f[0].endswith(".mat")):
            if LIMIT and n >= LIMIT:
                break
            position[name] = len(position)
            pending.add(pool.submit(work, name, method, crc, data))
            if len(pending) >= IN_FLIGHT:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for d in done:
                    collect(d.result())
            if n % 250 == 0:
                print(f"  {n} files framed, {len(inventory)} done ({(time.time() - start) / 60:.1f} min)", flush=True)
        for d in pending:
            collect(d.result())
    tiles.flush()
    order = [None] * len(position)
    for name, k in position.items():
        order[k] = name
    for fname, obj in (("inventory.json", inventory), ("v12.json", v12), ("stage2.json", stage2),
                       ("emitters.json", emitters), ("order.json", order)):
        (OUT / fname).write_text(json.dumps(obj, default=float), encoding="utf-8")
    np.save(OUT / "psd.npy", psd)
    print(f"done: {len(inventory)} files in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
