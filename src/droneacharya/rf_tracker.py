"""Emitter tracking v2: the spectrogram, emitter grouping and Wi-Fi recogniser of rf_emitters, with corrected detection.

rf_emitters (v1) is frozen: the recorded results in docs/results/claims.md were made with it. New work uses this module.
What v1 got wrong, as measured in the 2026-11-10 audit, and what changes here:

  noise became emitters    v1 keeps any 3 connected cells above a 1e-3 threshold; a 100 ms capture has 10 million cells.
                           Here a blob needs a seed cell that noise alone would produce in 1 capture in 100, and weaker
                           cells only extend it. Cells added by gap bridging do not count towards its size.
  receiver roll-off        v1 caps the floor at 2x the band's quiet level, so a receiver whose passband varies by more than
  became signal            3 dB sees its own noise as signal. The cap here is 10 dB, and the floor is a low quantile over
                           time, so an emitter that pauses 10% of the time does not raise it.
  bursts merged on a       v1 ends a burst when it falls to the noise floor. Next to a strong transmitter its residue fills
  sensitive receiver       the gaps. Here a burst ends 25 dB below the peak of its own frequency bin.

Limit: without a calibrated `floor`, an emitter that never pauses and is under ~10 dB above the quiet level is missed.
"""
import numpy as np
from scipy import ndimage

from .rf_emitters import GAP_FRAMES, Blob, emitters, is_wifi, spectrogram  # noqa: F401  (is_wifi re-exported)

QUANTILE = 0.10                # share of the time every bin is assumed free of signal
ROLL_OFF = 10.0                # power ratio: passband variation a receiver may show (10 dB)
BELOW_PEAK = 10 ** -2.5        # a burst ends 25 dB below the bin's own peak
FALSE_SEEDS = 0.01             # expected noise-only seed cells per capture
GROW_PFA = 1e-3
MIN_CELLS = 3


def noise_floor(spec, floor=None):
    """MEAN noise power per bin. `floor`: a calibrated one for this receiver and gain."""
    if floor is not None:
        return np.broadcast_to(np.asarray(floor, np.float32), spec.power.shape[1:]).copy()
    # a noise cell is exponential, so its q-quantile is -ln(1 - q) times its mean
    per_bin = np.quantile(spec.power, QUANTILE, axis=0) / -np.log1p(-QUANTILE)
    return np.minimum(per_bin, ROLL_OFF * np.percentile(per_bin, 25))


def _notch(mask, spec):
    """DC is never a detection on its own (LO spur), but an emitter on both sides of it stays one emitter."""
    c = spec.nfft // 2
    mask[:, c - 1:c + 2] = (mask[:, c - 2] & mask[:, c + 2])[:, None]
    return mask


def masks(spec, floor):
    """(seed, grow): cells that start a blob, and cells that may extend one."""
    peak = np.quantile(spec.power, 0.999, axis=0)
    level = np.maximum(-np.log(GROW_PFA) * floor, BELOW_PEAK * peak)
    seed = np.maximum(-np.log(FALSE_SEEDS / spec.power.size) * floor, level)
    return _notch(spec.power > seed[None, :], spec), _notch(spec.power > level[None, :], spec)


def blobs(spec, floor):
    seed, grow = masks(spec, floor)
    bridged = ndimage.binary_closing(grow, structure=np.ones((GAP_FRAMES + 2, 1)), border_value=0) | grow
    labels, n = ndimage.label(bridged, structure=np.ones((3, 3)))
    if n == 0:
        return []
    cells = np.bincount(labels[grow], minlength=n + 1)
    seeds = np.bincount(labels[seed], minlength=n + 1)
    keep = (seeds > 0) & (cells >= MIN_CELLS)
    out = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if not keep[i]:
            continue
        t, f = box
        inside = labels[box] == i
        power = spec.power[box]
        excess = np.where(inside, np.clip(power - floor[None, f], 0, None), 0).sum(axis=0)
        cumulative = np.cumsum(excess) / (excess.sum() + 1e-30)
        lo, hi = np.searchsorted(cumulative, 0.005), np.searchsorted(cumulative, 0.995)
        edge = spec.bin_hz / 2
        snr = float((power / floor[None, f])[inside].max())
        out.append(Blob(t.start * spec.frame_s, t.stop * spec.frame_s,
                        float(spec.bin_freq(f.start) - edge), float(spec.bin_freq(f.stop - 1) + edge),
                        int(cells[i]), float(10 * np.log10(snr)),
                        (float(spec.bin_freq(f.start + lo) - edge), float(spec.bin_freq(f.start + hi) + edge))))
    return out


def analyse(x, fs, floor=None):
    """Capture → (spectrogram, floor, blobs, emitters), as rf_emitters.analyse."""
    spec = spectrogram(x, fs)
    fl = noise_floor(spec, floor)
    found = blobs(spec, fl)
    return spec, fl, found, emitters(found, spec, len(x) / fs)
