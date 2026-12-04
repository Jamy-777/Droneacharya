"""Tracker v2 on synthetic signals whose truth is known: each test is a fault measured in v1."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
from test_rf_emitters import FS, band_noise, noise

from droneacharya import rf_emitters, rf_tracker as T

N = 1_000_000                                                 # 20 ms at 50 MS/s


def bursts(rng, snr_db, residue_db=None):
    """A 1 MHz emitter, 1 ms on / 1 ms off, on one channel; optionally its gaps only fall by residue_db."""
    gate = (np.arange(N) % 100_000 < 50_000).astype(float)
    if residue_db:
        gate = np.maximum(gate, 10 ** (-residue_db / 20))
    return noise(rng, N) + gate * band_noise(rng, N, FS, 6.5e6, 7.5e6, power=10 ** (snr_db / 10) * 1e6 / FS)


@pytest.mark.parametrize("seed", range(5))
def test_noise_alone_has_no_emitters(seed):
    assert T.analyse(noise(np.random.default_rng(seed), N), FS)[3] == []


def test_a_receiver_that_rolls_off_has_no_emitters():
    spectrum = np.fft.fft(noise(np.random.default_rng(0), N))
    spectrum[np.abs(np.fft.fftfreq(N)) > 0.35] *= 10 ** (-8 / 20)
    assert T.analyse(np.fft.ifft(spectrum), FS)[3] == []


@pytest.mark.parametrize("snr_db,residue_db", [(15, None), (30, None), (60, 35)])
def test_burst_timing_does_not_depend_on_signal_strength(snr_db, residue_db):
    top = T.analyse(bursts(np.random.default_rng(1), snr_db, residue_db), FS)[3][0]
    assert top["blobs"] == 10 and 0.95e-3 < top["burst_s"] < 1.05e-3 and 1.95e-3 < top["interval_s"] < 2.05e-3


def test_continuous_link_is_one_emitter():
    rng = np.random.default_rng(2)
    found = T.analyse(noise(rng, N) + band_noise(rng, N, FS, -9e6, 9e6, power=0.36 * 100), FS)[3]
    assert len(found) == 1 and found[0]["continuous"] and 15e6 < found[0]["bandwidth_hz"] < 22e6


def test_v1_stays_as_the_recorded_results_used_it():
    source = Path(rf_emitters.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(source).hexdigest().startswith("13b0e4c790c11cc8")
