"""The vocal chain's de-esser and probe, on a synthetic voice: syllables of a 180 Hz voiced
tone with formant-ish harmonics, and loud bursts of 5-10 kHz noise for esses."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orphic import vocal as V
from orphic.song import SR, SongError, apply_fx, check_chain


def voice(seconds=6.0, ess_gain=0.25, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * 180 * k * t) / k ** 0.8 * (1.6 if 3 <= k <= 4 else 1.0) for k in range(1, 24))
    syl = ((t % 0.5) < 0.35).astype(float)                       # a syllable every half second
    y = 0.05 * tone * syl
    from scipy.signal import butter, sosfilt
    noise = sosfilt(butter(4, [5000, 10000], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(len(t)))
    for start in np.arange(0.28, seconds - 0.1, 1.0):            # an ess at the end of every other syllable
        a, b = int(start * SR), int((start + 0.08) * SR)
        y[a:b] += ess_gain * noise[a:b] / np.abs(noise[a:b]).max()
    return np.vstack([y, y]).astype(np.float32)


def test_below_the_threshold_the_deesser_changes_nothing():
    y = voice()                                                  # esses peak around -22 dBFS (5 ms RMS)
    out = V.DeEsser(threshold_db=-6)(y, SR)
    assert np.abs(out - y).max() < 1e-5
    assert np.abs(V.DeEsser(threshold_db=-30)(y, SR) - y).max() > 0.01


def test_only_the_ess_band_is_turned_down():
    from scipy.signal import butter, sosfiltfilt
    y = voice()
    out = V.DeEsser(threshold_db=-40, ratio=10)(y, SR)
    low = butter(4, 2500, btype="lowpass", fs=SR, output="sos")
    diff = sosfiltfilt(low, (out - y)[0])
    assert np.abs(diff).max() < 0.02 * np.abs(sosfiltfilt(low, y[0])).max()   # the voice under an ess stays


def test_the_deesser_turns_the_esses_down_and_leaves_the_voice():
    y = voice()
    dry, wet = V.probe(y, SR), V.probe(apply_fx(y, [{"builtin": "deesser", "threshold_db": -35, "ratio": 6}]), SR)
    assert wet["ess_peaks_db"] <= dry["ess_peaks_db"] - 3
    assert abs(wet["bands_db"]["body"] - dry["bands_db"]["body"]) < 1.0
    assert wet["bands_db"]["ess"] < dry["bands_db"]["ess"] - 2


def test_a_chain_checks_the_deessers_knobs():
    check_chain([{"builtin": "deesser", "threshold_db": -30, "frequency_hz": 6000}])
    with pytest.raises(SongError, match="has no knee"):
        check_chain([{"builtin": "deesser", "knee": 3}])
    with pytest.raises(ValueError):
        V.DeEsser(frequency_hz=200)


def test_against_points_each_difference_at_a_stage():
    ref = voice(ess_gain=0.05)
    muddy = apply_fx(voice(), [{"builtin": "peak", "cutoff_frequency_hz": 350, "gain_db": 9, "q": 1.0}])
    got = {r["what"]: r for r in V.against(V.probe(muddy, SR), V.probe(ref, SR))}
    assert got["mud"]["diff_db"] > 2 and "300 Hz" in got["mud"]["try"]
    assert got["ess_peaks"]["diff_db"] > 2 and "deesser" in got["ess_peaks"]["try"]
    assert V.against(V.probe(ref, SR), V.probe(ref, SR)) == []
    nudged = apply_fx(ref, [{"builtin": "peak", "cutoff_frequency_hz": 3500, "gain_db": 1, "q": 1.0}])
    assert V.against(V.probe(nudged, SR), V.probe(ref, SR)) == []          # under 2 dB isn't reported


def test_spread_falls_under_a_compressor():
    y = voice()
    y[:, : len(y[0]) // 2] *= 0.15                              # a quiet verse, then a loud one
    comp = apply_fx(y, [{"builtin": "gain", "gain_db": 12},
                        {"builtin": "compressor", "threshold_db": -30, "ratio": 8, "attack_ms": 5, "release_ms": 100}])
    assert V.probe(comp, SR)["spread_db"] < V.probe(y, SR)["spread_db"] - 3
    assert "error" in V.probe(np.zeros((2, SR)), SR)


def test_cli(tmp_path):
    import soundfile as sf
    take, ref, out = tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "wet.wav"
    sf.write(str(take), voice().T, SR)
    sf.write(str(ref), voice(ess_gain=0.05).T, SR)
    orphic = Path(sys.executable).parent / "orphic"
    chain = json.dumps([{"builtin": "deesser", "threshold_db": -35}, {"builtin": "highshelf", "cutoff_frequency_hz": 10000, "gain_db": 2}])
    r = subprocess.run([str(orphic), "vocal", str(take), "--chain", chain, "--against", str(ref), "--out", str(out)],
                       capture_output=True, text=True)
    rep = json.loads(r.stdout)
    assert r.returncode == 0 and out.exists() and {"dry", "through_chain", "reference", "against", "note"} <= set(rep)
    r = subprocess.run([str(orphic), "vocal", str(take), "--chain", '[{"builtin": "nope"}]'], capture_output=True, text=True)
    assert r.returncode == 2 and "nope" in json.loads(r.stdout)["error"]
