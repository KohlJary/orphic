"""A vocal chain's two missing pieces: a de-esser, and a probe that measures a vocal the
way the tone probe measures a guitar.

The rest of a vocal chain is already in a chain's built-ins: EQ (peak, lowshelf, highshelf,
highpass, lowpass), compressor, distortion for saturation, reverb and delay.

De-esser (`{"builtin": "deesser", ...}`): the signal is split at frequency_hz into the ess
band and the rest, with a zero-phase filter so the two add back to the original exactly.
The band's own short-time level drives the gain reduction, and only the band is turned
down. Below the threshold nothing changes. It renders offline, so it looks ahead for free.

Probe (`probe`): what a vocal sounds like, in numbers a chain can move:
  - level and crest (dBFS RMS, peak over RMS)
  - band shares (dB of the whole): body 100-250 Hz, mud 250-500, presence 2-5 kHz,
    ess 5-10 kHz, air 10-16 kHz
  - ess_peaks_db: how loud the loudest esses are (the ess band's 99.5th percentile, 10 ms
    RMS) against the voice's typical level (the median of its voiced 10 ms frames). Harsh
    esses come up close to the voice or past it; a de-esser brings them down
  - spread_db: how far the loud stretches stand above the quiet ones (400 ms windows,
    95th against 10th percentile of the voiced ones). A compressor brings it down.

`against` puts a take next to a reference's vocal (Acousmatic's lead stem, say) and says
which chain stage each audible difference points at. The reference's stem carries bleed
from the mix, so band shares are approximate; the differences are a place to start
listening, not a verdict.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

BANDS = {"body": (100, 250), "mud": (250, 500), "presence": (2000, 5000), "ess": (5000, 10000), "air": (10000, 16000)}
WIN_S = 0.4
AUDIBLE_DB = 2.0      # band and spread differences below this aren't reported


def _mono(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a.mean(axis=0) if a.ndim > 1 else a


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def _short_rms(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, n)
    k = np.ones(n) / n
    return np.sqrt(np.convolve(x * x, k, mode="same"))


class DeEsser:
    """A compressor on the ess band only. threshold_db is the band's level (dBFS, 5 ms RMS)
    above which it's turned down by ratio; release_ms holds the reduction through an ess."""

    def __init__(self, threshold_db: float = -30.0, ratio: float = 4.0, frequency_hz: float = 5500.0,
                 release_ms: float = 60.0):
        if ratio < 1:
            raise ValueError("ratio is 1 or more")
        if not 1000 <= frequency_hz <= 16000:
            raise ValueError("frequency_hz is 1000-16000")
        self.threshold_db, self.ratio, self.frequency_hz, self.release_ms = (
            float(threshold_db), float(ratio), float(frequency_hz), float(release_ms))

    def split(self, x: np.ndarray, sr: int):
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, self.frequency_hz, btype="highpass", fs=sr, output="sos")
        band = sosfiltfilt(sos, x, axis=-1)
        return x - band, band

    def reduction_db(self, band: np.ndarray, sr: int) -> np.ndarray:
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        env = _short_rms(_mono(band), int(0.005 * sr))
        over = 20 * np.log10(np.maximum(env, 1e-12)) - self.threshold_db
        gr = np.maximum(0.0, over) * (1 - 1 / self.ratio)
        hold = max(1, int(self.release_ms / 1000 * sr))
        gr = maximum_filter1d(gr, size=hold)        # held through the ess, and it sees each one coming
        return uniform_filter1d(gr, size=max(1, int(0.002 * sr)))         # no clicks

    def __call__(self, audio: np.ndarray, sr: int, reset: bool = True) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64)
        rest, band = self.split(x, sr)
        g = 10 ** (-self.reduction_db(band, sr) / 20)
        return (rest + band * g).astype(np.float32)


def _band_share_db(spec: np.ndarray, freqs: np.ndarray, lo: float, hi: float, total: float) -> float:
    sel = (freqs >= lo) & (freqs < hi)
    return _db(np.sqrt(spec[sel].sum() / max(total, 1e-24)))


def probe(audio: np.ndarray, sr: int) -> Dict:
    x = _mono(audio)
    if not len(x) or float(np.sqrt(np.mean(x * x))) < 1e-5:
        return {"error": "too quiet to measure"}
    rms = float(np.sqrt(np.mean(x * x)))
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    total = float(spec[(freqs >= 80)].sum())
    shares = {k: round(_band_share_db(spec, freqs, lo, hi, total), 1) for k, (lo, hi) in BANDS.items()}

    from scipy.signal import butter, sosfiltfilt
    ess = sosfiltfilt(butter(4, [5000, min(10000, sr / 2 - 1)], btype="bandpass", fs=sr, output="sos"), x)
    e = 20 * np.log10(np.maximum(_short_rms(ess, int(0.01 * sr)), 1e-12))
    v = 20 * np.log10(np.maximum(_short_rms(x, int(0.01 * sr)), 1e-12))
    voiced = v[v > v.max() - 30]
    peaks = float(np.percentile(e, 99.5) - np.median(voiced)) if len(voiced) else 0.0

    n = int(WIN_S * sr)
    w = np.array([np.sqrt(np.mean(x[i:i + n] ** 2)) for i in range(0, max(1, len(x) - n + 1), n)])
    wdb = 20 * np.log10(np.maximum(w, 1e-12))
    loud = wdb[wdb > wdb.max() - 30]
    spread = float(np.percentile(loud, 95) - np.percentile(loud, 10)) if len(loud) > 2 else 0.0
    return {"level_db": round(_db(rms), 1), "crest_db": round(_db(float(np.abs(x).max())) - _db(rms), 1),
            "bands_db": shares, "ess_peaks_db": round(peaks, 1), "spread_db": round(spread, 1)}


MOVES = {
    ("mud", 1): "cut around 300 Hz: {\"builtin\": \"peak\", \"cutoff_frequency_hz\": 300, \"gain_db\": -3, \"q\": 1}",
    ("body", 1): "thin the low end: a lowshelf cut at 200 Hz, or a highpass at 100",
    ("body", -1): "more body: a lowshelf lift at 200 Hz",
    ("presence", -1): "lift presence: {\"builtin\": \"peak\", \"cutoff_frequency_hz\": 3000, \"gain_db\": 3, \"q\": 1}",
    ("presence", 1): "ease presence: a peak cut around 3 kHz",
    ("air", -1): "more air: {\"builtin\": \"highshelf\", \"cutoff_frequency_hz\": 10000, \"gain_db\": 3}",
    ("air", 1): "less air: a highshelf cut at 10 kHz, or a lowpass",
    ("ess", 1): "the ess band is louder overall: a highshelf cut at 6 kHz, or a de-esser",
    ("ess", -1): "the ess band is quieter overall (a de-esser set too hard, or a dull take)",
    ("ess_peaks", 1): "the esses peak harder: {\"builtin\": \"deesser\", \"threshold_db\": -30, \"ratio\": 4}",
    ("spread", 1): "louder and quieter stretches are further apart: a compressor "
                   "(threshold_db -18, ratio 3, attack_ms 10, release_ms 120)",
    ("spread", -1): "flatter than the reference: ease the compressor",
}


def against(mine: Dict, ref: Dict) -> List[Dict]:
    """Each audible difference (mine minus the reference) and the chain stage it points at."""
    out = []
    for k in BANDS:
        d = mine["bands_db"][k] - ref["bands_db"][k]
        if abs(d) >= AUDIBLE_DB and (k, int(np.sign(d))) in MOVES:
            out.append({"what": k, "diff_db": round(d, 1), "try": MOVES[(k, int(np.sign(d)))]})
    for k in ("ess_peaks", "spread"):
        d = mine[f"{k}_db"] - ref[f"{k}_db"]
        if abs(d) >= AUDIBLE_DB and (k, int(np.sign(d))) in MOVES:
            out.append({"what": k, "diff_db": round(d, 1), "try": MOVES[(k, int(np.sign(d)))]})
    return sorted(out, key=lambda r: -abs(r["diff_db"]))


MAX_S = 600


def load(path, sr: int) -> np.ndarray:
    """An audio file as (2, n) at sr, up to MAX_S seconds."""
    import soundfile as sf
    y, fs = sf.read(str(path), always_2d=True)
    y = y[: int(MAX_S * fs)].T.astype(np.float64)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    if fs != sr:
        import librosa
        y = librosa.resample(y, orig_sr=fs, target_sr=sr, res_type="soxr_hq")
    return y[:2]


def run(path, chain=None, against_path=None, out=None) -> Dict:
    """Probe a vocal take; with a chain, the take through it too (and written to out); with a
    reference, the differences and the stage each points at."""
    from .song import SR, apply_fx, check_chain
    y = load(path, SR)
    rep: Dict = {"take": str(path), "dry": probe(y, SR)}
    heard = rep["dry"]
    if chain:
        check_chain(chain)
        wet = apply_fx(y, chain)
        rep["through_chain"] = heard = probe(wet, SR)
        if out:
            import soundfile as sf
            sf.write(str(out), wet.T, SR)
            rep["wrote"] = str(out)
    if against_path:
        ref = probe(load(against_path, SR), SR)
        rep["reference"] = ref
        rep["against"] = against(heard, ref) if "error" not in heard and "error" not in ref else []
        rep["note"] = ("A record's vocal stem carries bleed from the mix, so its bands are approximate: "
                       "a place to start listening, not a verdict.")
    return rep
