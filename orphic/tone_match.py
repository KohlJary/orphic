"""Her tone against a record's: her rig through the tone probe, next to the guitars on a
record she loves (their separated stem), and which knobs would move hers closer.

The record side is a stem file (Acousmatic's `listen --stems` writes other.flac: the
guitars, and whatever keys and synths share their space). It's measured on the same bands
the probe uses (sub, low, mud, scoop, mid, presence, fizz, air, each in dB against the
whole), plus crest and width. Only the balance from 200 Hz up is matched (TONE_BANDS):
below that, a band mostly says which notes are played (a song tuned down puts its low
string in the sub band, the probe's lowest E sits above it), not what the rig does. The
probe plays E chords and a song plays its own notes, so harmonics, sustain and chugs
aren't like for like either.

Knobs: for each effect in her chain that Monochord has mapped, each swept knob's settings
are tried against the gap, assuming the knob moves her tone the way it moved the map's
(from the map's default patch, one knob at a time, no interactions). The best setting
per knob is kept if it closes the gap by at least MIN_GAIN_DB (RMS over the bands); the
top few are offered as places to start, not answers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .tone import BANDS

MAPS = Path(__file__).resolve().parent.parent / "maps"
TONE_BANDS = ("mud", "scoop", "mid", "presence", "fizz", "air")   # 200 Hz up: the rig's part, not the notes'
NOTE_BANDS = ("sub", "low")
MIN_GAIN_DB = 0.5
SAY_DB = 3.0
QUIET_DB = -60.0
MAX_S = 180.0
NAMES = {"sub": "sub", "low": "low end", "mud": "low mids (mud)", "scoop": "the scoop zone", "mid": "mids",
         "presence": "presence", "fizz": "fizz", "air": "air"}


def measure_stem(path, sr_out: int = 44100) -> Dict[str, float]:
    """A stem file's band balance (the probe's bands, dB against 20 Hz-18 kHz), crest and width."""
    import soundfile as sf
    y, sr = sf.read(str(path), always_2d=True)
    y = y[: int(MAX_S * sr)].T.astype(np.float64)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    mono = y.mean(axis=0)
    if not len(mono) or float(np.abs(mono).max()) < 1e-5:
        raise ValueError(f"{path} is silent")
    S = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    f = np.fft.rfftfreq(len(mono), 1 / sr)
    tot = S[(f >= 20) & (f < 18000)].sum() + 1e-20
    out = {f"band_{k}_db": round(float(10 * np.log10(S[(f >= lo) & (f < hi)].sum() / tot + 1e-20)), 1)
           for k, (lo, hi) in BANDS.items()}
    out["crest_db"] = round(float(20 * np.log10(np.abs(mono).max() / (np.sqrt(np.mean(mono ** 2)) + 1e-12))), 1)
    m, s = (y[0] + y[1]) / 2, (y[0] - y[1]) / 2
    out["width"] = round(float((s ** 2).sum() / ((m ** 2).sum() + (s ** 2).sum() + 1e-20)), 3)
    return out


def _bands(t: Dict) -> Dict[str, float]:
    return {k: t[f"band_{k}_db"] for k in BANDS if t.get(f"band_{k}_db") is not None}


def gap(hers: Dict, theirs: Dict, bands=TONE_BANDS) -> Dict[str, float]:
    """Hers minus theirs, per band, where both have something there."""
    h, t = _bands(hers), _bands(theirs)
    return {k: round(h[k] - t[k], 1) for k in bands
            if k in h and k in t and h[k] > QUIET_DB and t[k] > QUIET_DB}


def _rms(g: Dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in g.values()) / len(g)) if g else 0.0


def _map_for(fx: Dict, maps: Path) -> Optional[Dict]:
    name = str(fx.get("lv2") or fx.get("plugin") or "")
    name = name[4:] if name.startswith("lv2:") else name
    if not name or not maps.is_dir():
        return None
    for d in maps.iterdir():
        if d.name.lower() == name.lower() and (d / "map.json").is_file():
            return json.loads((d / "map.json").read_text())
    return None


def knob_moves(chain, hers: Dict, theirs: Dict, maps: Path = MAPS, top: int = 4) -> List[Dict]:
    g0 = gap(hers, theirs)
    if not g0:
        return []
    before = _rms(g0)
    found = []
    for fx in chain or []:
        m = _map_for(fx, maps)
        if not m:
            continue
        base = _bands(m.get("base") or {})
        effect = str(fx.get("lv2") or fx.get("plugin"))
        for knob, settings in (m.get("swept") or {}).items():
            best = None
            for st in settings:
                moved = _bands(st)
                g = {k: v + (moved[k] - base[k]) for k, v in g0.items() if k in moved and k in base}
                after = _rms(g)
                if best is None or after < best[0]:
                    best = (after, st, {k: round(moved[k] - base[k], 1) for k in g0 if k in moved and k in base})
            if best and before - best[0] >= MIN_GAIN_DB:
                after, st, shift = best
                big = sorted(((k, v) for k, v in shift.items() if abs(v) >= 1.5), key=lambda kv: -abs(kv[1]))[:3]
                found.append({"effect": effect, "knob": knob, "to": st.get("shown"), "raw": st.get("raw"),
                              "closes_db": round(before - after, 1),
                              "moves": {k: v for k, v in big}})
    return sorted(found, key=lambda x: -x["closes_db"])[:top]


def against(hers: Dict, stem_path, chain=None, maps: Path = MAPS) -> Dict:
    theirs = measure_stem(stem_path)
    g = gap(hers, theirs)
    said = []
    more = [f"{NAMES[k]} (+{v:g} dB)" for k, v in g.items() if v >= SAY_DB]
    less = [f"{NAMES[k]} ({v:g} dB)" for k, v in g.items() if v <= -SAY_DB]
    if more:
        said.append("More than the record's guitars in: " + ", ".join(more) + ".")
    if less:
        said.append("Less than the record's guitars in: " + ", ".join(less) + ".")
    if not said:
        said.append(f"Within {SAY_DB:g} dB of the record's guitars from 200 Hz up.")
    low = gap(hers, theirs, NOTE_BANDS)
    if any(abs(v) >= SAY_DB for v in low.values()):
        said.append("Below 200 Hz it differs too (" + ", ".join(f"{NAMES[k]} {v:+g} dB" for k, v in low.items())
                    + "), but that's mostly which notes are played (tuning, register), so no knob is offered for it.")
    moves = knob_moves(chain, hers, theirs, maps)
    for mv in moves:
        shift = ", ".join(f"{NAMES[k]} {v:+g}" for k, v in mv["moves"].items())
        said.append(f"Try {mv['effect']} {mv['knob']} at {mv['to']}: closes about {mv['closes_db']} dB"
                    + (f" ({shift})" if shift else "") + ".")
    return {"record": theirs, "gap_db": g, "below_200hz_db": low, "gap_rms_db": round(_rms(g), 1),
            "in_words": said, "knobs": moves,
            "caveat": "Bands only: the probe's notes aren't the song's. The stem can hold keys and synths too. "
                      "Knob moves are read off Monochord's maps, one knob at a time from its default patch."}
