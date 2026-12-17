"""The booth: the producer directs a session singer (ACE-Step) note by note.

She writes a brief: the style (the singer's prompt), the lyrics line by line with how each
is delivered (sung, rap, screamed), and the melody as notes, one per syllable. From it:

- guide:  her melody sung exactly by a plain voice (sing.py: Piper through WORLD), so the
          singer has something to cover.
- lyrics: the lyrics as the singer reads them, each line marked with its delivery.
- score:  how a take sings what she wrote. The lead is pulled out of the mix (Acousmatic's
          stems, when it's installed), each written note's pitch is read with pYIN, and a
          note is hit when its median pitch is within half a semitone of hers, or for a
          rapped syllable when there's voice there at all. Per note and per bar.
- misses: the spans of missed notes, merged, for the singer to repaint.
- comp:   one take built bar by bar from the takes she picks, with short crossfades.

Calling the singer (ACE-Step cover and repaint) isn't here: Orphic has no hold on the GPU.
Her vessel does that (studio.py booth), and calls these through `orphic booth ...`.

A brief (YAML or JSON):

    style: "nu-metal, a raw male voice, close-miked"
    bpm: 96
    lines:
      - delivery: sung
        words: "we were never meant to stay"
        notes: [[62, 1], [64, 1], [65, 1], [67, 1], [65, 1], [64, 1], [62, 2]]   # [midi, beats]
      - delivery: rap
        words: "count the doors and walk away"
        notes: [[null, 0.5], [null, 0.5], ...]        # a rapped syllable has no pitch
        at: 16                                       # start beat (else right after the last)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DELIVERIES = ("sung", "rap", "screamed")
LEAD_IN = 0.1      # seconds of air before the first note (as voice.line)
HIT_CENTS = 50.0   # within half a semitone
MIN_VOICED = 0.3   # a note needs voice in at least this share of its frames to count
SR = 22050
HOP = 256


@dataclass
class BNote:
    midi: Optional[float]
    start: float     # seconds
    dur: float       # seconds
    line: int
    syllable: int
    bar: int


@dataclass
class Brief:
    style: str
    bpm: float
    beats_per_bar: int
    lines: List[Dict[str, Any]]
    notes: List[BNote] = field(default_factory=list)

    @property
    def spb(self) -> float:
        return 60.0 / self.bpm

    def bar_of(self, t: float) -> int:
        return int(max(0.0, t - LEAD_IN) / (self.spb * self.beats_per_bar) + 1e-6)

    def bar_span(self, bar: int):
        start = LEAD_IN + bar * self.spb * self.beats_per_bar
        return start, start + self.spb * self.beats_per_bar


def load(source: Any) -> Brief:
    """A brief from a dict, or a YAML/JSON file. Says what's wrong rather than guessing."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text()
        if str(source).endswith(".json"):
            raw = json.loads(text)
        else:
            import yaml
            raw = yaml.safe_load(text)
    else:
        raw = source
    if not isinstance(raw, dict) or not isinstance(raw.get("lines"), list) or not raw["lines"]:
        raise ValueError("a brief needs lines: each with delivery, words and notes")
    bpm = float(raw.get("bpm") or 100)
    brief = Brief(style=str(raw.get("style") or ""), bpm=bpm, beats_per_bar=int(raw.get("beats_per_bar") or 4),
                  lines=raw["lines"])
    from .voice import syllables
    beat = 0.0
    for i, ln in enumerate(raw["lines"], 1):
        d = str(ln.get("delivery") or "sung").lower()
        if d not in DELIVERIES:
            raise ValueError(f"line {i}: delivery is one of {', '.join(DELIVERIES)} (got {d!r})")
        words = str(ln.get("words") or "").strip()
        notes = ln.get("notes") or []
        n_syl = sum(max(1, len(syllables(w))) for w in words.replace(",", " ").replace("?", " ").split())
        if len(notes) != n_syl:
            raise ValueError(f"line {i}: {n_syl} syllables in {words!r} but {len(notes)} notes")
        if ln.get("at") is not None:
            beat = float(ln["at"])
        for j, nt in enumerate(notes):
            midi, beats = (nt[0], nt[1]) if isinstance(nt, (list, tuple)) else (nt.get("midi"), nt.get("beats", 1))
            if d == "rap":
                midi = None
            start = LEAD_IN + beat * brief.spb
            brief.notes.append(BNote(None if midi is None else float(midi), start, float(beats) * brief.spb,
                                     i, j, brief.bar_of(start)))
            beat += float(beats)
        ln["delivery"], ln["words"] = d, words
    return brief


def lyrics(brief: Brief) -> str:
    """The lyrics as the singer reads them: each line marked with how it's delivered."""
    tag = {"sung": "[sung]", "rap": "[rapped]", "screamed": "[screamed]"}
    return "\n".join(f"{tag[ln['delivery']]} {ln['words']}" for ln in brief.lines)


def guide(brief: Brief, model: str):
    """Her melody sung exactly by a plain voice: (audio, sr)."""
    from .sing import sing
    from .voice import Note
    words = " ".join(ln["words"] for ln in brief.lines)
    notes = [Note(-1 if n.midi is None else n.midi, n.start, n.dur) for n in brief.notes]
    return sing(words, notes, model)


def _lead(y: np.ndarray, sr: int) -> np.ndarray:
    """The lead from a mix (Acousmatic's stems when it's here); mono at SR."""
    import librosa
    mono = y if y.ndim == 1 else (y[0] if y.shape[0] == 1 else None)
    stereo = np.vstack([mono, mono]) if mono is not None else y[:2]
    try:
        from acousmatic.stems import separate
        from acousmatic.audio import SR_HI
        hi = librosa.resample(stereo, orig_sr=sr, target_sr=SR_HI) if sr != SR_HI else stereo
        return separate(hi).lead.astype(np.float64)
    except ImportError:
        return librosa.resample(stereo.mean(axis=0), orig_sr=sr, target_sr=SR)


def read_audio(path: str):
    import soundfile as sf
    y, sr = sf.read(path, always_2d=True)
    return y.T.astype(np.float64), sr


def _pitch(y: np.ndarray, sr: int, isolate: bool):
    import librosa
    if isolate:
        lead = _lead(y, sr)
    else:
        mono = y if y.ndim == 1 else y.mean(axis=0)
        lead = librosa.resample(mono, orig_sr=sr, target_sr=SR) if sr != SR else mono
    f0, voiced, _ = librosa.pyin(lead, fmin=65.0, fmax=1100.0, sr=SR, hop_length=HOP)
    return f0, voiced, librosa.times_like(f0, sr=SR, hop_length=HOP)


def _judge(brief: Brief, f0, voiced, times, offset: float) -> Dict[str, Any]:
    import librosa
    per_note = []
    fit = 0.0
    for n in brief.notes:
        a, b = n.start + offset + n.dur * 0.15, n.start + offset + n.dur * 0.85
        sel = (times >= a) & (times <= b)
        frames = int(sel.sum())
        v = voiced[sel] if frames else np.array([], dtype=bool)
        share = float(v.mean()) if frames else 0.0
        heard = float(np.median(librosa.hz_to_midi(f0[sel][v]))) if frames and v.any() else None
        if n.midi is None:
            close = share
        else:   # the share of the note's frames sung within half a semitone of it
            m = librosa.hz_to_midi(np.where(v, f0[sel], np.nan)) if frames else np.array([])
            close = float(np.nanmean(np.abs(m - n.midi) * 100 <= HIT_CENTS)) if frames and v.any() else 0.0
            close = close * share
        fit += close
        if n.midi is None:
            hit, cents = share >= MIN_VOICED, None
        else:
            cents = None if heard is None else round((heard - n.midi) * 100, 1)
            hit = share >= MIN_VOICED and cents is not None and abs(cents) <= HIT_CENTS
        per_note.append({"line": n.line, "syllable": n.syllable, "bar": n.bar, "start": round(n.start + offset, 3),
                         "dur": round(n.dur, 3), "wrote": n.midi, "heard": None if heard is None else round(heard, 2),
                         "cents": cents, "voiced": round(share, 2), "hit": bool(hit)})
    bars: Dict[int, Dict[str, int]] = {}
    for p in per_note:
        bb = bars.setdefault(p["bar"], {"bar": p["bar"], "hit": 0, "of": 0})
        bb["of"] += 1
        bb["hit"] += int(p["hit"])
    return {"hit": sum(p["hit"] for p in per_note), "of": len(per_note), "offset": round(offset, 3),
            "fit": round(fit / max(1, len(per_note)), 3),
            "bars": [bars[k] for k in sorted(bars)], "notes": per_note}


def score(brief: Brief, y: np.ndarray, sr: int, isolate: bool = True, offset: float = 0.0,
          align: float = 0.4, step: float = 0.02) -> Dict[str, Any]:
    """How a take sings what she wrote: per note, per bar, and the count hit exactly.
    A singer's take may sit a little early or late: within `align` seconds of `offset`,
    the offset that hits the most notes is used (on a tie, the one whose frames sit closest
    to her notes; then the smallest shift), and said. `fit` is that closeness, 0 to 1."""
    f0, voiced, times = _pitch(y, sr, isolate)
    shifts = sorted(np.arange(-align, align + 1e-9, step), key=abs) if align > 0 else [0.0]
    # The offset is found from the pitched notes alone when there are any: a rapped syllable
    # counts wherever there's voice, so letting it steer would let a shift buy hits.
    pitched = [i for i, n in enumerate(brief.notes) if n.midi is not None] or list(range(len(brief.notes)))
    best, key = None, None
    for d in shifts:
        r = _judge(brief, f0, voiced, times, offset + float(d))
        k = (sum(r["notes"][i]["hit"] for i in pitched), r["fit"])
        if key is None or k > key:
            best, key = r, k
    return best


def misses(result: Dict[str, Any], pad: float = 0.15, join: float = 0.4) -> List[Dict[str, float]]:
    """The spans of missed notes (padded, near ones merged): what to repaint."""
    spans: List[List[float]] = []
    for p in result["notes"]:
        if p["hit"]:
            continue
        a, b = max(0.0, p["start"] - pad), p["start"] + p["dur"] + pad
        if spans and a - spans[-1][1] <= join:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return [{"start": round(a, 3), "end": round(b, 3)} for a, b in spans]


def comp(brief: Brief, takes: Sequence[np.ndarray], sr: int, picks: Dict[int, int],
         default: int = 0, fade: float = 0.02) -> np.ndarray:
    """One take from many, bar by bar: `picks` maps a bar to the take it comes from
    (others from `default`). Takes are (channels, samples) at one rate; short crossfades."""
    if not takes:
        raise ValueError("comp needs takes")
    chans = max(t.shape[0] for t in takes)
    length = min(t.shape[1] for t in takes)
    def src(i):
        t = takes[i]
        return np.vstack([t] * chans)[:chans, :length] if t.shape[0] != chans else t[:, :length]
    out = src(default).copy()
    nf = max(1, int(fade * sr))
    ramp = np.linspace(0.0, 1.0, nf)
    for bar, i in sorted(picks.items()):
        if i == default or not 0 <= i < len(takes):
            continue
        a, b = (int(x * sr) for x in brief.bar_span(bar))
        a, b = max(0, a), min(length, b)
        if b <= a:
            continue
        seg = src(i)
        out[:, a:b] = seg[:, a:b]
        for edge, up in ((a, True), (b, False)):   # crossfade across each seam
            lo, hi = max(0, edge - nf // 2), min(length, edge - nf // 2 + nf)
            if hi <= lo:
                continue
            r = ramp[: hi - lo] if up else ramp[: hi - lo][::-1]
            out[:, lo:hi] = src(default)[:, lo:hi] * (1 - r) + seg[:, lo:hi] * r
    return out


def best_bars(results: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    """For each bar, the take that hit most of it (the earliest on a tie)."""
    picks: Dict[int, int] = {}
    best: Dict[int, int] = {}
    for i, r in enumerate(results):
        for b in r["bars"]:
            if b["hit"] > best.get(b["bar"], -1):
                best[b["bar"]], picks[b["bar"]] = b["hit"], i
    return picks
