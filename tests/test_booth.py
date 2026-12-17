"""The booth (orphic/booth.py): a brief, its guide, takes scored against what she wrote,
the misses to repaint, and a comp bar by bar. Takes here are sine "singers", so nothing
needs a GPU or a voice model; the guide test runs where a Piper voice is installed."""
import os

import numpy as np
import pytest

from orphic import booth

SR = 22050
BRIEF = {"style": "test", "bpm": 120, "lines": [
    {"delivery": "sung", "words": "la la la la", "notes": [[60, 1], [62, 1], [64, 1], [65, 1]]},
    {"delivery": "sung", "words": "la la la la", "notes": [[67, 1], [65, 1], [64, 1], [62, 1]]},
    {"delivery": "rap", "words": "ta ta", "notes": [[None, 1], [None, 1]], "at": 8},
]}


def _sing(brief, detune=None, silent=None, sr=SR):
    """A take: each written note as a sine at its pitch (a rapped one at 200 Hz), shifted
    `detune` semitones in the bars named, silent in the bars named."""
    detune, silent = detune or {}, silent or set()
    y = np.zeros(int((brief.notes[-1].start + brief.notes[-1].dur + 0.5) * sr))
    for n in brief.notes:
        if n.bar in silent:
            continue
        hz = 200.0 if n.midi is None else 440 * 2 ** ((n.midi + detune.get(n.bar, 0) - 69) / 12)
        a, b = int(n.start * sr), int((n.start + n.dur * 0.95) * sr)
        t = np.arange(b - a) / sr
        y[a:b] += 0.4 * np.sin(2 * np.pi * hz * t)
    return y[None, :]


def test_a_brief_lays_notes_on_bars_and_says_whats_wrong():
    b = booth.load(BRIEF)
    assert len(b.notes) == 10 and [n.bar for n in b.notes] == [0] * 4 + [1] * 4 + [2] * 2
    assert b.notes[8].midi is None and b.notes[8].start == pytest.approx(0.1 + 8 * 0.5)
    with pytest.raises(ValueError, match="syllables"):
        booth.load({"lines": [{"delivery": "sung", "words": "la la", "notes": [[60, 1]]}]})
    with pytest.raises(ValueError, match="delivery"):
        booth.load({"lines": [{"delivery": "whispered", "words": "la", "notes": [[60, 1]]}]})


def test_the_singer_reads_each_lines_delivery():
    assert booth.lyrics(booth.load(BRIEF)).splitlines() == ["[sung] la la la la", "[sung] la la la la",
                                                           "[rapped] ta ta"]


def test_a_take_that_sings_what_she_wrote_hits_every_note():
    b = booth.load(BRIEF)
    r = booth.score(b, _sing(b), SR, isolate=False)
    assert (r["hit"], r["of"]) == (10, 10) and booth.misses(r) == []


def test_a_flat_bar_is_missed_there_and_only_there():
    b = booth.load(BRIEF)
    r = booth.score(b, _sing(b, detune={1: 1.5}), SR, isolate=False)
    assert [x["hit"] for x in r["bars"]] == [4, 0, 2]
    spans = booth.misses(r)
    assert len(spans) == 1
    lo, hi = b.bar_span(1)
    assert spans[0]["start"] <= lo + 0.1 and spans[0]["end"] >= hi - 0.3


def test_a_silent_rap_is_missed():
    b = booth.load(BRIEF)
    r = booth.score(b, _sing(b, silent={2}), SR, isolate=False)
    assert r["bars"][2]["hit"] == 0 and r["hit"] == 8


def test_a_late_take_is_aligned_and_says_by_how_much():
    b = booth.load(BRIEF)
    late = np.concatenate([np.zeros((1, int(0.3 * SR))), _sing(b)], axis=1)
    assert booth.score(b, late, SR, isolate=False, align=0)["hit"] < 10
    r = booth.score(b, late, SR, isolate=False)
    assert r["hit"] == 10 and r["offset"] == pytest.approx(0.3, abs=0.08)


def test_comp_takes_each_bar_from_the_take_that_sang_it():
    b = booth.load(BRIEF)
    a, c = _sing(b, detune={1: 2}), _sing(b, detune={0: 2, 2: 0})
    ra, rc = (booth.score(b, t, SR, isolate=False) for t in (a, c))
    assert ra["hit"] < 10 and rc["hit"] < 10
    picks = booth.best_bars([ra, rc])
    assert picks[0] == 0 and picks[1] == 1
    out = booth.comp(b, [a, c], SR, picks)
    assert booth.score(b, out, SR, isolate=False)["hit"] == 10


@pytest.mark.skipif(not os.path.exists(os.environ.get("ORPHIC_GUIDE_VOICE", "/nonexistent")),
                    reason="set ORPHIC_GUIDE_VOICE to a Piper voice (.onnx) to sing a guide")
def test_the_guide_sings_her_melody_exactly():
    b = booth.load({"bpm": 90, "lines": [{"delivery": "sung", "words": "we were never meant to stay",
                                          "notes": [[62, 1], [64, 1], [65, 1], [67, 1], [65, 1], [64, 1], [62, 2]]}]})
    y, sr = booth.guide(b, os.environ["ORPHIC_GUIDE_VOICE"])
    r = booth.score(b, y[None, :], sr, isolate=False)
    assert r["hit"] == r["of"] == 7
