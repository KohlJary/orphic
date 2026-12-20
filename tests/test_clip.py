"""Editing a clip a few bars at a time: only those bars change."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from orphic import clip as C


def notes(text):
    return C.from_notation(text)


def test_the_range_is_rewritten_and_the_rest_is_untouched():
    old = notes("C4/4 | D4/4 | E4/4 | F4/4")
    got = C.replace_bars(old, notes("G4/2 A4/2"), 2, 2)
    assert [(n.start, n.midi) for n in got] == [(0, 60), (4, 67), (6, 69), (8, 64), (12, 65)]


def test_a_note_ringing_into_the_range_is_cut_where_it_starts():
    old = notes("C4/4 | D4/4 | E4/4 | F4/4")
    old[0] = C.Note(0, 6, 60)                        # C4 rings two beats into bar 2
    got = C.replace_bars(old, notes("G4/4"), 2, 2)
    assert got[0].midi == 60 and got[0].length == 4


def test_a_longer_part_than_the_range_is_refused_and_bars_past_the_end_extend():
    old = notes("C4/4 | D4/4")
    with pytest.raises(C.ClipError, match="hold 1"):
        C.replace_bars(old, notes("G4/4 | A4/4"), 2, 2)
    assert C.bars_of(C.replace_bars(old, notes("G4/4"), 3, 3)) == 3
    with pytest.raises(C.ClipError, match="start at bar 3"):
        C.replace_bars(old, notes("G4/4"), 5, 5)


def test_an_empty_part_clears_the_bars():
    got = C.replace_bars(notes("C4/4 | D4/4 | E4/4"), [], 2, 2)
    assert [n.midi for n in got] == [60, 64]


def test_bar_ranges():
    assert C.bar_range("3") == (3, 3) and C.bar_range(" 2-4 ") == (2, 4)
    for bad in ("0", "4-2", "x", ""):
        with pytest.raises(C.ClipError):
            C.bar_range(bad)


def test_cli_edits_a_bar_and_shows_it(tmp_path):
    orphic = Path(sys.executable).parent / "orphic"

    def run(*args):
        r = subprocess.run([str(orphic), "clip", *args, "--dir", str(tmp_path)], capture_output=True, text=True)
        return r.returncode, json.loads(r.stdout)

    rc, out = run("write", "x", "--bars", "2", "--riff", "G4/4")
    assert rc == 2 and "write it whole first" in out["error"]
    run("write", "x", "--riff", "C4/4 | D4/4 | E4/4")
    rc, out = run("write", "x", "--bars", "2", "--notes", json.dumps([{"bar": 1, "beat": 1, "pitch": "G4", "len": 4}]))
    assert rc == 0 and out["edited"] == "bars 2" and out["roll"].startswith("bar 2") and "G4" in out["roll"]
    assert out["as_notation"] == "C4/4 | G4/4 | E4/4"
    rc, out = run("write", "x", "--bars", "2-1", "--riff", "G4/4")
    assert rc == 2 and "runs forward" in out["error"]
