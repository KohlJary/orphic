"""Engraving a clip she wrote (orphic clip engrave). Needs LilyPond; skips without it."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from orphic import clip as C
from orphic.engrave import MAX_BARS, engrave

pytestmark = pytest.mark.skipif(not (shutil.which("lilypond") and shutil.which("musicxml2ly")),
                                reason="needs LilyPond")


def test_a_riff_engraves_to_one_cropped_png(tmp_path):
    notes = C.from_notation("[E2 B2 E3]/0.5 E2/0.25 G2/0.25 A2/1 B2/2 | C3/1 [C3 E3 G3]/1 r/1 D3/1")
    rep = engrave(notes, 4, tmp_path, "riff")
    assert rep["pages"] == ["riff.png"] and rep["bars"] == [1, 2] and rep["of"] == 2
    assert (tmp_path / "riff.png").stat().st_size > 1000
    assert "caveats" not in rep


def test_overlaps_and_ranges(tmp_path):
    notes = [C.Note(0, 3, 40), C.Note(1, 2, 47), C.Note(4, 4, 52), C.Note(8, 1, 55)]  # bars 1-3, overlapping
    rep = engrave(notes, 4, tmp_path, "pad", first=2, last=3)
    assert rep["bars"] == [2, 3] and rep["notes_on_page"] == 2
    with pytest.raises(C.ClipError):
        engrave(notes, 4, tmp_path, "pad", first=4)
    with pytest.raises(C.ClipError):
        engrave([C.Note(0, 1, 40), C.Note(4 * (MAX_BARS + 1), 1, 40)], 4, tmp_path, "long")


def test_a_drum_clip_and_palm_mutes_say_what_the_page_leaves_out(tmp_path):
    drums = C.from_grid({"kick": "x...x...x...x...", "snare": "....x.......x..."})
    assert "drum staff" in engrave(drums, 4, tmp_path, "beat")["caveats"][0]
    pm = C.from_notation("E2/0.25pm E2/0.25pm E2/0.5 G2/1 A2/2")
    assert any("palm" in c for c in engrave(pm, 4, tmp_path, "chug")["caveats"])


def test_cli(tmp_path):
    orphic = Path(sys.executable).parent / "orphic"
    subprocess.run([str(orphic), "clip", "write", "x", "--dir", str(tmp_path), "--riff", "C4/1 D4/1 E4/2"],
                   check=True, capture_output=True)
    r = subprocess.run([str(orphic), "clip", "engrave", "x", "--dir", str(tmp_path)], capture_output=True, text=True)
    out = json.loads(r.stdout)
    assert out["pages"] == ["x.png"] and Path(out["dir"], "x.png").exists()
    r = subprocess.run([str(orphic), "clip", "engrave", "nope", "--dir", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 2 and "no clip" in json.loads(r.stdout)["error"]
