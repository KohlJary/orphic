"""Her tone against a record's: the gap is measured where the rig shapes the sound, and knobs
come from a map's sweep."""
import json

import numpy as np
import pytest
import soundfile as sf

from orphic import tone_match as tm

SR = 44100


def stem(tmp_path, freqs, name="gtr.flac"):
    t = np.arange(SR * 3) / SR
    y = sum(a * np.sin(2 * np.pi * f * t) for f, a in freqs)
    sf.write(tmp_path / name, np.stack([y, y * 0.9], axis=1) * 0.3, SR)
    return tmp_path / name


def tone(**bands):
    base = {k: -20.0 for k in tm.BANDS}
    base.update(bands)
    return {f"band_{k}_db": v for k, v in base.items()}


def test_a_stem_is_measured_on_the_probes_bands(tmp_path):
    m = tm.measure_stem(stem(tmp_path, [(1200, 1.0), (3000, 0.1)]))
    assert m["band_mid_db"] > -1 and m["band_presence_db"] < m["band_mid_db"] - 15
    assert 0 < m["width"] < 0.01


def test_a_silent_stem_says_so(tmp_path):
    sf.write(tmp_path / "s.flac", np.zeros((SR, 2)), SR)
    with pytest.raises(ValueError, match="silent"):
        tm.measure_stem(tmp_path / "s.flac")


def test_the_gap_leaves_the_notes_bands_out():
    g = tm.gap(tone(sub=-50, mid=-10), tone(sub=-10, mid=-20))
    assert g["mid"] == 10 and "sub" not in g and "low" not in g
    assert tm.gap(tone(sub=-50), tone(sub=-10), tm.NOTE_BANDS)["sub"] == -40


def themap(tmp_path):
    base = tone()
    swept = {"treble": [dict(tone(fizz=-30, presence=-26), shown="0"), dict(tone(fizz=-10, presence=-14), shown="10")],
             "bass": [dict(tone(mud=-21), shown="0"), dict(tone(mud=-19), shown="10")]}
    d = tmp_path / "maps" / "TestAmp"
    d.mkdir(parents=True)
    (d / "map.json").write_text(json.dumps({"base": base, "swept": swept}))
    return tmp_path / "maps"


def test_a_knob_that_closes_the_gap_is_offered_with_its_setting(tmp_path):
    maps = themap(tmp_path)
    hers, theirs = tone(fizz=-25, presence=-22), tone(fizz=-15, presence=-16)
    moves = tm.knob_moves([{"plugin": "testamp"}], hers, theirs, maps)
    assert moves[0]["knob"] == "treble" and moves[0]["to"] == "10"
    assert moves[0]["moves"] == {"fizz": 10.0, "presence": 6.0}
    assert all(m["knob"] != "bass" for m in moves)            # it barely moves the gap
    assert tm.knob_moves([{"plugin": "unmapped"}], hers, theirs, maps) == []


def test_against_says_the_gap_and_the_knobs(tmp_path):
    maps = themap(tmp_path)
    p = stem(tmp_path, [(60, 1.0), (1200, 0.5), (6000, 0.5)])
    res = tm.against(tone(), p, [{"plugin": "TestAmp"}], maps)
    assert res["gap_db"] and "caveat" in res
    assert any("Below 200 Hz" in s for s in res["in_words"])   # the 60 Hz tone is notes, not rig
