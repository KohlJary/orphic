"""LV2 instruments through Orphic's own host (Plans 35ca212d): amsynth plays the probe's
notes from MIDI, its knobs are set like a VST3's, and Monochord maps it. Skips without
lilv's tools, a C compiler and amsynth's LV2 plugin."""
import shutil
import subprocess

import numpy as np
import pytest

from orphic.host import HELD, LOW
from orphic.measure import measure

HAVE = bool(shutil.which("lv2ls") and shutil.which("lv2info") and (shutil.which("cc") or shutil.which("gcc"))) and \
    "amsynth" in (subprocess.run(["lv2ls"], capture_output=True, text=True).stdout if shutil.which("lv2ls") else "")
pytestmark = pytest.mark.skipif(not HAVE, reason="needs lilv's tools, a C compiler and amsynth's LV2 plugin")


def test_amsynth_plays_the_probe_from_midi():
    from orphic.lv2synth import open_synth
    s = open_synth("lv2:amsynth")
    a = s.render(HELD)
    assert a.shape == (2, int(round(HELD.duration * 44100)))
    m = measure(a, HELD.hold)
    assert abs(m["f0_hz"] - 261.6) < 3 and m["level_db"] > -40
    low = s.render(LOW)
    assert low.shape[1] < a.shape[1] and measure(low, LOW.hold)["level_db"] > -40, "a short low note plays too"
    assert float(np.abs(a[:, -2000:]).max()) < float(np.abs(a).max()) / 4, "the note was let go"


def test_knobs_move_the_sound_and_come_back():
    from orphic.lv2synth import open_synth
    s = open_synth("lv2:amsynth")
    base = measure(s.render(HELD), HELD.hold)
    dark = measure(s.render(HELD, {"filter_cutoff": 0.1}), HELD.hold)
    assert dark["brightness_hz"] < base["brightness_hz"] / 2
    again = measure(s.render(HELD), HELD.hold)
    assert abs(again["brightness_hz"] - base["brightness_hz"]) < 50, "each render starts from the defaults"
    assert s.params["osc1_waveform"].string_value == "triangle / saw"   # a switch shows its label
    s.params["osc1_waveform"].raw_value = 0.0
    assert s.params["osc1_waveform"].string_value == "sine"
    with pytest.raises(ValueError, match="no knob"):
        s.render(HELD, {"nope": 1.0})


def test_an_effect_is_not_an_instrument():
    from orphic.lv2synth import LV2Synth
    from orphic.monochord import _lv2_uri
    if "gx_bossds1" not in subprocess.run(["lv2ls"], capture_output=True, text=True).stdout:
        pytest.skip("needs Guitarix's LV2 plugins")
    with pytest.raises(ValueError, match="isn't an instrument"):
        LV2Synth(_lv2_uri("lv2:gx_bossds1"))


def test_monochord_maps_an_lv2_synth(tmp_path):
    from orphic.monochord import map_synth
    r = map_synth("lv2:amsynth", tmp_path / "amsynth", steps=3, top=4, log=lambda *_: None)
    assert r["synth"] == "amsynth" and r["changes_sound"] >= 4 and len(r["swept"]) == 4
    assert "filter_cutoff" in r["swept"] or "osc1_waveform" in r["swept"]
    assert (tmp_path / "amsynth" / "map.md").read_text().startswith("# amsynth: how it works")
