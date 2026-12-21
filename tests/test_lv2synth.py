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


# Starting patches (Plans 35ca212d): a Helm .helm file or one preset of an amsynth bank.

BANK = """amSynth
<preset> <name> Soft Pad
<parameter> amp_attack 0.9
<parameter> filter_cutoff 0.2
<preset> <name> Bright
<parameter> amp_attack 0
"""


def test_read_patch_reads_a_bank_preset_and_a_helm_file(tmp_path):
    from orphic.lv2synth import read_patch
    bank = tmp_path / "b.bank"
    bank.write_text(BANK)
    assert read_patch(str(bank), "soft pad") == ("soft pad", {"amp_attack": 0.9, "filter_cutoff": 0.2})
    with pytest.raises(ValueError, match="holds 2 presets; name one"):
        read_patch(str(bank))
    with pytest.raises(ValueError, match="no preset"):
        read_patch(str(bank), "Nope")
    helm = tmp_path / "x.helm"
    helm.write_text('{"patch_name": "fluffy", "settings": {"amp_attack": 1.0, "osc_1_waveform": 2, "modulations": []}}')
    assert read_patch(str(helm)) == ("fluffy", {"amp_attack": 1.0, "osc_1_waveform": 2.0})


def test_a_patch_is_where_every_render_starts(tmp_path):
    from orphic.lv2synth import open_synth
    bank = tmp_path / "b.bank"
    bank.write_text(BANK)
    plain = open_synth("lv2:amsynth")
    soft = open_synth("lv2:amsynth", str(bank), "Soft Pad")
    assert soft.patch_name == "Soft Pad" and soft.from_patch == {"amp_attack", "filter_cutoff"}
    a, b = measure(plain.render(HELD), HELD.hold), measure(soft.render(HELD), HELD.hold)
    assert b["attack_ms"] > a["attack_ms"] * 10 and b["brightness_hz"] < a["brightness_hz"]
    turned = measure(soft.render(HELD, {"amp_attack": 0.0}), HELD.hold)
    assert turned["attack_ms"] < b["attack_ms"] / 5 and turned["brightness_hz"] < a["brightness_hz"], \
        "a knob turned from the patch keeps the rest of the patch"
    with pytest.raises(ValueError, match="not VST3"):
        open_synth("/nope/Surge XT.vst3", str(bank), "Soft Pad")
