"""LV2 pedals and amps (Guitarix's), run through lv2apply: mapped by Monochord and
played in a chain. Skips without lilv's tools or the Guitarix plugins."""
import shutil
import subprocess

import numpy as np
import pytest

from orphic import tone as T
from orphic.monochord import LV2Effect, _lv2_uri, map_effect
from orphic.song import SongError, apply_fx, check_chain

HAVE = bool(shutil.which("lv2apply") and shutil.which("lv2ls")) and \
    "gx_bossds1" in (subprocess.run(["lv2ls"], capture_output=True, text=True).stdout if shutil.which("lv2ls") else "")
pytestmark = pytest.mark.skipif(not HAVE, reason="needs lv2apply and Guitarix's LV2 plugins")


def test_finds_a_plugin_by_short_name_and_reads_its_knobs():
    fx = LV2Effect(_lv2_uri("lv2:gx_bossds1"))
    assert set(fx.knobs) == {"LEVEL", "TONE", "DRIVE"}, "the enable port isn't a knob"
    assert fx.knobs["LEVEL"][:2] == (-20.0, 12.0)
    with pytest.raises(ValueError):
        _lv2_uri("lv2:gx_")          # matches many
    assert _lv2_uri("swankyamp") is None


def test_drive_changes_the_sound_and_bad_knobs_say_so():
    dry = T.render_probe({"synth": "kars"}, [])
    lo = apply_fx(dry, [{"lv2": "gx_bossds1", "params": {"DRIVE": 0.0}}])
    hi = apply_fx(dry, [{"lv2": "gx_bossds1", "params": {"DRIVE": 1.0}}])
    assert lo.shape[0] == 2 and not np.allclose(lo, hi)
    with pytest.raises(SongError, match="no knob"):
        apply_fx(dry, [{"lv2": "gx_bossds1", "params": {"GAIN": 1}}])
    with pytest.raises(SongError, match="no GAIN"):
        check_chain([{"lv2": "gx_bossds1", "params": {"GAIN": 1}}])
    check_chain([{"lv2": "gx_bossds1", "params": {"DRIVE": 0.5}}])


def test_monochord_maps_an_lv2_pedal(tmp_path):
    r = map_effect("lv2:gx_bossds1", {"synth": "kars"}, tmp_path / "ds1", steps=3, log=lambda *_: None)
    assert r["effect"] == "gx_bossds1" and r["lv2"].startswith("http") and r["knobs"] == 3
    assert "DRIVE" in r["swept"] and (tmp_path / "ds1" / "map.md").exists()
    if "LEVEL" in r["swept"]:
        assert r["swept"]["LEVEL"][0]["shown"] == "-20", "knobs are shown in the plugin's own units"


def test_a_mono_vst3_plays_in_a_stereo_chain():
    from pathlib import Path
    from orphic.song import PLUGIN_DIRS
    if not any((Path(d) / "ZamTube.vst3").exists() for d in PLUGIN_DIRS):
        pytest.skip("needs ZamTube")
    dry = T.render_probe({"synth": "kars"}, [])
    out = apply_fx(dry, [{"plugin": "zamtube"}])
    assert out.shape[0] == 2 and np.allclose(out[0], out[1])
