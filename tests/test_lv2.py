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


# Orphic's own host (lv2host.c), for plugins lv2apply can't run

HAVE_AMP = HAVE and "gx_amp#GUITARIX" in subprocess.run(["lv2ls"], capture_output=True, text=True).stdout
needs_amp = pytest.mark.skipif(not HAVE_AMP, reason="needs Guitarix's gx_amp")


@needs_amp
def test_gx_amp_runs_on_orphics_own_host_and_its_knobs_move_the_sound():
    fx = LV2Effect(_lv2_uri("lv2:gx_amp"))
    assert fx.own_host, "an Atom port and a worker: lv2apply can't run it"
    assert {"PreGain", "Drive", "model", "t_model", "c_model"} <= set(fx.knobs)
    assert "BYPASS" not in fx.knobs, "the enable port isn't a knob"
    dry = T.render_probe({"synth": "kars"}, [])
    clean = apply_fx(dry, [{"lv2": "gx_amp", "params": {"PreGain": -20, "Drive": 0.01}}])
    hot = apply_fx(dry, [{"lv2": "gx_amp", "params": {"PreGain": 20, "Drive": 1.0}}])
    other = apply_fx(dry, [{"lv2": "gx_amp", "params": {"PreGain": -20, "Drive": 0.01, "t_model": 20}}])
    assert clean.shape == hot.shape and clean.shape[0] == 2 and clean.shape[1] == dry.shape[1]
    assert np.isfinite(hot).all() and np.abs(hot).max() > 0
    assert not np.allclose(clean, hot) and not np.allclose(clean, other)


def test_orphics_host_matches_lv2apply_on_a_plugin_both_can_run():
    fx = LV2Effect(_lv2_uri("lv2:gx_bossds1"))
    assert not fx.own_host, "plugins lv2apply runs stay on lv2apply"
    dry = T.render_probe({"synth": "kars"}, [])[:1]
    a = fx.run(dry, {"DRIVE": 0.7})
    from orphic.monochord import lv2host
    r = subprocess.run([str(lv2host())], capture_output=True, text=True)
    assert r.returncode != 0 and "usage" in r.stderr
    fx.own_host = True
    b = fx.run(dry, {"DRIVE": 0.7})
    assert a.shape == b.shape
    # Same plugin, same input. Guitarix fades in from bypass when it starts, so lv2apply's
    # first ~0.3 s is partly dry; the host's second of silence first lets the fade finish.
    # Past it they agree to within 1% of peak (slow internal state settles differently).
    assert np.abs(a[:, 22050:] - b[:, 22050:]).max() < 0.01 * np.abs(a).max()
    assert np.abs(a[:, :2205] - b[:, :2205]).max() > 0.1, "the host's preroll skips the fade-in"
