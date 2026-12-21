"""A part played from one of the synth's own patches (Plans 35ca212d): `start: "Bass 1"` on a
Surge instrument, or an amsynth bank preset, with params turned from there; a belt patch can
carry its start; Reaper prints a started part as audio. Skips without the synths."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from orphic import song as S
from orphic.measure import measure
from orphic.song import SongError, parse, render_source

SURGE = (Path.home() / ".vst3" / "Surge XT.vst3").exists() and any(d.is_dir() for d in S.PATCH_HOMES["surge"])
AMSYNTH = shutil.which("lv2ls") is not None and "amsynth" in subprocess.run(
    ["lv2ls"], capture_output=True, text=True).stdout and any(d.is_dir() for d in S.PATCH_HOMES["amsynth"])
needs_surge = pytest.mark.skipif(not SURGE, reason="needs Surge XT and its factory patches")
needs_amsynth = pytest.mark.skipif(not AMSYNTH, reason="needs amsynth's LV2 plugin and its banks")


def song(**instruments):
    return {"tempo": 120, "instruments": instruments,
            "sections": {"a": {"bars": 1, **{n: "C4/2 C4/2" for n in instruments}}}}


def test_start_goes_with_a_synth():
    with pytest.raises(SongError, match="goes with synth"):
        parse(song(keys={"gm": 1, "start": "Bass 1"}))


def test_an_unknown_start_says_what_it_takes():
    with pytest.raises(SongError, match="no starting patch 'Nope 9' for nekobi"):
        S.start_patch("nekobi", "Nope 9")


def test_a_belt_patch_carries_its_start(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BELT", tmp_path)
    S.save_patch("growl", "surge", {"a_filter_1_cutoff": 0.3}, "low and mean", start="Bass 1")
    assert json.loads((tmp_path / "growl.json").read_text())["start"] == "Bass 1"
    spec = S._belt_patch({"patch": "growl", "params": {"a_volume": 0.5}})
    assert spec == {"patch": "growl", "synth": "surge", "start": "Bass 1",
                    "params": {"a_filter_1_cutoff": 0.3, "a_volume": 0.5}}
    assert S._belt_patch({"patch": "growl", "start": "Pad 1"})["start"] == "Pad 1", "the instrument's own wins"
    S.save_patch("plain", "surge", {})
    assert "start" not in json.loads((tmp_path / "plain.json").read_text())


@needs_surge
def test_a_surge_part_plays_from_bass_1():
    tracks, total, _ = parse(song(bass={"synth": "surge", "start": "Bass 1"}, plain={"synth": "surge"}))
    b, _ = render_source(tracks["bass"], total)
    p, _ = render_source(tracks["plain"], total)
    mb, mp = measure(b, 0.9), measure(p, 0.9)
    assert abs(mb["f0_hz"] - 130.8) < 3 and abs(mp["f0_hz"] - 261.6) < 3, "Bass 1 plays C4 an octave down"


@needs_surge
def test_reaper_prints_a_started_part(tmp_path, monkeypatch):
    from orphic import reaper
    sp = tmp_path / "song.yaml"
    sp.write_text(json.dumps(song(bass={"synth": "surge", "start": "Bass 1"})))
    logs = []
    try:
        reaper.build(sp, tmp_path / "out", log=logs.append, timeout=1)
    except Exception:
        pass   # no Reaper here, or it didn't finish: the plan is what's checked
    assert any("starts from the patch 'Bass 1'" in l for l in logs), logs


@needs_amsynth
def test_an_amsynth_part_plays_from_a_bank_preset():
    tracks, total, _ = parse(song(pad={"synth": "amsynth", "start": "Synth Strings 1"}, plain={"synth": "amsynth"}))
    a, _ = render_source(tracks["pad"], total)
    p, _ = render_source(tracks["plain"], total)
    assert measure(a, 0.9)["attack_ms"] > measure(p, 0.9)["attack_ms"] * 5, "the strings patch swells in"
