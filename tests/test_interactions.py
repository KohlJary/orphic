"""Monochord's interactions pass (Plans 35ca212d): a knob that does nothing from the default
patch, found again with its section's switch on. A fake synth: a sine whose level follows
chorus_mix only while chorus_switch is on; delay_switch wakes nothing."""
import json

import numpy as np

from orphic import monochord as M
from orphic.host import SR


class Param:
    def __init__(self, name, value):
        self.name, self.raw_value = name, value

    @property
    def string_value(self):
        if self.name.endswith("switch"):
            return "On" if self.raw_value >= 0.5 else "Off"
        return f"{self.raw_value:.2f}"


class FakeSynth:
    def __init__(self):
        self.defaults = {"chorus_switch": 0.0, "chorus_mix": 0.5, "delay_switch": 0.0, "delay_mix": 0.5,
                         "oscillator_1_destination": 0.0, "volume": 0.7}
        self.params = {k: Param(k, v) for k, v in self.defaults.items()}
        self._dirty = set()
        self.renders = 0

    def restore(self):
        for k in list(self._dirty):
            self.params[k].raw_value = self.defaults[k]
        self._dirty.clear()

    def render(self, probe, settings=None):
        self.restore()
        for k, v in (settings or {}).items():
            self.params[k].raw_value = float(v)
            self._dirty.add(k)
        self.renders += 1
        v = {k: p.raw_value for k, p in self.params.items()}
        amp = 0.6 * v["volume"]
        if v["chorus_switch"] >= 0.5:
            amp *= 0.05 + 0.95 * v["chorus_mix"]
        n = int(SR * (probe.hold + probe.tail))
        t = np.arange(n) / SR
        env = np.where(t < probe.hold, 1.0, np.exp(-(t - probe.hold) * 12))
        y = amp * env * np.sin(2 * np.pi * 261.6 * t)
        return np.stack([y, y])


MAPPED = {"swept": {"volume": {}}, "still_from_default": ["chorus_switch", "chorus_mix", "delay_switch", "delay_mix",
                                                          "oscillator_1_destination"]}


def test_a_knob_that_only_works_with_its_switch_on_is_found_and_swept():
    s = FakeSynth()
    ix = M.interactions(s, MAPPED, steps=3, log=lambda *_: None)
    assert [(f["knob"], f["with"], f["at"]) for f in ix["found"]] == [("chorus_mix", "chorus_switch", "On")]
    f = ix["found"][0]
    assert "level_db" in f["effects"] and len(f["held"]) == 3
    assert f["held"][0]["level_db"] < f["held"][-1]["level_db"] - 10      # swept under the switch, not from default
    assert {c["switch"]: c["woke"] for c in ix["switches"]} == {"chorus_switch": 1, "delay_switch": 0}
    assert ix["cut_short_at"] is None and ix["renders"] == s.renders
    assert all(abs(p.raw_value - s.defaults[k]) < 1e-9 for k, p in s.params.items())   # back to the default patch


def test_the_budget_stops_the_pass_and_says_where():
    s = FakeSynth()
    ix = M.interactions(s, MAPPED, steps=3, budget=2, log=lambda *_: None)
    assert ix["cut_short_at"] == "chorus_switch" and ix["found"] == [] and s.renders == 0


def test_the_pass_lands_in_the_map(tmp_path, monkeypatch):
    out = tmp_path / "fake"
    out.mkdir()
    base = {"synth": "fake", "parameters": 6, "screened": 6, "changes_sound": 1, "seconds": 1.0,
            "base": {}, "swept": {}, "still_from_default": MAPPED["still_from_default"]}
    (out / "map.json").write_text(json.dumps(base))
    import orphic.lv2synth as LS
    monkeypatch.setattr(LS, "open_synth", lambda path, patch_file=None, preset=None: FakeSynth())
    M.add_interactions("fake.vst3", out, steps=3, log=lambda *_: None)
    md = (out / "map.md").read_text()
    assert "## Knobs that only work with another on" in md and "chorus_mix" in md and "with chorus_switch at On" in md
    assert "delay_switch" in md.split("stayed still under them")[1]
    assert json.loads((out / "map.json").read_text())["interactions"]["found"][0]["knob"] == "chorus_mix"


def test_switch_names():
    assert M._stem("chorus_switch") == "chorus_" and M._stem("FX1 Enable") == "FX1 "
    assert M._stem("oscillator_1_destination") is None and M._stem("on") is None
    assert M._stem("compressor_enabled_bands") is None
