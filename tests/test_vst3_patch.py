"""VST3 synths from a starting patch (Plans 35ca212d): a Surge .fxp goes in as the synth's own
state, the knobs a host reads are refreshed after, and a patch that doesn't take is an error.
The fake-plugin tests run anywhere; the Surge ones skip without Surge XT and its factory patches."""
import struct
from pathlib import Path

import pytest

from orphic.host import HELD, fxp_chunk, find_patch, load_vst3_patch, vstpreset_with, _comp

SURGE = Path.home() / ".vst3" / "Surge XT.vst3"
FACTORY = Path.home() / ".vst3" / "SurgeXTData" / "patches_factory"
needs_surge = pytest.mark.skipif(not (SURGE.exists() and FACTORY.is_dir()), reason="needs Surge XT and its factory patches")


def fxp(name: str, chunk: bytes, kind: bytes = b"FPCh") -> bytes:
    head = b"CcnK" + struct.pack(">i", 0) + kind + struct.pack(">iiii", 1, 0x636a7333, 1, 1)
    return head + name.encode().ljust(28, b"\0") + struct.pack(">i", len(chunk)) + chunk


class Param:
    def __init__(self, v):
        self.raw_value = v


class FakeSurge:
    """Loads a state on its next audio block, and (like Surge under pedalboard) only shows the
    new knob values to the host when a state is set while that patch is already loaded."""
    CID = b"ABCDEF019182FAEB566D624153675854"

    def __init__(self, patches):
        self.patches = patches            # chunk -> {knob: value}
        self.loaded = b"sub3default"
        self.queued = None
        self.parameters = {"cutoff": Param(0.5), "res": Param(0.1)}
        self.blocks = 0

    @property
    def preset_data(self):
        return vstpreset_with(b"VST3" + struct.pack("<i", 1) + self.CID + struct.pack("<q", 0), self.loaded)

    @preset_data.setter
    def preset_data(self, data):
        comp = _comp(data)
        if comp == self.loaded:           # set again once loaded: the host's knobs refresh
            for k, v in self.patches.get(comp, {}).items():
                self.parameters[k].raw_value = v
        self.queued = comp

    def __call__(self, msgs, duration, sample_rate, num_channels, reset=False):
        self.blocks += 1
        if self.queued is not None:
            self.loaded, self.queued = self.queued, None
        return [[0.0]]


def test_fxp_chunk_reads_the_name_and_chunk():
    name, chunk = fxp_chunk(fxp("Pad 1", b"sub3xml"))
    assert (name, chunk) == ("Pad 1", b"sub3xml")
    with pytest.raises(ValueError, match="FxCk"):
        fxp_chunk(fxp("x", b"sub3", kind=b"FxCk"))
    with pytest.raises(ValueError, match="not an .fxp"):
        fxp_chunk(b"RIFF" + b"\0" * 80)
    with pytest.raises(ValueError, match="cut short"):
        fxp_chunk(fxp("x", b"sub3xml")[:-2])


def test_vstpreset_round_trips_the_component_state():
    cur = vstpreset_with(b"VST3" + struct.pack("<i", 1) + FakeSurge.CID + struct.pack("<q", 0), b"old")
    new = vstpreset_with(cur, b"sub3new state")
    assert new[8:40] == FakeSurge.CID and _comp(new) == b"sub3new state"


def test_the_patch_takes_and_the_knobs_are_refreshed(tmp_path):
    f = tmp_path / "Bass 1.fxp"
    f.write_bytes(fxp("Bass 1", b"sub3bass"))
    synth = FakeSurge({b"sub3bass": {"cutoff": 0.2}})
    assert load_vst3_patch(synth, f) == "Bass 1"
    assert synth.loaded == b"sub3bass"
    assert synth.parameters["cutoff"].raw_value == 0.2, "the host's knobs show the patch, not the default"


def test_a_patch_that_changes_no_knob_is_an_error(tmp_path):
    f = tmp_path / "Init.fxp"
    f.write_bytes(fxp("Init", b"sub3init"))
    with pytest.raises(ValueError, match="didn't take"):
        load_vst3_patch(FakeSurge({}), f)


def test_another_synths_chunk_is_refused(tmp_path):
    f = tmp_path / "other.fxp"
    f.write_bytes(fxp("Other", b"VC2!something"))
    with pytest.raises(ValueError, match="another synth"):
        load_vst3_patch(FakeSurge({}), f)


def test_find_patch_by_name_under_a_folder(tmp_path):
    (tmp_path / "Pads").mkdir()
    (tmp_path / "Basses").mkdir()
    (tmp_path / "Pads" / "Pad 1.fxp").write_bytes(b"x")
    (tmp_path / "Basses" / "Bass 1.fxp").write_bytes(b"x")
    (tmp_path / "Basses" / "Pad 1.vstpreset").write_bytes(b"x")
    assert find_patch(str(tmp_path), "bass 1") == tmp_path / "Basses" / "Bass 1.fxp"
    assert find_patch(str(tmp_path / "Pads" / "Pad 1.fxp")).name == "Pad 1.fxp"
    with pytest.raises(ValueError, match="2 patches named"):
        find_patch(str(tmp_path), "Pad 1")
    with pytest.raises(ValueError, match="name one"):
        find_patch(str(tmp_path))
    with pytest.raises(ValueError, match="no patch 'Lead 9'"):
        find_patch(str(tmp_path), "Lead 9")


@needs_surge
def test_surge_starts_from_a_factory_patch():
    from orphic.lv2synth import open_synth
    from orphic.measure import measure
    d = open_synth(str(SURGE))
    s = open_synth(str(SURGE), str(FACTORY), "Bass 1")
    assert s.patch_name == "Bass 1" and s.patch_file.endswith("Basses/Bass 1.fxp")
    assert sum(abs(v - d.defaults.get(k, -1)) > 1e-6 for k, v in s.defaults.items()) > 20
    m = lambda x: measure(x, HELD.hold)
    a, b = m(s.render(HELD)), m(s.render(HELD))
    same = lambda x, y: abs(x["level_db"] - y["level_db"]) < 0.5 and abs(x["brightness_hz"] / y["brightness_hz"] - 1) < 0.05
    assert same(a, b), "every render starts from the same patch, the first one too"
    assert abs(a["f0_hz"] - 130.8) < 3, "Bass 1 plays the probe an octave down"
    assert a["level_db"] - m(d.render(HELD))["level_db"] > 4
    knob = sorted(s.params)[0]
    s.render(HELD, {knob: 1.0 - s.defaults[knob]})
    assert same(m(s.render(HELD)), a), "restore goes back to the patch, not the default"
