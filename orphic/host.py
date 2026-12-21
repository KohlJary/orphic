"""Hosting a plugin synth without a DAW (pedalboard, VST3), with its defaults kept so
every render starts from the same patch."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from mido import Message

SR = 44100


@dataclass
class Probe:
    name: str
    notes: List[int]
    hold: float
    tail: float
    velocity: int = 100

    def messages(self):
        on = [Message("note_on", note=n, velocity=self.velocity, time=0.0) for n in self.notes]
        off = [Message("note_off", note=n, velocity=0, time=self.hold) for n in self.notes]
        return on + off

    @property
    def duration(self):
        return self.hold + self.tail


HELD = Probe("held C4", [60], hold=1.2, tail=0.8)
LOW = Probe("staccato C2", [36], hold=0.15, tail=0.6)


PATCH_SUFFIXES = (".fxp", ".vstpreset")


def find_patch(where: str, name: Optional[str] = None) -> Path:
    """A VST3 starting patch: a file, or (with a name) one found by name under a folder,
    e.g. Surge XT's factory patches and "Pad 1"."""
    p = Path(where).expanduser()
    if p.is_file():
        return p
    if not p.is_dir():
        raise ValueError(f"no patch file or folder {where!r}")
    if not name:
        raise ValueError(f"{p} is a folder of patches; name one (--preset)")
    hits = [f for f in sorted(p.rglob("*")) if f.suffix.lower() in PATCH_SUFFIXES and f.stem.lower() == name.lower()]
    if not hits:
        raise ValueError(f"no patch {name!r} under {p}")
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} patches named {name!r} under {p}: "
                         + ", ".join(str(h.relative_to(p)) for h in hits[:6]) + "; give the file")
    return hits[0]


def fxp_chunk(data: bytes):
    """(program name, chunk) from a VST2 .fxp holding an opaque chunk (FPCh), the form Surge
    saves its patches in."""
    if data[:4] != b"CcnK" or len(data) < 60:
        raise ValueError("not an .fxp file")
    if data[8:12] != b"FPCh":
        raise ValueError("this .fxp holds a list of parameter values (FxCk), not a patch chunk; only chunk patches load")
    name = data[28:56].split(b"\0", 1)[0].decode("latin1").strip()
    size = struct.unpack(">i", data[56:60])[0]
    chunk = data[60:60 + size]
    if size <= 0 or len(chunk) != size:
        raise ValueError("the .fxp is cut short")
    return name, chunk


def vstpreset_with(current: bytes, comp: bytes) -> bytes:
    """A .vstpreset for the same plugin as `current` (its own preset_data), holding `comp` as
    its component state."""
    if current[:4] != b"VST3" or len(current) < 48:
        raise ValueError("the synth gave no VST3 preset to start from")
    return (b"VST3" + current[4:40] + struct.pack("<q", 48 + len(comp)) + comp
            + b"List" + struct.pack("<i", 1) + b"Comp" + struct.pack("<qq", 48, len(comp)))


def _comp(preset: bytes) -> bytes:
    off = struct.unpack("<q", preset[40:48])[0]
    n = struct.unpack("<i", preset[off + 4:off + 8])[0]
    for k in range(n):
        e = preset[off + 8 + 20 * k: off + 28 + 20 * k]
        if e[:4] == b"Comp":
            at, size = struct.unpack("<qq", e[4:])
            return preset[at:at + size]
    return b""


def _block(plugin):
    for ch in (2, 1):
        try:
            plugin([], duration=0.05, sample_rate=SR, num_channels=ch, reset=False)
            return
        except ValueError:
            continue


def load_vst3_patch(plugin, patch: Path) -> str:
    """Start a VST3 synth from a patch file; returns the patch's name (its file name). A .vstpreset loads as
    is; an .fxp chunk goes in as the synth's own state, when the chunk is in the form the
    synth keeps (Surge XT: both start "sub3").

    Surge loads a new state on its audio thread, and the knob values a host reads aren't
    refreshed after (they'd still show the default patch, and restoring them would undo the
    patch). So: one silent block for the load, then the synth's state is read back and set
    again, which refreshes the knobs, then one more block. A patch whose knobs all still read
    as the default is an error, not a quiet map of the default."""
    vstpreset = patch.suffix.lower() == ".vstpreset"
    chunk = None if vstpreset else fxp_chunk(patch.read_bytes())[1]   # a file that isn't one fails here, first
    before = {k: q.raw_value for k, q in plugin.parameters.items()}
    if vstpreset:
        plugin.load_preset(str(patch))
    else:
        current = plugin.preset_data
        if _comp(current)[:4] != chunk[:4]:
            raise ValueError(f"{patch.name}'s chunk isn't in the form this synth keeps its state in "
                             f"({chunk[:4]!r} vs {_comp(current)[:4]!r}); it's probably another synth's patch")
        plugin.preset_data = vstpreset_with(current, chunk)
    _block(plugin)
    plugin.preset_data = plugin.preset_data
    _block(plugin)
    after = {k: q.raw_value for k, q in plugin.parameters.items()}
    if set(after) == set(before) and all(abs(after[k] - before[k]) <= 1e-6 for k in after):
        raise ValueError(f"the patch {patch.name} didn't take, or is the default: no knob differs from the default")
    return patch.stem   # the name it's found by (Surge's "Bass 1.fxp" calls itself "Bass one" inside)


class Synth:
    def __init__(self, path: str, patch_file: Optional[str] = None, preset: Optional[str] = None):
        from pedalboard import load_plugin
        self.path = path
        self.plugin = load_plugin(path)
        if not self.plugin.is_instrument:
            raise ValueError(f"{path} isn't an instrument")
        self.patch_name = self.patch_file = None
        if patch_file:
            f = find_patch(patch_file, preset)
            self.patch_name, self.patch_file = load_vst3_patch(self.plugin, f), str(f)
        self.params = dict(self.plugin.parameters)
        self.defaults: Dict[str, float] = {k: p.raw_value for k, p in self.params.items()}
        self._dirty = set()
        self.channels = self._channels()
        # A fresh synth's first full render can differ from every one after it (Surge: about
        # 2% from its default patch, 45% from a bass patch), and a map's baseline is the
        # first render, so one is played and thrown away.
        self.render(HELD)

    def _channels(self):
        for ch in (2, 1):
            try:
                self.plugin(HELD.messages(), duration=0.2, sample_rate=SR, num_channels=ch)
                return ch
            except ValueError:
                continue
        raise ValueError("no 1- or 2-channel output")

    def restore(self):
        """Back to the starting patch (the default, or the one loaded): only what was changed (a synth can expose thousands
        of parameters, MIDI CC slots among them)."""
        for k in list(self._dirty):
            try:
                self.params[k].raw_value = self.defaults[k]
            except Exception:
                pass
        self._dirty.clear()

    def render(self, probe: Probe, settings: Dict[str, float] = None) -> np.ndarray:
        """(2, n) audio for a probe, from the default patch plus `settings` (raw 0-1)."""
        self.restore()
        for k, v in (settings or {}).items():
            self.params[k].raw_value = float(v)
            self._dirty.add(k)
        try:
            self.plugin.reset()
        except Exception:
            pass
        a = self.plugin(probe.messages(), duration=probe.duration, sample_rate=SR, num_channels=self.channels,
                        reset=True)
        a = np.asarray(a, dtype=np.float64)
        return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]
