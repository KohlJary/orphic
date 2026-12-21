"""LV2 instruments (amsynth, Helm) through Orphic's own LV2 host, shaped like host.Synth so
Monochord maps them the same way (Plans 35ca212d: synths that aren't VST3).

Pedalboard hosts VST3 only. lv2host.c already ran LV2 effects that lv2apply can't; with
--midi it plays an instrument: the probe's notes go in as MIDI events, the audio comes back
as float32. Each render is one run of the host from the plugin's own defaults plus the
settings asked for, so every render starts from the same patch, as with a VST3.

A starting patch (Plans 35ca212d: "other starting patches"): a Helm .helm file or one
preset of an amsynth .bank, in the plugin's own units, becomes the synth's defaults, so
every render starts from that patch and Monochord maps what each knob does from there.

Knobs are the plugin's control inputs, toggles and switches (scale points) included,
each set as 0..1 across its own range like a VST3's raw value; whole-numbered ones
(integers, enumerations, toggles) are rounded. Freewheel, latency and the enable port
are left alone.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .host import SR, Probe

LEAVE = ("freeWheeling", "#latency", "lv2core#enabled", "reportsLatency")


class LV2Param:
    def __init__(self, owner: "LV2Synth", symbol: str):
        self._owner, self.name = owner, symbol
        self.raw_value = owner.defaults[symbol]

    @property
    def string_value(self) -> str:
        return self._owner.shown(self.name, self.raw_value)


def read_patch(path: str, preset: Optional[str] = None):
    """(label, {symbol: value}) from a Helm patch (.helm, JSON with "settings") or one preset
    of an amsynth bank (.bank: "<preset> <name> NAME" then "<parameter> SYMBOL VALUE" lines)."""
    import json
    text = Path(path).read_text(errors="replace")
    if text.lstrip().startswith("{"):
        d = json.loads(text)
        vals = {k: float(v) for k, v in (d.get("settings") or {}).items() if isinstance(v, (int, float))}
        return (d.get("patch_name") or Path(path).stem), vals
    presets, cur = {}, None
    for ln in text.splitlines():
        if ln.startswith("<preset> <name>"):
            cur = ln.split("<name>", 1)[1].strip()
            presets[cur] = {}
        elif ln.startswith("<parameter>") and cur is not None:
            parts = ln.split()
            if len(parts) == 3:
                presets[cur][parts[1]] = float(parts[2])
    if not presets:
        raise ValueError(f"{path} isn't a patch I can read (a .helm file or an amsynth .bank)")
    if preset is None:
        raise ValueError(f"{Path(path).name} holds {len(presets)} presets; name one (--preset): "
                         + ", ".join(list(presets)[:8]))
    hit = presets.get(preset) or next((v for k, v in presets.items() if k.lower() == preset.lower()), None)
    if hit is None:
        raise ValueError(f"no preset {preset!r} in {Path(path).name}")
    return preset, hit


class LV2Synth:
    def __init__(self, uri: str, patch: Optional[Dict[str, float]] = None, patch_name: Optional[str] = None):
        info = subprocess.run(["lv2info", uri], capture_output=True, text=True, timeout=60).stdout
        if "Port 0" not in info:
            raise ValueError(f"no LV2 plugin {uri!r}")
        if "midi#MidiEvent" not in info and "AtomPort" not in info:
            raise ValueError(f"{uri!r} takes no MIDI, so it isn't an instrument")
        self.uri = self.path = uri
        self.name = uri.rstrip("#_/").split("/")[-1].split("#")[0].strip("_")
        self.knobs: Dict[str, tuple] = {}
        self.labels: Dict[str, Dict[float, str]] = {}
        for block in info.split("\tPort ")[1:]:
            get = lambda k: next((ln.split(":", 1)[1].strip() for ln in block.splitlines()
                                  if ln.strip().startswith(k + ":")), None)
            if "ControlPort" not in block or "InputPort" not in block or any(w in block for w in LEAVE):
                continue
            if get("Minimum") is None or get("Maximum") is None:
                continue
            lo, hi = float(get("Minimum")), float(get("Maximum"))
            de = float(get("Default") or get("Minimum"))
            if hi <= lo:
                continue
            whole = any(w in block for w in ("integer", "enumeration", "toggled"))
            self.knobs[get("Symbol")] = (lo, hi, de, whole)
            pts = dict((float(v), lab) for v, lab in re.findall(r'^\s*(-?[\d.]+) = "(.*)"\s*$', block, re.M))
            if "toggled" in block and not pts:
                pts = {lo: "Off", hi: "On"}
            if pts:
                self.labels[get("Symbol")] = pts
        if not self.knobs:
            raise ValueError(f"{uri!r} has no knobs")
        self.defaults = {k: (de - lo) / (hi - lo) for k, (lo, hi, de, _) in self.knobs.items()}
        self.patch_name, self.from_patch = patch_name, set()
        for k, v in (patch or {}).items():
            if k in self.knobs:
                lo, hi, _, _ = self.knobs[k]
                self.defaults[k] = min(1.0, max(0.0, (float(v) - lo) / (hi - lo)))
                self.from_patch.add(k)
        if patch and not self.from_patch:
            raise ValueError(f"none of that patch's settings are knobs of {self.name}")
        self.params = {k: LV2Param(self, k) for k in self.knobs}
        self._dirty = set()
        self.channels = 2

    def value(self, k: str, raw: float) -> float:
        lo, hi, _, whole = self.knobs[k]
        v = lo + min(1.0, max(0.0, float(raw))) * (hi - lo)
        return float(round(v)) if whole else v

    def shown(self, k: str, raw: float) -> str:
        v = self.value(k, raw)
        pts = self.labels.get(k)
        if pts:
            near = min(pts, key=lambda x: abs(x - v))
            if abs(near - v) < 1e-6:
                return pts[near]
        return f"{v:.3g}"

    def restore(self):
        for k in list(self._dirty):
            self.params[k].raw_value = self.defaults[k]
        self._dirty.clear()

    def render(self, probe: Probe, settings: Optional[Dict[str, float]] = None) -> np.ndarray:
        """(2, n) audio for a probe, from the plugin's defaults plus `settings` (raw 0-1)."""
        self.restore()
        for k, v in (settings or {}).items():
            if k not in self.params:
                raise ValueError(f"{self.name} has no knob {k!r}")
            self.params[k].raw_value = float(v)
            self._dirty.add(k)
        frames = int(round(probe.duration * SR))
        off = int(round(probe.hold * SR))
        lines = [f"0 144 {n} {probe.velocity}" for n in probe.notes] + [f"{off} 128 {n} 0" for n in probe.notes]
        values = {k: self.value(k, self.params[k].raw_value) for k in self._dirty | self.from_patch}
        return self._run(lines, frames, values)   # the patch, then what's being turned

    def play(self, notes, seconds: float, values: Optional[Dict[str, float]] = None) -> np.ndarray:
        """(2, n) audio of a part: notes as (start s, length s, midi, velocity), knobs in the
        plugin's own units (as its map shows them), over the patch if there is one."""
        bad = [k for k in (values or {}) if k not in self.knobs]
        if bad:
            raise ValueError(f"{self.name} has no knob {bad[0]!r}")
        ev = []
        for start, dur, midi, vel in notes:
            a, b = int(round(start * SR)), int(round((start + dur) * SR))
            ev.append((b, 0, f"{b} 128 {int(midi)} 0"))
            ev.append((a, 1, f"{a} 144 {int(midi)} {max(1, min(127, int(vel)))}"))
        ev.sort(key=lambda x: (x[0], x[1]))   # at the same frame, a note ends before the next begins
        vals = {k: self.value(k, self.defaults[k]) for k in self.from_patch}
        for k, v in (values or {}).items():
            lo, hi, _, whole = self.knobs[k]
            v = min(hi, max(lo, float(v)))
            vals[k] = float(round(v)) if whole else v
        return self._run([x[2] for x in ev], int(round(seconds * SR)), vals)

    def _run(self, lines, frames: int, values: Dict[str, float]) -> np.ndarray:
        from .monochord import lv2host
        with tempfile.TemporaryDirectory() as t:
            ev, dst = Path(t) / "events.txt", Path(t) / "out.f32"
            ev.write_text("\n".join(lines) + "\n")
            args = [str(lv2host()), self.uri, "-", str(dst), "0", str(SR), "--midi", str(ev), "--frames", str(frames)]
            for k, v in values.items():
                args += ["-c", k, repr(float(v))]
            r = subprocess.run(args, capture_output=True, text=True, timeout=900)
            if r.returncode != 0 or not dst.exists():
                raise ValueError(f"Orphic's LV2 host failed on {self.name}: {r.stderr.strip()[-200:]}")
            y = np.fromfile(dst, dtype="<f4")
        if not frames or y.size % frames:
            raise ValueError(f"Orphic's LV2 host gave {self.name} a short output")
        a = y.reshape(frames, y.size // frames).T.astype(np.float64)
        return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]


def open_synth(path: str, patch_file: Optional[str] = None, preset: Optional[str] = None):
    """A synth to map: an LV2 instrument by URI or lv2:NAME, else a VST3 (host.Synth). With a
    patch file, an LV2 synth starts from that patch."""
    from .monochord import _lv2_uri
    uri = _lv2_uri(path)
    if uri:
        if patch_file:
            label, vals = read_patch(patch_file, preset)
            return LV2Synth(uri, vals, label)
        return LV2Synth(uri)
    if patch_file:
        raise ValueError("starting from a patch works for LV2 synths (amsynth, Helm) so far, not VST3")
    from .host import Synth
    return Synth(path)
