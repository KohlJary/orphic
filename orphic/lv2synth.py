"""LV2 instruments (amsynth, Helm) through Orphic's own LV2 host, shaped like host.Synth so
Monochord maps them the same way (Plans 35ca212d: synths that aren't VST3).

Pedalboard hosts VST3 only. lv2host.c already ran LV2 effects that lv2apply can't; with
--midi it plays an instrument: the probe's notes go in as MIDI events, the audio comes back
as float32. Each render is one run of the host from the plugin's own defaults plus the
settings asked for, so every render starts from the same patch, as with a VST3.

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


class LV2Synth:
    def __init__(self, uri: str):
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
        from .monochord import lv2host
        self.restore()
        for k, v in (settings or {}).items():
            if k not in self.params:
                raise ValueError(f"{self.name} has no knob {k!r}")
            self.params[k].raw_value = float(v)
            self._dirty.add(k)
        frames = int(round(probe.duration * SR))
        off = int(round(probe.hold * SR))
        with tempfile.TemporaryDirectory() as t:
            ev, dst = Path(t) / "events.txt", Path(t) / "out.f32"
            lines = [f"0 144 {n} {probe.velocity}" for n in probe.notes] + [f"{off} 128 {n} 0" for n in probe.notes]
            ev.write_text("\n".join(lines) + "\n")
            args = [str(lv2host()), self.uri, "-", str(dst), "0", str(SR), "--midi", str(ev), "--frames", str(frames)]
            for k in self._dirty:
                args += ["-c", k, repr(self.value(k, self.params[k].raw_value))]
            r = subprocess.run(args, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not dst.exists():
                raise ValueError(f"Orphic's LV2 host failed on {self.name}: {r.stderr.strip()[-200:]}")
            y = np.fromfile(dst, dtype="<f4")
        if not frames or y.size % frames:
            raise ValueError(f"Orphic's LV2 host gave {self.name} a short output")
        a = y.reshape(frames, y.size // frames).T.astype(np.float64)
        return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]


def open_synth(path: str):
    """A synth to map: an LV2 instrument by URI or lv2:NAME, else a VST3 (host.Synth)."""
    from .monochord import _lv2_uri
    uri = _lv2_uri(path)
    if uri:
        return LV2Synth(uri)
    from .host import Synth
    return Synth(path)
