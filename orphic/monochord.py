"""Monochord: learn a synth by sweeping its knobs.

Pythagoras's monochord was one string over a movable bridge: slide the bridge, measure
what happens. Here: from the synth's default patch, each parameter is screened at its
two extremes (most do nothing from a default patch: effects that are off, unused
modulators); each one that changes the sound is then swept through its range, and
every render is measured. The map says, per parameter, what it does to the sound and
how (steadily, in steps, only at one end), and which parameters matter most.

What a parameter does depends on the patch it's turned in: this map is from the
default patch. Other starting patches are a later pass. Interactions are a second pass
(`interactions`, `orphic monochord --interactions`): a knob that does nothing from the
default patch can come alive once its section's switch is on (a chorus's mix with the
chorus switched in), so each switch is turned on and the still knobs that share its name
are screened again under it.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .host import HELD, LOW, Synth
from .measure import LABELS, change, measure

SKIP_WORDS = ("bypass", "midi", "program", "preset", "bpm", "beats_per_minute", "tempo", "sync", "volume_master",
              "polyphony", "voice_count", "mpe", "oversampl", "pitch_bend_range", "legato", "portamento_type")


def _effect(base: Dict, other: Dict, floor: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    floor = floor or {}
    return {k: v for k, v in change(base, other).items() if v >= max(1.0, floor.get(k, 0.0))}


REPEATS = 8


def noise_floor(s: Synth, base: Dict, probe=HELD, under: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """What the patch does on its own: the same render repeated, measured against the base.
    Some patches aren't repeatable (Surge's default: its resonant peak flips between two
    readings), and without this every knob was credited with the flip (765 of 766 knobs
    "changed the sound"). A change counts only past twice the most a repeat moved, and
    screen() also asks for it twice."""
    worst: Dict[str, float] = {}
    for _ in range(REPEATS):
        for k, v in change(base, measure(s.render(probe, under), probe.hold)).items():
            worst[k] = max(worst.get(k, 0.0), v)
    return {k: round(2 * v, 3) for k, v in worst.items() if v >= 0.25}


def screen(s: Synth, probe=HELD, log=print) -> Dict[str, Dict]:
    base = measure(s.render(probe), probe.hold)
    floor = noise_floor(s, base, probe)
    if floor:
        log(f"  the patch moves on its own in {', '.join(sorted(floor))}; changes there count only past that")
    moved = {}
    names = [n for n in s.params if not any(w in n.lower() for w in SKIP_WORDS)]
    for i, name in enumerate(names):
        eff = {}
        for v in (0.0, 1.0):
            if abs(v - s.defaults[name]) < 1e-6:
                continue
            m = measure(s.render(probe, {name: v}), probe.hold)
            got = _effect(base, m, floor)
            if got:   # confirmed by a second render, so one stray render can't count
                again = _effect(base, measure(s.render(probe, {name: v}), probe.hold), floor)
                got = {k: min(x, again[k]) for k, x in got.items() if k in again}
            for k, x in got.items():
                eff[k] = max(eff.get(k, 0), x)
        if eff:
            moved[name] = eff
        if (i + 1) % 100 == 0:
            log(f"  screened {i + 1}/{len(names)}; {len(moved)} change the sound")
    return {"base": base, "moved": moved, "screened": len(names), "noise_floor": floor}


def sweep(s: Synth, name: str, steps: int = 7, probe=HELD, under: Optional[Dict[str, float]] = None) -> List[Dict]:
    rows = []
    p = s.params[name]
    for v in np.linspace(0, 1, steps):
        m = measure(s.render(probe, {**(under or {}), name: float(v)}), probe.hold)
        try:
            p.raw_value = float(v)
            s._dirty.add(name)
            shown = p.string_value
        except Exception:
            shown = None
        rows.append({"raw": round(float(v), 3), "shown": shown, **m})
    s.restore()
    return rows


def _shape(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 3:
        return ""
    d = np.diff(xs)
    if np.all(d >= -1e-9) or np.all(d <= 1e-9):
        big = np.abs(d).max() / (np.abs(d).sum() + 1e-12)
        return "jumps once" if big > 0.7 else ("steadily" if big < 0.4 else "unevenly")
    return "up and down"


def _fmt(k, v):
    if v is None:
        return "-"
    if k in ("brightness_hz", "f0_hz", "peak_hz"):
        return f"{v:.0f}"
    return f"{v:g}"


def describe(name: str, rows: List[Dict], effects: Dict[str, float]) -> str:
    bits = []
    for k in sorted(effects, key=lambda k: -effects[k])[:4]:
        vals = [r.get(k) for r in rows]
        if all(v is None for v in vals):
            continue
        a, b = vals[0], vals[-1]
        bits.append(f"{LABELS[k]} {_fmt(k, a)} → {_fmt(k, b)} ({_shape(vals)})")
    ends = (rows[0].get("shown"), rows[-1].get("shown"))
    rng = f" [{ends[0]} … {ends[1]}]" if all(ends) else ""
    shown = [r.get("shown") for r in rows]
    if all(shown) and not _numeric(shown) and len(set(shown)) < len(shown):
        # a switch (waveform, filter type): what each position measures, not just the ends
        k = sorted(effects, key=lambda k: -effects[k])[0] if effects else None
        pos, seen = [], set()
        for r in rows:
            if r["shown"] in seen:
                continue
            seen.add(r["shown"])
            pos.append(f"{r['shown']}: " + ", ".join(f"{LABELS[x].split(' (')[0]} {_fmt(x, r.get(x))}"
                                                      for x in sorted(effects, key=lambda x: -effects[x])[:3]))
        return f"- **{name}** (switch): " + "; ".join(pos)
    return f"- **{name}**{rng}: " + "; ".join(bits)


def _numeric(vals):
    try:
        [float(str(v).split()[0]) for v in vals]
        return True
    except ValueError:
        return False


def map_synth(path: str, out_dir: Path, steps: int = 7, top: int = 60, log=print,
              patch_file: Optional[str] = None, preset: Optional[str] = None) -> Dict:
    from .lv2synth import open_synth
    t0 = time.time()
    s = open_synth(path, patch_file, preset)
    label = getattr(s, "name", None) or Path(path).name
    log(f"{label}: {len(s.params)} parameters")
    sc = screen(s, log=log)
    ranked = sorted(sc["moved"].items(), key=lambda kv: -sum(min(v, 10) for v in kv[1].values()))
    start = f"the patch {s.patch_name!r}" if getattr(s, "patch_name", None) else "the default patch"
    log(f"  {len(ranked)} of {sc['screened']} change the sound from {start}; sweeping the top {min(top, len(ranked))}")
    swept = {}
    for name, eff in ranked[:top]:
        swept[name] = {"effects": eff, "held": sweep(s, name, steps), "low": None}
    # the strongest few, on a short low note too (plucks, envelopes)
    for name, _ in ranked[: min(12, top, len(ranked))]:   # only what was swept (top can be under 12)
        swept[name]["low"] = sweep(s, name, steps, probe=LOW)
    result = {"synth": label, "path": path, "parameters": len(s.params), "screened": sc["screened"],
              "base": sc["base"], "noise_floor": sc["noise_floor"], "changes_sound": len(ranked), "swept": swept,
              "still_from_default": [n for n in s.params if n not in sc["moved"]][:2000],
              "probes": {"held": HELD.name, "low": LOW.name}, "seconds": round(time.time() - t0, 1)}
    if getattr(s, "patch_name", None):
        result.update({"patch": s.patch_name, "patch_file": str(getattr(s, "patch_file", None) or patch_file),
                       "preset": preset})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "map.json").write_text(json.dumps(result, indent=1, default=float))
    (out_dir / "map.md").write_text(render(result))
    log(f"  done in {result['seconds']}s -> {out_dir}")
    return result


SWITCH = re.compile(r"^(.*?[ _\-.])(switch|enable|enabled|active|on|onoff|on_off|on/off)$", re.I)


def _stem(name: str) -> Optional[str]:
    """A switch's section, from its name: chorus_switch -> chorus_, filter 1 on -> filter 1 .
    The switch word has to be its own last word (destination isn't a switch)."""
    m = SWITCH.match(name.strip())
    return m.group(1) if m and m.group(1).strip(" _-.") else None


def _switches(s: Synth, mapped: Dict) -> List[str]:
    """Parameters that switch a section in or out: named like one (chorus_switch, filter 1 on),
    whether or not they changed the sound from the default patch on their own (a distortion
    switched in with its drive at zero says nothing)."""
    return [n for n in s.params if _stem(n) and not any(w in n.lower() for w in SKIP_WORDS)]


def interactions(s: Synth, mapped: Dict, steps: int = 7, budget: int = 4000, log=print) -> Dict:
    """Knobs that only work with another one on. For each switch, set it to the end away from
    its default, then screen the still knobs of its section (the ones sharing its name stem)
    at both extremes under it; a knob that now changes the sound clearly is swept under the
    switch. `budget` caps the renders; a pass that runs out says where it stopped."""
    still = set(mapped.get("still_from_default") or [])
    found, renders, checked = [], 0, []
    cut = None
    for sw in _switches(s, mapped):
        stem = _stem(sw)
        cands = [n for n in s.params if n != sw and n.startswith(stem) and n in still
                 and not any(w in n.lower() for w in SKIP_WORDS) and not _stem(n)]
        if not cands:
            continue
        on = 1.0 if s.defaults[sw] < 0.5 else 0.0
        need = 1 + REPEATS + 2 * len(cands)
        if renders + need > budget:
            cut = sw
            break
        under = {sw: on}
        base = measure(s.render(HELD, under), HELD.hold)
        floor = noise_floor(s, base, HELD, under)
        renders += 1 + REPEATS
        try:
            p = s.params[sw]
            p.raw_value = on
            shown = p.string_value
        except Exception:
            shown = None
        s.restore()
        woke = []
        for n in cands:
            eff = {}
            for v in (0.0, 1.0):
                m = measure(s.render(HELD, {**under, n: v}), HELD.hold)
                renders += 1
                for k, x in _effect(base, m, floor).items():
                    eff[k] = max(eff.get(k, 0), x)
            if eff:
                woke.append((n, eff))
        checked.append({"switch": sw, "at": shown or on, "screened": len(cands), "woke": len(woke)})
        for n, eff in woke:
            if renders + steps > budget:
                cut = f"{sw} (sweeping {n})"
                break
            rows = sweep(s, n, steps, under=under)
            renders += steps
            found.append({"knob": n, "with": sw, "at": shown or on, "effects": eff, "held": rows})
        if cut:
            break
        log(f"  {sw}: {len(woke)} of {len(cands)} still knobs come alive with it at {shown or on}")
    s.restore()
    return {"found": found, "switches": checked, "renders": renders, "budget": budget, "cut_short_at": cut}


def render_interactions(ix: Dict) -> List[str]:
    L = ["", "## Knobs that only work with another on", "",
         "Each switch was set away from its default, and the still knobs of its section (sharing its name) were "
         "screened again under it; these came alive and were swept with the switch held there.", ""]
    for f in ix["found"]:
        L.append(describe(f["knob"], f["held"], f["effects"]) + f" (with {f['with']} at {f['at']})")
    if not ix["found"]:
        L.append("None found.")
    quiet = [c["switch"] for c in ix["switches"] if not c["woke"]]
    if quiet:
        L += ["", "Switches whose section stayed still under them (from the default patch otherwise): "
              + ", ".join(quiet) + "."]
    if ix.get("cut_short_at"):
        L += ["", f"Cut short at {ix['cut_short_at']}: the pass ran out of its {ix['budget']} renders."]
    return L


def add_interactions(path: str, out_dir: Path, steps: int = 7, budget: int = 4000, log=print) -> Dict:
    """The interactions pass on a synth already mapped into out_dir: adds them to map.json
    and map.md."""
    mp = out_dir / "map.json"
    if not mp.exists():
        raise FileNotFoundError(f"no map in {out_dir}; map the synth first")
    mapped = json.loads(mp.read_text())
    from .lv2synth import open_synth
    t0 = time.time()
    s = open_synth(path, mapped.get("patch_file"), mapped.get("preset"))   # from the patch it was mapped from
    ix = interactions(s, mapped, steps=steps, budget=budget, log=log)
    ix["seconds"] = round(time.time() - t0, 1)
    mapped["interactions"] = ix
    mp.write_text(json.dumps(mapped, indent=1, default=float))
    (out_dir / "map.md").write_text(render(mapped))
    log(f"  {len(ix['found'])} knobs found that wake with a switch, {ix['renders']} renders, "
        f"{ix['seconds']}s -> {out_dir}")
    return ix


def render(r: Dict) -> str:
    b = r["base"]
    start = f"the patch {r['patch']!r}" if r.get("patch") else "the default patch"
    L = [f"# {r['synth']}: how it works" + (f", from {start}" if r.get("patch") else ""), "",
         f"Monochord map (orphic). {r['parameters']} parameters; from {start}, {r['changes_sound']} of the "
         f"{r['screened']} screened change the sound (the rest belong to parts that are off, or do their work only "
         "in other patches). Each that does was swept end to end on a held C4; the strongest also on a short C2.", ""]
    if r.get("noise_floor"):
        L += [f"The patch isn't quite the same twice: repeated untouched, it moved in {', '.join(sorted(r['noise_floor']))}. "
              "A knob was counted only for a change past twice that.", ""]
    L += [f"## {start[0].upper() + start[1:]}", "",
         f"Pitch {_fmt('f0_hz', b.get('f0_hz'))} Hz, brightness {_fmt('brightness_hz', b.get('brightness_hz'))} Hz, "
         f"noise {b.get('noise')}, harmonicity {b.get('harmonicity')}, attack {b.get('attack_ms')} ms, sustain "
         f"{b.get('sustain')}, release {b.get('release_ms')} ms, width {b.get('width')}.", "",
         "## What matters, strongest first", "",
         "Each line: the measures it moves most, from its lowest setting to its highest, and how.", ""]
    for name, d in r["swept"].items():
        L.append(describe(name, d["held"], d["effects"]))
        if d.get("low"):
            low = d["low"]
            eff = {k: v for k, v in change(low[0], low[-1]).items() if v >= 1}
            if eff:
                L.append("  on a short C2: " + describe(name, low, eff).split(": ", 1)[-1])
    if r.get("interactions"):
        L += render_interactions(r["interactions"])
    L += ["", f"## Swept in {r['seconds']} s. Measures", ""] + [f"- {k}: {v}" for k, v in LABELS.items()]
    return "\n".join(L) + "\n"



# ---------------------------------------------------------------------------
# Effects: an amp or pedal learned the same way, with a guitar probe going in
# ---------------------------------------------------------------------------

class LV2Effect:
    """An LV2 plugin (Guitarix's pedals and amps, say), run over a file with lv2apply.

    Knobs are its input control ports, set as 0..1 across each port's own range so the
    sweep is the same as for a VST3. Toggles and the enable port are left alone.

    A plugin lv2apply can't run (an Atom port, or a worker it needs, like Guitarix's main
    amp gx_amp, which loads its tube and cabinet models on one) goes through Orphic's own
    small host instead, lv2host.c, built with the C compiler on first use."""

    def __init__(self, uri: str):
        import shutil
        import subprocess
        if not (shutil.which("lv2apply") and shutil.which("lv2info")):
            raise ValueError("LV2 effects need lv2apply and lv2info (lilv's tools)")
        info = subprocess.run(["lv2info", uri], capture_output=True, text=True, timeout=60).stdout
        if "Port 0" not in info:
            raise ValueError(f"no LV2 plugin {uri!r}")
        self.uri, self.name = uri, uri.rstrip("#_/").split("/")[-1].split("#")[0].strip("_")
        self.inputs, self.knobs = 0, {}
        for block in info.split("\tPort ")[1:]:
            get = lambda k: next((ln.split(":", 1)[1].strip() for ln in block.splitlines()
                                  if ln.strip().startswith(k + ":")), None)
            if "AudioPort" in block and "InputPort" in block:
                self.inputs += 1
            if "ControlPort" in block and "InputPort" in block and "toggled" not in block \
                    and "lv2core#enabled" not in block and get("Minimum") is not None:
                lo, hi, de = float(get("Minimum")), float(get("Maximum")), float(get("Default") or get("Minimum"))
                if hi > lo:
                    self.knobs[get("Symbol")] = (lo, hi, de, "integer" in block or "enumeration" in block)
        if not self.inputs:
            raise ValueError(f"{uri!r} takes no audio in")
        required = info.split("Required Features:", 1)[1].split("Optional Features:", 1)[0] \
            if "Required Features:" in info else ""
        self.own_host = "atom#AtomPort" in info or "worker#schedule" in required

    def raw_default(self, k):
        lo, hi, de, _ = self.knobs[k]
        return (de - lo) / (hi - lo)

    def value(self, k, raw):
        lo, hi, _, whole = self.knobs[k]
        v = lo + raw * (hi - lo)
        return round(v) if whole else v

    def shown(self, k, raw):
        return f"{self.value(k, raw):.3g}"

    def __call__(self, dry, settings):
        """Run with knobs as 0..1 across their ranges (the sweep)."""
        return self.run(dry, {k: self.value(k, raw) for k, raw in settings.items()})

    def run(self, dry, values, sr: int = 44100):
        """Run with knobs in the plugin's own units, as a map shows them (DRIVE 0.8, LEVEL -6)."""
        import subprocess
        import tempfile
        import numpy as np
        import soundfile as sf
        x = dry[:self.inputs] if dry.shape[0] >= self.inputs else np.vstack([dry[0]] * self.inputs)
        for k in values:
            if k not in self.knobs:
                raise ValueError(f"{self.name} has no knob {k!r} (knobs: {', '.join(self.knobs)})")
        if self.own_host:
            return self._run_own_host(x, values, sr)
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "in.wav", Path(t) / "out.wav"
            sf.write(src, x.T, sr, subtype="FLOAT")
            args = ["lv2apply", "-i", str(src), "-o", str(dst)]
            for k, v in values.items():
                lo, hi, _, _ = self.knobs[k]
                args += ["-c", k, repr(min(hi, max(lo, float(v))))]
            r = subprocess.run(args + [self.uri], capture_output=True, text=True, timeout=120)
            if r.returncode != 0 or not dst.exists():
                raise ValueError(f"lv2apply failed on {self.name}: {r.stderr.strip()[:200]}")
            y, _ = sf.read(dst, always_2d=True)
        return y.T

    def _run_own_host(self, x, values, sr):
        import subprocess
        import tempfile
        import numpy as np
        host = lv2host()
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "in.f32", Path(t) / "out.f32"
            np.ascontiguousarray(x.T, dtype="<f4").tofile(src)
            args = [str(host), self.uri, str(src), str(dst), str(x.shape[0]), str(sr)]
            for k, v in values.items():
                lo, hi, _, _ = self.knobs[k]
                args += ["-c", k, repr(min(hi, max(lo, float(v))))]
            r = subprocess.run(args, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not dst.exists():
                raise ValueError(f"Orphic's LV2 host failed on {self.name}: {r.stderr.strip()[-200:]}")
            y = np.fromfile(dst, dtype="<f4")
        frames = x.shape[1]
        if not frames or y.size % frames:
            raise ValueError(f"Orphic's LV2 host gave {self.name} a short output")
        return y.reshape(frames, y.size // frames).T.astype(np.float64)


def lv2host() -> Path:
    """Orphic's own LV2 host (lv2host.c), compiled once per version of its source into the
    user's cache. Needs a C compiler and lilv's headers (pkg-config lilv-0)."""
    import hashlib
    import os
    import shutil
    import subprocess
    src = Path(__file__).with_name("lv2host.c")
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "orphic"
    exe = cache / f"lv2host-{tag}"
    if exe.exists():
        return exe
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc or not shutil.which("pkg-config"):
        raise ValueError("this LV2 plugin needs Orphic's own host, which needs a C compiler and pkg-config")
    flags = subprocess.run(["pkg-config", "--cflags", "--libs", "lilv-0"], capture_output=True, text=True)
    if flags.returncode != 0:
        raise ValueError("this LV2 plugin needs Orphic's own host, which needs lilv's headers (pkg-config lilv-0)")
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / f".lv2host-{tag}.{os.getpid()}"
    r = subprocess.run([cc, "-O2", "-o", str(tmp), str(src)] + flags.stdout.split(), capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"couldn't build Orphic's LV2 host: {r.stderr.strip()[-300:]}")
    tmp.replace(exe)
    return exe


def _lv2_uri(effect: str) -> Optional[str]:
    """An LV2 URI, or lv2:NAME matched against what lv2ls lists (gx_bossds1, say)."""
    import subprocess
    if effect.startswith(("http://", "https://", "urn:")):
        return effect
    if not effect.startswith("lv2:"):
        return None
    want = effect[4:].lower()
    uris = subprocess.run(["lv2ls"], capture_output=True, text=True, timeout=60).stdout.split()
    hits = [u for u in uris if f"/{want}#" in u.lower() or f"/{want}_#" in u.lower()] or \
        [u for u in uris if want in u.lower()]
    if len(hits) != 1:
        raise ValueError(f"lv2:{want} matches {len(hits)} plugins" + (f": {', '.join(hits[:5])}" if hits else ""))
    return hits[0]


def map_effect(effect: str, source: Dict, out_dir: Path, steps: int = 7, top: int = 30, log=print) -> Dict:
    """Sweep each knob of an effect, one at a time from its defaults, with the same guitar
    probe (tone.py) going in, and say what each does to the tone. A VST3 by name or path,
    or an LV2 plugin by URI or lv2:NAME (run through lv2apply)."""
    import numpy as np
    from . import tone as T
    from .song import EFFECTS, PLUGIN_DIRS
    t0 = time.time()
    uri = _lv2_uri(effect)
    if uri:
        lv2 = LV2Effect(uri)
        label = lv2.name
        names = [k for k in lv2.knobs if not any(w in k.lower() for w in SKIP_WORDS)]
        defaults = {k: lv2.raw_default(k) for k in names}
        dry = T.render_probe(source, [])

        def run(settings):
            a = lv2(dry, {**defaults, **settings})
            a = np.vstack([a, a]) if a.shape[0] == 1 else a
            return T.measure_tone(a.astype(np.float64))

        def shown(name, v):
            return lv2.shown(name, v)
    else:
        from pedalboard import load_plugin
        path = effect if Path(effect).exists() else next(
            (str(Path(d) / EFFECTS.get(effect.lower(), effect)) for d in PLUGIN_DIRS
             if (Path(d) / EFFECTS.get(effect.lower(), effect)).exists()), None)
        if not path:
            raise ValueError(f"no effect {effect!r}")
        label = Path(path).name
        dry = T.render_probe(source, [])
        fx = load_plugin(path)
        params = {k: p for k, p in fx.parameters.items() if not any(w in k.lower() for w in SKIP_WORDS)}
        names = list(params)
        defaults = {k: p.raw_value for k, p in params.items()}
        mono = []

        def run(settings):
            for k, v in defaults.items():
                params[k].raw_value = v
            for k, v in settings.items():
                params[k].raw_value = v
            x = dry[:1] if mono else dry
            try:
                a = fx(np.ascontiguousarray(x.astype(np.float32)), 44100, reset=True)
            except ValueError as e:
                if mono or "channel" not in str(e):
                    raise
                mono.append(True)   # a mono plugin (ZamTube): one channel in, the same out both sides
                a = fx(np.ascontiguousarray(dry[:1].astype(np.float32)), 44100, reset=True)
            a = np.vstack([a, a]) if a.shape[0] == 1 else a
            return T.measure_tone(a.astype(np.float64))

        def shown(name, v):
            params[name].raw_value = float(v)
            return params[name].string_value

    base = run({})
    moved = {}
    for name in names:
        eff = []
        for v in (0.0, 1.0):
            if abs(v - defaults[name]) < 1e-6:
                continue
            eff += [d for d in T.differences(base, run({name: v})) if not d.startswith("no clear")]
        if eff:
            moved[name] = len(eff)
    ranked = sorted(moved, key=lambda k: -moved[k])[:top]
    log(f"{label}: {len(names)} knobs, {len(moved)} change the tone; sweeping {len(ranked)}")
    swept = {}
    for name in ranked:
        rows = []
        for v in np.linspace(0, 1, steps):
            m = run({name: float(v)})
            rows.append({"raw": round(float(v), 3), "shown": shown(name, float(v)), **m})
        swept[name] = rows
    lines = [f"# {label}: what each knob does to a guitar", "",
             f"Monochord (orphic) with the tone probe ({', '.join(T.PROBE)}, chugs) from {source}. "
             f"{len(moved)} of {len(names)} knobs change the tone from the defaults. Each line: lowest setting to "
             "highest.", "", "## Default", "", ", ".join(T.words(base)), ""]
    for name, rows in swept.items():
        a_, b_ = rows[0], rows[-1]
        ch = [d for d in T.differences(a_, b_) if not d.startswith("no clear")][:4]
        lines.append(f"- **{name}** [{a_['shown']} … {b_['shown']}]: " + "; ".join(ch))
        lines.append(f"  at lowest: {', '.join(T.words(a_))}; at highest: {', '.join(T.words(b_))}")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"effect": label, **({"lv2": uri} if uri else {}), "source": source, "knobs": len(names),
              "changes_tone": len(moved),
              "base": base, "swept": swept, "seconds": round(time.time() - t0, 1)}
    (out_dir / "map.json").write_text(json.dumps(result, indent=1, default=float))
    (out_dir / "map.md").write_text("\n".join(lines) + "\n")
    log(f"  done in {result['seconds']}s -> {out_dir}")
    return result
