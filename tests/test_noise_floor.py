"""A patch that isn't the same twice (Plans 35ca212d): Surge's default flips its resonant peak
between two readings from one render to the next, and before the noise floor every knob was
credited with the flip (765 of 766). Screening now counts a change only past what the untouched
patch does by itself, and only when a second render at the same setting shows it too."""
import itertools

from orphic import monochord


class FlippySynth:
    """Readings, not audio (measure is patched to pass them through). Every third render, the
    resonant peak reads an octave up; `cutoff` really moves the brightness; `dead` does nothing."""

    def __init__(self, flip_every=3):
        self.params = {"cutoff": None, "dead": None, "also_dead": None}
        self.defaults = {k: 0.5 for k in self.params}
        self.n = itertools.count()
        self.flip_every = flip_every

    def render(self, probe, settings=None):
        settings = settings or {}
        flip = next(self.n) % self.flip_every == self.flip_every - 1
        bright = {0.0: 500.0, 1.0: 4000.0}.get(settings.get("cutoff"), 1000.0)
        return {"level_db": -20.0, "brightness_hz": bright, "peak_hz": 800.0 if flip else 400.0}


def _screen(monkeypatch, synth):
    monkeypatch.setattr(monochord, "measure", lambda reading, hold: reading)
    return monochord.screen(synth, log=lambda *a: None)


def test_a_flipping_reading_doesnt_credit_every_knob(monkeypatch):
    sc = _screen(monkeypatch, FlippySynth())
    assert set(sc["moved"]) == {"cutoff"}
    assert "brightness_hz" in sc["moved"]["cutoff"] and "peak_hz" not in sc["moved"]["cutoff"]
    assert "peak_hz" in sc["noise_floor"]


def test_one_stray_render_isnt_enough(monkeypatch):
    # flips too rarely for the repeats to see it: the second render is what catches it
    monkeypatch.setattr(monochord, "REPEATS", 1)
    sc = _screen(monkeypatch, FlippySynth(flip_every=5))
    assert "peak_hz" not in sc["noise_floor"]
    assert set(sc["moved"]) == {"cutoff"}


def test_a_steady_patch_has_no_floor(monkeypatch):
    sc = _screen(monkeypatch, FlippySynth(flip_every=10 ** 9))
    assert sc["noise_floor"] == {} and set(sc["moved"]) == {"cutoff"}
