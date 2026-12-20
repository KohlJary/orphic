"""Badly written songs get a plain SongError, never a Python one, and nothing is dropped without a word."""
import pytest

from orphic import song as S
from orphic.song import SongError, parse


def one(part="E2/1 G2/1 A2/1 B2/1", **top):
    s = {"tempo": 100, "instruments": {"bass": {"gm": 34}}, "sections": {"a": {"bars": 1, "bass": part}}}
    s.update(top)
    return s


@pytest.mark.parametrize("tempo", [0, -120, 100000, float("inf")])
def test_tempo_must_be_positive_and_playable(tempo):
    with pytest.raises(SongError, match="tempo"):
        parse(one(tempo=tempo))


@pytest.mark.parametrize("part", ["B9/4", "C-2/4"])
def test_note_outside_midi_range_is_a_song_error(part):
    with pytest.raises(SongError):
        parse(one(part))


@pytest.mark.parametrize("part", ["C4/-2", "C4/0"])
def test_negative_or_zero_length_is_a_song_error(part):
    with pytest.raises(SongError, match="more than 0 beats"):
        parse(one(part))


def test_flat_and_sharp_signs_read_as_b_and_hash():
    tracks, _, _ = parse(one("E♭4/2 F♯4/2"))
    assert [e.midi for e in tracks["bass"].events] == [63, 66]


def test_more_bars_written_than_the_section_has_says_so():
    parse(one("E2/4 | G2/4 | A2/4 | B2/4", sections={"a": {"bars": 2, "bass": "E2/4 | G2/4 | A2/4 | B2/4"}}))
    assert S.UNPLAYED_BARS and "bars 3-4 don't play" in S.UNPLAYED_BARS[0]
    parse(one())
    assert S.UNPLAYED_BARS == []


def test_a_fractional_meter_and_an_empty_song_are_song_errors():
    with pytest.raises(SongError, match="meter"):
        parse(one(meter=2.5))
    with pytest.raises(SongError, match="at least one section"):
        parse({"tempo": 100, "instruments": {}, "sections": {}})


def test_the_eq_built_ins_cut_and_lift_where_they_say():
    import numpy as np
    from orphic.song import SR, apply_fx, check_chain, SongError

    t = np.arange(SR) / SR
    tone = np.vstack([np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 4000 * t)] * 2).astype(np.float32) * 0.2

    def level(y, f):
        spec = np.abs(np.fft.rfft(y[0]))
        return spec[int(f)]                                    # 1 s of audio: bin k is k Hz

    for fx in ({"builtin": "peak", "cutoff_frequency_hz": 300, "gain_db": -12, "q": 1.0},
               {"builtin": "highshelf", "cutoff_frequency_hz": 2000, "gain_db": 6},
               {"builtin": "lowshelf", "cutoff_frequency_hz": 500, "gain_db": -6}):
        check_chain([fx])
    cut = apply_fx(tone, [{"builtin": "peak", "cutoff_frequency_hz": 300, "gain_db": -12, "q": 1.0}])
    assert level(cut, 300) < 0.35 * level(tone, 300) and level(cut, 4000) > 0.9 * level(tone, 4000)
    lift = apply_fx(tone, [{"builtin": "highshelf", "cutoff_frequency_hz": 2000, "gain_db": 6}])
    assert level(lift, 4000) > 1.7 * level(tone, 4000) and level(lift, 300) < 1.1 * level(tone, 300)
    with pytest.raises(SongError, match="EQ: peak"):
        check_chain([{"builtin": "parametric"}])
