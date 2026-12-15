"""Engraving: a clip she wrote, as sheet music she can look at.

The clip's own notes (not a transcription of audio) go to music21, then MusicXML,
then LilyPond, which draws the page as a PNG. Overlapping notes become chords,
split and tied where they overlap, and empty beats become rests, so what's on
the page is what plays. The clef is picked from the notes.

What this can't do yet: a drum clip is drawn as its General MIDI pitches on a
staff, not on a drum staff, and palm mutes aren't marked. Both are said in the
output when they apply.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from .clip import ClipError, Note, bars_of

MAX_BARS = 32


def _stream(notes: List[Note], meter: int, title: str, total: float):
    from music21 import chord, clef, metadata, meter as m21meter, note as m21note, stream

    part = stream.Part()
    part.insert(0, m21meter.TimeSignature(f"{meter}/4"))
    flat = stream.Stream()
    for n in notes:
        x = m21note.Note(n.midi)
        x.quarterLength = n.length
        flat.insert(n.start, x)
    merged = flat.chordify()
    for el in merged.notesAndRests:
        if isinstance(el, (m21note.Note, chord.Chord)):
            part.insert(el.offset, el)
    part.insert(0, clef.bestClef(part, recurse=True))
    # silence is drawn as rests, through to the end of the last bar
    part.makeRests(fillGaps=True, inPlace=True, refStreamOrTimeRange=(0.0, float(total)))
    part = part.makeNotation()
    part.partName = ""
    score = stream.Score()
    md = metadata.Metadata()
    md.title = title
    score.insert(0, md)
    score.insert(0, part)
    return score


def engrave(notes: List[Note], meter: int, out_dir: Path, name: str,
            first: int = 1, last: Optional[int] = None) -> Dict:
    """Engrave bars first..last of a clip into out_dir/<name>.png (one PNG per page)."""
    if not (shutil.which("musicxml2ly") and shutil.which("lilypond")):
        raise ClipError("engraving needs LilyPond (musicxml2ly and lilypond) on this machine")
    nb = bars_of(notes, meter)
    last = min(last or nb, nb)
    if first < 1 or first > last:
        raise ClipError(f"bars run from 1 to {nb}")
    if last - first + 1 > MAX_BARS:
        raise ClipError(f"at most {MAX_BARS} bars on one page; ask for a range")
    lo, hi = (first - 1) * meter, last * meter
    picked = []
    for n in notes:
        if n.start >= hi or n.start + n.length <= lo:
            continue
        start = max(n.start, lo)
        end = min(n.start + n.length, hi)
        picked.append(Note(start - lo, end - start, n.midi, n.vel, n.pm))
    if not picked:
        raise ClipError(f"bars {first}-{last} are silent")
    title = name if (first, last) == (1, nb) else f"{name}, bars {first}-{last}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{name}*.png"):
        old.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        xml = t / "clip.musicxml"
        _stream(picked, meter, title, hi - lo).write("musicxml", fp=str(xml))
        ly = t / "clip.ly"
        subprocess.run(["musicxml2ly", "--no-beaming", "-o", str(ly), str(xml)], capture_output=True, timeout=120)
        if not ly.exists():
            raise ClipError("LilyPond couldn't read the score")
        # no tagline; -dcrop draws just the music, not a mostly empty page
        text = re.sub(r"^\s*(subtitle|composer)\s*=.*$", "", ly.read_text(), flags=re.M)
        ly.write_text(text + "\n\\header { tagline = ##f }\n")
        subprocess.run(["lilypond", "--png", "-dcrop", "-dresolution=110", "-o", str(t / name), str(ly)],
                       capture_output=True, timeout=300, cwd=t)
        crops = sorted(t.glob(f"{name}*.cropped.png")) or sorted(t.glob(f"{name}*.png"))
        for i, c in enumerate(crops):
            shutil.copy(c, out_dir / (f"{name}.png" if len(crops) == 1 else f"{name}-{i + 1}.png"))
    pages = sorted(p.name for p in out_dir.glob(f"{name}*.png"))
    if not pages:
        raise ClipError("LilyPond didn't draw a page")
    from .song import DRUM_NOTES
    caveats = []
    if notes and all(n.midi in set(DRUM_NOTES.values()) and n.length == 0.25 for n in notes):
        caveats.append("this looks like a drum clip: it's drawn as its General MIDI pitches, not on a drum staff")
    if any(n.pm for n in picked):
        caveats.append("palm mutes aren't marked on the page")
    return {"bars": [first, last], "of": nb, "pages": pages, "notes_on_page": len(picked),
            **({"caveats": caveats} if caveats else {})}
