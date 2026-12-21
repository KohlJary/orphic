"""orphic monochord <plugin.vst3> [-o DIR] [--top N] [--steps N] [--interactions [--budget N]]"""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orphic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("monochord", help="map a synth by sweeping its knobs")
    m.add_argument("plugin", help="a VST3 synth (path), or an LV2 instrument by URI or lv2:NAME (amsynth, helm)")
    m.add_argument("-o", "--out")
    m.add_argument("--top", type=int, default=60)
    m.add_argument("--steps", type=int, default=7)
    m.add_argument("--interactions", action="store_true",
                   help="on a synth already mapped into -o: find knobs that only work with a switch on")
    m.add_argument("--budget", type=int, default=4000, help="--interactions: the most renders to spend")
    m.add_argument("--patch", help="start from this patch instead of the default (LV2: a Helm .helm file or an "
                                   "amsynth .bank with --preset; VST3: a Surge .fxp or a .vstpreset, or a "
                                   "folder of them with --preset)")
    m.add_argument("--preset", help="--patch: which preset of a bank, or which patch in a folder, by name")
    r = sub.add_parser("render", help="render a song file, and (with --listen) hear it back")
    r.add_argument("song")
    r.add_argument("-o", "--out")
    r.add_argument("--listen", action="store_true", help="listen back to the render with Acousmatic")
    n = sub.add_parser("noodle", help="play a riff quickly and hear it back")
    n.add_argument("--instrument", required=True, help='JSON, e.g. {"synth": "nekobi", "params": {"cutoff": 40}}')
    n.add_argument("--phrase", required=True, help='bars in song notation, or JSON drum grid for a kit')
    n.add_argument("--tempo", type=float, default=100)
    n.add_argument("--loops", type=int, default=2)
    n.add_argument("-o", "--out")
    t = sub.add_parser("tone", help="put a guitar source and rig through the tone probe, measured")
    t.add_argument("--instrument", default='{"synth": "kars"}')
    t.add_argument("--chain", default=None, help="JSON effects chain (else the instrument's fx/rig)")
    t.add_argument("-o", "--out")
    t.add_argument("--previous", help="JSON file with an earlier tone, to say what changed")
    t.add_argument("--against", help="a record's guitar stem (audio): how this tone differs, and which mapped knobs move it closer")
    me = sub.add_parser("map-effect", help="map an effect's knobs with a guitar going in")
    me.add_argument("effect")
    me.add_argument("--source", default='{"synth": "kars"}')
    me.add_argument("-o", "--out")
    c = sub.add_parser("clip", help="write, read or import a MIDI clip in a project's clips/ folder")
    c.add_argument("op", choices=["write", "read", "list", "import", "engrave"])
    c.add_argument("name", nargs="?")
    c.add_argument("--dir", required=True, help="the project folder (clips live in DIR/clips)")
    c.add_argument("--riff", help="song notation")
    c.add_argument("--notes", help="JSON list of notes: bar, beat, pitch, len, vel, pm")
    c.add_argument("--meter", type=int, default=4)
    c.add_argument("--bars", help="read/engrave: a bar or range, like 3 or 1-4; write: rewrite only those "
                                  "bars of the clip, the new part written from its own bar 1")
    c.add_argument("--file", help="import: a .mid file")
    c.add_argument("--track", help="import: one named track of it")
    rp = sub.add_parser("reaper", help="build a song as a Reaper session (session.rpp) and render it")
    rp.add_argument("song")
    rp.add_argument("-o", "--out", required=True)
    cc = sub.add_parser("check-chain", help="check an effects chain before saving it as a rig")
    cc.add_argument("--chain", required=True)
    au = sub.add_parser("audition", help="hear one section in its place in the song, without rendering the song")
    au.add_argument("song")
    au.add_argument("section")
    au.add_argument("--time", type=int, default=1, help="which time the section comes around (default the 1st)")
    au.add_argument("--repeat", type=int, default=1, help="play it this many times over, to hear it worn in")
    au.add_argument("--swap", help='JSON: parts to play differently just this once, {"bass": "E2/1 ...", "hold": 2}')
    au.add_argument("-o", "--out", required=True)
    au.add_argument("--listen", action="store_true")
    sp = sub.add_parser("spaces", help="the rooms a part can play in: list them, or save one of your own")
    sp.add_argument("op", choices=["list", "save"])
    sp.add_argument("name", nargs="?")
    sp.add_argument("--says", help="save: what room it is, in your words")
    sp.add_argument("--numbers", help='save: JSON, like {"size": 0.8, "walls_ms": 40}; anything left out comes from '
                                      'the built-in of the same name, or else from room')
    vo = sub.add_parser("vocal", help="measure a vocal take: dry, through a chain, against a reference (vocal.py)")
    vo.add_argument("take", help="the vocal (audio)")
    vo.add_argument("--chain", help="JSON: effects in order, like a rig's (EQ, deesser, compressor, reverb...)")
    vo.add_argument("--against", help="a reference vocal stem (audio), Acousmatic's lead stem, say")
    vo.add_argument("--out", help="with --chain: where to write the take through it (WAV)")
    bo = sub.add_parser("booth", help="the booth: a guide from a brief, and takes scored against it (booth.py)")
    bo.add_argument("op", choices=["guide", "lyrics", "score", "comp"])
    bo.add_argument("brief", help="the brief (YAML or JSON): style, bpm, lines with delivery, words, notes")
    bo.add_argument("--voice", help="guide: the Piper voice (.onnx) that sings the guide")
    bo.add_argument("--out", help="guide/comp: where to write the WAV")
    bo.add_argument("--takes", nargs="*", default=[], help="score/comp: the take WAVs, in order")
    bo.add_argument("--picks", help='comp: JSON {bar: take index}; "best" takes each bar from the take that hit '
                                    'most of it')
    bo.add_argument("--no-isolate", action="store_true", help="score: don't pull the lead out of the mix first")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)
    if a.cmd == "vocal":
        import json
        from .song import SongError
        from .vocal import run as vocal_run
        try:
            print(json.dumps(vocal_run(a.take, json.loads(a.chain) if a.chain else None, a.against, a.out)))
        except (SongError, ValueError, OSError) as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"})); sys.exit(2)
        return
    if a.cmd == "booth":
        import json
        from . import booth
        try:
            brief = booth.load(a.brief)
            if a.op == "lyrics":
                print(json.dumps({"lyrics": booth.lyrics(brief), "style": brief.style}))
            elif a.op == "guide":
                import soundfile as sf
                if not a.voice or not a.out:
                    raise ValueError("guide needs --voice and --out")
                y, sr = booth.guide(brief, a.voice)
                sf.write(a.out, y, sr)
                print(json.dumps({"guide": a.out, "seconds": round(len(y) / sr, 2), "notes": len(brief.notes)}))
            elif a.op == "score":
                out = []
                for t in a.takes:
                    y, sr = booth.read_audio(t)
                    r = booth.score(brief, y, sr, isolate=not a.no_isolate)
                    out.append({"take": t, **r, "misses": booth.misses(r)})
                print(json.dumps({"takes": out}))
            else:
                import soundfile as sf
                if not a.takes or not a.out:
                    raise ValueError("comp needs --takes and --out")
                audio = [booth.read_audio(t) for t in a.takes]
                sr = audio[0][1]
                if any(r != sr for _, r in audio):
                    raise ValueError("comp needs takes at one sample rate")
                if a.picks == "best":
                    picks = booth.best_bars([booth.score(brief, y, r) for y, r in audio])
                else:
                    picks = {int(k): int(v) for k, v in json.loads(a.picks or "{}").items()}
                y = booth.comp(brief, [y for y, _ in audio], sr, picks)
                sf.write(a.out, y.T, sr)
                print(json.dumps({"comp": a.out, "picks": picks}))
        except (ValueError, OSError) as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        return
    if a.cmd == "check-chain":
        import json
        from .song import SongError, check_chain
        try:
            check_chain(json.loads(a.chain))
            print(json.dumps({"ok": True}))
        except (SongError, ValueError) as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        return
    if a.cmd == "spaces":
        import json
        from . import spaces as S
        try:
            if a.op == "list":
                print(json.dumps({"spaces": S.listing()}, indent=1))
            else:
                print(json.dumps(S.save_space(a.name or "", a.says or "", json.loads(a.numbers or "{}")), indent=1))
        except (S.SpaceError, ValueError) as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        return
    if a.cmd == "audition":
        import json
        from .audition import audition
        from .song import SongError
        out = Path(a.out)
        try:
            res = audition(Path(a.song), out, a.section, a.time, a.repeat, json.loads(a.swap) if a.swap else None, log=log)
        except SongError as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"})); sys.exit(2)
        if a.listen:
            from acousmatic.listen import listen
            listen(out / "render.wav", out / "listening", engrave=False, offline=True, log=log)
            res["listening_record"] = str(out / "listening" / "record.md")
        print(json.dumps(res, indent=1, default=float))
        return
    if a.cmd == "reaper":
        import json
        from .reaper import ReaperError, build
        from .song import SongError
        try:
            print(json.dumps(build(Path(a.song), Path(a.out), log=log), default=float))
        except (SongError, ReaperError) as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"})); sys.exit(2)
        return
    if a.cmd == "clip":
        import json
        import re as _re
        from . import clip as C
        folder = Path(a.dir) / "clips"
        try:
            if a.op == "list":
                out = []
                for p in sorted(folder.glob("*.mid")):
                    n = C.load(p)
                    out.append({"clip": p.stem, "bars": C.bars_of(n, a.meter), "notes": len(n)})
                print(json.dumps({"clips": out})); return
            name = _re.sub(r"[^a-z0-9_-]+", "-", (a.name or "").lower()).strip("-")
            if not name:
                raise C.ClipError("a clip needs a name")
            path = folder / f"{name}.mid"
            if a.op == "write":
                if a.riff and a.riff.strip().startswith("{"):
                    notes = C.from_grid(json.loads(a.riff), a.meter)   # a drum grid
                elif a.riff:
                    notes = C.from_notation(a.riff, a.meter)
                elif a.notes:
                    notes = C.from_notes(json.loads(a.notes), a.meter)
                else:
                    raise C.ClipError("write needs a riff (notation) or notes")
                if a.bars:
                    if not path.exists():
                        raise C.ClipError(f"no clip {name!r} to edit; write it whole first")
                    first, last = C.bar_range(a.bars)
                    notes = C.replace_bars(C.load(path), notes, first, last, a.meter)
                if not notes:
                    raise C.ClipError("that clip has no notes")
                C.save(notes, path, a.meter)
            elif a.op == "import":
                if not a.file:
                    raise C.ClipError("import needs a .mid file")
                notes = C.load(Path(a.file), a.track)
                if not notes:
                    raise C.ClipError("no notes in that file" + (f" on track {a.track!r}" if a.track else ""))
                C.save(notes, path, a.meter)
            elif not path.exists():
                raise C.ClipError(f"no clip {name!r}")
            notes = C.load(path)
            nb = C.bars_of(notes, a.meter)
            first, last = 1, nb
            if a.bars:
                m = _re.match(r"^(\d+)(?:-(\d+))?$", a.bars.strip())
                if m:
                    first = int(m.group(1)); last = int(m.group(2) or m.group(1))
            if a.op == "engrave":
                from .engrave import engrave
                rep = engrave(notes, a.meter, Path(a.dir) / "clips" / "engraved", name, first,
                              last if a.bars else None)
                print(json.dumps({"clip": name, **rep, "dir": str(Path(a.dir) / "clips" / "engraved")}))
                return
            if a.op == "write" and a.bars:
                first, last = C.bar_range(a.bars)
                last = min(last, nb)
            elif a.op != "read":
                first, last = 1, min(nb, 4)
            print(json.dumps({"clip": name, "file": str(path), "bars": nb, "notes": len(notes),
                              **({"edited": f"bars {a.bars}"} if a.op == "write" and a.bars else {}),
                              "roll": C.roll(notes, a.meter, first, last),
                              "as_notation": C.to_notation(notes, a.meter),
                              "use_it": f"in a song section: <instrument>: {{clip: {name}}}"}))
        except (C.ClipError, ValueError) as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        return
    if a.cmd == "tone":
        import json
        import soundfile as sf
        from .song import SongError
        from .tone import tone
        try:
            rep, audio = tone(json.loads(a.instrument), json.loads(a.chain) if a.chain else None)
        except SongError as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"})); sys.exit(2)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            sf.write(Path(a.out) / "render.wav", audio.T, 44100, subtype="PCM_24")
            rep["audio"] = str(Path(a.out) / "render.wav")
        if a.previous and Path(a.previous).exists():
            from .tone import differences
            rep["since_last_try"] = differences(json.loads(Path(a.previous).read_text()), rep["tone"])
        if a.against:
            from .song import resolve_chain
            from .tone_match import against
            try:
                chain = json.loads(a.chain) if a.chain else resolve_chain(json.loads(a.instrument))
                rep["against"] = against(rep["tone"], a.against, chain)
            except (OSError, ValueError, RuntimeError) as e:
                rep["against"] = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(rep, default=float))
        return
    if a.cmd == "map-effect":
        import json
        from .monochord import map_effect
        stem = (a.effect[4:] if a.effect.startswith("lv2:") else
                a.effect.rstrip("#_/").split("/")[-1].split("#")[0].strip("_") if "://" in a.effect else
                Path(a.effect).stem)
        out = Path(a.out) if a.out else Path("maps") / stem
        map_effect(a.effect, json.loads(a.source), out, log=log)
        return
    if a.cmd == "noodle":
        import json
        from .noodle import noodle
        from .song import SongError
        try:
            phrase = json.loads(a.phrase) if a.phrase.strip().startswith("{") else a.phrase
            res = noodle(json.loads(a.instrument), phrase, a.tempo, a.loops, out_dir=Path(a.out) if a.out else None)
        except SongError as e:
            print(json.dumps({"error": str(e)})); sys.exit(2)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"})); sys.exit(2)
        print(json.dumps(res, default=float))
        return
    if a.cmd == "monochord":
        from .monochord import add_interactions, map_synth
        import re
        stem = a.plugin[4:] if a.plugin.startswith("lv2:") else Path(a.plugin).stem
        if a.patch:
            stem += "@" + re.sub(r"[^a-z0-9]+", "-", (a.preset or Path(a.patch).stem).lower()).strip("-")
        out = Path(a.out) if a.out else Path("maps") / stem
        if a.interactions:
            add_interactions(a.plugin, out, steps=a.steps, budget=a.budget, log=log)
        else:
            map_synth(a.plugin, out, steps=a.steps, top=a.top, log=log, patch_file=a.patch, preset=a.preset)
    elif a.cmd == "render":
        import json
        from .song import SongError, render
        out = Path(a.out) if a.out else Path("renders") / Path(a.song).stem
        if a.listen:   # check before the render, not after it
            try:
                import acousmatic.listen  # noqa: F401
            except ImportError:
                print(json.dumps({"error": "--listen needs Acousmatic: "
                                  "pip install git+https://github.com/KohlJary/acousmatic"}))
                sys.exit(2)
        try:
            res = render(Path(a.song), out, log=log)
        except SongError as e:
            print(json.dumps({"error": str(e)}))
            sys.exit(2)
        except Exception as e:   # a YAML mistake, a missing file
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
            sys.exit(2)
        if a.listen:
            from acousmatic.listen import listen
            listen(out / "render.wav", out / "listening", engrave=False, offline=True, log=log)
            res["listening_record"] = str(out / "listening" / "record.md")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
