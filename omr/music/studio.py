"""The music studio: everything the system can make from a score, in one call.

    python -m omr.music.studio corpus:bach/bwv66.6 --style romantic --harmonize piano --out output/studio/bwv66
    python -m omr.music.studio my_score.musicxml --perform "dreamy and slow, like Debussy" --reduction --minus-one
    python -m omr.music.studio score.musicxml --learn-style my_playing.mid --out output/studio/mine
"""
from __future__ import annotations

import json
import os
import re
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .midi import Score


@dataclass
class StudioOptions:
    style: Optional[str] = None
    humanize: float = 0.0
    audio_style: Optional[str] = None
    reverb: float = 0.25                   # wet mix 0..1
    learn_from: Optional[str] = None
    analysis: bool = True
    player: bool = True
    stems: bool = True
    minus_one: bool = False
    count_in: int = 1
    audio: bool = True
    soundfont: str = ""
    musicxml: bool = True
    embellish: float = 0.0
    embellish_style: Optional[str] = None
    harmonize: Optional[str] = None
    reduction: bool = False
    transpose: List[Tuple[int, str]] = field(default_factory=list)   # (part index, target instrument)
    seed: int = 0


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "part"


STYLE_FOR_EMBELLISH = {"baroque": "baroque", "classical": "classical", "romantic": "romantic", "jazz": "jazz",
                       "impressionist": "romantic", "cinematic": "romantic", "lullaby": "classical", "march": "classical",
                       "chamber": "classical", "natural": "classical", "literal": "classical"}


def produce(score: Score, out_prefix: str, opts: Optional[StudioOptions] = None,
            rendered: Optional[Dict] = None) -> Tuple[Dict, Dict]:
    """Write all requested outputs; returns (files, report); stage failures go to ``files``."""
    from .analysis import analyze
    from .performance import PerformanceProfile, get_profile, humanize_profile, learn_profile, perform
    from .timeline import build_timeline, literal_performance, stem_groups, write_performance_midi

    opts = opts or StudioOptions()
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    files: Dict[str, object] = {}
    report: Dict[str, object] = {}
    tl = build_timeline(score)
    an = None
    if (opts.analysis or opts.style or opts.audio_style or opts.humanize > 0 or opts.learn_from or opts.player or opts.embellish
            or opts.harmonize):
        try:
            an = analyze(tl)
        except Exception as e:
            files["analysis_error"] = f"{type(e).__name__}: {e}"
    profile: Optional[PerformanceProfile] = None
    notes: List[str] = []
    if opts.learn_from:
        try:
            profile, rep = learn_profile(tl, opts.learn_from, analysis=an, name=f"learned:{os.path.basename(opts.learn_from)}")
            report["learned"] = {k: v for k, v in rep.items() if k != "profile"}
        except Exception as e:
            files["learn_error"] = f"{type(e).__name__}: {e}"
    if profile is None and opts.style:
        from .performance import STYLES, profile_from_text
        spec = str(opts.style)
        if spec.lower() in STYLES or spec.endswith(".json"):
            profile = get_profile(spec)
        else:
            profile, notes = profile_from_text(spec)
    if profile is None and opts.humanize > 0:
        profile = humanize_profile(opts.humanize)
    try:
        perf = perform(tl, profile, analysis=an) if (profile is not None and an is not None) else literal_performance(tl)
    except Exception as e:
        files["performance_error"] = f"{type(e).__name__}: {e}"
        perf = literal_performance(tl)
    report["performance"] = perf.report or {"profile": perf.profile_name}
    if notes:
        report["performance"]["interpretation"] = notes
    if profile is not None:
        files["profile"] = profile.save(out_prefix + "_profile.json")
    aperf = perf
    if opts.audio_style and an is not None:
        try:
            aperf = perform(tl, get_profile(opts.audio_style), analysis=an)
        except Exception as e:
            files["audio_performance_error"] = f"{type(e).__name__}: {e}"
            aperf = perf
    if aperf is not perf:
        report["midi_performance"] = {"profile": perf.profile_name}
        report["performance"] = aperf.report or {"profile": aperf.profile_name}
    if rendered is not None:
        rendered["timeline"], rendered["performance"] = tl, aperf
    files["midi"] = write_performance_midi(tl, perf, out_prefix + ".mid", title=score.title)
    audio_midi = files["midi"]
    if aperf is not perf:
        audio_midi = files["audio_midi"] = write_performance_midi(tl, aperf, out_prefix + "_audio.mid", title=score.title)
    groups = stem_groups(tl)
    if opts.stems and len(groups) > 1:
        stems = []
        for name, members in groups:
            fn = f"{out_prefix}_part{members[0] + 1}_{_safe(name)}.mid"
            stems.append(write_performance_midi(tl, perf, fn, parts=members, title=f"{score.title} - {name}"))
        files["part_midis"] = stems
    if opts.minus_one and len(groups) > 1:
        mo = []
        for name, members in groups:
            others = [i for i in range(len(tl.parts)) if i not in members]
            fn = f"{out_prefix}_minus_{_safe(name)}.mid"
            mo.append(write_performance_midi(tl, perf, fn, parts=others, title=f"{score.title} - without {name}",
                                             count_in=opts.count_in))
        files["minus_one"] = mo
    if opts.audio:
        try:
            from .audio import render_best
            wav, engine = render_best(score, audio_midi, out_prefix + ".wav", opts.soundfont, reverb=opts.reverb)
            files["wav"], files["audio_engine"] = wav, engine
            report["audio"] = {"profile": aperf.profile_name, "reverb": float(opts.reverb), "engine": engine}
        except Exception as e:
            files["audio_error"] = f"{type(e).__name__}: {e}"
    if opts.musicxml:
        try:
            from .musicxml import write_musicxml
            files["musicxml"] = write_musicxml(score, out_prefix + ".musicxml")
        except Exception as e:
            files["musicxml_error"] = f"{type(e).__name__}: {e}"
    if an is not None and opts.analysis:
        try:
            md = an.to_markdown()
            with open(out_prefix + "_analysis.md", "w", encoding="utf-8") as f:
                f.write(md + "\n")
            with open(out_prefix + "_analysis.json", "w", encoding="utf-8") as f:
                json.dump(an.to_dict(), f, indent=1)
            files["analysis"] = out_prefix + "_analysis.md"
            files["analysis_json"] = out_prefix + "_analysis.json"
            report["analysis"] = {"key": an.key.name, "phrases": len(an.phrases), "cadences": [c.kind for c in an.cadences],
                                  "modulations": [k.name for _, k in an.modulations()], "warnings": len(an.warnings)}
            report["analysis_markdown"] = md
        except Exception as e:
            files["analysis_error"] = f"{type(e).__name__}: {e}"
    if an is not None and opts.player:
        try:
            from .player import write_player
            files["player"] = write_player(score, out_prefix + "_player.html", audio_path=files.get("wav"),
                                           performance=aperf, timeline=tl, analysis=an)
        except Exception as e:
            files["player_error"] = f"{type(e).__name__}: {e}"
    if (opts.embellish > 0 or opts.harmonize) and score.parts:
        try:
            from .arrange import embellish, harmonize
            arr = score
            arr_rep: Dict[str, object] = {}
            if opts.embellish > 0:
                base = (profile.base_style or profile.name) if profile is not None else "classical"
                est = opts.embellish_style or STYLE_FOR_EMBELLISH.get(base.split(":")[0], "classical")
                arr, applied = embellish(arr, None, est, opts.embellish, seed=opts.seed, analysis=an)
                arr_rep["embellishments"] = applied
                arr_rep["embellish_style"] = est
            if opts.harmonize:
                arr, hrep = harmonize(arr, None, opts.harmonize)
                arr_rep["harmony"] = hrep
            arr.title = score.title + " (AI arrangement)"
            atl = build_timeline(arr)
            aan = analyze(atl)
            aperf = perform(atl, profile, analysis=aan) if profile is not None else perform(atl, "natural", analysis=aan)
            files["arranged_midi"] = write_performance_midi(atl, aperf, out_prefix + "_arranged.mid", title=arr.title)
            from .musicxml import write_musicxml
            files["arranged_musicxml"] = write_musicxml(arr, out_prefix + "_arranged.musicxml")
            if opts.audio:
                from .audio import render_best
                files["arranged_wav"], _ = render_best(arr, files["arranged_midi"], out_prefix + "_arranged.wav", opts.soundfont,
                                                       reverb=opts.reverb)
            if opts.player:
                from .player import write_player
                files["arranged_player"] = write_player(arr, out_prefix + "_arranged_player.html",
                                                        audio_path=files.get("arranged_wav"), performance=aperf,
                                                        timeline=atl, analysis=aan)
            report["arrangement"] = arr_rep
        except Exception as e:
            files["arrangement_error"] = f"{type(e).__name__}: {e}"
            files["arrangement_trace"] = traceback.format_exc()[-800:]
    if opts.reduction and len(score.parts) > 1:
        try:
            from .arrange import piano_reduction
            from .musicxml import write_musicxml
            red = piano_reduction(score)
            rtl = build_timeline(red)
            rperf = perform(rtl, profile or "natural")
            files["reduction_midi"] = write_performance_midi(rtl, rperf, out_prefix + "_reduction.mid", title=red.title)
            files["reduction_musicxml"] = write_musicxml(red, out_prefix + "_reduction.musicxml")
        except Exception as e:
            files["reduction_error"] = f"{type(e).__name__}: {e}"
    for pi, target in opts.transpose:
        try:
            from .arrange import transpose_for_instrument
            from .musicxml import write_musicxml
            new, info = transpose_for_instrument(score, pi, target)
            single = Score(parts=[new.parts[pi]], tempo=score.tempo, title=f"{score.title} - {new.parts[pi].name}")
            fn = f"{out_prefix}_{_safe(score.parts[pi].name)}_for_{_safe(target)}.musicxml"
            files.setdefault("transposed", []).append(write_musicxml(single, fn))
            report.setdefault("transposed", []).append(info)
        except Exception as e:
            files.setdefault("transpose_errors", []).append(f"{target}: {type(e).__name__}: {e}")
    return files, report


def load_score(src: str, max_measures: Optional[int] = None) -> Score:
    from .convert import score_from_corpus, score_from_file
    if src.startswith("corpus:"):
        return score_from_corpus(src.split(":", 1)[1], max_measures=max_measures)
    return score_from_file(src, max_measures=max_measures)


def add_cli_options(ap) -> None:
    g = ap.add_argument_group("AI musician")
    g.add_argument("--style", default=None, help="performance style: literal | natural | baroque | classical | romantic | "
                                                  "impressionist | jazz | march | lullaby | cinematic | chamber, or a profile .json")
    g.add_argument("--perform", default=None, help='describe the performance in words, e.g. "sad and slow, like Chopin"')
    g.add_argument("--learn-style", default=None, help="MIDI recording of YOUR performance of this score: learn your style")
    g.add_argument("--embellish", type=float, default=0.0, help="0..1: add idiomatic ornaments / passing notes to the melody")
    g.add_argument("--embellish-style", default=None, help="baroque | classical | romantic | folk | jazz")
    g.add_argument("--harmonize", default=None, help="add an accompaniment: chorale | strings | piano | waltz | arpeggio | pop | jazz | block")
    g.add_argument("--reduction", action="store_true", help="also write a two-hand piano reduction")
    g.add_argument("--minus-one", action="store_true", help="practice tracks: every instrument left out once, with a count-in")
    g.add_argument("--transpose-part", action="append", default=[], metavar="N:INSTRUMENT",
                   help="rewrite part N (1-based) for another instrument, e.g. 1:clarinet")
    g.add_argument("--reverb", type=float, default=0.25, help="concert-hall reverb on the WAV: wet mix 0..1 (0 = dry)")
    g.add_argument("--no-player", action="store_true", help="skip the interactive HTML player")
    g.add_argument("--no-analysis", action="store_true", help="skip the music-theory report")


def options_from_args(args, humanize: float = 0.0, soundfont: str = "") -> StudioOptions:
    tp = []
    for spec in getattr(args, "transpose_part", []) or []:
        n, _, inst = spec.partition(":")
        if n.strip().isdigit() and inst.strip():
            tp.append((int(n) - 1, inst.strip()))
    return StudioOptions(style=args.perform or args.style, humanize=humanize, learn_from=args.learn_style,
                         analysis=not args.no_analysis, player=not args.no_player, minus_one=args.minus_one,
                         embellish=args.embellish, embellish_style=args.embellish_style, harmonize=args.harmonize,
                         reduction=args.reduction, transpose=tp, soundfont=soundfont,
                         reverb=float(getattr(args, "reverb", 0.25)))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Perform, analyse and arrange a digital score (MusicXML / MIDI / kern / "
                                             "corpus:<music21 corpus path>)")
    ap.add_argument("score")
    ap.add_argument("--out", default="output/studio/score")
    ap.add_argument("--max-measures", type=int, default=None)
    ap.add_argument("--humanize", type=float, default=0.0)
    ap.add_argument("--soundfont", default="")
    ap.add_argument("--title", default=None)
    add_cli_options(ap)
    args = ap.parse_args(argv)
    score = load_score(args.score, args.max_measures)
    if args.title:
        score.title = args.title
    files, report = produce(score, args.out, options_from_args(args, args.humanize, args.soundfont))
    md = report.pop("analysis_markdown", None)
    if md:
        print(md)
    print(json.dumps(report, indent=1, default=str)[:4000])
    print("\nfiles:", json.dumps(files, indent=1, default=str))


if __name__ == "__main__":
    main()
