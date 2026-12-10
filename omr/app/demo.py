"""Interactive demo (Gradio): photo or scan of sheet music to MIDI, MusicXML and audio, plus the AI musician.

    python -m omr.app.demo
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import cv2
import numpy as np

from omr import DEFAULT_CKPT, DEFAULT_DETECTOR

STYLE_CHOICES = ["literal", "natural", "baroque", "classical", "romantic", "impressionist", "jazz", "march", "lullaby",
                 "cinematic", "chamber"]
ACCOMP_CHOICES = ["none", "chorale", "strings", "piano", "waltz", "arpeggio", "pop", "jazz", "block"]


def transcribe_inputs(system, files, cam_img, tempo: int, deskew: bool, markings: bool, beam: int, workdir: str,
                      humanize: float = 0.0, parts_mode: bool = False, style: str = "", direction: str = "",
                      learn_midi=None, embellish: float = 0.0, accompaniment: str = "none", reduction: bool = False,
                      practice: bool = False, symphony: bool = True):
    from omr.music.audio import score_to_wav
    from omr.music.midi import notes_summary
    from omr.music.studio import StudioOptions

    imgs = []
    for f in (files or []):
        path = f if isinstance(f, str) else f.name
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
    if cam_img is not None:
        imgs.append(cv2.cvtColor(np.asarray(cam_img), cv2.COLOR_RGB2BGR))
    if not imgs:
        return (None, None, "Upload at least one image or take a photo.", None, None, None, None, "", "", None, [], None, None)
    system.pipeline.beam = int(beam)
    t0 = time.time()
    if parts_mode and len(imgs) > 1:
        tr = system.transcribe_parts([[im] for im in imgs], deskew=bool(deskew), tempo=int(tempo), use_markings=bool(markings))
    else:
        tr = system.transcribe(imgs, deskew=bool(deskew), tempo=int(tempo), use_markings=bool(markings),
                               condensed="auto" if symphony else "off")
    prefix = os.path.join(workdir, f"score_{int(time.time())}")
    learn_path = None
    if learn_midi is not None:
        learn_path = learn_midi if isinstance(learn_midi, str) else learn_midi.name
    opts = StudioOptions(style=(direction.strip() or (style if style and style != "literal" else None)),
                         humanize=float(humanize) if (not style or style == "literal") and not direction.strip() else 0.0,
                         learn_from=learn_path, minus_one=bool(practice), embellish=float(embellish),
                         harmonize=None if accompaniment in (None, "", "none") else accompaniment, reduction=bool(reduction))
    files_out = system.export(tr, prefix, studio=opts)
    wav = files_out.get("wav") or score_to_wav(tr.score, prefix + ".wav")
    overlay = cv2.cvtColor(cv2.imread(files_out["overlay"]), cv2.COLOR_BGR2RGB) if "overlay" in files_out else None
    rerender = None
    if files_out.get("rerender"):
        rr = cv2.imread(files_out["rerender"][0], cv2.IMREAD_GRAYSCALE)
        if rr is not None:
            rerender = cv2.cvtColor(rr, cv2.COLOR_GRAY2RGB)
    summ = tr.summary()
    rep = tr.studio_report or {}
    lines = [f"**{summ['n_pages']} page(s), {summ['n_staves']} staves, {summ['n_systems']} systems, {summ['n_parts']} part(s)** "
             f"— skew {', '.join(f'{a:.2f}°' for a in summ['skew_deg'])} — {summ['n_markings']} expressive markings — "
             f"audio: {files_out.get('audio_engine', 'builtin')} — {time.time() - t0:.1f}s"]
    if summ.get("layout") == "symphony" and summ.get("symphony"):
        sy = summ["symphony"]
        lines.append(f"🎻 **Symphony mode**: condensed score — {sy.get('systems')} systems aligned to a roster of "
                     f"{len(sy.get('roster', []))} instruments; {sy.get('hidden_staff_slots', 0)} hidden staves filled with rests.")
    if summ.get("tempo") and summ["tempo"]["source"] != "default":
        lines.append(f"Tempo read from the page: **{summ['tempo']['bpm']} BPM** ({summ['tempo']['source']}, OCR {summ['tempo']['ocr']!r}).")
    for tc in (summ.get("symphony") or {}).get("tempo_changes", []) or []:
        lines.append(f"Tempo change on page {tc.get('page', 0) + 1}: {tc.get('bpm')} BPM ({tc.get('source')}).")
    for note_ in summ.get("notes") or []:
        lines.append(f"Inferred: {note_}")
    if summ.get("sync"):
        sr = summ["sync"]
        lines.append(f"Measure synchronisation: {sr['measures']} bars, {sr['split_or_merged']} barline repairs, "
                     f"{sr['padded']} bars padded, {sr['trimmed']} trimmed.")
    perf = rep.get("performance") or {}
    if perf:
        lines.append(f"🎹 **Performance**: {perf.get('profile')} — {perf.get('description', '')} — tempo "
                     f"{perf.get('tempo_bpm')} BPM, {perf.get('duration_s')} s, {perf.get('phrases')} phrases shaped, "
                     f"{perf.get('cadences')} cadences.")
        for it in perf.get("interpretation", []) or []:
            lines.append(f"  · {it}")
    if rep.get("learned"):
        lr = rep["learned"]
        lines.append(f"🧠 **Learned your style** from {lr.get('matched_notes')} aligned notes "
                     f"(tempo fit R² {lr.get('tempo_r2', 0):.2f}, dynamics fit R² {lr.get('velocity_r2', 0):.2f}).")
    arr = rep.get("arrangement") or {}
    if arr.get("embellishments") is not None:
        lines.append(f"✨ **Embellished** ({arr.get('embellish_style')}): " + ", ".join(
            f"bar {e['bar']} {e['kind']}" for e in arr["embellishments"][:12]) + ("…" if len(arr["embellishments"]) > 12 else ""))
    if arr.get("harmony"):
        h = arr["harmony"]
        lines.append(f"🎼 **Accompaniment** ({h.get('style')}): " + " ".join(r["roman"] for r in h.get("progression", [])[:32]))
    for pi, (inst, toks) in enumerate(zip(tr.instruments, tr.part_tokens)):
        info = summ["parts"][pi]
        lines.append(f"\n**Part {pi + 1}: {inst.name}** (GM {inst.program}, transpose {inst.transpose:+d}, via {inst.source}"
                     f"{' – OCR ' + repr(inst.text) if inst.text else ''}) — {info['n_notes']} notes, {info['n_measures']} measures, "
                     f"clef {info['clefs'][:1]}, key {info['keys'][:1]}, time {info['times'][:1]}")
        lines.append("`" + " ".join(toks[:400]) + "`")
    for k, v in files_out.items():
        if k.endswith("_error"):
            lines.append(f"⚠️ {k}: {v}")
    notes_tbl = []
    for pi, toks in enumerate(tr.part_tokens):
        for n in notes_summary(toks)[:400]:
            notes_tbl.append([pi + 1, n["pitch"], n["midi"], round(n["start"], 3), round(n["beats"], 3), n["velocity"]])
    extra = []
    for key in ("part_midis", "minus_one"):
        extra += list(files_out.get(key) or [])
    for key in ("arranged_midi", "arranged_musicxml", "arranged_player", "reduction_midi", "reduction_musicxml", "profile",
                "analysis_json"):
        if files_out.get(key):
            extra.append(files_out[key])
    analysis_md = rep.get("analysis_markdown", "")
    return (overlay, rerender, "\n".join(lines), files_out["midi"], files_out.get("musicxml"), wav, notes_tbl,
            json.dumps(summ, indent=1, default=str), analysis_md, files_out.get("player"), extra,
            files_out.get("arranged_wav"), files_out.get("page_player"))


def build_app(ckpt: str, detector: str, lm: str = "", tempo_default: int = 100):
    import gradio as gr
    from omr.inference.full import OMRSystem

    system = OMRSystem(ckpt, detector, lm_path=lm or None)
    workdir = tempfile.mkdtemp(prefix="omr_demo_")

    def run(files, cam_img, tempo, deskew, markings, beam, humanize, parts_mode, symphony, style, direction, learn_midi,
            embellish, accompaniment, reduction, practice):
        return transcribe_inputs(system, files, cam_img, tempo, deskew, markings, beam, workdir, humanize,
                                 parts_mode=bool(parts_mode), style=style, direction=direction or "", learn_midi=learn_midi,
                                 embellish=embellish, accompaniment=accompaniment, reduction=bool(reduction),
                                 practice=bool(practice), symphony=bool(symphony))

    with gr.Blocks(title="Sheet Music → MIDI") as app:
        gr.Markdown("# 🎼 Sheet Music → MIDI, performed by an AI musician\nUpload photos/scans of a score (pages in "
                    "order), or take a photo. Orchestral scores with hidden staves (symphonies) are handled automatically.")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.File(label="Score page(s)", file_count="multiple", file_types=["image"])
                cam = gr.Image(label="…or take a photo", sources=["webcam"], type="numpy")
                tempo = gr.Slider(40, 200, value=tempo_default, step=1, label="Tempo (BPM) when none is printed")
                deskew = gr.Checkbox(value=True, label="Deskew / keystone correction (photos)")
                markings = gr.Checkbox(value=True, label="Detect dynamics & articulations")
                parts_mode = gr.Checkbox(value=False, label="Each file is a separate instrument part (players' sheets → one orchestra MIDI)")
                symphony = gr.Checkbox(value=True, label="Symphony mode: align condensed systems to the instrument roster")
                beam = gr.Slider(0, 16, value=0, step=1, label="CTC beam width (0 = greedy)")
                with gr.Accordion("🎹 AI musician", open=True):
                    style = gr.Dropdown(STYLE_CHOICES, value="natural", label="Performance style")
                    direction = gr.Textbox(label="…or describe how it should be played",
                                           placeholder="e.g. dreamy and slow with lots of rubato, like Chopin, in a big hall")
                    learn_midi = gr.File(label="Learn MY style: upload a MIDI recording of you playing this piece",
                                         file_types=[".mid", ".midi"])
                    humanize = gr.Slider(0.0, 1.0, value=0.3, step=0.1, label="Performance nuance (when style = literal)")
                    embellish = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Embellish the melody (ornaments, passing notes)")
                    accompaniment = gr.Dropdown(ACCOMP_CHOICES, value="none", label="Add an accompaniment")
                    reduction = gr.Checkbox(value=False, label="Piano reduction of the ensemble")
                    practice = gr.Checkbox(value=False, label="Practice tracks (minus-one for every instrument)")
                btn = gr.Button("Transcribe & perform", variant="primary")
            with gr.Column(scale=2):
                overlay = gr.Image(label="Analysis overlay (staves, systems, markings)")
                rerender = gr.Image(label="What the system read (re-engraved with Verovio)")
        summary = gr.Markdown()
        with gr.Row():
            midi = gr.File(label="MIDI (performance)")
            mxl = gr.File(label="MusicXML")
            audio = gr.Audio(label="Performance (SoundFont)")
        with gr.Row():
            player = gr.File(label="Interactive player (open in a browser: the score follows the music)")
            page_player = gr.File(label="Page player: the original pages with a red bar following the music")
            arranged_audio = gr.Audio(label="AI arrangement")
            extra = gr.Files(label="Stems, practice tracks, arrangement, reduction, profile")
        analysis = gr.Markdown(label="Musical analysis")
        notes = gr.Dataframe(headers=["part", "pitch", "midi", "start (beats)", "length (beats)", "velocity"], label="Notes")
        raw = gr.Code(label="JSON summary", language="json")
        btn.click(run, [inp, cam, tempo, deskew, markings, beam, humanize, parts_mode, symphony, style, direction, learn_midi,
                        embellish, accompaniment, reduction, practice],
                  [overlay, rerender, summary, midi, mxl, audio, notes, raw, analysis, player, extra, arranged_audio, page_player])
    return app


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--detector", default=DEFAULT_DETECTOR)
    ap.add_argument("--lm", default="data/lm_semantic_v2.json")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    app = build_app(args.ckpt, args.detector, args.lm)
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
