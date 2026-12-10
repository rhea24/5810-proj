"""End-to-end system: images of sheet music to multi-track MIDI, MusicXML and JSON.

    python -m omr.inference.full --image page.jpg --out output/score
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from omr import DEFAULT_CKPT, DEFAULT_DETECTOR, DEFAULT_TIE_RESCORING, REPO
from omr.inference.dynamics import Detection, MarkingDetector, associate_markings
from omr.inference.instruments import InstrumentGuess, identify_instruments
from omr.inference.page import PagePipeline, PageResult, draw_overlay, merge_part_origins, merge_part_tokens
from omr.inference.recognize import StaffRecognizer
from omr.music.midi import Part, Score
from omr.music.semantic import parse_sequence, summarize


def metre_start() -> Optional[Tuple[int, int]]:
    """OMR_METRE_START: the time signature in force at the top of the first page read ("4/4", "C" or "C/")."""
    v = os.environ.get("OMR_METRE_START", "").strip()
    if not v:
        return None
    if v in ("C", "C/"):
        return (4, 4) if v == "C" else (2, 2)
    a, d = v.split("/")
    return (int(a), int(d))


@dataclass
class Transcription:
    pages: List[PageResult]
    detections: List[List[Detection]]
    instruments: List[InstrumentGuess]
    part_tokens: List[List[str]]
    score: Score
    timings: Dict[str, float] = field(default_factory=dict)
    sync_report: Optional[Dict] = None
    tempo_info: Optional[Dict] = None
    notes: List[str] = field(default_factory=list)
    layout: str = "score"                 # "score", "parts" or "symphony"
    symphony: Optional[Dict] = None
    studio_report: Optional[Dict] = None
    part_origins: List[list] = field(default_factory=list)   # per token: (page, staff, token index) or None
    guard_report: Optional[Dict] = None
    fermata_report: Optional[Dict] = None

    def fermatas(self) -> Optional[Dict]:
        if self.fermata_report is None and self.score.parts:
            try:
                from omr.music.timeline import build_timeline
                self.fermata_report = dict(build_timeline(self.score).fermata_report)
            except Exception:
                return None          # a summary never fails on the timeline
        return self.fermata_report

    def summary(self) -> Dict:
        return {
            "layout": self.layout,
            "symphony": self.symphony,
            "sync": self.sync_report,
            "tempo": self.tempo_info,
            "guard_keys": self.guard_report,
            "fermatas": self.fermatas(),
            "notes": self.notes,
            "n_pages": len(self.pages),
            "n_staves": sum(len(p.staves) for p in self.pages),
            "n_systems": sum(p.n_systems for p in self.pages),
            "n_parts": len(self.part_tokens),
            "instruments": [{"name": g.name, "program": g.program, "transpose": g.transpose, "source": g.source, "ocr": g.text,
                             "group": g.group, "staff_role": g.staff_role}
                            for g in self.instruments],
            "instrument_groups": [{"name": name, "parts": [i for i, g in enumerate(self.instruments) if g.group == name]}
                                  for name in dict.fromkeys(g.group for g in self.instruments if g.group)],
            "braces": [[list(b) for b in p.braces] for p in self.pages],
            "n_markings": sum(len(d) for d in self.detections),
            "parts": [summarize(parse_sequence(t)) for t in self.part_tokens],
            "skew_deg": [p.angle for p in self.pages],
            "timings": self.timings,
        }


DEFAULT_DETECTOR_CLASS_CONF = os.path.join(REPO, "assets", "detector", "class_conf.json")


def _shift_origins(score: Score, page_offset: int) -> None:
    """The halves of a split note share one ``extra`` dict: the origin goes into a new dict, shifted once."""
    if not page_offset:
        return
    done = set()
    for p in score.parts:
        for e in p.events:
            o = e.extra.get("origin")
            if o is None or id(e) in done:
                continue
            done.add(id(e))
            e.extra = {**e.extra, "origin": (o[0] + page_offset, o[1], o[2])}


class OMRSystem:
    def __init__(self, recognizer_ckpt: str, detector_weights: Optional[str] = None, device: Optional[str] = None,
                 beam: int = 0, keystone: bool = True, lm_path: Optional[str] = None, lm_weight: float = 0.1,
                 sync_parts: bool = True, soundfont: str = "", detector_class_conf="auto", tie_rescoring="auto",
                 guard_keys: bool = False):
        if tie_rescoring == "auto":
            tie_rescoring = DEFAULT_TIE_RESCORING
        if detector_class_conf == "auto":
            detector_class_conf = DEFAULT_DETECTOR_CLASS_CONF
        self.recognizer = StaffRecognizer(recognizer_ckpt, device=device, lm_path=lm_path, lm_weight=lm_weight,
                                          tie_rescoring=tie_rescoring)
        self.pipeline = PagePipeline(self.recognizer, keystone=keystone, beam=beam)
        self.pipeline.defer_bar_repair = True      # the bars are repaired here, after the markings (tuplet "3"s)
        det_device = "cpu" if (device or "").startswith("cpu") else None
        if isinstance(detector_class_conf, str):
            detector_class_conf = json.load(open(detector_class_conf)) if os.path.exists(detector_class_conf) else None
        if isinstance(detector_class_conf, dict) and "thresholds" in detector_class_conf:
            detector_class_conf = detector_class_conf["thresholds"]
        self.detector = (MarkingDetector(detector_weights, device=det_device, class_conf=detector_class_conf)
                         if detector_weights and os.path.exists(detector_weights) else None)
        self.sync_parts = sync_parts
        self.soundfont = soundfont
        self.guard_keys = guard_keys

    def _process_image(self, img: np.ndarray, deskew: bool, use_markings: bool, min_marking_conf: float,
                       timings: Dict[str, float], single_part: bool = False, metre_hint: Optional[Dict] = None):
        t = time.time()
        from omr.music.bar_repair import bar_repair_on as _bro
        if getattr(self, "recognizer", None) is not None:
            self.recognizer.want_alts = _bro(part_sheet=single_part)
        page = self.pipeline.analyze(img, deskew=deskew)
        if single_part and page.staves:
            order = sorted(range(len(page.staves)), key=lambda i: page.staves[i].top)
            braces = sorted(page.braces, key=lambda b: page.staves[b[0]].top)
            if braces and len(page.staves) == 2 * len(braces) and all(order[2 * k] == i and order[2 * k + 1] == j
                                                                    for k, (i, j) in enumerate(braces)):
                for k, (i, j) in enumerate(braces):
                    page.staves[i].system = k; page.staves[i].index_in_system = 0
                    page.staves[j].system = k; page.staves[j].index_in_system = 1
                page.n_systems = len(braces)
                page.parts = [[i for i, _ in braces], [j for _, j in braces]]
            else:
                for k, i in enumerate(order):
                    page.staves[i].system = k
                    page.staves[i].index_in_system = 0
                page.n_systems = len(page.staves)
                page.parts = [order]
        timings["analyze"] += time.time() - t
        t = time.time()
        self.pipeline.recognize(page)
        timings["recognize"] += time.time() - t
        dets: List[Detection] = []
        if self.detector is not None and use_markings and page.staves:
            t = time.time()
            med_sp = float(np.median([s.spacing for s in page.staves]))
            scale = float(np.clip(20.0 / max(med_sp, 1e-3), 0.4, 2.5))
            dets = self.detector.detect(page.image, scale=scale)
            marked = associate_markings(page.staves, dets, min_conf=min_marking_conf, class_conf=self.detector.class_conf,
                                        binary=page.binary)
            for si, (toks, xs) in marked.items():
                page.staves[si].tokens, page.staves[si].x_positions = toks, xs
            timings["markings"] += time.time() - t
        from omr.inference.grand_staff import align_grand_values, grand_staff_on, sync_grand_barlines
        if grand_staff_on():
            page.grand_staff_report = {"barlines": sync_grand_barlines(page), "values": align_grand_values(page, metre_hint or {})}
        from omr.music.bar_repair import bar_repair_on
        if bar_repair_on(part_sheet=single_part):
            from omr.inference.page import apply_bar_repair
            page.bar_report = apply_bar_repair(page, metre_hint or {})
        from omr.inference.volta import apply_voltas, volta_on
        if volta_on():
            page.volta_report = apply_voltas(page)
        page.part_tokens = [merge_part_tokens([page.staves[i].tokens for i in part]) for part in page.parts]
        return page, dets

    def transcribe(self, images: Sequence[np.ndarray], deskew: bool = True, tempo: int = 100,
                   use_markings: bool = True, min_marking_conf: float = 0.35, detect_tempo_marks: bool = True,
                   condensed: str = "auto") -> Transcription:
        """Score layout: consecutive pages of one score; a part is a staff position within the system."""
        t0 = time.time()
        pages: List[PageResult] = []
        dets_all: List[List[Detection]] = []
        timings = {"analyze": 0.0, "recognize": 0.0, "markings": 0.0, "instruments": 0.0}
        metre: Dict[int, Tuple[int, int]] = {}
        start = metre_start()
        if start:
            metre = {pi: start for pi in range(64)}
        for img in images:
            page, dets = self._process_image(img, deskew, use_markings, min_marking_conf, timings, metre_hint=metre)
            pages.append(page)
            dets_all.append(dets)
            ends = [m for m in (getattr(page, "metre_out", None) or {}).values() if m]
            if ends:
                common = Counter(ends).most_common(1)[0][0]
                metre = {pi: common for pi in range(max(len(page.parts), 1) * 4)}

        from omr.inference.symphony import condensed_streams, is_condensed, roster_from_page
        if not pages or not any(p.staves for p in pages):
            return self._finish(pages, dets_all, [], [], tempo, detect_tempo_marks, timings, t0, "score")
        use_dp = condensed == "on" or (condensed == "auto" and is_condensed(pages))
        t = time.time()
        first = next(p for p in pages if p.staves)
        by_sys: Dict[int, List[int]] = {}
        for i, s in enumerate(first.staves):
            by_sys.setdefault(s.system, []).append(i)
        sy = max(sorted(by_sys), key=lambda k: len(by_sys[k]))
        roster_ids = sorted(by_sys[sy], key=lambda i: first.staves[i].top)
        if use_dp:
            instruments = identify_instruments(first.image, first.staves, [[i] for i in roster_ids],
                                               first_tokens=[first.staves[i].tokens for i in roster_ids])
        else:
            instruments = identify_instruments(first.image, first.staves, first.parts,
                                               first_tokens=[merge_part_tokens([first.staves[i].tokens for i in part])
                                                             for part in first.parts])
            roster_ids = [part[0] for part in first.parts] if len(first.parts) >= len(roster_ids) else roster_ids
        self._apply_braces(first, instruments)
        while len(instruments) < len(roster_ids):
            instruments.append(InstrumentGuess(name="Piano", program=0, transpose=0, source="default"))
        roster = roster_from_page(first, instruments[:len(roster_ids)], roster_ids)
        slot_plan, slot_record = None, None
        if use_dp and os.environ.get("OMR_SLOTS", "0") == "1":
            from omr.inference import slots as _slots
            from omr.inference.symphony import RosterEntry
            used, slot_plan, fam_transpose, slot_record = _slots.plan_slots(pages)
            instruments, roster = [], []
            desks_used = {}
            for j in used:
                desks_used.setdefault(_slots.TEMPLATE[j].family, []).append(j)
            for j in used:
                sl = _slots.TEMPLATE[j]
                nm = sl.name
                if len(desks_used[sl.family]) == 1 and not sl.name.endswith(")") and "-" not in sl.name \
                        and sl.name.split()[-1] in ("I", "II", "III", "IV"):
                    nm = sl.name.rsplit(" ", 1)[0]
                g = InstrumentGuess(name=nm, program=sl.program, transpose=fam_transpose.get(sl.family, sl.transpose),
                                    source="slot", text=sl.key)
                instruments.append(g)
                roster.append(RosterEntry(guess=g, label=sl.name, clef=sl.clefs[0], fifths=None, median_pitch=None))
        timings["instruments"] += time.time() - t
        res = condensed_streams(pages, roster, detect_tempi=detect_tempo_marks, align="dp" if use_dp else "position",
                                slot_plan=slot_plan)
        tr = self._finish(pages, dets_all, res.part_tokens, instruments[:len(roster)], tempo, detect_tempo_marks, timings,
                          t0, "symphony" if use_dp else "score", part_events=res.part_events, part_origins=res.part_origins)
        rep = dict(res.report)
        if use_dp:
            rep["assignments"] = res.assignments
            if slot_record is not None:
                rep["slots"] = slot_record
        tr.symphony = rep
        tr.score.tempo_words = list(rep.get("tempo_words") or [])
        return tr

    def transcribe_symphony(self, movements: Sequence[Sequence[np.ndarray]], names: Optional[Sequence[str]] = None,
                            deskew: bool = True, tempo: int = 100, use_markings: bool = True) -> Transcription:
        from omr.inference.symphony import assemble_movements
        trs = [self.transcribe(imgs, deskew=deskew, tempo=tempo, use_markings=use_markings) for imgs in movements]
        offset = 0
        for t in trs:
            _shift_origins(t.score, offset)
            offset += len(t.pages)
        names = list(names) if names else [f"Movement {i + 1}" for i in range(len(trs))]
        score, mv_report = assemble_movements([tr.score for tr in trs], names)
        part_tokens = [[e.token for e in p.events] for p in score.parts]
        part_origins = [[e.extra.get("origin") for e in p.events] for p in score.parts]
        inst = []
        for p in score.parts:
            g = next((g for tr in trs for g in tr.instruments if (g.name == p.name or p.name.startswith(g.name))), None)
            inst.append(g or InstrumentGuess(name=p.name, program=p.program, transpose=p.transpose, source="movement"))
        tr = Transcription(pages=[pg for t in trs for pg in t.pages], detections=[d for t in trs for d in t.detections],
                           instruments=inst, part_tokens=part_tokens, score=score,
                           timings={"total": sum(t.timings.get("total", 0.0) for t in trs)}, layout="symphony",
                           part_origins=part_origins)
        tr.tempo_info = trs[0].tempo_info if trs else None
        tr.symphony = {"movements": mv_report, "per_movement": [t.symphony for t in trs]}
        tr.sync_report = {"measures": sum(m["bars"] for m in mv_report), "split_or_merged": 0, "padded": 0, "trimmed": 0,
                          "scaled": 0}
        return tr

    @staticmethod
    def _apply_braces(page: PageResult, instruments: List[InstrumentGuess]) -> None:
        from dataclasses import replace
        from omr.inference.instruments import identify_group_instrument
        if not page.braces:
            if os.environ.get("OMR_BRACES", "1") == "0":
                return
            # a photo can lose the thin brace stroke: a page of unlabelled treble + bass pairs is a piano page
            by_sys: Dict[int, List[int]] = {}
            for i, s in enumerate(page.staves):
                by_sys.setdefault(s.system, []).append(i)
            if (by_sys and all(len(v) == 2 for v in by_sys.values()) and len(instruments) == 2
                    and all(g.source != "ocr" for g in instruments)):
                def _clef(i):
                    return next((t for t in page.staves[i].tokens if t.startswith("clef-")), "")
                pairs_ok = all(_clef(v[0]).startswith("clef-G") and _clef(v[1]).startswith("clef-F") for v in by_sys.values())
                if pairs_ok:
                    g = InstrumentGuess(name="Piano", program=0, transpose=0, source="clefs", group="Piano")
                    instruments[0] = replace(g, staff_role="upper")
                    instruments[1] = replace(g, staff_role="lower")
            return
        first_sys = min(page.staves[i].system for i, _ in page.braces)
        for i, j in page.braces:
            if page.staves[i].system != first_sys:
                continue
            pi, pj = page.staves[i].index_in_system, page.staves[j].index_in_system
            if pi >= len(instruments) or pj >= len(instruments):
                continue
            g = identify_group_instrument(page.image, page.staves, [i, j])
            instruments[pi] = replace(g, staff_role="upper")
            instruments[pj] = replace(g, staff_role="lower")

    def transcribe_parts(self, part_images: Sequence[Sequence[np.ndarray]], deskew: bool = True, tempo: int = 100,
                         use_markings: bool = True, min_marking_conf: float = 0.35,
                         detect_tempo_marks: bool = True) -> Transcription:
        """Part-sheet layout: ``part_images[i]`` are the page(s) of instrument i, every staff belonging to it."""
        t0 = time.time()
        pages: List[PageResult] = []
        dets_all: List[List[Detection]] = []
        part_tokens: List[List[str]] = []
        instruments: List[InstrumentGuess] = []
        timings = {"analyze": 0.0, "recognize": 0.0, "markings": 0.0, "instruments": 0.0}
        part_origins: List[list] = []
        for images in part_images:
            streams: Dict[int, List[List[str]]] = {}
            origins: Dict[int, List[list]] = {}
            first: Optional[PageResult] = None
            metre: Dict[int, Tuple[int, int]] = {}
            for img in images:
                page, dets = self._process_image(img, deskew, use_markings, min_marking_conf, timings, single_part=True,
                                                 metre_hint=metre)
                metre.update({k: v for k, v in (getattr(page, "metre_out", None) or {}).items() if v})
                pages.append(page)
                dets_all.append(dets)
                for li, staff_ids in enumerate(page.parts):
                    streams.setdefault(li, []).extend(page.staves[i].tokens for i in staff_ids)
                    origins.setdefault(li, []).extend([(len(pages) - 1, i, k) for k in range(len(page.staves[i].tokens))]
                                                      for i in staff_ids)
                if first is None and page.staves:
                    first = page
            t = time.time()
            if len(streams) == 2 and first is not None and first.braces:
                from dataclasses import replace
                from omr.inference.instruments import identify_group_instrument
                g = identify_group_instrument(first.image, first.staves, list(first.braces[0]))
                for li, role in ((0, "upper"), (1, "lower")):
                    part_tokens.append(merge_part_tokens(streams[li]))
                    part_origins.append(merge_part_origins(streams[li], origins[li]))
                    instruments.append(replace(g, staff_role=role))
            else:
                toks = merge_part_tokens(streams.get(0, []))
                part_tokens.append(toks)
                part_origins.append(merge_part_origins(streams.get(0, []), origins.get(0, [])))
                guess = None
                if first is not None:
                    found = identify_instruments(first.image, first.staves, first.parts[:1], first_tokens=[toks],
                                                 header_fallback=True, header_first=True)
                    guess = found[0] if found else None
                instruments.append(guess or InstrumentGuess(name="Piano", program=0, transpose=0, source="default"))
            timings["instruments"] += time.time() - t
        return self._finish(pages, dets_all, part_tokens, instruments, tempo, detect_tempo_marks, timings, t0, "parts",
                            part_origins=part_origins)

    def _finish(self, pages: List[PageResult], dets_all: List[List[Detection]], part_tokens: List[List[str]],
                instruments: List[InstrumentGuess], tempo: int, detect_tempo_marks: bool, timings: Dict[str, float],
                t0: float, layout: str, part_events: Optional[List[list]] = None,
                part_origins: Optional[List[list]] = None) -> Transcription:
        n_parts = len(part_tokens)
        t = time.time()
        tempo_info = (tempo, "default", "")
        key_notes: List[str] = []
        if pages and n_parts:
            while len(instruments) < n_parts:
                instruments.append(InstrumentGuess(name="Piano", program=0, transpose=0, source="default"))
            from omr.inference.instruments import infer_transpositions_from_keys
            key_notes = infer_transpositions_from_keys(instruments, part_tokens)
            if detect_tempo_marks:
                try:
                    from omr.inference.tempo import detect_tempo
                    first = next((p for p in pages if p.staves), pages[0])
                    tempo_info = detect_tempo(first.image, first.staves, default=tempo)
                    from omr.inference.tempo import (TEMPO_D41B, mark_glyph, metronome_in_quarters, metronome_value,
                                                     score_glyph_convention)
                    from omr.inference.tempo import TEMPO_D41C, local_convention
                    if TEMPO_D41B or TEMPO_D41C:
                        convention, evidence = score_glyph_convention(pages)
                        if TEMPO_D41C:
                            convention = local_convention(evidence, pages.index(first))
                        first_staff = min((s for s in first.staves if s.system == min(x.system for x in first.staves)), key=lambda s: s.top)
                        tempo_info = (metronome_value(tempo_info[0], tempo_info[1], tempo_info[2], mark_glyph(first.image, first_staff),
                                                      convention),) + tuple(tempo_info[1:])
                    else:
                        meter = next((t for toks in part_tokens for t in toks if t.startswith("timeSignature-")), None)
                        tempo_info = (metronome_in_quarters(tempo_info[0], tempo_info[1], tempo_info[2], meter),) + tuple(tempo_info[1:])
                    tempo = tempo_info[0]
                except Exception:
                    pass
        timings["instruments"] += time.time() - t

        if part_origins is None:
            part_origins = [[None] * len(toks) for toks in part_tokens]
        if part_events is None:
            part_events = [parse_sequence(toks, orig) for toks, orig in zip(part_tokens, part_origins)]
        guard_report = None
        if getattr(self, "guard_keys", False):     # getattr: tests build the system without __init__
            # a key signature inside a bar is a misread accidental column
            from omr.music.semantic import drop_midbar_key_changes
            guarded = [drop_midbar_key_changes(evs) for evs in part_events]
            part_events = [evs for evs, _ in guarded]
            guard_report = {"dropped_key_signatures": [n for _, n in guarded]}
            if sum(guard_report["dropped_key_signatures"]):
                key_notes.append(f"guard-keys: dropped {sum(guard_report['dropped_key_signatures'])} mid-bar key signature(s)")
        sync_report = None
        if self.sync_parts and n_parts > 1:
            t = time.time()
            from omr.music.sync import synchronize_parts
            part_events, sync_report = synchronize_parts(part_events)
            timings["sync"] = time.time() - t
        parts = []
        from omr.inference.symphony import label_number
        counts = Counter(g.name for g in instruments[:len(part_events)] if not g.group)
        seen: Dict[str, int] = {}
        roman = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
        for pi, evs in enumerate(part_events):
            g = instruments[pi]
            name = f"{g.name} ({g.staff_role} staff)" if g.group and g.staff_role else g.name
            if not g.group and counts[g.name] > 1:
                seen[g.name] = seen.get(g.name, 0) + 1
                num = label_number(g.text or "") or seen[g.name]
                name = f"{g.name} {roman.get(num, str(num))}"
            parts.append(Part(name=name, events=evs, program=g.program, transpose=g.transpose, is_percussion=g.is_percussion,
                              group=g.group, staff_role=g.staff_role))
        score = Score(parts=parts, tempo=tempo)
        timings["total"] = time.time() - t0
        tr = Transcription(pages=pages, detections=dets_all, instruments=instruments, part_tokens=part_tokens,
                           score=score, timings=timings, layout=layout, part_origins=part_origins)
        tr.sync_report = sync_report
        tr.tempo_info = {"bpm": tempo_info[0], "source": tempo_info[1], "ocr": tempo_info[2]}
        tr.notes = key_notes
        tr.guard_report = guard_report
        return tr

    def export(self, tr: Transcription, out_prefix: str, musicxml: bool = True, overlay: bool = True, audio: bool = True,
               rerender: bool = True, humanize: float = 0.0, studio=None) -> Dict[str, str]:
        """Write the transcription: MIDI, audio, MusicXML, analysis, player, JSON, overlays, re-engraving."""
        from omr.music.studio import StudioOptions, produce
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        opts = studio or StudioOptions()
        opts.humanize = opts.humanize or humanize
        opts.audio = opts.audio and audio
        opts.musicxml = opts.musicxml and musicxml
        opts.soundfont = opts.soundfont or self.soundfont
        rendered: Dict[str, object] = {}
        files, studio_report = produce(tr.score, out_prefix, opts, rendered=rendered)
        tr.studio_report = studio_report
        if rendered.get("timeline") is not None:
            tr.fermata_report = dict(rendered["timeline"].fermata_report)
        try:
            from omr.music.page_player import write_page_player
            files["page_player"] = write_page_player(tr, out_prefix + "_pages.html", audio_path=files.get("wav"),
                                                     timeline=rendered["timeline"], performance=rendered["performance"])
        except Exception as e:
            files["page_player_error"] = f"{type(e).__name__}: {e}"

        def _np_default(o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(f"not serializable: {type(o)}")

        if rerender:
            try:
                from omr.music.render import score_to_png
                files["rerender"] = score_to_png(tr.score, out_prefix + "_rerender.png", title="Recognised score")
            except Exception as e:
                files["rerender_error"] = str(e)
        from omr.inference.postprocess import REVIEW_MIN_CONF, load_review_model, review_queue
        model = load_review_model()
        queue = review_queue(tr.pages, model=model)
        with open(out_prefix + "_review.json", "w", encoding="utf-8") as f:
            json.dump({"signal": model["method"] if model else "min_conf",
                       "threshold": float(model["threshold"]) if model else REVIEW_MIN_CONF,
                       "review_load": model.get("load") if model else 0.10,
                       "flagged": sum(r["flagged"] for r in queue), "staves": len(queue), "queue": queue}, f, indent=1)
        files["review"] = out_prefix + "_review.json"
        # the staff boxes in the JSON refer to these deskewed pages
        pages_json = []
        for pi, page in enumerate(tr.pages):
            fn = out_prefix + f"_page{pi + 1}.jpg"
            cv2.imwrite(fn, page.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            pages_json.append({**page.to_json(), "image": os.path.basename(fn)})
            files.setdefault("pages", []).append(fn)
        with open(out_prefix + ".json", "w", encoding="utf-8") as f:
            json.dump({"summary": tr.summary(), "studio": {k: v for k, v in (tr.studio_report or {}).items()
                                                              if k != "analysis_markdown"},
                       "part_tokens": tr.part_tokens,
                       "part_origins": tr.part_origins,
                       "pages": pages_json,
                       "detections": [[{"cls": d.cls, "box": [float(v) for v in d.box], "conf": float(d.conf)} for d in dets]
                                      for dets in tr.detections]},
                      f, indent=1, default=_np_default)
        files["json"] = out_prefix + ".json"
        if overlay:
            for k, (page, dets) in enumerate(zip(tr.pages, tr.detections)):
                vis = draw_overlay(page)
                for d in dets:
                    x1, y1, x2, y2 = [int(v) for v in d.box]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 160, 0), 2)
                    cv2.putText(vis, f"{d.cls} {d.conf:.2f}", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 0), 1, cv2.LINE_AA)
                fn = out_prefix + (f"_overlay_p{k+1}.png" if len(tr.pages) > 1 else "_overlay.png")
                cv2.imwrite(fn, vis)
                files.setdefault("overlay", fn)
        return files


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", default=[], help="one or more page images of the same score (conductor score layout)")
    ap.add_argument("--part", nargs="+", action="append", default=[], metavar="IMAGE",
                    help="part-sheet layout: repeat once per instrument with that part's page image(s), "
                         "e.g. --part vn1_p1.png vn1_p2.png --part vc.png")
    ap.add_argument("--device", default=None, help="cuda|cpu for the recognizer and the detector")
    ap.add_argument("--out", default="output/score", help="output prefix")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--detector", default=DEFAULT_DETECTOR)
    ap.add_argument("--detector-class-conf", default="auto",
                    help="JSON table of per-class detector thresholds (default: the tuned table in assets/detector; 'none' = one threshold)")
    ap.add_argument("--no-tie-rescoring", action="store_true", help="plain greedy decoding (no context-dependent tie rule)")
    ap.add_argument("--tie-rescoring", default="auto", metavar="PATH",
                    help="thresholds of the context-dependent tie rule (D18): a JSON path, 'auto' for the shipped default in "
                         "assets/recognizer, 'none' for plain greedy decoding")
    ap.add_argument("--tempo", type=int, default=100)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--no-markings", action="store_true")
    ap.add_argument("--beam", type=int, default=0)
    ap.add_argument("--lm", default="", help="token n-gram LM (json) for beam search")
    ap.add_argument("--no-sync", action="store_true", help="do not synchronise measures across parts")
    ap.add_argument("--soundfont", default="", help="SoundFont (.sf2) for the audio preview")
    ap.add_argument("--humanize", type=float, default=0.0, help="0..1: timing/velocity nuance and final ritardando")
    ap.add_argument("--movement", nargs="+", action="append", default=[], metavar="IMAGE",
                    help="symphony: repeat once per movement with that movement's page images (joined into one score)")
    ap.add_argument("--movement-names", nargs="*", default=None, help="names of the movements (e.g. 'I. Allegro')")
    ap.add_argument("--condensed", choices=["auto", "on", "off"], default="auto",
                    help="condensed full score (resting instruments' staves hidden): auto-detected by default")
    ap.add_argument("--guard-keys", action="store_true",
                    help="D37 playback guard: drop a key signature read inside a bar (after a note or rest of that bar) before "
                         "synchronisation and export; off by default, its effect is a separate measurement")
    from omr.music.studio import add_cli_options, options_from_args
    add_cli_options(ap)
    args = ap.parse_args(argv)
    if not args.image and not args.part and not args.movement:
        ap.error("give --image (score pages), --part (one per instrument) or --movement (one per movement)")

    def _read(p):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise SystemExit(f"cannot read {p}")
        return im

    tie = None if (args.no_tie_rescoring or str(args.tie_rescoring).lower() in ("", "none", "off")) else args.tie_rescoring
    system = OMRSystem(args.ckpt, args.detector if not args.no_markings else None, device=args.device, beam=args.beam,
                       lm_path=args.lm or None, sync_parts=not args.no_sync, soundfont=args.soundfont,
                       detector_class_conf=None if args.detector_class_conf in ("", "none") else args.detector_class_conf,
                       tie_rescoring=tie, guard_keys=args.guard_keys)
    if args.movement:
        tr = system.transcribe_symphony([[_read(p) for p in group] for group in args.movement], names=args.movement_names,
                                        deskew=not args.no_deskew, tempo=args.tempo)
    elif args.part:
        tr = system.transcribe_parts([[_read(p) for p in group] for group in args.part], deskew=not args.no_deskew, tempo=args.tempo)
    else:
        tr = system.transcribe([_read(p) for p in args.image], deskew=not args.no_deskew, tempo=args.tempo,
                               condensed=args.condensed)
    opts = options_from_args(args, args.humanize, args.soundfont)
    if not (args.style or args.perform or args.learn_style or args.humanize > 0):
        opts.audio_style = "natural"
    files = system.export(tr, args.out, humanize=args.humanize, studio=opts)
    print(json.dumps(tr.summary(), indent=1, default=str))
    md = (tr.studio_report or {}).get("analysis_markdown")
    if md:
        print("\n" + md)
    for pi, toks in enumerate(tr.part_tokens):
        print(f"\nPART {pi+1} [{tr.instruments[pi].name}]: {' '.join(toks)}")
    print("\nfiles:", json.dumps(files, indent=1, default=str))


if __name__ == "__main__":
    main()
