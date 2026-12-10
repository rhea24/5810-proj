"""T1 - the printed tempo indications of a real score, read by the pipeline's tempo reader (no recognizer, CPU).

    python scripts/eval_tempo_marks.py --pages 1-24 --out output/eval_d41/t1_d41_dev.json
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TOL_X, TOL_BPM = 0.15, 0.05


def parse_pages(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def read_events(pages, meter, pp):
    import cv2
    from omr.inference.tempo import (TEMPO_D41B, TEMPO_D41C, detect_tempo, later_system_tempo_ok, local_convention, mark_glyph,
                                     metronome_in_quarters,
                                     metronome_value, scan_tempo_words, score_glyph_convention)
    analysed = []
    for p in pages:
        img = cv2.imread(os.path.join(ROOT, "data", "scores", "rach2", "pages", f"p{p:03d}.png"), cv2.IMREAD_GRAYSCALE)
        res = pp.analyze(img)
        # only the image and the staves are kept: whole analysed pages run out of memory on long reads
        from types import SimpleNamespace
        analysed.append((p, SimpleNamespace(image=res.image, staves=res.staves)))
        del res
    glyphs_on = TEMPO_D41B or TEMPO_D41C
    convention, evidence = score_glyph_convention([r for _, r in analysed]) if glyphs_on else (None, [])
    events, widths = [], {}
    first_done = False
    for idx, (p, res) in enumerate(analysed):
        conv = (local_convention(evidence, idx) if TEMPO_D41C else convention) if glyphs_on else None
        systems = {}
        for i, s in enumerate(res.staves):
            systems.setdefault(s.system, []).append(i)
        order = sorted(systems, key=lambda k: min(res.staves[i].top for i in systems[k]))
        for k, sy in enumerate(order):
            staves = [res.staves[i] for i in sorted(systems[sy], key=lambda i: res.staves[i].top)]
            x0 = min(s.x0 for s in staves)
            widths[(p, k)] = max(s.x1 for s in staves) - x0
            path = "heading" if not first_done else "system-start"
            bpm, src, txt = detect_tempo(res.image, staves[:1], default=-1)
            glyph = mark_glyph(res.image, staves[0]) if (glyphs_on and bpm > 0 and src != "default") else None
            if bpm > 0 and src != "default" and path == "system-start" and not later_system_tempo_ok(src, txt, glyph):
                events.append({"page": p, "system": k, "x": x0, "kind": "dropped", "figure": bpm, "path": path, "ocr": txt})
                bpm = -1
            if bpm > 0 and src != "default":
                q = metronome_value(bpm, src, txt, glyph, conv) if glyphs_on else metronome_in_quarters(bpm, src, txt, meter)
                events.append({"page": p, "system": k, "x": x0, "kind": "absolute", "bpm": q, "figure": bpm, "source": src,
                               "glyph": glyph, "path": path, "ocr": txt})
            for w in scan_tempo_words(res.image, staves):
                events.append({"page": p, "system": k, "x": w["x"], "kind": w["kind"], "bpm": w.get("bpm"),
                                "factor": w.get("factor"), "word": w.get("word"), "path": "scan", "ocr": w.get("ocr")})
            first_done = True
        print(f"page {p}: {len(order)} systems, events so far {len(events)}", flush=True)
    glyphs = {"convention": convention, "evidence": [dict(e, page=pages[e["page"]]) for e in evidence]}
    return events, widths, glyphs


def score(events, widths, truth, pages):
    marks = [m for m in truth["marks"] if m["page"] in pages]
    absolutes = marks + [w for w in truth["words"] if w["page"] in pages and w["kind"] == "absolute"]
    def near(e, t):
        systems = [t["system"]] + list(t.get("alt_systems") or [])
        return (e["page"] == t["page"] and e["system"] in systems
                and abs(e["x"] - t["x"]) <= TOL_X * widths.get((t["page"], e["system"]), widths.get((t["page"], t["system"]), 1400)))
    rows, hit, wrong = [], 0, 0
    for m in marks:
        cands = [e for e in events if e["kind"] == "absolute" and near(e, m)]
        ok = [e for e in cands if e["bpm"] and abs(e["bpm"] - m["quarter_bpm"]) <= TOL_BPM * m["quarter_bpm"]]
        hit += bool(ok)
        wrong += bool(cands and not ok)
        rows.append({"page": m["page"], "system": m["system"], "text": m["text"], "truth_quarter_bpm": m["quarter_bpm"],
                     "read": [(e["bpm"], e["path"], e.get("ocr")) for e in cands], "hit": bool(ok)})
    false = {}
    for e in events:
        if e["kind"] != "absolute" or e["page"] not in pages:
            continue
        if any(near(e, t) for t in absolutes):
            continue
        false.setdefault((e["page"], e["system"], e["bpm"]), e)
    words = [w for w in truth["words"] if w["page"] in pages and w["kind"] in ("rit", "a_tempo", "relative")]
    w_hit = sum(1 for w in words if any(e["kind"] == w["kind"] and near(e, w) for e in events))
    return {"marks": len(marks), "marks_hit": hit, "marks_read_wrong_bpm": wrong, "false_absolute": len(false),
            "false_absolute_events": [{"page": k[0], "system": k[1], "bpm": k[2], "path": v["path"], "ocr": v.get("ocr")} for k, v in false.items()],
            "words": len(words), "words_hit": w_hit, "mark_rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--truth", default="assets/benchmarks/rach2_tempo_marks.json")
    ap.add_argument("--pages", default="1-40")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from omr.inference.page import PagePipeline
    from omr.inference.tempo import TEMPO_D41, TEMPO_D41B, TEMPO_D41C, TEMPO_D42
    truth = json.load(open(os.path.join(ROOT, args.truth), encoding="utf-8"))
    pages = parse_pages(args.pages)
    t0 = time.time()
    events, widths, glyphs = read_events(pages, truth["metre"], PagePipeline(None))
    out = {"benchmark": "T1", "truth": args.truth, "config": (("D42 + " if TEMPO_D42 else "") + ("D41c" if TEMPO_D41C else "D41b" if TEMPO_D41B else "D41 (metre)" if TEMPO_D41 else "base")), "pages": pages, "glyphs": glyphs,
           "metre_given": truth["metre"], "seconds": round(time.time() - t0, 1), "splits": {}, "events": events}
    for name, (a, b) in truth["split"].items():
        sub = [p for p in pages if a <= p <= b]
        if sub:
            out["splits"][name] = {"pages": [sub[0], sub[-1]], **score(events, widths, truth, sub)}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for name, s in out["splits"].items():
        print(f"T1 {out['config']} {name} pages {s['pages']}: marks {s['marks_hit']} of {s['marks']} (wrong bpm {s['marks_read_wrong_bpm']}), "
              f"false absolute {s['false_absolute']}, words {s['words_hit']} of {s['words']}")
        for r in s["mark_rows"]:
            print(f"   p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']} {'HIT' if r['hit'] else 'miss'}")
        for f in s["false_absolute_events"]:
            print(f"   false: {f}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
