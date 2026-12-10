"""Turn T2 typings of the concerto's piano staves into training crops with reader labels, or into onset truth.

    python scripts/piano_t2_labels.py labels --typing assets/benchmarks/rach2_piano_t2_train.typing_*.json --out data/page_crops_rach2_t2
    python scripts/piano_t2_labels.py truth --typing assets/benchmarks/rach2_piano_t2_test.json --out assets/benchmarks/rach2_piano_c2c.json
"""
import argparse
import glob
import json
import os
import re
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VALUES = [("whole", Fraction(4)), ("half", Fraction(2)), ("quarter", Fraction(1)), ("eighth", Fraction(1, 2)),
          ("sixteenth", Fraction(1, 4)), ("thirty_second", Fraction(1, 8)), ("sixty_fourth", Fraction(1, 16))]
VAL = dict(VALUES)
TUPLET = {3: Fraction(2, 3), 5: Fraction(4, 5), 6: Fraction(4, 6), 7: Fraction(4, 7), 2: Fraction(3, 2)}
KEYS = {0: "CM", 1: "GM", 2: "DM", 3: "AM", 4: "EM", 5: "BM", 6: "F#M", 7: "C#M",
        -1: "FM", -2: "BbM", -3: "EbM", -4: "AbM", -5: "DbM", -6: "GbM", -7: "CbM"}
LET = "CDEFGAB"
SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def value(d):
    m = re.match(r"^([a-z_]+)(\.*)$", d or "")
    v = VAL[m.group(1)]
    add = v
    for _ in range(len(m.group(2))):
        add /= 2
        v += add
    return v


def plain_value(q):
    for name, v in VALUES:
        for dots, f in ((0, 1), (1, Fraction(3, 2)), (2, Fraction(7, 4))):
            if v * f == q:
                return name + "." * dots
    return None


def height(p):
    m = re.match(r"^([A-G])(#{1,2}|b{1,2})?(-?\d)$", p)
    return int(m.group(3)) * 7 + LET.index(m.group(1))


def midi(p):
    m = re.match(r"^([A-G])(#{1,2}|b{1,2})?(-?\d)$", p)
    acc = m.group(2) or ""
    return (int(m.group(3)) + 1) * 12 + SEMI[m.group(1)] + acc.count("#") - acc.count("b")


def bar_len(time):
    if time in (None, "C", "C/", "2/2", "4/4"):
        return Fraction(4)
    m = re.match(r"^(\d+)/(\d+)$", str(time))
    return Fraction(int(m.group(1)) * 4, int(m.group(2))) if m else Fraction(4)


CROP_CUT = {("p065", 0): "the pipeline's crop starts at x 508, the system's music at 178 (typist M)",
            ("p053", 1): "the pipeline's crop starts at x 389, bar 1 at 290 (typist E)"}


def normalize_staff(st):
    st = json.loads(json.dumps(st))
    repaired = False
    extra = st.get("printed_bars_outside_skeleton") or []
    if extra:
        st["bars"] = sorted([{"bar": f"x{b.get('printed_bar', k)}", "x0": b.get("x0"), "x1": b.get("x1"), "onsets": b["onsets"]}
                             for k, b in enumerate(extra)] + st["bars"], key=lambda b: b.get("x0") or 0)
        repaired = True
    bars, time, usable = [], st.get("time") or st.get("_time_in_force"), True
    nb = len(st["bars"])
    for bi, b in enumerate(st["bars"]):
        for e in b["onsets"]:
            if e.get("time"):
                time = e["time"]
        L = float(bar_len(time))
        end = 0.0
        for e in b["onsets"]:
            if e.get("grace"):
                continue
            if "rest" in e:
                end = max(end, e["beat"] + float(value(e["rest"]) * TUPLET.get(e.get("tuplet"), 1)))
            for h in e.get("heads") or []:
                end = max(end, e["beat"] + float(value(h["d"]) * TUPLET.get(h.get("tuplet"), 1)))
        if b["onsets"] and end > L + 0.25 and abs(end / L - round(end / L)) > 0.05:
            usable = False
        if b["onsets"] and 0 < bi < nb - 1 and end < L - 0.25:
            usable = False
        if any(e.get("beat", 0) >= L - 1e-6 for e in b["onsets"]):
            k = 0
            while True:
                part = [dict(e, beat=round(e["beat"] - k * L, 4)) for e in b["onsets"] if k * L - 1e-6 <= e["beat"] < (k + 1) * L - 1e-6]
                if not part:
                    break
                bars.append(dict(b, onsets=part, bar=f"{b['bar']}.{k + 1}"))
                k += 1
            repaired = True
        else:
            bars.append(b)
    st["bars"] = bars
    return st, repaired, usable


def staff_tokens(st):
    first = next((e for b in st["bars"] for e in b["onsets"]), {})
    start_clef = first.get("clef") or st["bars"][0].get("clef") or st.get("clef") or "G2"
    head = [f"clef-{start_clef}"]
    if st.get("key"):
        head.append(f"keySignature-{KEYS[int(st['key'])]}")
    if st.get("time"):
        head.append(f"timeSignature-{st['time']}")
    bars, time = [], st.get("time") or st.get("_time_in_force")
    clef_now = head[0][len("clef-"):]
    for b in st["bars"]:
        toks = []
        ents = b["onsets"]
        L = bar_len(time)
        main = [e for e in ents if not e.get("grace")]
        held = []
        for k, e in enumerate(ents):
            if e.get("time"):
                time = e["time"]
                L = bar_len(time)
                toks.append(f"timeSignature-{time}")
            if e.get("clef") and e["clef"] != clef_now:
                toks.append(f"clef-{e['clef']}")
                clef_now = e["clef"]
            beat = Fraction(e["beat"]).limit_denominator(60)
            if e.get("grace"):
                hs = e.get("heads") or []
                if hs:
                    toks.append(f"gracenote-{hs[0]['p']}_{hs[0]['d']}")
                continue
            if "rest" in e:
                toks.append(f"rest-{e['rest']}")
                held = [(p, end) for p, end in held if end > beat + Fraction(1, 64)]
                continue
            new = e.get("heads") or []
            held = [(p, end) for p, end in held if end > beat + Fraction(1, 64)]
            new_p = [h["p"] for h in new]
            sounding = list(dict.fromkeys(new_p + [p for p, _ in held if p not in new_p]))
            sounding.sort(key=height, reverse=True)
            nxt = next((Fraction(f["beat"]).limit_denominator(60) for f in main if Fraction(f["beat"]).limit_denominator(60) > beat), L)
            gap = nxt - beat
            name = plain_value(gap) if not any(h.get("tuplet") for h in new) else None
            if name is None:
                name = min((h["d"] for h in new), key=value) if new else "eighth"
            toks.append(f"note-{sounding[0]}_{name}")
            toks.extend(f"chord-{p}" for p in sounding[1:])
            for h in new:
                end = beat + value(h["d"]) * TUPLET.get(h.get("tuplet"), 1)
                held.append((h["p"], end))
            cont = any(end > nxt + Fraction(1, 64) for p, end in held if p in sounding) or any(h.get("tie") for h in new)
            if cont:
                toks.append("tie")
        toks.append("barline")
        bars.append(toks)
    return head, bars


def labels(args):
    import cv2
    from omr.inference.page import PagePipeline
    files = sorted({f for pat in args.typing for f in glob.glob(os.path.join(ROOT, pat))})
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    vocab = set(json.load(open(os.path.join(ROOT, "data/vocab/semantic_v3.json"))))
    pipe = PagePipeline(None)
    index, unknown, n_staves = [], {}, 0
    for f in files:
        doc = json.load(open(f, encoding="utf-8"))
        for key, P in doc["pages"].items():
            typed = [s for s in P["systems"] if any(b["onsets"] for st in s["staves"].values() for b in st["bars"])]
            if not typed:
                continue
            img = cv2.imread(os.path.join(ROOT, "data/scores/rach2/pages", P["file"]), cv2.IMREAD_GRAYSCALE)
            page = pipe.analyze(img, deskew=True)
            time_in_force = None
            for sy in typed:
                printed = [st.get("time") for st in sy["staves"].values() if st.get("time")]
                if printed:
                    time_in_force = printed[0]
                for st in sy["staves"].values():
                    st["_time_in_force"] = time_in_force
                later = [e["time"] for st in sy["staves"].values() for b in st["bars"] for e in b["onsets"] if e.get("time")]
                if later:
                    time_in_force_after = later[-1]
                else:
                    time_in_force_after = time_in_force
                for role, st in sy["staves"].items():
                    if not any(b["onsets"] for b in st["bars"]):
                        continue
                    s = min(page.staves, key=lambda s: sum(abs(a - b) for a, b in zip(s.lines, st["lines"])))
                    if sum(abs(a - b) for a, b in zip(s.lines, st["lines"])) > 5 * st["spacing"]:
                        print(f"{key} s{sy['system']} {role}: no analysed staff matches the typed lines - skipped")
                        continue
                    if (key, sy["system"]) in CROP_CUT:
                        print(f"{key} s{sy['system']} {role}: {CROP_CUT[(key, sy['system'])]} - skipped")
                        continue
                    st, repaired, usable = normalize_staff(st)
                    if not usable:
                        print(f"{key} s{sy['system']} {role}: bars do not fit the printed ones (a free or mis-split bar) - skipped")
                        continue
                    head, bars = staff_tokens(st)
                    x0, y0, x1, y1 = s.crop_box
                    last_x1 = max((b.get("x1") or 0) for b in st["bars"])
                    full_ok = last_x1 >= x1 - 3 * s.spacing
                    crop = page.image[y0:y1 + 1, x0:x1 + 1]
                    n_staves += 1
                    for k in range(1, len(bars) + 1):
                        if k < len(bars) and (not args.prefixes or repaired):
                            continue
                        if k == len(bars) and not full_ok:
                            continue
                        toks = head + [t for b in bars[:k] for t in b]
                        if k < len(bars):
                            cut = int(st["bars"][k - 1]["x1"] - x0 + 0.6 * s.spacing)
                            im = crop[:, :max(8, min(crop.shape[1], cut))]
                        else:
                            im = crop
                        for t in toks:
                            if t not in vocab:
                                unknown[t] = unknown.get(t, 0) + 1
                        name = f"{key}_s{sy['system']}_{role}_b{k}.png"
                        cv2.imwrite(os.path.join(out, name), im)
                        index.append({"id": f"rach2t2_{key}_s{sy['system']}_{role}_b{k}", "image": f"{os.path.basename(out)}/{name}",
                                      "semantic": toks, "source": os.path.basename(f), "full_staff": k == len(bars),
                                      "width": int(im.shape[1]), "height": int(im.shape[0])})
                time_in_force = time_in_force_after
    keep = [e for e in index if all(t in vocab for t in e["semantic"])]
    # every sample is written: the trainer drops those with tokens outside its vocabulary
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
    json.dump({"staves": n_staves, "samples": len(index), "kept_in_vocab": len(keep), "unknown_tokens": unknown,
               "files": [os.path.basename(f) for f in files]}, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(f"{n_staves} typed staves -> {len(index)} samples, {len(keep)} with every token in semantic_v3; unknown: {unknown}")


def truth(args):
    files = sorted({f for pat in args.typing for f in glob.glob(os.path.join(ROOT, pat))})
    assert len(files) == 1, files
    doc = json.load(open(files[0], encoding="utf-8"))
    out = json.loads(json.dumps(doc))
    out["name"] = doc["name"].replace("protocol T2", "protocol T2, as C2 onsets")
    out["protocol_c2_from_t2"] = ("per onset the heads that START there (a tied continuation and grace notes left out), top-down, "
                                  "'dur' the longest written value among them, 'midi' their MIDI numbers")
    for P in out["pages"].values():
        for sy in P["systems"]:
            for st in sy["staves"].values():
                extra = st.pop("printed_bars_outside_skeleton", None) or []
                if extra:
                    st["bars"] = sorted(st["bars"] + [{"bar": f"x{b.get('printed_bar', k)}", "x0": b.get("x0"), "x1": b.get("x1"),
                                                       "clef": st.get("clef"), "onsets": b["onsets"]} for k, b in enumerate(extra)],
                                        key=lambda b: b.get("x0") or 0)
                tied = set()
                for b in st["bars"]:
                    ons = []
                    for e in b["onsets"]:
                        if e.get("grace") or "rest" in e:
                            continue
                        heads = e.get("heads") or []
                        hs = [h for h in heads if h["p"] not in tied]
                        tied -= {h["p"] for h in heads}
                        tied |= {h["p"] for h in heads if h.get("tie")}
                        if not hs:
                            continue
                        o = {"beat": e["beat"], "dur": max((h["d"] for h in hs), key=value), "spelled": [h["p"] for h in hs],
                             "midi": [midi(h["p"]) for h in hs]}
                        for k in ("clef", "ottava", "note"):
                            if e.get(k):
                                o[k] = e[k]
                        ons.append(o)
                    b["onsets"] = ons
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["labels", "truth"])
    ap.add_argument("--typing", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefixes", action="store_true", default=True)
    args = ap.parse_args()
    labels(args) if args.cmd == "labels" else truth(args)


if __name__ == "__main__":
    main()
