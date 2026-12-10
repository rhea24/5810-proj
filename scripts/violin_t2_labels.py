"""Training staves from T2-V typings of violin parts (violin_t2_crops.py's protocol).

    OMR_CROP_TALL=1 python scripts/violin_t2_labels.py --skeleton assets/benchmarks/mendel64_t2_train.skeleton.json \\
        --typing "output/violin_t2/typings/mendel_p0*.json" --out data/page_crops_mendel_t2
"""
import argparse
import glob
import json
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KEYS = {0: "CM", 1: "GM", 2: "DM", 3: "AM", 4: "EM", 5: "BM", 6: "F#M", 7: "C#M",
        -1: "FM", -2: "BbM", -3: "EbM", -4: "AbM", -5: "DbM", -6: "GbM", -7: "CbM"}
VAL = {"whole": Fraction(4), "half": Fraction(2), "quarter": Fraction(1), "eighth": Fraction(1, 2), "sixteenth": Fraction(1, 4),
       "thirty_second": Fraction(1, 8), "sixty_fourth": Fraction(1, 16)}
TUP = {3: Fraction(2, 3), 5: Fraction(4, 5), 6: Fraction(4, 6), 7: Fraction(4, 7)}


def value(d, tuplet=None):
    base = d.rstrip(".")
    v = VAL.get(base)
    if v is None:
        return None
    dots = len(d) - len(base)
    v = v * (2 - Fraction(1, 2 ** dots))
    return v * TUP[tuplet] if tuplet in TUP else v


def bar_len(time):
    if time in ("C", "c"):
        return Fraction(4)
    if time in ("C/", "c/"):
        return Fraction(4)
    try:
        n, d = time.split("/")
        return Fraction(int(n) * 4, int(d))
    except Exception:
        return None


def time_token(t):
    return f"timeSignature-{t}"


def system_tokens(sy, time_in_force, chords=False):
    toks = ["clef-G2"]
    k = sy.get("key")
    if isinstance(k, int) and k in KEYS and k != 0:
        toks.append(f"keySignature-{KEYS[k]}")
    if sy.get("time"):
        toks.append(time_token(sy["time"]))
        time_in_force = sy["time"]
    off = 0
    for b in sy.get("bars", []):
        if b.get("time"):
            toks.append(time_token(b["time"]))
            time_in_force = b["time"]
        total = Fraction(0)
        for o in b.get("onsets", []):
            if "rest" in o:
                r = o["rest"]
                if isinstance(r, dict) and "multirest" in r:
                    toks.append(f"multirest-{int(r['multirest'])}")
                else:
                    toks.append(f"rest-{r}")
                    total += value(r) or 0
            elif isinstance(o.get("multirest"), int):
                toks.append(f"multirest-{o['multirest']}")
            elif o.get("heads"):
                h = o["heads"][0]
                if o.get("grace"):
                    toks.append(f"gracenote-{h['p']}_{h['d']}")
                    continue
                toks.append(f"note-{h['p']}_{h['d']}")
                if chords:
                    toks.extend(f"chord-{x['p']}" for x in o["heads"][1:] if x.get("p"))
                total += value(h["d"], h.get("tuplet")) or 0
                if h.get("tie"):
                    toks.append("tie")
        toks.append("barline")
        L = bar_len(time_in_force) if time_in_force else None
        if L is not None and total and abs(total - L) > Fraction(1, 64):
            off += 1
    return toks, time_in_force, off


def main():
    import cv2
    from omr.inference.page import PagePipeline
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skeleton", required=True)
    ap.add_argument("--typing", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="mendel")
    ap.add_argument("--chords", action="store_true", help="D53: label a stack's lower heads as chord-<pitch> tokens")
    ap.add_argument("--pages-dir", default=None, help="the pages' folder when the skeleton's pages_dir is not it")
    args = ap.parse_args()
    skel = json.load(open(os.path.join(ROOT, args.skeleton), encoding="utf-8"))
    files = sorted({f for pat in args.typing for f in glob.glob(os.path.join(ROOT, pat))})
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    pipe = PagePipeline(None)
    index, skipped, off_bars, n_bars = [], [], 0, 0
    for f in files:
        ty = json.load(open(f, encoding="utf-8"))
        key = ty["page"]
        if key not in skel["pages"]:
            continue
        sk = skel["pages"][key]
        img = cv2.imread(os.path.join(ROOT, args.pages_dir or skel["pages_dir"], sk["file"]), cv2.IMREAD_GRAYSCALE)
        page = pipe.analyze(img, deskew=True)
        time_in_force = None
        for tsys in ty["systems"]:
            ss = sk["systems"][tsys["system"]]
            toks, time_in_force, off = system_tokens(tsys, time_in_force, args.chords)
            off_bars += off
            n_bars += len(tsys.get("bars", []))
            if not any(t.startswith(("note-", "rest-", "multirest-")) for t in toks):
                skipped.append(f"{key} s{tsys['system']}: nothing typed")
                continue
            s = min(page.staves, key=lambda s: sum(abs(a - b) for a, b in zip(s.lines, ss["lines"])))
            if sum(abs(a - b) for a, b in zip(s.lines, ss["lines"])) > 5 * ss["spacing"]:
                skipped.append(f"{key} s{tsys['system']}: no analysed staff matches the typed lines")
                continue
            x0, y0, x1, y1 = s.crop_box
            im = page.image[y0:y1 + 1, x0:x1 + 1]
            name = f"{args.prefix}_{key}_s{tsys['system']}.png"
            cv2.imwrite(os.path.join(out, name), im)
            index.append({"id": f"{args.prefix}t2v_{key}_s{tsys['system']}", "image": f"{os.path.basename(out)}/{name}",
                          "semantic": toks, "source": os.path.basename(f), "full_staff": True,
                          "width": int(im.shape[1]), "height": int(im.shape[0])})
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
    rep = {"samples": len(index), "skipped": skipped, "bars": n_bars, "bars_not_adding_up": off_bars,
           "env": {k: v for k, v in os.environ.items() if k.startswith("OMR_")}, "files": [os.path.basename(f) for f in files]}
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(f"{len(index)} staves; {n_bars} bars, {off_bars} not adding up to their time signature; skipped {len(skipped)}: {skipped[:5]}")


if __name__ == "__main__":
    main()
