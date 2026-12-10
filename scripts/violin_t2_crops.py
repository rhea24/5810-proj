"""Typing crops, staff geometry and the T2 skeleton for single-staff violin parts (CPU, no recognizer).

    python scripts/violin_t2_crops.py --pages-dir data/scores/mendelssohn64/pages --pages 1 6 12 \\
        --out-dir output/violin_t2/mendel_dev --skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json \\
        --name "D49 - Mendelssohn Op. 64 solo violin, development" --role development
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from omr.inference.page import PagePipeline  # noqa: E402

STEPS = "CDEFGAB"
G2_BOTTOM = 4 * 7 + 2  # E4

PROTOCOL_V = (
    "Protocol T2-V (single-staff violin parts). Per page and system (one staff per system), fill 'key' (the key signature "
    "printed at the system's start: +n sharps or -n flats, 0 for none) and 'time' (the time signature printed at the system's "
    "start, e.g. 'C', 'C/', '3/4', '6/8', or null when none is printed there). Then 'bars': the system's bars IN ORDER, one "
    "object per printed bar (count the printed barlines; the crop pieces overlap slightly - a bar seen in two pieces is "
    "entered once; a bar that runs on into the next system is entered in both, each with the notes printed on that system). "
    "Each bar: {'onsets': [...], 'time': a time signature printed inside the system at this bar's start, else absent}. "
    "'onsets' lists in time order one ENTRY per time at which at least one notehead starts, and one entry per rest. Entry "
    "fields: 'beat' = position in the bar in QUARTER notes from the barline (0, 0.5, 1, ...; triplet eighths 0, 0.333, "
    "0.667; sixteenth sextuplets 0, 0.167, ...); 'heads' = every head that starts at this beat, TOP-DOWN (double stops and "
    "chords: every head of the stack), each {'p': the pitch as written with the accidental in force (key signature + an "
    "earlier accidental of the same line or space in the bar), e.g. 'E6', 'F#5', 'Bb3', 'd': the WRITTEN value of that head "
    "('whole', 'half', 'quarter', 'eighth', 'sixteenth', 'thirty_second', 'sixty_fourth'; a dot as 'quarter.', two as "
    "'quarter..'), 'tie': true when tied to the next head of the same pitch, 'tuplet': 3 / 5 / 6 / 7 when the head belongs to a "
    "tuplet (its written value stays the drawn one)}; 'rest' = the written value of a rest (an entry with 'rest' has no "
    "'heads'; a whole-bar rest is 'whole'; a multi-bar rest of n bars is {'multirest': n} and counts as ONE bar entry); "
    "'grace': true on an entry of grace notes (small notes before a main note: give them the main note's beat and put them "
    "BEFORE it); 'ottava': '8va' on entries under an 8va line (the WRITTEN pitch, the line not applied); 'note': free text for "
    "anything unsure. A TIED CONTINUATION IS ENTERED at its own beat. Small cue notes (the orchestra's notes printed small "
    "inside a rest) are NOT entered - the rest under them is. Red dashed lines in a crop mark halfway to the neighbouring systems: ink beyond them belongs to the system above or below. Harmonics (diamond or small-circle heads): enter the written "
    "head. Pitches far above the staff: read the ruled names in the crop's left margin (they name every line and space up "
    "to eight spacings above the staff). Fingerings, bowings, dynamics, slurs and articulations are not entered.")


def spanning_columns(binary, s):
    sp = float(s.spacing)
    y0, y1 = int(round(s.lines[0])), int(round(s.lines[-1]))
    x0, x1 = int(s.x0), int(s.x1)
    band = cv2.dilate(binary[y0:y1 + 1, x0:x1 + 1], np.ones((1, 3), np.uint8)) > 0
    frac = band.mean(axis=0)
    above = binary[max(0, int(y0 - 1.5 * sp)):max(0, int(y0 - 0.5 * sp)), x0:x1 + 1] > 0
    below = binary[int(y1 + 0.5 * sp):int(y1 + 1.5 * sp), x0:x1 + 1] > 0
    ok = (frac >= 0.9) & ((above.mean(axis=0) if above.size else 0) < 0.5) & ((below.mean(axis=0) if below.size else 0) < 0.5)
    return [int(x0 + c) for c in np.where(ok)[0]]


def draw_guides(big, staff, ya, xa, z, above=16, below=10):
    margin = int(14 * z)
    out = np.full((big.shape[0], big.shape[1] + margin, 3), 255, np.uint8)
    out[:, margin:] = big
    sp = float(staff.spacing)
    for k in range(-below, 8 + above + 1):
        y = (staff.lines[-1] - k * sp / 2.0 - ya) * z
        if y < 0 or y >= out.shape[0]:
            continue
        d = G2_BOTTOM + k
        name = f"{STEPS[d % 7]}{d // 7}"
        if not (0 <= k <= 8 and k % 2 == 0):
            colour = (235, 200, 160) if k % 2 else (200, 215, 235)
            for x in range(margin, out.shape[1], int(6 * z)):
                cv2.line(out, (x, int(y)), (min(out.shape[1] - 1, x + int(2 * z)), int(y)), colour, 1)
        cv2.putText(out, name, (2, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.11 * z, (0, 120, 0) if k % 2 == 0 else (160, 60, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pages-dir", required=True)
    ap.add_argument("--pages", type=int, nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skeleton", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--role", default="development")
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--pieces", type=int, default=3)
    args = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(args.out_dir, exist_ok=True)
    pipe = PagePipeline(None)
    pages = {}
    for n in args.pages:
        key = f"p{n:03d}"
        page = pipe.analyze(cv2.imread(os.path.join(args.pages_dir, key + ".png"), cv2.IMREAD_GRAYSCALE), deskew=True)
        order = sorted(range(len(page.staves)), key=lambda i: page.staves[i].top)
        systems = []
        for sysno, si in enumerate(order):
            s = page.staves[si]
            sp = float(s.spacing)
            x0, x1 = int(s.x0), int(s.x1)
            cols = spanning_columns(page.binary, s)
            cuts = [x0]
            for j in range(1, args.pieces):
                target = x0 + (x1 - x0) * j / args.pieces
                near = [c for c in cols if abs(c - target) < 0.12 * (x1 - x0)]
                cuts.append(min(near, key=lambda c: abs(c - target)) if near else int(target))
            cuts.append(x1)
            ya = max(0, int(s.lines[0] - 8.5 * sp))
            yb = min(page.image.shape[0] - 1, int(s.lines[-1] + 5.5 * sp))
            if sysno + 1 < len(order):
                yb = min(yb, int(page.staves[order[sysno + 1]].lines[0] - 1.0 * sp))
            if sysno > 0:
                ya = max(ya, int(page.staves[order[sysno - 1]].lines[-1] + 1.0 * sp))
            crops = []
            for j in range(args.pieces):
                xa = max(0, int(cuts[j] - (2.5 * sp if j else 3 * sp)))
                xb = min(page.image.shape[1] - 1, int(cuts[j + 1] + 2.5 * sp))
                big = cv2.cvtColor(cv2.resize(page.image[ya:yb + 1, xa:xb + 1], None, fx=args.zoom, fy=args.zoom,
                                              interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
                guided = draw_guides(big, s, ya, xa, args.zoom)
                mids = []
                if sysno > 0:
                    mids.append((page.staves[order[sysno - 1]].lines[-1] + s.lines[0]) / 2.0)
                if sysno + 1 < len(order):
                    mids.append((s.lines[-1] + page.staves[order[sysno + 1]].lines[0]) / 2.0)
                for my in mids:
                    yy = int((my - ya) * args.zoom)
                    if 0 <= yy < guided.shape[0]:
                        for x in range(0, guided.shape[1], int(8 * args.zoom)):
                            cv2.line(guided, (x, yy), (min(guided.shape[1] - 1, x + int(4 * args.zoom)), yy), (0, 0, 255), 2)
                strip = np.full((int(12 * args.zoom), guided.shape[1], 3), 255, np.uint8)
                cv2.putText(strip, f"page {n}  system {sysno + 1}  piece {j + 1} of {args.pieces}", (10, int(9 * args.zoom)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
                fn = os.path.join(args.out_dir, f"{key}_s{sysno}_piece{j + 1}.png").replace("\\", "/")
                cv2.imwrite(fn, np.vstack([strip, guided]), [cv2.IMWRITE_PNG_COMPRESSION, 3])
                crops.append(fn)
            systems.append({"system": sysno, "page_staff_index": si, "lines": [int(v) for v in s.lines], "spacing": sp,
                            "x_range": [x0, x1], "crop_box": [int(v) for v in s.crop_box], "crops": crops,
                            "key": None, "time": None, "bars": []})
            print(f"{key} system {sysno}: staff {si}, x {x0}-{x1}, pieces cut at {cuts}")
        pages[key] = {"file": key + ".png", "angle": page.angle, "systems": systems}
    out = {"name": args.name, "pages_dir": args.pages_dir.replace("\\", "/"), "role": args.role, "protocol": PROTOCOL_V,
           "typing": {}, "pages": pages}
    os.makedirs(os.path.dirname(args.skeleton) or ".", exist_ok=True)
    json.dump(out, open(args.skeleton, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    print("skeleton ->", args.skeleton, sum(len(p["systems"]) for p in pages.values()), "systems")


if __name__ == "__main__":
    main()
