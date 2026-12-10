"""D37: the empty C2 truth file (the typing protocol and the page geometry, no notes) that each typist fills.

    python scripts/d37_c2_skeleton.py --geometry output/d37/c2_geometry.json --out assets/benchmarks/rach2_piano_chords.skeleton.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROTOCOL = (
    "One entry per ONSET of a piano staff: every time at which at least one notehead of that staff starts to sound. "
    "'beat' = the onset's position in the bar in QUARTER notes from the barline (0, 0.5, 1, 1.5, ... ; triplet eighths "
    "0, 0.333, 0.667), 'dur' = the written value of the onset's longest new note (whole, half, quarter, eighth, "
    "sixteenth, thirty_second; a dot as '.', e.g. 'quarter.'), 'spelled' = every notehead that starts at this onset, "
    "top-down, as written: letter, accidental in force ('b', '#', 'bb', '##' or nothing for a natural / no accidental - "
    "apply the key signature and earlier accidentals of the bar on the same line or space), octave (scientific pitch, "
    "middle C = C4), 'midi' = the same notes as MIDI numbers in the same order. Rules: the WRITTEN pitch (an 8va / 8vb "
    "line is NOT applied; note it in 'ottava'); two voices on one staff are UNIONED per onset (a stem-up and a stem-down "
    "note starting together are one onset); a TIED continuation is not a new onset (the note sounds from its first "
    "onset; a tie into the next bar adds nothing there); grace notes are EXCLUDED; rests are not onsets; a note written on "
    "the other staff (cross-staff beaming) belongs to the staff whose lines it is drawn on. 'clef' on a bar = the clef in "
    "force at its start (G2 treble, F4 bass); a clef change inside the bar goes on the first onset after it as 'clef'. "
    "Mark anything unsure in 'note' (free text) rather than guessing silently."
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--geometry", default="output/d37/c2_geometry.json")
    ap.add_argument("--crop-dir", default="output/d37/c2_crops")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g = json.load(open(os.path.join(ROOT, args.geometry), encoding="utf-8"))
    pages = {}
    for key, d in g.items():
        systems = []
        for s in d["systems"]:
            staves = {}
            for role, clef in (("upper", "G2"), ("lower", "F4")):
                st = s[role]
                bars = []
                for bi, b in enumerate(st["bars"]):
                    stem = f"{key}_s{s['system']}_b{bi + 1}-{bi + 1}"
                    bars.append({"bar": bi + 1, "x0": b["x0"], "x1": b["x1"], "clef": clef, "onsets": [],
                                 "crops": [f"{args.crop_dir}/{stem}.png", f"{args.crop_dir}/{stem}_{role}_guided.png"]})
                staves[role] = {"lines": st["lines"], "spacing": st["spacing"], "clef": clef, "bars": bars}
            systems.append({"system": s["system"], "page_staff_indices": [s["upper_staff"], s["lower_staff"]], "staves": staves})
        pages[key] = {"file": f"data/scores/rach2/pages/{d['file']}", "systems": systems}
    out = {"name": "C2 - the piano staves of the Rachmaninoff concerto (Op. 18, Gutheil 1901) typed by hand (D37)",
           "pages_dir": "data/scores/rach2/pages",
           "split": {"development": ["p001"], "held_out": ["p005", "p050"]},
           "split_note": "page 1 (bars 1-9, the opening chords) is development and never used for choices; pages 5 and 50 are held out "
                         "(page 50 picked mechanically by scripts/d37_pick_page.py: the most >= 3-head columns on the piano staves of pages 9-51)",
           "protocol": PROTOCOL,
           "typing": {"typist": None, "typed_at": None, "reconciled_by": None,
                      "note": "two independent typings (rach2_piano_chords.typing1.json / typing2.json) from the same skeleton; the "
                              "reconciled file carries reconciled_by and its SHA-256 is committed in rach2_piano_chords.sha256"},
           "geometry_source": args.geometry, "pages": pages}
    path = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    n_bars = sum(len(s["staves"][r]["bars"]) for p in pages.values() for s in p["systems"] for r in ("upper", "lower"))
    print(f"wrote {args.out}: {len(pages)} pages, {sum(len(p['systems']) for p in pages.values())} systems, {n_bars} staff-bars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
