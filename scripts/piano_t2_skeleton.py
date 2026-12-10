"""Write the typing skeleton for the concerto's piano staves under protocol T2.

    python scripts/piano_t2_skeleton.py --geometry output/piano_train/geometry.json --crop-dir output/piano_train/crops \\
        --out assets/benchmarks/rach2_piano_t2_train.skeleton.json --role training
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROTOCOL_T2 = (
    "Per page / system / staff ('upper' = the piano's treble staff, 'lower' = its bass staff), fill 'key' (the key signature "
    "printed at this system's start on this staff: +n sharps or -n flats, 0 for none) and 'time' (the time signature printed at "
    "this system's start, e.g. 'C', 'C/', '3/4', '6/8', or null when none is printed there; a change printed inside the system "
    "goes on the entry after it as 'time'). Per bar, 'onsets' lists in time order one ENTRY per time at which at least one "
    "notehead of this staff starts (two voices unioned) and one entry per FULL-STAFF REST (a time at which no note of this staff "
    "sounds - a rest in one voice while another voice sounds is NOT entered). Entry fields: 'beat' = position in the bar in "
    "QUARTER notes from the barline (0, 0.5, 1, ...; triplet eighths 0, 0.333, 0.667; quintuplets 0, 0.4, 0.8 ...); 'heads' = "
    "every head that starts at this beat on this staff, TOP-DOWN, each {'p': the pitch as written with the accidental in force "
    "(key signature + an earlier accidental of the same line or space in the bar; e.g. 'Eb4', 'F#3', 'C5'), 'd': the WRITTEN "
    "value of that head ('whole', 'half', 'quarter', 'eighth', 'sixteenth', 'thirty_second', 'sixty_fourth'; a dot as "
    "'quarter.', two as 'quarter..'), 'tie': true when this head is tied to the next head of the same pitch, 'tuplet': 3 / 5 / 6 "
    "/ 7 when the head belongs to a tuplet (its written value stays the drawn one: a triplet eighth is 'eighth' with tuplet 3)}; "
    "'rest' = the written value of a full-staff rest (an entry with 'rest' has no 'heads'); 'grace': true on an entry of grace "
    "notes (small notes, give them the beat of the note they precede and put them BEFORE that note's entry); 'clef': 'G2' / 'F4' "
    "on the first entry after a clef change; 'ottava': '8va' / '8vb' on entries under an ottava line (the WRITTEN pitch, the line "
    "not applied); 'note': free text for anything unsure (say which reading you chose). A TIED CONTINUATION IS ENTERED: the "
    "continuation head appears at its own beat and the head it continues carries 'tie': true. A note drawn on this staff "
    "belongs to it even if its beam crosses to the other staff. Arpeggio signs, fingerings, dynamics, slurs and articulations "
    "are not entered.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--crop-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", choices=["training", "test"], required=True)
    args = ap.parse_args()
    geo = json.load(open(os.path.join(ROOT, args.geometry), encoding="utf-8"))
    pages = {}
    for key, g in sorted(geo.items()):
        systems = []
        for sy in g["systems"]:
            if sy["n_bars"] < 1:
                continue
            st = {}
            for role, default_clef in (("upper", "G2"), ("lower", "F4")):
                geo_st = sy[role]
                bars = []
                for k, b in enumerate(geo_st["bars"], 1):
                    crops = [f"{args.crop_dir}/{key}_s{sy['system']}_b{k}-{k}.png",
                             f"{args.crop_dir}/{key}_s{sy['system']}_b{k}-{k}_{role}_guided.png"]
                    bars.append({"bar": k, "x0": b["x0"], "x1": b["x1"], "clef": default_clef, "onsets": [], "crops": crops})
                st[role] = {"lines": geo_st["lines"], "spacing": geo_st["spacing"], "crop_box": geo_st["crop_box"], "key": None,
                            "time": None, "clef": default_clef, "bars": bars}
            systems.append({"system": sy["system"], "page_staff_indices": [sy["upper_staff"], sy["lower_staff"]],
                            "pair_method": sy["method"], "staves": st})
        if systems:
            pages[key] = {"file": g["file"], "systems": systems}
    out = {"name": f"D44 - the concerto's piano staves typed under protocol T2 ({args.role})", "pages_dir": "data/scores/rach2/pages",
           "role": args.role, "protocol": PROTOCOL_T2, "typing": {}, "geometry_source": args.geometry, "pages": pages}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    n = sum(len(b["bars"]) for p in pages.values() for s in p["systems"] for b in s["staves"].values())
    print(f"wrote {args.out}: {len(pages)} pages, {sum(len(p['systems']) for p in pages.values())} systems, {n} staff-bars")


if __name__ == "__main__":
    main()
