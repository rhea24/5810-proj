"""Read single-staff violin pages and score them against T2-V typings (violin_t2_crops.py's protocol).

    python scripts/violin_eval.py read --tag v8 --pages-dir data/scores/mendelssohn64/pages --pages 1 6 12 [--ckpt ...]
    python scripts/violin_eval.py score --tag v8 --skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json \\
        --typing output/violin_t2/typings/mendel_p*.json --out output/violin_eval/dev_v8.json
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from omr import DEFAULT_CKPT, DEFAULT_TIE_RESCORING  # noqa: E402

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACC = {"": 0, "#": 1, "##": 2, "b": -1, "bb": -2, "n": 0, "N": 0}
RX = re.compile(r"^([A-G])(##|#|bb|b|n|N)?(-?\d)$")
STEPS = "CDEFGAB"
G2_TOP, G2_BOTTOM = 5 * 7 + 3, 4 * 7 + 2  # F5, E4 as diatonic steps


def midi(p):
    m = RX.match(p or "")
    if not m:
        return None
    return 12 * (int(m.group(3)) + 1) + PC[m.group(1)] + ACC[m.group(2) or ""]


def step(p):
    m = RX.match(p or "")
    return int(m.group(3)) * 7 + STEPS.index(m.group(1)) if m else None


def ledger_lines(p):
    st = step(p)
    if st is None:
        return 0
    if st >= G2_TOP + 2:
        return (st - G2_TOP) // 2
    if st <= G2_BOTTOM - 2:
        return (G2_BOTTOM - st) // 2
    return 0


def ledger_class(n):
    return "0" if n == 0 else ("1-2" if n <= 2 else ("3-4" if n <= 4 else "5+"))


def read(args):
    import cv2
    from omr.inference.page import PagePipeline
    from omr.inference.recognize import StaffRecognizer
    out = os.path.join(ROOT, "output", "violin_eval", "reads", args.tag)
    os.makedirs(out, exist_ok=True)
    tie = os.path.join(ROOT, args.tie) if args.tie else None
    pipe = PagePipeline(StaffRecognizer(os.path.join(ROOT, args.ckpt), device=args.device, tie_rescoring=tie))
    env = {k: v for k, v in os.environ.items() if k.startswith("OMR_")}
    for n in args.pages:
        img = cv2.imread(os.path.join(ROOT, args.pages_dir, f"p{n:03d}.png"), cv2.IMREAD_GRAYSCALE)
        page = pipe.run(img, deskew=True)
        j = page.to_json()
        j["env"], j["ckpt"] = env, args.ckpt
        json.dump(j, open(os.path.join(out, f"p{n:03d}.json"), "w"))
        print(args.tag, "read page", n, len(page.staves), "staves", flush=True)


def truth_events(system):
    ev = []
    for b in system.get("bars", []):
        for o in b.get("onsets", []):
            if "rest" in o:
                r = o["rest"]
                if isinstance(r, dict) and "multirest" in r:
                    ev.append({"k": "multirest", "n": r["multirest"]})
                else:
                    ev.append({"k": "rest", "d": r})
            elif isinstance(o.get("multirest"), int):
                ev.append({"k": "multirest", "n": o["multirest"]})
            elif o.get("heads"):
                h = o["heads"][0]
                ev.append({"k": "grace" if o.get("grace") else "note", "p": h.get("p"), "m": midi(h.get("p")),
                           "d": h.get("d"), "heads": [x.get("p") for x in o["heads"]], "tuplet": h.get("tuplet")})
    return ev


def read_events(tokens):
    ev = []
    for t in tokens:
        if t.startswith(("note-", "gracenote-")):
            body = t.split("-", 1)[1]
            pitch, _, dur = body.partition("_")
            dur = dur.replace("_fermata", "") or None
            ev.append({"k": "grace" if t.startswith("grace") else "note", "p": pitch, "m": midi(pitch), "d": dur, "heads": [pitch]})
        elif t.startswith("chord-") and ev and ev[-1]["k"] in ("note", "grace"):
            ev[-1]["heads"].append(t.split("-", 1)[1])
        elif t.startswith("rest-"):
            ev.append({"k": "rest", "d": t.split("-", 1)[1].replace("_fermata", "")})
        elif t.startswith("multirest-"):
            try:
                ev.append({"k": "multirest", "n": int(t.split("-", 1)[1])})
            except ValueError:
                pass
    return ev


def pair_cost(a, b):
    if a["k"] in ("note", "grace") and b["k"] == a["k"]:
        ok = (a["m"] is not None and a["m"] == b["m"]) + (a["d"] == b["d"])
        return (0.7, 0.4, 0.0)[ok]
    if a["k"] == b["k"] == "rest":
        return 0.0 if a["d"] == b["d"] else 0.4
    if a["k"] == b["k"] == "multirest":
        return 0.0 if a["n"] == b["n"] else 0.4
    return 1.5


def align(T, R):
    n, m = len(T), len(R)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = float(i)
    for j in range(1, m + 1):
        D[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + pair_cost(T[i - 1], R[j - 1]))
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if abs(D[i][j] - (D[i - 1][j - 1] + pair_cost(T[i - 1], R[j - 1]))) < 1e-9:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif abs(D[i][j] - (D[i - 1][j] + 1)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def match_staff(page, lines, spacing):
    scale = page.get("scale", 1.0)
    best, bd = None, 1e9
    for s in page["staves"]:
        d = sum(abs(a / scale - b) for a, b in zip(s["lines"], lines)) / 5.0
        if d < bd:
            best, bd = s, d
    return best if best is not None and bd < 0.5 * spacing else None


def head_y(p, lines):
    st = step(p)
    sp = (lines[-1] - lines[0]) / 4.0
    return lines[-1] - (st - G2_BOTTOM) * sp / 2.0 if st is not None else None


def score(args):
    skel = json.load(open(os.path.join(ROOT, args.skeleton), encoding="utf-8"))
    files = sorted({f for pat in args.typing for f in glob.glob(os.path.join(ROOT, pat))})
    rd = os.path.join(ROOT, "output", "violin_eval", "reads", args.tag)
    C = Counter()
    by_ledger = {c: Counter() for c in ("0", "1-2", "3-4", "5+")}
    confusions = Counter()
    pages_out = {}
    for f in files:
        ty = json.load(open(f, encoding="utf-8"))
        key = ty["page"]
        sk = skel["pages"][key]
        page = json.load(open(os.path.join(rd, f"{key}.json"), encoding="utf-8"))
        scale = page.get("scale", 1.0)
        pc = Counter()
        for tsys in ty["systems"]:
            ss = sk["systems"][tsys["system"]]
            rs = match_staff(page, ss["lines"], ss["spacing"])
            T = truth_events(tsys)
            R = read_events(rs["tokens"]) if rs else []
            pairs = align(T, R)
            box = [v / scale for v in rs["crop_box"]] if rs else None
            for i, e in enumerate(T):
                if e["k"] != "note":
                    continue
                pc["truth_notes"] += 1
                lc = ledger_class(ledger_lines(e["p"]))
                by_ledger[lc]["n"] += 1
                hy = head_y(e["p"], ss["lines"])
                outside = box is not None and hy is not None and not (box[1] <= hy <= box[3])
                pc["outside_crop"] += outside
                by_ledger[lc]["outside_crop"] += outside
            for i, j in pairs:
                a, b = T[i], R[j]
                if a["k"] == "note" and b["k"] == "note":
                    pm, dm = a["m"] is not None and a["m"] == b["m"], a["d"] == b["d"]
                    lc = ledger_class(ledger_lines(a["p"]))
                    pc["paired"] += 1; pc["pitch_ok"] += pm; pc["dur_ok"] += dm; pc["both_ok"] += pm and dm
                    by_ledger[lc]["paired"] += 1; by_ledger[lc]["pitch_ok"] += pm; by_ledger[lc]["both_ok"] += pm and dm
                    if not dm:
                        confusions[(a["d"], b["d"])] += 1
                elif a["k"] == b["k"] == "rest":
                    pc["rest_paired"] += 1; pc["rest_ok"] += a["d"] == b["d"]
            pc["read_notes"] += sum(1 for e in R if e["k"] == "note")
            if isinstance(tsys.get("key"), int) and rs is not None:
                from omr.inference.keys import staff_key
                rk = staff_key(rs["tokens"])
                pc["key_systems"] += 1
                pc["key_right"] += (rk or 0) == tsys["key"]
            pc["truth_rests"] += sum(1 for e in T if e["k"] == "rest")
            pc["unmatched_systems"] += rs is None
        C.update(pc)
        pages_out[key] = summarise(pc)
    out = {"tag": args.tag, "skeleton": args.skeleton, "typings": [os.path.relpath(f, ROOT) for f in files],
           "all": summarise(C), "pages": pages_out,
           "by_ledger": {k: {"truth_notes": v["n"], "outside_crop": v["outside_crop"],
                             "recall": rnd(v["paired"], v["n"]), "pitch_acc": rnd(v["pitch_ok"], v["paired"]),
                             "both_acc": rnd(v["both_ok"], v["paired"])} for k, v in by_ledger.items()},
           "duration_confusions": [[a, b, n] for (a, b), n in confusions.most_common(15)]}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w"), indent=1)
    a = out["all"]
    print(f"{args.tag}: notes {a['truth_notes']} typed / {a['read_notes']} read; strict note F1 {a['note_f1']}; recall {a['recall']}; "
          f"pitch {a['pitch_acc']}, value {a['dur_acc']}, both {a['both_acc']} of the paired; outside the crop {a['outside_crop']}; "
          f"key right {a['key_right']} of {a['key_systems']} systems")
    for k, v in out["by_ledger"].items():
        print(f"   ledger {k:4}: {v}")
    print("   value confusions (typed -> read):", out["duration_confusions"][:10])


def rnd(a, b):
    return round(a / b, 4) if b else None


def summarise(c):
    tp = c["both_ok"]
    p, r = rnd(tp, c["read_notes"]), rnd(tp, c["truth_notes"])
    return {"truth_notes": c["truth_notes"], "read_notes": c["read_notes"], "paired": c["paired"],
            "recall": rnd(c["paired"], c["truth_notes"]), "pitch_acc": rnd(c["pitch_ok"], c["paired"]),
            "dur_acc": rnd(c["dur_ok"], c["paired"]), "both_acc": rnd(c["both_ok"], c["paired"]),
            "note_f1": round(2 * p * r / (p + r), 4) if p and r else 0.0, "outside_crop": c["outside_crop"],
            "rests": {"typed": c["truth_rests"], "paired": c["rest_paired"], "value_ok": c["rest_ok"]},
            "unmatched_systems": c["unmatched_systems"],
            "key_right": rnd(c["key_right"], c["key_systems"]), "key_systems": c["key_systems"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--tag", required=True)
    r.add_argument("--pages-dir", required=True)
    r.add_argument("--pages", type=int, nargs="+", required=True)
    r.add_argument("--ckpt", default=DEFAULT_CKPT)
    r.add_argument("--tie", default=DEFAULT_TIE_RESCORING)
    r.add_argument("--device", default="cuda")
    s = sub.add_parser("score")
    s.add_argument("--tag", required=True)
    s.add_argument("--skeleton", required=True)
    s.add_argument("--typing", nargs="+", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    return read(args) if args.cmd == "read" else score(args)


if __name__ == "__main__":
    sys.exit(main())
