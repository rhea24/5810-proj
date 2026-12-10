"""Score the slot assignment (omr/inference/slots.py) against the Tchaikovsky 5 truth on cached pages.

    python scripts/t5_slots_eval.py output/t5/cache_dev.json [--verbose]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr.inference.slots import TEMPLATE, assign_system, pair_family_text, score_families  # noqa: E402

TRUTH = "assets/benchmarks/tchaik5_systems.json"
MAP = {"Fl1": "Fl1", "Fl2": "Fl2", "Fl3": "Fl3", "Ob1": "Ob", "Kl1": "Kl", "Fg1": "Fg", "Hr1": "Hr1", "Hr2": "Hr3",
       "Trp1": "Trp", "Pos1": "Pos1", "Pos2": "Pos3", "Pk": "Pk", "Vl1": "Vl1", "Vl2": "Vl2", "Vla": "Vla", "Vc": "Vc",
       "Kb": "Kb", "Tuba": "Tuba"}
FAM = {"Fl": "flute", "Ob": "oboe", "Kl": "clarinet", "Fg": "bassoon", "Hr": "horn", "Trp": "trumpet", "Pos": "trombone",
       "Pk": "timpani", "Vl": "violin", "Vla": "viola", "Vc": "cello", "Kb": "contrabass", "Tuba": "tuba"}


def fam_of_truth(t):
    for k in sorted(FAM, key=len, reverse=True):
        if t.startswith(k):
            return FAM[k]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    T = json.load(open(TRUTH, encoding="utf-8"))["pages"]
    C = json.load(open(args.cache, encoding="utf-8"))
    for v in C.values():
        for sy in v:
            if "pair_raw" in sy:
                sy["pair_labels"] = [pair_family_text(r, o) for r, o in zip(sy["pair_raw"], sy["pair_labels"])]
    used = score_families([[s["label"] for s in sy["staves"]] for v in C.values() for sy in v],
                          [sy["pair_labels"] for v in C.values() for sy in v])
    n = slot_ok = fam_ok = sys_ok = n_sys = 0
    prev = []
    for page, systems in sorted(C.items(), key=lambda kv: int(kv[0])):
        truth = T[str(page)]
        for si, sy in enumerate(systems):
            want = truth[si] if si < len(truth) else []
            got = assign_system([s["label"] for s in sy["staves"]], sy["pair_labels"], [s["tokens"] for s in sy["staves"]],
                                used_families=used, braces=sy.get("braces", []), prev_used=prev)
            prev = got
            names = [MAP.get(TEMPLATE[j].key, TEMPLATE[j].key) for j in got]
            fams = [TEMPLATE[j].family for j in got]
            n_sys += 1
            ok_all = len(want) == len(names)
            for k, w in enumerate(want):
                n += 1
                g = names[k] if k < len(names) else None
                slot_ok += g == w
                fam_ok += (fams[k] if k < len(fams) else None) == fam_of_truth(w)
                ok_all &= g == w
            sys_ok += ok_all
            if args.verbose or not ok_all:
                print(f"p{page} s{si}: " + " ".join(f"{w}{'' if g == w else '->' + str(g)}" for w, g in zip(want, names + [None] * len(want))))
    print(f"staves {n}: slot right {slot_ok} ({slot_ok / n:.3f}), family right {fam_ok} ({fam_ok / n:.3f}); systems all right {sys_ok} of {n_sys}")


if __name__ == "__main__":
    main()
