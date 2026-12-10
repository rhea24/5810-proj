"""Collect evaluation JSON files into Markdown tables.

    python scripts/summarize_results.py output/eval_v1 output/eval_v2
"""
import glob
import json
import os
import sys


def pct(x):
    return f"{x*100:.2f} %" if isinstance(x, (int, float)) else "–"


def main():
    dirs = sys.argv[1:] or sorted(glob.glob("output/eval_*"))
    for d in dirs:
        print(f"\n### {d}\n")
        print("| evaluation | n | SER | SeqER | PA | RA | NLA |")
        print("|---|---|---|---|---|---|---|")
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = json.load(open(f))
            name = os.path.splitext(os.path.basename(f))[0]
            if "metrics" in r:
                m = r["metrics"]
                print(f"| {name} | {r['n']} | {pct(m['SER'])} | {pct(m['SeqER'])} | {pct(m['PA'])} | {pct(m['RA'])} | {pct(m['NLA'])} |")
            elif "tp" in r and "precision" in r:
                print(f"| {name} (detector, {r['pages']} pages, photo {r.get('photo', 0)}) | {r['tp']+r['fn']} boxes | precision {pct(r['precision'])} | recall {pct(r['recall'])} | | | |")
            elif "staff_level" in r:
                sm, pm = r["staff_level"], r["part_level"]
                extra = (f"staff recall {pct(r['staff_recall'])}, precision {pct(r['staff_precision'])}, "
                         f"system-count acc {pct(r['system_count_acc'])}, part-count acc {pct(r['part_count_acc'])}, "
                         f"{r['sec_per_page']:.1f} s/page")
                if sm:
                    print(f"| {name} (staff level) | {sm['n_seqs']} | {pct(sm['SER'])} | {pct(sm['SeqER'])} | {pct(sm['PA'])} | {pct(sm['RA'])} | {pct(sm['NLA'])} |")
                if pm:
                    print(f"| {name} (part level) | {pm['n_seqs']} | {pct(pm['SER'])} | {pct(pm['SeqER'])} | {pct(pm['PA'])} | {pct(pm['RA'])} | {pct(pm['NLA'])} |")
                print(f"|  -> {extra} | | | | | | |")
        f = os.path.join(d, "primus_test.json")
        if os.path.exists(f):
            cats = json.load(open(f))["categories"]
            print("\nPer-category errors on the PRIMUS test split:\n")
            print("| category | total | sub | del | ins | error rate |")
            print("|---|---|---|---|---|---|")
            for c, v in sorted(cats.items(), key=lambda kv: -(kv[1]['sub'] + kv[1]['del'] + kv[1]['ins'])):
                err = v["sub"] + v["del"] + v["ins"]
                print(f"| {c} | {v['total']} | {v['sub']} | {v['del']} | {v['ins']} | {err / max(v['total'], 1) * 100:.2f} % |")


if __name__ == "__main__":
    main()
