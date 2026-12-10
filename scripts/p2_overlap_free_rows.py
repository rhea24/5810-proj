"""P2 rows with the pages that share a piece with the training renders set aside."""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(src: str) -> str:
    s = os.path.basename(src).lower()
    return re.sub(r"\.(mxl|xml|krn|rntxt|abc|mid|musicxml)$", "", s)


def overlapping_pages():
    p2 = json.load(open(os.path.join(ROOT, "data", "corpus_pages", "meta.json"), encoding="utf-8"))
    tr = json.load(open(os.path.join(ROOT, "data", "corpus_pages_train", "meta.json"), encoding="utf-8"))
    train_pieces = {norm(e["source"]) for e in tr}
    pages = sorted({e["file"] for e in p2 if norm(e["source"]) in train_pieces})
    pieces = sorted({norm(e["source"]) for e in p2 if norm(e["source"]) in train_pieces})
    return pages, pieces


def rows_for(reader: str, skip: set):
    p = os.path.join(ROOT, "output", f"error_analysis_{reader}", "p2_pages.json")
    if not os.path.exists(p):
        return None
    by_page = json.load(open(p, encoding="utf-8"))["pages"]["by_page"]
    keep = [r for r in by_page if r["page"] not in skip]
    drop = [r for r in by_page if r["page"] in skip]

    def agg(rs):
        tok = sum(r["tokens"] for r in rs)
        return {"pages": len(rs), "staves": sum(r["staves"] for r in rs), "tokens": tok, "errors": sum(r["errors"] for r in rs),
                "staff_SER": (sum(r["errors"] for r in rs) / tok) if tok else None,
                "note_pitch_errors": sum(r["note_pitch_errors"] for r in rs), "pitch_errors_second_ledger": sum(r["pitch_errors_second_ledger"] for r in rs),
                "notes_second_ledger": sum(r["notes_second_ledger"] for r in rs), "staves_exact": sum(r["staves_exact"] for r in rs)}
    return {"all_evaluated_pages": agg(by_page), "overlap_free": agg(keep), "overlapping_only": agg(drop), "source": p}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--readers", nargs="+", default=["v7", "v8"])
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "eval_v8", "p2_overlap_free.json"))
    args = ap.parse_args()
    pages, pieces = overlapping_pages()
    out = {"overlapping_pieces": pieces, "overlapping_p2_pages": pages, "readers": {}}
    for r in args.readers:
        rows = rows_for(r, set(pages))
        out["readers"][r] = rows
        if rows is None:
            print(f"{r}: no error analysis yet (output/error_analysis_{r}/p2_pages.json)")
            continue
        a, k, d = rows["all_evaluated_pages"], rows["overlap_free"], rows["overlapping_only"]
        print(f"{r}: all {a['pages']} pages staff SER {100 * a['staff_SER']:.3f} % (pitch errors {a['note_pitch_errors']}, 2nd-ledger {a['pitch_errors_second_ledger']}); "
              f"overlap-free {k['pages']} pages SER {100 * k['staff_SER']:.3f} % (pitch {k['note_pitch_errors']}, 2nd-ledger {k['pitch_errors_second_ledger']}); "
              f"the {d['pages']} overlapping pages SER {100 * d['staff_SER']:.3f} % (pitch {d['note_pitch_errors']}, 2nd-ledger {d['pitch_errors_second_ledger']})" if d["tokens"] else
              f"{r}: all {a['pages']} pages SER {100 * a['staff_SER']:.3f} %; no overlapping page among the evaluated ones")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print("overlapping pieces:", pieces, "| P2 pages:", pages, "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
