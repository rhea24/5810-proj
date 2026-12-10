"""Benchmark pages whose music also occurs in the reader's real-composition training crops, under any file name.

    python scripts/final_iters/overlap_audit.py
"""
import collections
import json
import os

N = 8                   # length of the pitch runs compared
SHARED = 0.4            # a page is shared when at least this share of its pitch runs occurs in training
OUT = "output/final_iters/overlap_audit.json"
SETS = {
    "P2": {"start": "output/final_iters/testbase/corpus_clean_staves.json",
           "both pipeline steps": "output/final_iters/combined_final/corpus_clean_staves.json",
           "final": "output/model_iters/final_system/corpus_clean_staves.json"},
    "P2c": {"start": "output/final_iters/p2c/base/p2c_clean_staves.json",
            "both pipeline steps": "output/final_iters/p2c/final/p2c_clean_staves.json",
            "final": "output/model_iters/final_system/p2c_clean_staves.json"},
}


def pitches(tokens):
    return [t.split("_")[0][5:] for t in tokens if t.startswith("note-")]


def runs(tokens):
    p = pitches(tokens)
    return [tuple(p[i:i + N]) for i in range(len(p) - N + 1)]


def errors(pred, gt):
    a = [t for t in pred if t != "keySignature-CM"]
    b = [t for t in gt if t != "keySignature-CM"]
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1], len(b)


def main():
    crops = json.load(open("data/page_crops_corpus/index.json"))
    train = set()
    for c in crops:
        train.update(runs(c["semantic"]))
    report = {"run_length": N, "shared_if_at_least": SHARED, "training_crops": len(crops),
              "training_pages": len({c["image"].rsplit("_s", 1)[0] for c in crops})}
    for name, dumps in SETS.items():
        items = {k: json.load(open(p))["items"] for k, p in dumps.items()}
        page_runs = collections.defaultdict(list)
        for it in items["start"]:
            page_runs[it["file"]] += runs(it["gt"])
        share = {f: (sum(r in train for r in rs) / len(rs) if rs else 0.0) for f, rs in page_runs.items()}
        shared = sorted(f for f, s in share.items() if s >= SHARED)
        row = {"pages": len(share), "shared_pages": shared, "share_of_runs": {f: round(share[f], 3) for f in shared},
               "staves": len(items["start"]), "staves_on_shared_pages": sum(it["file"] in shared for it in items["start"])}
        for k, its in items.items():
            all_e = all_n = rest_e = rest_n = 0
            for it in its:
                e, n = errors(it["pred"], it["gt"])
                all_e += e
                all_n += n
                if it["file"] not in shared:
                    rest_e += e
                    rest_n += n
            row[k] = {"errors": all_e, "SER_pct": round(100 * all_e / all_n, 3),
                      "errors_without_shared_pages": rest_e, "SER_pct_without_shared_pages": round(100 * rest_e / rest_n, 3)}
        report[name] = row
        print(name, len(shared), "of", len(share), "pages shared;", row["staves_on_shared_pages"], "of", row["staves"], "staves;",
              {k: (row[k]["SER_pct"], row[k]["SER_pct_without_shared_pages"]) for k in items})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(report, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
