"""Model iterations 11-15: counts from reader v8's training data and its archived reads.

    python scripts/model_iters/evidence.py classes|position
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "final_iters"))
import common as C  # noqa: E402
from omr.eval.metrics import align  # noqa: E402

OUT = "output/model_iters"
BUCKETS = [(0, 0, "never"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, 9999, "1,000-9,999"), (10000, 10 ** 9, "10,000+")]


def training_counts():
    cache = f"{OUT}/train_token_counts.json"
    if os.path.exists(cache):
        return collections.Counter(json.load(open(cache)))
    a = json.load(open("runs/crnn_v8/args.json"))
    split = json.load(open(a["split"]))
    train_ids = set(split["train"])
    c = collections.Counter()
    for it in json.load(open(a["index"], encoding="utf-8")):
        if it["id"] in train_ids:
            c.update(it["semantic"])
    for f in sorted(set(a["extra_all"])):
        for it in json.load(open(f, encoding="utf-8")):
            c.update(it["semantic"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(c, open(cache, "w"))
    return c


def bucket(n):
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def classes():
    c = training_counts()
    vocab = json.load(open("data/vocab/semantic_v2.json"))
    notes = [t for t in vocab if t.startswith("note-")]
    res = {"vocabulary": len(vocab), "note_classes": len(notes),
           "note_classes_by_training_count": dict(collections.Counter(bucket(c.get(t, 0)) for t in notes)),
           "training_tokens": sum(c.values()), "sets": {}}
    pitches = sorted({C.split_note(t)[0] for t in notes}); durs = sorted({C.split_note(t)[1] for t in notes})
    res["note_factors"] = {"pitches": len(pitches), "values (with dots and fermata)": len(durs), "product": len(pitches) * len(durs)}
    for name, path, key in (("corrected P2 (clean, staff-start fix on)", "output/final_iters/fonts_final/v8/Leipzig_clean_staves.json", "items"),
                            ("S1 test", "output/eval_v8/primus_test_preds.json", "items")):
        d = json.load(open(path, encoding="utf-8"))
        ignore = set(d.get("ignore") or [])
        tot, bad = collections.Counter(), collections.Counter()
        for it in d[key]:
            p = [t for t in it["pred"] if t not in ignore]; g = [t for t in it["gt"] if t not in ignore]
            m = {j: i for i, j in align(p, g)}
            for j, t in enumerate(g):
                if not t.startswith("note-"):
                    continue
                b = bucket(c.get(t, 0))
                tot[b] += 1
                bad[b] += int(not (j in m and p[m[j]] == t))
        res["sets"][name] = {b: {"notes": tot[b], "wrong": bad[b], "wrong_pct": round(100 * bad[b] / tot[b], 2) if tot[b] else None}
                             for _, _, b in BUCKETS}
    json.dump(res, open(f"{OUT}/evidence_classes.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


KEY_ALTERS = {"CM": "", "GM": "F", "DM": "FC", "AM": "FCG", "EM": "FCGD", "BM": "FCGDA", "F#M": "FCGDAE", "C#M": "FCGDAEB",
              "FM": "B", "BbM": "BE", "EbM": "BEA", "AbM": "BEAD", "DbM": "BEADG", "GbM": "BEADGC", "CbM": "BEADGCF"}


def position():
    d = C.load_dump("output/final_iters/fonts_final/v8/Leipzig_clean_staves.json")
    rows = {k: [[0, 0] for _ in range(5)] for k in ("altered_by_key", "other", "all")}
    for it in d:
        p, g = it["pred"], it["gt"]
        key = next((t.split("-", 1)[1] for t in g[:4] if t.startswith("keySignature-")), "CM")
        alt = KEY_ALTERS.get(key, "")
        m = {j: i for i, j in align(p, g)}
        idx = [j for j, t in enumerate(g) if t.startswith("note-")]
        for k, j in enumerate(idx):
            q = min(4, 5 * k // max(len(idx), 1))
            pitch = C.split_note(g[j])[0]
            wrong = int(not (j in m and p[m[j]].startswith("note-") and C.split_note(p[m[j]])[0] == pitch))
            for name in ("altered_by_key" if pitch[0] in alt else "other", "all"):
                rows[name][q][0] += wrong; rows[name][q][1] += 1
    res = {k: [{"quintile": i + 1, "notes": n, "pitch_wrong": w, "pct": round(100 * w / max(n, 1), 2)} for i, (w, n) in enumerate(v)] for k, v in rows.items()}
    json.dump(res, open(f"{OUT}/evidence_position.json", "w"), indent=1)
    for k, v in res.items():
        print(k, [(r["notes"], r["pitch_wrong"], r["pct"]) for r in v])


if __name__ == "__main__":
    {"classes": classes, "position": position}[sys.argv[1]]()
