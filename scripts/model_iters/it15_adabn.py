"""Model iteration 15: the normalisation layers at reading time (AdaBN, Li et al. 2016).

    python scripts/model_iters/it15_adabn.py stats|dev|test|more
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OUT = "output/model_iters/it15"
CK, TIE = "runs/crnn_v8/best.pt", "assets/recognizer/tie_rescoring_v8.json"
MENDEL = ["output/violin_t2/typings/mendel_p001.json", "output/violin_t2/typings/mendel_p006.json", "output/violin_t2/typings/mendel_p012.json"]
TCHAIK = [f"assets/benchmarks/tchaik35_t2_test_p{p:03d}.json" for p in (52, 61, 70)]
ALPHAS = ["0", "0.25", "0.5", "0.75", "1.0"]


def env(alpha):
    return dict(os.environ, OMR_PAGE_TRACK_EXTENT="late", OMR_ADABN=str(alpha), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")


def run(cmd, alpha, log):
    with open(log, "a") as f:
        subprocess.run([sys.executable] + cmd, check=True, env=env(alpha), stdout=f, stderr=subprocess.STDOUT)


def pages(alpha, meta, n, photo, out):
    if not os.path.exists(out):
        cmd = ["-m", "omr.eval.evaluate_pages", "--ckpt", CK, "--tie-rescoring", TIE, "--meta", meta, "--n", str(n), "--ignore-tokens", "keySignature-CM",
               "--seed", "0", "--out", out] + (["--photo", "0.8"] if photo else [])
        run(cmd, alpha, f"{OUT}/run.log")
    d = json.load(open(out))
    return {"SER_pct": round(100 * d["staff_level"]["SER"], 4), "staff_recall": round(d["staff_recall"], 4),
            "exact_pct": round(100 * (1 - d["staff_level"]["SeqER"]), 2)}


def violin(alpha, tag, pages_dir, page_numbers, skeleton, typings, out):
    if not os.path.exists(out):
        run(["scripts/violin_eval.py", "read", "--tag", tag, "--ckpt", CK, "--pages-dir", pages_dir, "--pages"] + [str(p) for p in page_numbers], alpha, f"{OUT}/run.log")
        run(["scripts/violin_eval.py", "score", "--tag", tag, "--skeleton", skeleton, "--typing"] + typings + ["--out", out], alpha, f"{OUT}/run.log")
    v = json.load(open(out))["all"]
    return {k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in ("truth_notes", "read_notes", "recall", "pitch_acc", "dur_acc", "note_f1", "key_right")}


def stats():
    import cv2
    import torch
    from omr.eval.evaluate_pages import _photo
    from omr.inference.page import PagePipeline
    from omr.inference.recognize import StaffRecognizer
    os.environ["OMR_PAGE_TRACK_EXTENT"] = "late"
    os.environ["OMR_ADABN"] = "1e-9"                     # hooks run and record; the stored statistics stay in use
    rec = StaffRecognizer(CK, tie_rescoring=TIE)
    pipe = PagePipeline(rec)
    meta = json.load(open("data/fonts/p2_Leipzig/meta.json", encoding="utf-8"))
    dev_pieces = [e for e in json.load(open("data/corpus_pages_train/meta_dev_v5.json", encoding="utf-8"))][:12]
    import random
    rng = random.Random(0)
    domains = {
        "rendered real-music pages (development)": [cv2.imread(os.path.join("data/corpus_pages_train", e["file"]), cv2.IMREAD_GRAYSCALE) for e in dev_pieces],
        "the same pages as simulated photographs": [_photo(cv2.imread(os.path.join("data/corpus_pages_train", e["file"]), cv2.IMREAD_GRAYSCALE), 0.8, rng) for e in dev_pieces],
        "scanned violin part (Mendelssohn, development pages 1, 6, 12)": [cv2.imread(f"data/scores/mendelssohn64/pages/p{p:03d}.png", cv2.IMREAD_GRAYSCALE) for p in (1, 6, 12)],
    }
    del meta
    res = {}
    for name, imgs in domains.items():
        rec.bn_seen = {}
        for img in imgs:
            page = pipe.analyze(img, deskew=("photo" in name or "scanned" in name))
            pipe.recognize(page)
        rows = []
        for layer, seen in rec.bn_seen.items():
            mean0, var0 = [t.cpu() for t in rec._bn_source[layer]]
            mean = torch.stack([m for m, _ in seen]).mean(0); var = torch.stack([v for _, v in seen]).mean(0)
            rows.append({"layer": layer, "mean_shift_in_stored_sd": round(float(((mean - mean0).abs() / var0.sqrt()).mean()), 3),
                         "spread_ratio_page_over_stored": round(float((var / var0).sqrt().mean()), 3),
                         "abs_log_spread_ratio": round(float((0.5 * (var / var0).log()).abs().mean()), 3)})
        res[name] = {"pages": len(imgs), "layers": rows,
                     "mean_shift_over_layers": round(float(np.mean([r["mean_shift_in_stored_sd"] for r in rows])), 3),
                     "abs_log_spread_ratio_over_layers": round(float(np.mean([r["abs_log_spread_ratio"] for r in rows])), 3)}
        print(name, "| mean shift", res[name]["mean_shift_over_layers"], "| spread", res[name]["abs_log_spread_ratio_over_layers"],
              [(r["mean_shift_in_stored_sd"], r["spread_ratio_page_over_stored"]) for r in rows], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/stats.json", "w"), indent=1)


def dev():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for a in ALPHAS:
        res[a] = {"Mendelssohn violin development pages": violin(a, f"it15_dev_a{a}", "data/scores/mendelssohn64/pages", (1, 6, 12),
                                                                 "assets/benchmarks/mendel64_t2_dev.skeleton.json", MENDEL, f"{OUT}/dev_mendel_a{a}.json"),
                  "real-music development pages, photo": pages(a, "data/corpus_pages_train/meta_dev_v5.json", 30, True, f"{OUT}/dev_photo_a{a}.json"),
                  "real-music development pages, clean": pages(a, "data/corpus_pages_train/meta_dev_v5.json", 30, False, f"{OUT}/dev_clean_a{a}.json")}
        r = res[a]
        print(f"alpha {a}: Mendelssohn note F1 {r['Mendelssohn violin development pages']['note_f1']}  photo SER {r['real-music development pages, photo']['SER_pct']}  "
              f"clean SER {r['real-music development pages, clean']['SER_pct']}", flush=True)
        json.dump(res, open(f"{OUT}/dev.json", "w"), indent=1)
    base = res["0"]
    ok = [a for a in ALPHAS[1:] if res[a]["real-music development pages, photo"]["SER_pct"] <= base["real-music development pages, photo"]["SER_pct"]
          and res[a]["real-music development pages, clean"]["SER_pct"] <= base["real-music development pages, clean"]["SER_pct"] + 0.02]
    best = max(ok, key=lambda a: res[a]["Mendelssohn violin development pages"]["note_f1"]) if ok else None
    if best is not None and res[best]["Mendelssohn violin development pages"]["note_f1"] <= base["Mendelssohn violin development pages"]["note_f1"]:
        best = None
    json.dump({"alphas_passing_the_page_checks": ok, "selected": best}, open(f"{OUT}/chosen.json", "w"), indent=1)
    print("selected alpha:", best, "(passing the page checks:", ok, ")")


def test():
    a = json.load(open(f"{OUT}/chosen.json"))["selected"] or max(ALPHAS[1:], key=lambda x: json.load(open(f"{OUT}/dev.json"))[x]["Mendelssohn violin development pages"]["note_f1"])
    res = {"alpha": a, "selected_by_the_rule": json.load(open(f"{OUT}/chosen.json"))["selected"] is not None}
    for x in ("0", a):
        res["alpha " + x] = {
            "scanned violin test pages (Tchaikovsky op. 35, pp. 52 / 61 / 70)": violin(x, f"it15_test_a{x}", "data/scores/tchaik_vc35/pages", (52, 61, 70),
                                                                                    "assets/benchmarks/tchaik35_t2_test.skeleton.json", TCHAIK, f"{OUT}/test_tchaik_a{x}.json"),
            "corrected P2, photo": pages(x, "data/fonts/p2_Leipzig/meta_bench.json", 100, True, f"{OUT}/test_p2c_photo_a{x}.json"),
            "corrected P2, clean": pages(x, "data/fonts/p2_Leipzig/meta_bench.json", 100, False, f"{OUT}/test_p2c_clean_a{x}.json")}
        print("alpha", x, res["alpha " + x], flush=True)
    b, n = res["alpha 0"], res["alpha " + a]
    k = "scanned violin test pages (Tchaikovsky op. 35, pp. 52 / 61 / 70)"
    res["clauses"] = {"note F1 on the scanned test pages rises by at least 0.02": n[k]["note_f1"] >= b[k]["note_f1"] + 0.02,
                      "corrected P2 photo SER does not rise": n["corrected P2, photo"]["SER_pct"] <= b["corrected P2, photo"]["SER_pct"],
                      "corrected P2 clean SER rises by at most 0.02 points": n["corrected P2, clean"]["SER_pct"] <= b["corrected P2, clean"]["SER_pct"] + 0.02}
    res["verdict"] = "ADOPT" if (all(res["clauses"].values()) and res["selected_by_the_rule"]) else "NOT ADOPTED"
    json.dump(res, open(f"{OUT}/test.json", "w"), indent=1)
    print(res["clauses"], "->", res["verdict"])


def more():
    sets = {"Mendelssohn op. 64, development (pp. 1, 6, 12)": ("data/scores/mendelssohn64/pages", (1, 6, 12), "assets/benchmarks/mendel64_t2_dev.skeleton.json", MENDEL),
            "Mendelssohn op. 64, test (p. 3)": ("data/scores/mendelssohn64/pages", (3,), "assets/benchmarks/mendel64_t2_test.skeleton.json",
                                                ["assets/benchmarks/mendel64_t2_test_p003.json"]),
            "Tchaikovsky op. 35, test (pp. 52, 61, 70)": ("data/scores/tchaik_vc35/pages", (52, 61, 70), "assets/benchmarks/tchaik35_t2_test.skeleton.json", TCHAIK)}
    for k, pp in (("2", (55, 59, 66, 73)), ("3", (54, 62, 65, 74)), ("4", (53, 64, 67, 72))):
        sets[f"Tchaikovsky op. 35, test {k} (pp. {', '.join(map(str, pp))})"] = (
            "data/scores/tchaik_vc35/pages", pp, f"assets/benchmarks/tchaik35_t2_test{k}.skeleton.json",
            [f"assets/benchmarks/tchaik35_t2_test{k}_p{q:03d}.json" for q in pp])
    res = {}
    for i, (name, (pages_dir, pp, skeleton, typings)) in enumerate(sets.items()):
        res[name] = {}
        for a in ("0", "0.25", "0.5", "1.0"):
            v = violin(a, f"it15_more{i}_a{a}", pages_dir, pp, skeleton, typings, f"{OUT}/more_{i}_a{a}.json")
            res[name][a] = {k: v[k] for k in ("truth_notes", "note_f1", "pitch_acc", "dur_acc", "key_right")}
        print(name, {a: r["note_f1"] for a, r in res[name].items()}, flush=True)
        json.dump(res, open(f"{OUT}/more.json", "w"), indent=1)


if __name__ == "__main__":
    {"stats": stats, "dev": dev, "test": test, "more": more}[sys.argv[1]]()
