"""Model iteration 14: one reader whose weights are an average of several (Wortsman et al. 2022).

    python scripts/model_iters/it14_soup.py make|select|choose
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "output/model_iters/it14"
READERS = {"v8": "runs/crnn_v8/best.pt", "v8c": "runs/crnn_v8c/best.pt", "v8f": "runs/crnn_v8f/best.pt"}
MIXTURES = {
    "v8": {"v8": 1.0}, "v8c": {"v8c": 1.0}, "v8f": {"v8f": 1.0},
    "v8+v8c": {"v8": 0.5, "v8c": 0.5}, "v8+v8f": {"v8": 0.5, "v8f": 0.5}, "v8c+v8f": {"v8c": 0.5, "v8f": 0.5},
    "v8+v8c+v8f": {"v8": 1 / 3, "v8c": 1 / 3, "v8f": 1 / 3},
    "v8-v8f_0.25": {"v8": 0.75, "v8f": 0.25}, "v8-v8f_0.75": {"v8": 0.25, "v8f": 0.75},
    "v8-v8c_0.25": {"v8": 0.75, "v8c": 0.25}, "v8-v8c_0.75": {"v8": 0.25, "v8c": 0.75},
}
DEV_INDEX = "data/fonts/crops_Leipzig/index_dev.json"


def make():
    cks = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in READERS.items()}
    for name, w in MIXTURES.items():
        base = next(iter(w))
        out = {k: v for k, v in cks[base].items() if k not in ("model", "ema")}
        for key in ("model", "ema"):
            sd = {}
            for t in cks[base][key]:
                ref = cks[base][key][t]
                if ref.is_floating_point():
                    sd[t] = sum(wk * cks[r][key][t].double() for r, wk in w.items()).to(ref.dtype)
                else:                                   # batch-norm step counters: the first reader's
                    sd[t] = ref.clone()
            out[key] = sd
        out["metrics"] = {"mixture": w}
        os.makedirs(f"runs/soups/{name}", exist_ok=True)
        torch.save(out, f"runs/soups/{name}/best.pt")
        print("wrote", f"runs/soups/{name}/best.pt", w)


def dev_index():
    import cache_feats
    if not os.path.exists(DEV_INDEX):
        json.dump(cache_feats.crops("dev"), open(DEV_INDEX, "w"))
    return DEV_INDEX


def evaluate(ckpt, index, split, out):
    for attempt in range(3):                      # retry: a read can fail for no reason that repeats
        if os.path.exists(out):
            break
        with open(out + ".log", "a") as f:
            subprocess.run([sys.executable, "-m", "omr.eval.evaluate_recognizer", "--ckpt", ckpt, "--index", index, "--split", split, "--bs", "12",
                            "--workers", "2", "--out", out], stdout=f, stderr=subprocess.STDOUT)
    d = json.load(open(out))
    return {"SER_pct": round(100 * d["metrics"]["SER"], 4), "staves_exact_pct": round(100 * d["staff_level"]["frac_exact"], 2), "staves": d["n"]}


def pages(ckpt, out):
    for attempt in range(3):
        if os.path.exists(out):
            break
        env = dict(os.environ, OMR_PAGE_TRACK_EXTENT="late", PYTHONIOENCODING="utf-8")
        with open(out + ".log", "a") as f:
            subprocess.run([sys.executable, "-m", "omr.eval.evaluate_pages", "--ckpt", ckpt, "--tie-rescoring", "assets/recognizer/tie_rescoring_v8.json",
                            "--meta", "data/synth_pages_clefdev/meta.json", "--n", "40", "--ignore-tokens", "keySignature-CM", "--seed", "0", "--out", out],
                           env=env, stdout=f, stderr=subprocess.STDOUT)
    d = json.load(open(out))
    return {"SER_pct": round(100 * d["staff_level"]["SER"], 4), "staff_recall": round(d["staff_recall"], 4)}


def select():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for name in MIXTURES:
        ck = f"runs/soups/{name}/best.pt"
        res[name] = {"mixture": MIXTURES[name], "S1_validation": evaluate(ck, "data/primus_index.json", "val", f"{OUT}/{name}_val.json"),
                     "synthetic_dev_pages": pages(ck, f"{OUT}/{name}_synthdev.json"),
                     "dev_crops_(pieces_v8f_saw_in_other_fonts)": evaluate(ck, dev_index(), "all", f"{OUT}/{name}_dev.json")}
        r = res[name]
        print(f"{name:14s} S1 validation {r['S1_validation']['SER_pct']:.4f} %   synthetic dev pages {r['synthetic_dev_pages']['SER_pct']:.3f} %   "
              f"dev crops {r['dev_crops_(pieces_v8f_saw_in_other_fonts)']['SER_pct']:.3f} %", flush=True)
        json.dump(res, open(f"{OUT}/select.json", "w"), indent=1)


def choose():
    res = json.load(open(f"{OUT}/select.json"))
    ref = res["v8"]["S1_validation"]["SER_pct"]
    ok = {k: v for k, v in res.items() if len(v["mixture"]) > 1 and v["S1_validation"]["SER_pct"] <= ref}
    best = min(ok, key=lambda k: ok[k]["synthetic_dev_pages"]["SER_pct"]) if ok else None
    res2 = {"v8_S1_validation_SER_pct": ref, "mixtures_not_above_v8_on_S1_validation": sorted(ok), "selected": best}
    json.dump(res2, open(f"{OUT}/chosen.json", "w"), indent=1)
    print(res2)


if __name__ == "__main__":
    {"make": make, "select": select, "choose": choose}[sys.argv[1]]()
