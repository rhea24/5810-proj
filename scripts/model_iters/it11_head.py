"""Model iteration 11: a compositional output layer for rare symbol classes.

    python scripts/model_iters/cache_feats.py val
    python scripts/model_iters/it11_head.py tune|holdout|probe|select|test
    python scripts/model_iters/it11_head.py build <kappa> <out>
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "final_iters"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "model_iters"))
from omr.eval.metrics import align, edit_distance  # noqa: E402

OUT = "output/model_iters/it11"
CK = "runs/crnn_v8/best.pt"
PITCH = re.compile(r"^([A-G])(#{1,2}|b{1,2})?(-?\d)$")
BUCKETS = [(0, 0, "never"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, 9999, "1,000-9,999"), (10000, 10 ** 9, "10,000+")]


def bucket(n):
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def parts(tok: str):
    if not tok.startswith(("note-", "gracenote-")):
        return None
    kind, body = tok.split("-", 1)
    pitch, _, value = body.partition("_")
    m = PITCH.match(pitch)
    if not m:
        return None
    ferm = value.endswith("_fermata")
    v = value[:-len("_fermata")] if ferm else value
    dots = len(v) - len(v.rstrip("."))
    return {"kind": kind, "pos": m.group(1) + m.group(3), "acc": m.group(2) or "-", "pitch": pitch, "base": v.rstrip("."),
            "dots": str(dots), "ferm": str(int(ferm)), "value": value}


MAIN, RESIDUAL = ("pos", "acc", "base", "dots", "ferm"), ("pitch", "value")


def compose(W: np.ndarray, b: np.ndarray, itos, counts, kappa_fit: float = 100.0, ridge_main: float = 1e-3, ridge_res: float = 0.3,
            leave_out=()):
    What, bhat = W.copy(), b.copy()
    Y = np.concatenate([W, b[:, None]], axis=1)
    leave = set(leave_out)
    info = {}
    design = {}
    for kind in ("note", "gracenote"):
        rows = [(i, parts(t)) for i, t in enumerate(itos) if i > 0 and (parts(t) or {}).get("kind") == kind]
        if not rows:
            continue
        cols = {("g", "")}
        for _, p in rows:
            cols.update((f, p[f]) for f in MAIN + RESIDUAL)
        cols = sorted(cols)
        ci = {c: k for k, c in enumerate(cols)}
        X = np.zeros((len(rows), len(cols)), np.float64)
        w = np.zeros(len(rows))
        for r, (i, p) in enumerate(rows):
            X[r, ci[("g", "")]] = 1.0
            for f in MAIN + RESIDUAL:
                X[r, ci[(f, p[f])]] = 1.0
            n = counts.get(itos[i], 0)
            w[r] = 0.0 if i in leave else n / (n + kappa_fit)
        pen = np.array([1e-6 if f == "g" else (ridge_res if f in RESIDUAL else ridge_main) for f, _ in cols]) * max(w.sum(), 1.0) / len(cols)
        A = X.T @ (X * w[:, None]) + np.diag(pen)
        beta = np.linalg.solve(A, X.T @ (Y[[i for i, _ in rows]] * w[:, None]))
        fit = X @ beta
        idx = [i for i, _ in rows]
        design[kind] = {"rows": idx, "X": X.astype(np.float32), "beta": beta.astype(np.float32), "columns": cols}
        What[idx], bhat[idx] = fit[:, :-1], fit[:, -1]
        res = Y[idx] - fit
        info[kind] = {"classes": len(rows), "parameters": len(cols),
                      "explained_share_of_weight_variance": round(float(1 - (w[:, None] * res ** 2).sum() / (w[:, None] * (Y[idx] - np.average(Y[idx], axis=0, weights=w + 1e-9)) ** 2).sum()), 4)}
    info["design"] = design
    return What.astype(np.float32), bhat.astype(np.float32), info


def shrink(W, b, What, bhat, itos, counts, kappa: float, only=None):
    W2, b2 = W.copy(), b.copy()
    if kappa <= 0:
        return W2, b2
    for i, t in enumerate(itos):
        p = parts(t) if i > 0 else None
        if p is None or (only and p["kind"] not in only):
            continue
        n = counts.get(t, 0)
        lam = n / (n + kappa)
        W2[i] = lam * W[i] + (1 - lam) * What[i]
        b2[i] = lam * b[i] + (1 - lam) * bhat[i]
    return W2, b2


def load_reader(device):
    from omr.train.train_recognizer import load_model
    model, vocab, _, ck = load_model(CK, device)
    for m in model.modules():
        if isinstance(m, torch.nn.LSTM):
            m.flatten_parameters()
    return model, vocab, ck


def train_counts():
    import evidence
    return evidence.training_counts()


def read(W, b, split="val", device=None):
    import lab
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Wt, bt = torch.from_numpy(np.asarray(W, np.float32)).to(device), torch.from_numpy(np.asarray(b, np.float32)).to(device)
    out = []
    with torch.no_grad():
        for batch in lab.batches(split, keys=("h",), device=device):
            dec = lab.greedy(batch["h"] @ Wt.T + bt, batch["lengths"])
            out += list(zip(dec, batch["gt"]))
    return out


def score(pairs, itos, counts, classes=None):
    err = tok = 0
    tot, bad = collections.Counter(), collections.Counter()
    sel = [0, 0]
    for p, g in pairs:
        err += edit_distance(p, g); tok += len(g)
        if p == g:
            for j in g:
                if itos[j].startswith("note-"):
                    tot[bucket(counts.get(itos[j], 0))] += 1
                    if classes is not None and j in classes:
                        sel[1] += 1
            continue
        m = {j: i for i, j in align(p, g)}
        for j, t in enumerate(g):
            if itos[t].startswith("note-"):
                bk = bucket(counts.get(itos[t], 0))
                wrong = int(not (j in m and p[m[j]] == t))
                tot[bk] += 1; bad[bk] += wrong
                if classes is not None and t in classes:
                    sel[1] += 1; sel[0] += wrong
    res = {"SER_pct": round(100 * err / tok, 4), "errors": err,
           "wrong_notes": {b: [bad[b], tot[b]] for _, _, b in BUCKETS},
           "wrong_notes_under_100_examples": sum(bad[b] for b in ("never", "1-9", "10-99")),
           "wrong_notes_100_or_more": sum(bad[b] for b in ("100-999", "1,000-9,999", "10,000+"))}
    if classes is not None:
        res["wrong_notes_of_the_chosen_classes"] = sel
    return res


def head(ck):
    sd = ck["ema"] if ck.get("ema") is not None else ck["model"]
    return sd["head_sem.weight"].float().cpu().numpy(), sd["head_sem.bias"].float().cpu().numpy(), ["<blank>"] + list(ck["sem_vocab"])


def tune():
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    What, bhat, info = compose(W, b, itos, counts)
    info.pop("design", None)
    res = {"fit": info, "validation": {}}
    rows = {"reader v8 as it is": (W, b)}
    n = np.array([counts.get(t, 0) for t in itos], np.float64)
    for tau in (0.5, 1.0, 2.0):
        b2 = b.copy()
        for i, t in enumerate(itos):
            if i > 0 and parts(t) and n[i] < 100:
                b2[i] = b[i] + tau * np.log(100.0 / max(n[i], 1.0)) / 4.6
        rows[f"rare classes' bias raised (tau {tau})"] = (W, b2)
    for kappa in (10, 30, 100, 300, 1000):
        rows[f"composition, kappa {kappa}"] = shrink(W, b, What, bhat, itos, counts, kappa)
    rows["composition, kappa 100, notes only"] = shrink(W, b, What, bhat, itos, counts, 100, only=("note",))
    for name, (W2, b2) in rows.items():
        res["validation"][name] = score(read(W2, b2), itos, counts)
        r = res["validation"][name]
        print(f"{name:40s} SER {r['SER_pct']:.4f}  errors {r['errors']}  wrong notes: under 100 examples {r['wrong_notes_under_100_examples']}, "
              f"100 or more {r['wrong_notes_100_or_more']}  {r['wrong_notes']}", flush=True)
    json.dump(res, open(f"{OUT}/tune_validation.json", "w"), indent=1)


def holdout(n_classes=120, seed=0):
    import random
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    rng = random.Random(seed)
    big = [i for i, t in enumerate(itos) if i > 0 and t.startswith("note-") and counts.get(t, 0) >= 1000]
    chosen = set(rng.sample(big, min(n_classes, len(big))))
    What, bhat, _ = compose(W, b, itos, counts, leave_out=chosen)
    W2, b2 = W.copy(), b.copy()
    for i in chosen:
        W2[i], b2[i] = What[i], bhat[i]
    W0, b0 = W.copy(), b.copy()
    for i in chosen:
        W0[i] = 0.0; b0[i] = -20.0
    res = {"classes_with_1000_or_more_examples": len(big), "left_out": len(chosen),
           "own vectors": score(read(W, b), itos, counts, chosen),
           "composed vectors (fitted without them)": score(read(W2, b2), itos, counts, chosen),
           "vectors erased": score(read(W0, b0), itos, counts, chosen)}
    json.dump(res, open(f"{OUT}/holdout.json", "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:42s} SER {v['SER_pct']:.4f}  notes of the left-out classes wrong: {v['wrong_notes_of_the_chosen_classes']}")


class PartsLayer(torch.nn.Module):
    """Output layer W = R + X E: a row per token (R) plus the rows of a note token's parts (E)."""

    def __init__(self, W, b, itos, counts, parts: bool = True):
        super().__init__()
        Y = np.concatenate([W, b[:, None]], axis=1).astype(np.float32)
        _, _, info = compose(W, b, itos, counts)
        self.families = []
        R = Y.copy()
        is_note = np.zeros(len(itos), bool)
        for kind, d in info["design"].items():
            is_note[d["rows"]] = True
            if parts:
                R[d["rows"]] -= d["X"] @ d["beta"]
                self.register_buffer(f"X_{kind}", torch.from_numpy(d["X"]))
                self.register_buffer(f"rows_{kind}", torch.tensor(d["rows"], dtype=torch.long))
                setattr(self, f"E_{kind}", torch.nn.Parameter(torch.from_numpy(d["beta"].copy())))
                self.families.append(kind)
        self.R = torch.nn.Parameter(torch.from_numpy(R))
        self.register_buffer("is_note", torch.from_numpy(is_note))

    def matrix(self):
        Wb = self.R
        for kind in self.families:
            Wb = Wb.index_add(0, getattr(self, f"rows_{kind}"), getattr(self, f"X_{kind}") @ getattr(self, f"E_{kind}"))
        return Wb

    def forward(self, h):
        Wb = self.matrix()
        return h @ Wb[:, :-1].T + Wb[:, -1]


def fit_layer(parts: bool, keep: float, epochs: int = 3, lr: float = 1e-4, seed: int = 0, log=None):
    import lab
    device = "cuda"
    torch.manual_seed(seed)
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    layer = PartsLayer(W, b, itos, counts, parts=parts).to(device)
    steps = epochs * (len(lab.shard_files("train")) // 4 + 1)
    decay = -np.log(max(keep, 1e-9)) / (lr * steps) if keep < 1 else 0.0
    opt = torch.optim.Adam(layer.parameters(), lr=lr, betas=(0.9, 0.98))
    ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    step = 0
    for ep in range(epochs):
        tot = n = 0
        for batch in lab.batches("train", keys=("h",), shards_per_batch=4, shuffle=True, seed=1000 * seed + ep, device=device):
            tgt, tl = lab.ctc_targets(batch["gt"], device)
            lp = layer(batch["h"]).log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, tgt, batch["lengths"], tl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if decay > 0:
                with torch.no_grad():
                    layer.R[layer.is_note] *= (1.0 - lr * decay)
            tot += float(loss); n += 1; step += 1
        if log:
            log(f"    epoch {ep}: training loss {tot / max(n, 1):.4f}")
    Wb = layer.matrix().detach().cpu().numpy()
    return Wb[:, :-1].copy(), Wb[:, -1].copy(), itos, counts


def probe():
    import lab
    res = {}
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    arms = [("reader v8 as it is", None), ("plain layer, trained on", (False, 1.0)), ("parts layer, no decay", (True, 1.0)),
            ("parts layer, keep 0.5", (True, 0.5)), ("parts layer, keep 0.1", (True, 0.1)), ("parts layer, keep 0.01", (True, 0.01))]
    for name, cfg in arms:
        print(name, flush=True)
        W2, b2 = (W, b) if cfg is None else fit_layer(cfg[0], cfg[1], log=print)[:2]
        np.savez(layer_file(name), W=W2, b=b2)
        res[name] = {s: lab.score(read(W2, b2, s), itos, counts) for s in ("val", "dev")}
        for s in ("val", "dev"):
            print(f"  {s}: {lab.brief(res[name][s])}", flush=True)
        json.dump(res, open(f"{OUT}/probe.json", "w"), indent=1)


def layer_file(name):
    return f"{OUT}/layer_{name.replace(' ', '_').replace(',', '').replace('.', 'p')}.npz"


def select():
    res = json.load(open(f"{OUT}/probe.json"))
    base = res["reader v8 as it is"]
    rows = {}
    for name, r in res.items():
        rows[name] = {"errors_val": r["val"]["errors"], "errors_dev": r["dev"]["errors"],
                      "rare_wrong_val": r["val"]["wrong_notes_under_100_examples"][0], "rare_wrong_dev": r["dev"]["wrong_notes_under_100_examples"][0],
                      "frequent_wrong_val": r["val"]["wrong_notes_100_or_more"][0], "frequent_wrong_dev": r["dev"]["wrong_notes_100_or_more"][0],
                      "dotted_half_under_a_fermata_dev": r["dev"]["dotted_half_under_a_fermata_value_wrong"]}
    ok = [n for n in rows if n != "reader v8 as it is" and rows[n]["errors_val"] <= base["val"]["errors"] and rows[n]["errors_dev"] <= base["dev"]["errors"]]
    best = min(ok, key=lambda n: rows[n]["rare_wrong_val"] + rows[n]["rare_wrong_dev"]) if ok else None
    parts_ok = [n for n in ok if n.startswith("parts")]
    best_parts = min(parts_ok, key=lambda n: rows[n]["rare_wrong_val"] + rows[n]["rare_wrong_dev"]) if parts_ok else None
    out = {"arms": rows, "arms_with_no_more_errors_than_v8": ok, "selected": best, "best_parts_arm": best_parts}
    json.dump(out, open(f"{OUT}/selected.json", "w"), indent=1)
    for n, r in rows.items():
        print(f"{n:28s} {r}")
    print("selected:", best, "| best parts arm:", best_parts)


def test():
    import lab
    sel = json.load(open(f"{OUT}/selected.json"))
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    arms = {"reader v8 as it is": (W, b)}
    for name in {"plain layer, trained on", sel["selected"], sel["best_parts_arm"]} - {None}:
        z = np.load(layer_file(name))
        arms[name] = (z["W"], z["b"])
    res = {"selected": sel["selected"], "best_parts_arm": sel["best_parts_arm"], "sets": {}}
    for s in ("test", "p2c"):
        res["sets"][s] = {name: lab.score(read(W2, b2, s), itos, counts) for name, (W2, b2) in arms.items()}
        for name, r in res["sets"][s].items():
            print(f"{s:5s} {name:28s} {lab.brief(r)}", flush=True)
    t, p = res["sets"]["test"], res["sets"]["p2c"]
    v8, new = "reader v8 as it is", sel["selected"]
    if new:
        rare = lambda r: r["wrong_notes_under_100_examples"][0]   # noqa: E731
        res["clauses"] = {"S1 test: wrong notes of classes under 100 examples fall by at least 25 %": rare(t[new]) <= 0.75 * rare(t[v8]),
                          "S1 test errors do not rise": t[new]["errors"] <= t[v8]["errors"],
                          "corrected-P2-crop errors do not rise": p[new]["errors"] <= p[v8]["errors"]}
        if sel["best_parts_arm"]:
            res["parts_credited"] = rare(t[sel["best_parts_arm"]]) <= 0.9 * rare(t["plain layer, trained on"])
        W2, b2 = arms[new]
        for key in ("model", "ema"):
            if ck.get(key) is not None:
                ck[key]["head_sem.weight"] = torch.from_numpy(np.asarray(W2, np.float32)).to(ck[key]["head_sem.weight"].dtype)
                ck[key]["head_sem.bias"] = torch.from_numpy(np.asarray(b2, np.float32)).to(ck[key]["head_sem.bias"].dtype)
        ck["metrics"] = dict(ck.get("metrics") or {}, output_layer=f"model iteration 11: {new} (scripts/model_iters/it11_head.py)")
        os.makedirs("runs/crnn_v8p", exist_ok=True)
        torch.save(ck, "runs/crnn_v8p/best.pt")
        print(res["clauses"], "| parts credited:", res.get("parts_credited"), "| wrote runs/crnn_v8p/best.pt")
    json.dump(res, open(f"{OUT}/test.json", "w"), indent=1)


def build(kappa: float, out: str):
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    W, b, itos = head(ck)
    counts = train_counts()
    What, bhat, info = compose(W, b, itos, counts)
    W2, b2 = shrink(W, b, What, bhat, itos, counts, kappa)
    for key in ("model", "ema"):
        if ck.get(key) is not None:
            ck[key]["head_sem.weight"] = torch.from_numpy(W2).to(ck[key]["head_sem.weight"].dtype)
            ck[key]["head_sem.bias"] = torch.from_numpy(b2).to(ck[key]["head_sem.bias"].dtype)
    ck["metrics"] = dict(ck.get("metrics") or {}, output_layer=f"rebuilt from parts, kappa {kappa} (scripts/model_iters/it11_head.py)")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(ck, out)
    changed = int((np.abs(W2 - W).sum(1) > 0).sum())
    info.pop("design", None)
    print(f"wrote {out}: {changed} of {len(itos) - 1} rows changed; fit {info}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "tune":
        tune()
    elif cmd == "holdout":
        holdout()
    elif cmd == "probe":
        probe()
    elif cmd == "select":
        select()
    elif cmd == "test":
        test()
    elif cmd == "build":
        build(float(sys.argv[2]), sys.argv[3])
