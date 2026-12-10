"""Model iteration 12, step 2: the attention layers and the output layer built from parts in one reader.

    python scripts/model_iters/it12_stack.py fit|build|crops|judge|speed
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "final_iters"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import it11_head as H  # noqa: E402
import it12_seq as S  # noqa: E402

OUT = "output/model_iters/it12"
KEEP, EPOCHS, LR = 0.01, 3, 1e-4
LAYER = f"{OUT}/stack_parts_layer.npz"
READERS = "output/model_iters/readers"


def sequence_model(device="cuda"):
    itos = lab.vocab()
    m = S.SeqModel("v8_attn", len(itos))
    m.load_state_dict(torch.load(f"{OUT}/v8_attn/model.pt", map_location="cpu", weights_only=False)["state"])
    return m.to(device).eval(), itos


@torch.no_grad()
def features(m, batch):
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        x = m.attn(m.lstm(batch["f"], batch["lengths"]), batch["lengths"])
    return x.float()


@torch.no_grad()
def read(m, Wt, bt, split):
    pairs = []
    for batch in lab.batches(split, keys=("f",), shards_per_batch=4):
        pairs += list(zip(lab.greedy(features(m, batch) @ Wt.T + bt, batch["lengths"]), batch["gt"]))
    return pairs


def arms(m, device="cuda"):
    out = {"v8_attn as trained (v8a)": (m.head.weight.detach().float(), m.head.bias.detach().float())}
    if os.path.exists(LAYER):
        z = np.load(LAYER)
        out["v8_attn + parts layer (v8pa)"] = (torch.from_numpy(z["W"]).to(device), torch.from_numpy(z["b"]).to(device))
    return out


def fit():
    device = "cuda"
    torch.manual_seed(0)
    m, itos = sequence_model(device)
    counts = lab.training_counts()
    W = m.head.weight.detach().float().cpu().numpy(); b = m.head.bias.detach().float().cpu().numpy()
    layer = H.PartsLayer(W, b, itos, counts, parts=True).to(device)
    steps = EPOCHS * (len(lab.shard_files("train")) // 4 + 1)
    decay = -np.log(KEEP) / (LR * steps)
    opt = torch.optim.Adam(layer.parameters(), lr=LR, betas=(0.9, 0.98))
    ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    hist = []
    for ep in range(EPOCHS):
        tot = n = 0
        for batch in lab.batches("train", keys=("f",), shards_per_batch=4, shuffle=True, seed=ep, device=device):
            tgt, tl = lab.ctc_targets(batch["gt"], device)
            lp = layer(features(m, batch)).log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, tgt, batch["lengths"], tl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                layer.R[layer.is_note] *= (1.0 - LR * decay)
            tot += float(loss); n += 1
            if os.environ.get("SMOKE") and n >= 5:
                break
        hist.append(round(tot / max(n, 1), 4))
        print(f"  epoch {ep}: training loss {hist[-1]}", flush=True)
    Wb = layer.matrix().detach().cpu().numpy()
    np.savez(LAYER, W=Wb[:, :-1].copy(), b=Wb[:, -1].copy())
    res = {"keep": KEEP, "epochs": EPOCHS, "lr": LR, "training_loss": hist, "sets": {}}
    for s in (("dev",) if os.environ.get("SMOKE") else ("val", "dev")):
        res["sets"][s] = {name: lab.score(read(m, Wt, bt, s), itos, counts) for name, (Wt, bt) in arms(m).items()}
        for name, r in res["sets"][s].items():
            print(f"{s:4s} {name:30s} {lab.brief(r)}", flush=True)
    json.dump(res, open(f"{OUT}/stack_fit.json", "w"), indent=1)


def crops():
    m, itos = sequence_model()
    counts = lab.training_counts()
    res = {}
    for s in ("test", "p2c"):
        res[s] = {name: lab.score(read(m, Wt, bt, s), itos, counts) for name, (Wt, bt) in arms(m).items()}
        for name, r in res[s].items():
            print(f"{s:4s} {name:30s} {lab.brief(r)}", flush=True)
    json.dump(res, open(f"{OUT}/stack_crops.json", "w"), indent=1)


def build():
    from omr.models.crnn import CRNN
    m, itos = sequence_model("cpu")
    seq = {k: v.detach().clone() for k, v in m.state_dict().items()}
    ck = torch.load(S.CK, map_location="cpu", weights_only=False)
    base = ck["ema"] if ck.get("ema") is not None else ck["model"]
    for name, (Wt, bt) in arms(m, "cpu").items():
        tag = "v8pa" if "parts" in name else "v8a"
        sd = {k: v.clone() for k, v in base.items()}
        for k, v in seq.items():
            if k.startswith("lstm.rnns."):
                sd["rnns." + k.split("lstm.rnns.", 1)[1]] = v.float()
            elif k.startswith("attn."):
                sd[k] = v.float()
        sd["head_sem.weight"] = Wt.float().cpu().clone(); sd["head_sem.bias"] = bt.float().cpu().clone()
        new = dict(ck)
        new["config"] = dict(ck["config"], attn_layers=2)
        new["model"] = sd; new["ema"] = {k: v.clone() for k, v in sd.items()}
        new["metrics"] = dict(ck.get("metrics") or {}, sequence_model="model iteration 12: two self-attention layers after the BiLSTM (it12_seq.py v8_attn)",
                              output_layer=("model iteration 12 step 2: parts layer, keep 0.01 (it12_stack.py)" if tag == "v8pa" else "as trained with the attention layers"))
        os.makedirs(f"runs/crnn_{tag}", exist_ok=True)
        torch.save(new, f"runs/crnn_{tag}/best.pt")
        model = CRNN(**new["config"]); model.load_state_dict(new["ema"]); model.eval()
        worst = agree = frames = 0
        with torch.no_grad():
            for batch in lab.batches("dev", keys=("f",), device="cpu", limit=6):
                out = batch["f"]; L = batch["lengths"]
                from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
                for rnn in model.rnns:
                    packed = pack_padded_sequence(out, L.cpu(), batch_first=True, enforce_sorted=False)
                    out, _ = rnn(packed)
                    out, _ = pad_packed_sequence(out, batch_first=True, total_length=batch["f"].shape[1])
                a = model.head_sem(model.attn(out, L))
                ref = features_cpu(m, batch) @ Wt.float().T + bt.float()
                valid = torch.arange(a.shape[1])[None] < L[:, None]
                worst = max(worst, float((a - ref).abs()[valid].max()))
                agree += int((a.argmax(-1) == ref.argmax(-1))[valid].sum()); frames += int(valid.sum())
        print(f"wrote runs/crnn_{tag}/best.pt | reader class against the experiment's model on {frames} frames: largest difference of an output {worst:.2e}, "
              f"same best token on {agree} frames")


@torch.no_grad()
def features_cpu(m, batch):
    return m.attn(m.lstm(batch["f"], batch["lengths"]), batch["lengths"]).float()


def judge():
    import compare_readers as CR
    r = {k: CR.one(k) for k in ("v8", "v8p", "v8a", "v8pa") if os.path.exists(f"{READERS}/{k}/p2c_clean.json")}

    def clauses(new):
        n, p, v = r[new], r["v8p"], r["v8"]
        s1n, s1p = n["S1"]["SER_pct"], p["S1"]["SER_pct"]
        pn, pp = n["p2c_clean"]["errors"], p["p2c_clean"]["errors"]
        return {"S1 test SER not above v8p's": s1n <= s1p, "corrected P2 clean errors not above v8p's": pn <= pp,
                "one of the two at least 5 % lower": s1n <= 0.95 * s1p or pn <= 0.95 * pp,
                "P1 clean SER at most 0.15 points above v8's": n["pages_clean"]["SER_pct"] <= v["pages_clean"]["SER_pct"] + 0.15,
                "E1 48 parts on time": n["E1"]["parts_on_time"] == 48,
                "E1 onset F1 within 0.01 of v8's": n["E1"]["onset_f1"] >= v["E1"]["onset_f1"] - 0.01}
    out = {"readers": r, "clauses": {k: clauses(k) for k in ("v8pa", "v8a") if k in r}}
    ok = {k: all(c.values()) for k, c in out["clauses"].items()}
    out["verdict"] = "v8pa ADOPTED in place of v8p" if ok.get("v8pa") else ("v8a ADOPTED in place of v8p" if ok.get("v8a") else "v8p stays; the attention layers remain an option of the reader class")
    out["bootstrap_SER_points_against_v8p"] = {}
    import common as C
    for k in ("v8a", "v8pa"):
        if k in r:
            out["bootstrap_SER_points_against_v8p"][k] = {
                stem: C.paired_bootstrap(C.per_page(C.load_dump(f"{READERS}/v8p/{stem}_staves.json")), C.per_page(C.load_dump(f"{READERS}/{k}/{stem}_staves.json")))
                for stem in ("pages_clean", "p2c_clean")}
    json.dump(out, open(f"{OUT}/stack_judge.json", "w"), indent=1)
    for k, v in r.items():
        print(k, "| S1", v.get("S1"), "| E1", v.get("E1"), "| P1", {x: v["pages_clean"].get(x) for x in ("SER_pct", "errors")},
              "| corrected P2", {x: v["p2c_clean"].get(x) for x in ("SER_pct", "errors", "note_pitch", "duration", "exact")}, "| violin", v.get("violin"))
    for k, c in out["clauses"].items():
        print(k, c)
    print(out["bootstrap_SER_points_against_v8p"])
    print(out["verdict"])


def speed(n=60, threads=4):
    import time
    import cv2
    from omr.inference.recognize import StaffRecognizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cache_feats as CF
    torch.set_num_threads(threads)
    imgs = [cv2.imread(os.path.join("data", e["image"]), cv2.IMREAD_GRAYSCALE) for e in CF.crops("dev")[:n]]
    imgs = [im for im in imgs if im is not None]
    res = {"staves": len(imgs), "threads": threads}
    for name in ("v8", "v8p", "v8a", "v8pa"):
        rec = StaffRecognizer(f"runs/crnn_{name}/best.pt", device="cpu")
        rec.recognize_batch(imgs[:3])
        rounds = []
        for _ in range(3):
            t0 = time.perf_counter()
            for im in imgs:
                rec.recognize_batch([im])
            rounds.append(1000 * (time.perf_counter() - t0) / len(imgs))
        res[name] = {"ms_per_staff": round(sorted(rounds)[1], 1), "rounds": [round(x, 1) for x in rounds],
                     "weights": sum(p.numel() for p in rec.model.parameters())}
        print(name, res[name], flush=True)
    json.dump(res, open(f"{OUT}/speed.json", "w"), indent=1)


if __name__ == "__main__":
    {"fit": fit, "build": build, "crops": crops, "judge": judge, "speed": speed}[sys.argv[1]]()
