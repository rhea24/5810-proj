"""Train the token n-gram LM used for CTC shallow fusion.

    python scripts/build_lm.py --vocab data/vocab/semantic_v2.json --out data/lm_semantic_v2.json
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr.data.primus import load_index, load_split  # noqa: E402
from omr.data.vocab import Vocab  # noqa: E402
from omr.models.ngram import TokenNGram  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="data/vocab/semantic_v2.json")
    ap.add_argument("--index", default="data/primus_index.json")
    ap.add_argument("--split", default="data/primus_split.json")
    ap.add_argument("--extra", action="append", default=["data/synth_incipits/index.json"])
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--out", default="data/lm_semantic_v2.json")
    args = ap.parse_args()
    vocab = Vocab.load(args.vocab)
    train_ids = set(load_split(args.split)["train"])
    seqs = []
    for e in load_index(args.index):
        if e["id"] in train_ids and all(t in vocab for t in e["semantic"]):
            seqs.append(vocab.encode(e["semantic"]))
    n_primus = len(seqs)
    for ex in args.extra:
        if os.path.exists(ex):
            for e in load_index(ex):
                if all(t in vocab for t in e["semantic"]):
                    seqs.append(vocab.encode(e["semantic"]))
    t = time.time()
    lm = TokenNGram(order=args.order).fit(seqs, len(vocab))
    lm.save(args.out)
    val_ids = set(load_split(args.split)["val"])
    tot_lp, tot_n = 0.0, 0
    for e in load_index(args.index):
        if e["id"] in val_ids and all(t in vocab for t in e["semantic"]):
            ids = vocab.encode(e["semantic"])
            tot_lp += lm.sequence_logprob(ids); tot_n += len(ids) + 1
    import math
    print(f"trained {args.order}-gram on {len(seqs)} sequences ({n_primus} PRIMUS) in {time.time()-t:.0f}s; "
          f"val perplexity = {math.exp(-tot_lp / max(tot_n, 1)):.2f}; saved {args.out}")


if __name__ == "__main__":
    main()
