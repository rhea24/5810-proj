"""Re-score the hand-written baseline on the S1 test staves with the scorer every reader version uses.

    python scripts/baseline_rescore.py --iteration 0 --out output/eval_heldout/iter0_primus_test_aligned.json
    python scripts/baseline_rescore.py --iteration 1 --out output/eval_heldout/iter0b_primus_test_aligned.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
DUR_NAMES = {4.0: 'whole', 2.0: 'half', 1.0: 'quarter', 0.5: 'eighth', 0.25: 'sixteenth',
             6.0: 'whole.', 3.0: 'half.', 1.5: 'quarter.', 0.75: 'eighth.'}


def notes_to_symbols(notes):
    """Identical to main.py::_notes_to_symbols."""
    out = []
    for n in notes:
        m = n.get('midi_note', 60)
        pitch = f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}" if 0 <= m < 128 else 'C4'
        out.append(f"note-{pitch}_{DUR_NAMES.get(n.get('duration', 1.0), 'quarter')}")
    return out


_ITER = 0
_TMP = None


def _init(iteration, tmpdir):
    global _ITER, _TMP
    os.chdir(REPO)
    _ITER, _TMP = iteration, tmpdir


def run_one(item):
    from src.pipeline import run_pipeline
    sid, image = item
    try:
        res = run_pipeline(os.path.join(REPO, "data", image), os.path.join(_TMP, f"w{os.getpid()}.mid"), iteration=_ITER)
        raw = [{'pitch': n['midi_note'], 'duration': n['duration']} for n in res['notes']]
        return sid, notes_to_symbols(res['notes']), raw, None
    except Exception as e:
        return sid, [], None, f"{type(e).__name__}: {e}"


def positional_check(items, by_id, n=1000):
    from src.evaluate import compute_ser, evaluate_single, parse_semantic_encoding
    rows = []
    for sid, image in items[:n]:
        pred, raw, err = by_id[sid]
        if err:
            continue  # main.py skipped failures the same way
        sem = os.path.join(REPO, "data", os.path.splitext(image)[0] + ".semantic")
        m = evaluate_single(raw, gt_semantic_path=sem)
        with open(sem) as f:
            m['SER'] = compute_ser(pred, parse_semantic_encoding(f.read())) * 100
        rows.append(m)
    return {k: sum(r[k] for r in rows) / len(rows) for k in ("PA", "RA", "NLA", "SER")} | {"n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(REPO)
    from omr.eval.metrics import evaluate_sequences, per_category_errors, staff_level_summary

    index = {e["id"]: e for e in json.load(open("data/primus_index.json"))}
    test_ids = json.load(open("data/primus_split.json"))["test"]
    items = [(i, index[i]["image"]) for i in test_ids]
    if args.limit:
        items = items[:args.limit]
    t0 = time.time()
    tmpdir = tempfile.mkdtemp(prefix="baseline_midi_")
    with Pool(args.workers, initializer=_init, initargs=(args.iteration, tmpdir)) as pool:
        results = pool.map(run_one, items, chunksize=16)
    by_id = {sid: (pred, raw, err) for sid, pred, raw, err in results}
    preds = [by_id[i][0] for i, _ in items]
    gts = [index[i]["semantic"] for i, _ in items]
    failures = {i: by_id[i][2] for i, _ in items if by_id[i][2]}
    check = positional_check(items, by_id)
    metrics = evaluate_sequences(preds, gts)
    out = {"what": f"hand-written baseline, src iteration {args.iteration} ({'iteration 0' if args.iteration == 0 else 'iteration 0b, revised rules'}), "
                   "scored like every reader version: omr.eval.metrics on data/primus_index.json semantic tokens",
           "split": "test", "n": len(items), "seconds": time.time() - t0, "pipeline_failures": len(failures),
           "failure_examples": dict(list(failures.items())[:10]),
           "positional_check_first_1000": check,
           "metrics": {k: v for k, v in metrics.items() if k in ("SER", "SeqER", "n_seqs", "PA", "RA", "NLA", "n_notes")},
           "staff_level": staff_level_summary(preds, gts),
           "categories": per_category_errors(preds, gts),
           "preds": {i: p for (i, _), p in zip(items, preds)}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)
    m = out["metrics"]
    print(f"n={len(items)} failures={len(failures)} {out['seconds']:.0f}s  SER {100*m['SER']:.2f}%  NLA {100*m['NLA']:.2f}%  "
          f"PA {100*m['PA']:.2f}%  RA {100*m['RA']:.2f}%  staves with any error {100*m['SeqER']:.1f}%  "
          f"no error {100*out['staff_level']['frac_exact']:.1f}%  audible {100*out['staff_level']['frac_audible']:.1f}%")
    print("positional check, first 1,000 (proposal's metric):", {k: round(v, 2) for k, v in check.items()})


if __name__ == "__main__":
    main()
