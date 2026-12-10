"""The D37 chord data in numbers (CPU): pages, staves kept / dropped, chord tones, CTC slack, vocabulary coverage.

    python scripts/d37_data_report.py --out output/d37/data_report.json
"""
import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_page_crops import stacks_of  # noqa: E402

SETS = {"synth": ("data/synth_chords_v9", "data/page_crops_chords_v9"),
        "corpus": ("data/corpus_chords_v9", "data/page_crops_chords_v9_corpus")}


def meta_counts(meta):
    staves = [s for e in meta for s in e["staves"]]
    toks = [t for s in staves for t in s["tokens"]]
    heads = sum(len(s.get("heads", [])) for s in staves)
    layer2_staves = sum(1 for s in staves if any(h.get("layer") == 2 for h in s.get("heads", [])))
    layer2_bars = sum(sum(1 for h in s.get("heads", []) if h.get("layer") == 2) for s in staves)
    n_stacks = sum(1 for s in staves for _, _, chord in stacks_of(s["tokens"]) if chord)
    return {"pages": len(meta), "staves": len(staves), "tokens": len(toks), "heads": heads,
            "note_tokens": sum(t.startswith("note-") for t in toks), "chord_tokens": sum(t.startswith("chord-") for t in toks),
            "stacks": n_stacks, "staves_with_chords": sum(1 for s in staves if any(t.startswith("chord-") for t in s["tokens"])),
            "layer2_bars": layer2_bars, "staves_with_layer2": layer2_staves,
            "sources": len({e.get("source", "") for e in meta}) if any("source" in e for e in meta) else None,
            "braced_pages": sum(1 for e in meta if e.get("braces")) if any("braces" in e for e in meta) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/d37/data_report.json")
    args = ap.parse_args()
    os.chdir(ROOT)
    out = {}
    for name, (pages_dir, crops_dir) in SETS.items():
        meta_path, rep_path = os.path.join(pages_dir, "meta.json"), os.path.join(crops_dir, "report.json")
        if not (os.path.exists(meta_path) and os.path.exists(rep_path)):
            out[name] = {"missing": [p for p in (meta_path, rep_path) if not os.path.exists(p)]}
            continue
        meta = json.load(open(meta_path))
        rep = json.load(open(rep_path))
        crops = {k: rep[k] for k in ("pages", "staves_kept", "staves_unmatched", "staves_dropped_outside_crop",
                                     "staves_dropped_outside_crop_y", "staves_dropped_outside_crop_x_only", "heads_outside_crop",
                                     "heads_outside_crop_y", "heads_outside_crop_x", "crop_h_over_spacing") if k in rep}
        chords = dict(rep["chords"])
        by_size = collections.Counter()
        by_dens = collections.Counter()
        for k, v in chords["tones_by_size_density"].items():
            size, dens = k.split("x")
            by_size[int(size)] += v
            by_dens[dens] += v
        chords["tones_by_size"] = dict(sorted(by_size.items()))
        chords["tones_by_density"] = dict(by_dens)
        index = json.load(open(os.path.join(crops_dir, "index.json")))
        widths = sorted(e["width"] for e in index)
        inputs = sorted(e["width"] * 128.0 / e["height"] for e in index)
        slack = []
        for e in index:
            T = min(2400, e["width"] * 128.0 / e["height"]) / 4.0
            toks = e["semantic"]
            slack.append(T - len(toks) - sum(a == b for a, b in zip(toks, toks[1:])))
        slack.sort()
        ctc = {"staves": len(slack), "infeasible": sum(s < 0 for s in slack),
               "slack_frames": {q: round(slack[int(p * (len(slack) - 1))], 1) for q, p in (("min", 0), ("p5", 0.05), ("p50", 0.5))} if slack else {},
               "tokens_per_staff": {"p50": sorted(len(e["semantic"]) for e in index)[len(index) // 2], "max": max(len(e["semantic"]) for e in index)} if index else {}}
        out[name] = {"pages_dir": pages_dir, "crops_dir": crops_dir, "rendered": meta_counts(meta), "crops": crops,
                     "crop_width_px": {"p50": widths[len(widths) // 2] if widths else None, "max": widths[-1] if widths else None},
                     "input_width_px": {"p50": round(inputs[len(inputs) // 2]) if inputs else None, "max": round(inputs[-1]) if inputs else None,
                                        "over_2400": sum(w > 2400 for w in inputs)},
                     "ctc": ctc, "targets": chords}
        vocab_path = os.path.join("data", "vocab", "semantic_v3.json")
        if os.path.exists(vocab_path):
            vocab = set(json.load(open(vocab_path, encoding="utf-8")))
            oov = collections.Counter(t for e in index for t in e["semantic"] if t not in vocab)
            out[name]["vocab"] = {"file": vocab_path, "oov_tokens": sum(oov.values()), "oov_distinct": len(oov),
                                  "staves_with_oov": sum(1 for e in index if any(t not in vocab for t in e["semantic"])),
                                  "staves_trainable": sum(1 for e in index if all(t in vocab for t in e["semantic"])),
                                  "oov_chord_tokens": sum(v for t, v in oov.items() if t.startswith("chord-")),
                                  "oov_by_kind": dict(collections.Counter(t.split("-", 1)[0] for t in oov.elements())),
                                  "oov_counter": dict(oov.most_common())}
    pre = os.path.join("output", "d37", "precheck.json")
    if os.path.exists(pre):
        p = json.load(open(pre))
        out["precheck"] = {"final": p["final"], "module_constants": p["module_constants"], "seed": p["seed"]}
    json.dump(out, open(args.out, "w"), indent=1)
    for name in SETS:
        r = out.get(name, {})
        if "rendered" in r:
            print(f"{name}: {r['rendered']['pages']} pages, {r['rendered']['staves']} staves rendered; kept {r['crops']['staves_kept']}, "
                  f"dropped {r['crops']['staves_dropped_outside_crop']} (above/below {r['crops'].get('staves_dropped_outside_crop_y')}, "
                  f"beyond the ends {r['crops'].get('staves_dropped_outside_crop_x_only')}), unmatched {r['crops']['staves_unmatched']}; "
                  f"chord tones {r['targets']['chord_tones']} in {r['targets']['stacks']} stacks, seconds {r['targets']['share_with_second']}, "
                  f"hollow {r['targets']['share_hollow']}, by size {r['targets']['tones_by_size']}, by density {r['targets']['tones_by_density']}, "
                  f"OOV staves {r['targets'].get('vocab', {}).get('staves_with_oov')}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
