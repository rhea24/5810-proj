"""Count the PRIMUS staves that would exceed the readers' ``max_width`` once scaled to a taller input height."""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    index = os.path.join(ROOT, "data", "primus_index.json")
    out = os.path.join(ROOT, "output", "addons", "width_at_192px.json")
    entries = json.load(open(index, encoding="utf-8"))
    max_width = 2400
    heights = (128, 160, 192)
    counts = {h: 0 for h in heights}
    scaled_widths = {h: [] for h in heights}
    native_h, native_w = [], []
    for e in entries:
        w, h = int(e["width"]), int(e["height"])
        native_h.append(h)
        native_w.append(w)
        for hin in heights:
            sw = w * hin / h
            scaled_widths[hin].append(sw)
            if sw > max_width:
                counts[hin] += 1
    n = len(entries)
    res = {
        "index": "data/primus_index.json", "n_staves": n, "max_width": max_width,
        "method": "width * h_in / height per entry (the index's own width/height fields), counted when above max_width",
        "native_height": {"median": statistics.median(native_h), "min": min(native_h), "max": max(native_h)},
        "native_width": {"median": statistics.median(native_w), "min": min(native_w), "max": max(native_w)},
        "above_max_width": {str(h): {"staves": counts[h], "share": counts[h] / n,
                                     "scaled_width_median": statistics.median(scaled_widths[h]),
                                     "scaled_width_p99": sorted(scaled_widths[h])[int(0.99 * n)]} for h in heights},
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=2)
    for h in heights:
        print(f"height {h}: {counts[h]} of {n} staves ({100 * counts[h] / n:.2f} %) wider than {max_width} px")
    print("wrote", os.path.relpath(out, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
