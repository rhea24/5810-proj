"""D52b development: the grid of output/bar_check/grid52b as one table.
    python scripts/d52b_grid_table.py cfg1 cfg2 ..."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["v8_mendel", "v8_tchaik", "v8_tchaik2", "stack_mendel", "stack_tchaik", "stack_tchaik2"]


def load(s, c):
    return json.load(open(os.path.join(ROOT, "output", "bar_check", "grid52b", f"{s}_{c}.json")))["all"]


base = {s: load(s, "base") for s in SETS}
print("cfg".ljust(18), " ".join(s.rjust(13) for s in SETS), "| F1 delta min / sum | values fixed/broken, per set")
for c in sys.argv[1:]:
    row, d, fx, br, per = [], [], 0, 0, []
    for s in SETS:
        a = load(s, c)
        row.append(f"{a['onset_acc']:.3f}")
        d.append(a["note_f1"] - base[s]["note_f1"])
        f, b = a["values_fixed_broken"]
        fx += f
        br += b
        per.append(f"{f}/{b}")
    print(c.ljust(18), " ".join(x.rjust(13) for x in row), f"| {min(d):+.4f} {sum(d):+.4f} | {fx}/{br}  {' '.join(per)}")
