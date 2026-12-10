"""Check a T2 typing of the concerto's piano staves (piano_t2_skeleton.py's protocol) and print every problem.

    python scripts/piano_t2_check.py assets/benchmarks/rach2_piano_t2_train.typing_a.json [--pages p021 p027]
"""
import argparse
import json
import re
import sys
from fractions import Fraction

VALUES = {"whole": Fraction(4), "half": Fraction(2), "quarter": Fraction(1), "eighth": Fraction(1, 2), "sixteenth": Fraction(1, 4),
          "thirty_second": Fraction(1, 8), "sixty_fourth": Fraction(1, 16), "double_whole": Fraction(8)}
TUPLET = {3: Fraction(2, 3), 5: Fraction(4, 5), 6: Fraction(4, 6), 7: Fraction(4, 7), 2: Fraction(3, 2)}
PITCH = re.compile(r"^([A-G])(#{1,2}|b{1,2})?(-?\d)$")
LET = "CDEFGAB"


def value(d):
    m = re.match(r"^([a-z_]+)(\.*)$", d or "")
    if not m or m.group(1) not in VALUES:
        return None
    v = VALUES[m.group(1)]
    add, dots = v, len(m.group(2))
    for _ in range(dots):
        add /= 2
        v += add
    return v


def bar_len(time):
    if time in (None, "C", "C/", "2/2", "4/4"):
        return Fraction(4)
    m = re.match(r"^(\d+)/(\d+)$", str(time))
    return Fraction(int(m.group(1)) * 4, int(m.group(2))) if m else Fraction(4)


def height(p):
    m = PITCH.match(p)
    return int(m.group(3)) * 7 + LET.index(m.group(1)) if m else None


def check(doc, pages=None):
    errs = []
    for key, P in doc["pages"].items():
        if pages and key not in pages:
            continue
        for sy in P["systems"]:
            for role, st in sy["staves"].items():
                where = f"{key} s{sy['system']} {role}"
                if not isinstance(st.get("key"), int) or not -7 <= st["key"] <= 7:
                    errs.append(f"{where}: key must be an integer -7..7 (got {st.get('key')!r})")
                time = st.get("time")
                if time is not None and time not in ("C", "C/") and not re.match(r"^\d+/\d+$", str(time)):
                    errs.append(f"{where}: time {time!r}")
                cur_time = time
                for b in st["bars"]:
                    L = bar_len(cur_time)
                    last_beat, end = -1.0, Fraction(0)
                    for e in b["onsets"]:
                        if e.get("time"):
                            cur_time = e["time"]
                            L = bar_len(cur_time)
                        beat = e.get("beat")
                        if not isinstance(beat, (int, float)) or beat < -1e-6 or beat > float(L) + 1e-6:
                            errs.append(f"{where} bar {b['bar']}: beat {beat!r} outside the bar")
                            continue
                        if beat < last_beat - 1e-6:
                            errs.append(f"{where} bar {b['bar']}: beat {beat} after {last_beat}")
                        last_beat = beat
                        fb = Fraction(beat).limit_denominator(60)
                        if "rest" in e:
                            v = value(e["rest"])
                            if v is None:
                                errs.append(f"{where} bar {b['bar']} beat {beat}: rest value {e['rest']!r}")
                            else:
                                end = max(end, fb + v * TUPLET.get(e.get("tuplet"), 1))
                            continue
                        heads = e.get("heads") or []
                        if not heads:
                            errs.append(f"{where} bar {b['bar']} beat {beat}: an entry without heads or rest")
                        hs = []
                        for h in heads:
                            if height(h.get("p", "")) is None:
                                errs.append(f"{where} bar {b['bar']} beat {beat}: pitch {h.get('p')!r}")
                                continue
                            v = value(h.get("d"))
                            if v is None:
                                errs.append(f"{where} bar {b['bar']} beat {beat}: value {h.get('d')!r} of {h.get('p')}")
                                continue
                            hs.append(height(h["p"]))
                            if not e.get("grace"):
                                end = max(end, fb + v * TUPLET.get(h.get("tuplet"), 1))
                        if hs != sorted(hs, reverse=True):
                            errs.append(f"{where} bar {b['bar']} beat {beat}: heads not top-down {[h.get('p') for h in heads]}")
                    if b["onsets"] and not (L - Fraction(1, 4) <= end <= L + Fraction(1, 4)):
                        errs.append(f"{where} bar {b['bar']}: content ends at {float(end):.3f} quarters, the bar has {float(L)}")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("typing")
    ap.add_argument("--pages", nargs="*", default=None)
    args = ap.parse_args()
    doc = json.load(open(args.typing, encoding="utf-8"))
    errs = check(doc, args.pages)
    for e in errs:
        print(e)
    print(f"{len(errs)} problem(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
