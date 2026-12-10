"""Measure the playback smoothness of a transcription from an export's JSON and performance MIDI.

    python scripts/playback_smoothness.py --prefix output/rach2/final_p1_8/score --out output/rach2/final_p1_8/smoothness.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", required=True, help="the export prefix: <prefix>.json and <prefix>.mid")
    ap.add_argument("--out", default="")
    ap.add_argument("--slow-factor", type=float, default=0.8)
    args = ap.parse_args()
    import pretty_midi
    d = json.load(open(args.prefix + ".json", encoding="utf-8"))
    pm = pretty_midi.PrettyMIDI(args.prefix + ".mid")
    s = d.get("summary", {})
    base = float((s.get("tempo") or {}).get("bpm") or pm.get_tempo_changes()[1][0])
    times, tempi = pm.get_tempo_changes()
    end = pm.get_end_time()
    durs = np.diff(list(times) + [end])
    slow = float(sum(dd for b, dd in zip(tempi, durs) if b < args.slow_factor * base))
    toks = d.get("part_tokens", [])
    fermata_tokens = sum(1 for part in toks for t in part if "fermata" in t)
    sym = s.get("symphony") or {}
    sync = s.get("sync") or d.get("sync_report") or {}
    repairs = sym.get("system_repairs")
    padded, trimmed = sync.get("padded"), sync.get("trimmed")
    ev = []
    for ins in pm.instruments:
        for n in ins.notes:
            ev.append((n.start, 1)); ev.append((n.end, -1))
    ev.sort()
    silences, cur, last_t, first = [], 0, None, None
    for t, delta in ev:
        if cur == 0 and delta == 1 and last_t is not None and first is not None and t - last_t >= 0.5:
            silences.append((round(last_t, 2), round(t, 2)))
        cur += delta
        if first is None:
            first = t
        if cur == 0:
            last_t = t
    silence_seconds = float(sum(b - a for a, b in silences))
    parts = []
    short_total = n_total = 0
    for ins in pm.instruments:
        n = sorted(ins.notes, key=lambda x: (x.start, x.pitch))
        if len(n) < 2:
            parts.append({"part": ins.name, "notes": len(n)})
            continue
        ioi = np.array([n[i + 1].start - n[i].start for i in range(len(n) - 1)])
        dur = np.array([x.end - x.start for x in n[:-1]])
        m = ioi > 1e-3
        ratio = dur[m] / ioi[m]
        gaps = [(round(n[i].end, 2), round(n[i + 1].start, 2)) for i in range(len(n) - 1) if n[i + 1].start - n[i].end >= 1.0]
        short_total += int(np.sum(ratio < 0.5)); n_total += int(m.sum())
        parts.append({"part": ins.name, "notes": len(n), "median_dur_over_ioi": round(float(np.median(ratio)), 3) if ratio.size else None,
                      "share_short": round(float(np.mean(ratio < 0.5)), 3) if ratio.size else None, "gaps_ge_1s": len(gaps), "gaps": gaps[:12]})
    # counted again after the first non-piano onset: the concerto's piano introduction is read nearly empty
    non_piano = [n.start for ins in pm.instruments if "piano" not in ins.name.lower() for n in ins.notes]
    t_entry = min(non_piano) if non_piano else 0.0
    sil_after = [(a, b) for a, b in silences if a >= t_entry]
    piano_gaps_after = sum(1 for ins in pm.instruments if "piano" in ins.name.lower()
                           for i, n in enumerate(sorted(ins.notes, key=lambda x: (x.start, x.pitch))[:-1])
                           if sorted(ins.notes, key=lambda x: (x.start, x.pitch))[i + 1].start - n.end >= 1.0
                           and sorted(ins.notes, key=lambda x: (x.start, x.pitch))[i + 1].start >= t_entry)
    all_gaps_after = sum(1 for ins in pm.instruments
                         for i, n in enumerate(sorted(ins.notes, key=lambda x: (x.start, x.pitch))[:-1])
                         if sorted(ins.notes, key=lambda x: (x.start, x.pitch))[i + 1].start - n.end >= 1.0
                         and sorted(ins.notes, key=lambda x: (x.start, x.pitch))[i + 1].start >= t_entry)
    after_entry = {"first_non_piano_onset_s": round(t_entry, 2), "global_silences_ge_0_5s": len(sil_after),
                   "global_silence_seconds": round(float(sum(b - a for a, b in sil_after)), 1),
                   "piano_part_gaps_ge_1s": int(piano_gaps_after), "part_gaps_ge_1s_total": int(all_gaps_after)}
    out = {"prefix": args.prefix, "base_bpm": base, "duration_s": round(end, 1), "after_first_non_piano_onset": after_entry,
           "tempo": {"changes": int(len(times)), "distinct_bpm": sorted({round(float(b), 1) for b in tempi}),
                     "seconds_below_slow_factor": round(slow, 1), "share_below_slow_factor": round(slow / end, 4) if end else None,
                     "fermata_tokens_read": fermata_tokens},
           "continuity": {"system_repairs": repairs, "padded_bars": padded, "trimmed_bars": trimmed,
                          "global_silences_ge_0_5s": len(silences), "global_silence_seconds": round(silence_seconds, 1), "silences": silences[:20],
                          "part_gaps_ge_1s_total": int(sum(p.get("gaps_ge_1s", 0) for p in parts))},
           "articulation": {"share_notes_shorter_than_half_ioi": round(short_total / max(1, n_total), 4), "notes_considered": n_total},
           "parts": parts, "performance_profile": ((d.get("studio") or {}).get("performance") or {}).get("profile")}
    text = (f"{args.prefix}: {end:.1f} s at base {base:.0f} bpm; tempo changes {len(times)} ({out['tempo']['distinct_bpm']}), "
            f"{100 * out['tempo']['share_below_slow_factor']:.1f} % of the time below {args.slow_factor:.1f}x tempo, fermata tokens {fermata_tokens}; "
            f"system repairs {repairs}; global silences >= 0.5 s: {len(silences)} ({silence_seconds:.1f} s); part gaps >= 1 s: {out['continuity']['part_gaps_ge_1s_total']}; "
            f"short notes {100 * out['articulation']['share_notes_shorter_than_half_ioi']:.1f} %; profile {out['performance_profile']}; "
            f"after the orchestra enters ({t_entry:.1f} s): silences {len(sil_after)} ({after_entry['global_silence_seconds']} s), piano gaps {piano_gaps_after}, all gaps {all_gaps_after}")
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
