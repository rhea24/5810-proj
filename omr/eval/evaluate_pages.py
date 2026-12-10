"""Evaluate the full page pipeline on synthetic pages with ground truth.

    python -m omr.eval.evaluate_pages --meta data/synth_pages/meta.json --n 60
    python -m omr.eval.evaluate_pages ... --photo 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List

import cv2
import numpy as np

from omr import DEFAULT_CKPT
from omr.data.augment import PhotoAugment
from omr.eval.metrics import evaluate_sequences, per_category_errors, staff_level_summary
from omr.inference.page import PagePipeline, merge_part_tokens
from omr.inference.recognize import StaffRecognizer


def _photo(img: np.ndarray, strength: float, rng: random.Random) -> np.ndarray:
    aug = PhotoAugment(strength, geometry=True)
    from omr.data.augment import rotate, perspective
    out = rotate(img, rng.uniform(-6, 6) * strength)
    if rng.random() < 0.6:
        out = perspective(out, 0.04 * strength)
    return aug(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/synth_pages/meta.json")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--photo", type=float, default=0.0, help="simulate photo capture with this strength (0 = clean)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--beam", type=int, default=0)
    ap.add_argument("--analysis-only", action="store_true", help="evaluate staff/system detection only (no recognizer)")
    ap.add_argument("--device", default=None, help="cuda|cpu for the recognizer (default: cuda if available)")
    ap.add_argument("--tie-rescoring", default="", help="JSON thresholds of the context-dependent tie rule (D18)")
    ap.add_argument("--ignore-tokens", default="",
                    help="comma-separated tokens dropped from predictions and ground truth before scoring (e.g. keySignature-CM)")
    ap.add_argument("--page-ablation", default="",
                    help="D22: comma-separated page-pipeline switches, or 'd6-before' = the pipeline as it was before the D6 rules "
                         "(legacy_binarize, legacy_quad, no_rescue, no_min_spacing, legacy_paper)")
    ap.add_argument("--dump-staves", default="",
                    help="write every matched staff's prediction and ground truth (for error analysis of page staves)")
    ap.add_argument("--dump-conf", action="store_true",
                    help="with --dump-staves: also each staff's per-token reader confidences (ensembles over page staves)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="the page resized by this factor before the pipeline sees it (a smaller or larger scan)")
    ap.add_argument("--marks", default="",
                    help="weights of the mark detector: its fermata boxes are written per staff by --dump-extra")
    ap.add_argument("--dump-extra", action="store_true",
                    help="with --dump-staves: each staff's page, tokens before --ignore-tokens, token x positions and geometry")
    args = ap.parse_args(argv)
    from omr.inference.page import set_page_ablation
    ablation = sorted(set_page_ablation([a for a in args.page_ablation.split(",") if a]))
    rng = random.Random(args.seed)
    # PhotoAugment draws from the global generators
    random.seed(args.seed)
    np.random.seed(args.seed)
    meta = json.load(open(args.meta))
    base = os.path.dirname(args.meta)
    items = meta[: args.n]
    pipe = PagePipeline(None if args.analysis_only else StaffRecognizer(args.ckpt, device=args.device, tie_rescoring=args.tie_rescoring or None),
                        beam=args.beam)
    ignore = {t for t in args.ignore_tokens.split(",") if t}

    staff_tp = staff_fp = staff_fn = 0
    sys_ok = parts_ok = pages = 0
    staff_preds: List[List[str]] = []
    staff_gts: List[List[str]] = []
    staff_checks: List = []
    staff_confs: List = []
    staff_extra: List = []
    detector = None
    if args.marks:
        from omr.inference.dynamics import MarkingDetector
        detector = MarkingDetector(args.marks, conf=0.05)
        # loading the detector draws from the global generators, so seed again
        random.seed(args.seed)
        np.random.seed(args.seed)
    part_preds: List[List[str]] = []
    part_gts: List[List[str]] = []
    skew_err = []
    t_total = 0.0
    for page_no, item in enumerate(items):
        img = cv2.imread(os.path.join(base, item["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        gt_staves = item["staves"]
        if not gt_staves:
            continue
        true_angle = 0.0
        if args.photo > 0:
            ang = rng.uniform(-6, 6) * args.photo
            from omr.data.augment import rotate as _rot
            img_in = PhotoAugment(args.photo, geometry=False)(_rot(img, ang))
            true_angle = ang
        else:
            img_in = img
        if abs(args.scale - 1.0) > 1e-6:
            img_in = cv2.resize(img_in, None, fx=args.scale, fy=args.scale,
                                interpolation=cv2.INTER_AREA if args.scale < 1 else cv2.INTER_CUBIC)
        t = time.time()
        page = pipe.analyze(img_in, deskew=True) if args.analysis_only else pipe.run(img_in, deskew=True)
        if args.analysis_only:
            page.part_tokens = [[] for _ in page.parts]
        t_total += time.time() - t
        pages += 1
        ferm, page_ferm = {}, []
        if detector is not None and page.staves:
            from omr.inference.fermata import page_fermatas, staff_fermatas
            med_sp = float(np.median([s.spacing for s in page.staves]))
            rng_state = (random.getstate(), np.random.get_state())
            dets = detector.detect(page.image, scale=float(np.clip(20.0 / max(med_sp, 1e-3), 0.4, 2.5)))
            random.setstate(rng_state[0]); np.random.set_state(rng_state[1])
            ferm = staff_fermatas(page.staves, dets)
            page_ferm = page_fermatas(page.binary, dets)
            if os.environ.get("OMR_FERMATA_SIDE", "1") == "1":
                from omr.inference.dynamics import associate_markings
                marked = associate_markings(page.staves, [d for d in dets if d.cls == "fermata"], min_conf=0.0, class_conf={},
                                            binary=page.binary)
                for k, (toks, xs) in marked.items():
                    page.staves[k].tokens, page.staves[k].x_positions = toks, xs
                page.part_tokens = [merge_part_tokens([page.staves[i].tokens for i in part]) for part in page.parts]

        def extra(si, s):
            return {"page": page_no, "file": item["file"], "raw": list(s.tokens), "x": [int(x) for x in s.x_positions],
                    "spacing": float(s.spacing), "lines": [int(y) for y in s.lines], "crop": [int(v) for v in s.crop_box],
                    "system": int(s.system), "index": int(s.index_in_system), "n_staves": len(page.staves),
                    "fermatas": ferm.get(si, []), "page_fermatas": page_ferm, "x0x1": [int(s.x0), int(s.x1)]}
        if args.photo > 0:
            skew_err.append(abs(page.angle + true_angle))
        if args.photo == 0:
            matched = set()
            for si, s in enumerate(page.staves):
                best, best_d = None, 1e9
                for gi, g in enumerate(gt_staves):
                    if gi in matched:
                        continue
                    d = float(np.mean(np.abs(np.array(s.lines) / (page.scale * args.scale) - np.array(g["lines"]))))
                    if d < best_d:
                        best, best_d = gi, d
                if best is not None and best_d < 0.5 * gt_staves[best]["spacing"]:
                    matched.add(best)
                    staff_tp += 1
                    staff_preds.append(s.tokens); staff_gts.append(gt_staves[best]["tokens"])
                    staff_checks.append(s.clef_check)
                    staff_confs.append(list(s.confidences))
                    staff_extra.append(extra(si, s))
                else:
                    staff_fp += 1
            staff_fn += len(gt_staves) - len(matched)
        else:
            # geometric change: match by reading order when the count agrees
            if len(page.staves) == len(gt_staves):
                for si, (s, g) in enumerate(zip(page.staves, gt_staves)):
                    staff_preds.append(s.tokens); staff_gts.append(g["tokens"])
                    staff_checks.append(s.clef_check)
                    staff_confs.append(list(s.confidences))
                    staff_extra.append(extra(si, s))
                staff_tp += len(gt_staves)
            else:
                staff_fn += len(gt_staves)
        gt_n_sys = len(set(g["system"] for g in gt_staves))
        gt_n_parts = len(set(g["part"] for g in gt_staves))
        sys_ok += int(page.n_systems == gt_n_sys)
        parts_ok += int(len(page.parts) == gt_n_parts)
        gt_parts: Dict[int, List[List[str]]] = {}
        for g in sorted(gt_staves, key=lambda g: (g["system"], g["part"])):
            gt_parts.setdefault(g["part"], []).append(g["tokens"])
        for pi, lists in sorted(gt_parts.items()):
            gt_tokens = merge_part_tokens(lists)
            pred_tokens = page.part_tokens[pi] if pi < len(page.part_tokens) else []
            part_preds.append(pred_tokens); part_gts.append(gt_tokens)

    if ignore:
        staff_preds = [[t for t in p if t not in ignore] for p in staff_preds]
        staff_gts = [[t for t in g if t not in ignore] for g in staff_gts]
        part_preds = [[t for t in p if t not in ignore] for p in part_preds]
        part_gts = [[t for t in g if t not in ignore] for g in part_gts]
    staff_m = evaluate_sequences(staff_preds, staff_gts) if staff_gts else {}
    part_m = evaluate_sequences(part_preds, part_gts) if part_gts else {}
    res = {
        "pages": pages, "photo": args.photo, "seed": args.seed, "page_ablation": ablation,
        **({"scale": args.scale} if abs(args.scale - 1.0) > 1e-6 else {}),
        "staff_recall": staff_tp / max(staff_tp + staff_fn, 1), "staff_precision": staff_tp / max(staff_tp + staff_fp, 1),
        "system_count_acc": sys_ok / max(pages, 1), "part_count_acc": parts_ok / max(pages, 1),
        "staff_level": staff_m, "part_level": part_m, "sec_per_page": t_total / max(pages, 1),
        "skew_abs_err_deg": float(np.mean(skew_err)) if skew_err else None,
        "staff_categories": per_category_errors(staff_preds, staff_gts) if staff_gts else {},
        "staff_kinds": staff_level_summary(staff_preds, staff_gts) if staff_gts else {},
    }
    if args.dump_staves:
        os.makedirs(os.path.dirname(args.dump_staves) or ".", exist_ok=True)
        json.dump({"meta": args.meta, "photo": args.photo, "seed": args.seed,
                   "items": [dict({"pred": p, "gt": g}, **({"clef_check": c} if c is not None else {}),
                                  **({"conf": cf} if args.dump_conf else {}), **(ex if args.dump_extra else {}))
                             for p, g, c, cf, ex in zip(staff_preds, staff_gts, staff_checks, staff_confs, staff_extra)]},
                  open(args.dump_staves, "w"))
    print(json.dumps(res, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
