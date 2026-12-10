"""Collect the evaluation artifacts behind `metrics/METRICS.md` into `metrics/artifacts/` and write `metrics/summary.json`."""
import csv
import glob
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "metrics", "artifacts")

GROUPS = {
    "baseline": ["output/baseline/iter0/results_iter0.json", "output/baseline/iter1/results_iter1.json",
                 "output/baseline/iter0_test/results_iter0.json", "output/baseline/iter1_test/results_iter1.json"],
    "recognizer_v1": ["output/eval_v1/*.json", "runs/crnn_v1/log.csv", "output/quick_v1e0/primus_greedy.json"],
    "recognizer_v2": ["output/eval_v2/*.json", "runs/crnn_v2/log.csv"],
    "recognizer_v3": ["output/eval_v3/*.json", "runs/crnn_v3/log.csv", "output/eval_v3_pages2/*.json"],
    "heldout_remeasurements": ["output/eval_heldout/*.json"],
    "detector": ["runs/yolo_dyn_v1/results.csv", "runs/detect/runs/yolo_dyn_v2/results.csv"],
    "page_analysis": ["output/eval_page_analysis/*.json", "output/eval_page_analysis_v2/*.json",
                      "output/eval_page_analysis_v3/*.json"],
    "addons": ["output/addons/tempo_ocr.json", "output/addons/tempo_ocr_v2.json", "output/addons/part_sheets.json",
               "output/addons/grand_staff.json",
               "output/addons/marking_coverage_clean.json", "output/addons/marking_coverage_photo.json",
               "output/addons/width_at_192px.json"],
    "page_analysis_final": ["output/eval_page_analysis_v4/*.json"],
    "demos_v3": ["output/final_demo_v3/*.json"],
    "music_ai": ["output/addons/symphony.json", "output/addons/symphony_vs_previous_pipeline.json", "output/addons/harmony_dev.json", "output/addons/harmony_test.json",
                 "output/addons/music_ai.json", "output/addons/symphony_versions/*.json",
                 "output/addons/music_ai_ablation_bar.json", "output/addons/harmony_dev_untuned.json",
                 "output/addons/harmony_test_untuned.json", "output/addons/music_ai_ablation_estimator_v0.json"],
    "demos_ai": ["output/final_demo_ai/*.json"],
    "demos_v2": ["output/final_demo/*.json"],
    "detector_d17": ["output/eval_detector_d17/*.json", "output/eval_detector_thr/report_*.json", "output/eval_detector_v2/*.json"],
    "recognizer_v3_tie": ["output/eval_v3_tie/*.json", "output/postproc/tie_rescoring_report.json",
                          "output/postproc/v3_primus_val.json", "output/postproc/v3_primus_test.json"],
    "ensemble_d19": ["output/addons/symphony_meter.json", "output/addons/symphony_meter_versions/*.json",
                     "output/addons/symphony_final.json", "output/addons/symphony_final_versions/*.json"],
    "staff_level": ["output/postproc/staff_level.json", "output/postproc/v1_primus_test.json", "output/postproc/v1_camera_test.json",
                    "output/postproc/v2_primus_test.json", "output/postproc/v2_camera_test.json",
                    "output/postproc/v3_primus_test.json", "output/postproc/v3_camera_test.json",
                    "output/postproc/v3tie_primus_test.json", "output/postproc/v3tie_camera_test.json"],
    "review_queue": ["output/addons/review_queue_v3.json", "output/addons/review_queue_v2.json",
                     "output/addons/review_queue_v2_v7.json", "output/addons/review_queue_v2_shipped_D21_backup.json",
                     "output/addons/review_queue_v2_v8.json", "output/addons/review_queue_v2_shipped_D31_backup.json",
                     "output/addons/review_queue_v2_v5.json"],
    "page_analysis_seeded": ["output/eval_page_analysis_final/*.json", "output/eval_page_analysis_d6_seeded/*.json",
                             "output/eval_page_analysis_d6before/*.json"],
    "pages_seeded": ["output/eval_pages_seeded/*.json"],
    "recognizer_v4": ["output/eval_v4/*.json", "runs/crnn_v4/log.csv"],
    "recognizer_v5": ["output/eval_v5/*.json", "runs/crnn_v5/log.csv"],
    "recognizer_v6": ["output/eval_v6/*.json", "runs/crnn_v6/log.csv"],
    "ensemble_oracle": ["output/ensemble/oracle_val.json"],
    "tie_audit": ["output/tie_audit/score_s1.json", "output/tie_audit/summary.json", "output/tie_audit/key.json"],
    "grace_order": ["output/grace_order/summary.json", "output/grace_order/s1_grace_rows.json", "output/grace_order/canonicalize_stats.json",
                    "output/grace_order/audit/summary.json",
                    "output/grace_order/score_v6_test.json", "output/grace_order/score_v7_test.json"],
    "recognizer_v7": ["output/eval_v7/*.json", "runs/crnn_v7/log.csv", "runs/crnn_v7/best_pt_provenance.json",
                      "output/pytest_full_2026-11-01_v7.log"],
    "error_analysis_v7": ["output/error_analysis_v7/summary.json", "output/error_analysis_v7/s1_test.json", "output/error_analysis_v7/s1_val.json",
                          "output/error_analysis_v7/s2_camera.json", "output/error_analysis_v7/p1_pages.json", "output/error_analysis_v7/p2_pages.json"],
    "real_score_pages": ["assets/benchmarks/real_score_pages.json", "output/real_score_pages/rach2_before.json", "output/real_score_pages/rach2_after.json",
                         "output/real_score_pages/rach2_after_d34.json", "output/real_score_pages/instruments_before.json",
                         "output/real_score_pages/instruments_after.json", "output/real_score_pages/fill_study2.json"],
    "eval_d33": ["output/eval_d33/*.json"],
    "eval_d34": ["output/eval_d34/*.json", "output/pytest_full_2026-11-02.log"],
    "recognizer_v8": ["output/eval_v8/*.json", "runs/crnn_v8/log.csv", "runs/crnn_v8/best_pt_provenance.json", "runs/crnn_v8/args.json",
                      "runs/crnn_v8/train.log", "runs/crnn_v8/train_resume1.log"],
    "recognizer_v9": ["output/eval_v9/*.json", "runs/crnn_v9/log.csv", "runs/crnn_v9/args.json", "runs/crnn_v9/train.log",
                      "runs/crnn_v9/train_resume1.log"],
    "chords_d37": ["output/d37/c1_synth_test_v8.json", "output/d37/c1_synth_test_v9.json", "output/d37/c1_real_v8.json", "output/d37/c1_real_v9.json",
                   "output/d37/c2_v8_base.json", "output/d37/c2_v9.json", "output/eval_v9/dev/*.json"],
    "piano_d44": ["output/d44/verdict.json", "output/d44/choice.json", "output/d44/dev_*.json", "output/d44/test_*.json",
                  "output/d45/verdict.json", "output/d45/choice.json", "output/d45/dev_*.json", "output/d45/test_*.json"],
    "slots_d46": ["output/d46/verdict.json", "output/d46/heldout_*.json", "output/d46/dev_*.json", "output/d46/r1_switches.json",
                  "output/d46/p*_*.json", "output/d46/e1_*.json", "output/d46b/verdict.json", "output/d46b/heldout_*.json",
                  "output/d46b/dev_*.json", "output/d46b/r1_switches.json", "output/d46b/p*_*.json", "output/d46b/e1_*.json",
                  "output/d46b/devguard/*.json"],
    "carry_d48": ["output/d48/verdict.json", "output/d48/test_*.json", "output/d48/dev_*.json", "output/d48/p*_*.json",
                  "output/d48/e1_*.json"],
    "violin_d49": ["output/violin_eval/d49_verdict.json", "output/violin_eval/d50_verdict.json", "output/violin_eval/d51_verdict.json",
                   "output/violin_eval/choice_d49.json", "output/violin_eval/test_*.json", "output/violin_eval/dev_v8.json",
                   "output/violin_eval/dev_v8_keys.json", "output/violin_eval/dev_v8_xs1.3.json", "output/violin_eval/dev_v12vA_e4_xs1.2.json",
                   "output/violin_eval/dev_v12v_*_epoch_*.json", "output/violin_eval/p1_*.json", "output/violin_eval/d50_p*_*.json",
                   "output/violin_eval/r1_d50.json", "output/violin_eval/diag/*.json"],
    "bars_d52": ["output/bar_check/test/verdict.json", "output/bar_check/test/v8_*.json", "output/bar_check/test/stack_*.json",
                 "output/bar_check/test/p1_*.json", "output/bar_check/test/p2_*.json", "output/bar_check/test/e1_*.json",
                 "output/bar_check/test/diag/*.json", "output/bar_check/dev_*.json", "output/bar_check/devguard/*.json",
                 "output/bar_check/mendelssohn64*_diag.json"],
    "bars_d52b": ["output/bar_check/test52b/*.json", "output/bar_check/grid52b/*.json", "output/bar_check/e1dev/*.json"],
    "chords_d43": ["output/eval_d43/verdict.json", "output/eval_d43/c1b_*.json", "output/eval_d43/c2b_*.json", "output/eval_d43/c2_p001_*.json",
                   "output/eval_d43/pages_clean_*.json", "output/eval_d43/corpus_clean_*.json", "output/eval_d43/symphony_*.json",
                   "output/d43/dev_grid.json", "output/d43/dev_grid2.json"],
    "error_analysis_v8": ["output/error_analysis_v8/*.json"],
    "playback_d36": ["output/rach2/final_p1_8/smoothness_before.json", "output/eval_d36/verdict.json", "output/eval_d36/rach2/smoothness_after.json",
                     "output/eval_d36b/verdict.json", "output/eval_d36b/rach2/smoothness_after.json", "output/rach2/v8_d36b_p1_8/smoothness.json"],
    "alignment_d38": ["output/eval_d38/verdict.json", "output/eval_d38/verdict_first_run_parser_bug.json", "output/eval_d38/assign_after.json",
                      "output/eval_d38/assign_base.json", "output/eval_d38/rach2/smoothness_after.json", "output/eval_d38/symphony.json",
                      "output/eval_d38/real_score_pages.json", "output/eval_d38/dev/*_assign.json"],
    "alignment_d39": ["output/eval_d39/verdict.json", "output/eval_d39/assign_d39.json", "output/eval_d39/assign_base.json",
                      "output/eval_d39/rach2_d39/smoothness.json", "output/eval_d39/rach2_base/smoothness.json", "output/eval_d39/symphony.json",
                      "output/eval_d39/instruments.json", "output/eval_d39/dev/*_assign.json"],
    "tempo_d40": ["output/eval_d40/verdict.json", "output/eval_d40/rach2/smoothness.json", "output/eval_d40/assign_after.json",
                  "output/eval_d40/symphony.json",
                  "output/eval_d40b/verdict.json", "output/eval_d40b/rach2_d40/smoothness.json", "output/eval_d40b/rach2_base/smoothness.json",
                  "output/eval_d40b/assign_d40.json"],
    "tempo_d41": ["output/eval_d41/verdict.json", "output/eval_d41/t1_base.json", "output/eval_d41/t1_d41.json", "output/eval_d41/tempo_ocr_base.json",
                  "output/eval_d41/tempo_ocr_d41.json", "output/eval_d41b/verdict.json", "output/eval_d41b/t1_base.json", "output/eval_d41b/t1_d41b.json",
                  "output/eval_d41b/tempo_ocr_base.json", "output/eval_d41b/tempo_ocr_d41b.json", "output/eval_d41c/verdict.json", "output/eval_d41c/t1_base.json",
                  "output/eval_d41c/t1_d41c.json", "output/eval_d41c/tempo_ocr_base.json", "output/eval_d41c/tempo_ocr_d41c.json"],
    "tempo_d42": ["output/eval_d42/verdict.json", "output/eval_d42/t1_base.json", "output/eval_d42/t1_d42.json", "output/eval_d42/tempo_ocr_base.json",
                  "output/eval_d42/tempo_ocr_d42.json", "output/eval_d42b/verdict.json", "output/eval_d42b/t1_base.json", "output/eval_d42b/t1_d42.json",
                  "output/eval_d42b/tempo_ocr_base.json", "output/eval_d42b/tempo_ocr_d42.json"],
}


def _rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def copy_artifacts():
    copied = []
    for group, patterns in GROUPS.items():
        out = os.path.join(DST, group)
        os.makedirs(out, exist_ok=True)
        for pat in patterns:
            for src in sorted(glob.glob(os.path.join(ROOT, pat))):
                name = os.path.basename(src)
                if name.endswith("_preds.json"):
                    continue          # per-staff prediction dumps: large, not copied
                if group.startswith("error_analysis") and name.endswith("_page_analysis.json"):
                    continue          # page re-analysis caches, not artifacts
                parent = os.path.basename(os.path.dirname(src))
                if group in ("playback_d36", "alignment_d38", "alignment_d39", "tempo_d40", "tempo_d41", "tempo_d42", "piano_d44",
                             "slots_d46", "carry_d48"):
                    name = _rel(src).split("/", 1)[1].replace("/", "_")      # the path under output/
                if group in ("recognizer_v1", "recognizer_v2", "recognizer_v3", "recognizer_v4", "recognizer_v5", "recognizer_v6", "recognizer_v7", "recognizer_v8", "recognizer_v9", "detector"):
                    if name in ("log.csv", "results.csv", "best_pt_provenance.json", "args.json", "train.log", "train_resume1.log") or parent.startswith("eval_v3_pages2"):
                        name = f"{parent}_{name}"
                if group == "grace_order" and parent == "audit":
                    name = f"{parent}_{name}"
                if parent in ("iter0_test", "iter1_test", "symphony_versions", "eval_page_analysis_v2", "eval_page_analysis_v3",
                              "symphony_meter_versions", "symphony_final_versions", "eval_detector_v2", "eval_page_analysis_d6_seeded",
                              "eval_page_analysis_d6before"):
                    name = f"{parent}_{name}"          # same basenames as other runs of the group
                dst = os.path.join(out, name)
                if name.endswith(".json") and not _complete_json(src):
                    print(f"skipped (not yet complete JSON): {_rel(src)}")
                    continue
                shutil.copyfile(src, dst)
                copied.append((group, _rel(src), _rel(dst)))
    return copied


def _complete_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            json.load(f)
        return True
    except (ValueError, OSError):
        return False


def _rec(path):
    r = json.load(open(path))
    m = r["metrics"]
    return {"n": r["n"], "SER": m["SER"], "SeqER": m["SeqER"], "PA": m["PA"], "RA": m["RA"], "NLA": m["NLA"], "source": _rel(path)}


def _pages(path):
    r = json.load(open(path))
    s, p = r["staff_level"], r["part_level"]
    out = {"pages": r.get("pages"), "photo": r.get("photo"), "staff_recall": r["staff_recall"], "staff_precision": r["staff_precision"],
           "system_count_acc": r["system_count_acc"], "part_count_acc": r["part_count_acc"], "source": _rel(path)}
    if s:
        out.update({"staves": s["n_seqs"], "staff_SER": s["SER"], "staff_PA": s["PA"], "staff_RA": s["RA"], "staff_NLA": s["NLA"],
                    "part_SER": p["SER"]})
    return out


def _det(path):
    r = json.load(open(path))
    return {"pages": r["pages"], "photo": r["photo"], "precision": r["precision"], "recall": r["recall"], "tp": r["tp"], "fp": r["fp"],
            "fn": r["fn"], "source": _rel(path)}


def _epochs(csv_path):
    rows = []
    for row in csv.DictReader(open(csv_path)):
        row = {k.strip(): v.strip() for k, v in row.items()}
        rows.append(row)
    return rows


def _train_incident(run_dir):
    p = os.path.join(run_dir, "train.log")
    if not os.path.exists(p):
        return None
    out = {"crash": None, "last_iteration_logged_before_crash": None, "ms_per_it": {}, "resumed": None, "saved_best": [], "epochs_logged": []}
    args_p = os.path.join(run_dir, "args.json")
    if os.path.exists(args_p) and _complete_json(args_p):
        a = json.load(open(args_p, encoding="utf-8"))
        out["save_every"], out["epochs"], out["init"], out["resume"] = a.get("save_every"), a.get("epochs"), a.get("init"), a.get("resume")
    for name in ("train.log", "train_resume1.log"):
        q = os.path.join(run_dir, name)
        if not os.path.exists(q):
            continue
        for ln in open(q, encoding="utf-8", errors="replace"):
            m = re.match(r"\s*ep (\d+) \[(\d+)/(\d+)\].*?(\d+)ms/it", ln)
            if m:
                ep, it, tot, ms = (int(x) for x in m.groups())
                key = f"{name}:epoch {ep}"
                lo, hi = out["ms_per_it"].get(key, (ms, ms))
                out["ms_per_it"][key] = (min(lo, ms), max(hi, ms))
                if out["crash"] is None:
                    out["last_iteration_logged_before_crash"] = {"epoch": ep, "iteration": it, "of": tot, "log": name}
            if out["crash"] is None and ln.startswith("RuntimeError"):
                out["crash"] = {"error": ln.strip(), "log": name}
            m = re.search(r"resumed from (\S+) at epoch (\d+)", ln)
            if m:
                out["resumed"] = {"from": m.group(1), "epoch": int(m.group(2)), "log": name}
            m = re.search(r"saved best\.pt \(SER ([\d.]+)%\)", ln)
            if m:
                out["saved_best"].append({"val_SER_pct": float(m.group(1)), "log": name})
            m = re.search(r"EPOCH (\d+) .*val SER=([\d.]+)%", ln)
            if m:
                out["epochs_logged"].append({"epoch": int(m.group(1)), "val_SER_pct": float(m.group(2)), "log": name})
    return out


def build_summary():
    A = lambda *p: os.path.join(ROOT, *p)
    S = {"generated_by": "scripts/collect_metrics.py", "recognizer": {}, "detector": {}, "page_analysis": {}, "page_recognition": {},
         "addons": {}, "baseline": {}}
    for it in (0, 1):
        p = A("output", "baseline", f"iter{it}", f"results_iter{it}.json")
        if os.path.exists(p):
            r = json.load(open(p)); S["baseline"][f"heuristic_iter{it}"] = {"n": r["num_samples"], **{k: v / 100.0 for k, v in r["averages"].items()}}
    for v in ("v1", "v2", "v3"):
        d = {}
        for name in ("primus_test", "primus_test_beam_lm", "primus_test_aug06", "camera_test", "camera_test_norm", "synth_incipits", "synth_incipits_cont"):
            p = A("output", f"eval_{v}", f"{name}.json")
            if os.path.exists(p):
                d[name] = _rec(p)
        for name in ("synth_incipits", "synth_incipits_cont"):
            p = A("output", "eval_heldout", f"{v}_{name}.json")
            if os.path.exists(p):
                d[name + "_heldout"] = _rec(p)
        lp = A("runs", f"crnn_{v}", "log.csv")
        if os.path.exists(lp):
            d["validation_per_epoch"] = [{"epoch": int(r["epoch"]), "SER": float(r["val_SER"]), "PA": float(r["val_PA"]), "RA": float(r["val_RA"]),
                                          "NLA": float(r["val_NLA"])} for r in _epochs(lp)]
        S["recognizer"][v] = d
    for v in ("v4", "v5", "v6", "v7", "v8"):
        d = {}
        for name in ("primus_test", "primus_test_greedy", "primus_val", "camera_test", "synth_incipits", "synth_incipits_cont"):
            p = A("output", f"eval_{v}", f"{name}.json")
            if os.path.exists(p):
                try:
                    d[name] = _rec(p)
                except (ValueError, KeyError):
                    pass                              # caught mid-write, or not a recognizer report
        lp = A("runs", f"crnn_{v}", "log.csv")
        if os.path.exists(lp):
            d["validation_per_epoch"] = [{"epoch": int(r["epoch"]), "SER": float(r["val_SER"]), "PA": float(r["val_PA"]), "RA": float(r["val_RA"]),
                                          "NLA": float(r["val_NLA"])} for r in _epochs(lp)]
        if "primus_val" in d:
            d["validation_SER"] = {"SER": d["primus_val"]["SER"], "source": d["primus_val"]["source"],
                                   "note": "standalone evaluator on the validation split (greedy decode, the metric the trainer logs per epoch)"}
        elif d.get("validation_per_epoch"):
            d["validation_SER"] = {"SER": d["validation_per_epoch"][-1]["SER"], "source": _rel(lp), "note": "last epoch of the trainer's log"}
        for extra, p in (("verdict", A("output", f"eval_{v}", "verdict.json")), ("best_pt_provenance", A("runs", f"crnn_{v}", "best_pt_provenance.json"))):
            if os.path.exists(p) and _complete_json(p):
                r = json.load(open(p, encoding="utf-8"))
                d[extra] = ({"adopted": r.get("adopted"), "design_iteration": r.get("design_iteration"), "source": _rel(p)} if extra == "verdict"
                            else {**{k: r.get(k) for k in ("packaged_from", "epoch", "epochs", "has_ema", "why")}, "source": _rel(p)})
        if v == "v8" and d.get("validation_per_epoch"):
            rows_ = d["validation_per_epoch"]
            best_ = min(rows_, key=lambda r_: r_["SER"])
            d["run"] = {"epochs_validated": len(rows_), "val_SER_per_epoch": [r_["SER"] for r_ in rows_], "best_epoch_kept_by_the_trainer": best_["epoch"],
                        "best_pt_provenance_file": "none written - the trainer kept the better of its two validations itself; the D30 recovery was not needed",
                        "incident": _train_incident(A("runs", "crnn_v8")), "source": [_rel(lp), _rel(A("runs", "crnn_v8", "train.log")), _rel(A("runs", "crnn_v8", "train_resume1.log"))]}
        if d:
            S["recognizer"][v] = d
    for v, folder in (("v1_old_pipeline", "eval_v1"), ("v2_old_pipeline", "eval_v2"), ("v3", "eval_v3"), ("v3_final_pipeline", "eval_v3_pages2"),
                      ("v7_page_analysis_D33", "eval_d33"), ("v7_page_analysis_D34", "eval_d34"),
                      ("v8_final_reader_D35", "eval_v8")):
        d = {}
        for name in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
            p = A("output", folder, f"{name}.json")
            if os.path.exists(p):
                d[name] = _pages(p)
        if d:
            S["page_recognition"][v] = d
    for v in ("v1", "v2"):
        d = {}
        for name in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
            p = A("output", "eval_heldout", f"{v}_{name}.json")
            if os.path.exists(p):
                d[name] = _pages(p)
        if d:
            S["page_recognition"][f"{v}_current_pipeline_cm_unified"] = d
    for tag, folder in (("before_fixes", "eval_page_analysis"), ("final_pipeline", "eval_page_analysis_v2")):
        d = {}
        for name in ("synth_clean", "synth_photo", "corpus_clean", "corpus_photo"):
            p = A("output", folder, f"{name}.json")
            if os.path.exists(p):
                d[name] = _pages(p)
        S["page_analysis"][tag] = d
    det = {}
    for name in ("detector_synth", "detector_synth_photo04", "detector_synth_photo", "detector_corpus_photo"):
        p = A("output", "eval_heldout", f"{name}.json")
        if os.path.exists(p):
            det[name + "_heldout"] = _det(p)
    p = A("output", "eval_v3", "detector_corpus.json")
    if os.path.exists(p):
        det["detector_corpus_heldout"] = _det(p)
    rp = A("runs", "yolo_dyn_v1", "results.csv")
    if os.path.exists(rp):
        rows = _epochs(rp); last = rows[-1]
        det["v1_validation"] = {"epochs": len(rows), "mAP50": float(last["metrics/mAP50(B)"]), "mAP50_95": float(last["metrics/mAP50-95(B)"]),
                                "precision": float(last["metrics/precision(B)"]), "recall": float(last["metrics/recall(B)"])}
    rp = A("runs", "detect", "runs", "yolo_dyn_v2", "results.csv")
    if os.path.exists(rp):
        rows = _epochs(rp)
        det["v2_validation_cancelled"] = [{"epoch": int(r["epoch"]), "mAP50": float(r["metrics/mAP50(B)"]), "mAP50_95": float(r["metrics/mAP50-95(B)"])} for r in rows]
    S["detector"] = det
    for tag, folder in (("final_pipeline_v4", "eval_page_analysis_v4"),):
        d = {}
        for name in ("synth_clean", "synth_photo", "corpus_clean", "corpus_photo"):
            p = A("output", folder, f"{name}.json")
            if os.path.exists(p):
                d[name] = _pages(p)
        if d:
            S["page_analysis"][tag] = d
    S["music_ai"] = {}
    for name in ("symphony", "symphony_vs_previous_pipeline", "harmony_dev", "harmony_test", "music_ai"):
        p = A("output", "addons", f"{name}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            S["music_ai"][name] = {k: v for k, v in r.items() if k not in ("per_piece", "per_piece_harmonisation",
                                                                              "style_learning_runs")}
            S["music_ai"][name]["source"] = _rel(p)
    for name in ("tempo_ocr", "tempo_ocr_v2", "part_sheets", "grand_staff", "width_at_192px"):
        p = A("output", "addons", f"{name}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            S["addons"][name] = {k: v for k, v in r.items() if k != "rows"}
            S["addons"][name]["source"] = _rel(p)
    S["review_queue"] = {}
    for tag, name in (("D21", "review_queue_v2.json"), ("D31", "review_queue_v2_v7.json"), ("D35", "review_queue_v2_v8.json")):
        p = A("output", "addons", name)
        if not (os.path.exists(p) and _complete_json(p)):
            continue
        r = json.load(open(p, encoding="utf-8"))
        vd, m = r.get("verdict") or {}, r.get("model") or {}
        load = str(m.get("load", 0.1))
        t = (((r.get("test") or {}).get("methods") or {}).get(vd.get("candidate") or "") or {}).get(load) or {}
        S["review_queue"][tag] = {"candidate": vd.get("candidate"), "adopted": vd.get("adopted"), "load": m.get("load"),
                                  "test_audible_caught": t.get("audible_caught"), "test_audible": t.get("audible"),
                                  "test_audible_caught_frac": t.get("audible_caught_frac"), "test_flagged_frac": t.get("flagged_frac"),
                                  "test_inaudible_caught": t.get("inaudible_caught"), "test_audible_escaped_per_1000": t.get("audible_escaped_per_1000"),
                                  "v1_audible_caught": vd.get("v1_audible_caught"), "v1_inaudible_caught": vd.get("v1_inaudible_caught"),
                                  "shipped_threshold": m.get("threshold"), "C": m.get("C"), "fitted_on": m.get("fitted_on"), "created": m.get("created"),
                                  "design_iteration": m.get("design_iteration"), "calibrated_on": r.get("calibrated_on"), "applied_to": r.get("applied_to"),
                                  "source": _rel(p)}
    p = A("assets", "recognizer", "review_queue_v2.json")
    if os.path.exists(p) and _complete_json(p):
        m = json.load(open(p, encoding="utf-8"))
        S["review_queue"]["shipped_model"] = {k: m.get(k) for k in ("method", "C", "load", "threshold", "fitted_on", "created", "design_iteration")}
        S["review_queue"]["shipped_model"]["source"] = _rel(p)
    adopted = [v for v in ("v4", "v5", "v6", "v7", "v8") if ((S["recognizer"].get(v) or {}).get("verdict") or {}).get("adopted")]
    if adopted:
        fin = adopted[-1]
        e1p = A("output", "addons", "symphony_final_versions", f"{fin}.json")
        e1 = json.load(open(e1p, encoding="utf-8")) if os.path.exists(e1p) and _complete_json(e1p) else {}
        S["final_reader"] = {"version": fin, "verdict": S["recognizer"][fin]["verdict"]["source"],
                             "design_iteration": S["recognizer"][fin]["verdict"].get("design_iteration") or {"v4": "D23", "v5": "D25", "v6": "D26", "v7": "D30", "v8": "D35"}[fin],
                             "checkpoint": e1.get("ckpt") or f"runs/crnn_{fin}/best.pt",
                             "tie_rescoring": e1.get("tie_rescoring") or f"assets/recognizer/tie_rescoring_{fin}.json",
                             "review_queue_model": S["review_queue"].get("shipped_model"),
                             "note": "the --ckpt default of omr/inference/full.py, omr/eval/evaluate_pages.py, omr/app/demo.py and "
                                     "scripts/eval_symphony.py / eval_grand_staff.py / eval_part_sheets.py"}
        lp = A("output", f"pytest_full_2026-11-01_{fin}.log")
        if os.path.exists(lp):
            txt = open(lp, encoding="utf-8", errors="replace").read()
            m_, x_ = re.search(r"(\d+) passed", txt), re.search(r"PYTEST_EXIT=(\d+)", txt)
            S["final_reader"]["tests"] = {"passed": int(m_.group(1)) if m_ else None, "exit": int(x_.group(1)) if x_ else None, "source": _rel(lp)}
        # pytest_full_<date>[_<reader>].log sorts by date
        logs = sorted(glob.glob(A("output", "pytest_full_*.log")))
        if logs:
            txt = open(logs[-1], encoding="utf-8", errors="replace").read()
            m_, x_ = re.search(r"(\d+) passed", txt), re.search(r"PYTEST_EXIT=(\d+)", txt)
            vp = A("output", f"eval_{fin}", "verdict.json")
            S["final_reader"]["tests_latest"] = {"passed": int(m_.group(1)) if m_ else None, "exit": int(x_.group(1)) if x_ else None, "source": _rel(logs[-1]),
                                                 "ran_before_the_final_reader_was_adopted": (os.path.getmtime(logs[-1]) < os.path.getmtime(vp)) if os.path.exists(vp) else None}
    p = A("output", "error_analysis_v7", "summary.json")
    if os.path.exists(p) and _complete_json(p):
        r = json.load(open(p, encoding="utf-8"))
        S["error_analysis_v7"] = {"record": r.get("record"), "benchmarks": {}, "pooled_remaining_audible": r.get("pooled_remaining_audible"),
                                  "recommendations": [{k: x.get(k) for k in ("benchmark", "class", "count", "share_of_remaining_audible")} for x in r.get("recommendations") or []],
                                  "source": _rel(p)}
        for b, pb in (r.get("per_benchmark") or {}).items():
            top = (pb.get("ranked_classes") or [{}])[0]
            S["error_analysis_v7"]["benchmarks"][b] = {k: pb.get(k) for k in ("label", "staves", "tokens", "errors", "SER_pct", "audible_errors", "grace_order_only",
                                                                            "remaining_audible_errors", "staves_exact", "staves_audible")}
            S["error_analysis_v7"]["benchmarks"][b]["largest_class"] = {k: top.get(k) for k in ("class", "count", "share_of_all_errors")}
    S["error_analysis_v8"] = {}
    for b in ("s1_test", "p2_pages"):
        p = A("output", "error_analysis_v8", f"{b}.json")
        if os.path.exists(p) and _complete_json(p):
            r = json.load(open(p, encoding="utf-8"))
            t, sl, pe = r.get("totals") or {}, r.get("staff_level") or {}, (r.get("notes") or {}).get("pitch_errors") or {}
            S["error_analysis_v8"][b] = {"dump": r.get("dump"),
                                         "totals": {k: t.get(k) for k in ("staves", "tokens", "errors", "audible_errors", "SER", "SER_pct", "SER_final_barline_set_aside", "staves_exact", "staves_audible")},
                                         "staff_level": {k: sl.get(k) for k in ("staves", "exact", "wrong", "audible", "tie_only", "notation_only", "audible_staves_with_one_error")},
                                         "top8": (r.get("ranked_classes") or [])[:8], "substitutions": (r.get("notes") or {}).get("substitutions"),
                                         "pitch_errors": {k: pe.get(k) for k in ("n", "true_at_or_beyond_second_ledger_line", "true_at_or_beyond_second_ledger_line_third_off", "population", "wrong_share_of_population")},
                                         "source": _rel(p)}
    p = A("output", "eval_v8", "p2_overlap_free.json")
    if os.path.exists(p) and _complete_json(p):
        r = json.load(open(p, encoding="utf-8"))
        S["p2_overlap_free"] = {"overlapping_pieces": r.get("overlapping_pieces"), "overlapping_p2_pages": r.get("overlapping_p2_pages"),
                                "readers": {k: {kk: vv for kk, vv in (v or {}).items() if kk != "source"} for k, v in (r.get("readers") or {}).items()},
                                "note": "the pages counted under overlapping_only are those of overlapping_p2_pages among the evaluated pages (pages.by_page of the error analysis)",
                                "source": _rel(p)}
    S["real_score_pages"] = {}
    for tag, name in (("layout_before_D33", "rach2_before.json"), ("layout_after_D33", "rach2_after.json"), ("layout_after_D34", "rach2_after_d34.json")):
        p = A("output", "real_score_pages", name)
        if os.path.exists(p) and _complete_json(p):
            r = json.load(open(p, encoding="utf-8"))
            S["real_score_pages"][tag] = {k: r.get(k) for k in ("n_pages", "systems_exact", "staves_exact", "layout_exact", "spurious_staves", "missing_staves")}
            S["real_score_pages"][tag]["found_systems_per_page"] = {str(pg.get("page")): pg.get("found_systems") for pg in r.get("pages") or []}
            S["real_score_pages"][tag]["source"] = _rel(p)
    for tag, name in (("instruments_before_D34", "instruments_before.json"), ("instruments_after_D34", "instruments_after.json")):
        p = A("output", "real_score_pages", name)
        if os.path.exists(p) and _complete_json(p):
            r = json.load(open(p, encoding="utf-8"))
            by_source = {}
            for row in r.get("rows") or []:
                by_source[row.get("source")] = by_source.get(row.get("source"), 0) + 1
            S["real_score_pages"][tag] = {"page": r.get("page"), "correct": r.get("correct"), "of": r.get("truth_staves"), "braces": r.get("braces"),
                                          "rows_by_source": by_source, "wrong": [(row.get("truth"), row.get("found"), row.get("source")) for row in r.get("rows") or [] if not row.get("ok")],
                                          "source": _rel(p)}
    S["page_analysis_real_score"] = {}
    for tag, p in (("D33", A("output", "eval_d33", "verdict.json")), ("D34", A("output", "eval_d34", "verdict.json")),
                   ("D34_first_attempt_median_extents_withdrawn", A("output", "eval_d34", "verdict_first_attempt_median_extents.json"))):
        if os.path.exists(p) and _complete_json(p):
            r = json.load(open(p, encoding="utf-8"))
            S["page_analysis_real_score"][tag] = {"adopted": r.get("adopted"), "design_iteration": r.get("design_iteration"), "created": r.get("created"),
                                                  "clauses_ok": {k: (v or {}).get("ok") for k, v in (r.get("clauses") or {}).items()}, "source": _rel(p)}
    S["design_verdicts"] = {}
    for tag, p in (("D36", A("output", "eval_d36", "verdict.json")), ("D36b", A("output", "eval_d36b", "verdict.json")),
                   ("D38", A("output", "eval_d38", "verdict.json")), ("D39", A("output", "eval_d39", "verdict.json")),
                   ("D40", A("output", "eval_d40", "verdict.json")), ("D40b", A("output", "eval_d40b", "verdict.json")),
                   ("D41", A("output", "eval_d41", "verdict.json")), ("D41b", A("output", "eval_d41b", "verdict.json")),
                   ("D41c", A("output", "eval_d41c", "verdict.json")), ("D37", A("output", "eval_v9", "verdict.json")), ("D42", A("output", "eval_d42", "verdict.json")),
                   ("D42b", A("output", "eval_d42b", "verdict.json")), ("D43", A("output", "eval_d43", "verdict.json")), ("D44", A("output", "d44", "verdict.json")),
                   ("D45", A("output", "d45", "verdict.json")), ("D46", A("output", "d46", "verdict.json")),
                   ("D46b", A("output", "d46b", "verdict.json")), ("D48", A("output", "d48", "verdict.json")),
                   ("D49", A("output", "violin_eval", "d49_verdict.json")), ("D50", A("output", "violin_eval", "d50_verdict.json")),
                   ("D51", A("output", "violin_eval", "d51_verdict.json")), ("D52", A("output", "bar_check", "test", "verdict.json")),
                   ("D52b", A("output", "bar_check", "test52b", "verdict.json"))):
        if os.path.exists(p) and _complete_json(p):
            r = json.load(open(p, encoding="utf-8"))
            S["design_verdicts"][tag] = {"adopted": r.get("adopted"), "design_iteration": r.get("design_iteration"), "created": r.get("created"),
                                         "clauses_ok": {k: (v or {}).get("ok") for k, v in (r.get("clauses") or {}).items()},
                                         "post_run_note": r.get("post_run_note"), "source": _rel(p)}
    return S


def main():
    copied = copy_artifacts()
    summary = build_summary()
    os.makedirs(os.path.join(ROOT, "metrics"), exist_ok=True)
    json.dump(summary, open(os.path.join(ROOT, "metrics", "summary.json"), "w"), indent=1)
    with open(os.path.join(ROOT, "metrics", "artifacts", "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("# Artifact index\n\nCopies of the evaluation outputs behind `metrics/METRICS.md` (originals under the git-ignored `output/` and `runs/`).\n\n")
        f.write("| group | original | copy |\n|---|---|---|\n")
        for g, src, dst in copied:
            f.write(f"| {g} | `{src}` | `{dst}` |\n")
    print(f"copied {len(copied)} artifacts; wrote metrics/summary.json and metrics/artifacts/INDEX.md")


if __name__ == "__main__":
    main()
