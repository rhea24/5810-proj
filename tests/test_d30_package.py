"""Tests of scripts/d30_package_last.py, which packages a finished run's last.pt as best.pt."""
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "d30_package_last.py")


def _fake_ckpt(epoch, epochs=2, ema=True):
    w = {"a.weight": torch.zeros(3, 2)}
    return {"model": w, "ema": dict(w) if ema else None, "config": {"x": 1}, "sem_vocab": ["a"], "agn_vocab": None,
            "epoch": epoch, "metrics": {}, "args": {"epochs": epochs, "init": "runs/crnn_v5/best.pt", "resume": ""},
            "optimizer": {"state": {}}, "scheduler": {"last_epoch": 1}}


def _run(run_dir, *extra):
    return subprocess.run([sys.executable, SCRIPT, "--run", run_dir, *extra], capture_output=True, text=True, cwd=ROOT)


def test_refuses_an_unfinished_run(tmp_path):
    torch.save(_fake_ckpt(epoch=0), tmp_path / "last.pt")
    r = _run(str(tmp_path))
    assert r.returncode == 2 and "did not finish" in r.stderr
    assert not (tmp_path / "best.pt").exists()


def test_refuses_without_ema(tmp_path):
    torch.save(_fake_ckpt(epoch=1, ema=False), tmp_path / "last.pt")
    r = _run(str(tmp_path))
    assert r.returncode == 2 and "EMA" in r.stderr
    assert not (tmp_path / "best.pt").exists()


def test_packages_the_final_checkpoint(tmp_path):
    torch.save(_fake_ckpt(epoch=1), tmp_path / "last.pt")
    r = _run(str(tmp_path))
    assert r.returncode == 0, r.stderr
    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    assert set(best) == {"model", "ema", "config", "sem_vocab", "agn_vocab", "epoch", "metrics", "args"}
    assert best["epoch"] == 1 and "packaged_from_last_pt" in best["metrics"]
    assert torch.equal(best["ema"]["a.weight"], torch.zeros(3, 2))
    prov = json.load(open(tmp_path / "best_pt_provenance.json"))
    assert prov["epoch"] == 1 and prov["epochs"] == 2 and prov["keys_dropped"] == ["optimizer", "scheduler"]
    assert len(prov["last_pt_sha256"]) == 64 and prov["best_pt_bytes"] > 0
    assert _run(str(tmp_path)).returncode == 1
    assert _run(str(tmp_path), "--force").returncode == 0
