#!/usr/bin/env python3
"""Train the 23 cyclic groups that are not fold 1, seed 42.

Each group trains HiST-GP, KeepGP, and the three gates, then writes g=0.5.
Completed outputs are left untouched. This script does not score predictions.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
PYTHON = "/home/wujingxin/miniconda3/envs/HiST/bin/python"
GPU = "7"
SKIP = {(42, 1)}
SEEDS = (42, 43, 44)
MODELS = ("hist_gp", "keep_gp", "gate_slide", "gate_block16", "gate_spatial", "halfmix")
STATUS_PATH = ROOT / "logs" / "remaining_status.json"
PROTECTED = [
    ROOT / "runs/seed42/fold01/hist_gp/best_model.pth",
    ROOT / "runs/seed42/fold01/keep_gp/best_model.pth",
    ROOT / "predictions/seed42/fold01/hist_gp/71_2.npy",
    ROOT / "predictions/seed42/fold01/hist_gp/71_3.npy",
    ROOT / "predictions/seed42/fold01/keep_gp/71_2.npy",
    ROOT / "predictions/seed42/fold01/keep_gp/71_3.npy",
    ROOT / "predictions/seed42/fold01/halfmix/71_2.npy",
    ROOT / "predictions/seed42/fold01/halfmix/71_3.npy",
    ROOT / "predictions/seed42/fold01/gate_slide/71_2.npy",
    ROOT / "predictions/seed42/fold01/gate_block16/71_2.npy",
    ROOT / "predictions/seed42/fold01/gate_spatial/71_2.npy",
]


def test_slides(fold: int) -> list[str]:
    path = ROOT / "config" / "folds" / f"fold{fold:02d}_test.txt"
    slides = path.read_text().split()
    if not slides:
        raise RuntimeError(f"fold {fold} has no test slides")
    return slides


def stage_files(seed: int, fold: int, model: str) -> list[Path]:
    slides = test_slides(fold)
    predictions = [ROOT / f"predictions/seed{seed}/fold{fold:02d}/{model}/{slide}.npy" for slide in slides]
    predictions.append(ROOT / f"predictions/seed{seed}/fold{fold:02d}/{model}/MANIFEST.json")
    if model == "halfmix":
        return predictions
    run = ROOT / f"runs/seed{seed}/fold{fold:02d}/{model}"
    files = [
        run / "best_model.pth",
        run / "best_checkpoint.json",
        run / "train_log.csv",
        *predictions,
    ]
    if model.startswith("gate_"):
        files.append(run / "freeze_log.csv")
    return files


def classify(files: list[Path]) -> str:
    present = [path.is_file() for path in files]
    if all(present):
        return "complete"
    if any(present):
        return "partial"
    return "absent"


def fingerprint(paths: list[Path]) -> dict[str, tuple[int, int]]:
    found = {}
    for path in paths:
        stat = path.stat()
        found[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return found


def write_status(payload: dict) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, STATUS_PATH)


def command_for(seed: int, fold: int, model: str) -> list[str]:
    if model in ("hist_gp", "keep_gp"):
        script = ROOT / "run_cyclic_parents.py"
        args = ["--fold", str(fold), "--seed", str(seed), "--model", model]
    elif model == "gate_slide":
        script = ROOT / "run_cyclic_gates.py"
        args = ["--fold", str(fold), "--seed", str(seed), "--level", "slide"]
    elif model == "gate_block16":
        script = ROOT / "run_cyclic_gates.py"
        args = ["--fold", str(fold), "--seed", str(seed), "--level", "block16"]
    elif model == "gate_spatial":
        script = ROOT / "run_cyclic_gates.py"
        args = ["--fold", str(fold), "--seed", str(seed), "--level", "spatial"]
    elif model == "halfmix":
        script = ROOT / "score_cyclic_halfmix.py"
        args = ["--fold", str(fold), "--seed", str(seed)]
    else:
        raise ValueError(model)
    command = [PYTHON, "-u", str(script), *args]
    if any("score_cyclic_final" in part for part in command):
        raise RuntimeError("remaining-group runner must not score")
    return command


def run_stage(seed: int, fold: int, model: str) -> None:
    log_path = ROOT / "logs" / f"remaining_seed{seed}_fold{fold:02d}_{model}.log"
    command = command_for(seed, fold, model)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env["PYTHONUNBUFFERED"] = "1"
    print(f"START seed {seed} fold {fold} {model}", flush=True)
    with log_path.open("w") as handle:
        handle.write(" ".join(command) + "\n")
        handle.flush()
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"seed {seed} fold {fold} {model} exited {completed.returncode}; see {log_path}")
    state = classify(stage_files(seed, fold, model))
    if state != "complete":
        raise RuntimeError(f"seed {seed} fold {fold} {model} finished without all expected files ({state})")
    print(f"END seed {seed} fold {fold} {model}", flush=True)


def groups() -> list[tuple[int, int]]:
    planned = [(seed, fold) for seed in SEEDS for fold in range(1, 9) if (seed, fold) not in SKIP]
    if len(planned) != 23 or (42, 1) in planned:
        raise RuntimeError(f"expected 23 new groups, got {planned}")
    return planned


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    protected = fingerprint(PROTECTED)
    status = {
        "gpu": GPU,
        "scoring": False,
        "skip": ["seed42 fold01"],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "current": None,
        "completed": [],
        "skipped_existing": [],
        "protected_unchanged": True,
    }
    write_status(status)
    for seed, fold in groups():
        for model in MODELS:
            files = stage_files(seed, fold, model)
            state = classify(files)
            label = f"seed{seed} fold{fold:02d} {model}"
            if state == "partial":
                raise RuntimeError(f"{label} is partial; refusing to overwrite {[str(p) for p in files if p.is_file()]}")
            if state == "complete":
                print(f"SKIP {label}", flush=True)
                status["skipped_existing"].append(label)
                write_status(status)
                continue
            status["current"] = label
            write_status(status)
            run_stage(seed, fold, model)
            if fingerprint(PROTECTED) != protected:
                raise RuntimeError("fold 1 seed 42 files changed during a later run")
            status["completed"].append(label)
            status["current"] = None
            status["protected_unchanged"] = True
            write_status(status)
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    status["current"] = None
    write_status(status)
    print("REMAINING GROUPS COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOPPED {exc}", file=sys.stderr, flush=True)
        raise
