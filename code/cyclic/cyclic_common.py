#!/usr/bin/env python3
"""Shared paths and checks for the cyclic gate run.

Training scripts import this module. It does not train and it does not read
or write the old patient-pure results.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
HIST_GP = Path("/home/wujingxin/HiST-GP")
HIST_SRC = Path("/home/wujingxin/HiST-main/HiST-main/src")
GP_ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_liv")
CT_ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_liv_ct")
OLD_ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_patient_pure")
ARCHIVE = Path("/home/wujingxin/hcc-compartment-archive")

for entry in (HIST_SRC, HIST_GP, ROOT):
    text = str(entry)
    if text not in sys.path:
        sys.path.insert(0, text)

from eval_cyclic import (  # noqa: E402
    FOLDS,
    GENE_MAPS,
    HEIGHT,
    MASKS,
    N_GENES,
    PATIENTS,
    SEEDS,
    WIDTH,
    UndefinedSlideScore,
    load_expression,
    load_fold,
    load_mask,
    validation_checkpoint,
)

PROTOCOL_PATH = ROOT / "config" / "protocol.json"
GP_DIM = 1536
CT_DIM = 768
GRID_CELLS = HEIGHT * WIDTH
PARENT_MODELS = ("hist_gp", "keep_gp")
GATE_LEVELS = {
    "slide": "gate_slide",
    "block16": "gate_block16",
    "spatial": "gate_spatial",
}


def protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text())


def training_settings() -> dict:
    return protocol()["training_settings_inherited_not_reopened"]


def require_inside_new_root(path: Path) -> Path:
    resolved = path.resolve()
    root = ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside the new experiment: {resolved}")
    if OLD_ROOT.resolve() in resolved.parents or resolved == OLD_ROOT.resolve():
        raise RuntimeError(f"refusing to write into the old experiment: {resolved}")
    if ARCHIVE.resolve() in resolved.parents or resolved == ARCHIVE.resolve():
        raise RuntimeError(f"refusing to write into the archive: {resolved}")
    return resolved


def run_dir(seed: int, fold: int, name: str) -> Path:
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    if fold not in range(1, 9):
        raise ValueError("fold must be 1..8")
    path = ROOT / "runs" / f"seed{seed}" / f"fold{fold:02d}" / name
    return require_inside_new_root(path)


def prediction_dir(seed: int, fold: int, name: str) -> Path:
    path = ROOT / "predictions" / f"seed{seed}" / f"fold{fold:02d}" / name
    return require_inside_new_root(path)


def checkpoint_record(seed: int, fold: int, name: str) -> Path:
    path = ROOT / "scores" / "checkpoint" / f"seed{seed}" / f"fold{fold:02d}" / f"{name}.json"
    return require_inside_new_root(path)


def parent_checkpoint(seed: int, fold: int, model: str) -> Path:
    if model not in PARENT_MODELS:
        raise ValueError(model)
    path = run_dir(seed, fold, model) / "best_model.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing new parent checkpoint {path}. "
            "Old patient-pure weights are not a substitute."
        )
    if OLD_ROOT.resolve() in path.resolve().parents:
        raise RuntimeError(path)
    return path


def refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")


def patient_of(slide_id: str) -> str:
    patient = slide_id.split("_", 1)[0]
    if patient not in PATIENTS:
        raise ValueError(f"slide {slide_id} is outside the eight patients")
    return patient


def patients_in_order(slide_ids: list[str]) -> list[str]:
    found = []
    for slide_id in slide_ids:
        patient = patient_of(slide_id)
        if patient not in found:
            found.append(patient)
    return found


def verify_fold(fold: int) -> dict[str, list[str]]:
    """Return train, val, and test slide ids after checking the saved lists."""
    spec = load_fold(fold)
    declared = protocol()["split"]["folds"][fold - 1]
    if declared["fold"] != fold:
        raise RuntimeError(declared)
    roles = {
        "train": declared["train"],
        "val": [declared["validation"]],
        "test": [declared["test"]],
    }
    for role, patients in roles.items():
        got = patients_in_order(spec[role])
        if got != patients:
            raise RuntimeError(f"fold {fold} {role} patients {got} != {patients}")
    groups = [set(spec[role]) for role in ("train", "val", "test")]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise RuntimeError(f"fold {fold} has overlapping slides")
    pre_slides = [
        line.strip()
        for line in (GP_ROOT / "pre_slides.txt").read_text().splitlines()
        if line.strip()
    ]
    if sorted(set(pre_slides)) != sorted(set.union(*groups)):
        raise RuntimeError("fold slides are not exactly the 14 pretreatment slides")
    if len(pre_slides) != 14:
        raise RuntimeError(f"pre_slides.txt has {len(pre_slides)} slides")
    for role in ("train", "val", "test"):
        listed = (FOLDS / f"fold{fold:02d}_{role}.txt").read_text().split()
        if listed != spec[role]:
            raise RuntimeError(f"fold file order changed for {role}")
    return spec


def _as_rows(value, dim: int, slide_id: str) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
    elif torch.is_tensor(value):
        tensor = value.detach()
    else:
        raise TypeError(f"{slide_id} feature type {type(value)}")
    tensor = tensor.cpu().float()
    if tuple(tensor.shape) == (dim, HEIGHT, WIDTH):
        tensor = tensor.permute(1, 2, 0)
    elif tuple(tensor.shape) == (HEIGHT, WIDTH, dim):
        pass
    elif tensor.numel() == GRID_CELLS * dim:
        tensor = tensor.reshape(GRID_CELLS, dim)
        return tensor.contiguous()
    else:
        raise ValueError(f"{slide_id} feature shape {tuple(tensor.shape)} for dim {dim}")
    return tensor.reshape(GRID_CELLS, dim).contiguous()


def load_feature_rows(root: Path, slide_ids: list[str], dim: int) -> dict[str, torch.Tensor]:
    path = root / "features" / "features_by_sample.pkl"
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"{path} is {type(raw)}")
    missing = [slide_id for slide_id in slide_ids if slide_id not in raw]
    if missing:
        raise KeyError(f"missing features in {path}: {missing}")
    return {slide_id: _as_rows(raw[slide_id], dim, slide_id) for slide_id in slide_ids}


def gene_count() -> int:
    genes = json.loads((GP_ROOT / "gene_list.json").read_text())
    if len(genes) != N_GENES:
        raise RuntimeError(f"gene list length {len(genes)}")
    return len(genes)


def evaluate_validation(model, predict_slide, spec: dict, device: torch.device) -> dict:
    """Score the validation slides only. The returned primary is the save rule."""
    del device
    train_ids = list(spec["train"])
    val_ids = list(spec["val"])
    test_ids = list(spec["test"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise RuntimeError("split overlap at checkpoint evaluation")
    slides = []
    for slide_id in val_ids:
        if slide_id in test_ids or slide_id in train_ids:
            raise RuntimeError(slide_id)
        prediction = np.asarray(predict_slide(model, slide_id), dtype=np.float64)
        if prediction.shape != (N_GENES, HEIGHT, WIDTH):
            raise RuntimeError(f"{slide_id} prediction {prediction.shape}")
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"{slide_id} validation prediction is not finite")
        slides.append(
            {
                "slide_id": slide_id,
                "pred": prediction,
                "true": load_expression(GENE_MAPS / f"{slide_id}.npy"),
                "mask": load_mask(MASKS / f"{slide_id}.npy"),
            }
        )
    scored = validation_checkpoint(slides, role="validation")
    got = [row["slide_id"] for row in scored["per_slide"]]
    if got != val_ids:
        raise RuntimeError(f"checkpoint slides {got} != validation {val_ids}")
    if len(val_ids) > 1:
        expected = float(np.mean([row["score"] for row in scored["per_slide"]]))
        if scored["primary"] != expected:
            raise RuntimeError("validation slides were not averaged with equal weight")
    return scored


def save_state(path: Path, state: dict) -> None:
    require_inside_new_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({key: value.detach().cpu().clone() for key, value in state.items()}, temporary)
    os.replace(temporary, path)


def write_json(path: Path, payload: dict) -> None:
    require_inside_new_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def selection_loop(
    *,
    model,
    train_one_epoch,
    predict_slide,
    spec: dict,
    epochs: int,
    eval_every: int,
    out_dir: Path,
    state_to_save,
    load_saved,
    seed: int,
    fold: int,
    name: str,
) -> dict:
    """Train and keep the weights with the highest validation primary score.

    Test slides are not passed to predict_slide here. A later prediction writer
    must not change best_model.pth.
    """
    out_dir = require_inside_new_root(out_dir)
    refuse_existing(out_dir / "best_model.pth")
    out_dir.mkdir(parents=True, exist_ok=True)
    best = float("-inf")
    best_epoch = None
    rows = ["epoch,loss,val_primary,val_pooled_sensitivity,saved\n"]
    for epoch in range(1, epochs + 1):
        loss = float(train_one_epoch())
        primary = ""
        pooled = ""
        saved = 0
        if epoch % eval_every == 0 or epoch == epochs:
            try:
                scored = evaluate_validation(model, predict_slide, spec, torch.device("cpu"))
            except UndefinedSlideScore as exc:
                primary = "undefined"
                print(
                    f"{name} seed {seed} fold {fold} epoch {epoch}/{epochs} "
                    f"validation undefined and not saved: {exc}",
                    flush=True,
                )
                scored = None
            if scored is not None:
                primary_value = float(scored["primary"])
                pooled_value = float(scored["pooled_sensitivity"]["score"])
                primary = f"{primary_value:.10f}"
                pooled = f"{pooled_value:.10f}"
            if scored is not None and primary_value > best:
                best = primary_value
                best_epoch = epoch
                save_state(out_dir / "best_model.pth", state_to_save())
                saved = 1
                write_json(
                    out_dir / "best_checkpoint.json",
                    {
                        "epoch": epoch,
                        "val_primary": primary_value,
                        "val_per_slide": scored["per_slide"],
                        "val_pooled_sensitivity_not_used": pooled_value,
                        "seed": seed,
                        "fold": fold,
                        "name": name,
                        "test_slides_used": False,
                    },
                )
        rows.append(f"{epoch},{loss},{primary},{pooled},{saved}\n")
        print(
            f"{name} seed {seed} fold {fold} epoch {epoch}/{epochs} "
            f"loss {loss:.6f} val {primary or '-'}",
            flush=True,
        )
    if best_epoch is None:
        raise RuntimeError("no validation checkpoint was saved")
    load_saved(out_dir / "best_model.pth")
    (out_dir / "train_log.csv").write_text("".join(rows))
    record = json.loads((out_dir / "best_checkpoint.json").read_text())
    write_json(checkpoint_record(seed, fold, name), record)
    return record


def write_prediction_arrays(model, predict_slide, slide_ids: list[str], dest: Path, manifest: dict) -> None:
    """Write arrays after checkpoint selection. This function saves no weights."""
    dest = require_inside_new_root(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for slide_id in slide_ids:
        path = dest / f"{slide_id}.npy"
        refuse_existing(path)
        array = np.asarray(predict_slide(model, slide_id), dtype=np.float32)
        if array.shape != (N_GENES, HEIGHT, WIDTH):
            raise RuntimeError(f"{slide_id} prediction {array.shape}")
        np.save(path, array)
    manifest = dict(manifest)
    manifest["slides"] = list(slide_ids)
    manifest["scores_computed"] = False
    manifest["used_for_checkpoint_selection"] = False
    write_json(dest / "MANIFEST.json", manifest)


def audit_training_scripts() -> None:
    forbidden = (
        "eval_holdout_pearson",
        "init_checkpoint",
        "init-checkpoint",
        "readouts.json",
        "split_of(",
        "zenodo_patient_pure",
        "save-val-file",
        "best_results.json",
    )
    scripts = (
        ROOT / "run_cyclic_parents.py",
        ROOT / "run_cyclic_gates.py",
        ROOT / "score_cyclic_halfmix.py",
        ROOT / "score_cyclic_final.py",
    )
    for path in scripts:
        text = path.read_text()
        for token in forbidden:
            if token in text:
                raise RuntimeError(f"{path.name} contains forbidden token {token}")
    parent_text = (ROOT / "run_cyclic_parents.py").read_text()
    gate_text = (ROOT / "run_cyclic_gates.py").read_text()
    half_text = (ROOT / "score_cyclic_halfmix.py").read_text()
    common_text = (ROOT / "cyclic_common.py").read_text()
    if "selection_loop" not in parent_text or "selection_loop" not in gate_text:
        raise RuntimeError("parent and gate scripts must use selection_loop")
    if "validation_checkpoint(" not in common_text:
        raise RuntimeError("selection must call validation_checkpoint")
    if "validation_checkpoint" in half_text:
        raise RuntimeError("halfmix must not select a checkpoint")
    if "final_metrics" in parent_text or "final_metrics" in gate_text:
        raise RuntimeError("training scripts must not compute the final test metrics")
    final_text = (ROOT / "score_cyclic_final.py").read_text()
    if "final_metrics" not in final_text:
        raise RuntimeError("final scorer must call final_metrics")
    if "validation_checkpoint" in final_text:
        raise RuntimeError("final scorer must not select a checkpoint")
