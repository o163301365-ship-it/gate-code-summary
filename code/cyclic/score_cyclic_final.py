#!/usr/bin/env python3
"""Final three-metric scoring for the cyclic gate experiment.

The three scores are tissue gene-median Pearson, the training-only compartment
reference, and residual correlation. Slides are averaged with equal weight.
Seeds are averaged before the eight patients are summarized. This script does
not train and does not select checkpoints.

Running it without --score only checks the metric against the existing A0
predictions and inventories files already on disk. It does not score the new
predictions. --score writes scores only when all eight folds and three seeds
are present, so one finished fold cannot be reported alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from cyclic_common import (
    GATE_LEVELS,
    PARENT_MODELS,
    ROOT,
    audit_training_scripts,
    prediction_dir,
    require_inside_new_root,
    run_dir,
    verify_fold,
    write_json,
)
from eval_cyclic import (
    GENE_MAPS,
    HEIGHT,
    MASKS,
    N_GENES,
    PATIENTS,
    PREDICTIONS,
    PUBLISHED_PATIENT,
    SEEDS,
    WIDTH,
    _load_published_genes,
    _max_abs,
    _slide_arrays,
    cohort_from_seed_results,
    final_metrics,
    load_expression,
    load_fold,
    load_mask,
    training_compartment_means,
)

MODELS = ("hist_gp", "keep_gp", "halfmix", "gate_slide", "gate_block16", "gate_spatial")
TRAINED_MODELS = PARENT_MODELS + tuple(GATE_LEVELS.values())
GATE_KEYS = {
    "ct_proj.0.bias",
    "ct_proj.0.weight",
    "gate_head.bias",
    "gate_head.weight",
    "gp_gate_proj.0.bias",
    "gp_gate_proj.0.weight",
}
SCORE_FILES = (
    ROOT / "scores" / "per_patient.json",
    ROOT / "scores" / "cohort_primary.json",
    ROOT / "scores" / "cohort_pooled_sensitivity.json",
)


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _published_patient_median(patient: str) -> float:
    with PUBLISHED_PATIENT.open() as handle:
        for row in csv.DictReader(handle):
            if row["patient"] == patient:
                return float(row["median_a0_pearson"])
    raise RuntimeError(f"published patient table has no row {patient}")


def metrics_from_arrays(spec: dict, arrays: dict[str, np.ndarray]) -> dict:
    """Score one patient's test slides. The caller chooses the prediction source."""
    if list(arrays) != list(spec["test"]):
        raise RuntimeError("prediction slides differ from this fold's test slides")
    slides = []
    for slide_id in spec["test"]:
        array = np.asarray(arrays[slide_id])
        if array.shape != (N_GENES, HEIGHT, WIDTH):
            raise RuntimeError(f"{slide_id} prediction {array.shape}")
        slides.append(_slide_arrays(
            slide_id,
            array,
            load_expression(GENE_MAPS / f"{slide_id}.npy"),
            load_mask(MASKS / f"{slide_id}.npy"),
        ))
    means = training_compartment_means(spec["train"], spec["val"] + spec["test"])
    return final_metrics(slides, means)


def score_model(seed: int, fold: int, model: str) -> dict:
    if model not in MODELS:
        raise ValueError(model)
    spec = verify_fold(fold)
    source = prediction_dir(seed, fold, model)
    arrays = {slide_id: np.load(source / f"{slide_id}.npy") for slide_id in spec["test"]}
    scored = metrics_from_arrays(spec, arrays)
    scored.pop("gene_pearson_per_slide", None)
    return {
        "model": model,
        "seed": seed,
        "fold": fold,
        "test_patient": spec["test"][0].split("_", 1)[0],
        "primary": scored["primary"],
        "per_slide": scored["per_slide"],
        "pooled_sensitivity_not_primary": scored["pooled_sensitivity"],
        "used_for_checkpoint_selection": False,
    }


def missing_prediction_files() -> list[str]:
    missing = []
    for seed in SEEDS:
        for fold in range(1, 9):
            spec = verify_fold(fold)
            for model in MODELS:
                for slide_id in spec["test"]:
                    path = prediction_dir(seed, fold, model) / f"{slide_id}.npy"
                    if not path.is_file():
                        missing.append(str(path))
    return missing


def score_complete_experiment() -> dict:
    """Write cohort scores only when every fold, seed, and model is present."""
    missing = missing_prediction_files()
    if missing:
        raise RuntimeError(
            "refusing to score a partial experiment; "
            f"{len(missing)} prediction files are absent. "
            "One finished fold is not scored by itself."
        )
    metrics = ("tissue_gene_median", "compartment_reference", "residual_correlation")
    primary_values = {model: {metric: {} for metric in metrics} for model in MODELS}
    pooled_values = {model: {metric: {} for metric in metrics} for model in MODELS}
    per_fold = []
    for seed in SEEDS:
        for fold in range(1, 9):
            fold_record = {"seed": seed, "fold": fold, "models": {}}
            for model in MODELS:
                record = score_model(seed, fold, model)
                fold_record["models"][model] = record
                patient = record["test_patient"]
                for metric in metrics:
                    primary_values[model][metric].setdefault(patient, {})[seed] = record["primary"][metric]
                    pooled_values[model][metric].setdefault(patient, {})[seed] = record["pooled_sensitivity_not_primary"][metric]
            destination = ROOT / "scores" / "per_slide" / f"seed{seed}" / f"fold{fold:02d}.json"
            write_json(destination, fold_record)
            per_fold.append(str(destination))
    cohort = {}
    pooled = {}
    for model in MODELS:
        cohort[model] = {
            metric: cohort_from_seed_results(primary_values[model][metric])
            for metric in metrics
        }
        pooled[model] = {
            "note": "concatenated-slide sensitivity is not the primary result",
            "metrics": {
                metric: cohort_from_seed_results(pooled_values[model][metric])
                for metric in metrics
            },
        }
    write_json(ROOT / "scores" / "per_patient.json", {
        "aggregation": "equal-weight slides, then arithmetic mean of seeds 42, 43, 44",
        "models": {
            model: primary_values[model]
            for model in MODELS
        },
    })
    write_json(ROOT / "scores" / "cohort_primary.json", {
        "statistical_units": list(PATIENTS),
        "not_24_runs": True,
        "models": cohort,
    })
    write_json(ROOT / "scores" / "cohort_pooled_sensitivity.json", pooled)
    return {"wrote": per_fold, "scored": True}


def a0_function_test() -> dict:
    """Read archive A0 predictions and compare with the published gene table."""
    watched = [
        PREDICTIONS / "85_2_pred.npy",
        PREDICTIONS / "71_2_pred.npy",
        PREDICTIONS / "71_3_pred.npy",
        GENE_MAPS / "85_2.npy",
        GENE_MAPS / "71_2.npy",
        GENE_MAPS / "71_3.npy",
        MASKS / "85_2.npy",
        MASKS / "71_2.npy",
        MASKS / "71_3.npy",
        PUBLISHED_PATIENT,
    ]
    before = {str(path): _fingerprint(path) for path in watched}
    fold7 = load_fold(7)
    fold1 = load_fold(1)
    a0_85 = metrics_from_arrays(fold7, {
        "85_2": load_expression(PREDICTIONS / "85_2_pred.npy"),
    })
    a0_71 = metrics_from_arrays(fold1, {
        "71_2": load_expression(PREDICTIONS / "71_2_pred.npy"),
        "71_3": load_expression(PREDICTIONS / "71_3_pred.npy"),
    })
    published = _load_published_genes({"71", "85"})
    genes_85 = a0_85["gene_pearson_per_slide"][0]["gene_pearson"]
    genes_71 = [row["gene_pearson"] for row in a0_71["gene_pearson_per_slide"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_71 = {
            "tissue": np.nanmean(np.vstack([row["tissue"] for row in genes_71]), axis=0),
            "reference": np.nanmean(np.vstack([row["reference"] for row in genes_71]), axis=0),
            "residual": np.nanmean(np.vstack([row["residual"] for row in genes_71]), axis=0),
        }
    published_71 = published["71"]
    slide_mean_71 = float(np.mean([row["tissue_gene_median"]["score"] for row in a0_71["per_slide"]]))
    published_style_71 = float(np.nanmedian(mean_71["tissue"]))
    table_71 = _published_patient_median("71")
    table_85 = _published_patient_median("85")
    diffs = {
        "patient_85_one_slide": {
            "tissue": _max_abs(genes_85["tissue"], published["85"]["a0_pearson"]),
            "reference": _max_abs(genes_85["reference"], published["85"]["oracle_pearson"]),
            "residual": _max_abs(genes_85["residual"], published["85"]["a0_resid_pearson"]),
        },
        "patient_71_published_style_mean_then_gene": {
            "tissue": _max_abs(mean_71["tissue"], published_71["a0_pearson"]),
            "reference": _max_abs(mean_71["reference"], published_71["oracle_pearson"]),
            "residual": _max_abs(mean_71["residual"], published_71["a0_resid_pearson"]),
        },
    }
    for label, values in diffs.items():
        if any(value != 0.0 for value in values.values()):
            raise RuntimeError(f"A0 function test failed: {label} {values}")
    if a0_85["primary"]["tissue_gene_median"] != table_85:
        raise RuntimeError("patient 85 slide median does not match the published patient table")
    if published_style_71 != table_71:
        raise RuntimeError("patient 71 published-style median does not match the published patient table")
    if a0_71["primary"]["tissue_gene_median"] != slide_mean_71:
        raise RuntimeError("patient primary is not the equal-weight mean of slide medians")
    if a0_71["primary"]["tissue_gene_median"] == table_71:
        raise RuntimeError("new slide-median primary unexpectedly equals the published mean-then-median")
    if a0_71["pooled_sensitivity"]["tissue_gene_median"] == a0_71["primary"]["tissue_gene_median"]:
        raise RuntimeError("concatenated sensitivity is not separate from the primary")
    after = {str(path): _fingerprint(path) for path in watched}
    a0_85.pop("gene_pearson_per_slide", None)
    a0_71.pop("gene_pearson_per_slide", None)
    return {
        "source": "hcc-compartment-archive A0 seed 42, not the new cyclic predictions",
        "inputs_unchanged": before == after,
        "max_abs_diff_vs_published_gene_table": diffs,
        "patient_85_primary_equals_published_table": True,
        "patient_71_published_style_equals_table": True,
        "patient_71_new_primary_equals_mean_of_slide_medians": True,
        "patient_71_new_primary_differs_from_published_table": True,
        "pooled_sensitivity_differs_from_primary": True,
        "patient_85_primary": a0_85["primary"],
        "patient_71_a0_primary_mean_of_slide_medians": a0_71["primary"],
        "patient_71_published_style_median": published_style_71,
        "patient_71_pooled_sensitivity": a0_71["pooled_sensitivity"],
    }


def _prediction_inventory(seed: int, fold: int, model: str) -> dict:
    spec = verify_fold(fold)
    directory = prediction_dir(seed, fold, model)
    names = sorted(path.name for path in directory.iterdir())
    expected = sorted(f"{slide_id}.npy" for slide_id in spec["test"]) + ["MANIFEST.json"]
    if names != expected:
        raise RuntimeError(f"{model} prediction files {names}")
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    if manifest.get("scores_computed") is not False:
        raise RuntimeError(f"{model} manifest says scores were computed")
    if manifest.get("used_for_checkpoint_selection") is not False:
        raise RuntimeError(f"{model} manifest says predictions selected the checkpoint")
    arrays = {}
    for slide_id in spec["test"]:
        array = np.load(directory / f"{slide_id}.npy", mmap_mode="r")
        if array.shape != (N_GENES, HEIGHT, WIDTH) or array.dtype != np.float32:
            raise RuntimeError(f"{model} {slide_id} {array.shape} {array.dtype}")
        arrays[slide_id] = array
    extra = {"halfmix_max_abs_vs_parent_mean": None}
    if model == "halfmix":
        diffs = []
        for slide_id in spec["test"]:
            hist = np.load(prediction_dir(seed, fold, "hist_gp") / f"{slide_id}.npy")
            keep = np.load(prediction_dir(seed, fold, "keep_gp") / f"{slide_id}.npy")
            expected_mix = (0.5 * (hist.astype(np.float64) + keep.astype(np.float64))).astype(np.float32)
            diffs.append(float(np.max(np.abs(np.asarray(arrays[slide_id]).astype(np.float64) - expected_mix.astype(np.float64)))))
        extra["halfmix_max_abs_vs_parent_mean"] = max(diffs)
    return {
        "files": names,
        "shape": [N_GENES, HEIGHT, WIDTH],
        "dtype": "float32",
        "scores_computed": False,
        "used_for_checkpoint_selection": False,
        **extra,
    }


def _weight_inventory(seed: int, fold: int, model: str) -> dict:
    if model == "halfmix":
        path = run_dir(seed, fold, model) / "best_model.pth"
        return {"weights": None, "reason": "g=0.5 is not trained", "weight_file_exists": path.exists()}
    path = run_dir(seed, fold, model) / "best_model.pth"
    state = torch.load(path, map_location="cpu", weights_only=False)
    keys = set(state)
    if model in GATE_LEVELS.values():
        if keys != GATE_KEYS:
            raise RuntimeError(f"{model} weight keys {sorted(keys)}")
    elif keys & GATE_KEYS:
        raise RuntimeError(f"{model} parent checkpoint contains gate keys")
    elif len(keys) < 100:
        raise RuntimeError(f"{model} parent checkpoint has {len(keys)} tensors")
    checkpoint = json.loads((run_dir(seed, fold, model) / "best_checkpoint.json").read_text())
    if checkpoint.get("test_slides_used") is not False:
        raise RuntimeError(f"{model} checkpoint used test slides")
    record = {
        "n_tensors": len(keys),
        "bytes": path.stat().st_size,
        "test_slides_used": False,
        "epoch": checkpoint["epoch"],
    }
    if model in GATE_LEVELS.values():
        freeze = (run_dir(seed, fold, model) / "freeze_log.csv").read_text().strip().splitlines()
        if len(freeze) != 41 or any(not line.endswith(",5,423,ok") for line in freeze[1:]):
            raise RuntimeError(f"{model} freeze log is incomplete")
        if checkpoint.get("freeze_status") != "ok" or checkpoint.get("freeze_parent_tensors") != 423:
            raise RuntimeError(f"{model} checkpoint freeze record {checkpoint.get('freeze_status')}")
        record["gate_keys_only"] = True
        record["freeze_epochs"] = 40
        record["freeze_parent_tensors"] = 423
    return record


def inventory_fold(seed: int, fold: int) -> dict:
    spec = verify_fold(fold)
    models = {}
    for model in MODELS:
        models[model] = {
            "predictions": _prediction_inventory(seed, fold, model),
            "weights": _weight_inventory(seed, fold, model),
        }
    runs_root = ROOT / "runs"
    prediction_root = ROOT / "predictions"
    return {
        "seed": seed,
        "fold": fold,
        "test_slides": spec["test"],
        "validation_slides": spec["val"],
        "scores_not_computed": all(not path.exists() for path in SCORE_FILES),
        "other_seeds_or_folds_present": sorted(
            path.relative_to(runs_root).as_posix()
            for path in runs_root.glob("seed*/fold*")
            if path.name != f"fold{fold:02d}" or path.parent.name != f"seed{seed}"
        ),
        "prediction_trees": sorted(
            path.relative_to(prediction_root).as_posix()
            for path in prediction_root.glob("seed*/fold*/*")
            if path.is_dir()
        ),
        "models": models,
    }


def run_check(seed: int, fold: int) -> dict:
    audit_training_scripts()
    for path in SCORE_FILES:
        if path.exists():
            raise RuntimeError(f"score file already exists: {path}")
    watched_new = []
    spec = verify_fold(fold)
    for model in MODELS:
        for slide_id in spec["test"]:
            watched_new.append(prediction_dir(seed, fold, model) / f"{slide_id}.npy")
    for model in TRAINED_MODELS:
        watched_new.append(run_dir(seed, fold, model) / "best_model.pth")
    before = {str(path): _fingerprint(path) for path in watched_new}
    try:
        score_complete_experiment()
    except RuntimeError as exc:
        refused = "refusing to score a partial experiment" in str(exc)
        refusal = str(exc)
    else:
        refused = False
        refusal = ""
    if not refused:
        raise RuntimeError("partial experiment was scored")
    if any(path.exists() for path in SCORE_FILES):
        raise RuntimeError("score files were written during the check")
    report = {
        "cyclic_predictions_scored": False,
        "partial_experiment_refused": True,
        "partial_refusal": refusal,
        "a0_function_test": a0_function_test(),
        "inventory": inventory_fold(seed, fold),
        "new_files_unchanged": {str(path): _fingerprint(path) for path in watched_new} == before,
    }
    if not report["a0_function_test"]["inputs_unchanged"] or not report["new_files_unchanged"]:
        raise RuntimeError("function check changed an input or a new prediction")
    destination = require_inside_new_root(ROOT / "tests" / "final_score_check.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    report["wrote"] = str(destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score and args.check_only:
        raise SystemExit("choose either --check-only or --score")
    if args.score:
        result = score_complete_experiment()
    else:
        result = run_check(args.seed, args.fold)
        result = {
            "cyclic_predictions_scored": result["cyclic_predictions_scored"],
            "partial_experiment_refused": result["partial_experiment_refused"],
            "a0_inputs_unchanged": result["a0_function_test"]["inputs_unchanged"],
            "a0_gene_diffs": result["a0_function_test"]["max_abs_diff_vs_published_gene_table"],
            "new_files_unchanged": result["new_files_unchanged"],
            "inventory_models": sorted(result["inventory"]["models"]),
            "scores_not_computed": result["inventory"]["scores_not_computed"],
            "wrote": result["wrote"],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
