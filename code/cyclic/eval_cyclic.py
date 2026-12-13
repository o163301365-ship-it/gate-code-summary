#!/usr/bin/env python3
"""Evaluation for the cyclic gate experiment.

This file is independent of train_eval.eval_holdout_pearson. It does not
train a model and it does not write outside zenodo_cyclic_gate.
"""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import numpy as np

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
GENE_MAPS = Path("/home/wujingxin/HiST-GP/output/zenodo_liv/gene_maps")
MASKS = Path("/home/wujingxin/HiST-GP/output/zenodo_liv/compartment")
PREDICTIONS = Path("/home/wujingxin/hcc-compartment-archive/predictions/A0/seed42")
PUBLISHED_GENE = Path("/home/wujingxin/hcc-compartment-archive/tables/per_patient_gene.csv")
PUBLISHED_PATIENT = Path("/home/wujingxin/hcc-compartment-archive/tables/patient_summary.csv")
FOLDS = ROOT / "config" / "folds"

N_GENES = 2000
HEIGHT = 80
WIDTH = 64
COMPARTMENTS = (1, 2, 3)
MIN_COMPARTMENT_CELLS = 8
PATIENTS = ("71", "72", "73", "74", "83", "84", "85", "86")
SEEDS = (42, 43, 44)


def _gene_grid(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr)
    if out.shape == (HEIGHT, WIDTH, N_GENES):
        out = np.transpose(out, (2, 0, 1))
    if out.shape != (N_GENES, HEIGHT, WIDTH):
        raise ValueError(f"{name} shape {out.shape}")
    return out.astype(np.float64, copy=False)


def load_expression(path: Path) -> np.ndarray:
    return _gene_grid(np.load(path), str(path))


def load_mask(path: Path) -> np.ndarray:
    mask = np.load(path)
    if mask.shape != (HEIGHT, WIDTH):
        raise ValueError(f"{path} shape {mask.shape}")
    return mask


def read_slide_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_fold(fold: int) -> dict[str, list[str]]:
    key = f"fold{fold:02d}"
    return {
        role: read_slide_list(FOLDS / f"{key}_{role}.txt")
        for role in ("train", "val", "test")
    }


def tissue_index(mask: np.ndarray) -> np.ndarray:
    if mask.shape != (HEIGHT, WIDTH):
        raise ValueError(f"mask shape {mask.shape}")
    return np.flatnonzero(np.asarray(mask) != 0)


def per_gene_pearson(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pearson of each gene. left and right are (genes, cells)."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError(f"correlation inputs {left.shape} {right.shape}")
    if left.shape[1] == 0:
        return np.full(left.shape[0], np.nan)
    left_c = left - left.mean(axis=1, keepdims=True)
    right_c = right - right.mean(axis=1, keepdims=True)
    denom = np.sqrt((left_c * left_c).mean(axis=1) * (right_c * right_c).mean(axis=1))
    out = np.full(left.shape[0], np.nan)
    ok = np.isfinite(denom) & (denom > 1e-12)
    out[ok] = (left_c[ok] * right_c[ok]).mean(axis=1) / denom[ok]
    return out


def _slide_arrays(slide_id: str, prediction: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict:
    pred = _gene_grid(prediction, slide_id)
    true = _gene_grid(truth, slide_id)
    if mask.shape != (HEIGHT, WIDTH):
        raise ValueError(f"{slide_id} mask {mask.shape}")
    return {"slide_id": slide_id, "pred": pred, "true": true, "mask": mask}


def whole_tissue_gene_pearson(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> np.ndarray:
    index = tissue_index(mask)
    if index.size == 0:
        raise ValueError("slide has no cells with mask != 0")
    flat = mask.reshape(-1)
    return per_gene_pearson(pred.reshape(N_GENES, -1)[:, index], true.reshape(N_GENES, -1)[:, index]), flat[index]


class UndefinedSlideScore(ValueError):
    """Validation predictions are finite, but every gene Pearson is undefined."""


def slide_checkpoint_score(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict:
    values, labels = whole_tissue_gene_pearson(pred, true, mask)
    finite = np.isfinite(values)
    if not finite.any():
        raise UndefinedSlideScore("no finite gene Pearson on this validation slide")
    return {
        "score": float(np.mean(values[finite])),
        "n_genes": int(finite.sum()),
        "n_cells": int(labels.size),
        "gene_pearson": values,
    }


def validation_checkpoint(slides: list[dict], role: str) -> dict:
    """Equal-weight mean of per-slide tissue Pearson.

    role must be 'validation'. Test slides are rejected so this function
    cannot be used to choose a checkpoint from the test patient.
    """
    if role != "validation":
        raise ValueError("checkpoint selection accepts only the validation patient")
    if not slides:
        raise ValueError("validation patient has no slides")
    per_slide = []
    for slide in slides:
        try:
            score = slide_checkpoint_score(slide["pred"], slide["true"], slide["mask"])
        except UndefinedSlideScore as exc:
            raise UndefinedSlideScore(f"{slide['slide_id']}: {exc}") from exc
        per_slide.append(
            {
                "slide_id": slide["slide_id"],
                "score": score["score"],
                "n_genes": score["n_genes"],
                "n_cells": score["n_cells"],
            }
        )
    primary = float(np.mean([row["score"] for row in per_slide]))
    return {
        "primary": primary,
        "per_slide": per_slide,
        "pooled_sensitivity": pooled_checkpoint(slides),
        "n_slides": len(per_slide),
    }


def pooled_checkpoint(slides: list[dict]) -> dict:
    preds, trues, labels = [], [], []
    for slide in slides:
        index = tissue_index(slide["mask"])
        preds.append(slide["pred"].reshape(N_GENES, -1)[:, index])
        trues.append(slide["true"].reshape(N_GENES, -1)[:, index])
        labels.append(slide["mask"].reshape(-1)[index])
    values = per_gene_pearson(np.concatenate(preds, axis=1), np.concatenate(trues, axis=1))
    finite = np.isfinite(values)
    return {
        "score": float(np.mean(values[finite])),
        "n_genes": int(finite.sum()),
        "n_cells": int(sum(x.size for x in labels)),
    }


def _cell_means(slide_ids: list[str]) -> dict[int, np.ndarray]:
    if len(slide_ids) != len(set(slide_ids)):
        raise ValueError("duplicate slide")
    bags = {code: [] for code in COMPARTMENTS}
    for slide_id in slide_ids:
        mask = load_mask(MASKS / f"{slide_id}.npy")
        truth = load_expression(GENE_MAPS / f"{slide_id}.npy")
        flat_mask = mask.reshape(-1)
        flat_true = truth.reshape(N_GENES, -1)
        for code in COMPARTMENTS:
            picked = np.flatnonzero(flat_mask == code)
            if picked.size >= MIN_COMPARTMENT_CELLS:
                bags[code].append(flat_true[:, picked])
    means = {}
    for code, parts in bags.items():
        if parts:
            means[code] = np.concatenate(parts, axis=1).mean(axis=1)
    if not means:
        raise ValueError("slides produced no compartment mean")
    return means


def training_compartment_means(train_slides: list[str], forbidden_slides: list[str]) -> dict[int, np.ndarray]:
    """Cell-weighted means of true expression on the training slides only."""
    if not forbidden_slides:
        raise ValueError("held-out slides must be named; an empty list does not protect the test patient")
    overlap = sorted(set(train_slides) & set(forbidden_slides))
    if overlap:
        raise ValueError(f"training reference received held-out slides: {overlap}")
    return _cell_means(train_slides)


def _reference_gene_pearson(pred_unused: np.ndarray, true: np.ndarray, mask: np.ndarray, means: dict[int, np.ndarray]) -> np.ndarray:
    del pred_unused
    reference = np.full_like(true, np.nan)
    for code, mu in means.items():
        reference[:, mask == code] = mu[:, None]
    index = tissue_index(mask)
    left = reference.reshape(N_GENES, -1)[:, index]
    right = true.reshape(N_GENES, -1)[:, index]
    keep = np.isfinite(left).all(axis=0)
    if int(keep.sum()) < MIN_COMPARTMENT_CELLS:
        return np.full(N_GENES, np.nan)
    return per_gene_pearson(left[:, keep], right[:, keep])


def _residual_gene_pearson(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> np.ndarray:
    index = tissue_index(mask)
    labels = mask.reshape(-1)[index]
    pred_flat = pred.reshape(N_GENES, -1)[:, index]
    true_flat = true.reshape(N_GENES, -1)[:, index]
    pred_resid = np.full_like(pred_flat, np.nan)
    true_resid = np.full_like(true_flat, np.nan)
    for code in COMPARTMENTS:
        hit = labels == code
        if int(hit.sum()) < MIN_COMPARTMENT_CELLS:
            continue
        pred_resid[:, hit] = pred_flat[:, hit] - pred_flat[:, hit].mean(axis=1, keepdims=True)
        true_resid[:, hit] = true_flat[:, hit] - true_flat[:, hit].mean(axis=1, keepdims=True)
    keep = np.isfinite(pred_resid).all(axis=0) & np.isfinite(true_resid).all(axis=0)
    if int(keep.sum()) < MIN_COMPARTMENT_CELLS:
        return np.full(N_GENES, np.nan)
    return per_gene_pearson(pred_resid[:, keep], true_resid[:, keep])


def _gene_median(values: np.ndarray) -> dict:
    finite = np.isfinite(values)
    if not finite.any():
        return {"score": float("nan"), "n_genes": 0}
    return {"score": float(np.median(values[finite])), "n_genes": int(finite.sum())}


def slide_final_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, means: dict[int, np.ndarray]) -> dict:
    tissue = whole_tissue_gene_pearson(pred, true, mask)[0]
    reference = _reference_gene_pearson(pred, true, mask, means)
    residual = _residual_gene_pearson(pred, true, mask)
    return {
        "tissue_gene_median": _gene_median(tissue),
        "compartment_reference": _gene_median(reference),
        "residual_correlation": _gene_median(residual),
        "gene_pearson": {
            "tissue": tissue,
            "reference": reference,
            "residual": residual,
        },
    }


def _average_slide_scores(per_slide: list[dict], key: str) -> float:
    return float(np.mean([row[key]["score"] for row in per_slide]))


def _pooled_final(slides: list[dict], means: dict[int, np.ndarray]) -> dict:
    pred_parts, true_parts, label_parts = [], [], []
    for slide in slides:
        index = tissue_index(slide["mask"])
        pred_parts.append(slide["pred"].reshape(N_GENES, -1)[:, index])
        true_parts.append(slide["true"].reshape(N_GENES, -1)[:, index])
        label_parts.append(slide["mask"].reshape(-1)[index])
    pred = np.concatenate(pred_parts, axis=1)
    true = np.concatenate(true_parts, axis=1)
    labels = np.concatenate(label_parts)
    tissue = per_gene_pearson(pred, true)
    reference = np.full_like(pred, np.nan)
    for code, mu in means.items():
        hit = labels == code
        if hit.any():
            reference[:, hit] = mu[:, None]
    keep = np.isfinite(reference).all(axis=0)
    reference_values = (
        per_gene_pearson(reference[:, keep], true[:, keep])
        if int(keep.sum()) >= MIN_COMPARTMENT_CELLS
        else np.full(N_GENES, np.nan)
    )
    pred_resid = np.full_like(pred, np.nan)
    true_resid = np.full_like(true, np.nan)
    for code in COMPARTMENTS:
        hit = labels == code
        if int(hit.sum()) < MIN_COMPARTMENT_CELLS:
            continue
        pred_resid[:, hit] = pred[:, hit] - pred[:, hit].mean(axis=1, keepdims=True)
        true_resid[:, hit] = true[:, hit] - true[:, hit].mean(axis=1, keepdims=True)
    resid_keep = np.isfinite(pred_resid).all(axis=0) & np.isfinite(true_resid).all(axis=0)
    residual_values = (
        per_gene_pearson(pred_resid[:, resid_keep], true_resid[:, resid_keep])
        if int(resid_keep.sum()) >= MIN_COMPARTMENT_CELLS
        else np.full(N_GENES, np.nan)
    )
    return {
        "tissue_gene_median": _gene_median(tissue)["score"],
        "compartment_reference": _gene_median(reference_values)["score"],
        "residual_correlation": _gene_median(residual_values)["score"],
        "n_cells": int(labels.size),
    }


def final_metrics(slides: list[dict], means: dict[int, np.ndarray]) -> dict:
    if not slides:
        raise ValueError("test patient has no slides")
    per_slide = []
    for slide in slides:
        scored = slide_final_metrics(slide["pred"], slide["true"], slide["mask"], means)
        per_slide.append(
            {
                "slide_id": slide["slide_id"],
                "tissue_gene_median": scored["tissue_gene_median"],
                "compartment_reference": scored["compartment_reference"],
                "residual_correlation": scored["residual_correlation"],
                "gene_pearson": scored["gene_pearson"],
            }
        )
    return {
        "primary": {
            "tissue_gene_median": _average_slide_scores(per_slide, "tissue_gene_median"),
            "compartment_reference": _average_slide_scores(per_slide, "compartment_reference"),
            "residual_correlation": _average_slide_scores(per_slide, "residual_correlation"),
        },
        "per_slide": [
            {key: value for key, value in row.items() if key != "gene_pearson"}
            for row in per_slide
        ],
        "pooled_sensitivity": _pooled_final(slides, means),
        "gene_pearson_per_slide": per_slide,
    }


def summarize_seeds(values: dict[int, float], method: str) -> float:
    """Aggregate seeds 42, 43, and 44 for one patient."""
    if tuple(sorted(values)) != SEEDS:
        raise ValueError(f"expected seeds {SEEDS}, got {tuple(sorted(values))}")
    ordered = np.array([values[seed] for seed in SEEDS], dtype=float)
    if method == "mean":
        return float(np.mean(ordered))
    if method == "median":
        return float(np.median(ordered))
    raise ValueError("seed summary method must be 'mean' or 'median'")


def cohort_from_seed_results(by_patient: dict[str, dict[int, float]]) -> dict:
    """Mean of three seeds per patient, then quartiles across eight patients.

    A flat collection of 24 run results is rejected because the keys must be
    the eight patient ids.
    """
    if set(by_patient) != set(PATIENTS) or len(by_patient) != 8:
        raise ValueError("cohort summary requires exactly the eight patients, not 24 runs")
    primary = {}
    sensitivity = {}
    per_seed = {seed: {} for seed in SEEDS}
    for patient in PATIENTS:
        seeds = by_patient[patient]
        primary[patient] = summarize_seeds(seeds, "mean")
        sensitivity[patient] = summarize_seeds(seeds, "median")
        for seed in SEEDS:
            per_seed[seed][patient] = float(seeds[seed])
    return {
        "n_statistical_units": 8,
        "primary_mean_then_quartile": cohort_median_iqr(primary),
        "sensitivity_median_then_quartile": cohort_median_iqr(sensitivity),
        "per_seed_quartile": {str(seed): cohort_median_iqr(per_seed[seed]) for seed in SEEDS},
    }


def _fake_cohort_units() -> int:
    by_patient = {
        patient: {42: float(index), 43: float(index) + 1.0, 44: float(index) + 5.0}
        for index, patient in enumerate(PATIENTS)
    }
    try:
        cohort_from_seed_results({f"run{i}": {42: 0.0, 43: 0.0, 44: 0.0} for i in range(24)})
    except ValueError:
        rejected_24 = True
    else:
        rejected_24 = False
    if not rejected_24:
        raise RuntimeError("24 runs were accepted as a cohort")
    summary = cohort_from_seed_results(by_patient)
    if summary["n_statistical_units"] != 8:
        raise RuntimeError(summary["n_statistical_units"])
    if summary["primary_mean_then_quartile"]["patients"]["71"] != 2.0:
        raise RuntimeError(summary["primary_mean_then_quartile"]["patients"]["71"])
    if summary["sensitivity_median_then_quartile"]["patients"]["71"] != 1.0:
        raise RuntimeError(summary["sensitivity_median_then_quartile"]["patients"]["71"])
    return 8


def cohort_median_iqr(patient_values: dict[str, float]) -> dict:
    if tuple(patient_values) != PATIENTS and set(patient_values) != set(PATIENTS):
        raise ValueError("cohort summary requires the eight patients")
    ordered = np.array([patient_values[patient] for patient in PATIENTS], dtype=float)
    q1, median, q3 = np.quantile(ordered, [0.25, 0.5, 0.75], method="linear")
    return {
        "n_patients": 8,
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "patients": {patient: float(patient_values[patient]) for patient in PATIENTS},
    }


def _published_float(text: str) -> float:
    text = text.strip()
    if text == "":
        return float("nan")
    return float(text)


def _load_published_genes(patients: set[str]) -> dict[str, dict[str, np.ndarray]]:
    columns = ("a0_pearson", "a0_resid_pearson", "oracle_pearson")
    found = {patient: [] for patient in patients}
    with PUBLISHED_GENE.open() as handle:
        for row in csv.DictReader(handle):
            patient = row["patient"]
            if patient in found:
                found[patient].append(row)
    out = {}
    for patient, rows in found.items():
        rows.sort(key=lambda row: int(row["gene_index"]))
        if len(rows) != N_GENES:
            raise RuntimeError(f"{patient} published rows {len(rows)}")
        out[patient] = {
            name: np.array([_published_float(row[name]) for row in rows])
            for name in columns
        }
    return out


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    both = np.isfinite(left) & np.isfinite(right)
    if not np.array_equal(np.isfinite(left), np.isfinite(right)):
        return float("inf")
    if not both.any():
        return 0.0
    return float(np.max(np.abs(left[both] - right[both])))


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_self_check() -> dict:
    watched = [
        PREDICTIONS / "85_2_pred.npy",
        PREDICTIONS / "71_2_pred.npy",
        PREDICTIONS / "71_3_pred.npy",
        GENE_MAPS / "85_2.npy",
        MASKS / "85_2.npy",
        PUBLISHED_GENE,
        PUBLISHED_PATIENT,
        Path("/home/wujingxin/hcc-compartment-archive/cyclic_split.csv"),
        Path("/home/wujingxin/HiST-GP/train_eval.py"),
        Path("/home/wujingxin/HiST-GP/gene_level_p0.py"),
        Path("/home/wujingxin/HiST-GP/output/zenodo_patient_pure/protocol.json"),
    ]
    before = {str(path): _fingerprint(path) for path in watched}

    study_slides = [slide for patient_slides in (
        read_slide_list(FOLDS / f"fold{fold:02d}_test.txt") for fold in range(1, 9)
    ) for slide in patient_slides]
    mask_same = {}
    for slide_id in study_slides:
        mask = load_mask(MASKS / f"{slide_id}.npy")
        nonzero = int(np.count_nonzero(mask))
        coded = int(np.isin(mask, COMPARTMENTS).sum())
        mask_same[slide_id] = {"nonzero": nonzero, "codes_123": coded, "same": nonzero == coded}

    def load_slide(slide_id: str) -> dict:
        return _slide_arrays(
            slide_id,
            load_expression(PREDICTIONS / f"{slide_id}_pred.npy"),
            load_expression(GENE_MAPS / f"{slide_id}.npy"),
            load_mask(MASKS / f"{slide_id}.npy"),
        )

    one_slide = load_slide("83_2")
    two_slides = [load_slide("72_2"), load_slide("72_3")]
    try:
        validation_checkpoint([one_slide], role="test")
        rejected_test_role = False
    except ValueError:
        rejected_test_role = True
    one_checkpoint = validation_checkpoint([one_slide], role="validation")
    two_checkpoint = validation_checkpoint(two_slides, role="validation")

    fold1 = load_fold(1)
    fold7 = load_fold(7)
    forbidden_1 = fold1["val"] + fold1["test"]
    means_71 = training_compartment_means(fold1["train"], forbidden_1)
    try:
        training_compartment_means(fold1["train"] + fold1["test"], forbidden_1)
        rejected_test_in_reference = False
    except ValueError:
        rejected_test_in_reference = True
    contaminated = _cell_means(fold1["train"] + fold1["test"])
    reference_shift = {
        str(code): float(np.max(np.abs(means_71[code] - contaminated[code])))
        for code in means_71
    }

    test_85 = final_metrics([load_slide("85_2")], training_compartment_means(fold7["train"], fold7["val"] + fold7["test"]))
    test_71 = final_metrics([load_slide("71_2"), load_slide("71_3")], means_71)
    published = _load_published_genes({"71", "85"})
    published_85 = published["85"]
    published_71 = published["71"]
    genes_85 = test_85["gene_pearson_per_slide"][0]["gene_pearson"]
    genes_71 = [row["gene_pearson"] for row in test_71["gene_pearson_per_slide"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_71_tissue = np.nanmean(np.vstack([row["tissue"] for row in genes_71]), axis=0)
        mean_71_reference = np.nanmean(np.vstack([row["reference"] for row in genes_71]), axis=0)
        mean_71_residual = np.nanmean(np.vstack([row["residual"] for row in genes_71]), axis=0)

    from scipy.stats import pearsonr

    index = tissue_index(one_slide["mask"])
    scipy_r = float(pearsonr(
        one_slide["pred"].reshape(N_GENES, -1)[0, index],
        one_slide["true"].reshape(N_GENES, -1)[0, index],
    )[0])
    own_r = float(per_gene_pearson(
        one_slide["pred"].reshape(N_GENES, -1)[0:1, index],
        one_slide["true"].reshape(N_GENES, -1)[0:1, index],
    )[0])

    seed_example = {42: 0.1, 43: 0.2, 44: 0.9}
    try:
        summarize_seeds(seed_example, method="")
        empty_method_rejected = False
    except ValueError:
        empty_method_rejected = True

    after = {str(path): _fingerprint(path) for path in watched}
    report = {
        "inputs_unchanged": before == after,
        "mask_nonzero_equals_codes_123_on_14_slides": all(row["same"] for row in mask_same.values()),
        "checkpoint": {
            "single_slide": {
                "slide": one_checkpoint["per_slide"][0]["slide_id"],
                "primary_equals_slide": one_checkpoint["primary"] == one_checkpoint["per_slide"][0]["score"],
                "primary": one_checkpoint["primary"],
                "pooled": one_checkpoint["pooled_sensitivity"]["score"],
            },
            "two_slides": {
                "slides": [row["slide_id"] for row in two_checkpoint["per_slide"]],
                "per_slide": [row["score"] for row in two_checkpoint["per_slide"]],
                "primary": two_checkpoint["primary"],
                "primary_equals_equal_weight_mean": two_checkpoint["primary"] == float(np.mean(
                    [row["score"] for row in two_checkpoint["per_slide"]]
                )),
                "pooled": two_checkpoint["pooled_sensitivity"]["score"],
                "pooled_differs_from_primary": two_checkpoint["pooled_sensitivity"]["score"] != two_checkpoint["primary"],
            },
            "test_role_rejected": rejected_test_role,
            "scipy_gene0_abs_diff": abs(scipy_r - own_r),
        },
        "final_metrics": {
            "patient_85_one_slide": {
                "primary": test_85["primary"],
                "pooled_sensitivity": test_85["pooled_sensitivity"],
                "primary_equals_slide": test_85["primary"]["tissue_gene_median"] == test_85["per_slide"][0]["tissue_gene_median"]["score"],
                "max_abs_diff_vs_published": {
                    "tissue": _max_abs(genes_85["tissue"], published_85["a0_pearson"]),
                    "reference": _max_abs(genes_85["reference"], published_85["oracle_pearson"]),
                    "residual": _max_abs(genes_85["residual"], published_85["a0_resid_pearson"]),
                },
            },
            "patient_71_two_slides": {
                "per_slide": test_71["per_slide"],
                "primary": test_71["primary"],
                "pooled_sensitivity": test_71["pooled_sensitivity"],
                "primary_tissue_equals_mean_of_slide_medians": test_71["primary"]["tissue_gene_median"] == float(np.mean(
                    [row["tissue_gene_median"]["score"] for row in test_71["per_slide"]]
                )),
                "published_style_median_of_mean_gene_pearson": float(np.nanmedian(mean_71_tissue)),
                "max_abs_diff_published_style_vs_table": {
                    "tissue": _max_abs(mean_71_tissue, published_71["a0_pearson"]),
                    "reference": _max_abs(mean_71_reference, published_71["oracle_pearson"]),
                    "residual": _max_abs(mean_71_residual, published_71["a0_resid_pearson"]),
                },
            },
            "reference_rejects_test_slides": rejected_test_in_reference,
            "reference_max_abs_change_if_test_cells_were_included": reference_shift,
        },
        "seed_summary": {
            "primary": "mean",
            "sensitivity": "median",
            "empty_method_rejected": empty_method_rejected,
            "example_values": seed_example,
            "mean": summarize_seeds(seed_example, method="mean"),
            "median": summarize_seeds(seed_example, method="median"),
            "cohort_units": _fake_cohort_units(),
        },
    }
    # Drop the bulky gene vectors before saving.
    for block in (test_85, test_71):
        block.pop("gene_pearson_per_slide", None)
    destination = ROOT / "tests" / "eval_function_check.json"
    if destination.resolve().parent.parent != ROOT.resolve():
        raise RuntimeError(f"refusing to write outside the new experiment: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    report["wrote"] = str(destination)
    return report


if __name__ == "__main__":
    result = run_self_check()
    print(json.dumps({
        "inputs_unchanged": result["inputs_unchanged"],
        "mask_same": result["mask_nonzero_equals_codes_123_on_14_slides"],
        "checkpoint_single_equals": result["checkpoint"]["single_slide"]["primary_equals_slide"],
        "checkpoint_two_equals_mean": result["checkpoint"]["two_slides"]["primary_equals_equal_weight_mean"],
        "pooled_differs": result["checkpoint"]["two_slides"]["pooled_differs_from_primary"],
        "test_role_rejected": result["checkpoint"]["test_role_rejected"],
        "scipy_diff": result["checkpoint"]["scipy_gene0_abs_diff"],
        "patient85_diff": result["final_metrics"]["patient_85_one_slide"]["max_abs_diff_vs_published"],
        "patient71_diff": result["final_metrics"]["patient_71_two_slides"]["max_abs_diff_published_style_vs_table"],
        "reference_guard": result["final_metrics"]["reference_rejects_test_slides"],
        "wrote": result["wrote"],
    }, indent=2))
