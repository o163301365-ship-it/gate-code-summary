"""Rebuild paired gate-minus-halfmix summaries from scores/per_patient.json.

Read-only. Does not recompute official predictions and does not overwrite
scores/per_patient.json, scores/cohort_primary.json, or
tests/paired_difference_audit.json. Exits non-zero when the rebuilt
patient deltas, linear quartiles, or seed-direction counts differ from
that audit.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "scores" / "per_patient.json"
AUDIT = ROOT / "tests" / "paired_difference_audit.json"
PATIENTS = ["71", "72", "73", "74", "83", "84", "85", "86"]
SEEDS = ["42", "43", "44"]
GATES = ["gate_slide", "gate_block16", "gate_spatial"]
METRICS = ["tissue_gene_median", "residual_correlation"]


def direction(seed_deltas):
    vals = [seed_deltas[s] for s in SEEDS]
    if all(v > 0 for v in vals):
        return "all_positive"
    if all(v < 0 for v in vals):
        return "all_negative"
    return "mixed"


def metric_block(models, gate, metric):
    patient_seed_mean = {}
    agreement = []
    per_seed_pos = {s: 0 for s in SEEDS}
    per_seed_neg = {s: 0 for s in SEEDS}
    per_seed_values = {s: [] for s in SEEDS}
    for patient in PATIENTS:
        seed_deltas = {}
        for seed in SEEDS:
            delta = (
                models[gate][metric][patient][seed]
                - models["halfmix"][metric][patient][seed]
            )
            seed_deltas[seed] = float(delta)
            per_seed_values[seed].append(float(delta))
            if delta > 0:
                per_seed_pos[seed] += 1
            elif delta < 0:
                per_seed_neg[seed] += 1
        seed_mean = float(np.mean([seed_deltas[s] for s in SEEDS]))
        patient_seed_mean[patient] = seed_mean
        label = direction(seed_deltas)
        agreement.append(
            {
                "patient": patient,
                "seed_deltas": seed_deltas,
                "seed_mean": seed_mean,
                "direction": label,
            }
        )
    values = np.array([patient_seed_mean[p] for p in PATIENTS], dtype=np.float64)
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    per_seed_median = {
        s: float(np.quantile(np.array(per_seed_values[s]), 0.5, method="linear"))
        for s in SEEDS
    }
    return {
        "n_patients": 8,
        "quantile_method": "linear",
        "patient_seed_mean_delta": patient_seed_mean,
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "n_patients_seed_mean_positive": int(np.sum(values > 0)),
        "n_patients_seed_mean_negative": int(np.sum(values < 0)),
        "per_seed_n_positive": per_seed_pos,
        "per_seed_n_negative": per_seed_neg,
        "per_seed_patient_median": per_seed_median,
        "direction_agreement": agreement,
        "n_patients_all_seeds_positive": sum(
            1 for row in agreement if row["direction"] == "all_positive"
        ),
        "n_patients_all_seeds_negative": sum(
            1 for row in agreement if row["direction"] == "all_negative"
        ),
        "n_patients_mixed_seeds": sum(
            1 for row in agreement if row["direction"] == "mixed"
        ),
    }


def build(models):
    comparisons = []
    for gate in GATES:
        comparisons.append(
            {
                "comparison": f"{gate} - halfmix",
                "metrics": {metric: metric_block(models, gate, metric) for metric in METRICS},
            }
        )
    return comparisons


def check(rebuilt, audit_comparisons):
    mismatches = []
    for got, exp in zip(rebuilt, audit_comparisons):
        if got["comparison"] != exp["comparison"]:
            mismatches.append(got["comparison"])
            continue
        for metric in METRICS:
            a = got["metrics"][metric]
            b = exp["metrics"][metric]
            for key in (
                "q1",
                "median",
                "q3",
                "n_patients_seed_mean_positive",
                "n_patients_seed_mean_negative",
                "n_patients_all_seeds_positive",
                "n_patients_all_seeds_negative",
                "n_patients_mixed_seeds",
            ):
                if isinstance(a[key], float):
                    if not np.isclose(a[key], b[key], rtol=0, atol=1e-12):
                        mismatches.append(f"{got['comparison']} {metric} {key}")
                elif a[key] != b[key]:
                    mismatches.append(f"{got['comparison']} {metric} {key}")
            for patient in PATIENTS:
                if not np.isclose(
                    a["patient_seed_mean_delta"][patient],
                    b["patient_seed_mean_delta"][patient],
                    rtol=0,
                    atol=1e-12,
                ):
                    mismatches.append(f"{got['comparison']} {metric} {patient}")
            for seed in SEEDS:
                if a["per_seed_n_positive"][seed] != b["per_seed_n_positive"][seed]:
                    mismatches.append(f"{got['comparison']} {metric} pos {seed}")
                if a["per_seed_n_negative"][seed] != b["per_seed_n_negative"][seed]:
                    mismatches.append(f"{got['comparison']} {metric} neg {seed}")
            for row_a, row_b in zip(a["direction_agreement"], b["direction_agreement"]):
                if row_a["patient"] != row_b["patient"] or row_a["direction"] != row_b["direction"]:
                    mismatches.append(f"{got['comparison']} {metric} direction {row_a['patient']}")
                for seed in SEEDS:
                    if not np.isclose(
                        row_a["seed_deltas"][seed],
                        row_b["seed_deltas"][seed],
                        rtol=0,
                        atol=1e-12,
                    ):
                        mismatches.append(
                            f"{got['comparison']} {metric} seed {row_a['patient']} {seed}"
                        )
    return mismatches


def main():
    scores = json.loads(SCORES.read_text())
    audit = json.loads(AUDIT.read_text())
    rebuilt = build(scores["models"])
    mismatches = check(rebuilt, audit["comparisons"])
    if mismatches:
        print("MISMATCH", len(mismatches))
        for item in mismatches[:20]:
            print(item)
        return 1
    print("matched paired_difference_audit.json")
    for comp in rebuilt:
        tissue = comp["metrics"]["tissue_gene_median"]
        meds = ", ".join(
            f"{seed}={tissue['per_seed_patient_median'][seed]:.6f}" for seed in SEEDS
        )
        print(comp["comparison"], "per-seed tissue medians", meds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
