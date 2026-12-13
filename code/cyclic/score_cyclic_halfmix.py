#!/usr/bin/env python3
"""Average the two new parent prediction arrays on each test slide.

No training and no checkpoint selection.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from cyclic_common import (
    N_GENES,
    HEIGHT,
    WIDTH,
    audit_training_scripts,
    prediction_dir,
    refuse_existing,
    require_inside_new_root,
    verify_fold,
    write_json,
)


def average_fold(fold: int, seed: int) -> None:
    spec = verify_fold(fold)
    hist_dir = prediction_dir(seed, fold, "hist_gp")
    keep_dir = prediction_dir(seed, fold, "keep_gp")
    dest = prediction_dir(seed, fold, "halfmix")
    require_inside_new_root(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for slide_id in spec["test"]:
        hist = np.load(hist_dir / f"{slide_id}.npy")
        keep = np.load(keep_dir / f"{slide_id}.npy")
        if hist.shape != (N_GENES, HEIGHT, WIDTH) or keep.shape != hist.shape:
            raise RuntimeError(f"{slide_id} parent predictions {hist.shape} {keep.shape}")
        out = dest / f"{slide_id}.npy"
        refuse_existing(out)
        mixed = (0.5 * (hist.astype(np.float64) + keep.astype(np.float64))).astype(np.float32)
        np.save(out, mixed)
        written.append(slide_id)
    write_json(
        dest / "MANIFEST.json",
        {
            "formula": "0.5 * hist_gp + 0.5 * keep_gp",
            "slides": written,
            "seed": seed,
            "fold": fold,
            "trained": False,
            "checkpoint_selected": False,
            "scores_computed": False,
            "used_for_checkpoint_selection": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        audit_training_scripts()
        spec = verify_fold(args.fold)
        hist_dir = prediction_dir(args.seed, args.fold, "hist_gp")
        keep_dir = prediction_dir(args.seed, args.fold, "keep_gp")
        print(json.dumps(
            {
                "fold": args.fold,
                "seed": args.seed,
                "test": spec["test"],
                "formula": "0.5 * hist_gp + 0.5 * keep_gp",
                "hist_predictions_present": (hist_dir / f"{spec['test'][0]}.npy").is_file(),
                "keep_predictions_present": (keep_dir / f"{spec['test'][0]}.npy").is_file(),
                "training_started": False,
            },
            indent=2,
        ))
        return
    average_fold(args.fold, args.seed)


if __name__ == "__main__":
    main()
