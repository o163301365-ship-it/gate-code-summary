#!/usr/bin/env python3
"""Read trained gate checkpoints and record the fusion weight g.

This does not train, does not change predictions, and does not write score files.
The mix is g * KeepGP + (1 - g) * HiST-GP. g = 0.5 is the fixed average.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cyclic_common import (
    CT_DIM,
    CT_ROOT,
    GP_DIM,
    GP_ROOT,
    HEIGHT,
    WIDTH,
    load_feature_rows,
)
from eval_cyclic import MASKS, load_mask

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
PATIENTS = ["71", "72", "73", "74", "83", "84", "85", "86"]
SEEDS = (42, 43, 44)
LEVELS = ("slide", "block16", "spatial")
NAMES = {"slide": "gate_slide", "block16": "gate_block16", "spatial": "gate_spatial"}
CLOSE = 0.05


class GateOnly(nn.Module):
    """The gate branch only. Parents are not loaded."""

    def __init__(self, level: str):
        super().__init__()
        self.level = level
        self.ct_proj = nn.Sequential(
            nn.Conv2d(CT_DIM, 256, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.gp_gate_proj = nn.Sequential(
            nn.Conv2d(GP_DIM, 256, kernel_size=1, bias=True),
            nn.GELU(),
        )
        if level in ("spatial", "block16"):
            self.gate_head = nn.Conv2d(512, 1, kernel_size=1)
        else:
            self.gate_head = nn.Linear(512, 1)

    def forward(self, ct: torch.Tensor, gp: torch.Tensor) -> torch.Tensor:
        ct_p = self.ct_proj(ct)
        gp_g = self.gp_gate_proj(gp)
        if self.level == "slide":
            pooled = torch.cat([ct_p, gp_g], dim=1).mean(dim=(2, 3))
            logits = self.gate_head(pooled).view(-1, 1, 1, 1)
        else:
            logits = self.gate_head(torch.cat([ct_p, gp_g], dim=1))
            if self.level == "block16":
                height, width = logits.shape[-2:]
                logits = F.avg_pool2d(logits, kernel_size=16, stride=16)
                logits = F.interpolate(logits, size=(height, width), mode="nearest")
        return torch.sigmoid(logits)


def test_slides(fold: int) -> list[str]:
    return (ROOT / "config" / "folds" / f"fold{fold:02d}_test.txt").read_text().split()


def summarize(g: np.ndarray, tissue: np.ndarray) -> dict:
    flat = g.reshape(-1)
    picked = flat[tissue.reshape(-1)]
    blocks = g.reshape(5, 16, 4, 16).mean(axis=(1, 3))
    return {
        "g_scalar_if_uniform": float(flat[0]) if np.unique(np.round(flat, 8)).size == 1 else None,
        "tissue_mean": float(picked.mean()),
        "tissue_median": float(np.median(picked)),
        "tissue_std": float(picked.std()),
        "tissue_mean_abs_from_half": float(np.mean(np.abs(picked - 0.5))),
        "tissue_fraction_within_0.05_of_half": float(np.mean(np.abs(picked - 0.5) <= CLOSE)),
        "tissue_min": float(picked.min()),
        "tissue_max": float(picked.max()),
        "n_tissue_cells": int(picked.size),
        "all_cell_std": float(flat.std()),
        "n_unique_block_values": int(np.unique(np.round(blocks, 8)).size),
    }


def main() -> None:
    slides = [slide for fold in range(1, 9) for slide in test_slides(fold)]
    ct_rows = load_feature_rows(CT_ROOT, slides, CT_DIM)
    gp_rows = load_feature_rows(GP_ROOT, slides, GP_DIM)
    masks = {slide: load_mask(MASKS / f"{slide}.npy") != 0 for slide in slides}
    records = []
    maps = {}
    for seed in SEEDS:
        for fold in range(1, 9):
            fold_slides = test_slides(fold)
            patient = fold_slides[0].split("_", 1)[0]
            for level in LEVELS:
                path = ROOT / f"runs/seed{seed}/fold{fold:02d}/{NAMES[level]}/best_model.pth"
                state = torch.load(path, map_location="cpu", weights_only=False)
                model = GateOnly(level)
                model.load_state_dict(state)
                model.eval()
                for slide in fold_slides:
                    ct = ct_rows[slide].view(HEIGHT, WIDTH, CT_DIM).permute(2, 0, 1).unsqueeze(0)
                    gp = gp_rows[slide].view(HEIGHT, WIDTH, GP_DIM).permute(2, 0, 1).unsqueeze(0)
                    with torch.no_grad():
                        g = model(ct, gp).detach().numpy().astype(np.float64)
                    if g.shape == (1, 1, 1, 1):
                        g = np.full((HEIGHT, WIDTH), float(g.reshape(-1)[0]))
                    elif g.shape == (1, 1, HEIGHT, WIDTH):
                        g = g[0, 0]
                    else:
                        raise RuntimeError(f"{level} {slide} gate shape {g.shape}")
                    row = summarize(g, masks[slide])
                    row.update({"seed": seed, "fold": fold, "patient": patient, "slide": slide, "level": level})
                    records.append(row)
                    if seed == 42 and fold == 1 and slide == fold_slides[0]:
                        maps[level] = g
    out = {
        "formula": "g * KeepGP + (1 - g) * HiST-GP",
        "g_half_is_fixed_average": True,
        "parents_loaded": False,
        "training_started": False,
        "scores_overwritten": False,
        "close_to_half_threshold": CLOSE,
        "slides_are_the_test_slides_of_each_patient": True,
        "records": records,
    }
    dest = ROOT / "tests" / "gate_weight_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    figure_dir = ROOT / "manuscript" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(figure_dir / "example_seed42_patient71_gates.npz", **maps)
    print("records", len(records), "wrote", dest)


if __name__ == "__main__":
    main()
