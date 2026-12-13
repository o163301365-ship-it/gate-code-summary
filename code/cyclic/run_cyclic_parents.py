#!/usr/bin/env python3
"""Train one HiST-GP or KeepGP parent on one cyclic fold and seed.

Checkpoint selection calls eval_cyclic.validation_checkpoint. The test patient
is not loaded during that selection.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from cyclic_common import (
    CT_DIM,
    CT_ROOT,
    GENE_MAPS,
    GP_DIM,
    GP_ROOT,
    HEIGHT,
    N_GENES,
    PARENT_MODELS,
    WIDTH,
    audit_training_scripts,
    evaluate_validation,
    gene_count,
    load_feature_rows,
    prediction_dir,
    run_dir,
    selection_loop,
    training_settings,
    verify_fold,
    write_prediction_arrays,
)
from eval_cyclic import _fake_cohort_units
from hist_gp.gene_dataset import GeneDatasetNpy
from hist_gp.gene_dataset_fusion import GeneDatasetFusion
from hist_gp.model_gp_fusion import HiSTGPFusion
from PredictionModule.model import CMUNet
from util.seed import seed_torch


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("parent training requires CUDA")
    return torch.device("cuda")


def _loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def train_parent(fold: int, seed: int, model_name: str) -> None:
    if model_name not in PARENT_MODELS:
        raise ValueError(model_name)
    spec = verify_fold(fold)
    settings = training_settings()
    epochs = int(settings["parent_epochs"])
    eval_every = int(settings["eval_every"])
    batch_size = int(settings["batch_size"])
    gene_count()
    seed_torch(seed)
    device = _device()
    train_ids = list(spec["train"])
    val_ids = list(spec["val"])
    test_ids = list(spec["test"])
    if set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise RuntimeError("test slides entered the parent split")

    if model_name == "hist_gp":
        rows = load_feature_rows(GP_ROOT, train_ids + val_ids, GP_DIM)
        dataset = GeneDatasetNpy(train_ids, [rows[slide] for slide in train_ids], str(GENE_MAPS), N_GENES)
        model = CMUNet(img_ch=GP_DIM, output_ch=N_GENES, l=7, k=7).to(device)

        def predict_from(rows_for_call):
            @torch.no_grad()
            def predict(local_model, slide_id: str):
                local_model.eval()
                image = rows_for_call[slide_id].view(HEIGHT, WIDTH, GP_DIM).permute(2, 0, 1)
                output = local_model(image.unsqueeze(0).to(device))
                return output.squeeze(0).detach().cpu().numpy()

            return predict

        def train_one_epoch():
            model.train()
            total = 0.0
            seen = 0
            for image, target, _meta in loader:
                image = image.to(device)
                target = target.to(device)
                output = model(image)
                loss = criterion(output, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * image.size(0)
                seen += image.size(0)
            scheduler.step()
            return total / seen

    else:
        gp_rows = load_feature_rows(GP_ROOT, train_ids + val_ids, GP_DIM)
        ct_rows = load_feature_rows(CT_ROOT, train_ids + val_ids, CT_DIM)
        dataset = GeneDatasetFusion(
            train_ids,
            [ct_rows[slide] for slide in train_ids],
            [gp_rows[slide] for slide in train_ids],
            str(GENE_MAPS),
            N_GENES,
        )
        model = HiSTGPFusion(
            n_genes=N_GENES,
            fusion_mode="keep_gp",
            ct_proj_dim=256,
            cmu_depth=7,
            cmu_kernel=7,
        ).to(device)

        def predict_from(ct_for_call, gp_for_call):
            @torch.no_grad()
            def predict(local_model, slide_id: str):
                local_model.eval()
                ct = ct_for_call[slide_id].view(HEIGHT, WIDTH, CT_DIM).permute(2, 0, 1)
                gp = gp_for_call[slide_id].view(HEIGHT, WIDTH, GP_DIM).permute(2, 0, 1)
                output = local_model(ct.unsqueeze(0).to(device), gp.unsqueeze(0).to(device))
                return output.squeeze(0).detach().cpu().numpy()

            return predict

        def train_one_epoch():
            model.train()
            total = 0.0
            seen = 0
            for (ct, gp), target, _meta in loader:
                ct = ct.to(device)
                gp = gp.to(device)
                target = target.to(device)
                output = model(ct, gp)
                loss = criterion(output, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * ct.size(0)
                seen += ct.size(0)
            scheduler.step()
            return total / seen

    if list(dataset.img_ids) != train_ids:
        raise RuntimeError("training dataset does not match the fold train list")
    if set(dataset.img_ids) & set(test_ids):
        raise RuntimeError("test slide entered the training dataset")
    loader = _loader(dataset, batch_size, shuffle=True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    destination = run_dir(seed, fold, model_name)
    if model_name == "hist_gp":
        predict_val = predict_from(rows)
    else:
        predict_val = predict_from(ct_rows, gp_rows)

    def state_to_save():
        return model.state_dict()

    def load_saved(path):
        model.load_state_dict(torch.load(path, map_location=device))

    record = selection_loop(
        model=model,
        train_one_epoch=train_one_epoch,
        predict_slide=predict_val,
        spec=spec,
        epochs=epochs,
        eval_every=eval_every,
        out_dir=destination,
        state_to_save=state_to_save,
        load_saved=load_saved,
        seed=seed,
        fold=fold,
        name=model_name,
    )
    if model_name == "hist_gp":
        test_rows = load_feature_rows(GP_ROOT, test_ids, GP_DIM)
        predict_test = predict_from(test_rows)
    else:
        predict_test = predict_from(
            load_feature_rows(CT_ROOT, test_ids, CT_DIM),
            load_feature_rows(GP_ROOT, test_ids, GP_DIM),
        )
    write_prediction_arrays(
        model,
        predict_test,
        test_ids,
        prediction_dir(seed, fold, model_name),
        {
            "model": model_name,
            "seed": seed,
            "fold": fold,
            "checkpoint_epoch": record["epoch"],
            "checkpoint_val_primary": record["val_primary"],
        },
    )


def code_check(fold: int, seed: int) -> dict:
    audit_training_scripts()
    spec = verify_fold(fold)
    gene_count()
    slides = spec["train"] + spec["val"] + spec["test"]
    gp_rows = load_feature_rows(GP_ROOT, slides, GP_DIM)
    ct_rows = load_feature_rows(CT_ROOT, slides, CT_DIM)
    dataset = GeneDatasetNpy(
        spec["train"],
        [gp_rows[slide] for slide in spec["train"]],
        str(GENE_MAPS),
        N_GENES,
    )
    if set(dataset.img_ids) & set(spec["test"]) or set(dataset.img_ids) & set(spec["val"]):
        raise RuntimeError("held-out slide entered the checked training dataset")
    image, target, meta = dataset[0]
    fusion = GeneDatasetFusion(
        spec["train"][:1],
        [ct_rows[spec["train"][0]]],
        [gp_rows[spec["train"][0]]],
        str(GENE_MAPS),
        N_GENES,
    )
    (ct, gp), _target, _meta = fusion[0]
    return {
        "fold": fold,
        "seed": seed,
        "train": spec["train"],
        "validation": spec["val"],
        "test": spec["test"],
        "test_excluded_from_training_dataset": True,
        "gp_row_shape": list(gp_rows[slides[0]].shape),
        "ct_row_shape": list(ct_rows[slides[0]].shape),
        "hist_input_shape": list(image.shape),
        "target_shape": list(np.shape(target)),
        "keep_input_shapes": [list(ct.shape), list(gp.shape)],
        "first_train_slide": meta["img_id"],
        "cohort_units": _fake_cohort_units(),
        "training_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", choices=PARENT_MODELS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        import json

        print(json.dumps(code_check(args.fold, args.seed), indent=2))
        return
    if args.model is None:
        raise SystemExit("pass --model hist_gp or --model keep_gp")
    train_parent(args.fold, args.seed, args.model)


if __name__ == "__main__":
    main()
