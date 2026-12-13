#!/usr/bin/env python3
"""Train one frozen-parent gate on one cyclic fold and seed.

Parents are loaded only from this fold's new checkpoints. Their parameters
are frozen. The validation function is the same one used for the parents.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import torch
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from cyclic_common import (
    CT_DIM,
    CT_ROOT,
    GATE_LEVELS,
    GENE_MAPS,
    GP_DIM,
    GP_ROOT,
    HEIGHT,
    N_GENES,
    WIDTH,
    audit_training_scripts,
    checkpoint_record,
    gene_count,
    load_feature_rows,
    parent_checkpoint,
    prediction_dir,
    run_dir,
    selection_loop,
    training_settings,
    verify_fold,
    write_json,
    write_prediction_arrays,
)
from hist_gp.gene_dataset_fusion import GeneDatasetFusion
from hist_gp.model_frozen_gate import FrozenParentGate
from util.seed import seed_torch


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("gate training requires CUDA")
    return torch.device("cuda")


def snapshot_parameters(*models):
    """CPU copies of every parameter in the parent modules."""
    return [
        {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
        }
        for model in models
    ]


def assert_frozen(models, snapshots, optimizer, gate_parameters) -> int:
    """Stop training if any parent tensor changes or receives a gradient."""
    checked = 0
    for model, snapshot in zip(models, snapshots):
        current = dict(model.named_parameters())
        if current.keys() != snapshot.keys():
            raise RuntimeError("frozen parameter names changed")
        for name, param in current.items():
            if not torch.equal(param.detach().cpu(), snapshot[name]):
                raise RuntimeError(f"Frozen parameter changed: {name}")
            if param.grad is not None:
                raise RuntimeError(f"Frozen parameter received gradient: {name}")
            checked += 1
    expected_ids = {id(param) for param in gate_parameters}
    optimizer_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }
    if optimizer_ids != expected_ids:
        raise RuntimeError("Optimizer contains unexpected parameters")
    if not expected_ids:
        raise RuntimeError("gate parameter list is empty")
    return checked


def _assert_only_gate_trainable(model: FrozenParentGate) -> None:
    gate_ids = {id(param) for param in model.gate_parameters()}
    for name, param in model.named_parameters():
        if param.requires_grad and id(param) not in gate_ids:
            raise RuntimeError(f"non-gate parameter is trainable: {name}")
        if (name.startswith("decoder_gp") or name.startswith("keep.")) and param.requires_grad:
            raise RuntimeError(f"parent parameter is trainable: {name}")
    if not gate_ids:
        raise RuntimeError("gate has no trainable parameters")


def train_gate(fold: int, seed: int, level: str) -> None:
    if level not in GATE_LEVELS:
        raise ValueError(level)
    spec = verify_fold(fold)
    settings = training_settings()
    epochs = int(settings["gate_epochs"])
    eval_every = int(settings["eval_every"])
    batch_size = int(settings["batch_size"])
    gene_count()
    hist_path = parent_checkpoint(seed, fold, "hist_gp")
    keep_path = parent_checkpoint(seed, fold, "keep_gp")
    seed_torch(seed)
    device = _device()
    train_ids = list(spec["train"])
    val_ids = list(spec["val"])
    test_ids = list(spec["test"])
    gp_rows = load_feature_rows(GP_ROOT, train_ids + val_ids, GP_DIM)
    ct_rows = load_feature_rows(CT_ROOT, train_ids + val_ids, CT_DIM)
    dataset = GeneDatasetFusion(
        train_ids,
        [ct_rows[slide] for slide in train_ids],
        [gp_rows[slide] for slide in train_ids],
        str(GENE_MAPS),
        N_GENES,
    )
    if list(dataset.img_ids) != train_ids or set(dataset.img_ids) & set(test_ids):
        raise RuntimeError("gate training dataset is not the current fold's training slides")
    model = FrozenParentGate(
        n_genes=N_GENES,
        gp_ckpt=str(hist_path),
        keep_ckpt=str(keep_path),
        gate_level=level,
        pair="keep_gp",
    ).to(device)
    _assert_only_gate_trainable(model)
    model.decoder_gp.eval()
    model.keep.eval()
    for param in model.decoder_gp.parameters():
        param.requires_grad_(False)
    for param in model.keep.parameters():
        param.requires_grad_(False)
    frozen_snapshots = snapshot_parameters(model.decoder_gp, model.keep)
    n_parent = sum(len(snapshot) for snapshot in frozen_snapshots)
    gate_parameter_list = list(model.gate_parameters())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gate_parameter_list, lr=1e-3, weight_decay=1e-4)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    freeze_rows = ["epoch,optimizer_steps,parent_tensors,status\n"]
    epoch_index = {"n": 0}

    def train_one_epoch():
        epoch_index["n"] += 1
        model.train()
        total = 0.0
        seen = 0
        steps = 0
        for (ct, gp), target, _meta in loader:
            ct = ct.to(device)
            gp = gp.to(device)
            target = target.to(device)
            output = model(ct, gp)
            loss = criterion(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            assert_frozen(
                [model.decoder_gp, model.keep],
                frozen_snapshots,
                optimizer,
                gate_parameter_list,
            )
            steps += 1
            total += float(loss.detach()) * ct.size(0)
            seen += ct.size(0)
        scheduler.step()
        freeze_rows.append(f"{epoch_index['n']},{steps},{n_parent},ok\n")
        freeze_path = run_dir(seed, fold, GATE_LEVELS[level]) / "freeze_log.csv"
        freeze_path.write_text("".join(freeze_rows))
        return total / seen

    @torch.no_grad()
    def predict(local_model, slide_id: str):
        if slide_id not in val_ids:
            raise RuntimeError(f"gate checkpoint prediction received {slide_id}")
        local_model.eval()
        ct = ct_rows[slide_id].view(HEIGHT, WIDTH, CT_DIM).permute(2, 0, 1)
        gp = gp_rows[slide_id].view(HEIGHT, WIDTH, GP_DIM).permute(2, 0, 1)
        output = local_model(ct.unsqueeze(0).to(device), gp.unsqueeze(0).to(device))
        return output.squeeze(0).detach().cpu().numpy()

    def state_to_save():
        return {
            key: value
            for key, value in model.state_dict().items()
            if key.startswith(("ct_proj", "gp_gate_proj", "gate_head"))
        }

    def load_saved(path):
        model.load_state_dict(torch.load(path, map_location=device), strict=False)

    name = GATE_LEVELS[level]
    record = selection_loop(
        model=model,
        train_one_epoch=train_one_epoch,
        predict_slide=predict,
        spec=spec,
        epochs=epochs,
        eval_every=eval_every,
        out_dir=run_dir(seed, fold, name),
        state_to_save=state_to_save,
        load_saved=load_saved,
        seed=seed,
        fold=fold,
        name=name,
    )
    test_ct = load_feature_rows(CT_ROOT, test_ids, CT_DIM)
    test_gp = load_feature_rows(GP_ROOT, test_ids, GP_DIM)

    @torch.no_grad()
    def predict_test(local_model, slide_id: str):
        if slide_id not in test_ids:
            raise RuntimeError(f"test prediction received {slide_id}")
        local_model.eval()
        ct = test_ct[slide_id].view(HEIGHT, WIDTH, CT_DIM).permute(2, 0, 1)
        gp = test_gp[slide_id].view(HEIGHT, WIDTH, GP_DIM).permute(2, 0, 1)
        output = local_model(ct.unsqueeze(0).to(device), gp.unsqueeze(0).to(device))
        return output.squeeze(0).detach().cpu().numpy()

    write_prediction_arrays(
        model,
        predict_test,
        test_ids,
        prediction_dir(seed, fold, name),
        {
            "model": name,
            "seed": seed,
            "fold": fold,
            "checkpoint_epoch": record["epoch"],
            "checkpoint_val_primary": record["val_primary"],
            "hist_gp_checkpoint": str(hist_path),
            "keep_gp_checkpoint": str(keep_path),
        },
    )
    freeze_log = (run_dir(seed, fold, name) / "freeze_log.csv").read_text().strip().splitlines()
    record["hist_gp_checkpoint"] = str(hist_path)
    record["keep_gp_checkpoint"] = str(keep_path)
    record["test_predictions_written"] = True
    record["test_scores_used_for_selection"] = False
    record["freeze_epochs"] = len(freeze_log) - 1
    record["freeze_parent_tensors"] = n_parent
    record["freeze_status"] = "ok" if all(line.endswith(",ok") for line in freeze_log[1:]) else "failed"
    write_json(run_dir(seed, fold, name) / "best_checkpoint.json", record)
    write_json(checkpoint_record(seed, fold, name), record)
    _assert_only_gate_trainable(model)


def static_freeze_check() -> dict:
    """Confirm the only training epoch, shared by every gate, calls the full freeze check."""
    text = Path(__file__).read_text()
    tree = ast.parse(text)
    epoch_defs = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "train_one_epoch"
    ]
    if len(epoch_defs) != 1:
        raise RuntimeError("gate training must have one shared epoch function")
    epoch_src = ast.get_source_segment(text, epoch_defs[0]) or ""
    step_at = epoch_src.find("optimizer.step()")
    check_at = epoch_src.find("assert_frozen(")
    if step_at < 0 or check_at < step_at:
        raise RuntimeError("assert_frozen must run after optimizer.step")
    for level in GATE_LEVELS:
        if f"def train_{level}" in text:
            raise RuntimeError(f"{level} has a separate training function")
    if "train_gate(args.fold, args.seed, args.level)" not in text:
        raise RuntimeError("levels are not dispatched through train_gate")
    return {
        "shared_epoch_calls_assert_frozen": True,
        "levels": list(GATE_LEVELS),
        "training_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--level", choices=sorted(GATE_LEVELS))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        import json

        audit_training_scripts()
        spec = verify_fold(args.fold)
        print(json.dumps(
            {
                "fold": args.fold,
                "seed": args.seed,
                "train": spec["train"],
                "validation": spec["val"],
                "test": spec["test"],
                "freeze_check": static_freeze_check(),
                "levels": GATE_LEVELS,
                "parents_required": [
                    str(run_dir(args.seed, args.fold, "hist_gp") / "best_model.pth"),
                    str(run_dir(args.seed, args.fold, "keep_gp") / "best_model.pth"),
                ],
                "training_started": False,
            },
            indent=2,
        ))
        return
    if args.level is None:
        raise SystemExit("pass --level slide, block16, or spatial")
    train_gate(args.fold, args.seed, args.level)


if __name__ == "__main__":
    main()
