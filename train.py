"""Train one fold and test the checkpoint with the highest validation macro F1."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from config import Config
from core import build_model
from datasets.pairs import move_batch_to_device, prepare_dataloaders
from evaluation import evaluate
from losses import compute_loss


def unlabeled_weight(step, cfg):
    if step <= cfg.ssl_warmup_steps:
        return 0.0
    if cfg.ssl_rampup_steps == 0:
        return cfg.ssl_lambda_u
    progress = (step - cfg.ssl_warmup_steps) / cfg.ssl_rampup_steps
    return cfg.ssl_lambda_u * min(1.0, progress)


def train(cfg):
    if not cfg.features.is_file():
        raise FileNotFoundError(f"Provide a prepared feature file with --features: {cfg.features}")
    random.seed(cfg.exp_random_seed)
    np.random.seed(cfg.exp_random_seed)
    torch.manual_seed(cfg.exp_random_seed)
    torch.set_num_threads(cfg.cpu_threads)
    device = torch.device(cfg.device)
    loaders = prepare_dataloaders(cfg)
    info = loaders["info"]
    model = build_model(cfg, info).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train_lr, weight_decay=cfg.train_weight_decay
    )
    has_unlabeled = bool(loaders["train"].dataset.lu_indices)
    cfg.output.mkdir(parents=True, exist_ok=False)
    path = cfg.output / "model_best.pth"
    best = (-1.0, -math.inf)
    stale = 0
    model.train()
    for step, batch in enumerate(loaders["train"], 1):
        batch = move_batch_to_device(batch, device, getattr(torch, cfg.dtype))
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["graphs"], batch["pairs"], batch["reference_semantics"])
        loss = compute_loss(
            output,
            batch,
            lambda_u=unlabeled_weight(step, cfg) if has_unlabeled else 0.0,
            coordination_tolerance=cfg.ssl_coordination_tolerance,
            coordination_max_iterations=cfg.ssl_coordination_max_iterations,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}.")
        loss.backward()
        optimizer.step()
        if step % cfg.train_lr_update_interval == 0:
            scale = 1.0 + math.cos(math.pi * step / cfg.train_steps)
            for group in optimizer.param_groups:
                group["lr"] = cfg.train_min_lr + 0.5 * (cfg.train_lr - cfg.train_min_lr) * scale
        if step % cfg.train_val_interval and step != cfg.train_steps:
            continue
        val = evaluate(model, loaders["val"], info)
        score = (val["macro_f1"], -val["loss"])
        print(f"Step {step}  loss={loss.item():.5f}  validation macro F1={score[0]:.4f}")
        if score > best:
            best = score
            stale = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "step": step, "val_metrics": val}, path
            )
        else:
            stale += 1
            if cfg.train_earlystop_patience and stale >= cfg.train_earlystop_patience:
                break

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate(model, loaders["test"], info)
    (cfg.output / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Best step={checkpoint['step']}  test accuracy={metrics['accuracy']:.4f}  macro F1={metrics['macro_f1']:.4f}"
    )
    return metrics


def main():
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=cfg.features)
    parser.add_argument("--fold", type=int, choices=range(cfg.data_num_folds), default=0)
    parser.add_argument(
        "--ratio",
        type=float,
        default=cfg.data_labeled_ratio,
        help="Fraction of labeled training patients",
    )
    parser.add_argument("--steps", type=int, default=cfg.train_steps)
    parser.add_argument("--batch-size", type=int, default=cfg.train_batch_size)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument(
        "--output", type=Path, help="New directory for the checkpoint and test metrics"
    )
    args = parser.parse_args()
    if not 0 < args.ratio <= 1 or min(args.steps, args.batch_size) < 1:
        parser.error("Use a ratio in (0, 1] and positive steps and batch size.")
    cfg.features = args.features.expanduser()
    cfg.exp_fold_number = args.fold
    cfg.data_labeled_ratio = args.ratio
    cfg.train_steps = args.steps
    cfg.train_batch_size = args.batch_size
    cfg.device = args.device
    cfg.pin_memory = torch.device(cfg.device).type == "cuda"
    cfg.output = args.output or Path("experiments") / f"fold{args.fold}_ratio{args.ratio:g}"
    train(cfg)


if __name__ == "__main__":
    main()
