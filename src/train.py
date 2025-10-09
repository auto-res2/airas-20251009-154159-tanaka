"""src/train.py
Runs a single experiment variation.
The script is fully self-contained and never writes outside the directory passed
through ``--results-dir``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import preprocess as pp
from . import model as mdl


# -----------------------------------------------------------------------------
# Helper utilities
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _prepare_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    # Weight-decay only on non-norm parameters --------------------------------
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith("bias") or "ln" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.01},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-6)


def _merge_results_dict(metrics: Dict[str, list[str | float]]) -> Dict[str, Any]:
    """Utility to compute final metrics and flatten lists."""
    final_metrics: Dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, list) and v:
            final_metrics[f"final/{k}"] = v[-1]
    return final_metrics


# -----------------------------------------------------------------------------
# Core training routine
# -----------------------------------------------------------------------------

def train(config: Dict[str, Any], results_dir: str) -> None:  # noqa: C901
    device = _prepare_device()
    set_seed(int(config.get("seed", 42)))

    # ------------------------------------------------------------------ Data
    dl_train, dl_val, vocab_size = pp.get_dataloaders(
        config["dataset"], config["train_params"].get("batch_size", 32)
    )

    # ---------------------------------------------------------------  Model
    model_cfg = config["model"].copy()
    model_cfg.setdefault("vocab_size", vocab_size)
    model = mdl.get_model(model_cfg)
    model.to(device)

    # ---------------------------------------------------------- Optimiser
    optim = _build_optimizer(model, config["train_params"].get("lr", 3e-4))

    # ------------------------------------------------------------- Trainer
    algo = config.get("algorithm", "ReLoRA")
    algo_params = config.get("algorithm_params", {})
    reset_interval = config["train_params"].get("reset_interval_steps", 5000)

    if algo == "CoReLoRA":
        trainer = mdl.CoReLoRATrainer(
            model, optim, reset_interval_steps=reset_interval, **algo_params
        )
    elif algo == "ReLoRA":
        trainer = mdl.ReLoRATrainer(model, optim, reset_interval_steps=reset_interval)
    elif algo in {"LoRA", "full-param"}:
        trainer = mdl.StandardTrainer(model, optim)
    else:
        raise ValueError(f"Unknown algorithm '{algo}'")

    # --------------------------------------------------------  Training loop
    epochs = int(config["train_params"].get("epochs", 1))
    log_every = max(1, int(config["train_params"].get("log_every_steps", 50)))

    metrics: Dict[str, list] = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "val_ppl": [],
    }

    global_step = 0
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(dl_train, desc=f"{config['run_id']} E{epoch+1}/{epochs}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = trainer.step(batch)
            loss_val = out["loss"].item() if isinstance(out, dict) else float(out)
            global_step += 1

            if global_step % log_every == 0:
                metrics["step"].append(global_step)
                metrics["train_loss"].append(loss_val)
                val_loss = evaluate_validation(model, dl_val, device)
                metrics["val_loss"].append(val_loss)
                metrics["val_ppl"].append(np.exp(val_loss))
                pbar.set_postfix(
                    {"train_loss": f"{loss_val:.3f}", "val_ppl": f"{np.exp(val_loss):.2f}"}
                )

    wall_clock = time.time() - start_time

    # ---------------------------------------------------------------- Save
    results = {
        "run_id": config["run_id"],
        "config": config,
        "metrics": metrics,
        "summary": {
            **_merge_results_dict(metrics),
            "wall_clock_s": wall_clock,
        },
    }
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(results_dir) / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    _plot_curves(metrics, results_dir, config["run_id"])

    # Print final summary so that orchestrator can capture -------------------
    print(json.dumps(results["summary"]))


# -----------------------------------------------------------------------------
# Validation helper
# -----------------------------------------------------------------------------

def evaluate_validation(model: nn.Module, dl_val: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in dl_val:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"])
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = batch["input_ids"][:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# -----------------------------------------------------------------------------
# Plot helpers – saved as PDF for easy inclusion in papers
# -----------------------------------------------------------------------------

def _plot_curves(metrics: Dict[str, list], results_dir: str, run_id: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    img_dir = Path(results_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sns.set(style="whitegrid")

    # ------------------ Loss curves
    plt.figure(figsize=(6, 4))
    plt.plot(metrics["step"], metrics["train_loss"], label="train_loss")
    plt.plot(metrics["step"], metrics["val_loss"], label="val_loss")
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy loss")
    plt.title(f"Training / Validation Loss – {run_id}")
    plt.legend()
    if metrics["step"]:
        plt.annotate(f"{metrics['train_loss'][-1]:.2f}", (metrics["step"][-1], metrics["train_loss"][-1]))
        plt.annotate(f"{metrics['val_loss'][-1]:.2f}", (metrics["step"][-1], metrics["val_loss"][-1]))
    plt.tight_layout()
    plt.savefig(img_dir / "loss_curve.pdf", bbox_inches="tight")
    plt.close()

    # ------------------ Perplexity curve
    plt.figure(figsize=(6, 4))
    plt.plot(metrics["step"], metrics["val_ppl"], label="val_ppl")
    plt.xlabel("Step")
    plt.ylabel("Perplexity")
    plt.title(f"Validation PPL – {run_id}")
    plt.legend()
    if metrics["step"]:
        plt.annotate(f"{metrics['val_ppl'][-1]:.2f}", (metrics["step"][-1], metrics["val_ppl"][-1]))
    plt.tight_layout()
    plt.savefig(img_dir / "ppl_curve.pdf", bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# CLI glue
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML/JSON run config")
    parser.add_argument("--results-dir", required=True, help="Where to save logs & outputs")
    args = parser.parse_args()

    # ------------- config loading (JSON or YAML)
    if args.config.endswith((".yaml", ".yml")):
        import yaml

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
    else:
        with open(args.config) as f:
            cfg = json.load(f)

    if "run_id" not in cfg:
        raise ValueError("config must contain 'run_id'")

    train(cfg, args.results_dir)
