"""src/train.py
Runs a single experiment variation.  
The script is fully self-contained and *never* writes outside the directory passed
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
    return torch.optim.AdamW(model.parameters(), lr=lr)


def _merge_results_dict(metrics: Dict[str, list[str | float]]) -> Dict[str, Any]:
    """Utility to compute final metrics and flatten lists."""
    final_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, list) and v:
            final_metrics[f"final/{k}"] = v[-1]
    return final_metrics


def train(config: Dict[str, Any], results_dir: str) -> None:  # noqa: C901 – long but explicit
    device = _prepare_device()
    set_seed(config.get("seed", 42))

    # 1. Data -----------------------------------------------------------------
    dl_train, dl_val, vocab_size = pp.get_dataloaders(config["dataset"], config["train_params"].get("batch_size", 32))

    # 2. Model ----------------------------------------------------------------
    model_cfg = config["model"]
    model_cfg.setdefault("vocab_size", vocab_size)
    model = mdl.get_model(model_cfg)
    model.to(device)

    # 3. Optimiser & (Co)ReLoRA wrapper ---------------------------------------
    lr = config["train_params"].get("lr", 3e-4)
    lr = float(lr)  # Ensure lr is a float (YAML may parse scientific notation as string)
    optim = _build_optimizer(model, lr)
    algo = config.get("algorithm", "ReLoRA")
    algo_params = config.get("algorithm_params", {})
    if algo == "CoReLoRA":
        trainer = mdl.CoReLoRATrainer(model, optim, **algo_params, reset_interval_steps=config["train_params"].get("reset_interval_steps", 5000))
    elif algo == "ReLoRA":
        trainer = mdl.ReLoRATrainer(model, optim, reset_interval_steps=config["train_params"].get("reset_interval_steps", 5000))
    else:
        raise ValueError(f"Unknown algorithm '{algo}'")

    # 4. Training loop --------------------------------------------------------
    epochs = config["train_params"].get("epochs", 1)
    log_every = max(1, config["train_params"].get("log_every_steps", 50))

    # Metrics containers ------------------------------------------------------
    metrics: Dict[str, list] = {"step": [], "train_loss": [], "val_loss": [], "val_ppl": []}

    global_step = 0
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(dl_train, desc=f"{config['run_id']} E{epoch+1}/{epochs}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = trainer.step(batch)
            loss = out["loss"].item() if isinstance(out, dict) else out.item()
            global_step += 1

            if global_step % log_every == 0:
                metrics["step"].append(global_step)
                metrics["train_loss"].append(loss)
                val_loss = evaluate_validation(model, dl_val, device)
                metrics["val_loss"].append(val_loss)
                metrics["val_ppl"].append(np.exp(val_loss))
                pbar.set_postfix({"train_loss": f"{loss:.3f}", "val_ppl": f"{np.exp(val_loss):.2f}"})

    wall_clock = time.time() - start_time

    # 5. Save -----------------------------------------------------------------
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
    with open(os.path.join(results_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # 6. Figures --------------------------------------------------------------
    _plot_curves(metrics, results_dir, config["run_id"])

    # 7. Stdout final JSON ----------------------------------------------------
    print(json.dumps(results["summary"]))


def evaluate_validation(model: nn.Module, dl_val: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in dl_val:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"])
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = batch["input_ids"][:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def _plot_curves(metrics: Dict[str, list], results_dir: str, run_id: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    img_dir = Path(results_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sns.set(style="whitegrid")

    # Training & validation loss ---------------------------------------------
    plt.figure(figsize=(6, 4))
    plt.plot(metrics["step"], metrics["train_loss"], label="train_loss")
    plt.plot(metrics["step"], metrics["val_loss"], label="val_loss")
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy loss")
    plt.title(f"Training & Validation Loss – {run_id}")
    plt.legend()
    # Annotate last values
    if metrics["step"]:
        plt.annotate(f"{metrics['train_loss'][-1]:.2f}", (metrics["step"][-1], metrics["train_loss"][-1]))
        plt.annotate(f"{metrics['val_loss'][-1]:.2f}", (metrics["step"][-1], metrics["val_loss"][-1]))
    plt.tight_layout()
    plt.savefig(img_dir / "training_loss.pdf", bbox_inches="tight")
    plt.close()

    # Validation PPL ----------------------------------------------------------
    plt.figure(figsize=(6, 4))
    plt.plot(metrics["step"], metrics["val_ppl"], label="val_ppl")
    plt.xlabel("Step")
    plt.ylabel("Perplexity")
    plt.title(f"Validation PPL – {run_id}")
    plt.legend()
    if metrics["step"]:
        plt.annotate(f"{metrics['val_ppl'][-1]:.2f}", (metrics["step"][-1], metrics["val_ppl"][-1]))
    plt.tight_layout()
    plt.savefig(img_dir / "validation_ppl.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML/JSON file for this run")
    parser.add_argument("--results-dir", required=True, help="Directory to save results, figures, logs")
    args = parser.parse_args()

    # ----- load config -------------------------------------------------------
    if args.config.endswith(".yaml") or args.config.endswith(".yml"):
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
    else:
        with open(args.config) as f:
            cfg = json.load(f)

    # Guarantee that run_id is present ---------------------------------------
    if "run_id" not in cfg:
        raise ValueError("config must contain 'run_id'")

    train(cfg, args.results_dir)
