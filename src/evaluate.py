"""src/evaluate.py
Aggregates individual *results.json* files, prints a JSON summary, and draws
comparison figures into ``<results_dir>/images``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def _load_all_results(results_dir: str) -> List[Dict[str, Any]]:
    files = glob.glob(os.path.join(results_dir, "*", "results.json"))
    all_results = []
    for f in files:
        with open(f) as fp:
            all_results.append(json.load(fp))
    if not all_results:
        raise RuntimeError(f"No results.json found under {results_dir}")
    return all_results


def _print_summary(all_results: List[Dict[str, Any]]) -> None:
    summary = {r["run_id"]: r["summary"] for r in all_results}
    print(json.dumps(summary, indent=2))


def _draw_comparison_figures(all_results: List[Dict[str, Any]], results_dir: str) -> None:
    img_dir = Path(results_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sns.set(style="whitegrid")

    # 1. Final validation metric bar chart -----------------------------------
    metric_name = None
    for r in all_results:
        keys = [k for k in r["summary"] if k.startswith("final/") and k not in ("final/train_loss",)]
        if keys:
            metric_name = keys[0]
            break
    if metric_name is None:
        metric_name = "final/val_ppl"

    vals = {r["run_id"]: r["summary"].get(metric_name, np.nan) for r in all_results}
    df = pd.DataFrame({"run_id": list(vals.keys()), metric_name: list(vals.values())})

    plt.figure(figsize=(6, 4))
    sns.barplot(data=df, x="run_id", y=metric_name, palette="tab10")
    plt.title(f"Comparison – {metric_name}")
    for idx, val in enumerate(df[metric_name]):
        plt.text(idx, val, f"{val:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(img_dir / f"{metric_name.replace('/', '_')}.pdf", bbox_inches="tight")
    plt.close()

    # 2. Overlay training loss curves ----------------------------------------
    plt.figure(figsize=(6, 4))
    for r in all_results:
        metrics = r["metrics"]
        plt.plot(metrics["step"], metrics["train_loss"], label=r["run_id"])
    plt.xlabel("Step")
    plt.ylabel("Train loss")
    plt.title("Training Loss – All Runs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(img_dir / "training_loss_comparison.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="Base directory that contains all run sub-directories")
    args = parser.parse_args()

    results = _load_all_results(args.results_dir)
    _print_summary(results)
    _draw_comparison_figures(results, args.results_dir)
