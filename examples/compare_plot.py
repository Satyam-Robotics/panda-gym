"""Compare test-evaluation success rates across TQC and ML distillation models.

Reads the latest test CSV for each model (TQC, LR, SVM, RF, XGBoost) for a given
task and plots rolling success rate vs episode — one line per model on the same axes.

Usage:
    python examples/compare_plot.py --env PandaReach-v3
    python examples/compare_plot.py --env PandaReach-v3 --window 20
    python examples/compare_plot.py --env PandaReach-v3 --out results/compare_PandaReach-v3.png
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["TQC", "LR", "SVM", "RF", "XGBoost"]
COLORS = {
    "TQC": "#1f77b4",
    "LR": "#ff7f0e",
    "SVM": "#2ca02c",
    "RF": "#d62728",
    "XGBoost": "#9467bd",
}


def latest_csv(results_dir: str, env: str, model: str) -> str | None:
    pattern = os.path.join(results_dir, f"log_test_{env}_{model}_*.csv")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def load_success_per_episode(csv_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path)
    return df.groupby("episode")["is_success"].last().values


def rolling_success_rate(successes: np.ndarray, window: int) -> np.ndarray:
    result = np.empty(len(successes))
    for i in range(len(successes)):
        start = max(0, i - window + 1)
        result[i] = successes[start : i + 1].mean()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3")
    parser.add_argument("--window", type=int, default=20, help="Rolling window (episodes)")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None, help="Output path (default: results/compare_<env>.png)")
    args = parser.parse_args()

    out = args.out or os.path.join(args.results, f"compare_{args.env}.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    found_any = False

    for model in MODELS:
        csv_path = latest_csv(args.results, args.env, model)
        if csv_path is None:
            print(f"  {model}: no CSV found for {args.env}, skipping.")
            continue

        successes = load_success_per_episode(csv_path)
        rolling = rolling_success_rate(successes, args.window)
        episodes = np.arange(1, len(successes) + 1)
        overall_sr = successes.mean()

        ax.plot(
            episodes,
            rolling,
            label=f"{model}  (overall {overall_sr:.1%})",
            color=COLORS[model],
            linewidth=2,
        )
        found_any = True
        print(f"  {model}: {len(successes)} episodes, overall success rate {overall_sr:.1%}  [{os.path.basename(csv_path)}]")

    if not found_any:
        print(f"No CSVs found for any model on {args.env}.")
        return

    ax.set_title(
        f"Test Evaluation — {args.env}\n(rolling {args.window}-episode success rate)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    os.makedirs(args.results, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
