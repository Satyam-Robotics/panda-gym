# examples/logger.py
"""CSV + plot logger for evaluating a trained SB3 model on a panda-gym task.

Test-mode only, ported from the RL-for-Robotic-Arm project's utils/logger.py: one CSV
row per environment step (self-contained -- includes is_success), plus a CDF plot and a
histogram of the step at which episodes succeeded.
"""
import csv
import os
import time
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class Logger:
    def __init__(
        self,
        run_name: str,
        algo_info: Dict[str, Any],
        step_columns: Sequence[str],
        algo_name: str = "TQC",
        env_name: str = "PandaReach-v3",
    ) -> None:
        self.start_time = time.time()
        self.times: List[float] = []

        self.run_name = run_name
        self.algo_info = algo_info
        self.algo_name = algo_name
        self.env_name = env_name

        os.makedirs("results", exist_ok=True)
        self.csv_file = f"results/log_test_{run_name}.csv"
        self.plot_file = f"results/test_{run_name}.png"
        self.plot_hist_file = f"results/test_{run_name}_histogram.png"

        self.header = ["episode", "step", "reward", "terminated", "truncated"] + list(step_columns) + ["is_success"]
        with open(self.csv_file, "w", newline="") as f:
            csv.writer(f).writerow(self.header)

        self._total_episodes = 0
        self.success_step_counts: List[int] = []

    def _draw_info_box(self, ax, elapsed_time: float) -> None:
        """Metadata box shown in the bottom-right corner of every plot."""
        lines = [
            f"Env:   {self.env_name}",
            f"Algo:  {self.algo_name}",
            f"Seed:  {self.algo_info.get('Seed', 'N/A')}",
            f"Time:  {elapsed_time:.1f}s",
        ]
        ax.text(
            0.98,
            0.02,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
        )

    def log_test_episode(self, ep_rows: List[list], steps: int, is_success: bool) -> None:
        """Append one episode's per-step rows to the CSV; each row gets is_success appended."""
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            for row in ep_rows:
                writer.writerow(row + [int(is_success)])

        self._total_episodes += 1
        if is_success:
            self.success_step_counts.append(steps)
        self.times.append(time.time() - self.start_time)

    def save_test_plots(self) -> None:
        """Save both the CDF curve and the histogram after evaluation is complete."""
        self._save_cdf_plot()
        self._save_histogram_plot()

    def _save_cdf_plot(self) -> None:
        """Cumulative successes by step -- how many successes achieved by step X."""
        plt.close("all")
        fig, ax = plt.subplots(figsize=(10, 6))

        max_steps = int(self.algo_info.get("Max Steps", 50))
        n_success = len(self.success_step_counts)
        total_eps = self._total_episodes
        success_rate = (n_success / total_eps * 100) if total_eps else 0.0

        if n_success > 0:
            counts = np.zeros(max_steps + 1, dtype=int)
            for s in self.success_step_counts:
                if 1 <= s <= max_steps:
                    counts[s] += 1

            x = np.arange(1, max_steps + 1)
            y = np.cumsum(counts[1:])
            ax.step(x, y, color="#2ca02c", linewidth=2, where="post", label="Successes by Step")
            ax.fill_between(x, y, step="post", color="#2ca02c", alpha=0.15)
            ax.set_ylim(0, n_success + 1)
        else:
            ax.text(
                0.5, 0.5, "No successes recorded", transform=ax.transAxes, ha="center", va="center", fontsize=14, color="gray"
            )

        ax.set_title(
            f"Evaluation Performance: {self.env_name} | {self.algo_name}\n"
            f"Success Rate: {n_success}/{total_eps} ({success_rate:.1f}%)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("Step", fontsize=12)
        ax.set_ylabel("Successes by Step", fontsize=12)
        ax.set_xlim(0, max_steps + 1)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        self._draw_info_box(ax, self.times[-1] if self.times else 0.0)

        plt.tight_layout()
        fig.savefig(self.plot_file, dpi=300)
        plt.close(fig)
        print(f"CDF plot saved       -> {self.plot_file}")

    def _save_histogram_plot(self) -> None:
        """Histogram -- how many episodes succeeded at exactly step X."""
        plt.close("all")
        fig, ax = plt.subplots(figsize=(10, 6))

        max_steps = int(self.algo_info.get("Max Steps", 50))
        n_success = len(self.success_step_counts)
        total_eps = self._total_episodes
        success_rate = (n_success / total_eps * 100) if total_eps else 0.0

        if n_success > 0:
            counts = np.zeros(max_steps + 1, dtype=int)
            for s in self.success_step_counts:
                if 1 <= s <= max_steps:
                    counts[s] += 1

            x = np.arange(1, max_steps + 1)
            y = counts[1 : max_steps + 1]
            ax.bar(x, y, color="#1f77b4", alpha=0.75, width=0.8, label="Episodes Succeeding at Exact Step")
            ax.set_ylim(0, y.max() + 1)
        else:
            ax.text(
                0.5, 0.5, "No successes recorded", transform=ax.transAxes, ha="center", va="center", fontsize=14, color="gray"
            )

        ax.set_title(
            f"Success Step Distribution: {self.env_name} | {self.algo_name}\n"
            f"Success Rate: {n_success}/{total_eps} ({success_rate:.1f}%)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("Step at Which Success Was Achieved", fontsize=12)
        ax.set_ylabel("Number of Episodes", fontsize=12)
        ax.set_xlim(0, max_steps + 1)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        self._draw_info_box(ax, self.times[-1] if self.times else 0.0)

        plt.tight_layout()
        fig.savefig(self.plot_hist_file, dpi=300)
        plt.close(fig)
        print(f"Histogram plot saved -> {self.plot_hist_file}")
