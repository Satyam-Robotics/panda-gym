"""Map an env's teacher-competence ladder: eval every training checkpoint + the final model
and report the success rate of each (greedy/default eval), so we know which checkpoints sit
in the weak-but-nonzero band that the distillation transfer-curve experiment needs.

One PyBullet init for the whole sweep (the env is built once; each checkpoint is loaded into
it in turn). Writes a small summary CSV to results/transfer_curve/<env>_teacher_ladder.csv
and prints a table. Does not touch any existing plot/CSV.

Usage:
    PYTHONPATH=.:examples python examples/sweep_checkpoints.py --env PandaPush-v3 --episodes 100
"""
import argparse
import csv
import glob
import os
import re
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib import TQC

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)


def ckpt_step(path: str):
    """Integer step from a tqc_<N>_steps.zip name; None for the final tqc.zip."""
    m = re.search(r"tqc_(\d+)_steps", os.path.basename(path))
    return int(m.group(1)) if m else None


def collect_models(env: str):
    """Sorted (step, path, label) list: checkpoints by step, then the final model last."""
    ckpts = glob.glob(f"models/{env}/checkpoints/tqc_*_steps.zip")
    ckpts = sorted(ckpts, key=lambda p: ckpt_step(p) or 0)
    out = [(ckpt_step(p), p, f"{ckpt_step(p)//1000}k") for p in ckpts]
    final = f"models/{env}/tqc.zip"
    if os.path.exists(final):
        out.append((10**12, final, "final"))
    return out


def eval_model(model, env, episodes: int, seed: int) -> int:
    """Number of successful episodes out of `episodes` (greedy eval, matches test.py)."""
    n_success = 0
    for ep in range(episodes):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        n_success += int(bool(info.get("is_success", False)))
    return n_success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaPush-v3")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    models = collect_models(args.env)
    if not models:
        raise SystemExit(f"No checkpoints or final model found for {args.env} under models/{args.env}/")

    env = gym.make(args.env, render_mode="rgb_array")

    out_dir = Path("results/transfer_curve")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.env}_teacher_ladder.csv"

    print(f"\n=== Teacher ladder: {args.env}  ({args.episodes} episodes/checkpoint) ===")
    print(f"{'label':>7} | {'steps':>9} | {'success':>8} | rate")
    rows = []
    for step, path, label in models:
        model = TQC.load(path, env=env)
        n_succ = eval_model(model, env, args.episodes, args.seed)
        rate = n_succ / args.episodes
        steps_str = "final" if label == "final" else f"{step:,}"
        print(f"{label:>7} | {steps_str:>9} | {n_succ:>4}/{args.episodes:<3} | {rate:.1%}")
        rows.append({
            "label": label,
            "steps": "" if label == "final" else step,
            "model_path": path,
            "n_episodes": args.episodes,
            "n_success": n_succ,
            "success_rate": round(rate, 4),
        })

    env.close()
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "steps", "model_path", "n_episodes", "n_success", "success_rate"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nLadder saved -> {out_csv}")


if __name__ == "__main__":
    main()
