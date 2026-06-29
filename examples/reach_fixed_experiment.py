"""Fixed-goal Reach transfer-curve experiment.

Pins the reach target to ONE fixed point every reset (instead of panda-gym's per-episode
randomized goal), then runs the full setup exactly like build_transfer_curve.py on Reach:
train a fresh TQC+HER teacher (8k steps, checkpoint every 250) -> RL-eval each checkpoint
(greedy) for the teacher ladder -> distill an RF student from the successful rollouts of
each non-empty checkpoint -> eval the student. All greedy/deterministic, same as before.

Isolated outputs: models/PandaReachFixed-v3/ (checkpoints + final), models/RF/PandaReachFixed-v3__*,
results/transfer_curve/curve_PandaReachFixed-v3.csv. Existing Reach models/plots untouched.

The goal is fixed by monkeypatching the Reach task's _sample_goal to return FIXED_GOAL.
HER is kept on (future-relabeling swaps in achieved goals, which still vary along a trajectory).

Usage:
    PYTHONPATH=.:examples python examples/reach_fixed_experiment.py
    PYTHONPATH=.:examples python examples/reach_fixed_experiment.py --skip-train   # reuse checkpoints
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path

import gymnasium as gym
import joblib
import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.callbacks import CheckpointCallback
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

import panda_gym  # noqa: F401
from build_transfer_curve import collect_rollouts, eval_student, ckpt_step
from distill import build_dataset
from test import build_step_columns

ENV_ID = "PandaReach-v3"
NAME = "PandaReachFixed-v3"
FIXED_GOAL = np.array([0.10, 0.10, 0.20], dtype=np.float32)  # one reachable point, within the default goal range
CKPT_DIR = f"models/{NAME}/checkpoints"


def make_env():
    """Reach env whose target is pinned to FIXED_GOAL every reset."""
    env = gym.make(ENV_ID, render_mode="rgb_array")
    env.unwrapped.task._sample_goal = lambda: FIXED_GOAL.copy()
    return env


def train(timesteps, ckpt_freq, seed):
    Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)
    env = make_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training fixed-goal Reach (goal={FIXED_GOAL.tolist()}) for {timesteps} steps on {device}")
    model = TQC(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        buffer_size=1_000_000, batch_size=256, gamma=0.95, learning_rate=1e-3,
        learning_starts=1000, verbose=0, seed=seed, device=device,
    )
    cb = CheckpointCallback(save_freq=ckpt_freq, save_path=CKPT_DIR, name_prefix="tqc")
    model.learn(total_timesteps=timesteps, callback=cb)
    model.save(f"models/{NAME}/tqc.zip")
    env.close()
    print(f"Trained -> models/{NAME}/  (checkpoints every {ckpt_freq})")


def collect_models():
    ckpts = sorted(glob.glob(f"{CKPT_DIR}/tqc_*_steps.zip"), key=lambda p: ckpt_step(p) or 0)
    out = [(ckpt_step(p), p, str(ckpt_step(p))) for p in ckpts]
    final = f"models/{NAME}/tqc.zip"
    if os.path.exists(final):
        out.append((10**12, final, "final"))
    return out


def run_curve(teacher_eps, student_eps, seed, min_rows):
    env = make_env()
    robot = env.unwrapped.robot
    max_steps = env.spec.max_episode_steps
    obs, _ = env.reset(seed=seed)
    n_robot = 6 if robot.block_gripper else 7
    n_task_obs = obs["observation"].shape[0] - n_robot
    n_goal = obs["achieved_goal"].shape[0]
    step_columns = build_step_columns(robot, n_task_obs, n_goal)
    header = ["episode", "step", "reward", "terminated", "truncated"] + step_columns + ["is_success"]

    rf_dir = Path("models/RF"); rf_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("results/transfer_curve"); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Fixed-goal Reach curve (goal={FIXED_GOAL.tolist()}, teacher {teacher_eps}ep / student {student_eps}ep) ===")
    print(f"{'label':>7} | {'teacher%':>8} | {'rows':>6} | {'R2':>6} | {'student%':>8}")
    results = []
    for step, path, label in collect_models():
        teacher = TQC.load(path, env=env)
        df, n_succ = collect_rollouts(teacher, env, teacher_eps, seed, header)
        trate = n_succ / teacher_eps
        X, y, input_cols, output_cols, action_cols, n_goal_ds = build_dataset(df)
        nrows = len(X)
        row = {"env": NAME, "label": label, "steps": "" if label == "final" else step,
               "teacher_success": round(trate, 4), "teacher_n_success": n_succ, "teacher_episodes": teacher_eps,
               "n_train_rows": nrows, "rf_r2": "", "student_success": "", "student_n_success": "",
               "student_episodes": student_eps}
        if nrows < min_rows:
            print(f"{label:>7} | {trate:>7.1%} | {nrows:>6} | {'--':>6} | {'skip':>8}")
            results.append(row); continue

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr); X_te_s = scaler.transform(X_te)
        rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        rf.fit(X_tr_s, y_tr); r2 = r2_score(y_te, rf.predict(X_te_s))

        stem = f"{NAME}__{label}"
        joblib.dump(rf, rf_dir / f"{stem}_model.joblib"); joblib.dump(scaler, rf_dir / f"{stem}_scaler.joblib")
        with open(rf_dir / f"{stem}_metadata.json", "w") as f:
            json.dump({"env_id": NAME, "label": label, "input_cols": input_cols, "action_cols": action_cols,
                       "n_goal": n_goal_ds, "block_gripper": "fingers_width" not in input_cols,
                       "teacher_success": trate, "n_train_rows": nrows, "fixed_goal": FIXED_GOAL.tolist()}, f, indent=2)

        n_stud = eval_student(rf, scaler, env, student_eps, seed, input_cols, action_cols, n_goal, n_robot, max_steps)
        srate = n_stud / student_eps
        row.update({"rf_r2": round(r2, 4), "student_success": round(srate, 4), "student_n_success": n_stud})
        print(f"{label:>7} | {trate:>7.1%} | {nrows:>6} | {r2:>6.3f} | {srate:>7.1%}")
        results.append(row)

    env.close()
    out_csv = out_dir / f"curve_{NAME}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
    print(f"\nCurve saved -> {out_csv}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=8000)
    p.add_argument("--ckpt-freq", type=int, default=250)
    p.add_argument("--teacher-episodes", type=int, default=1500)
    p.add_argument("--student-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-rows", type=int, default=200)
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args()
    if not args.skip_train:
        train(args.timesteps, args.ckpt_freq, args.seed)
    run_curve(args.teacher_episodes, args.student_episodes, args.seed, args.min_rows)


if __name__ == "__main__":
    main()
