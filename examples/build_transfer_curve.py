"""Build the teacher->student transfer curve for one env, in-process.

For each training checkpoint (+ final) of <env>:
  1. roll out the TQC teacher (greedy) for --episodes  -> teacher success rate + a per-step
     log identical in schema to test.py's CSV;
  2. distill an RF student from the successful episodes (same feature engineering as
     distill.py via build_dataset; same RF config);
  3. drive the real env with that student for --student-episodes -> student success rate
     (same online delta-action integration as test_ml.py via build_features).

Appends one row per checkpoint to results/transfer_curve/curve_<env>.csv (overwritten per
run for that env) with both success rates -- that's the (x=teacher%, y=student%) curve.
Existing plots/CSVs are untouched. Per-checkpoint RF students are saved under
models/RF/<env>__<label>_model.joblib so they can be re-evaluated later.

Usage:
    PYTHONPATH=.:examples python examples/build_transfer_curve.py --env PandaPickAndPlace-v3
    PYTHONPATH=.:examples python examples/build_transfer_curve.py --env PandaPush-v3 \
        --labels 100k 200k 300k --episodes 200 --student-episodes 100
"""
import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path

import gymnasium as gym
import joblib
import numpy as np
import pandas as pd
from sb3_contrib import TQC
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)
from distill import build_dataset
from test import build_step_columns
from test_ml import build_features


def ckpt_step(path: str):
    m = re.search(r"tqc_(\d+)_steps", os.path.basename(path))
    return int(m.group(1)) if m else None


def collect_models(env: str):
    ckpts = sorted(glob.glob(f"models/{env}/checkpoints/tqc_*_steps.zip"), key=lambda p: ckpt_step(p) or 0)
    out = [(ckpt_step(p), p, str(ckpt_step(p))) for p in ckpts]
    final = f"models/{env}/tqc.zip"
    if os.path.exists(final):
        out.append((10**12, final, "final"))
    return out


def collect_rollouts(model, env, episodes, seed, header):
    """Roll out the teacher (greedy), returning (DataFrame in test.py schema, n_success)."""
    rows, n_success = [], 0
    for ep in range(episodes):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        done, steps, ep_rows = False, 0, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            ep_rows.append(
                [ep, steps, reward, int(terminated), int(truncated)]
                + np.round(obs["observation"], 4).tolist()
                + np.round(obs["achieved_goal"], 4).tolist()
                + np.round(obs["desired_goal"], 4).tolist()
                + np.round(action, 4).tolist()
            )
            obs = next_obs
            done = terminated or truncated
        succ = bool(info.get("is_success", False))
        n_success += int(succ)
        rows.extend(r + [int(succ)] for r in ep_rows)
    return pd.DataFrame(rows, columns=header), n_success


def eval_student(model, scaler, env, episodes, seed, input_cols, action_cols, n_goal, n_robot, max_steps):
    """Drive the env with the distilled student (online delta-action), returning n_success."""
    n_success = 0
    for ep in range(episodes):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        done, steps = False, 0
        prev_action = {c: 0.0 for c in action_cols}
        prev_ee_vel = None
        while not done:
            feat, ee_vel = build_features(obs, prev_ee_vel, prev_action, steps + 1, max_steps, n_robot, n_goal, action_cols)
            x_df = pd.DataFrame([[feat[c] for c in input_cols]], columns=input_cols)
            delta = model.predict(scaler.transform(x_df))[0]
            prev_vec = np.array([prev_action[c] for c in action_cols])
            action = np.clip(prev_vec + delta, env.action_space.low, env.action_space.high)
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            prev_action = dict(zip(action_cols, action))
            prev_ee_vel = ee_vel
            done = terminated or truncated
        n_success += int(bool(info.get("is_success", False)))
    return n_success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaPickAndPlace-v3")
    parser.add_argument("--episodes", type=int, default=400, help="teacher rollout episodes per checkpoint")
    parser.add_argument("--student-episodes", type=int, default=100, help="student eval episodes per checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-rows", type=int, default=300, help="skip distillation below this many successful-episode rows")
    parser.add_argument("--labels", nargs="*", default=None, help="subset of checkpoint labels (e.g. 100k 200k final); default all")
    args = parser.parse_args()

    models = collect_models(args.env)
    if args.labels:
        models = [m for m in models if m[2] in args.labels]
    if not models:
        raise SystemExit(f"No checkpoints found for {args.env} (labels={args.labels})")

    env = gym.make(args.env, render_mode="rgb_array")
    robot = env.unwrapped.robot
    max_steps = env.spec.max_episode_steps
    obs, _ = env.reset(seed=args.seed)
    n_robot = 6 if robot.block_gripper else 7
    n_task_obs = obs["observation"].shape[0] - n_robot
    n_goal = obs["achieved_goal"].shape[0]
    step_columns = build_step_columns(robot, n_task_obs, n_goal)
    header = ["episode", "step", "reward", "terminated", "truncated"] + step_columns + ["is_success"]

    out_dir = Path("results/transfer_curve")
    out_dir.mkdir(parents=True, exist_ok=True)
    rf_dir = Path("models/RF")
    rf_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Transfer curve: {args.env}  (teacher {args.episodes}ep / student {args.student_episodes}ep) ===")
    print(f"{'label':>7} | {'teacher%':>8} | {'rows':>6} | {'R2':>6} | {'student%':>8}")
    results = []
    for step, path, label in models:
        teacher = TQC.load(path, env=env)
        df, n_succ = collect_rollouts(teacher, env, args.episodes, args.seed, header)
        teacher_rate = n_succ / args.episodes

        X, y, input_cols, output_cols, action_cols, n_goal_ds = build_dataset(df)
        n_rows = len(X)
        row = {
            "env": args.env, "label": label, "steps": "" if label == "final" else step,
            "teacher_success": round(teacher_rate, 4), "teacher_n_success": n_succ, "teacher_episodes": args.episodes,
            "n_train_rows": n_rows, "rf_r2": "", "student_success": "", "student_n_success": "",
            "student_episodes": args.student_episodes,
        }
        if n_rows < args.min_rows:
            print(f"{label:>7} | {teacher_rate:>7.1%} | {n_rows:>6} | {'--':>6} | {'skip(<rows)':>8}")
            results.append(row)
            continue

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        rf.fit(X_tr_s, y_tr)
        r2 = r2_score(y_te, rf.predict(X_te_s))

        stem = f"{args.env}__{label}"
        joblib.dump(rf, rf_dir / f"{stem}_model.joblib")
        joblib.dump(scaler, rf_dir / f"{stem}_scaler.joblib")
        with open(rf_dir / f"{stem}_metadata.json", "w") as f:
            json.dump({"env_id": args.env, "label": label, "input_cols": input_cols, "action_cols": action_cols,
                       "n_goal": n_goal_ds, "block_gripper": "fingers_width" not in input_cols,
                       "teacher_success": teacher_rate, "n_train_rows": n_rows}, f, indent=2)

        n_stud = eval_student(rf, scaler, env, args.student_episodes, args.seed, input_cols, action_cols, n_goal, n_robot, max_steps)
        student_rate = n_stud / args.student_episodes
        row.update({"rf_r2": round(r2, 4), "student_success": round(student_rate, 4), "student_n_success": n_stud})
        print(f"{label:>7} | {teacher_rate:>7.1%} | {n_rows:>6} | {r2:>6.3f} | {student_rate:>7.1%}")
        results.append(row)

    env.close()
    out_csv = out_dir / f"curve_{args.env}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nCurve points saved -> {out_csv}")


if __name__ == "__main__":
    main()
