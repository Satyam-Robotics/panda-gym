"""Distill a trained TQC policy into LR/SVM/RF/XGBoost regressors (headless, scriptable).

This is the executable form of ml-linking.ipynb's Cells 2/4/5/6/7 -- identical feature
engineering, 80/20 split (random_state=42), models, hyperparameters, and on-disk layout,
just parametrized by --env so Push/Slide/... can be distilled without editing a notebook
cell, and run in the background. Reads results/log_test_<env>_TQC_*.csv (the latest by
mtime, or --csv), trains the four regressors to predict delta_action, and saves each to
models/<MODEL>/<env>_model.joblib (+ scaler + metadata.json) -- exactly what test_ml.py
loads.

Usage:
    python examples/distill.py --env PandaPush-v3
    python examples/distill.py --env PandaReach-v3 --csv results/log_test_PandaReach-v3_TQC_s0_16-06-2026_09-20.csv
"""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


def build_dataset(df: pd.DataFrame):
    """Replicates ml-linking.ipynb Cell 2: filter successes, engineer features, set X/y.

    Returns (X, y, input_cols, output_cols, action_cols, n_goal). Column construction
    order is kept identical to the notebook so the saved input_cols match what
    test_ml.py's build_features reconstructs live.
    """
    successful = df[df["is_success"] == 1]["episode"].unique()
    df = df[df["episode"].isin(successful)].copy()
    df = df.sort_values(["episode", "step"])

    action_cols = [c for c in df.columns if c.startswith("action_")]
    goal_cols = [c for c in df.columns if c.startswith("achieved_goal_")]
    n_goal = len(goal_cols)

    # spatial (goal-error) features -- goals are randomized per episode
    for i in range(n_goal):
        df[f"goal_error_{i}"] = df[f"achieved_goal_{i}"] - df[f"desired_goal_{i}"]
    error_cols = [f"goal_error_{i}" for i in range(n_goal)]
    df["goal_dist"] = np.sqrt((df[error_cols] ** 2).sum(axis=1))

    # dynamic kinematic features
    episode_len = df.groupby("episode").size()
    df["episode_len"] = df["episode"].map(episode_len)
    df["progress"] = df["step"] / df["episode_len"]
    for axis in ["x", "y", "z"]:
        df[f"ee_accel_{axis}"] = df[f"ee_v{axis}"] - df.groupby("episode")[f"ee_v{axis}"].shift(1)
        df[f"ee_accel_{axis}"] = df[f"ee_accel_{axis}"].fillna(0)

    # memory (prev action) + targets (action deltas)
    for col in action_cols:
        df[f"prev_{col}"] = df.groupby("episode")[col].shift(1).fillna(0)
        df[f"delta_{col}"] = df[col] - df[f"prev_{col}"]

    output_cols = [f"delta_{col}" for col in action_cols]
    exclude = (
        output_cols
        + action_cols
        + goal_cols
        + [f"desired_goal_{i}" for i in range(n_goal)]
        + ["episode", "step", "reward", "terminated", "truncated", "is_success", "episode_len"]
    )
    input_cols = [c for c in df.columns if c not in exclude]
    return df[input_cols].copy(), df[output_cols].copy(), input_cols, output_cols, action_cols, n_goal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3")
    parser.add_argument("--csv", default=None, help="Source TQC log (default: latest results/log_test_<env>_TQC_*.csv)")
    parser.add_argument("--min-rows", type=int, default=500, help="Abort if fewer successful-episode rows than this")
    args = parser.parse_args()

    csv_path = args.csv or max(
        glob.glob(f"results/log_test_{args.env}_TQC_*.csv"), key=os.path.getmtime
    )
    df = pd.read_csv(csv_path)
    print(f"[{args.env}] loaded {csv_path}  ({len(df)} rows)")

    X, y, input_cols, output_cols, action_cols, n_goal = build_dataset(df)
    print(f"[{args.env}] after success-filter + feature build: {len(X)} rows, "
          f"{len(input_cols)} features -> {len(output_cols)} delta targets")
    if len(X) < args.min_rows:
        raise SystemExit(
            f"[{args.env}] only {len(X)} usable rows (< {args.min_rows}); "
            f"re-run test.py with more --episodes to collect more successful trajectories."
        )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LR": LinearRegression(),
        "SVM": MultiOutputRegressor(SVR(kernel="rbf", C=1.0, gamma="scale")),
        "RF": MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        "XGBoost": MultiOutputRegressor(
            XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1)
        ),
    }

    metadata = {
        "env_id": args.env,
        "input_cols": input_cols,
        "output_cols": output_cols,
        "action_cols": action_cols,
        "n_goal": n_goal,
        "block_gripper": "fingers_width" not in input_cols,
        "control_type": "joints" if any(c.startswith("action_joint") for c in action_cols) else "ee",
        "source_csv": os.path.basename(csv_path),
        "n_train_rows": len(X_train),
    }

    print(f"\n=== {args.env} distillation R^2 (held-out 20%) ===")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        r2 = r2_score(y_test, model.predict(X_test_scaled))
        save_dir = f"models/{name}"
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(model, f"{save_dir}/{args.env}_model.joblib")
        joblib.dump(scaler, f"{save_dir}/{args.env}_scaler.joblib")
        with open(f"{save_dir}/{args.env}_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"  {name:8s} R^2 = {r2:.4f}   -> {save_dir}/{args.env}_model.joblib")

    print(f"\n[{args.env}] done.")


if __name__ == "__main__":
    main()
