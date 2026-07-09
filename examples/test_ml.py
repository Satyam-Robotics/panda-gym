"""Drive the panda-gym robot with a saved scikit-learn/XGBoost model instead of the
SB3 RL policy, and report success rate / log CSV + plots (same format as test.py).

The model predicts delta_action (how much the policy's commanded action changes step
to step) from an engineered feature vector built live -- see ml-linking.ipynb for how
these models were trained on examples/test.py's logs. One feature, "progress", is
computed differently here than at training time: training used
step / completed_episode_length (only knowable after the episode ends); this script
substitutes step / env.spec.max_episode_steps, which is knowable live.

Usage:
    python examples/test_ml.py --env PandaReach-v3 --model-name SVM --episodes 30
    python examples/test_ml.py --env PandaReach-v3 --model-name LR --episodes 10 --render
"""
import argparse
import json
import time
from datetime import datetime

import gymnasium as gym
import joblib
import numpy as np
import pandas as pd

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)
from logger import Logger
from test import build_step_columns


def build_features(obs, prev_ee_vel, prev_action, step, max_steps, n_robot, n_goal, action_cols):
    """Reconstruct ml-linking.ipynb's Cell 2 feature row from a live observation.

    prev_ee_vel=None and all of prev_action's values being 0 reproduce the notebook's
    .fillna(0) behavior for the first step of an episode (no previous row to diff against).
    """
    robot_obs = obs["observation"][:n_robot]
    task_obs = obs["observation"][n_robot:]
    ee_vel = robot_obs[3:6]

    feat = {"ee_x": robot_obs[0], "ee_y": robot_obs[1], "ee_z": robot_obs[2]}
    feat["ee_vx"], feat["ee_vy"], feat["ee_vz"] = ee_vel
    if n_robot == 7:
        feat["fingers_width"] = robot_obs[6]
    for i, v in enumerate(task_obs):
        feat[f"task_obs_{i}"] = v

    error = obs["achieved_goal"] - obs["desired_goal"]
    for i in range(n_goal):
        feat[f"goal_error_{i}"] = error[i]
    feat["goal_dist"] = float(np.linalg.norm(error))

    feat["progress"] = step / max_steps

    for axis, i in zip("xyz", range(3)):
        feat[f"ee_accel_{axis}"] = 0.0 if prev_ee_vel is None else ee_vel[i] - prev_ee_vel[i]

    for col in action_cols:
        feat[f"prev_{col}"] = prev_action[col]

    return feat, ee_vel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3")
    parser.add_argument("--model-name", required=True, help="Folder under models/, e.g. SVM, LR, RF, XGBoost")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true", help="Open a viewer window (needs a display)")
    args = parser.parse_args()

    model_dir = f"models/{args.model_name}"
    model = joblib.load(f"{model_dir}/{args.env}_model.joblib")
    scaler = joblib.load(f"{model_dir}/{args.env}_scaler.joblib")
    metadata = json.load(open(f"{model_dir}/{args.env}_metadata.json"))
    input_cols = metadata["input_cols"]
    action_cols = metadata["action_cols"]
    n_goal = metadata["n_goal"]
    n_robot = 6 if metadata["block_gripper"] else 7

    env = gym.make(args.env, render_mode="human" if args.render else "rgb_array")
    robot = env.unwrapped.robot
    max_steps = env.spec.max_episode_steps

    ts = datetime.now().strftime("%d-%m-%Y_%H-%M")
    run_name = f"{args.env}_{args.model_name}_s{args.seed}_{ts}"

    obs, info = env.reset(seed=args.seed)
    n_task_obs = obs["observation"].shape[0] - n_robot

    log = Logger(
        run_name=run_name,
        algo_info={"Seed": args.seed, "Max Steps": max_steps, "Episodes": args.episodes},
        step_columns=build_step_columns(robot, n_task_obs, n_goal),
        algo_name=args.model_name,
        env_name=args.env,
    )

    successes, returns = [], []
    print(f"Starting ML-controller evaluation for {args.episodes} episodes using {model_dir}/{args.env}...\n")

    for ep in range(args.episodes):
        if ep > 0:
            obs, info = env.reset()

        done = False
        total_reward = 0.0
        steps = 0
        ep_rows = []
        prev_action = {c: 0.0 for c in action_cols}
        prev_ee_vel = None

        while not done:
            feat, ee_vel = build_features(obs, prev_ee_vel, prev_action, steps + 1, max_steps, n_robot, n_goal, action_cols)
            # DataFrame with the training-time column names, not a bare array -- the
            # scaler was fit on a DataFrame and warns (harmlessly, but noisily) otherwise.
            x_df = pd.DataFrame([[feat[c] for c in input_cols]], columns=input_cols)
            x_scaled = scaler.transform(x_df)
            delta = model.predict(x_scaled)[0]

            prev_action_vec = np.array([prev_action[c] for c in action_cols])
            action = np.clip(prev_action_vec + delta, env.action_space.low, env.action_space.high)

            next_obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total_reward += reward

            if args.render:
                time.sleep(env.unwrapped.sim.dt)

            row = (
                [ep, steps, reward, int(terminated), int(truncated)]
                + np.round(obs["observation"], 4).tolist()
                + np.round(obs["achieved_goal"], 4).tolist()
                + np.round(obs["desired_goal"], 4).tolist()
                + np.round(action, 4).tolist()
            )
            ep_rows.append(row)

            prev_action = dict(zip(action_cols, action))
            prev_ee_vel = ee_vel
            obs = next_obs
            done = terminated or truncated

        is_success = bool(info.get("is_success", False))
        log.log_test_episode(ep_rows, steps, is_success)

        successes.append(float(is_success))
        returns.append(total_reward)
        print(f"[ML Test Ep {ep + 1:03d}] Reward: {total_reward:8.2f} | Steps: {steps:3d} | {'success' if is_success else 'fail'}")

    log.save_test_plots()
    env.close()

    print("\n" + "=" * 50)
    print(f"ML-CONTROLLER EVALUATION REPORT: {args.env} | {args.model_name}")
    print("=" * 50)
    print(f"Total Episodes Tested : {args.episodes}")
    print(f"Success Rate          : {int(sum(successes))}/{args.episodes} ({np.mean(successes):.1%})")
    print(f"Mean Reward           : {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    print("=" * 50)
    print(f"Test log saved -> {log.csv_file}")


if __name__ == "__main__":
    main()
