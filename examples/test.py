"""Evaluate a trained TQC model on a panda-gym v3 task, logging every step to CSV + plots.

Like enjoy.py, but instead of just printing a success rate, it records each step's
observation/achieved_goal/desired_goal ("input") and action ("output") to a CSV (one
self-contained row per step, including is_success), then saves a CDF plot and a histogram
of the step at which episodes succeeded. Ported from the RL-for-Robotic-Arm project's
scripts/test.py + utils/logger.py test-mode logging.

Usage:
    python examples/test.py --env PandaReach-v3 --model models/PandaReach-v3/tqc.zip
    python examples/test.py --env PandaReach-v3 --model models/PandaReach-v3/tqc.zip --episodes 100 --render
    python examples/test.py --env PandaReach-v3 --model models/PandaReach-v3/tqc.zip --steps 1000 --render
"""
import argparse
import time
from datetime import datetime
from typing import List

import gymnasium as gym
import numpy as np
from sb3_contrib import TQC

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)
from logger import Logger


def build_step_columns(robot, n_task_obs: int, n_goal: int) -> List[str]:
    """Column names for the flattened (observation, achieved_goal, desired_goal, action) row.

    Robot/action columns are named explicitly since their meaning is fixed by
    block_gripper/control_type; task-specific obs and goal columns vary too much across
    the 6 tasks (Reach/Push/Slide/PickAndPlace/Stack/Flip) to name individually, so they're
    indexed generically.
    """
    robot_cols = ["ee_x", "ee_y", "ee_z", "ee_vx", "ee_vy", "ee_vz"]
    if not robot.block_gripper:
        robot_cols.append("fingers_width")

    task_cols = [f"task_obs_{i}" for i in range(n_task_obs)]
    achieved_cols = [f"achieved_goal_{i}" for i in range(n_goal)]
    desired_cols = [f"desired_goal_{i}" for i in range(n_goal)]

    if robot.control_type == "ee":
        action_cols = ["action_dx", "action_dy", "action_dz"]
    else:
        action_cols = [f"action_joint_{i}" for i in range(7)]
    if not robot.block_gripper:
        action_cols.append("action_gripper")

    return robot_cols + task_cols + achieved_cols + desired_cols + action_cols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3")
    parser.add_argument("--model", required=True, help="Path to a saved TQC .zip")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to run (ignored if --steps is set)")
    parser.add_argument(
        "--steps", type=int, default=None, help="Run until this many total environment steps have elapsed (overrides --episodes)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true", help="Open a viewer window (needs a display)")
    args = parser.parse_args()

    env = gym.make(args.env, render_mode="human" if args.render else "rgb_array")
    model = TQC.load(args.model, env=env)
    robot = env.unwrapped.robot
    max_steps = env.spec.max_episode_steps

    ts = datetime.now().strftime("%d-%m-%Y_%H-%M")
    run_name = f"{args.env}_TQC_s{args.seed}_{ts}"

    obs, info = env.reset(seed=args.seed)
    n_task_obs = obs["observation"].shape[0] - (6 if robot.block_gripper else 7)
    n_goal = obs["achieved_goal"].shape[0]

    log = Logger(
        run_name=run_name,
        algo_info={
            "Seed": args.seed,
            "Max Steps": max_steps,
            "Episodes": args.episodes if args.steps is None else None,
            "Steps Budget": args.steps,
        },
        step_columns=build_step_columns(robot, n_task_obs, n_goal),
        algo_name="TQC",
        env_name=args.env,
    )

    successes, returns = [], []
    total_steps = 0
    ep = 0
    print(f"Starting evaluation for up to {args.steps} steps...\n" if args.steps is not None else f"Starting evaluation for {args.episodes} episodes...\n")

    while (total_steps < args.steps) if args.steps is not None else (ep < args.episodes):
        if ep > 0:
            obs, info = env.reset()

        done = False
        total_reward = 0.0
        steps = 0
        ep_rows = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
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

            obs = next_obs
            done = terminated or truncated

        is_success = bool(info.get("is_success", False))
        log.log_test_episode(ep_rows, steps, is_success)

        successes.append(float(is_success))
        returns.append(total_reward)
        total_steps += steps
        print(
            f"[Test Ep {ep + 1:03d}] Reward: {total_reward:8.2f} | Steps: {steps:3d} | "
            f"{'success' if is_success else 'fail'} | Total steps: {total_steps}"
        )
        ep += 1

    log.save_test_plots()
    env.close()

    print("\n" + "=" * 50)
    print(f"EVALUATION REPORT: {args.env} | TQC")
    print("=" * 50)
    print(f"Total Episodes Tested : {ep}")
    print(f"Total Steps           : {total_steps}")
    print(f"Success Rate          : {int(sum(successes))}/{ep} ({np.mean(successes):.1%})")
    print(f"Mean Reward           : {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    print("=" * 50)
    print(f"Test log saved -> {log.csv_file}")


if __name__ == "__main__":
    main()
