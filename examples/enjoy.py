"""Load a trained TQC agent and evaluate / watch it on a panda-gym v3 task.

Usage:
    # headless: just print the success rate over N episodes
    python examples/enjoy.py --env PandaReach-v3 --model models/PandaReach-v3/tqc.zip

    # watch it (needs a display / X server)
    python examples/enjoy.py --env PandaReach-v3 --model models/PandaReach-v3/tqc.zip --render

NOTE: the model's env id must match the env you load. The Hugging Face
`sb3/tqc-Panda*-v1` checkpoints are v1 and will NOT load on a v3 env.
"""
import argparse

import gymnasium as gym
import numpy as np
from sb3_contrib import TQC

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3")
    parser.add_argument("--model", required=True, help="Path to a saved TQC .zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true", help="Open a viewer window (needs a display)")
    args = parser.parse_args()

    # panda-gym needs "human" (window) or "rgb_array" (headless/DIRECT, no display); no None mode
    env = gym.make(args.env, render_mode="human" if args.render else "rgb_array")
    model = TQC.load(args.model, env=env)

    successes, returns = [], []
    for ep in range(args.episodes):
        obs, info = env.reset()
        done, ep_r = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_r += reward
            done = terminated or truncated
        successes.append(float(info.get("is_success", 0.0)))
        returns.append(ep_r)

    env.close()
    print(f"Episodes: {args.episodes}")
    print(f"Success rate: {np.mean(successes):.1%}")
    print(f"Mean return : {np.mean(returns):.2f} +/- {np.std(returns):.2f}")


if __name__ == "__main__":
    main()
