"""Train a TQC+HER agent on a panda-gym v3 task and save it.

Usage:
    python examples/train_tqc.py --env PandaReach-v3 --timesteps 30000
    python examples/train_tqc.py --env PandaPush-v3  --timesteps 1000000

Reach solves in a few minutes; Push/PickAndPlace/Slide/Stack need ~1M+ steps.
Saved model -> models/<env>/tqc.zip  (load it with examples/enjoy.py)
"""
import argparse
import time
from pathlib import Path

import gymnasium as gym
import torch
from sb3_contrib import TQC
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

import panda_gym  # noqa: F401  (registers the Panda*-v3 envs)


def _fmt_seconds(s: float) -> str:
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


class ETACallback(BaseCallback):
    """Prints elapsed + estimated remaining time every `print_freq` steps."""

    def __init__(self, total_timesteps: int, print_freq: int = 10_000) -> None:
        super().__init__(verbose=0)
        self.total_timesteps = total_timesteps
        self.print_freq = print_freq
        self._start = time.time()
        self._last_print = 0

    def _on_step(self) -> bool:
        n = self.num_timesteps
        if n - self._last_print >= self.print_freq:
            elapsed = time.time() - self._start
            fps = n / elapsed if elapsed > 0 else 0
            remaining = (self.total_timesteps - n) / fps if fps > 0 else float("inf")
            pct = 100 * n / self.total_timesteps
            print(
                f"[ETA] {n:>9,} / {self.total_timesteps:,} steps  ({pct:.1f}%)"
                f"  |  elapsed: {_fmt_seconds(elapsed)}"
                f"  |  remaining: ~{_fmt_seconds(remaining)}",
                flush=True,
            )
            self._last_print = n
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="PandaReach-v3", help="Gymnasium env id (a Panda*-v3 task)")
    parser.add_argument("--timesteps", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="Output path (default: models/<env>/tqc.zip)")
    parser.add_argument("--checkpoint-freq", type=int, default=0, help="Save a checkpoint every N steps (0 = disabled)")
    args = parser.parse_args()

    out = Path(args.out) if args.out else Path("models") / args.env / "tqc.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training TQC+HER on {args.env} for {args.timesteps} steps on {device}")

    env = gym.make(args.env)
    model = TQC(
        policy="MultiInputPolicy",
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        buffer_size=1_000_000,
        batch_size=256,
        gamma=0.95,
        learning_rate=1e-3,
        learning_starts=1000,
        verbose=1,
        seed=args.seed,
        device=device,
    )
    # progress_bar needs tqdm+rich; fall back to verbose table if they're absent
    try:
        import tqdm  # noqa: F401
        import rich  # noqa: F401

        use_bar = True
    except ImportError:
        use_bar = False
    callbacks: list = [ETACallback(total_timesteps=args.timesteps)]
    if args.checkpoint_freq > 0:
        ckpt_dir = out.parent / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(CheckpointCallback(save_freq=args.checkpoint_freq, save_path=str(ckpt_dir), name_prefix="tqc"))
        print(f"Checkpoints every {args.checkpoint_freq} steps -> {ckpt_dir}")

    model.learn(total_timesteps=args.timesteps, progress_bar=use_bar, callback=callbacks or None)
    model.save(str(out))
    env.close()
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
