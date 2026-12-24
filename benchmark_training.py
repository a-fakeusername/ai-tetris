"""Compare PPO throughput with identical rollouts and optimizer settings.

Usage: python benchmark_training.py --timesteps 4096
Reports full wall time (including worker startup) and model.learn throughput.
"""
import argparse
import contextlib
import io
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
from stable_baselines3 import PPO

from train import run_rl
from tetris_game import TetrisGame, EnvConfig


def benchmark_environment(steps=20000):
    """Identical random placements isolate board-storage overhead from training."""
    import numpy as np
    actions = np.random.default_rng(0).integers(40, size=steps)
    for numeric in (False, True):
        env = TetrisGame(model_type='RL', seed=0, record_history=False,
                         config=EnvConfig(numeric_board=numeric))
        started = time.perf_counter()
        for action in actions:
            _, _, done, truncated, _ = env.step(int(action))
            if done or truncated:
                env.reset()
        elapsed = time.perf_counter() - started
        print(f'{"uint8" if numeric else "object"} board: {steps / elapsed:.0f} placements/s', flush=True)
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=4096)
    parser.add_argument('--environment-only', action='store_true')
    parser.add_argument('--env-steps', type=int, default=20000)
    args = parser.parse_args()
    if args.environment_only:
        benchmark_environment(args.env_steps)
        return
    original_learn = PPO.learn
    default_threads = torch.get_num_threads()
    tuned_threads = min(4, default_threads)
    for backend, threads in [('dummy', default_threads), ('dummy', tuned_threads), ('subproc', tuned_threads)]:
        timings = []

        def timed_learn(model, *learn_args, **kwargs):
            started = time.perf_counter()
            result = original_learn(model, *learn_args, **kwargs)
            timings.append((time.perf_counter() - started, model.num_timesteps))
            return result

        with tempfile.TemporaryDirectory() as directory:
            started = time.perf_counter()
            with patch.object(PPO, 'learn', timed_learn), contextlib.redirect_stdout(io.StringIO()):
                run_rl(total_timesteps=args.timesteps, n_envs=4, vec_env=backend,
                       n_steps=256, torch_threads=threads, log_dir=directory,
                       output_file=str(Path(directory) / 'model'), plot=False)
            elapsed = time.perf_counter() - started
        seconds, steps = timings[0]
        print(f'{backend}, threads={threads}: {steps / seconds:.0f} training steps/s; '
              f'{elapsed:.2f}s total', flush=True)


if __name__ == '__main__':
    main()
