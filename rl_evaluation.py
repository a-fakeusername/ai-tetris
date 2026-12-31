"""Bounded, reproducible evaluation independent of the training RNG."""
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from tetris_game import TetrisGame, EnvConfig, PIECE_ORDER


def evaluate_policy(model, episodes=10, max_pieces=2000, seed=10000, config=None):
    if episodes < 1 or max_pieces < 1:
        raise ValueError('episodes and max_pieces must be positive')
    config = config or getattr(model, 'tetris_spec', {}).get('env', {})
    config = config if isinstance(config, EnvConfig) else EnvConfig(**config)
    env = TetrisGame(model_type='RL', record_history=False, config=config)
    pieces, lines, returns, scores, lengths, capped = [], [], [], [], [], 0
    random_actions = np.random.default_rng(seed)
    orientations = {piece: [0] * (1 if piece == 'O' else 2 if piece in 'ISZ' else 4)
                    for piece in PIECE_ORDER}
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            done = False
            truncated = False
            total_reward = 0
            # Gravity guarantees a lock within 20 primitive decisions.
            max_decisions = max_pieces * (20 if config.actions == 'primitive' else 1)
            for step in range(max_decisions):
                piece = env.current_piece['type']
                if model is None:
                    action = int(random_actions.integers(env.action_space.n))
                else:
                    action, _ = model.predict(obs, deterministic=True)
                    action = int(action)
                if config.actions == 'placement':
                    orientation = (action // 10) % len(orientations[piece])
                    orientations[piece][orientation] += 1
                obs, reward, done, truncated, _ = env.step(action)
                total_reward += reward
                if done or truncated or env.pieces >= max_pieces:
                    break
            pieces.append(env.pieces)
            lines.append(env.lines_cleared)
            returns.append(total_reward)
            scores.append(env.score)
            lengths.append(step + 1)
            capped += int(not done)
    finally:
        env.close()
    return dict(mean_pieces=float(np.mean(pieces)), mean_lines=float(np.mean(lines)),
                std_lines=float(np.std(lines)), median_lines=float(np.median(lines)),
                mean_reward=float(np.mean(returns)), mean_score=float(np.mean(scores)),
                mean_decisions=float(np.mean(lengths)), seed=seed,
                capped_episodes=capped, episodes=episodes, max_pieces=max_pieces,
                orientations=orientations if config.actions == 'placement' else None)


class SurvivalEvalCallback(BaseCallback):
    """Keep a baseline and promote candidates only if both metrics hold up.

    Fixed seeds are a regression screen, not proof of generalization. The final
    training checkpoint remains a separate candidate, even if evaluation worsens.
    """

    def __init__(self, output_file, log_dir, interval=100000, episodes=10, max_pieces=2000):
        super().__init__()
        from rl_algorithms import checkpoint_path
        self.best_path = str(checkpoint_path(output_file).with_suffix('')) + '_best.zip'
        self.history_path = Path(log_dir) / 'evaluation.jsonl'
        self.interval = interval
        self.episodes = episodes
        self.max_pieces = max_pieces
        self.best = None
        self.latest = None

    def _evaluate(self):
        result = evaluate_policy(self.model, self.episodes, self.max_pieces)
        improved = self.best is None or (
            result['mean_pieces'] >= self.best['mean_pieces']
            and result['mean_lines'] >= self.best['mean_lines']
            and (result['mean_pieces'] > self.best['mean_pieces']
                 or result['mean_lines'] > self.best['mean_lines']))
        if improved:
            self.best = result
            self.model.save(self.best_path)
        result.update(timesteps=self.num_timesteps, promoted=improved)
        self.latest = result
        with self.history_path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(result) + '\n')
        self.logger.record('eval/mean_pieces', result['mean_pieces'])
        self.logger.record('eval/mean_lines', result['mean_lines'])
        for name in ('mean_reward', 'mean_score', 'capped_episodes', 'mean_decisions'):
            if name in result:
                self.logger.record(f'eval/{name}', result[name])
        print(f"Evaluation: {result['mean_pieces']:.1f} pieces, "
              f"{result['mean_lines']:.1f} lines; best updated: {improved}")
        self.last_eval = self.num_timesteps

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps - self.last_eval >= self.interval:
            self._evaluate()
        return True

    def _on_training_end(self):
        if self.num_timesteps != self.last_eval:
            self._evaluate()


def main():
    import argparse
    from rl_algorithms import load_agent
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint on held-out piece sequences')
    parser.add_argument('checkpoint', nargs='?', help='Omit for a uniform random baseline')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--max-pieces', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--random-baseline', action='store_true',
                        help='Use the checkpoint configuration with random actions')
    parser.add_argument('--output', help='Save evaluation JSON')
    args = parser.parse_args()
    model = load_agent(args.checkpoint) if args.checkpoint else None
    config = getattr(model, 'tetris_spec', {}).get('env', {})
    result = evaluate_policy(None if args.random_baseline else model, args.episodes,
                             args.max_pieces, args.seed, config)
    result['checkpoint'] = args.checkpoint
    result['random_baseline'] = args.random_baseline or model is None
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(payload + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
