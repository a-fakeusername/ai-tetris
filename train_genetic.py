"""Fit the four teacher coefficients against actual Tetris game scores."""
import argparse
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pygad

from rl_pretrain import expectimax_action
from tetris_game import EnvConfig, HeuristicWeights, TetrisGame


BASELINE = HeuristicWeights()
COEFFICIENTS = np.array(list(asdict(BASELINE).values()))


def decode(genes):
    # Only ratios affect ordinary move rankings. Keep softmax scores on the
    # published scale, with a positive line reward and three board penalties.
    magnitude = np.linalg.norm(genes)
    if magnitude == 0:
        return BASELINE
    values = np.sign(COEFFICIENTS) * genes * (np.linalg.norm(COEFFICIENTS) / magnitude)
    return HeuristicWeights(*values.tolist())


def evaluate(weights, seeds, max_pieces, fast):
    """Use the same independent uniform pieces and vertical drops as pretraining."""
    game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True),
                      record_history=False)
    scores, lines, pieces = [], [], []
    capped = 0
    try:
        for seed in seeds:
            game.reset(seed=seed)
            for _ in range(max_pieces):
                action = expectimax_action(game, fast=fast, weights=weights)
                _, _, done, truncated, _ = game.step(action)
                if done or truncated:
                    break
            else:
                capped += 1
            scores.append(game.score)
            lines.append(game.lines_cleared)
            pieces.append(game.pieces)
    finally:
        game.close()
    return dict(mean_score=float(np.mean(scores)), mean_lines=float(np.mean(lines)),
                mean_pieces=float(np.mean(pieces)), capped=capped)


def train(*, generations=10, population=12, episodes=5, validation_episodes=10,
          max_pieces=1000, seed=0, fast=False, output='heuristic_weights.json'):
    if population < 4 or min(generations, episodes, validation_episodes, max_pieces) < 1:
        raise ValueError('Use at least 4 candidates and positive generation, game and piece counts')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    train_seeds = range(seed, seed + episodes)
    validation_seeds = range(train_seeds.stop, train_seeds.stop + validation_episodes)
    rng = np.random.default_rng(seed)
    initial = rng.uniform(0, 1, (population, len(COEFFICIENTS)))
    # Include the original policy, nearby variants and unrelated candidates.
    initial[0] = np.abs(COEFFICIENTS)
    initial[1:population // 2] = np.clip(
        initial[0] + rng.normal(0, .1, initial[1:population // 2].shape), 0, 1)

    @lru_cache(None)
    def score(weights):
        return evaluate(weights, train_seeds, max_pieces, fast)['mean_score']

    def fitness(ga, genes, index):
        return score(decode(genes))

    def progress(ga):
        print(f'Generation {ga.generations_completed}/{generations}  '
              f'best mean score {max(ga.last_generation_fitness):,.1f}', flush=True)

    print(f'{"Fast" if fast else "1-lookahead"} teacher, {episodes} games per candidate, '
          f'{max_pieces} pieces per game', flush=True)
    baseline_score = score(BASELINE)
    print(f'Published weights mean score {baseline_score:,.1f}', flush=True)
    ga = pygad.GA(num_generations=generations, initial_population=initial,
                  num_parents_mating=max(2, population // 3), fitness_func=fitness,
                  parent_selection_type='tournament', keep_elitism=1,
                  crossover_type='uniform', mutation_type='random', mutation_num_genes=1,
                  gene_space=[dict(low=0., high=1.) for _ in COEFFICIENTS],
                  on_generation=progress, random_seed=seed)
    ga.run()
    winner = decode(ga.population[np.argmax(ga.last_generation_fitness)])
    if score(winner) <= baseline_score:
        winner = BASELINE
    baseline_eval = evaluate(BASELINE, validation_seeds, max_pieces, fast)
    winner_eval = (baseline_eval if winner == BASELINE else
                   evaluate(winner, validation_seeds, max_pieces, fast))
    result = dict(weights=asdict(winner), baseline_weights=asdict(BASELINE),
                  settings=dict(fast=fast, seed=seed, episodes=episodes,
                                validation_episodes=validation_episodes, max_pieces=max_pieces,
                                generations=generations, population=population),
                  training=dict(baseline_score=baseline_score, winner_score=score(winner)),
                  validation=dict(baseline=baseline_eval, winner=winner_eval))
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Held-out mean score  published {baseline_eval["mean_score"]:,.1f}  '
          f'selected {winner_eval["mean_score"]:,.1f}')
    print(json.dumps(result['weights'], indent=2))
    print(f'Saved {path}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--generations', type=int, default=10, help='Evolution rounds')
    parser.add_argument('--population', type=int, default=12, help='Candidates per generation')
    parser.add_argument('--episodes', type=int, default=5, help='Matched games per candidate')
    parser.add_argument('--validation-episodes', type=int, default=10, help='Held-out games')
    parser.add_argument('--max-pieces', type=int, default=1000, help='Cap per game')
    parser.add_argument('--seed', type=int, default=0, help='First game and genetic algorithm seed')
    parser.add_argument('--fast', action='store_true', help='Optimize the zero-lookahead teacher')
    parser.add_argument('--output', default='heuristic_weights.json', help='Output JSON path')
    return train(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
