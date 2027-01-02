import tempfile
import unittest
from pathlib import Path

import numpy as np

from rl_pretrain import expectimax_scores
from tetris_game import EnvConfig, HeuristicWeights, TetrisGame, get_piece_info
from train_genetic import BASELINE, evaluate, main


class GeneticTests(unittest.TestCase):
    def test_custom_weights_reach_both_search_modes(self):
        game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True))
        self.addCleanup(game.close)
        game.reset(seed=10)
        game.current_piece = get_piece_info('I')
        game.board[-4:, 1:] = 1
        for fast in (False, True):
            scores = expectimax_scores(game, fast=fast, weights=HeuristicWeights(3, 0, 0, 0))
            self.assertAlmostEqual(scores[10], 12)
            self.assertLess(scores[1], scores[10])
            self.assertFalse(np.array_equal(scores, expectimax_scores(game, fast=fast)))

    def test_seeded_training_and_weight_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run' / 'weights.json'
            args = ['--fast', '--population', '4', '--generations', '2', '--episodes', '2',
                    '--validation-episodes', '2', '--max-pieces', '40', '--output', str(path)]
            result = main(args)
            self.assertEqual(result, main(args))
            weights = HeuristicWeights.load(path)
            self.assertEqual(result['validation']['winner'], evaluate(weights, range(2, 4), 40, True))
            self.assertEqual(result['training']['baseline_score'],
                             evaluate(BASELINE, range(2), 40, True)['mean_score'])
            self.assertGreaterEqual(result['training']['winner_score'], result['training']['baseline_score'])
