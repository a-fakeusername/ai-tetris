import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from stable_baselines3 import PPO

from rl_policy import RotationExplorationPolicy, orientation_entropy
from rl_evaluation import SurvivalEvalCallback
from tetris_game import TetrisGame


class RotationLearningTests(unittest.TestCase):
    def test_entropy_counts_physical_orientations(self):
        observations = torch.zeros(7, 227)
        observations[:, -7:] = torch.eye(7)
        uniform = torch.full((7, 40), 1 / 40)
        expected = torch.tensor([math.log(2), 0, math.log(4), math.log(2),
                                 math.log(2), math.log(4), math.log(4)])
        torch.testing.assert_close(orientation_entropy(uniform, observations), expected)
        # Choosing many columns, or both equivalent horizontal I rotations,
        # must not count as exploring vertical I placements.
        aliases = torch.zeros(7, 40)
        aliases[:, :10] = .05
        aliases[:, 20:30] = .05
        entropy = orientation_entropy(aliases, observations)
        self.assertAlmostEqual(entropy[0].item(), 0, places=6)
        self.assertAlmostEqual(entropy[1].item(), 0)
        self.assertAlmostEqual(entropy[2].item(), math.log(2), places=6)

    def test_entropy_gradient_encourages_unused_orientations(self):
        logits = torch.zeros(1, 40)
        logits[:, :10] = 4
        logits.requires_grad_()
        obs = torch.zeros(1, 227)
        obs[:, -5] = 1  # T has four distinct orientations.
        loss = -orientation_entropy(logits.softmax(-1), obs).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[0, :10].sum().item(), 0)
        self.assertLess(logits.grad[0, 10:20].sum().item(), 0)

    def test_legacy_weights_predictions_and_optimizer_survive_upgrade(self):
        env = TetrisGame(model_type='RL', record_history=False)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'old')
            old = PPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1, device='cpu')
            old.learn(8)
            old.save(path)
            upgraded = PPO.load(path, env=env, device='cpu',
                                policy_class=RotationExplorationPolicy, learning_rate=1e-4)
            for name, value in old.policy.state_dict().items():
                torch.testing.assert_close(value, upgraded.policy.state_dict()[name], rtol=0, atol=0)
            for key, state in old.policy.optimizer.state_dict()['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, upgraded.policy.optimizer.state_dict()['state'][key][name])
            obs, _ = env.reset(seed=3)
            for _ in range(5):
                a, _ = old.predict(obs, deterministic=True)
                b, _ = upgraded.predict(obs, deterministic=True)
                np.testing.assert_array_equal(a, b)
                obs, _, done, _, _ = env.step(int(a))
                if done:
                    obs, _ = env.reset()
            upgraded.learn(8, reset_num_timesteps=False)
            self.assertEqual(upgraded.num_timesteps, 16)
            self.assertEqual(upgraded.policy.optimizer.param_groups[0]['lr'], 1e-4)

    def test_best_checkpoint_rejects_survival_or_line_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            callback = SurvivalEvalCallback(str(Path(directory) / 'candidate'), directory)
            callback.model = MagicMock()
            results = [dict(mean_pieces=p, mean_lines=l) for p, l in [(10, 2), (9, 3), (11, 1), (12, 3)]]
            with patch('rl_evaluation.evaluate_policy', side_effect=results):
                for _ in results:
                    callback._evaluate()
            self.assertEqual(callback.model.save.call_count, 2)
            self.assertEqual(callback.best['mean_pieces'], 12)


if __name__ == '__main__':
    unittest.main()
