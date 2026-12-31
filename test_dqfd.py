import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from rl_algorithms import load_agent
from rl_dqfd import DQfD, PrioritizedReplay, margin_loss
from train import main, run_rl


def replay(size, workers=1):
    return PrioritizedReplay(size, spaces.Box(0, 100, (1,)), spaces.Discrete(2),
                             n_envs=workers, device='cpu')


class DQfDTests(unittest.TestCase):
    def test_multistep_ring_workers_and_timeout(self):
        buf = replay(6, 2)
        for i in range(4):
            obs = np.array([[i], [i + 10]])
            buf.add(obs, obs + 1, np.array([0, 1]), [1, 2], [i == 2, i == 2],
                    [{}, {'TimeLimit.truncated': i == 2}])
        # Rows 1,2,0 are in chronological order. Worker 1 bootstraps on timeout.
        ids = np.array([2, 3, 0, 1])
        _, _, _, _, _, rewards, discounts, nxt = buf.transitions(ids, .5)
        np.testing.assert_allclose(rewards, [1.5, 3, 1, 2])
        np.testing.assert_allclose(discounts, [0, .25, .5, .5])
        np.testing.assert_array_equal(nxt[:, 0], [3, 13, 4, 14])
        buf.end_trajectories()
        buf.add(obs, obs, np.array([0, 0]), [99, 99], [False, False], [{}, {}])
        np.testing.assert_allclose(buf.transitions(ids[2:], .5)[5], [1, 2])

    def test_margin_and_protected_replay(self):
        q = torch.tensor([[1., 0.], [.5, 1.]])
        torch.testing.assert_close(margin_loss(q, torch.tensor([0, 0])), torch.tensor([0., 1.3]))
        online, expert = replay(2), replay(1)
        expert.add([42], [43], np.array([1]), 2, True, [{}])
        online.demonstrations.append(expert)
        for i in range(8):
            online.add([i], [i+1], np.array([0]), 1, False, [{}])
        online.priorities.update(np.array([0, 1]), np.array([1., 3.]))
        ids, _ = online.priorities.lookup(np.array([.5, 1., 3.9]))
        np.testing.assert_array_equal(ids, [0, 1, 1])
        batch, _ = online.draw(8, .99, demos_only=True)
        self.assertTrue((batch[0] == 42).all())
        self.assertTrue(batch[-2].all())
        with patch('numpy.random.random', return_value=np.array([.01, .9])):
            mixed, _ = online.draw(2, .99)
        self.assertEqual(mixed[-2].tolist(), [True, False])
        self.assertLess(mixed[-1][1], mixed[-1][0])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            main(['--algorithm', 'dqfd', '--timesteps', '18', '--pretrain-steps', '12',
                  '--pretrain-fast', '--pretrain-exploration', '1', '--pretrain-exploration-growing',
                  '--n-envs', '2', '--n-epochs', '2', '--batch-size', '4', '--buffer-size', '8',
                  '--reward', 'potential', '--eval-interval', '0', '--no-plot', '--save-replay-buffer'])
            name = 'dqfd_pot_18_pre12_fast_explore1_growing'
            meta = json.loads(Path('logs', name, 'run.json').read_text())
            self.assertTrue(meta['pretrain_fast'])
            self.assertEqual(meta['learning_starts'], 0)
            self.assertEqual(meta['demonstration_count'], 12)
            with Path('logs', name, 'pretraining.csv').open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(int(row['samples']), 24)
            self.assertLess(int(row['overall_count']), 24)
            self.assertEqual(row['new_agreement'], row['overall_agreement'])
            self.assertIsNone(meta['pretrain_temperature'])
            model = load_agent('models/' + name)
            self.assertIsInstance(model, DQfD)
            self.assertEqual(model.num_timesteps, 18)
            self.assertEqual(model._n_updates, 6 + 3)
            model.load_replay_buffer('models/' + name + '_replay.pkl')
            self.assertTrue(model.replay_buffer.full)
            self.assertEqual(model.replay_buffer.demonstrations[0].size(), 12)
            demo = model.replay_buffer.demonstrations[0]
            self.assertTrue(demo.expert_mask[0])
            self.assertFalse(demo.expert_mask[-1])
            self.assertTrue(demo.expert_mask.any() and not demo.expert_mask.all())
            batch, samples = model.replay_buffer.draw(32, .99, demos_only=True)
            np.testing.assert_array_equal(batch[-2].numpy(), demo.expert_mask[samples[0][1]])

    def test_missing_demos(self):
        with self.assertRaisesRegex(ValueError, 'pretrain-steps'):
            run_rl(algorithm='dqfd', pretrain_steps=0)
