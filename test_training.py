"""Run with python -m unittest -v test_training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env as check_gym_env
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from tetris_game import (
    EnvConfig, TetrisGame, TETROMINOES, clear_lines, column_heights, count_holes,
    get_piece_info, is_valid_position,
)
from train import display_stat_history, run_rl


def reference_features(board):
    heights, holes = [], 0
    for column in board.T:
        filled = np.flatnonzero(column != 0)
        heights.append(20 - int(filled[0]) if filled.size else 0)
        seen = False
        for cell in column:
            if cell != 0:
                seen = True
            elif seen:
                holes += 1
    return np.array(heights), holes


class TrainingTests(unittest.TestCase):
    def test_environment_contract_and_seeding(self):
        env = TetrisGame(model_type='RL', record_history=False)
        check_env(env)
        check_gym_env(env, skip_render_check=True)
        first, _ = env.reset(seed=42)
        sequence = [env.step(5)[0].copy() for _ in range(5)]
        np.testing.assert_array_equal(first, env.reset(seed=42)[0])
        for expected in sequence:
            np.testing.assert_array_equal(expected, env.step(5)[0])

    def test_features_and_collision_match_reference(self):
        rng = np.random.default_rng(12)
        for _ in range(100):
            board = np.zeros((20, 10), dtype=object)
            board[rng.random((20, 10)) < .3] = '#00FFFF'
            heights, holes = reference_features(board)
            np.testing.assert_array_equal(column_heights(board), heights)
            self.assertEqual(count_holes(board), holes)
            for kind, data in TETROMINOES.items():
                piece = get_piece_info(kind)
                piece['x'], piece['y'] = int(rng.integers(-4, 11)), int(rng.integers(-2, 21))
                for rotation, shape in enumerate(data['rotations']):
                    expected = all(
                        0 <= piece['y'] + r < 20 and 0 <= piece['x'] + c < 10
                        and board[piece['y'] + r, piece['x'] + c] == 0
                        for r, row in enumerate(shape) for c, cell in enumerate(row) if cell
                    )
                    self.assertEqual(is_valid_position(board, piece, rotation_offset=rotation), expected)

    def test_line_clears_and_clone(self):
        for count in range(5):
            board = np.zeros((20, 10), dtype=object)
            if count:
                board[-count:] = '#00FFFF'
            board[4, 2] = '#FF0000'
            result, cleared = clear_lines(board)
            self.assertEqual(cleared, count)
            self.assertEqual(result[4 + count, 2], '#FF0000')
            self.assertEqual(np.count_nonzero(result), 1)
        env = TetrisGame(model_type='HEURISTIC')
        clone = env.clone()
        clone.step([0, 5])
        self.assertEqual(np.count_nonzero(env.board), 0)
        self.assertGreater(np.count_nonzero(clone.board), 0)

    def test_default_rewards(self):
        teacher = TetrisGame(model_type='HEURISTIC', record_history=False)
        teacher.current_piece = get_piece_info('O')
        _, score, *_ = teacher.step([0, 5])
        self.assertAlmostEqual(score, -.510066 * 4 - .184483 * 4)

        env = TetrisGame(seed=9, model_type='RL', record_history=False)
        self.assertEqual(env.config.reward, 'heuristic')
        env.board[-1, 0] = 1
        env.current_piece = get_piece_info('I')
        _, reward, *_ = env.step(0)
        # Three new holes and one extra unit of bumpiness.
        self.assertAlmostEqual(reward, 1 - .15 * 3 - .03)
        env.reset()
        env.board[-4:] = 1
        env.board[-4:, 4] = 0
        env.current_piece = get_piece_info('I')
        _, reward, *_ = env.step(14)
        self.assertAlmostEqual(reward, 1 + 8 + .03 * 8)

    def test_line_bonuses_and_game_points(self):
        env = TetrisGame(model_type='RL', config=EnvConfig(reward='lines'), record_history=False)
        for count, bonus, points in [(0, 0, 0), (1, 1, 40), (2, 2.5, 100),
                                     (3, 4.5, 300), (4, 8, 1200)]:
            env.reset()
            if count:
                env.board[-count:] = 1
                env.board[-count:, 4] = 0
            env.current_piece = get_piece_info('I')
            _, reward, *_ = env.step(14)
            self.assertEqual(reward, bonus)
            self.assertEqual(env.score, points)

    def test_rollout_rewards(self):
        env = TetrisGame(seed=9, model_type='RL', record_history=False,
                         config=EnvConfig(reward='survival'))
        env.board[-4:] = '#00FFFF'
        env.board[-4:, 4] = 0
        env.current_piece = get_piece_info('I')
        old_heights, old_holes = reference_features(env.board)
        old_cost = .05 * old_heights.sum() + .5 * old_holes + .05 * np.abs(np.diff(old_heights)).sum()
        obs, reward, done, _, _ = env.step(14)
        self.assertEqual(env.lines_cleared, 4)
        self.assertAlmostEqual(reward, 9 + min(.5, old_cost))
        self.assertFalse(done)
        env.reset(seed=9)
        rng = np.random.default_rng(3)
        episodes = 0
        for _ in range(2000):
            before = env.lines_cleared
            old_heights, old_holes = reference_features(env.board)
            old_cost = .05 * old_heights.sum() + .5 * old_holes + .05 * np.abs(np.diff(old_heights)).sum()
            obs, reward, done, truncated, info = env.step(int(rng.integers(40)))
            heights, holes = reference_features(env.board)
            improvement = old_cost - (.05 * heights.sum() + .5 * holes + .05 * np.abs(np.diff(heights)).sum())
            bonus = [0, 1, 2.5, 4.5, 8][env.lines_cleared - before]
            expected = (-5 if done else 1 + np.clip(improvement, -.5, .5)) + bonus
            self.assertAlmostEqual(reward, expected)
            if not done:
                self.assertGreaterEqual(reward, .5)
            np.testing.assert_array_equal(obs[:200], (env.board != 0).ravel())
            np.testing.assert_allclose(obs[200:210], heights / 20)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertFalse(truncated)
            if done:
                episodes += 1
                env.reset()
        self.assertGreater(episodes, 0)

    def test_survival_beats_intentional_top_out(self):
        def position():
            env = TetrisGame(model_type='RL', record_history=False)
            env.board[:, 0] = '#00FFFF'
            env.current_piece = get_piece_info('O')
            return env

        suicide = position()
        _, death_reward, done, _, _ = suicide.step(0)
        self.assertTrue(done)
        self.assertEqual(death_reward, -5)
        self.assertEqual(suicide.pieces, 0)

        survivor = position()
        _, safe_reward, done, _, info = survivor.step(8)
        self.assertFalse(done)
        self.assertGreaterEqual(safe_reward, .5)
        self.assertEqual(info['pieces'], 1)
        # Even surviving once and then deliberately dying beats immediate death.
        survivor.current_piece = get_piece_info('O')
        _, delayed_death, done, _, _ = survivor.step(0)
        self.assertTrue(done)
        self.assertGreater(safe_reward + .995 * delayed_death, death_reward)

    def test_joint_placements_and_hidden_holes(self):
        env = TetrisGame(model_type='RL', record_history=False)
        for kind in TETROMINOES:
            for action in range(40):
                env.reset(seed=1)
                env.current_piece = get_piece_info(kind)
                env.step(action)
                self.assertEqual(env.pieces, 1)
                self.assertEqual(np.count_nonzero(env.board), 4)
        env.reset()
        env.board[-3:, 0] = '#00FFFF'
        full = env._get_obs()
        env.board[-2, 0] = 0
        hole = env._get_obs()
        np.testing.assert_array_equal(full[200:210], hole[200:210])
        self.assertFalse(np.array_equal(full, hole))

    def test_training_save_reload_resume_and_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'model')
            before = {}
            original_learn = PPO.learn

            def capture(model, *args, **kwargs):
                before.update({key: value.clone() for key, value in model.policy.state_dict().items()})
                return original_learn(model, *args, **kwargs)

            with patch.object(PPO, 'learn', capture):
                model = run_rl(total_timesteps=256, n_steps=64, n_epochs=2,
                               log_dir=directory, output_file=path, plot=False)
            self.assertEqual(model.num_timesteps, 256)
            self.assertTrue(any(not torch.equal(before[key], value) for key, value in model.policy.state_dict().items()))
            self.assertTrue(all(torch.isfinite(value).all() for value in model.policy.state_dict().values()))
            loaded = PPO.load(path, device='cpu')
            obs, _ = TetrisGame(model_type='RL').reset(seed=7)
            np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], loaded.predict(obs, deterministic=True)[0])
            resumed = run_rl(model_file=path, total_timesteps=256,
                             log_dir=directory, output_file=path, plot=False)
            self.assertEqual(resumed.num_timesteps, 512)
            self.assertGreater(resumed._n_updates, model._n_updates)
            import matplotlib
            matplotlib.use('Agg')
            with patch('matplotlib.pyplot.show'):
                display_stat_history(directory)
            import matplotlib.pyplot as plt
            plt.close('all')

    def test_single_and_subprocess_training(self):
        with tempfile.TemporaryDirectory() as directory:
            for backend, count in [('dummy', 1), ('subproc', 2)]:
                model = run_rl(total_timesteps=128, n_envs=count, vec_env=backend,
                               n_steps=64, batch_size=64, n_epochs=1,
                               log_dir=directory, output_file=str(Path(directory) / backend), plot=False)
                self.assertGreaterEqual(model.num_timesteps, 128)


if __name__ == '__main__':
    unittest.main()
