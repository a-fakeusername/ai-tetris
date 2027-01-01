"""Contracts, learning updates, reload/resume and server parity for experiments."""
import csv
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env

from tetris_game import TetrisGame, EnvConfig, get_piece_info, column_heights
from rl_algorithms import ALGORITHMS, checkpoint_spec, load_agent
from rl_evaluation import evaluate_policy
from train import run_rl
import server


class ModularTests(unittest.TestCase):
    def test_environment_combinations(self):
        for obs, actions, reward, preview in itertools.product(
                ('board', 'features'), ('placement', 'primitive'),
                ('heuristic', 'survival', 'lines', 'potential'), (False, True)):
            with self.subTest(obs=obs, actions=actions, reward=reward, preview=preview):
                config = EnvConfig(observation=obs, actions=actions, reward=reward,
                                   preview=preview, numeric_board=True, max_steps=40)
                env = TetrisGame(model_type='RL', config=config, record_history=False)
                check_env(env)
                first, _ = env.reset(seed=17)
                steps = [env.step(3)[0] for _ in range(4)]
                np.testing.assert_array_equal(first, env.reset(seed=17)[0])
                for expected in steps:
                    np.testing.assert_array_equal(expected, env.step(3)[0])
                env.close()

    def test_numeric_board_and_preview_match_reference(self):
        old = TetrisGame(model_type='RL', record_history=False)
        fast = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True), record_history=False)
        old.reset(seed=2)
        fast.reset(seed=2)
        rng = np.random.default_rng(7)
        for _ in range(500):
            action = int(rng.integers(40))
            a, b = old.step(action), fast.step(action)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])
            if a[2]:
                old.reset()
                fast.reset()
        preview = TetrisGame(model_type='RL', config=EnvConfig(preview=True))
        upcoming = preview.next_piece
        preview.step(5)
        self.assertEqual(preview.current_piece['type'], upcoming)

    def test_primitive_no_waiting_reward_and_no_double_lock(self):
        env = TetrisGame(model_type='RL', config=EnvConfig(actions='primitive', max_steps=3))
        self.assertEqual(env.step(7)[1], 0)
        self.assertEqual(env.pieces, 0)
        env.step(3)
        self.assertEqual(env.pieces, 1)
        self.assertEqual(env.current_piece['y'], 0)
        _, _, terminated, truncated, _ = env.step(7)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(7)
        env.reset()
        env.current_piece = get_piece_info('O')
        clone = env.clone()
        env.step(4)
        self.assertEqual(clone.current_piece['y'], 0)

    def test_potential_discounted_sum_and_terminal_zero(self):
        env = TetrisGame(model_type='RL', config=EnvConfig(reward='potential'))
        env.reset(seed=3)
        initial_cost = env._rl_board_cost(env.board, column_heights(env.board))
        shaped, base, discount = 0., 0., 1.
        for _ in range(40):
            before = env.lines_cleared
            _, reward, done, _, _ = env.step(0)
            shaped += discount * reward
            base += discount * [0, 1, 2.5, 4.5, 8][env.lines_cleared - before]
            discount *= env.config.gamma
            if done:
                break
        self.assertTrue(done)
        self.assertAlmostEqual(shaped, base + initial_cost, places=6)

    def test_algorithms_update_reload_resume_and_visualize(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                for algorithm in ALGORITHMS:
                    with self.subTest(algorithm=algorithm):
                        path = str(Path(directory) / algorithm)
                        config = EnvConfig(observation='features', preview=True,
                                           actions='primitive' if algorithm == 'a2c' else 'placement',
                                           numeric_board=True, max_steps=100)
                        before = {}
                        cls = ALGORITHMS[algorithm]
                        off_policy = algorithm in ('dqn', 'dqfd')
                        original_learn = cls.learn

                        def capture(model, *args, **kwargs):
                            before.update({k: v.clone() for k, v in model.policy.state_dict().items()})
                            return original_learn(model, *args, **kwargs)

                        with patch.object(cls, 'learn', capture):
                            model = run_rl(algorithm=algorithm, env_config=config, n_envs=1,
                                           total_timesteps=128, n_steps=16, batch_size=16, n_epochs=1,
                                           buffer_size=256, learning_starts=16, eval_interval=64, log_interval=50,
                                           eval_episodes=2, eval_max_pieces=20,
                                           output_file=path, log_dir=str(Path(directory) / algorithm / 'logs'),
                                           pretrain_steps=32 if algorithm == 'dqfd' else 0,
                                           plot=False, save_replay_buffer=off_policy)
                        with (Path(directory) / algorithm / 'logs' / 'progress.csv').open() as progress:
                            self.assertEqual([int(row['time/total_timesteps']) for row in csv.DictReader(progress)],
                                             [50, 100, 128])
                        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.policy.state_dict().items()))
                        self.assertTrue(all(torch.isfinite(v).all() for v in model.policy.state_dict().values()))
                        self.assertEqual(checkpoint_spec(path)['env'], config.to_dict())
                        loaded = load_agent(path)
                        env = TetrisGame(model_type='RL', config=config)
                        obs, _ = env.reset(seed=2)
                        self.assertEqual(int(model.predict(obs, deterministic=True)[0]),
                                         int(loaded.predict(obs, deterministic=True)[0]))
                        result = evaluate_policy(loaded, episodes=2, max_pieces=20)
                        self.assertEqual(result, evaluate_policy(loaded, episodes=2, max_pieces=20))
                        resumed = run_rl(model_file=path, total_timesteps=32, n_envs=1,
                                         learning_starts=16, output_file=path + '_resumed',
                                         log_dir=str(Path(directory) / algorithm / 'resume'),
                                         eval_interval=0, log_interval=40, plot=False,
                                         replay_buffer=path + '_replay.pkl' if off_policy else None)
                        self.assertGreater(resumed.num_timesteps, model.num_timesteps)
                        with (Path(directory) / algorithm / 'resume' / 'progress.csv').open() as progress:
                            self.assertEqual([int(row['time/total_timesteps']) for row in csv.DictReader(progress)],
                                             [160])
                        with self.assertRaisesRegex(ValueError, 'environment semantics'):
                            changed = config.to_dict() | {'reward': 'lines'}
                            run_rl(model_file=path, env_config=changed, plot=False)
                        if off_policy:
                            with self.assertRaisesRegex(ValueError, 'Replay buffer must match'):
                                run_rl(model_file=path, replay_buffer=path + '_replay.pkl', n_envs=2,
                                       output_file=path + '_invalid',
                                       log_dir=str(Path(directory) / 'invalid'), plot=False)
                        with patch.object(server, 'model_catalog', [path]), patch.object(
                                server, 'MODEL_TYPE', 'RL'), patch.object(server.socketio, 'start_background_task'):
                            client = server.socketio.test_client(server.app)
                            sid = next(iter(server.game_states))
                            try:
                                client.emit('player_action', {'action': 'select_model', 'model_id': 0})
                                game = server.game_states[sid]
                                self.assertEqual(game.mode, 'bot')
                                self.assertEqual(game.config, config)
                                game.reset(seed=2)
                                self.assertEqual(int(server.rl_models[sid].predict(game._get_obs(), deterministic=True)[0]),
                                                 int(loaded.predict(obs, deterministic=True)[0]))
                                self.assertEqual(server.client_state(game)['algorithm'], algorithm)
                                client.emit('player_action', {'action': 'select_model', 'model_id': 99})
                                self.assertIs(server.game_states[sid], game)
                                self.assertEqual(game.mode, 'bot')
                                self.assertEqual(game.config, config)
                            finally:
                                client.disconnect()
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
