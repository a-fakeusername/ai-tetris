import csv
import io
import json
from contextlib import chdir
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rl_algorithms import load_agent
from rl_pretrain import (AgreementLog, BITS, drops, expectimax_action, expectimax_scores,
                         placements, soft_targets, pretrain_action, exploration_schedule, heuristic_scores)
from tetris_game import EnvConfig, PIECE_ORDER, TetrisGame, get_piece_info
from train import format_steps, main, parse_args, run_paths, run_rl


def reference_score(game, first_clear=0):
    occupied = game.board != 0
    h = np.where(occupied.any(axis=0), 20 - occupied.argmax(axis=0), 0)
    holes = (np.maximum.accumulate(occupied, axis=0) & ~occupied).sum()
    bonuses = [0, 1, 2.5, 4.5, 8]
    return (bonuses[first_clear] + bonuses[game.lines_cleared - first_clear] - .510066 * h.sum()
            - .356630 * holes - .184483 * np.abs(np.diff(h)).sum())


class PretrainTests(unittest.TestCase):
    def test_marginal_accuracy_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp, patch('train.display_stat_history'), \
                patch('matplotlib.pyplot.show') as show:
            self.addCleanup(plt.close, 'all')
            options = dict(total_timesteps=8, n_envs=1, n_steps=8, batch_size=4, n_epochs=1,
                           eval_interval=0, log_dir=tmp, output_file=str(Path(tmp) / 'model'),
                           log_interval=5, pretrain_fast=True)
            run_rl(**options, pretrain_steps=12)
            show.assert_called_once()
            with Path(tmp, 'pretraining.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            line = plt.gca().lines[0]
            np.testing.assert_array_equal(line.get_xdata(), [5, 10, 12])
            np.testing.assert_allclose(line.get_ydata(), [float(r['new_agreement']) for r in rows])
            show.reset_mock()
            run_rl(**options, pretrain_steps=0)
            run_rl(**options, pretrain_steps=12, plot=False)
            show.assert_not_called()

    def test_search_bonuses_are_per_drop(self):
        empty = np.zeros((1, 10), dtype=np.int32)
        self.assertEqual(heuristic_scores(empty, 2, 20)[0], 2.5)
        self.assertEqual(heuristic_scores(empty, 1, 20, previous_clears=1)[0], 2)
        self.assertEqual(heuristic_scores(empty, 4, 80, previous_clears=4)[0], 16)

    def test_agreement_windows(self):
        stream = io.StringIO()
        log = AgreementLog(stream, interval=3, total=7)
        log.add(torch.tensor([True, False, True, True]))
        log.add(torch.tensor([True, True, False]))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([int(r['samples']) for r in rows], [3, 6, 7])
        self.assertEqual([float(r['new_agreement']) for r in rows], [2/3, 1., 0.])
        self.assertEqual([float(r['overall_agreement']) for r in rows], [2/3, 5/6, 5/7])

    def test_agreement_skips_nonexpert_samples(self):
        stream = io.StringIO()
        log = AgreementLog(stream, interval=2, total=4)
        log.add(torch.tensor([True, False, True, False]), torch.tensor([False, False, True, False]))
        first, last = csv.DictReader(io.StringIO(stream.getvalue()))
        self.assertEqual(first['new_agreement'], '')
        self.assertEqual(first['overall_agreement'], '')
        self.assertEqual(last['overall_count'], '1')
        self.assertEqual(float(last['new_agreement']), 1.)

    def test_growing_exploration(self):
        np.testing.assert_allclose(list(exploration_schedule(5, .2, True)), [0, .05, .1, .15, .2])
        self.assertEqual(list(exploration_schedule(1, .2, True)), [0])
        self.assertEqual(list(exploration_schedule(5, .2, False)), [.2] * 5)
        self.assertEqual(list(exploration_schedule(5, 0, True)), [0] * 5)
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            model, logs = run_paths('ppo', 1000, 10, pretrain_exploration_growing=True)
            self.assertEqual(Path(model), Path('models/ppo_1k_pre10'))
            self.assertEqual(Path(logs), Path('logs/ppo_1k_pre10'))

    def test_exploration(self):
        scores = np.array([3., -np.inf, 7., -np.inf])
        rng = np.random.default_rng(5)
        self.assertEqual(pretrain_action(scores, 0, rng), (2, True))
        draws = [pretrain_action(scores, 1, rng) for _ in range(30)]
        self.assertEqual(set(draws), {(0, False), (2, False)})
        repeat = np.random.default_rng(5)
        self.assertEqual(draws, [pretrain_action(scores, 1, repeat) for _ in range(30)])
        np.testing.assert_array_equal(scores, [3., -np.inf, 7., -np.inf])
        for invalid in (-.1, 1.01, float('nan')):
            with self.assertRaisesRegex(ValueError, 'exploration'):
                run_rl(pretrain_exploration=invalid)
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            model, _ = run_paths('ppo', 1000, 0, None, None, pretrain_exploration=.2)
            self.assertEqual(Path(model), Path('models/ppo_1k'))

    def test_soft_targets(self):
        scores = torch.tensor([[1001., 1000., -torch.inf], [0., 0., -torch.inf]])
        targets = soft_targets(scores, 1.)
        torch.testing.assert_close(targets, torch.tensor([[.7310586, .2689414, 0.], [.5, .5, 0.]]))
        self.assertGreater(soft_targets(scores, .5)[0, 0], targets[0, 0])

        game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True))
        game.reset(seed=1)
        game.current_piece = get_piece_info('O')
        game.board[:, 0] = 1
        values = expectimax_scores(game)
        self.assertEqual(values.shape, (40,))
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(values)), np.arange(1, 9))
        game.board[0, :] = 1
        terminal = soft_targets(torch.tensor(expectimax_scores(game)), 1.)
        self.assertTrue(torch.isfinite(terminal).all())
        self.assertAlmostEqual(terminal.sum().item(), 1.)
        game.close()

    def test_default_run_paths(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            args = ['--timesteps', '1500', '--pretrain-steps', '6', '--n-envs', '1',
                    '--buffer-size', '32', '--eval-episodes', '1', '--eval-max-pieces', '2',
                    '--pretrain-temperature', '0.5', '--pretrain-exploration', '0.1',
                    '--pretrain-exploration-growing', '--save-replay-buffer', '--no-plot']
            name = 'dqn_pot_1.5k_pre6_temp0.5_explore0.1_growing'
            with patch('rl_pretrain.pretrain_action', wraps=pretrain_action) as choose:
                main(args + ['--algorithm', 'dqn', '--reward', 'potential', '--max-steps', '2'])
            np.testing.assert_allclose([call.args[1] for call in choose.call_args_list], np.linspace(0, .1, 6))
            main(args + ['--model-file', f'models/{name}.zip'])
            for stem in (name, name + '_2'):
                for suffix in ('.zip', '_best.zip', '_replay.pkl'):
                    self.assertTrue(Path('models', stem + suffix).is_file())
                metadata = json.loads(Path('logs', stem, 'run.json').read_text())
                self.assertEqual(metadata['pretrain_exploration'], .1)
                self.assertTrue(metadata['pretrain_exploration_growing'])
                self.assertEqual(Path(metadata['output_file']), Path('models', stem))

    def test_nested_run_name(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            args = ['--name', '12-30/trial.5', '--algorithm', 'dqn', '--n-envs', '1',
                    '--timesteps', '8', '--pretrain-steps', '4', '--batch-size', '4',
                    '--buffer-size', '16', '--eval-episodes', '1', '--eval-max-pieces', '2',
                    '--save-replay-buffer', '--no-plot']
            for name in ('12-30/trial.5', '12-30/trial.5_2'):
                main(args)
                for suffix in ('.zip', '_best.zip', '_replay.pkl'):
                    self.assertTrue(Path('models', name + suffix).is_file())
                for log in ('progress.csv', 'pretraining.csv', 'evaluation.jsonl', '0.monitor.csv'):
                    self.assertTrue(Path('logs', name, log).is_file())
                meta = json.loads(Path('logs', name, 'run.json').read_text())
                self.assertEqual(meta['name'], name)
                self.assertEqual(Path(meta['output_file']), Path('models', name))

    def test_folder_only_and_path_validation(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for name in ('', '.', '../outside', '/absolute', 'C:/outside', r'a\..\b'):
                with self.assertRaisesRegex(ValueError, '--name'):
                    run_paths('ppo', 10, 0, name=name)
            with self.assertRaisesRegex(ValueError, '--name'):
                run_paths('ppo', 10, 0, name='custom', log_dir='elsewhere')
            for label in ('12-30/experiments/', r'12-30\experiments\ppo_10M_pre1M.zip'):
                model, logs = run_paths('ppo', 10000000, 1000000, name=label)
                stem = '12-30/experiments/ppo_10M_pre1M' + ('' if label.endswith('/') else '_2')
                self.assertEqual(Path(model), Path('models', stem))
                self.assertEqual(Path(logs), Path('logs', stem))

    def test_temperature_names(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for algorithm, steps, temp, stem in [
                ('ppo', 1000, 1., 'ppo_1M_pre1k'),
                ('a2c', 1000, 2., 'a2c_1M_pre1k_temp2'),
                ('dqn', 0, .5, 'dqn_1M'),
                ('dqfd', 1000, .5, 'dqfd_1M_pre1k'),
            ]:
                model, logs = run_paths(algorithm, 1000000, steps, None, None, pretrain_temperature=temp)
                self.assertEqual(Path(model), Path('models', stem))
                self.assertEqual(Path(logs), Path('logs', stem))

    def test_step_names(self):
        for count, label in [(0, '0'), (999, '999'), (1000, '1k'), (100000, '100k'),
                             (1000000, '1M'), (1500000, '1.5M'), (1000001, '1.000001M')]:
            self.assertEqual(format_steps(count), label)

    def test_path_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for reward, stem in [('survival', 'dqn_1M'), ('potential', 'dqn_pot_1M')]:
                model, logs = run_paths('dqn', 1000000, 0, None, None, reward=reward)
                self.assertEqual(Path(model), Path('models', stem))
                self.assertEqual(Path(logs), Path('logs', stem))
            model, logs = run_paths('ppo', 40, 0, 'custom', None)
            self.assertEqual(model, 'custom')
            self.assertEqual(Path(logs), Path('logs/ppo_40'))
            model, logs = run_paths('a2c', 1000000, 30000, None, 'custom_logs')
            self.assertEqual(Path(model), Path('models/a2c_1M_pre30k'))
            self.assertEqual(logs, 'custom_logs')

    def test_fast_immediate_scores(self):
        game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True, preview=True))
        self.addCleanup(game.close)
        for piece in PIECE_ORDER:
            game.reset(seed=8)
            game.current_piece = get_piece_info(piece)
            game.board[-4:, :9] = 1
            game.board[-5, 3] = 1
            before = game.rng.getstate()
            with patch('rl_pretrain.drops', wraps=drops) as search:
                scores = expectimax_scores(game, fast=True)
                self.assertEqual(search.call_count, 1)
            self.assertEqual(game.rng.getstate(), before)
            expected = np.full(40, -np.inf)
            for action in placements((piece,))[0]:
                child = game.clone()
                child.step(int(action))
                expected[action] = reference_score(child)
            np.testing.assert_allclose(scores, expected)

    def test_fast_name(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            model, logs = run_paths('ppo', 10000000, 1000000, name='12-30/',
                                    pretrain_fast=True, pretrain_temperature=.5, pretrain_exploration=.1)
            stem = '12-30/ppo_10M_pre1M_fast_temp0.5_explore0.1'
            self.assertEqual(Path(model), Path('models', stem))
            self.assertEqual(Path(logs), Path('logs', stem))
            model, _ = run_paths('ppo', 1000, 0, pretrain_fast=True)
            self.assertEqual(Path(model), Path('models/ppo_1k'))

    def test_expected_best_response(self):
        # Independently score the tree with actual environment steps.
        game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True))
        game.reset(seed=8)
        game.current_piece = get_piece_info('O')
        game.board[-2:, :6] = 1
        game.board[-1, 7] = 1
        state = game.rng.getstate()
        scores = []
        for action in range(9):
            child = game.clone()
            child.step(action)
            best = []
            for piece in PIECE_ORDER:
                values = []
                for reply in placements((piece,))[0]:
                    leaf = child.clone()
                    leaf.current_piece = get_piece_info(piece)
                    leaf.step(int(reply))
                    values.append(reference_score(leaf, child.lines_cleared))
                best.append(max(values))
            scores.append(np.mean(best))
        self.assertAlmostEqual(scores[expectimax_action(game)], max(scores))
        self.assertEqual(state, game.rng.getstate())
        game.close()

    def test_search_physics(self):
        game = TetrisGame(model_type='RL', config=EnvConfig(numeric_board=True))
        for piece in PIECE_ORDER:
            game.reset(seed=7)
            game.board[-4:, :9] = 1
            game.board[-5, 3] = 1
            board = game.board.copy()
            actions = placements((piece,))[0]
            children, counts, lost = drops((BITS @ board)[None], (piece,))
            for i, action in enumerate(actions):
                game.reset(seed=7)
                game.board[:] = board
                game.current_piece = get_piece_info(piece)
                game.step(int(action))
                self.assertFalse(lost[0, i])
                self.assertEqual(counts[0, i], game.lines_cleared)
                np.testing.assert_array_equal(children[0, i], BITS @ (game.board != 0))
        game.close()

    def test_independent_budgets(self):
        for algorithm in ('dqn', 'ppo', 'a2c'):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as tmp:
                path = str(Path(tmp) / 'model')
                with patch('rl_pretrain.expectimax_scores', wraps=expectimax_scores) as expert:
                    model = run_rl(algorithm=algorithm, total_timesteps=28, pretrain_steps=32, pretrain_fast=True,
                                   n_envs=2, n_steps=8, batch_size=4, n_epochs=1,
                                   buffer_size=100, learning_starts=0, eval_interval=0,
                                   log_dir=tmp, output_file=path, plot=False, log_interval=13,
                                   env_config=EnvConfig(preview=algorithm=='a2c', max_steps=5))
                self.assertEqual(expert.call_count, 32)
                self.assertTrue(all(call.kwargs['fast'] for call in expert.call_args_list))
                with Path(tmp, 'pretraining.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([int(r['new_count']) for r in rows], [13, 13, 6])
                self.assertEqual(sum(int(r['new_matches']) for r in rows), int(rows[-1]['overall_matches']))
                self.assertEqual(model.num_timesteps, 28)
                self.assertGreater(model._n_updates, 0)
                metadata = json.loads(Path(tmp, 'run.json').read_text())
                self.assertEqual(metadata['rl_steps'], 28)
                self.assertEqual(metadata['pretrain_steps'], 32)
                self.assertEqual(metadata['net_arch'], [256, 256])
                self.assertEqual(metadata['pretrain_temperature'], 1.)
                saved = load_agent(path)
                self.assertEqual(saved.policy.net_arch, [256, 256])
                self.assertEqual(saved.num_timesteps, 28)
                if algorithm == 'dqn':
                    self.assertEqual(model.replay_buffer.size(), 14)
                    self.assertEqual(saved.train_freq.frequency, 4)
                else:
                    self.assertEqual(saved.n_steps, 8)

    def test_options(self):
        self.assertEqual(parse_args(['--pretrain-temperature', '.25']).pretrain_temperature, .25)
        for temperature in (0, -1, float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'temperature'):
                run_rl(pretrain_temperature=temperature)
        self.assertIsNone(parse_args([]).pretrain_steps)
        self.assertEqual(parse_args(['--pretrain-steps', '30']).pretrain_steps, 30)
        for steps in (-1, 1.5, float('nan')):
            with self.assertRaises(ValueError):
                run_rl(pretrain_steps=steps)
        with self.assertRaisesRegex(ValueError, 'placement'):
            run_rl(pretrain_steps=30, env_config=EnvConfig(actions='primitive'))
