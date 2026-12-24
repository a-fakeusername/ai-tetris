"""Socket.IO integration checks: python -m unittest -v test_server."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stable_baselines3 import PPO
import server
from tetris_game import TetrisGame


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tasks = patch.object(server.socketio, 'start_background_task')
        self.tasks.start()
        self.model_type = patch.object(server, 'MODEL_TYPE', 'RL')
        self.model_type.start()
        self.client = server.socketio.test_client(server.app)
        self.sid = next(iter(server.game_states))
        self.game = server.game_states[self.sid]

    def tearDown(self):
        if self.client.is_connected():
            self.client.disconnect()
        self.tasks.stop()
        self.model_type.stop()

    def state(self):
        packets = self.client.get_received()
        return [p['args'][0] for p in packets if p['name'] == 'game_update'][-1]

    def test_player_state_restart_and_cleanup(self):
        state = self.state()
        json.dumps(state)
        self.assertEqual(len(state['board']), 20)
        self.assertEqual(len(state['board'][0]), 10)
        self.assertEqual(state['mode'], 'player')
        x = state['current_piece']['x']
        self.client.emit('player_action', {'action': 'move_left'})
        self.assertEqual(self.state()['current_piece']['x'], x - 1)
        self.client.emit('player_action', {'action': 'hard_drop'})
        self.assertTrue(any(any(row) for row in self.state()['board']))
        self.client.emit('player_action', {'action': 'restart'})
        self.assertFalse(any(any(row) for row in self.state()['board']))
        self.client.disconnect()
        for mapping in (server.game_states, server.rl_models, server.state_locks, server.background_tasks):
            self.assertNotIn(self.sid, mapping)

    def test_new_checkpoint_bot_step_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'ppo')
            model = PPO('MlpPolicy', self.game, n_steps=8, batch_size=8, device='cpu')
            model.save(path)
            with patch.object(server, 'model_file', path):
                self.client.emit('player_action', {'action': 'change_mode', 'mode': 'bot'})
            self.assertEqual(self.state()['mode'], 'bot')
            self.assertEqual(server.rl_models[self.sid].observation_space.shape, (227,))
            lock = server.state_locks[self.sid]
            def after_tick(delay):
                self.assertEqual(self.game.pieces, 1)
                self.assertEqual(self.state()['mode'], 'bot')
                self.client.emit('player_action', {'action': 'restart'})
                self.assertEqual(self.game.pieces, 0)
                self.client.disconnect()
            with patch.object(server.socketio, 'sleep', side_effect=after_tick):
                server.game_loop_task(self.sid, self.game, lock)

    def test_bad_checkpoint_and_game_over_disconnect(self):
        self.client.get_received()
        with patch.object(server.PPO, 'load', side_effect=ValueError('Observation spaces do not match')):
            self.client.emit('player_action', {'action': 'change_mode', 'mode': 'bot'})
        packets = self.client.get_received()
        self.assertTrue(any(p['name'] == 'game_error' for p in packets))
        self.assertEqual(self.game.mode, 'player')
        self.game.game_active = False
        lock = server.state_locks[self.sid]
        with patch.object(server.socketio, 'sleep', side_effect=lambda delay: self.client.disconnect()):
            server.game_loop_task(self.sid, self.game, lock)


if __name__ == '__main__':
    unittest.main()
