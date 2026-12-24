from threading import Lock
from flask import Flask, request
from flask_socketio import SocketIO, emit, join_room, leave_room
from flask_cors import CORS
import os
import argparse
from pathlib import Path
from zipfile import BadZipFile
from tetris_game import TetrisGame, EnvConfig, POSSIBLE_ACTIONS
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from rl_algorithms import checkpoint_spec, load_agent

app = Flask(__name__)
ORIGINS = ["http://localhost:5173", "http://localhost:8080"]
CORS(app, resources={r"/*": {"origins": ORIGINS}})
socketio = SocketIO(app, cors_allowed_origins=ORIGINS)

model_file = "ppo_tetris_custom_net"
SIMULATION_DELAY = .1
MODEL_TYPE = os.environ.get("MODEL", "RL")
game_states: dict[str, TetrisGame] = {}
rl_models: dict[str, BaseAlgorithm] = {}
weights = None
state_locks = {}
background_tasks = {}
model_catalog = []
selected_models = {}


def available_models():
    return model_catalog or [model_file]


def activate_model(game, sid, index):
    paths = available_models()
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(paths):
        raise ValueError('Invalid checkpoint selection')
    path = paths[index]
    spec = checkpoint_spec(path)
    config = EnvConfig(**spec['env'])
    candidate = TetrisGame(sid, model_type='RL', config=config, record_history=False)
    try:
        model = load_agent(path, env=candidate)
    finally:
        candidate.close()
    # Preserve the object referenced by this connection's running worker.
    game.__init__(sid, model_type='RL', record_history=False, config=config)
    rl_models[sid] = model
    selected_models[sid] = index


def client_state(game):
    """Snapshot the board as JSON arrays while retaining Vue's color strings."""
    state = game.get_state()
    state['board'] = state['board'].tolist()
    state['mode'] = game.mode
    state['models'] = [dict(id=i, name=Path(path).stem) for i, path in enumerate(available_models())]
    state['selected_model'] = selected_models.get(game.sid, 0)
    model = rl_models.get(game.sid)
    state['algorithm'] = getattr(model, 'tetris_spec', {}).get('algorithm')
    state['observation'] = game.config.observation
    state['actions'] = game.config.actions
    state['reward_mode'] = game.config.reward
    return state


def emit_game_update(game, sid):
    socketio.emit('game_update', client_state(game), room=sid)


def game_loop_task(sid, game, lock):
    """One worker per connection, parked at game over until restart/disconnect."""
    try:
        while True:
            with lock:
                if game_states.get(sid) is not game:
                    return
                state = None
                delay = SIMULATION_DELAY
                if game.game_active:
                    if game.mode == 'bot':
                        if game.model_type == 'RL':
                            action, _ = rl_models[sid].predict(game._get_obs(), deterministic=True)
                            game.step(int(action))
                        else:
                            game.step(game.heuristic_move())
                    else:
                        game.game_step()
                        delay = game.fall_delay
                    state = client_state(game)
            if state is not None:
                socketio.emit('game_update', state, room=sid)
            socketio.sleep(delay)
    finally:
        if game_states.get(sid) is game:
            background_tasks.pop(sid, None)


@socketio.on('connect')
def handle_connect():
    sid = request.sid
    lock = Lock()
    kwargs = dict(model_type=MODEL_TYPE, record_history=False)
    if weights is not None:
        kwargs['weights'] = weights
    game = TetrisGame(sid, **kwargs)
    state_locks[sid] = lock
    game_states[sid] = game
    join_room(sid)
    emit_game_update(game, sid)
    background_tasks[sid] = socketio.start_background_task(game_loop_task, sid, game, lock)


@socketio.on('disconnect')
def handle_disconnect(reason=None):
    sid = request.sid
    lock = state_locks.get(sid)
    if lock is not None:
        with lock:
            game = game_states.pop(sid, None)
            if game is not None:
                game.game_active = False
            rl_models.pop(sid, None)
            selected_models.pop(sid, None)
            background_tasks.pop(sid, None)
            state_locks.pop(sid, None)
    leave_room(sid)


@socketio.on('player_action')
def handle_player_action(data):
    sid = request.sid
    if not isinstance(data, dict):
        return
    action = data.get('action')
    lock = state_locks.get(sid)
    if lock is None:
        return
    with lock:
        game = game_states.get(sid)
        if game is None:
            return
        if action in ('change_mode', 'select_model'):
            mode = 'bot' if action == 'select_model' else data.get('mode')
            if mode not in ('player', 'bot'):
                return
            if mode == 'bot' and game.model_type == 'RL' and (sid not in rl_models or action == 'select_model'):
                try:
                    activate_model(game, sid, data.get('model_id', selected_models.get(sid, 0)))
                except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
                    app.logger.warning('Cannot load RL selection %s: %s', data.get('model_id', 0), exc)
                    emit('game_error', {'message': 'Cannot load this checkpoint. Check the server log and use a compatible Tetris model.'})
                    emit_game_update(game, sid)
                    return
            game.mode = mode
            game.reset()
        elif action == 'restart':
            game.reset()
        elif isinstance(action, str) and action in POSSIBLE_ACTIONS and game.mode == 'player':
            game.do_action(action)
        else:
            return
        state = client_state(game)
    socketio.emit('game_update', state, room=sid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize trained Tetris policies')
    parser.add_argument('checkpoint', nargs='?', default=model_file)
    parser.add_argument('--models', nargs='+', help='Checkpoints offered in the browser selector')
    parser.add_argument('--delay', type=float, default=.1, help='Seconds between bot decisions')
    args = parser.parse_args()
    if args.delay <= 0:
        parser.error('--delay must be positive')
    model_file = args.checkpoint
    model_catalog = args.models or [model_file]
    SIMULATION_DELAY = args.delay
    if MODEL_TYPE == 'HEURISTIC':
        with open("best_weights.txt") as weights_file:
            weights = list(map(float, weights_file.read().strip().split()))
    print("Model type:", MODEL_TYPE)
    if os.environ.get("MODE") == "PRODUCTION":
        from waitress import serve
        serve(app, host='0.0.0.0', port=5000)
    else:
        socketio.run(app, debug=os.environ.get("MODE") == "DEV", host='0.0.0.0', port=5000)
