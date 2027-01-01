"""Algorithm registry and self-describing SB3 checkpoints shared by CLI/server."""
import json
from pathlib import Path
from zipfile import ZipFile

from stable_baselines3 import PPO, A2C, DQN
from tetris_game import EnvConfig
from rl_policy import RotationExplorationPolicy
from rl_dqfd import DQfD, PrioritizedReplay

ALGORITHMS = {'ppo': PPO, 'a2c': A2C, 'dqn': DQN, 'dqfd': DQfD}


def checkpoint_path(path):
    path = Path(path)
    if path.suffix != '.zip':
        path = Path(str(path) + '.zip')
    return path


def checkpoint_spec(path):
    path = checkpoint_path(path)
    with ZipFile(path) as archive:
        data = json.loads(archive.read('data'))
    spec = data.get('tetris_spec', {'version': 1, 'algorithm': 'ppo',
                                    'env': EnvConfig(reward='survival').to_dict()})
    if spec.get('version') != 1 or spec.get('algorithm') not in ALGORITHMS:
        raise ValueError('Unsupported Tetris checkpoint metadata')
    EnvConfig(**spec['env'])
    return spec


def load_agent(path, env=None, **kwargs):
    spec = checkpoint_spec(path)
    if env is not None and hasattr(env, 'config') and env.config.to_dict() != spec['env']:
        raise ValueError('Checkpoint environment configuration does not match')
    model = ALGORITHMS[spec['algorithm']].load(checkpoint_path(path), env=env, device='cpu', **kwargs)
    model.tetris_spec = spec
    return model


def create_agent(algorithm, env, config, *, learning_rate, seed, n_steps,
                 batch_size, n_epochs, buffer_size, learning_starts):
    common = dict(env=env, learning_rate=learning_rate, gamma=config.gamma,
                  device='cpu', verbose=1, seed=seed,
                  policy_kwargs=dict(net_arch=[256, 256]))
    if algorithm == 'ppo':
        import torch.nn as nn
        common['policy_kwargs']['activation_fn'] = nn.ReLU
        model = PPO(RotationExplorationPolicy if config.actions == 'placement' else 'MlpPolicy',
                    **common, n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
                    ent_coef=.01, target_kl=.02, gae_lambda=.95)
    elif algorithm == 'a2c':
        model = A2C('MlpPolicy', **common, n_steps=n_steps, ent_coef=.01, gae_lambda=.95)
    elif algorithm in ('dqn', 'dqfd'):
        if algorithm == 'dqfd':
            common.update(replay_buffer_class=PrioritizedReplay, exploration_initial_eps=.2)
        model = ALGORITHMS[algorithm]('MlpPolicy', **common, buffer_size=buffer_size,
                    learning_starts=learning_starts, batch_size=batch_size,
                    train_freq=4, gradient_steps=1, target_update_interval=2000,
                    exploration_fraction=.3, exploration_final_eps=.05)
    else:
        raise ValueError(f'Unknown algorithm: {algorithm}')
    model.tetris_spec = dict(version=1, algorithm=algorithm, env=config.to_dict())
    return model
