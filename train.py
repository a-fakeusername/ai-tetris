import argparse
import json

from tetris_game import TetrisGame, EnvConfig, SCORE_HISTORY, REWARD_HISTORY, NUM_WEIGHTS
import pandas as pd
import numpy as np
import multiprocessing
from stable_baselines3.common.callbacks import BaseCallback

import os
import pickle
import random
from time import perf_counter
from pathlib import Path, PureWindowsPath

LOG_DIR = "./logs/"

# RL Hyperparamaters
TRAIN_STEPS = 10_000_000
LOG_INTERVAL = 50_000
ENTROPY = .01
LEARNING_RATE = 3e-4
FINETUNE_LEARNING_RATE = 1e-4
PLOT_POINTS = 1000  # Number of points to plot in the history

# NEAT Hyperparameters
GENERATIONS = 200


def display_pretrain_accuracy(log_dir):
    """Show teacher agreement for each reporting interval, including the last partial one."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    history = pd.read_csv(Path(log_dir) / 'pretraining.csv')
    accuracy = history['new_agreement']
    if not accuracy.notna().any():
        print('Pretraining accuracy unavailable because no expert samples were logged.')
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history['samples'], accuracy, marker='.', linewidth=1.5)
    ax.set(title='Marginal pretraining accuracy', xlabel='Pretraining samples',
           ylabel='Teacher agreement per interval', ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.25)
    fig.tight_layout()
    plt.show()


def display_stat_history(log_dir=LOG_DIR):
    from stable_baselines3.common.results_plotter import load_results
    import matplotlib.pyplot as plt

    if log_dir is None:
        series = {'Score': pd.Series(SCORE_HISTORY), 'Reward': pd.Series(REWARD_HISTORY)}
    else:
        results = load_results(log_dir)
        series = {'Reward': results['r']}
        if 'score' in results:
            series['Score'] = results['score']
        if 'pieces' in results:
            series['Pieces survived'] = results['pieces']
        if 'lines_cleared' in results:
            series['Lines cleared'] = results['lines_cleared']
    for title, data in series.items():
        data = data.dropna()
        if data.empty:
            continue
        print(data.describe())
        if len(data) > PLOT_POINTS:
            data = data.groupby(np.arange(len(data)) * PLOT_POINTS // len(data)).mean()
        plt.figure(figsize=(10, 5))
        plt.scatter(data.index, data.values, alpha=0.5)
        plt.title(f'{title} History')
        if len(data) > 1:
            x = np.arange(len(data))
            plt.plot(data.index, np.polyval(np.polyfit(x, data.values, 1), x), color='red')
        plt.show()

def output_to_action(output: list[float]):
    # id = np.argmax(output)
    # action = [id // 10, id % 10]
    rot = max(0, min(3, int(output[0])))
    pos = max(0, min(9, int(output[1])))
    action = [rot, pos]
    return action

# -------------------- Reinforcement Learning (using stable_baselines3) --------------------

class TimestepLogCallback(BaseCallback):
    """Report at cumulative environment-step milestones across workers and resumes."""

    def __init__(self, interval):
        super().__init__()
        self.interval = interval
        self.last_report = None

    def _on_training_start(self):
        self.next_report = (self.num_timesteps // self.interval + 1) * self.interval

    def _on_step(self):
        if self.num_timesteps >= self.next_report:
            self.model.dump_logs()
            self.last_report = self.num_timesteps
            # A vector step can cross a milestone. Keep the next one aligned.
            self.next_report = (self.num_timesteps // self.interval + 1) * self.interval
        return True

    def _on_training_end(self):
        if self.num_timesteps != self.last_report:
            self.model.dump_logs()


def format_steps(steps):
    """Compact step counts without rounding distinct budgets to the same name."""
    for digits, suffix in ((6, 'M'), (3, 'k')):
        if steps >= 10 ** digits:
            whole, fraction = divmod(steps, 10 ** digits)
            decimal = f'.{fraction:0{digits}d}'.rstrip('0') if fraction else ''
            return f'{whole}{decimal}{suffix}'
    return str(steps)


def run_paths(algorithm, total_timesteps, pretrain_steps, output_file=None, log_dir=None, *,
              name=None, reward='heuristic', pretrain_temperature=1.0, pretrain_exploration=0.0,
              pretrain_fast=False, pretrain_exploration_growing=False):
    """Give automatically named artifacts a shared, unused run name."""
    tag = '_pot' if reward == 'potential' else ''
    base = f'{algorithm}{tag}_{format_steps(total_timesteps)}'
    if pretrain_steps:
        base += f'_pre{format_steps(pretrain_steps)}'
        if pretrain_fast:
            base += '_fast'
        if algorithm != 'dqfd' and pretrain_temperature != 1:
            base += '_temp' + np.format_float_positional(pretrain_temperature, trim='-')
        if pretrain_exploration:
            base += '_explore' + np.format_float_positional(pretrain_exploration, trim='-')
            if pretrain_exploration_growing:
                base += '_growing'
    if name is not None:
        if output_file is not None or log_dir is not None:
            raise ValueError('Use --name on its own or specify --output-file and/or --log-dir')
        requested = os.fspath(name).strip().replace('\\', '/')
        if requested.endswith('/'):
            requested += base
        relative = PureWindowsPath(requested.removesuffix('.zip'))
        if not relative.parts or relative.anchor or '..' in relative.parts:
            raise ValueError('--name must be a relative run name without ".."')
        base = relative.as_posix()
        for root in (Path('models'), Path('logs')):
            if not (root / base).resolve().is_relative_to(root.resolve()):
                raise ValueError(f'--name must stay inside {root}')
    number = 1
    while True:
        run_name = base if number == 1 else f'{base}_{number}'
        number += 1
        if output_file is None and any((Path('models') / (run_name + suffix)).exists()
                                       for suffix in ('.zip', '_best.zip', '_replay.pkl')):
            continue
        if log_dir is None:
            folder = Path('logs') / run_name
            try:
                folder.mkdir(parents=True)
            except FileExistsError:
                continue
            log_dir = str(folder)
        else:
            os.makedirs(log_dir, exist_ok=True)
        return (str(Path('models') / run_name) if output_file is None else output_file), log_dir


def run_rl(env=None, model_file=None, output_file=None, *,
           total_timesteps=TRAIN_STEPS, n_envs=None, vec_env="dummy", n_steps=512,
           batch_size=256, n_epochs=4, torch_threads=None, seed=0,
           log_dir=None, plot=True, learning_rate=None, eval_interval=100000,
           eval_episodes=10, eval_max_pieces=2000, algorithm=None, env_config=None,
           buffer_size=100000, learning_starts=None, log_interval=LOG_INTERVAL,
           save_replay_buffer=False, replay_buffer=None, pretrain_steps=None, pretrain_temperature=1.0,
           pretrain_exploration=0.0, pretrain_exploration_growing=False, pretrain_fast=False, name=None):
    """Train a registered algorithm on CPU with matching evaluation/playback.

    A supplied environment is used for single-environment training. When loading
    a checkpoint, retain weights/optimizer state and rollout sizes, but use a
    conservative fine-tuning rate and rotation-aware exploration. Height-only
    checkpoints remain incompatible. Evaluation keeps a separate best checkpoint.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.monitor import Monitor
    import torch
    from rl_policy import RotationExplorationPolicy
    from rl_evaluation import SurvivalEvalCallback
    from rl_algorithms import ALGORITHMS, checkpoint_path, checkpoint_spec, create_agent, load_agent
    from stable_baselines3.common.logger import configure

    spec = checkpoint_spec(model_file) if model_file else None
    if spec and algorithm is not None and algorithm != spec['algorithm']:
        raise ValueError('Resume algorithm must match checkpoint')
    algorithm = algorithm or (spec['algorithm'] if spec else 'ppo')
    if algorithm not in ALGORITHMS:
        raise ValueError(f'Unknown algorithm: {algorithm}')
    if learning_starts is None:
        learning_starts = 0 if algorithm == 'dqfd' else 10000
    if pretrain_steps is None:
        pretrain_steps = 10000 if algorithm == 'dqfd' and not replay_buffer else 0
    if env is not None and env_config is not None:
        supplied_config = env_config if isinstance(env_config, EnvConfig) else EnvConfig(**env_config)
        if env.config != supplied_config:
            raise ValueError('Supplied environment and env_config disagree')
    config = (env.config if env is not None else env_config)
    if config is None:
        config = EnvConfig(**spec['env']) if spec else EnvConfig(numeric_board=True)
    elif not isinstance(config, EnvConfig):
        config = EnvConfig(**config)
    if spec and config.to_dict() != spec['env']:
        raise ValueError('Cannot change environment semantics when resuming a checkpoint')

    if n_envs is None:
        n_envs = 1 if env is not None else 4
    if torch_threads is None:
        torch_threads = 1
    if n_envs < 1 or torch_threads < 1 or total_timesteps < 1:
        raise ValueError('n_envs, torch_threads and total_timesteps must be positive')
    if type(pretrain_steps) is not int or pretrain_steps < 0:
        raise ValueError('pretrain_steps must be a nonnegative integer')
    if not np.isfinite(pretrain_temperature) or pretrain_temperature <= 0:
        raise ValueError('pretrain_temperature must be positive and finite')
    if not 0 <= pretrain_exploration <= 1:
        raise ValueError('pretrain_exploration must be between 0 and 1')
    pretrain_exploration_growing = bool(pretrain_steps and pretrain_exploration and pretrain_exploration_growing)
    if pretrain_steps and config.actions != 'placement':
        raise ValueError('Pretraining requires placement actions')
    if algorithm == 'dqfd':
        if not pretrain_steps and not replay_buffer:
            raise ValueError('DQfD requires positive --pretrain-steps or --replay-buffer')
        if n_epochs < 1:
            raise ValueError('DQfD requires positive n_epochs for offline training')
    if vec_env not in ('dummy', 'subproc'):
        raise ValueError("vec_env must be 'dummy' or 'subproc'")
    if env is not None and n_envs != 1:
        raise ValueError('Use n_envs=1 with a supplied environment')
    if env is not None and env.model_type != 'RL':
        raise ValueError("Supplied environment must use model_type='RL'")
    if learning_rate is None:
        learning_rate = FINETUNE_LEARNING_RATE if model_file else LEARNING_RATE
    if learning_rate <= 0 or eval_interval < 0 or eval_episodes < 1 or eval_max_pieces < 1:
        raise ValueError('Require positive learning rate/evaluation sizes and nonnegative eval_interval')
    if not model_file and algorithm == 'ppo' and (n_steps < 1 or n_steps * n_envs < 2 or batch_size < 2 or n_epochs < 1):
        raise ValueError('PPO requires a rollout and batch size >= 2 and positive n_steps/n_epochs')
    if n_steps < 1 or batch_size < 1:
        raise ValueError('n_steps and batch_size must be positive')
    if buffer_size < 1 or learning_starts < 0 or log_interval < 1:
        raise ValueError('Invalid buffer size, learning_starts, or log_interval')
    if algorithm not in ('dqn', 'dqfd') and (save_replay_buffer or replay_buffer):
        raise ValueError('Replay buffers are only used by DQN and DQfD')
    shared_name = output_file is None and log_dir is None
    output_file, log_dir = run_paths(algorithm, total_timesteps, pretrain_steps, output_file, log_dir, name=name,
                                     reward=config.reward, pretrain_temperature=pretrain_temperature,
                                     pretrain_exploration=pretrain_exploration, pretrain_fast=pretrain_fast,
                                     pretrain_exploration_growing=pretrain_exploration_growing)
    output_file = str(checkpoint_path(output_file).with_suffix(''))
    if model_file:
        # Neither final candidate nor best-evaluation output may replace the input.
        source = checkpoint_path(model_file).resolve()
        while source in (checkpoint_path(output_file).resolve(),
                         Path(output_file + '_best.zip').resolve()):
            output_file += '_finetuned'

    def make_env(rank):
        def init():
            game = env if env is not None else TetrisGame(
                seed=seed + rank, model_type='RL', record_history=False, config=config)
            filename = Path(log_dir) / str(rank)
            suffix = 0
            while Path(str(filename) + '.monitor.csv').exists():
                suffix += 1
                filename = Path(log_dir) / f'{rank}_{suffix}'
            return Monitor(game, str(filename), info_keywords=('score', 'lines_cleared', 'pieces'))
        return init

    previous_threads = torch.get_num_threads()
    training_env = None
    logger = None
    try:
        # Cap thread coordination costs for the small MLP; expose this for tuning.
        torch.set_num_threads(torch_threads)
        vector_class = DummyVecEnv if vec_env == 'dummy' else SubprocVecEnv
        training_env = vector_class([make_env(rank) for rank in range(n_envs)])
        training_env.seed(seed)
        if model_file:
            overrides = dict(learning_rate=learning_rate)
            if algorithm == 'ppo':
                overrides.update(ent_coef=ENTROPY, target_kl=.01)
                if config.actions == 'placement':
                    overrides['policy_class'] = RotationExplorationPolicy
            model = load_agent(model_file, env=training_env, **overrides)
            if replay_buffer:
                model.load_replay_buffer(replay_buffer)
                replay = model.replay_buffer
                if (replay.n_envs != n_envs or replay.observation_space != training_env.observation_space
                        or replay.action_space != training_env.action_space
                        or getattr(replay, 'tetris_spec', model.tetris_spec) != model.tetris_spec):
                    raise ValueError('Replay buffer must match checkpoint configuration and n_envs')
            elif algorithm in ('dqn', 'dqfd'):
                # Refill replay before optimizer updates when only weights were saved.
                model.learning_starts = model.num_timesteps + learning_starts
                print('Online replay starts empty. Use --replay-buffer for replay continuity.')
            print('Model loaded from file', model_file)
        else:
            if replay_buffer:
                raise ValueError('--replay-buffer requires --model-file')
            model = create_agent(algorithm, training_env, config,
                                 learning_rate=learning_rate, seed=seed, n_steps=n_steps,
                                 batch_size=batch_size, n_epochs=n_epochs,
                                 buffer_size=buffer_size, learning_starts=learning_starts)
        logger = configure(log_dir, ['stdout', 'csv'])
        model.set_logger(logger)
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        demo_count = None
        if algorithm == 'dqfd':
            from rl_dqfd import PrioritizedReplay
            if not isinstance(model.replay_buffer, PrioritizedReplay):
                raise ValueError('DQfD requires a DQfD replay buffer')
            demo_count = pretrain_steps + sum(d.size() for d in model.replay_buffer.demonstrations)
        with (Path(log_dir) / 'run.json').open('w', encoding='utf-8') as file:
            json.dump(dict(algorithm=algorithm, env=config.to_dict(), seed=seed,
                           name=Path(log_dir).relative_to('logs').as_posix() if shared_name else None,
                           n_envs=n_envs, vec_env=vec_env, requested_steps=total_timesteps,
                           pretrain_steps=pretrain_steps, rl_steps=total_timesteps,
                           pretrain_fast=bool(pretrain_steps and pretrain_fast),
                           pretrain_temperature=None if algorithm == 'dqfd' else pretrain_temperature,
                           pretrain_exploration=pretrain_exploration if pretrain_steps else 0.0,
                           pretrain_exploration_growing=pretrain_exploration_growing,
                           demonstration_count=demo_count, net_arch=model.policy.net_arch,
                           resumed_from=model_file, learning_rate=learning_rate,
                           n_steps=getattr(model, 'n_steps', None), batch_size=getattr(model, 'batch_size', None),
                           n_epochs=n_epochs if algorithm == 'dqfd' else getattr(model, 'n_epochs', None),
                           buffer_size=getattr(model, 'buffer_size', None),
                           learning_starts=getattr(model, 'learning_starts', None),
                           log_interval=log_interval, eval_interval=eval_interval, eval_episodes=eval_episodes,
                           eval_max_pieces=eval_max_pieces, output_file=output_file,
                           torch_threads=torch_threads), file, indent=2)
        print(f'Training with {n_envs} {vec_env} environments')
        print(f'Final candidate: {output_file}.zip')
        print(f'Logs: {log_dir}')
        callback = SurvivalEvalCallback(output_file, log_dir, eval_interval,
                                        eval_episodes, eval_max_pieces) if eval_interval else None
        # Run evaluation first so its metrics are available in the same table.
        callbacks = [callback] if callback is not None else []
        callbacks.append(TimestepLogCallback(log_interval))
        training_started = perf_counter()
        if pretrain_steps:
            teacher = 'Immediate heuristic' if pretrain_fast else 'One-piece expectimax'
            print(f'{teacher}: {pretrain_steps} pretraining steps, then RL: {total_timesteps} steps')
        if algorithm == 'dqfd':
            model.prepare_demos(config, pretrain_steps, seed, n_epochs, log_interval,
                                pretrain_exploration, fast=pretrain_fast, growing=pretrain_exploration_growing)
            print('Starting online DQfD with prioritized demonstration replay')
        elif pretrain_steps:
            from rl_pretrain import pretrain
            pretrain(model, config, pretrain_steps, seed, batch_size, log_interval,
                     pretrain_temperature, pretrain_exploration, fast=pretrain_fast,
                     growing=pretrain_exploration_growing)
            print('Switching to pure RL')
        if pretrain_steps or algorithm == 'dqfd':
            from rl_pretrain import RemainingBudget
            callbacks.append(RemainingBudget())
        model.learn(total_timesteps=total_timesteps, reset_num_timesteps=model_file is None,
                    log_interval=None, callback=callbacks)
        training_seconds = perf_counter() - training_started
        model.save(checkpoint_path(output_file))
        if save_replay_buffer:
            model.replay_buffer.tetris_spec = model.tetris_spec
            model.save_replay_buffer(output_file + '_replay.pkl')
    finally:
        if training_env is not None:
            training_env.close()
        if logger is not None:
            logger.close()
        torch.set_num_threads(previous_threads)
    print(f'RL training finished in {training_seconds:.1f} seconds')
    if callback is not None:
        for label, result in [('Best', callback.best), ('Most recent', callback.latest)]:
            print(f"{label} evaluation: {result['mean_pieces']:.1f} pieces, "
                  f"{result['mean_lines']:.1f} lines "
                  f"(timestep {result['timesteps']})")
    else:
        print('Best and most recent evaluation results unavailable (evaluation disabled)')
    if plot:
        if pretrain_steps:
            display_pretrain_accuracy(log_dir)
        display_stat_history(log_dir)
    return model

# -------------------- Evolutionary Neural Network (using NEAT) --------------------

rng = random.Random()
gen = 0
best_genome = {}
best_fitness = -1e9
def eval_genomes(genomes, config):
    """
    Evaluates the fitness of each genome in the `genomes` list.
    `genomes` is a list of (genome_id, genome) tuples.
    `config` is the NEAT configuration object.
    """
    import neat
    global gen
    gen += 1
    global rng
    seed = rng.randrange(0, 1000000000)
    global best_genome
    global best_fitness
    fitnesses = []
    for genome_id, genome in genomes:
        genome.fitness = 0.0  # Start with fitness 0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        env = TetrisGame(seed=seed)

        # --- Run multiple episodes for more stable fitness ---
        num_episodes = 3 # Average fitness over a few episodes
        total_episode_reward = 0

        for _ in range(num_episodes):
            observation, info = env.reset()
            episode_reward = 0
            terminated = False
            truncated = False
            max_steps_per_episode = 500 # Adjust as needed for the environment

            for _ in range(max_steps_per_episode):
                inputs = observation

                # --- Get network output ---
                output = net.activate(inputs)

                action = output_to_action(output)

                # --- Step the environment ---
                observation, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward

                if terminated or truncated:
                    break
            total_episode_reward += episode_reward
            SCORE_HISTORY.append(env.score)
            REWARD_HISTORY.append(episode_reward)

        genome.fitness = total_episode_reward / num_episodes
        
        if genome.fitness > best_fitness:
            best_genome = genome
        fitnesses.append(genome.fitness)
        env.close()
    
    data = pd.DataFrame(fitnesses)
    print("Finished evaluating generation", gen)
    print(data.describe())

def run_neat(config_file):
    import neat
    # Load configuration.
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         config_file)

    # Create the population, which is the top-level object for a NEAT run.
    p = neat.Population(config)

    winner = p.run(eval_genomes, GENERATIONS)

    global best_genome
    with open("best_genome.pkl", "wb") as output_file:
        pickle.dump(best_genome, output_file)
    with open("last_genome.pkl", "wb") as output_file:
        pickle.dump(winner, output_file)

    display_stat_history(None)

# -------------------- Genetic Algorithm on Heuristics (using PyGAD) --------------------

def eval_pygad(ga_instance, weights, solution_idx):
    env = TetrisGame(weights=weights, seed=rng.randrange(0, 1000000000), model_type='HEURISTIC')
    # --- Run multiple episodes for more stable fitness ---
    num_episodes = 5 # Average fitness over a few episodes
    episode_rewards = []

    for _ in range(num_episodes):
        env.reset()
        terminated = False
        truncated = False
        max_steps_per_episode = 500 # Adjust as needed for the environment

        for _ in range(max_steps_per_episode):
            action = env.heuristic_move()

            # --- Step the environment ---
            observation, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                break
        episode_rewards.append(env.score)
        SCORE_HISTORY.append(env.score)
        REWARD_HISTORY.append(env.total_reward)
    
    env.close()
    return np.median(episode_rewards)  # Return the average reward as fitness

def print_pygad_generation(ga_instance):
    print(f"Generation = {ga_instance.generations_completed}")

    # Get fitness values of the last generation
    last_gen_fitness = ga_instance.last_generation_fitness
    if last_gen_fitness is not None and len(last_gen_fitness) > 0:
        fitness_df = pd.DataFrame(last_gen_fitness, columns=['Fitness'])
        print("Last Generation Fitness Stats:")
        print(fitness_df.describe())
    else:
        print("No fitness data available for the last generation yet.")

    print("------------------------------") # Separator

def run_pygad():
    import pygad
    # PyGAD training on heuristic weights
    # Configure the GA parameters
    ga_instance = pygad.GA(num_generations=50,
                           num_parents_mating=6,
                           fitness_func=eval_pygad,
                           sol_per_pop=30,
                           num_genes=NUM_WEIGHTS,
                           gene_type=float,
                           mutation_type="adaptive",
                           mutation_probability=[.1, .4],
                           mutation_percent_genes=15,
                           parent_selection_type="rank",
                           keep_elitism=2,
                           crossover_type="single_point",
                           crossover_probability=0.9,
                           initial_population=None,
                           gene_space=[{"low": 0, "high": 2.0}] * NUM_WEIGHTS,
                           on_generation=print_pygad_generation,
                           save_best_solutions=True,
                           )
    # Run the GA
    ga_instance.run()

    index = np.argmax(ga_instance.best_solutions_fitness)
    solution = ga_instance.best_solutions[index]

    print("Best solution found: ", solution)
    print("Fitness of the best solution: ", ga_instance.best_solutions_fitness[index])
    with open("best_weights.txt", "w") as f:
        f.write(" ".join(map(str, solution)))
    display_stat_history(None)

def parse_args(argv=None):
    """Parse command-line options for training a Tetris agent."""
    parser = argparse.ArgumentParser(description='Train a Tetris agent')
    parser.add_argument('--model-file', help='Checkpoint to load for fine-tuning')
    parser.add_argument('--algorithm', choices=['ppo', 'a2c', 'dqn', 'dqfd'], default=None)
    parser.add_argument('--observation', choices=['board', 'features'], default=None)
    parser.add_argument('--actions', choices=['placement', 'primitive'], default=None)
    parser.add_argument('--reward', choices=['heuristic', 'survival', 'lines', 'potential'],
                        help='Defaults to heuristic for new runs or the saved reward when resuming')
    parser.add_argument('--preview', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--gamma', type=float, default=None)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--buffer-size', type=int, default=100000)
    parser.add_argument('--learning-starts', type=int, help='Random warmup steps (DQN 10000, DQfD 0)')
    parser.add_argument('--save-replay-buffer', action='store_true')
    parser.add_argument('--replay-buffer')
    parser.add_argument('--log-interval', type=int, default=LOG_INTERVAL,
                        help='Progress table interval in total environment timesteps (default: 50000)')
    parser.add_argument('--name', help='Shared run name under models/ and logs/, e.g. 12-30/ppo_10M. '
                                       'End with / to use the automatic name in that folder.')
    parser.add_argument('--output-file', help='Separate checkpoint path override (incompatible with --name)')
    parser.add_argument('--model', choices=['RL', 'HEURISTIC'], default=os.environ.get('MODEL', 'RL'))
    parser.add_argument('--timesteps', type=int, default=TRAIN_STEPS, help='RL steps, excluding pretraining')
    parser.add_argument('--pretrain-steps', type=int,
                        help='Extra teacher steps (10000 for DQfD without replay, otherwise 0)')
    parser.add_argument('--pretrain-fast', action='store_true',
                        help='Score only the board after each current placement, skipping next-piece search')
    parser.add_argument('--pretrain-temperature', type=float, default=1.0,
                        help='Imitation temperature for PPO, A2C and DQN only (default: 1, lower is sharper)')
    parser.add_argument('--pretrain-exploration', type=float, default=0.0,
                        help='Probability of a uniform random placement during pretraining (0 to 1, default: 0)')
    parser.add_argument('--pretrain-exploration-growing', action='store_true',
                        help='Increase exploration linearly from 0 to --pretrain-exploration during pretraining')
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--vec-env', choices=['dummy', 'subproc'], default='dummy')
    parser.add_argument('--n-steps', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--n-epochs', type=int, default=4,
                        help='PPO epochs per rollout or DQfD offline epochs (default: 4)')
    parser.add_argument('--torch-threads', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--eval-interval', type=int, default=100000,
                        help='Evaluation frequency in timesteps; 0 disables evaluation')
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--eval-max-pieces', type=int, default=2000)
    parser.add_argument('--log-dir', help='Separate log path override (incompatible with --name)')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args(argv)
    if args.name is not None and (args.output_file is not None or args.log_dir is not None):
        parser.error('--name cannot be combined with --output-file or --log-dir')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.model == 'RL':
        from rl_algorithms import checkpoint_spec
        config = (checkpoint_spec(args.model_file)['env'] if args.model_file
                  else EnvConfig(numeric_board=True).to_dict())
        for key in ('observation', 'actions', 'reward', 'preview', 'gamma', 'max_steps'):
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        run_rl(model_file=args.model_file, output_file=args.output_file, name=args.name,
               algorithm=args.algorithm, env_config=config, buffer_size=args.buffer_size,
               learning_starts=args.learning_starts, log_interval=args.log_interval,
               save_replay_buffer=args.save_replay_buffer, replay_buffer=args.replay_buffer,
               total_timesteps=args.timesteps, pretrain_steps=args.pretrain_steps,
               pretrain_temperature=args.pretrain_temperature,
               pretrain_exploration=args.pretrain_exploration,
               pretrain_exploration_growing=args.pretrain_exploration_growing,
               pretrain_fast=args.pretrain_fast,
               n_envs=args.n_envs, vec_env=args.vec_env,
               n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
               torch_threads=args.torch_threads, seed=args.seed,
               log_dir=args.log_dir, plot=not args.no_plot, learning_rate=args.learning_rate,
               eval_interval=args.eval_interval, eval_episodes=args.eval_episodes,
               eval_max_pieces=args.eval_max_pieces)
    else:
        run_pygad()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
