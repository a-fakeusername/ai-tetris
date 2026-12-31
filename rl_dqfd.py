"""Deep Q-learning from demonstrations (Hester et al., arXiv:1704.03732).

Expectimax supplies the expert. The online ring and permanent demonstration
buffers share a proportional sampling distribution, but never overwrite one another.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer

from rl_pretrain import AgreementLog, expectimax_scores, exploration_schedule, pretrain_action
from tetris_game import TetrisGame


class Priorities:
    """Binary sum tree with one leaf per transition, including worker index."""

    def __init__(self, capacity):
        self.start = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.start, dtype=np.float64)
        self.maximum = 1.

    @property
    def total(self):
        return self.tree[1]

    def update(self, indices, weights):
        self.maximum = max(self.maximum, np.max(weights))
        nodes = self.start + indices
        self.tree[nodes] = weights
        while nodes[0] > 1:
            nodes = nodes // 2
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]

    def lookup(self, mass):
        nodes = np.ones(len(mass), dtype=np.int64)
        while nodes[0] < self.start:
            left = self.tree[nodes * 2]
            right = mass >= left
            mass = np.where(right, mass - left, mass)
            nodes = nodes * 2 + right
        return nodes - self.start, self.tree[nodes]


class PrioritizedReplay(ReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.priorities = Priorities(self.buffer_size * self.n_envs)
        self.demonstrations = []

    def add(self, *args, **kwargs):
        indices = self.pos * self.n_envs + np.arange(self.n_envs)
        super().add(*args, **kwargs)
        self.priorities.update(indices, self.priorities.maximum)

    def end_trajectories(self):
        # A restored buffer is followed by a reset, even for unfinished games.
        if self.size():
            last = self.pos - 1
            self.timeouts[last, self.dones[last] == 0] = 1
            self.dones[last] = 1

    def transitions(self, indices, gamma, horizon=10):
        rows, workers = divmod(indices, self.n_envs)
        end = rows.copy()
        returns = self.rewards[rows, workers].copy()
        discount = np.full(len(rows), gamma, dtype=np.float32)
        for _ in range(1, horizon):
            # Stop at the newest row, even when the ring has wrapped.
            active = (self.dones[end, workers] == 0) & (end != (self.pos - 1) % self.buffer_size)
            if not active.any():
                break
            end[active] = (end[active] + 1) % self.buffer_size
            returns[active] += discount[active] * self.rewards[end[active], workers[active]]
            discount[active] *= gamma

        def bootstrap(at):
            return 1 - self.dones[at, workers] * (1 - self.timeouts[at, workers])

        return (self.observations[rows, workers], self.actions[rows, workers, 0],
                self.rewards[rows, workers], gamma * bootstrap(rows), self.next_observations[rows, workers],
                returns, discount * bootstrap(end), self.next_observations[end, workers])

    def draw(self, count, gamma, demos_only=False):
        sources = self.demonstrations if demos_only else [*self.demonstrations, self]
        bounds = np.cumsum([source.priorities.total for source in sources])
        mass = np.random.random(count) * bounds[-1]
        chunks, samples, weights, expert = [], [], [], []
        lower = 0.
        for source, upper in zip(sources, bounds):
            chosen = mass[(mass >= lower) & (mass < upper)] - lower
            lower = upper
            if not len(chosen):
                continue
            ids, priority = source.priorities.lookup(chosen)
            chunks.append(source.transitions(ids, gamma))
            samples.append((source, ids))
            weights.append(priority)
            # Older demonstration buffers contain only greedy actions.
            mask = getattr(source, 'expert_mask', None)
            expert.append(mask[ids] if mask is not None else np.full(len(ids), source is not self))
        # The constant probability denominator cancels in normalized IS weights.
        importance = np.concatenate(weights) ** -.4
        batch = [np.concatenate(field) for field in zip(*chunks)]
        batch.extend([np.concatenate(expert), (importance / importance.max()).astype(np.float32)])
        return [self.to_torch(field) for field in batch], samples


def margin_loss(values, actions, margin=.8):
    """Hinge penalty for a competitor within the margin of the expert."""
    chosen = values.gather(1, actions[:, None]).squeeze(1)
    competitors = values.scatter(1, actions[:, None], -torch.inf)
    return (competitors.amax(1) + margin - chosen).relu()


class DQfD(DQN):
    def prepare_demos(self, config, steps, seed, epochs, log_interval, exploration=0.0, *,
                      fast=False, growing=False):
        replay = self.replay_buffer
        replay.end_trajectories()
        if not steps:
            if not replay.demonstrations:
                raise ValueError('DQfD needs --pretrain-steps or saved demonstrations')
            return

        demo = PrioritizedReplay(steps, self.observation_space, self.action_space, device=self.device)
        demo.expert_mask = np.empty(steps, dtype=bool)
        rng = np.random.default_rng(seed)
        game = TetrisGame(model_type='RL', config=config, record_history=False)
        try:
            obs, _ = game.reset(seed=seed)
            schedule = exploration_schedule(steps, exploration, growing)
            for i, probability in enumerate(schedule, start=1):
                scores = expectimax_scores(game, fast=fast)
                action, demo.expert_mask[demo.pos] = pretrain_action(scores, probability, rng)
                nxt, reward, done, truncated, _ = game.step(action)
                demo.add(obs, nxt, np.array([action]), reward, done or truncated,
                         [{'TimeLimit.truncated': truncated and not done}])
                obs = game.reset()[0] if done or truncated else nxt
                if i == steps or i % log_interval == 0:
                    print(f'DQfD demonstrations {i}/{steps}')
        finally:
            game.close()
        replay.demonstrations.append(demo)
        updates = (steps + self.batch_size - 1) // self.batch_size
        with (Path(self.logger.dir) / 'pretraining.csv').open('w', newline='', encoding='utf-8') as stream:
            agreement = AgreementLog(stream, log_interval, epochs * updates * self.batch_size)
            for epoch in range(epochs):
                self.train(updates, self.batch_size, demos_only=True, agreement=agreement)
                self.q_net_target.load_state_dict(self.q_net.state_dict())
                print(f'DQfD offline epoch {epoch + 1}/{epochs}')

    def train(self, gradient_steps, batch_size=100, demos_only=False, agreement=None):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        metrics = []
        for _ in range(gradient_steps):
            batch, samples = self.replay_buffer.draw(batch_size, self.gamma, demos_only)
            obs, actions, r1, d1, next1, rn, dn, nextn, expert, weights = batch
            actions = actions.long()
            with torch.no_grad():
                # Double DQN chooses with the online network and evaluates with the target.
                future = torch.cat([next1, nextn])
                choices = self.q_net(future).argmax(1, keepdim=True)
                q1, qn = self.q_net_target(future).gather(1, choices).squeeze(1).chunk(2)
                target1, targetn = r1 + d1 * q1, rn + dn * qn
            values = self.q_net(obs)
            if agreement is not None:
                agreement.add(values.argmax(1) == actions, expert)
            predicted = values.gather(1, actions[:, None]).squeeze(1)
            td = F.smooth_l1_loss(predicted, target1, reduction='none')
            td += F.smooth_l1_loss(predicted, targetn, reduction='none')
            supervised = margin_loss(values, actions) * expert
            loss = ((td + supervised) * weights).mean()
            loss += 1e-5 * sum(p.square().sum() for p in self.q_net.parameters())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

            error = (predicted.detach() - target1).abs()
            priorities = (error + .001 + expert.float()).pow(.6).cpu().numpy()
            offset = 0
            for source, ids in samples:
                source.priorities.update(ids, priorities[offset:offset + len(ids)])
                offset += len(ids)
            metrics.append((loss.item(), supervised.mean().item(), expert.float().mean().item()))
            self._n_updates += 1
            if demos_only and self._n_updates % self.target_update_interval == 0:
                self.q_net_target.load_state_dict(self.q_net.state_dict())
        for key, value in zip(('loss', 'margin_loss', 'demo_fraction'), np.mean(metrics, axis=0)):
            self.logger.record('train/' + key, value)
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
