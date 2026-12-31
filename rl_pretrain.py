"""Immediate heuristic or one-piece expectimax demonstrations for pretraining."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import TrainFreq

from tetris_game import (BOARD_HEIGHT, BOARD_WIDTH, EMPTY_CELL, PIECE_ORDER,
                         TETROMINOES, TetrisGame, get_piece_info)


# Each column is an integer with bit zero at the floor. Batch all the children
# of a search level together so no environment copies or RNG draws are needed.
BITS = 1 << np.arange(BOARD_HEIGHT - 1, -1, -1, dtype=np.int32)


@lru_cache(None)
def placements(pieces):
    actions, masks, bottoms, starts, spawns = [], [], [], [], []
    for piece in pieces:
        starts.append(len(actions))
        spawn = np.zeros(BOARD_WIDTH, dtype=np.int32)
        for r, c in TETROMINOES[piece]['cells'][0]:
            spawn[get_piece_info(piece)['x'] + c] |= BITS[r]
        spawns.append(spawn)
        seen = set()
        for rotation, cells in enumerate(TETROMINOES[piece]['cells']):
            left = min(c for r, c in cells)
            base = max(r for r, c in cells)
            shape = tuple(sorted((base-r, c-left) for r, c in cells))
            if shape in seen:
                continue
            seen.add(shape)
            for x in range(BOARD_WIDTH - max(c for r, c in shape)):
                mask = np.zeros(BOARD_WIDTH, dtype=np.int32)
                bottom = np.full(BOARD_WIDTH, BOARD_HEIGHT, dtype=np.int32)
                for y, c in shape:
                    mask[x+c] |= 1 << y
                    bottom[x+c] = min(bottom[x+c], y)
                masks.append(mask)
                bottoms.append(bottom)
                actions.append(rotation * BOARD_WIDTH + x)
    return tuple(map(np.asarray, (actions, masks, bottoms, starts, spawns)))


def heights(columns):
    return np.frexp(columns)[1]


def drops(columns, pieces):
    """Return all vertical drops, clear counts and top-outs per parent."""
    _, masks, bottoms, _, _ = placements(pieces)
    lift = (heights(columns)[:, None, :] - bottoms).max(axis=-1)
    boards = columns[:, None, :] | (masks << lift[..., None])
    overflow = boards.max(axis=-1) >= 1 << BOARD_HEIGHT
    full = np.bitwise_and.reduce(boards, axis=-1)
    cleared = np.zeros_like(full)
    while full.any():
        active = full != 0
        # Delete the lowest complete row and shift everything above it down.
        low = ((full[active] & -full[active]) - 1)[:, None]
        rows = boards[active]
        boards[active] = (rows & low) | ((rows >> 1) & ~low)
        cleared[active] += 1
        full[active] = (full[active] & (full[active]-1)) >> 1
    return boards, cleared, overflow


def heuristic_scores(boards, clears, blocks_before_clears):
    """Score the resulting boards and the lines cleared on the way to them."""
    h = heights(boards)
    # Same height, hole and bumpiness costs as TetrisGame._rl_board_cost.
    filled = blocks_before_clears - BOARD_WIDTH * clears
    total_height = h.sum(axis=-1)
    holes = total_height - filled
    cost = .05 * (total_height + np.abs(np.diff(h)).sum(axis=-1)) + .5 * holes
    return 2 * clears - cost


def expectimax_scores(game, *, fast=False):
    """Score distinct drops, optionally stopping after the current piece."""
    current = (game.current_piece['type'],)
    occupied = game.board != EMPTY_CELL
    columns = BITS @ occupied
    blocks = np.count_nonzero(occupied)
    first, lines, lost = drops(columns[None], current)
    if fast:
        expected = heuristic_scores(first[0], lines[0], blocks + 4)
    else:
        future = (game.next_piece,) if game.config.preview else tuple(PIECE_ORDER)
        _, _, _, starts, spawn = placements(future)
        blocked = (first[0, :, None, :] & spawn).any(axis=-1)
        leaves, extra, overflow = drops(first[0], future)
        scores = heuristic_scores(leaves, lines.T + extra, blocks + 8)
        best = np.maximum.reduceat(np.where(overflow, -1000., scores), starts, axis=1)
        expected = np.where(blocked, -1000., best).mean(axis=1)
    if lost.all():
        # Forced terminal move. Keep a finite, uniform target over distinct drops.
        expected.fill(-1000.)
    else:
        expected[lost[0]] = -np.inf
    values = np.full(game.action_space.n, -np.inf)
    values[placements(current)[0]] = expected
    return values


def expectimax_action(game, *, fast=False):
    return int(expectimax_scores(game, fast=fast).argmax())


def exploration_schedule(steps, exploration, growing):
    """Yield a probability per demonstration, independent of game resets."""
    for index in range(steps):
        if growing and exploration:
            yield exploration * (index / max(1, steps - 1))
        else:
            yield exploration


def pretrain_action(scores, exploration, rng):
    """Choose the executed move without changing the teacher scores."""
    if exploration and rng.random() < exploration:
        return int(rng.choice(np.flatnonzero(np.isfinite(scores)))), False
    return int(scores.argmax()), True


def soft_targets(scores, temperature):
    """Normalize each teacher row, leaving masked moves at zero probability."""
    centered = scores - scores.amax(dim=-1, keepdim=True)
    return torch.softmax(centered / temperature, dim=-1).float()


class AgreementLog:
    """Compare pre-update predictions with the teacher, independently of RL logs."""

    def __init__(self, stream, interval, total):
        self.stream = stream
        self.interval = interval
        self.total = total
        self.writer = csv.writer(stream)
        self.writer.writerow(['samples', 'overall_count', 'overall_matches', 'overall_agreement',
                              'new_count', 'new_matches', 'new_agreement'])
        self.samples = self.count = self.matches = 0
        self.new_count = self.new_matches = 0

    def add(self, matches, expert=None):
        # Split at the requested milestones without changing optimizer batches.
        start = 0
        while start < len(matches):
            size = min(len(matches) - start, self.interval - self.samples % self.interval)
            part = slice(start, start + size)
            valid = matches[part] if expert is None else matches[part][expert[part]]
            self.new_matches += int(valid.sum().item())
            self.new_count += len(valid)
            self.samples += size
            start += size
            if self.samples % self.interval == 0 or self.samples == self.total:
                self.report()

    def report(self):
        self.count += self.new_count
        self.matches += self.new_matches
        overall = self.matches / self.count if self.count else None
        new = self.new_matches / self.new_count if self.new_count else None
        self.writer.writerow([self.samples, self.count, self.matches, overall,
                              self.new_count, self.new_matches, new])
        self.stream.flush()
        overall_text = f'{overall:.1%}' if overall is not None else 'N/A'
        new_text = f'{new:.1%}' if new is not None else 'N/A'
        print(f'Pretraining {self.samples}/{self.total}, action agreement '
              f'overall {overall_text}, new {new_text} ({self.new_count} samples)')
        self.new_count = self.new_matches = 0


def pretrain(model, config, steps, seed, batch_size, log_interval, temperature=1.0, exploration=0.0,
             *, fast=False, growing=False):
    with (Path(model.logger.dir) / 'pretraining.csv').open('w', newline='', encoding='utf-8') as stream:
        agreement = AgreementLog(stream, log_interval, steps)
        schedule = exploration_schedule(steps, exploration, growing)
        _imitate(model, config, steps, seed, batch_size, temperature, schedule, agreement, fast)


def _imitate(model, config, steps, seed, batch_size, temperature, schedule, agreement, fast):
    """Stream expert trajectories through cross-entropy, keeping replay clean."""
    game = TetrisGame(model_type='RL', config=config, record_history=False)
    policy = model.policy
    policy.set_training_mode(True)
    dqn = model.tetris_spec['algorithm'] == 'dqn'
    optimizer = torch.optim.Adam(policy.parameters(), lr=model.lr_schedule(1.))
    rng = np.random.default_rng(seed)
    try:
        obs, _ = game.reset(seed=seed)
        states, scores = [], []
        for i, exploration in enumerate(schedule, start=1):
            states.append(obs)
            values = expectimax_scores(game, fast=fast)
            scores.append(values)
            action, _ = pretrain_action(values, exploration, rng)
            obs, _, done, truncated, _ = game.step(action)
            if done or truncated:
                obs, _ = game.reset()
            if len(scores) == batch_size or i == steps:
                x = torch.as_tensor(np.asarray(states), device=model.device)
                teacher = torch.as_tensor(np.asarray(scores), device=model.device)
                targets = soft_targets(teacher, temperature)
                logits = policy.q_net(x) if dqn else policy.get_distribution(x).distribution.logits
                loss = torch.nn.functional.cross_entropy(logits, targets)
                agreement.add(logits.argmax(1) == teacher.argmax(1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                states.clear()
                scores.clear()
        if dqn:
            policy.q_net_target.load_state_dict(policy.q_net.state_dict())
    finally:
        game.close()


class RemainingBudget(BaseCallback):
    """Shorten the final SB3 rollout while preserving saved hyperparameters."""

    def _on_training_start(self):
        self.original = getattr(self.model, 'train_freq', None)
        if self.original is None:
            self.steps = self.model.n_steps
        self._limit()

    def _limit(self):
        model = self.model
        remaining = (model._total_timesteps - model.num_timesteps + model.n_envs - 1) // model.n_envs
        if remaining <= 0:
            return
        if self.original is not None:
            model.train_freq = TrainFreq(min(remaining, self.original.frequency), self.original.unit)
        elif remaining < self.steps:
            model.n_steps = remaining

    def _on_rollout_start(self):
        # collect_rollouts already received its length. Resize only now, after
        # the preceding rollout has been fully consumed by train().
        if self.original is not None:
            self.model.train_freq = self.original
        else:
            if self.model.n_steps != self.steps:
                buffer = self.model.rollout_buffer
                buffer.buffer_size = self.model.n_steps
                buffer.reset()
            self.model.n_steps = self.steps

    def _on_rollout_end(self):
        self._limit()

    def _on_training_end(self):
        if self.original is None:
            self.model.rollout_buffer.buffer_size = self.steps
            self.model.rollout_buffer.reset()

    def _on_step(self):
        return True
