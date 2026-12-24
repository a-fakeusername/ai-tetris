"""Checkpoint-compatible exploration of physically distinct Tetris orientations."""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


def orientation_entropy(probabilities, observations):
    """Marginalize columns and merge symmetric rotations (I/S/Z); O has none."""
    rotations = probabilities.reshape(-1, 4, 10).sum(dim=-1)
    piece = observations[:, -7:].argmax(dim=-1)
    two = torch.stack((rotations[:, 0] + rotations[:, 2],
                       rotations[:, 1] + rotations[:, 3]), dim=-1)

    def entropy(probs):
        return -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)

    result = torch.where((piece == 0) | (piece == 3) | (piece == 4),
                         entropy(two), entropy(rotations))
    return torch.where(piece == 1, torch.zeros_like(result), result)


class RotationExplorationPolicy(ActorCriticPolicy):
    """Same parameters/inference as MlpPolicy; extra orientation entropy in PPO.

    The extra term has the same coefficient as the existing action entropy.
    It cannot be satisfied solely by changing columns or equivalent rotations.
    No extra forward pass, network parameters, or inference-time randomness.
    """

    def evaluate_actions(self, obs, actions):
        values, log_prob, entropy = super().evaluate_actions(obs, actions)
        # SB3's evaluate_actions updates this categorical distribution in place.
        bonus = orientation_entropy(self.action_dist.distribution.probs, obs)
        return values, log_prob, entropy + bonus
