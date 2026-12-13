"""Agent interface + implementations.

Rationale: the world already stores per-agent policy weights (`gene`) and
computes actions inline. That's fine for the evolutionary baseline, but it
couples env and agent, which blocks dropping in an RL algorithm. This module
defines a thin seam:

    live, obs, actions = env.step(actions_override=agent.act(obs))
    agent.observe(obs, actions, rewards, dones)
    agent.update()

The current evolutionary behavior is reproduced by `WorldInlineAgent`, which
just uses the world's own `act()`. A pure-NumPy `REINFORCEAgent` is included
as the first learning-based implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class BaseAgent:
    """Minimal agent interface."""

    def act(self, world, obs: np.ndarray, live_idx: np.ndarray) -> np.ndarray | None:
        """Return actions for the `live_idx` agents given `obs`, or `None` to
        let the world use its inline policy (evolutionary mode)."""
        return None

    def observe(
        self,
        world,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        live_before: np.ndarray,
    ) -> None:
        """Called after a step. Default: do nothing."""

    def update(self) -> None:
        """Called periodically. Default: do nothing."""


class WorldInlineAgent(BaseAgent):
    """Evolutionary baseline — policy is stored per-row inside the world and
    inherited via mutation at reproduction. No learning signal consumed."""
    name = "evolutionary"


@dataclass
class REINFORCEConfig:
    lr: float = 5e-3
    baseline_decay: float = 0.99
    update_every: int = 50  # steps


class REINFORCEAgent(BaseAgent):
    """Shared-policy REINFORCE with a moving-average baseline. NumPy only.

    The policy is a linear map obs -> logits shared across all live agents.
    After every `update_every` world steps we aggregate (obs, action, reward)
    triples, compute the advantage `R - b`, and apply a policy-gradient step.
    This replaces the evolutionary inheritance mechanism as the source of
    learning; mutation on reproduction affects unused genes only (it provides
    no exploration).
    """
    name = "reinforce"

    def __init__(self, obs_dim: int, n_actions: int, cfg: REINFORCEConfig | None = None):
        self.cfg = cfg or REINFORCEConfig()
        self.W = np.zeros((n_actions, obs_dim), dtype=np.float32)
        self.b = np.zeros(n_actions, dtype=np.float32)
        self.baseline = 0.0
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        # Rolling buffer of (obs, action, reward).
        self._obs_buf: list[np.ndarray] = []
        self._act_buf: list[np.ndarray] = []
        self._rew_buf: list[np.ndarray] = []
        self._steps_since_update = 0

    def _forward(self, obs: np.ndarray) -> np.ndarray:
        logits = obs @ self.W.T + self.b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def act(self, world, obs: np.ndarray, live_idx: np.ndarray) -> np.ndarray:
        if obs.shape[0] == 0:
            return np.zeros((0,), dtype=np.int32)
        probs = self._forward(obs)
        u = world.rng.random(obs.shape[0])
        cdf = np.cumsum(probs, axis=1)
        return (u[:, None] < cdf).argmax(axis=1).astype(np.int32)

    def observe(
        self,
        world,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        live_before: np.ndarray,
    ) -> None:
        if obs.shape[0] == 0:
            return
        self._obs_buf.append(obs)
        self._act_buf.append(actions)
        self._rew_buf.append(rewards[live_before])
        self._steps_since_update += 1
        if self._steps_since_update >= self.cfg.update_every:
            self.update()

    def update(self) -> None:
        if not self._obs_buf:
            return
        obs = np.concatenate(self._obs_buf, axis=0)
        act = np.concatenate(self._act_buf, axis=0)
        rew = np.concatenate(self._rew_buf, axis=0)
        # Update moving-average baseline on this batch.
        batch_mean = float(rew.mean()) if rew.size else 0.0
        self.baseline = self.cfg.baseline_decay * self.baseline + (1 - self.cfg.baseline_decay) * batch_mean
        adv = rew - self.baseline
        # Softmax grad: dL/dlogits = (action_one_hot - probs) * adv
        probs = self._forward(obs)
        onehot = np.zeros_like(probs)
        onehot[np.arange(act.size), act] = 1.0
        grad_logits = (onehot - probs) * adv[:, None]  # (B, A)
        # grad W = grad_logits.T @ obs, grad b = grad_logits.sum(0)
        gW = grad_logits.T @ obs / max(1, obs.shape[0])
        gb = grad_logits.sum(axis=0) / max(1, obs.shape[0])
        self.W += self.cfg.lr * gW.astype(np.float32)
        self.b += self.cfg.lr * gb.astype(np.float32)
        self._obs_buf.clear()
        self._act_buf.clear()
        self._rew_buf.clear()
        self._steps_since_update = 0


class IndividualAgent(BaseAgent):
    """One-step score gradient per individual. Learn after births each tick."""

    def __init__(self, world, lr=0.005):
        self.lr = lr
        self.weights = world.gene.copy()

    def act(self, world, obs, live_idx):
        newborn = live_idx[world.birth_step[live_idx] == world.step_count]
        self.weights[newborn] = world.gene[newborn]
        g = self.weights[live_idx]
        n = world.gene_dim // (world.obs_dim + 1)
        W = g[:, :-n].reshape(len(g), n, world.obs_dim)
        logits = np.einsum("nao,no->na", W, obs) + g[:, -n:]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.probs = p / p.sum(axis=1, keepdims=True)
        u = world.rng.random(len(g))
        return (u[:, None] < self.probs.cumsum(axis=1)).argmax(axis=1)

    def observe(self, world, obs, actions, rewards, live_before):
        # Never credit a replacement child for the previous occupant's action.
        keep = world.alive[live_before] & (world.birth_step[live_before] < world.step_count)
        ids = live_before[keep]
        score = -self.probs[keep]
        score[np.arange(len(ids)), actions[keep]] += 1
        score *= (self.lr * rewards[ids])[:, None]
        grad = (score[:, :, None] * obs[keep, None, :]).reshape(len(ids), world.obs_dim * score.shape[1])
        self.weights[ids] += np.concatenate((grad, score), axis=1)


class LamarckianAgent(IndividualAgent):
    """Write updates directly to the genome copied at the next reproduction."""

    def __init__(self, world, lr=0.005):
        super().__init__(world, lr)
        self.weights = world.gene
