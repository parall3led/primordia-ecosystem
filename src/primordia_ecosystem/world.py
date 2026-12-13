"""Primordia ecosystem: vectorized grid world.

Design notes:
  - One world, N <= max_agents entities stored in fixed-size arrays.
  - A boolean `alive` mask selects live rows; arrays never resize mid-run.
  - Food is a (H, W) int8 grid; 0 = empty, 1 = food.
  - All per-step updates are batched NumPy ops over alive agents.
  - Deterministic given a seeded Generator.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

STAY, NORTH, SOUTH, EAST, WEST = range(5)
NUM_ACTIONS = 5
# Row/col delta per action, indexed as [action, (dy, dx)].
ACTION_DELTA = np.array(
    [[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1]], dtype=np.int32
)


@dataclass
class WorldConfig:
    grid_size: int = 40
    food_regrow_prob: float = 0.012
    initial_food_fraction: float = 0.22
    max_agents: int = 300


@dataclass
class AgentConfig:
    initial_population: int = 50
    initial_energy: float = 16.0
    move_cost: float = 0.25
    food_energy: float = 6.0
    reproduce_energy: float = 24.0
    reproduce_cost: float = 12.0
    max_age: int = 220
    obs_radius: int = 2
    mutation_std: float = 0.08


def gene_size(obs_radius: int) -> int:
    patch = (2 * obs_radius + 1) ** 2
    obs_dim = patch + 1  # patch + normalized energy
    return obs_dim * NUM_ACTIONS + NUM_ACTIONS


class World:
    def __init__(
        self,
        world_cfg: WorldConfig,
        agent_cfg: AgentConfig,
        rng: np.random.Generator,
    ):
        self.wcfg = world_cfg
        self.acfg = agent_cfg
        self.rng = rng
        H = W = world_cfg.grid_size
        self.H, self.W = H, W
        self.r = agent_cfg.obs_radius
        self.patch_side = 2 * self.r + 1
        self.obs_dim = self.patch_side ** 2 + 1
        self.gene_dim = self.obs_dim * NUM_ACTIONS + NUM_ACTIONS

        self.food = (rng.random((H, W)) < world_cfg.initial_food_fraction).astype(np.int8)

        N = world_cfg.max_agents
        self.alive = np.zeros(N, dtype=bool)
        self.pos = np.zeros((N, 2), dtype=np.int32)
        self.energy = np.zeros(N, dtype=np.float32)
        self.age = np.zeros(N, dtype=np.int32)
        self.gene = np.zeros((N, self.gene_dim), dtype=np.float32)
        self.parent = -np.ones(N, dtype=np.int32)
        self.generation = np.zeros(N, dtype=np.int32)
        self.birth_step = np.zeros(N, dtype=np.int32)
        # RL-style per-agent tracking: last-step reward and lifetime return.
        self.last_reward = np.zeros(N, dtype=np.float32)
        self.lifetime_return = np.zeros(N, dtype=np.float32)
        # Age at death for agents that have died (for lifespan tracking).
        self.death_age_log: list[int] = []
        # Return at death — used for policy-gradient / evolutionary fitness.
        self.death_return_log: list[float] = []
        self.step_count = 0
        self._next_offspring_gen = 0
        self._cached_occupancy = np.zeros((H, W), dtype=np.int32)
        # Optional event sink; set by experiment driver. Signature:
        #   sink(step:int, kind:str, **fields)
        self.event_sink = None

    # ---------- initialization ----------

    def spawn_founders(self, gene_rng: np.random.Generator, init_scale: float = 0.1):
        n0 = self.acfg.initial_population
        if n0 > self.wcfg.max_agents:
            raise ValueError("initial_population exceeds max_agents")
        idx = np.arange(n0)
        self.alive[idx] = True
        # Random non-overlapping positions.
        cells = self.rng.permutation(self.H * self.W)[:n0]
        self.pos[idx, 0] = cells // self.W
        self.pos[idx, 1] = cells % self.W
        self.energy[idx] = self.acfg.initial_energy
        self.age[idx] = 0
        self.gene[idx] = gene_rng.standard_normal((n0, self.gene_dim)) * init_scale
        self.parent[idx] = -1
        self.generation[idx] = 0
        self.birth_step[idx] = 0

    # ---------- observation ----------

    def _build_occupancy(self) -> np.ndarray:
        """(H, W) int count of live agents per cell (near-zero collisions)."""
        occ = np.zeros((self.H, self.W), dtype=np.int32)
        live = np.where(self.alive)[0]
        if live.size == 0:
            return occ
        ys = self.pos[live, 0]
        xs = self.pos[live, 1]
        np.add.at(occ, (ys, xs), 1)
        return occ

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (live_idx, obs) where obs is (n_live, obs_dim)."""
        live = np.where(self.alive)[0]
        if live.size == 0:
            return live, np.zeros((0, self.obs_dim), dtype=np.float32)
        r = self.r
        padded = np.pad(self.food, r, constant_values=0)
        ys = self.pos[live, 0, None, None] + np.arange(2 * r + 1)[None, :, None]
        xs = self.pos[live, 1, None, None] + np.arange(2 * r + 1)[None, None, :]
        patches = padded[ys, xs].reshape(live.size, -1).astype(np.float32)
        # Normalized energy (clipped to sensible scale).
        e_norm = np.clip(
            self.energy[live] / max(1.0, self.acfg.reproduce_energy), 0.0, 2.0
        )
        obs = np.concatenate([patches, e_norm[:, None]], axis=1)
        return live, obs

    # ---------- policy forward ----------

    def act(self, live: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Per-agent linear policy. Softmax sample over NUM_ACTIONS."""
        if live.size == 0:
            return np.zeros((0,), dtype=np.int32)
        g = self.gene[live]  # (n, gene_dim)
        W = g[:, : self.obs_dim * NUM_ACTIONS].reshape(live.size, NUM_ACTIONS, self.obs_dim)
        b = g[:, self.obs_dim * NUM_ACTIONS :]  # (n, NUM_ACTIONS)
        logits = np.einsum("nao,no->na", W, obs) + b
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        # Vectorized categorical sample via cumulative sum.
        u = self.rng.random(live.size)
        cdf = np.cumsum(probs, axis=1)
        actions = (u[:, None] < cdf).argmax(axis=1).astype(np.int32)
        return actions

    # ---------- step ----------

    def step(self, actions_override: np.ndarray | None = None):
        """One world step. If `actions_override` is given it must be shaped
        (n_live,) and will be used instead of the per-agent stored policy.
        This is the hook an external learner uses to drive the env."""
        live, obs = self.observe()
        actions = self.act(live, obs) if actions_override is None else actions_override
        energy_before = self.energy[live].copy()
        self._apply_moves(live, actions)
        self._eat(live)
        # Per-step reward: change in energy on this step. This is the simplest
        # signal that captures "did my action help me survive?". Downstream RL
        # agents can use it directly as a return signal.
        self.last_reward[:] = 0.0
        if live.size:
            self.last_reward[live] = self.energy[live] - energy_before
            self.lifetime_return[live] += self.last_reward[live]
        self._reproduce_and_die(live)
        self._regrow_food()
        self.step_count += 1
        return live, obs, actions

    def _apply_moves(self, live: np.ndarray, actions: np.ndarray):
        if live.size == 0:
            return
        delta = ACTION_DELTA[actions]  # (n, 2)
        target = self.pos[live] + delta
        # Toroidal wrap to keep dynamics stable.
        target[:, 0] %= self.H
        target[:, 1] %= self.W

        # Collision resolution: lowest id wins per target cell; losers stay.
        occ = self._build_occupancy()
        # Remove live agents from their current cell (they intend to leave).
        np.subtract.at(occ, (self.pos[live, 0], self.pos[live, 1]), 1)
        # Sort by id so lower ids resolve first.
        order = np.argsort(live)
        for k in order:
            ty, tx = target[k, 0], target[k, 1]
            if occ[ty, tx] == 0:
                # Accept move.
                self.pos[live[k]] = (ty, tx)
                occ[ty, tx] = 1
            else:
                # Stay: re-add to original cell.
                occ[self.pos[live[k], 0], self.pos[live[k], 1]] = 1
        # Movement cost (always paid for the decision, even if blocked).
        moved = actions != STAY
        self.energy[live] -= self.acfg.move_cost * moved.astype(np.float32)

    def _eat(self, live: np.ndarray):
        if live.size == 0:
            return
        ys, xs = self.pos[live, 0], self.pos[live, 1]
        on_food = self.food[ys, xs] == 1
        idx_eat = live[on_food]
        if idx_eat.size:
            self.energy[idx_eat] += self.acfg.food_energy
            self.food[self.pos[idx_eat, 0], self.pos[idx_eat, 1]] = 0

    def _reproduce_and_die(self, live: np.ndarray):
        if live.size == 0:
            return
        self.age[live] += 1
        # Death: energy <= 0 or age > max_age.
        die_mask = (self.energy[live] <= 0.0) | (self.age[live] > self.acfg.max_age)
        die_ids = live[die_mask]
        if die_ids.size:
            self.death_age_log.extend(int(a) for a in self.age[die_ids])
            self.death_return_log.extend(float(r) for r in self.lifetime_return[die_ids])
            if self.event_sink is not None:
                for d in die_ids:
                    cause = "age" if self.age[d] > self.acfg.max_age else "starvation"
                    self.event_sink(
                        self.step_count, "death",
                        agent=int(d), age=int(self.age[d]),
                        lifetime_return=float(self.lifetime_return[d]),
                        generation=int(self.generation[d]),
                        cause=cause,
                    )
            self.alive[die_ids] = False
            self.energy[die_ids] = 0.0
            self.age[die_ids] = 0
            self.lifetime_return[die_ids] = 0.0

        # Reproduce: energy > reproduce_energy, cell has an empty 4-neighbor.
        survivors = live[~die_mask]
        rep_mask = self.energy[survivors] >= self.acfg.reproduce_energy
        rep_parents = survivors[rep_mask]
        if rep_parents.size == 0:
            return

        occ = self._build_occupancy()
        # Try each 4-neighbor in a random order per parent.
        order = self.rng.permutation(4)
        for idx in rep_parents:
            placed = False
            py, px = self.pos[idx]
            for d_idx in order:
                dy, dx = ACTION_DELTA[d_idx + 1]  # skip STAY
                ty = (py + dy) % self.H
                tx = (px + dx) % self.W
                if occ[ty, tx] == 0:
                    # Find a free slot in agent arrays.
                    free = np.where(~self.alive)[0]
                    if free.size == 0:
                        return  # population capped
                    child = int(free[0])
                    self.alive[child] = True
                    self.pos[child] = (ty, tx)
                    self.energy[child] = self.acfg.reproduce_cost
                    self.age[child] = 0
                    self.parent[child] = idx
                    self.generation[child] = self.generation[idx] + 1
                    self.birth_step[child] = self.step_count + 1
                    # Gene inheritance with Gaussian mutation.
                    noise = self.rng.standard_normal(self.gene_dim).astype(np.float32)
                    self.gene[child] = self.gene[idx] + noise * np.float32(self.acfg.mutation_std)
                    self.lifetime_return[child] = 0.0
                    occ[ty, tx] = 1
                    self.energy[idx] -= self.acfg.reproduce_cost
                    if self.event_sink is not None:
                        self.event_sink(
                            self.step_count, "birth",
                            parent=int(idx), child=child,
                            generation=int(self.generation[child]),
                            parent_energy=float(self.energy[idx]),
                        )
                    placed = True
                    break
            # If no neighbor free, parent keeps energy and tries later.
            if not placed:
                continue

    def _regrow_food(self):
        empty = self.food == 0
        regrow = self.rng.random((self.H, self.W)) < self.wcfg.food_regrow_prob
        self.food[empty & regrow] = 1

    # ---------- snapshotting ----------

    def snapshot(self) -> dict:
        live = np.where(self.alive)[0]
        return {
            "step": self.step_count,
            "food": self.food.copy(),
            "agent_pos": self.pos[live].copy(),
            "agent_energy": self.energy[live].copy(),
            "agent_generation": self.generation[live].copy(),
        }

    def population(self) -> int:
        return int(self.alive.sum())

    def mean_generation(self) -> float:
        live = np.where(self.alive)[0]
        if live.size == 0:
            return 0.0
        return float(self.generation[live].mean())

    def mean_energy(self) -> float:
        live = np.where(self.alive)[0]
        if live.size == 0:
            return 0.0
        return float(self.energy[live].mean())
