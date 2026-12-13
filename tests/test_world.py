"""Smoke tests: a world steps, dies, reproduces, and respects the agent cap."""
from __future__ import annotations

import numpy as np

from primordia_ecosystem.world import World, WorldConfig, AgentConfig


def _tiny_world(seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    wcfg = WorldConfig(grid_size=12, max_agents=30, food_regrow_prob=0.05)
    acfg = AgentConfig(initial_population=10, max_age=80)
    w = World(wcfg, acfg, rng)
    w.spawn_founders(np.random.default_rng(seed + 1))
    return w


def test_initial_state_ok():
    w = _tiny_world()
    assert w.population() == 10
    # Initial energies positive, ages zero.
    live = np.where(w.alive)[0]
    assert (w.energy[live] > 0).all()
    assert (w.age[live] == 0).all()


def test_world_steps_without_crashing():
    w = _tiny_world()
    for _ in range(50):
        w.step()
    # Deterministic result for seed=0 — just assert something non-degenerate.
    assert w.step_count == 50
    assert w.population() <= 30  # agent cap respected


def test_deaths_eventually_logged():
    w = _tiny_world()
    for _ in range(200):
        w.step()
    # Over 200 steps with max_age=80 we expect at least one death.
    assert len(w.death_age_log) > 0


def test_inheritance_and_slot_reuse():
    from primordia_ecosystem.agents import IndividualAgent, LamarckianAgent
    for cls in (IndividualAgent, LamarckianAgent):
        w = _tiny_world()
        w.acfg.mutation_std = 0
        w.food.fill(0)
        agent = cls(w)
        original = w.gene[0].copy()
        live, obs = w.observe()
        agent.act(w, obs, live)
        live, obs, actions = w.step(np.ones(len(live), dtype=int))
        agent.observe(w, obs, actions, w.last_reward, live)
        learned = agent.weights[0].copy()
        assert not np.array_equal(original, learned)
        w.energy[0] = 30
        w.energy[1] = 0
        w.food.fill(0)
        agent.act(w, w.observe()[1], live)
        live, obs, actions = w.step(np.ones(len(live), dtype=int))
        agent.observe(w, obs, actions, w.last_reward, live)
        assert w.parent[1] == 0
        agent.act(w, w.observe()[1], live)
        np.testing.assert_array_equal(agent.weights[1], learned if cls is LamarckianAgent else original)
