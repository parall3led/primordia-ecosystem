import numpy as np

from primordia_ecosystem.world import World, WorldConfig, AgentConfig, UP, DOWN, STAY
from primordia_ecosystem.experiment import _make_agent


def volume(n=3):
    w = World(WorldConfig(grid_size=5, depth=6, food_regrow_prob=0),
              AgentConfig(initial_population=n), np.random.default_rng(11))
    w.spawn_founders(np.random.default_rng(12))
    w.food.fill(0)
    return w


def test_periodic_vision_movement_and_consumption():
    w = volume(1)
    w.pos[0] = 0
    w.food[0, 0, -1] = 1
    live, obs = w.observe()
    assert obs.shape == (1, 126)
    assert obs[0, :-1].reshape(5, 5, 5)[2, 2, 1] == 1
    w.step(np.array([DOWN]))
    assert w.pos[0, 2] == 5 and not w.food.any()
    assert w.last_reward[0] == 5.75
    w.step(np.array([UP]))
    assert w.pos[0, 2] == 0


def test_chain_into_stationary_agent_and_swap():
    w = volume()
    w.pos[:3] = [[1, 1, 0], [1, 1, 1], [1, 1, 2]]
    w.step(np.array([UP, UP, STAY]))
    np.testing.assert_array_equal(w.pos[:3, 2], [0, 1, 2])
    w.step(np.array([UP, DOWN, UP]))
    np.testing.assert_array_equal(w.pos[:3, 2], [1, 0, 3])
    w.step(np.array([UP, STAY, DOWN]))
    np.testing.assert_array_equal(w.pos[:3, 2], [2, 0, 3])


def test_vertical_birth_and_inheritance():
    w = volume(5)
    w.pos[:5] = [[2, 2, 2], [2, 1, 2], [2, 3, 2], [1, 2, 2], [3, 2, 2]]
    w.acfg.mutation_std = 0
    w.energy[0] = 25
    w.step(np.zeros(5, int))
    assert w.population() == 6 and w.pos[5, 2] in (1, 3)
    np.testing.assert_array_equal(w.gene[0], w.gene[5])


def test_shared_policy_and_regrowth():
    w = volume()
    w.wcfg.food_regrow_prob = 1
    agent = _make_agent("reinforce", w)
    assert agent.W.shape == (7, 126)
    live, obs, actions = w.step(np.array([UP, DOWN, UP]))
    agent.observe(w, obs, actions, w.last_reward, live)
    agent.update()
    assert agent.W.any() and w.food.all()
    assert w.snapshot()["agent_pos"].shape == (3, 3)


def test_voxel_replay_scrubbing_and_empty_layer(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from primordia_ecosystem.experiment import run
    from primordia_ecosystem.volume import Replay
    folder = run(tmp_path, mode="reinforce", grid_size=5, depth=6,
                 initial_population=1, steps=5, snapshot_every=1)
    replay = Replay(folder)
    replay.setup()
    replay.controls()
    time, layer, *_ = replay.widgets
    time.set_val(len(replay.steps)-1)
    layer.set_val((replay.pos[-1, 2] + 1) % 6)
    replay.fig.canvas.draw()
    assert "0 agents" in replay.stats.get_text()
    replay.draw(0, show_food=False)
    replay.fig.canvas.draw()
    assert "Food hidden" in replay.stats.get_text()
    plt.close(replay.fig)
