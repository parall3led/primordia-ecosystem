import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from primordia_ecosystem.events import JsonlEventLogger
from primordia_ecosystem.lineage import surviving_families
from primordia_ecosystem.world import AgentConfig, World, WorldConfig

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"


def log(run_dir, founders, events=()):
    (run_dir / "config.json").write_text(json.dumps({"agent": {"initial_population": founders}}))
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_families_match_genomes_when_nothing_mutates(tmp_path):
    # Without mutation every descendant keeps its founder's genome, so the
    # genomes give the families without reading the log.
    world = World(WorldConfig(grid_size=20, max_agents=60),
                  AgentConfig(initial_population=20, mutation_std=0.0, max_age=60),
                  np.random.default_rng(3))
    world.spawn_founders(np.random.default_rng(4))
    founders = {world.gene[i].tobytes(): i for i in range(20)}
    log(tmp_path, 20)
    world.event_sink = JsonlEventLogger(tmp_path / "events.jsonl")
    for _ in range(300):
        world.step()
    world.event_sink.close()
    kinds = Counter(json.loads(line)["kind"] for line in (tmp_path / "events.jsonl").open())
    expected = Counter(founders[world.gene[i].tobytes()] for i in np.flatnonzero(world.alive))
    assert kinds["birth"] > 60            # so slots were reused
    assert 1 < len(expected) < 20         # so some families ended and some did not
    assert surviving_families(tmp_path) == expected


def test_reused_slot_belongs_to_its_new_parent(tmp_path):
    log(tmp_path, 2, [
        {"kind": "death", "agent": 0},
        {"kind": "birth", "parent": 1, "child": 0, "generation": 1},
        {"kind": "birth", "parent": 0, "child": 2, "generation": 2},
    ])
    assert surviving_families(tmp_path) == {1: 3}


def test_log_that_does_not_add_up_is_refused(tmp_path):
    log(tmp_path, 1, [{"kind": "birth", "parent": 5, "child": 1, "generation": 1}])
    with pytest.raises(ValueError, match="event 1"):
        surviving_families(tmp_path)
    with pytest.raises(ValueError, match="several worlds"):
        surviving_families(RUNS / "scarce")


def test_recorded_run_matches_readme():
    assert surviving_families(RUNS / "main") == {8: 286, 7: 14}
