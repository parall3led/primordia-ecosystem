"""Paired experiments specified in PROTOCOL.md."""
import argparse
from itertools import product
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .agents import IndividualAgent, LamarckianAgent, REINFORCEAgent, REINFORCEConfig
from .world import AgentConfig, WorldConfig, World

SEEDS = range(101, 106)
STEPS = 1500
MODES = ("evolution", "reinforce", "individual", "lamarckian")
RATES = (0, .0001, .00025, .0005, .001, .002, .004, .008, .012)


def trial(mode, rate, seed, events, *, habitat=None):
    cfg = WorldConfig(food_regrow_prob=rate)
    if habitat:
        cfg.grid_size, cfg.depth = habitat
        cfg.periodic_plane = cfg.depth == 1
    world = World(cfg, AgentConfig(), np.random.default_rng(seed))
    world.spawn_founders(np.random.default_rng(seed + 1))
    agent = {
        "evolution": lambda: None,
        "reinforce": lambda: REINFORCEAgent(world.obs_dim, world.n_actions),
        "individual": lambda: IndividualAgent(world),
        "lamarckian": lambda: LamarckianAgent(world),
    }[mode]()
    key = dict(mode=mode, regrowth=rate, seed=seed)

    if habitat:
        key["space"] = f"{world.ndim}D"
    vertical = 0

    def record(step, kind, **fields):
        events.write(json.dumps(dict(**key, tick=step + 1, kind=kind, **fields)) + "\n")

    world.event_sink = record
    population = np.zeros(STEPS, dtype=int)
    reward = 0.
    decisions = 0
    extinct = None
    for i in range(STEPS):
        override = None
        if agent:
            live, obs = world.observe()
            override = agent.act(world, obs, live)
        live, obs, actions = world.step(override)
        if agent:
            agent.observe(world, obs, actions, world.last_reward, live)
        reward += float(world.last_reward.sum())
        decisions += len(live)
        if habitat:
            vertical += int(np.count_nonzero(actions >= 5))
        population[i] = world.population()
        if not population[i]:
            extinct = i + 1
            break
    if habitat:
        key["vertical_attempts"] = vertical
    for end in range(25, STEPS + 1, 25):
        yield dict(**key, tick=end, population=population[end-1],
                   block_mean=population[end-25:end].mean(),
                   extinction_tick=extinct or "", reward_per_action=reward/decisions,
                   decisions=decisions, late_population=population[-500:].mean())


def plot(out, groups, sweep):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax, detail = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
    ax.grid(axis="y", alpha=.2)
    if sweep:
        times = np.array([[r[-1]["extinction_tick"] or STEPS for r in group]
                          for group in groups.values()])
        x = np.arange(len(groups))
        ax.plot(x, times.mean(axis=1), color="#146477", label="Mean capped duration")
        ax.scatter(np.repeat(x, len(SEEDS)), times.ravel(), alpha=.45, label="Seed")
        detail.bar(x, [sum(not r[-1]["extinction_tick"] for r in group)
                       for group in groups.values()], color="#146477")
        for panel in (ax, detail):
            panel.set_xticks(x, [f"{p:g}" for p in groups], rotation=55)
            panel.set_xlabel("Regrowth probability per empty cell per tick")
        ax.set_ylabel("Ticks to extinction (capped at 1,500)")
        detail.set_ylabel("Worlds surviving out of five")
        fig.suptitle("Evolution under resource scarcity", weight="bold")
    else:
        for i, (mode, group) in enumerate(groups.items()):
            series = [[row["block_mean"] for row in run] for run in group]
            line, = ax.plot([row["tick"] for row in group[0]], np.mean(series, axis=0),
                            label=mode, linestyle=["-", "--", ":", "-."][i])
            detail.scatter([i]*len(group), [run[-1]["late_population"] for run in group],
                           color=line.get_color(), alpha=.65)
        detail.set_xticks(range(len(groups)), list(groups), rotation=35)
        detail.set_ylabel("Mean population per seed, ticks 1,001–1,500")
        ax.set(xlabel="Tick", ylabel="Mean population (25-tick blocks, five seeds)")
        fig.suptitle(f"Policy comparison at {group[0][0]['regrowth']} regrowth", weight="bold")
    ax.legend(frameon=False)
    fig.savefig(out / "curves.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("bakeoff", "regrowth", "scarce", "spatial"))
    args = parser.parse_args()
    sweep = args.study == "regrowth"
    out = Path("results/runs") / args.study
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seeds=list(SEEDS), steps=STEPS, world=asdict(WorldConfig()),
                  agents=asdict(AgentConfig()), shared=asdict(REINFORCEConfig()),
                  individual_lr=0.005, numpy=np.__version__)
    spatial = args.study == "spatial"
    habitats = [(40, 1), (10, 16)] if spatial else [None]
    if spatial:
        config["habitats"] = [asdict(WorldConfig(grid_size=g, depth=d,
                               periodic_plane=d == 1, food_regrow_prob=.001))
                               for g, d in habitats]
        del config["world"]
    rate = .001 if args.study in ("scarce", "spatial") else WorldConfig().food_regrow_prob
    conditions = ([("evolution", p) for p in RATES] if sweep else
                  [(m, rate) for m in MODES])
    if spatial:
        conditions = conditions[:2]
    config["conditions"] = conditions
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    groups = {}
    with (out / "events.jsonl").open("w") as events, (out / "metrics.csv").open("w") as metrics:
        writer = None
        for (mode, rate), habitat in product(conditions, habitats):
            label = f"{mode} {'2D' if habitat[1] == 1 else '3D'}" if spatial else mode
            group = groups[rate if sweep else label] = []
            for seed in SEEDS:
                rows = list(trial(mode, rate, seed, events, habitat=habitat))
                if writer is None:
                    writer = csv.DictWriter(metrics, rows[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                group.append(rows)
            print(label, rate, [(r[-1]["extinction_tick"], r[-1]["late_population"],
                               round(r[-1]["reward_per_action"], 5)) for r in group], flush=True)
    plot(out, groups, sweep)


if __name__ == "__main__":
    main()
