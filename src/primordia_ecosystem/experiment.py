"""Primordia experiment loop: run a world, log metrics + events, snapshot for replay.

Supports two modes via `--mode`:
  - `evolution` (default): per-agent policy stored in the world, inherited
    with Gaussian mutation at reproduction. No gradient learning.
  - `reinforce`: shared-policy REINFORCE on top of the per-agent reward signal
    exposed by the world. Mutation at reproduction becomes exploration noise.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import datetime as _dt
import numpy as np

from .world import World, WorldConfig, AgentConfig
from .evolution import genetic_diversity
from . import learnings as learnings_mod
from .events import JsonlEventLogger
from .agents import WorldInlineAgent, REINFORCEAgent


def _make_agent(mode: str, world: World):
    mode = mode.lower()
    if mode == "evolution":
        return WorldInlineAgent()
    if mode == "reinforce":
        return REINFORCEAgent(obs_dim=world.obs_dim, n_actions=world.n_actions)
    raise ValueError(f"unknown mode: {mode}")


def run(
    out_dir: Path,
    *,
    mode: str = "evolution",
    seed: int = 7,
    steps: int = 4000,
    snapshot_every: int = 20,
    grid_size: int = 40,
    depth: int = 1,
    initial_population: int = 50,
    max_agents: int = 300,
    mutation_std: float = 0.08,
    food_regrow: float = 0.012,
    run_id: str | None = None,
    log_events: bool = True,
) -> Path:
    if run_id is None:
        run_id = _dt.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    gene_rng = np.random.default_rng(seed + 1)
    wcfg = WorldConfig(
        grid_size=grid_size, depth=depth,
        food_regrow_prob=food_regrow,
        max_agents=max_agents,
    )
    acfg = AgentConfig(
        initial_population=initial_population,
        mutation_std=mutation_std,
    )
    world = World(wcfg, acfg, rng)
    world.spawn_founders(gene_rng)
    agent = _make_agent(mode, world)

    event_sink = None
    if log_events:
        event_sink = JsonlEventLogger(run_dir / "events.jsonl")
        world.event_sink = event_sink

    # Metrics streamed to CSV to avoid holding a big list in memory.
    csv_path = run_dir / "metrics.csv"
    snapshots: list[dict] = []
    diversity_rng = np.random.default_rng(seed + 2)
    reward_window: list[float] = []

    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["step", "population", "mean_energy", "mean_generation", "max_generation",
             "food_count", "diversity", "cum_deaths", "mean_reward_per_live",
             "mean_lifetime_return"]
        )
        for t in range(steps):
            # One step with the agent selecting actions (or None for inline evo).
            live_idx = np.where(world.alive)[0]
            if live_idx.size:
                _, obs = world.observe()
                actions_override = agent.act(world, obs, live_idx)
            else:
                obs = np.zeros((0, world.obs_dim), dtype=np.float32)
                actions_override = None
            live, obs_used, actions = world.step(actions_override=actions_override)
            # Hand rewards back to the agent for learning.
            agent.observe(world, obs_used, actions, world.last_reward, live)

            step_mean_reward = (
                float(world.last_reward[live].mean()) if live.size else 0.0
            )
            reward_window.append(step_mean_reward)
            if t % snapshot_every == 0 or t == steps - 1:
                live_now = np.where(world.alive)[0]
                max_gen = int(world.generation[live_now].max()) if live_now.size else 0
                div = (
                    genetic_diversity(world.gene[live_now], rng=diversity_rng)
                    if live_now.size else 0.0
                )
                mean_ret = (
                    float(world.lifetime_return[live_now].mean()) if live_now.size else 0.0
                )
                writer.writerow([
                    t,
                    world.population(),
                    f"{world.mean_energy():.4f}",
                    f"{world.mean_generation():.4f}",
                    max_gen,
                    int(world.food.sum()),
                    f"{div:.4f}",
                    len(world.death_age_log),
                    f"{step_mean_reward:.4f}",
                    f"{mean_ret:.4f}",
                ])
                if t % (snapshot_every * 2) == 0 or t == steps - 1:
                    snapshots.append(world.snapshot())
            if world.population() == 0:
                live_now = np.where(world.alive)[0]
                writer.writerow([t + 1, 0, 0.0, 0.0, 0, int(world.food.sum()), 0.0,
                                 len(world.death_age_log), 0.0, 0.0])
                snapshots.append(world.snapshot())
                break

    # Final agent update (flushes REINFORCE buffer, no-op for evo).
    agent.update()

    # Persist snapshots compactly.
    snap_path = run_dir / "snapshots.npz"
    fields = ("agent_pos", "agent_energy", "agent_generation")
    if world.ndim == 3:
        # Ragged frames as numeric arrays so a viewer can load without pickle.
        arrays = {k: np.concatenate([s[k] for s in snapshots]) for k in fields}
        arrays["offsets"] = np.cumsum([0] + [len(s["agent_pos"]) for s in snapshots])
    else:
        arrays = {k: np.array([s[k] for s in snapshots], dtype=object) for k in fields}
    np.savez_compressed(snap_path, steps=np.array([s["step"] for s in snapshots]),
                        food=np.stack([s["food"] for s in snapshots]), **arrays)

    # Config dump for reproducibility.
    (run_dir / "config.json").write_text(json.dumps({
        "seed": seed, "steps": steps, "snapshot_every": snapshot_every,
        "mode": mode,
        "world": asdict(wcfg), "agent": asdict(acfg),
        "run_id": run_id,
    }, indent=2))

    # Close event stream.
    if event_sink is not None and hasattr(event_sink, "close"):
        event_sink.close()  # type: ignore[attr-defined]

    # Load metrics back for analysis (cheap re-read).
    pops, max_gens = [], []
    with csv_path.open() as fh:
        next(fh)  # header
        for row in csv.reader(fh):
            pops.append(int(row[1]))
            max_gens.append(int(row[4]))
    obs = learnings_mod.analyze(
        run_id=run_id,
        seed=seed,
        population=np.array(pops),
        mean_gen=np.array(max_gens),
        death_ages=world.death_age_log,
        total_steps=world.step_count,
    )
    learnings_mod.write_run_observations(obs, run_dir)
    learnings_mod.append_to_learnings(obs, out_dir / "learnings.md")
    return run_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--mode", type=str, default="evolution",
                   choices=["evolution", "reinforce"])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--depth", type=int, default=1, help="1 for legacy 2D, >1 for voxels")
    p.add_argument("--grid-size", type=int, default=40)
    p.add_argument("--initial-population", type=int, default=50)
    p.add_argument("--max-agents", type=int, default=300)
    p.add_argument("--mutation-std", type=float, default=0.08)
    p.add_argument("--food-regrow", type=float, default=0.012)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--no-events", action="store_true",
                   help="Skip per-event JSONL log (faster on long runs)")
    args = p.parse_args()
    out = run(
        args.out,
        mode=args.mode,
        seed=args.seed, steps=args.steps, snapshot_every=args.snapshot_every,
        grid_size=args.grid_size, depth=args.depth, initial_population=args.initial_population,
        max_agents=args.max_agents, mutation_std=args.mutation_std,
        food_regrow=args.food_regrow, run_id=args.run_id,
        log_events=not args.no_events,
    )
    print(f"Run artifacts written to: {out}")


if __name__ == "__main__":
    main()
