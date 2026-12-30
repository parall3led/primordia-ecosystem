# Primordia Ecosystem

![A disc of thousands of fine colored lines growing outward from the center, with some colors spreading and others ending](docs/family-tree.webp)

*Every life in the [headline run](#what-the-headline-run-shows), colored by founding family. The 50 founders start
at the center, time runs outward, and a line ends where an agent dies.*

A tiny, vectorized multi-agent ecosystem for studying what emerges when simple
agents must survive on a shared, renewable resource — and how that behavior
changes across generations under evolutionary and/or reinforcement-learning
pressure.

> Research direction and architecture are in [`PLAN.md`](./PLAN.md). The first
> working experiment and how to reproduce it are below.

## Explore the 3D habitat

![3D habitat rotating through 1,500 ticks with a synchronized population chart](results/runs/spatial/replay.gif)

Start a **live 3D population** or inspect the recorded REINFORCE run.

```bash
PYTHONPATH=src python3 -m primordia_ecosystem.gui --grid-size 10 --depth 16
```

For the recorded 3D trial, run

```bash
PYTHONPATH=src python3 -m primordia_ecosystem.volume results/runs/spatial
```

Drag to rotate, scroll to zoom, hide food, or select a Z layer (−1 shows
all). Mint squares mark food. Agent colors range from violet at zero energy
to pale yellow at 24 or above. Counts reflect the selected layer. The chart
tracks the entire population. The replay lets you scrub time. The live
evolution tuner shows the last 400 ticks and lets you change the environment
while agents move. [Open a high-resolution still](results/runs/spatial/volume.png).

Train a new population in a 10×10×16 habitat. Use `--mode evolution` for
inherited policies. Omit `--depth` for the original 2D simulation.

```bash
export PYTHONPATH=src
python3 -m primordia_ecosystem.experiment --grid-size 10 --depth 16 \
  --mode reinforce --steps 1500 --food-regrow .001 --seed 101 --run-id voxel_demo
python3 -m primordia_ecosystem.volume results/runs/voxel_demo
```

The third axis adds up and down to the five original actions. Food,
movement, births, collisions and observations all use voxel coordinates
(row, column, depth). At radius two, a policy sees a 5×5×5 patch and energy.
The [matched survival study](results/runs/spatial/REPORT.md) found that
all 20 worlds survived, with smaller late populations in 3D for both policies.

## Original 2D run

![learning curves](results/runs/main/curves.png)

The animated replay — GitHub renders this inline:

![world replay](results/runs/main/replay.gif)

Full headline report with per-run findings, death-cause breakdown, and
interpretation:
**[`results/runs/main/REPORT.md`](results/runs/main/REPORT.md)**.

Durable cross-run log (notable events auto-flagged + hand-written insights):
**[`results/learnings.md`](results/learnings.md)**.

## What this is

- **Vectorized grid world** — a 40×40 toroidal grid with renewable food.
  NumPy only; no RL framework. Deterministic given a seed.
- **Up to ~300 agents** step in lockstep. Each carries a small per-agent
  policy, lives, eats, reproduces, dies from starvation or old age.
- **Two learning modes** share the same env:
  - `evolution` (default) — per-agent policy weights stored in-world,
    inherited at reproduction with Gaussian mutation.
  - `reinforce` — shared-policy REINFORCE (pure NumPy) with a moving-average
    baseline, driven by the per-agent reward signal the env already exposes.
- **~3,000 steps in ~2 seconds on CPU**. Every architectural decision is in
  service of iteration speed; see "Design" below.
- **Three layers of logging**:
  - `metrics.csv` — one row per snapshot: population, mean energy, max gen,
    diversity, mean reward, mean lifetime return, cumulative deaths.
  - `events.jsonl` — one line per birth/death with parent, generation, death
    cause, and lifetime return. ~8k events for the headline run.
  - `observations.md` + `results/learnings.md` — human-readable summaries,
    with the analyzer flagging extinction, boom/bust, deep-generation runs.

## Reinforcement-learning architecture

Even in evolution mode the env is RL-shaped — the design choice that matters:

```
env.observe()        →  obs    (n_live, obs_dim)
agent.act(obs)       →  actions (n_live,)
env.step(actions)    →  per-agent `last_reward`, `lifetime_return`
agent.observe(...)   →  rewards handed back to the learner
agent.update()       →  policy-gradient step (or evolutionary no-op)
```

- The reward signal is **per-step change in agent energy** (eating adds energy;
  moving costs energy; reproduction transfers are excluded). That's the simplest signal that
  captures survival utility.
- `World.lifetime_return` is the per-agent cumulative reward from birth. At
  death it is appended to `death_return_log` and emitted as an event, so
  evolutionary selection and policy-gradient learning can both use it.
- `BaseAgent` is the seam. `WorldInlineAgent` is the evolutionary baseline.
  `REINFORCEAgent` is a working pure-NumPy policy-gradient implementation —
  tiny linear policy, baseline from a decaying average of immediate rewards,
  update every 50 steps.
- Adding a new RL algorithm (actor-critic, PPO, etc.) is a new
  `BaseAgent` subclass; the env does not change.

## Reproducing the headline run

```bash
cd ~/curiosity-ecosystem
# Evolutionary mode (headline above)
PYTHONPATH=src python3 -m primordia_ecosystem.experiment \
    --steps 3000 --snapshot-every 15 --run-id main
PYTHONPATH=src python3 -m primordia_ecosystem.visualize results/runs/main
PYTHONPATH=src python3 -m primordia_ecosystem.report    results/runs/main
PYTHONPATH=src python3 -m primordia_ecosystem.lineage   results/runs/main  # which founders have living descendants

# REINFORCE mode (shared-policy RL replaces evolutionary inheritance)
PYTHONPATH=src python3 -m primordia_ecosystem.experiment \
    --mode reinforce --steps 2000 --run-id rl_v1
PYTHONPATH=src python3 -m primordia_ecosystem.visualize results/runs/rl_v1
PYTHONPATH=src python3 -m primordia_ecosystem.report    results/runs/rl_v1
```

## Interactive tuner (local GUI)

```bash
PYTHONPATH=src python3 -m primordia_ecosystem.gui
```

Opens a matplotlib window with:

- The default plane colors agents by generation. Add `--grid-size 10 --depth 16` for 3D with energy colors.
- Rolling population plot.
- Sliders for `food regrow p`, `mutation std`, `move cost`, `reproduce E` —
  they take effect on the next step.
- Pause/Resume and Reset (Reset respawns with the current slider values).
- Keyboard: `space` pause, `r` reset.

The GUI needs an interactive matplotlib backend (TkAgg or similar). GitHub
itself only renders the baked `replay.gif`; the tuner is for local play.

## Artifacts written per run

Written to `results/runs/<run_id>/`:

| File | Contents |
|---|---|
| `metrics.csv` | per-snapshot time series (10 columns incl. reward + return) |
| `events.jsonl` | one line per birth/death with full detail |
| `snapshots.npz` | sampled world states for the animated replay |
| `curves.png` | 4-panel summary (population, max gen, diversity, deaths) |
| `replay.gif` | animated 2D population or orbiting 3D habitat |
| `observations.md` | auto-analyzer's notable events for this run |
| `REPORT.md` | self-contained findings report (embeds figures) |
| `config.json` | full config dump for reproducibility |

Plus `results/learnings.md` is appended at every run — durable cross-run log.

## What the headline run shows

Starting from 50 random-genome founders, over 3,000 steps:

- Population saturates the cap of 300 within ~70 steps and holds.
- Reaches **generation 29**, with **~4,400 births** and **~4,100 deaths**.
- **89.5% of deaths are old-age**, 10.5% starvation — the evolved genomes
  find food reliably enough that mortality is demographic rather than
  resource-driven. An early tuning pass where food was abundant never
  reached deep generations because the pop pinned at the agent cap before
  mutation could matter; tightening food regrowth fixed that.
- Mean lifetime return at death is **+33.55** — the typical agent collects
  more energy than it spends, a necessary condition for a self-sustaining
  lineage.
- Genetic diversity grows from `1.6` → `5.2` (mean pairwise L2 across a
  64-agent sample) while ancestry narrows. By the end only 2 of the 50
  founders have living descendants, and one of them accounts for 286 of the
  300 survivors ([count them yourself](#reproducing-the-headline-run)). So
  most of the final diversity comes from mutations within one family.

Details and interpretation in [`results/runs/main/REPORT.md`](results/runs/main/REPORT.md).

## Design choices that matter

- `world.py` stores agents as fixed-size parallel arrays with an `alive`
  mask. No per-agent Python objects in the hot loop.
- Observations are built in one batched slice over a padded food grid
  (`np.pad` + fancy indexing), not per-agent `for` loops.
- Policy forward is a single `einsum` across all live agents.
- Collision resolution for movement is the one explicit Python loop over
  agents — small enough to be harmless, first target if profiling says it
  dominates.
- Snapshots are sparse (every ~30 steps). Metrics are compact (CSV rows);
  replay data is heavier (sampled trajectories) and written once at end.
  Different cadences for different downstream consumers, on purpose.

## Follow-up experiments

- [Policy bake-off](results/runs/bakeoff/REPORT.md) — all four policies tied at the cap.
- [Extinction sweep](results/runs/regrowth/REPORT.md) — one of five survived at 0.0005 regrowth.
- [Exploratory scarcity comparison](results/runs/scarce/REPORT.md) — shared RL matched or exceeded evolution in three of five pairs.

See the [paired protocol](PROTOCOL.md) and [hardware roadmap](HARDWARE.md).
These comparison runs produce CSV, JSONL, configuration and curves. Reports
and cross-run notes are hand-written. Regenerate data and plots with

```bash
for study in bakeoff regrowth scarce; do
    PYTHONPATH=src python3 -m primordia_ecosystem.bakeoff "$study"
done
```

## Layout

```
src/primordia_ecosystem/
  world.py          vectorized grid world; reward signal; event hook
  evolution.py      mutation + diversity metric
  agents.py         BaseAgent + WorldInlineAgent + REINFORCEAgent
  events.py         JSONL event sink + summary
  learnings.py      analyzer + markdown log writers
  bakeoff.py        paired policy and food renewal experiments
  experiment.py     CLI: runs a world, logs metrics + events
  visualize.py      CLI: curves PNG + replay GIF
  report.py         CLI: findings REPORT.md with embedded figures
  lineage.py        CLI: which founders have living descendants
  gui.py            CLI: live interactive 2D or 3D tuner
  volume.py         CLI: interactive 3D replay and PNG export
  habitat.py        shared 3D scene and population history
configs/
  default.yaml      reference config (dataclass defaults are source of truth)
results/
  learnings.md      durable append-only cross-run log
  runs/<run_id>/    per-run artifacts
tests/
  test_world.py     smoke tests
```
