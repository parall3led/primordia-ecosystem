# Survival on a plane and in a volume

**All 20 worlds survived to tick 1,500.** Both policies sustained smaller
late populations in the volume on all five paired seeds. The average
decline was 6.64 agents for evolution and 7.92 for shared REINFORCE.

| Policy | Habitat | Worlds surviving | Mean late population | Mean reward per action | Vertical attempts |
|---|---|---:|---:|---:|---:|
| Evolution | 40×40 | 5/5 | 43.94 | 0.01557 | — |
| Evolution | 10×10×16 | 5/5 | 37.31 | 0.01804 | 26.82% |
| REINFORCE | 40×40 | 5/5 | 41.41 | 0.01044 | — |
| REINFORCE | 10×10×16 | 5/5 | 33.49 | 0.01775 | 28.67% |

![Population trajectories and per-seed late means](curves.png)

**Pearl** kept the total cell count, founders (50), cap (300), initial
food fraction (22%) and regrowth probability (0.001) fixed. Seeds 101–105
pair initial flat cell indices. Trajectories diverge. The comparison plane
uses the volume's periodic vision and exclusive cells. Historical 2D runs
retain their original edge and collision behavior.

**Thrun** uses a discrete torus with equal movement costs along every axis.
A stationary occupant keeps its cell. Among competing incoming moves the
lowest slot wins, subject to blocking by agents that end up staying. Swaps
are allowed. Birth needs a free face neighbor. There is no gravity.

**Nagel** counts 125 local food indicators plus normalized energy in 3D,
versus 25 plus energy in 2D. Agents cannot see other agents or absolute
coordinates. Thin volumes can show the same voxel multiple times under
wrapping. The tested dimensions avoid that aliasing.

**Abbeel** initialized each policy from scratch. Evolution selects mutated
offspring through survival. Shared REINFORCE updates every 50 steps using
immediate energy change before reproduction. Vertical attempts are pooled
over decisions, including blocked moves. Uniform sampling already selects
up or down 28.57% of the time. Usage alone does not show learned preference.

**Van Fraassen** averages population over ticks 1,001–1,500 and then over
seeds. Mean reward per action averages each seed's full-run ratio. Higher
reward per decision in 3D coexists with fewer agents competing for food.
The study varies geometry, action count and model size together. It does
not isolate a cause or establish transfer to new worlds.

## Inspect or reproduce

![REINFORCE on seed 101 at tick 201](volume.png)

[Watch the rotating 3D replay](replay.gif). Its 76 frames use the recorded
positions and food grids. The vertical line follows the current tick on the
whole-population chart. The camera rotates once over the trial.

From the repository root, open the bundled replay, export the GIF or regenerate the sweep.

```bash
export PYTHONPATH=src
python3 -m primordia_ecosystem.volume results/runs/spatial
python3 -m primordia_ecosystem.visualize results/runs/spatial
python3 -m primordia_ecosystem.bakeoff spatial
```

The [metrics](metrics.csv) contain 25-tick summaries. Vertical attempts,
decisions, reward per action, late population and extinction tick are
whole-trial values repeated on each row. Blank extinction means censored at
1,500. [Events](events.jsonl) record births and deaths. See [config](config.json)
and the [protocol](../../../PROTOCOL.md).

The bundled [snapshots](snapshots.npz) come from a separate deterministic
replay of the 3D shared policy with seed 101. Regenerate them and the still
with the following commands.

```bash
export PYTHONPATH=src
python3 -m primordia_ecosystem.experiment --grid-size 10 --depth 16 \
  --food-regrow .001 --mode reinforce --seed 101 --steps 1500 \
  --snapshot-every 10 --run-id voxel_demo
python3 -m primordia_ecosystem.volume results/runs/voxel_demo --frame 10 --png volume.png
```
