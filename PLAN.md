# Curiosity Ecosystem

## Big question

What social behavior emerges when simple agents must survive in a shared world, and how much depends on their incentives, memory, and ability to communicate?

The project is a researchable artificial ecosystem, not a claim that simulated creatures reproduce real biology. Its long-term potential comes from a stable small world that can host many experiments in cooperation, competition, conventions, learning, and evolution.

## First experiment

Create a grid world with renewable food, simple energy budgets, movement, and reproduction. Begin with agents controlled by small policies and a clear observation/action interface. Establish a non-learning baseline, then train agents in a fixed environment. Track population size, survival, food distribution, movement, and behavior across generations.

Keep the first world small enough to run many seeds quickly. Do not start with a large neural simulation. The first result should be an inspectable replay and a demonstration that changing one world rule produces a measurable change in population behavior.

## Architecture

```text
World rules and resources
          ↓
Agent observations ──→ policy and memory
          ↓                    ↓
       actions ←──────── action selection
          ↓
World transition and reward
          ↓
Population records ──→ metrics, lineage, replay
          ↓
Training and evolution controller
```

The main constraint is producing many generations and independent runs quickly enough to compare outcomes. Separate world dynamics from agents, learning algorithms, and experiment protocols. Make the world step deterministic given actions and a seed. Represent agents and resources in dense arrays, update them in batches, and avoid per-agent Python work in the hot loop where practical. Training should run without rendering and retain only compact summaries plus occasional sampled trajectories. Replay reads those saved trajectories in a separate process.

```text
Seeded batched worlds → vectorized observations → shared policy inference
          ↑                                         ↓
          └──────── batched actions and transitions ←┘
                              ↓
             rewards, births, deaths, lineage summaries
                              ↓
       learner / evolutionary selector → checkpointed population
                              ↓
               held-out runs and replay capture
```

Begin with scripted policies and simple evolutionary search over small policy parameters. This gives a cheap baseline and may suit inherited traits better than gradient RL. Add PPO or another policy-gradient method for within-lifetime learning when the task has a useful reward signal. Treat population evolution and individual learning as separate, swappable components. Avoid independent neural networks for every creature at first. Shared policies with agent-local state are far cheaper and make controlled comparisons easier.

## Growth path

1. **Ecology baseline** — resource growth, energy, movement, lifespan, reproduction, population metrics, and repeatable seeds.
2. **Individual learning** — policy learning during an agent's lifetime, with observations and actions logged for replay.
3. **Generational change** — compare learned behavior passed forward through parameters, behavior passed through offspring training, and no inheritance.
4. **Social complexity** — add local signals, limited communication, cooperative tasks, or contested resources as separate experimental modules.
5. **Changing worlds** — introduce seasons, disturbances, and resource shifts to study adaptation and collapse.
6. **Open-ended experiments** — allow configurable rules, larger populations, long-running jobs, checkpoints, and branching experiments from saved worlds.
7. **Scientific extensions** — test population diversity, specialization, norms, and the stability of cooperation across seeds and conditions.

Keep a fast simulation tier for training and a slower, more detailed tier for selected evaluation runs. Add parallel seeds before increasing visual or physical detail. If profiling shows the world update is the bottleneck, move that update into compiled or vectorized code while preserving the same environment contract.

## Research questions

- Under which resource conditions does cooperation persist, if at all?
- Does communication emerge when it has a cost and can be deceptive?
- How do memory and individual learning affect population diversity?
- Does selection for short-term survival produce fragile populations under environmental change?
- Which behaviors are robust across random seeds, and which are accidents of one run?

## Evaluation principles

Treat observed behavior as evidence about the chosen simulation rules, not evidence about nature in general. Compare controlled variants that differ by one rule. Run many seeds, track population extinction as well as average reward, and preserve complete configuration and lineage metadata for every result. Include simple scripted agents as sanity-check baselines.

## Suggested repository shape

```text
src/curiosity_ecosystem/
  world.py
  agents.py
  resources.py
  learning.py
  evolution.py
  experiments.py
  replay.py
configs/
tests/
results/
```

Keep the simulation and experiment definitions small and composable. Start with one species and a handful of actions. Measure world steps per second, generations per hour, and outcome variance across seeds. Add multi-agent RL only when simple policies establish that learning is needed. Optimize for useful, reproducible comparisons per hour, not population size alone.
