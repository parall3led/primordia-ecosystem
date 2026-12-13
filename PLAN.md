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

Separate world dynamics from agents, learning algorithms, and experiment protocols. Use a deterministic step function with seeded randomness. Start with a Python environment and vectorized arrays if needed. Store concise episode summaries and sampled trajectories rather than every internal value. Provide a replay viewer that can show agents, resources, births, deaths, and communication events.

## Growth path

1. **Ecology baseline** — resource growth, energy, movement, lifespan, reproduction, population metrics, and repeatable seeds.
2. **Individual learning** — policy learning during an agent's lifetime, with observations and actions logged for replay.
3. **Generational change** — compare learned behavior passed forward through parameters, behavior passed through offspring training, and no inheritance.
4. **Social complexity** — add local signals, limited communication, cooperative tasks, or contested resources as separate experimental modules.
5. **Changing worlds** — introduce seasons, disturbances, and resource shifts to study adaptation and collapse.
6. **Open-ended experiments** — allow configurable rules, larger populations, long-running jobs, checkpoints, and branching experiments from saved worlds.
7. **Scientific extensions** — test population diversity, specialization, norms, and the stability of cooperation across seeds and conditions.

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

Keep the simulation and experiment definitions small and composable. Start with one species and a handful of actions. Add multi-agent RL only after the environment produces clear, inspectable outcomes with simple policies.
