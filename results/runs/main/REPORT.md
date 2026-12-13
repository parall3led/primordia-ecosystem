# Primordia Report — main

- Mode: `evolution`
- Seed: `7`
- Steps: 3000
- Grid: 40×40  ·  max agents: 300
- Mutation std: 0.08  ·  food regrow p: 0.012

## Headline numbers

| Metric | Value |
|---|---|
| Peak population | 300 |
| Final population | 300 |
| Max generation reached | 29 |
| Cumulative deaths | 4123 |
| Births logged (events.jsonl) | 4373 |
| Deaths logged (events.jsonl) | 4123 |
| Mean lifetime return at death | 33.55 |
| Mean lifetime return (live, final) | 18.91 |
| Diversity start → end | 1.65 → 5.16 |

## Death causes

- **age**: 3690 (89.5%)
- **starvation**: 433 (10.5%)

## Figures

![learning curves](./curves.png)

![world replay](./replay.gif)

## Auto-analyzer notes

# Observations: main

- Seed: `7`
- Steps: 3000
- Final population: 300
- Peak population: 300
- Max generation: 29
- Mean lifespan (steps): 209.1
- Population std: 23.70
- Extinction step: n/a

## Notable

- Reached generation 29 — evolution produced multi-generation lineages.
- Mean lifespan 209.1 steps — agents live long enough to exhibit learned/inherited strategies.

## Interpreting these numbers

The population reached and held the resource ceiling. This means selection pressure is dominated by the agent cap, not starvation.

Lineages reached generation 29 — enough rounds of selection for mutation effects to accumulate and dominate over the founders.

Age (89% of deaths) dominates over starvation — evolved agents find food reliably enough that mortality is demographic rather than resource-driven.

Mean lifetime return at death is positive (33.5), so the typical agent collects more energy than it spends — a necessary condition for a self-sustaining lineage.

