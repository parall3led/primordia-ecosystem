# Primordia Ecosystem — Learnings Log

Append-only log. Each run adds a dated section below with what the
metrics showed and any notable events the analyzer flagged. Hand-written
insights can be added by editing a run's section directly.

## 2026-12-13 03:49 — main

- Seed: `7` · Steps: 3000 · Peak pop: 300 · Final: 300 · Max gen: 29 · Mean lifespan: 209.1

**Notable:**
- Reached generation 29 — evolution produced multi-generation lineages.
- Mean lifespan 209.1 steps — agents live long enough to exhibit learned/inherited strategies.

## 2026-12-13 03:54 — main

- Seed: `7` · Steps: 3000 · Peak pop: 300 · Final: 300 · Max gen: 29 · Mean lifespan: 209.1

**Notable:**
- Reached generation 29 — evolution produced multi-generation lineages.
- Mean lifespan 209.1 steps — agents live long enough to exhibit learned/inherited strategies.

## 2026-12-13 03:54 — rl_smoke

- Seed: `7` · Steps: 500 · Peak pop: 300 · Final: 300 · Max gen: 6 · Mean lifespan: 207.7

**Notable:**
- Mean lifespan 207.7 steps — agents live long enough to exhibit learned/inherited strategies.


## [Bake-off](runs/bakeoff/REPORT.md)
- Shulman recorded 5/5 shared RL ties with evolution over the last 500 ticks.
- Dennett flagged the ceiling. All four policies held 300, leaving learning's contribution unresolved.

## [Regrowth](runs/regrowth/REPORT.md)
- Shulman found 0/5 survivors at 0.00025, 1/5 at 0.0005 and 5/5 at 0.001.
- Karpathy flagged coincident capped durations. The survival panel counts censored worlds.

## [Scarcity](runs/scarce/REPORT.md)
- Sutton flagged higher mean late population for shared RL but lower reward per action than evolution.
- Smolin found inheritance of learned updates won 3/5 pairs yet averaged 1.19 fewer agents than the individual control.
- Shulman marks this exploratory because the sweep informed rate selection.

## 2026-12-13 — [Spatial survival](runs/spatial/REPORT.md)

- **Nagel** counted a fivefold increase in local food indicators, from 25 to 125.
- **Van Fraassen** saw all 20 worlds survive. Late population separated the conditions.
- **Pearl** matched 1,600 cells and periodic rules. Both policies supported fewer agents in 3D on every paired seed.
- **Thrun** verified vertical wrap, occupancy conflicts and vertical births. Default 2D state matched the original after 500 seeded ticks.
- **Abbeel** measured 28.67% vertical actions for REINFORCE, near the uniform 28.57% reference. Vertical specialization remains unproven.
