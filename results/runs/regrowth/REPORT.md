# Survival changes sharply between 0.00025 and 0.001

Evolution lost all five populations at each of the three lowest rates.
At 0.0005 only seed 104 survived through tick 1,500. The other four
collapsed at ticks 281, 513, 294 and 411 in ascending seed order.
At 0.001 and above every world reached the horizon.

![Capped durations and survival counts](curves.png)

|Regrowth per empty cell per tick|Mean capped ticks|Survivors|
|---|---:|---:|
|0|228.6|0/5|
|0.0001|252.2|0/5|
|0.00025|281.8|0/5|
|0.0005|599.8|1/5|
|0.001, 0.002, 0.004, 0.008, 0.012 (each)|1500|5/5|

Karpathy uses evenly spaced categories so the low rates remain legible.
Dots can coincide. Shulman counts survivors as right-censored. The mean
uses the earlier of extinction and tick 1,500. At 0.0005 the median was
411 ticks, showing how much one survivor shifts the mean. Five seeds
locate a transition region but cannot establish a permanent survival
threshold. Only food renewal changed from the evolutionary baseline.

## Reproduction

Run `PYTHONPATH=src python3 -m primordia_ecosystem.bakeoff regrowth`
from the repository root. See [configuration](config.json) and
[protocol](../../../PROTOCOL.md). Seeds 101–105 share initial worlds
across conditions. Later random draws can diverge as populations change.

[Metrics](metrics.csv) give end counts and means for 25-tick blocks,
including zeros after extinction. Columns from extinction_tick onward
repeat whole-trial outcomes (blank extinction means censored). Average
one final row per seed. Late population covers ticks 1,001–1,500.
Sutton measures food energy minus attempted movement costs over all
decisions including terminal actions, excluding transfers to offspring.
[Events](events.jsonl) use one-based ticks and reusable slot IDs.
