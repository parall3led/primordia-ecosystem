# Below the cap, policy rankings depend on the measure

Shulman labels this **exploratory**. We chose 0.001 after the
[sweep](../regrowth/REPORT.md) showed survival there without saturation.
The same five seeds were reused. All 20 worlds survived 1,500 ticks.

![Population trajectories and individual late averages](curves.png)

|Policy|Mean late population|Reward per action|
|---|---:|---:|
|Evolution|40.19|0.01571|
|Shared REINFORCE|41.02|0.01166|
|Individual|40.04|0.01413|
|Lamarckian|38.85|0.01318|

Shared RL met the [catch-up criterion](../../../PROTOCOL.md) in 3/5 pairs.
Its late population differences versus evolution ranged from −3.07 to
+4.87 agents. Sutton flags lower average reward per action despite the
0.83-agent mean advantage. Energy intake per decision and population
persistence answer different questions.

Smolin's matched transfer test compares the two individual learners
[defined here](../bakeoff/REPORT.md). Inheriting updated weights raised
late population in 3/5 pairs but lowered the mean by 1.19 agents, driven
especially by seed 103 (−6.41). There is no consistent transfer benefit
in this sample. Shared weights persist across lives, so the shared learner
cannot isolate individual learning.

## Reproduction

Run `PYTHONPATH=src python3 -m primordia_ecosystem.bakeoff scarce`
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
