# Shared REINFORCE ties evolution at the ceiling

Shared RL met the [catch-up criterion](../../../PROTOCOL.md) on **5/5**
paired seeds. Every policy held 300 agents throughout ticks 1,001–1,500.
No world went extinct. Dennett cautions that saturation cannot tell us
whether learning caused survival. A frozen shared policy remains untested.

![Mean population and overlapping seed outcomes](curves.png)

|Policy|Mean late population|Reward per action|
|---|---:|---:|
|Evolution|300|0.15888|
|Shared REINFORCE|300|0.15788|
|Individual|300|0.15995|
|Lamarckian|300|0.15703|

Smolin's inheritance comparison also tied in every pair. Shared RL starts
at zero and pools experience across lives, updating every 50 ticks with a
moving baseline. Evolution uses fixed individual weights during life.
Individual and Lamarckian policies both update each tick. Only the latter
passes learned changes to offspring alongside mutation. These two isolate
transfer. Shared RL versus evolution changes several factors at once.

See the [scarcity follow-up](../scarce/REPORT.md) for a less saturated test.

## Reproduction

Run `PYTHONPATH=src python3 -m primordia_ecosystem.bakeoff bakeoff`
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
