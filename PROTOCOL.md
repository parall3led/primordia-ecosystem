# Follow-up protocol

- Shulman fixes seeds 101–105 before analysis, 1,500 ticks, default world.
  Compare mean live population over ticks 1001–1500 including zeros after
  extinction. Catch-up means shared RL equals or exceeds evolution on this
  measure and survives to the horizon. Report paired counts, no tuning or
  generalization claim. Seeds match starts, trajectories can diverge.
- Sutton uses total reward divided by decisions (including terminal actions)
  as a secondary endpoint. Reward is food minus attempted movement cost,
  before reproduction. All gradient updates use immediate reward only.
- Smolin compares individual learners with and without inherited updates,
  identical learning rate 0.005, zero baseline, mutation in both. Birth
  precedes the current update. Shared RL persists across generations.
- Dennett cautions that the population cap can hide behavioral differences.
  Karpathy plots seed means and individual outcomes for inspection.
- Shulman sweeps evolution at regrowth probabilities 0, .0001, .00025,
  .0005, .001, .002, .004, .008, .012 on the same seeds. Record first
  empty tick, censor survivors at 1500 and plot mean capped duration.
