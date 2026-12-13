# From grid to floor

**Karpathy** chooses a hybrid arena so the same NumPy policy can run on a
laptop. Start with one differential-drive rover, wheel encoders, a bumper,
a motor-enable switch and a fixed overhead camera tracking a printed tag.
Use a flat enclosed 8×8 arena with 30 cm cells and rovers under 15 cm wide.
The host owns the food map, virtual energy, age and genome registry. A screen
shows renewable food beacons. No physical consumables are needed.

## Two contracts to preserve

- **Dennett** keeps information local. Quantize the pose to a cell, send
  only a north-up 5×5 food patch and normalized energy. Keep the five actions
  in world coordinates. The simulator wraps moves and zero-pads observations.
  Block edge moves on the floor and first measure that change in a bounded
  simulator. Reserve destinations and swept paths before movement. Reject
  swaps and conflicts, charge attempted moves and award food once on arrival.
- **Smolin** keeps selection in the host. After a confirmed tick, split energy
  and mutate the chosen parental weights only if a spare chassis is available.
  Stage it in a free adjacent cell with motors disabled, upload a versioned
  policy to its controller and verify the checksum before activation. Retire
  depleted units. Log delays, blocked births and the smaller cap.

## Stages and interface

1. **One** — use newline-delimited JSON over USB serial. Host sends
   `{"tick":7,"action":"east","distance_mm":300}`. The controller turns,
   advances under encoder feedback and replies
   `{"tick":7,"status":"stopped","left_mm":300,"right_mm":300}`.
   Accept each tick once. Check camera arrival within 3 cm before advancing
   the world. Compare 100 scripted moves with the bounded simulation.
2. **Three** — run two policies and one spare. Test conflicting destinations,
   a forced death and a verified genome handoff. Require zero contacts and
   exact agreement with replayed food and energy logs before scaling.
3. **Ten** — use five matched arena layouts, rotate chassis assignments and
   compare population and reward against the same ten-slot bounded model.
   Sutton counts one reward per completed tick, including rejected moves.
   Shulman reports interrupted trials separately.

Use the D455/OpenVINS setup as an optional independent pose check against
tags after calibration. A MAVLink-UNO-Q bridge could translate the serial
contract to an existing rover controller after bench tests of acknowledgments
and stop behavior. Neither integration is assumed tested.

## Proposed operating limits

Karpathy keeps motor control independent of inference. Limit speed to
0.10 m/s and turns to 45 degrees/s. Send heartbeats every 50 ms. Disable
motor drive on a 200 ms heartbeat lapse, bumper hit, stale pose over 200 ms,
invalid command or 10 s motion timeout. Stop the fleet and freeze simulation
on any fault. Use a physical power cutoff, keep people outside the enclosure,
and require manual reset and pose verification. Measure stopping distance
with wheels on the floor before group trials and increase clearance or lower
speed if it exceeds the reserved margin.
