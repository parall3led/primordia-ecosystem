"""Count which founders still have living descendants at the end of a run.

Agent ids in `events.jsonl` are array slots, and a slot is reused after a
death. So the log is replayed in order, keeping the founder behind whoever
holds each slot now.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _config(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.json").read_text())
    if "agent" not in config:
        raise ValueError(f"{run_dir} logs several worlds together; "
                         "use a single run from primordia_ecosystem.experiment")
    return config


def surviving_families(run_dir: Path) -> Counter[int]:
    """Living agents per founder at the end of the run, keyed by founder id."""
    founders = _config(run_dir)["agent"]["initial_population"]
    alive = {i: (i, 0) for i in range(founders)}  # slot -> (founder, generation)
    with (run_dir / "events.jsonl").open() as fh:
        for number, line in enumerate(fh, 1):
            event = json.loads(line)
            if event["kind"] == "birth":
                parent, child = event["parent"], event["child"]
                if parent not in alive or child in alive:
                    raise ValueError(f"event {number}: birth does not fit the living agents")
                founder, generation = alive[parent]
                if event["generation"] != generation + 1:
                    raise ValueError(f"event {number}: child is not one generation after its parent")
                alive[child] = (founder, generation + 1)
            elif event["kind"] == "death":
                if event["agent"] not in alive:
                    raise ValueError(f"event {number}: death of an agent that is not alive")
                del alive[event["agent"]]
    return Counter(founder for founder, _ in alive.values())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    try:
        config = _config(args.run_dir)
        families = surviving_families(args.run_dir)
    except (OSError, ValueError) as error:
        p.error(str(error))
    living = sum(families.values())
    print(f"{len(families)} of {config['agent']['initial_population']} founders "
          f"have living descendants after {config['steps']:,} steps")
    for founder, count in families.most_common():
        print(f"  founder {founder}: {count} of {living} living agents")


if __name__ == "__main__":
    main()
