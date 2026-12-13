"""Event-stream logger.

Writes one JSON object per line. Call `JsonlEventLogger(path)` and plug the
returned callable into `World.event_sink`. Callers can also use this for their
own custom events: `logger(step, "note", text="food shortage")`.

Design: JSONL is append-only, trivially greppable, and a ~2MB file for a
multi-thousand-step run with ~5k births/deaths is fine. For higher-frequency
events use batching at the caller.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def JsonlEventLogger(path: Path) -> Callable[..., None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("w")

    def sink(step: int, kind: str, **fields: Any) -> None:
        obj = {"step": int(step), "kind": kind}
        obj.update(fields)
        fh.write(json.dumps(obj) + "\n")
    sink.__dict__["_fh"] = fh  # type: ignore[attr-defined]
    sink.__dict__["close"] = fh.close  # type: ignore[attr-defined]
    return sink


def summarize_events(path: Path) -> dict:
    """Read a JSONL event log and produce aggregate counts + distributions."""
    counts: dict[str, int] = {}
    death_causes: dict[str, int] = {}
    returns: list[float] = []
    gens: list[int] = []
    births_per_gen: dict[int, int] = {}
    if not path.exists():
        return {"counts": counts, "death_causes": death_causes}
    with path.open() as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = obj.get("kind", "?")
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "death":
                cause = obj.get("cause", "unknown")
                death_causes[cause] = death_causes.get(cause, 0) + 1
                returns.append(float(obj.get("lifetime_return", 0.0)))
                gens.append(int(obj.get("generation", 0)))
            elif kind == "birth":
                g = int(obj.get("generation", 0))
                births_per_gen[g] = births_per_gen.get(g, 0) + 1
    return {
        "counts": counts,
        "death_causes": death_causes,
        "death_returns": returns,
        "death_generations": gens,
        "births_per_generation": births_per_gen,
    }
