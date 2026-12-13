"""Running log of observations from experiment runs.

Two layers:
  - Per-run observations.md: auto-generated from metrics (population swings,
    extinction events, max generation, policy drift). One file per run.
  - results/learnings.md: durable, append-only log of what we've learned
    across runs. A new section is appended each run with a stable header.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
import datetime as _dt

import numpy as np


@dataclass
class RunObservations:
    run_id: str
    seed: int
    steps: int
    final_population: int
    peak_population: int
    extinction_step: int | None
    max_generation: int
    mean_lifespan: float
    population_std: float
    notable: list[str] = field(default_factory=list)


def analyze(
    run_id: str,
    seed: int,
    population: np.ndarray,
    mean_gen: np.ndarray,
    death_ages: Iterable[int],
    total_steps: int | None = None,
) -> RunObservations:
    pop = np.asarray(population)
    gens = np.asarray(mean_gen)
    deaths = np.asarray(list(death_ages), dtype=np.float32)

    extinction_step = None
    zero_idx = np.where(pop == 0)[0]
    if zero_idx.size:
        extinction_step = int(zero_idx[0])

    peak = int(pop.max()) if pop.size else 0
    final = int(pop[-1]) if pop.size else 0
    max_gen = int(gens.max()) if gens.size else 0
    mean_life = float(deaths.mean()) if deaths.size else 0.0
    pop_std = float(pop.std()) if pop.size else 0.0

    notable: list[str] = []
    if extinction_step is not None:
        notable.append(
            f"Population went extinct at step {extinction_step} (peak was {peak})."
        )
    elif final < peak * 0.25:
        notable.append(
            f"Late-run collapse: final pop {final} vs peak {peak} "
            f"({100 * final / max(1, peak):.0f}% of peak)."
        )
    elif pop_std > 0.5 * pop.mean() if pop.size else False:
        notable.append(
            f"High population variance (std={pop_std:.1f}, mean={pop.mean():.1f}) — "
            "boom/bust dynamics."
        )
    if max_gen >= 10:
        notable.append(
            f"Reached generation {max_gen} — evolution produced multi-generation "
            "lineages."
        )
    if mean_life >= 50:
        notable.append(
            f"Mean lifespan {mean_life:.1f} steps — agents live long enough to "
            "exhibit learned/inherited strategies."
        )
    if not notable:
        notable.append(
            "No standout events; dynamics stayed within nominal ranges."
        )

    return RunObservations(
        run_id=run_id,
        seed=seed,
        steps=int(total_steps) if total_steps is not None else int(pop.size),
        final_population=final,
        peak_population=peak,
        extinction_step=extinction_step,
        max_generation=max_gen,
        mean_lifespan=mean_life,
        population_std=pop_std,
        notable=notable,
    )


def write_run_observations(obs: RunObservations, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "observations.md"
    lines = [
        f"# Observations: {obs.run_id}",
        "",
        f"- Seed: `{obs.seed}`",
        f"- Steps: {obs.steps}",
        f"- Final population: {obs.final_population}",
        f"- Peak population: {obs.peak_population}",
        f"- Max generation: {obs.max_generation}",
        f"- Mean lifespan (steps): {obs.mean_lifespan:.1f}",
        f"- Population std: {obs.population_std:.2f}",
        f"- Extinction step: {obs.extinction_step if obs.extinction_step is not None else 'n/a'}",
        "",
        "## Notable",
        "",
    ]
    lines.extend(f"- {item}" for item in obs.notable)
    path.write_text("\n".join(lines) + "\n")
    return path


def append_to_learnings(obs: RunObservations, learnings_path: Path) -> None:
    """Append a run section to the durable learnings log. Creates the file on
    first use with a short header explaining the format."""
    header = (
        "# Primordia Ecosystem — Learnings Log\n"
        "\n"
        "Append-only log. Each run adds a dated section below with what the\n"
        "metrics showed and any notable events the analyzer flagged. Hand-written\n"
        "insights can be added by editing a run's section directly.\n"
        "\n"
    )
    if not learnings_path.exists():
        learnings_path.write_text(header)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    section = [
        f"## {stamp} — {obs.run_id}",
        "",
        f"- Seed: `{obs.seed}` · Steps: {obs.steps} · Peak pop: {obs.peak_population} · "
        f"Final: {obs.final_population} · Max gen: {obs.max_generation} · "
        f"Mean lifespan: {obs.mean_lifespan:.1f}",
        "",
        "**Notable:**",
    ]
    section.extend(f"- {item}" for item in obs.notable)
    section.append("")
    with learnings_path.open("a") as fh:
        fh.write("\n".join(section) + "\n")
