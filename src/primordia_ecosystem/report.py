"""Generate a self-contained findings report from a run directory.

Writes `REPORT.md` with embedded figures, headline numbers from the metrics
CSV, event-stream summary, and the auto-analyzer's notable events. The report
is designed to be viewable on GitHub (relative image links render inline).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .events import summarize_events


def _read_metrics(run_dir: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    with (run_dir / "metrics.csv").open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for key in header:
            out[key] = []
        for row in reader:
            for key, val in zip(header, row):
                out[key].append(val)
    return out


def generate(run_dir: Path) -> Path:
    config = json.loads((run_dir / "config.json").read_text())
    obs_path = run_dir / "observations.md"
    obs_md = obs_path.read_text() if obs_path.exists() else ""
    m = _read_metrics(run_dir)
    events = summarize_events(run_dir / "events.jsonl")

    last = -1
    final_pop = int(m["population"][last]) if m["population"] else 0
    max_gen = max(int(v) for v in m["max_generation"]) if m["max_generation"] else 0
    peak_pop = max(int(v) for v in m["population"]) if m["population"] else 0
    cum_deaths = int(m["cum_deaths"][last]) if m["cum_deaths"] else 0
    final_diversity = float(m["diversity"][last]) if m["diversity"] else 0.0
    init_diversity = float(m["diversity"][0]) if m["diversity"] else 0.0
    final_mean_return = (
        float(m["mean_lifetime_return"][last]) if m.get("mean_lifetime_return") else 0.0
    )

    birth_count = events["counts"].get("birth", 0)
    death_count = events["counts"].get("death", 0)
    causes = events.get("death_causes", {})
    returns = events.get("death_returns", [])
    mean_death_return = sum(returns) / len(returns) if returns else 0.0

    lines = [
        f"# Primordia Report — {config['run_id']}",
        "",
        f"- Mode: `{config.get('mode', 'evolution')}`",
        f"- Seed: `{config['seed']}`",
        f"- Steps: {config['steps']}",
        f"- Grid: {config['world']['grid_size']}×{config['world']['grid_size']}  ·  max agents: {config['world']['max_agents']}",
        f"- Mutation std: {config['agent']['mutation_std']}  ·  food regrow p: {config['world']['food_regrow_prob']}",
        "",
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Peak population | {peak_pop} |",
        f"| Final population | {final_pop} |",
        f"| Max generation reached | {max_gen} |",
        f"| Cumulative deaths | {cum_deaths} |",
        f"| Births logged (events.jsonl) | {birth_count} |",
        f"| Deaths logged (events.jsonl) | {death_count} |",
        f"| Mean lifetime return at death | {mean_death_return:.2f} |",
        f"| Mean lifetime return (live, final) | {final_mean_return:.2f} |",
        f"| Diversity start → end | {init_diversity:.2f} → {final_diversity:.2f} |",
        "",
        "## Death causes",
        "",
    ]
    if causes:
        total = sum(causes.values())
        for cause, count in sorted(causes.items(), key=lambda kv: -kv[1]):
            pct = 100.0 * count / max(1, total)
            lines.append(f"- **{cause}**: {count} ({pct:.1f}%)")
    else:
        lines.append("- No deaths recorded (or event log disabled).")
    lines += [
        "",
        "## Figures",
        "",
        "![learning curves](./curves.png)",
        "",
        "![world replay](./replay.gif)",
        "",
        "## Auto-analyzer notes",
        "",
        obs_md.strip() or "_(no observations)_",
        "",
        "## Interpreting these numbers",
        "",
        _interpretation(config, final_pop, peak_pop, max_gen, mean_death_return, causes),
        "",
    ]
    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def _interpretation(config, final_pop, peak_pop, max_gen, mean_return, causes) -> str:
    bits: list[str] = []
    age_frac = 0.0
    if causes:
        total = sum(causes.values())
        age_frac = causes.get("age", 0) / max(1, total)
    if final_pop >= 0.8 * config["world"]["max_agents"]:
        bits.append(
            "The population reached and held the resource ceiling. This means "
            "selection pressure is dominated by the agent cap, not starvation."
        )
    if max_gen >= 20:
        bits.append(
            f"Lineages reached generation {max_gen} — enough rounds of selection "
            "for mutation effects to accumulate and dominate over the founders."
        )
    if age_frac > 0.6:
        bits.append(
            f"Age ({age_frac:.0%} of deaths) dominates over starvation — evolved "
            "agents find food reliably enough that mortality is demographic rather "
            "than resource-driven."
        )
    elif causes.get("starvation", 0) > causes.get("age", 0):
        bits.append(
            "Starvation outpaces age as a cause of death — the environment is in "
            "the regime where foraging competence is the main selection pressure."
        )
    if mean_return > 0:
        bits.append(
            f"Mean lifetime return at death is positive ({mean_return:.1f}), so "
            "the typical agent collects more energy than it spends — a necessary "
            "condition for a self-sustaining lineage."
        )
    if not bits:
        bits.append("Dynamics are within nominal ranges; no standout findings.")
    return "\n\n".join(bits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    path = generate(args.run_dir)
    print(f"Report written: {path}")


if __name__ == "__main__":
    main()
