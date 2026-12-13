"""Render learning curves + animated world replay from a run directory."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap


def _read_metrics(run_dir: Path) -> dict[str, np.ndarray]:
    path = run_dir / "metrics.csv"
    rows: list[list[str]] = []
    with path.open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for row in reader:
            rows.append(row)
    arr = np.array(rows)
    out = {header[i]: arr[:, i] for i in range(len(header))}
    return out


def plot_curves(run_dir: Path, out_path: Path | None = None) -> Path:
    m = _read_metrics(run_dir)
    step = m["step"].astype(int)
    pop = m["population"].astype(int)
    max_gen = m["max_generation"].astype(int)
    div = m["diversity"].astype(float)
    cum_deaths = m["cum_deaths"].astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    fig.suptitle(f"Primordia Ecosystem — {run_dir.name}", fontsize=12)

    axes[0, 0].plot(step, pop, color="#2b7a0b")
    axes[0, 0].set_title("Population")
    axes[0, 0].set_ylabel("live agents")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(step, max_gen, color="#1f4e79")
    axes[0, 1].set_title("Max generation reached")
    axes[0, 1].set_ylabel("generation")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(step, div, color="#9c4a1c")
    axes[1, 0].set_title("Genetic diversity (mean pairwise L2)")
    axes[1, 0].set_xlabel("step")
    axes[1, 0].set_ylabel("distance")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(step, cum_deaths, color="#6b2070")
    axes[1, 1].set_title("Cumulative deaths")
    axes[1, 1].set_xlabel("step")
    axes[1, 1].set_ylabel("count")
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if out_path is None:
        out_path = run_dir / "curves.png"
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def animate_world(run_dir: Path, out_path: Path | None = None, fps: int | None = None) -> Path:
    snap_path = run_dir / "snapshots.npz"
    with np.load(snap_path) as data:
        volume = "offsets" in data
    if volume:
        fps = fps or 8
        from .volume import Replay
        replay = Replay(run_dir)
        replay.setup()
        steps = replay.steps

        def orbit(i):
            replay.ax.view_init(elev=22, azim=-48 + 360 * i / len(steps))
            return replay.draw(i)

        anim = FuncAnimation(replay.fig, orbit, frames=len(steps), interval=1000/fps)
        path = out_path or run_dir / "replay.gif"
        anim.save(path, writer=PillowWriter(fps=fps), dpi=85)
        plt.close(replay.fig)
        return path
    fps = fps or 20
    with np.load(snap_path, allow_pickle=True) as data:
        steps, food = data["steps"], data["food"]
        pos, gen = data["agent_pos"], data["agent_generation"]
    T, H, W = food.shape

    food_cmap = ListedColormap(["#0e1512", "#2b7a0b"])  # empty, food
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    im = ax.imshow(food[0], cmap=food_cmap, vmin=0, vmax=1, interpolation="nearest")
    scat = ax.scatter([], [], s=28, c="#ffd166", edgecolors="#2b2b2b", linewidths=0.5)
    title = ax.set_title("")
    ax.set_xticks([])
    ax.set_yticks([])

    # Figure out a stable color scale for generation across the whole run.
    max_gen_seen = 1
    for g in gen:
        if len(g):
            max_gen_seen = max(max_gen_seen, int(g.max()))

    def update(i):
        im.set_data(food[i])
        p = pos[i]
        g = gen[i]
        if len(p):
            scat.set_offsets(p[:, ::-1])  # (x, y) for scatter
            # Color by generation: amber (new) -> magenta (old lineage).
            frac = np.clip(g / max(1, max_gen_seen), 0, 1)
            colors = np.column_stack([
                1 - 0.4 * frac,        # R
                0.75 - 0.75 * frac,    # G
                0.3 + 0.6 * frac,      # B
                np.ones_like(frac),
            ])
            scat.set_color(colors)
        else:
            scat.set_offsets(np.empty((0, 2)))
        title.set_text(f"step {int(steps[i])} · agents {len(p)} · max-gen {int(g.max()) if len(g) else 0}")
        return im, scat, title

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=False)
    if out_path is None:
        out_path = run_dir / "replay.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--no-anim", action="store_true", help="Skip animation (faster).")
    args = p.parse_args()
    # Multi-condition studies already have their own comparative curves.
    with (args.run_dir / "metrics.csv").open() as f:
        single_run = "mean_energy" in next(csv.reader(f))
    if single_run:
        print(f"Wrote curves: {plot_curves(args.run_dir)}")
    elif args.no_anim:
        p.error("Use bakeoff to regenerate comparative curves.")
    if not args.no_anim:
        anim_path = animate_world(args.run_dir)
        print(f"Wrote animation: {anim_path}")


if __name__ == "__main__":
    main()
