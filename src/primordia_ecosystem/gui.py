"""Interactive tuner for the Primordia ecosystem.

Opens a matplotlib window showing the world evolving in real time, with
sliders for the knobs that matter most: food regrowth, mutation std, move
cost, and reproduction energy. Pause/Play and Reset buttons let you pin or
restart with the current slider values.

Usage:
    PYTHONPATH=src python3 -m primordia_ecosystem.gui

No extra dependencies beyond numpy + matplotlib.
"""
from __future__ import annotations

import argparse
from collections import deque
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.colors import ListedColormap

from .habitat import Habitat
from .world import World, WorldConfig, AgentConfig


FOOD_CMAP = ListedColormap(["#0e1512", "#2b7a0b"])


def _spawn(cfg_overrides: dict) -> World:
    wcfg = WorldConfig(
        depth=cfg_overrides.get("depth", 1),
        grid_size=cfg_overrides.get("grid_size", 40),
        food_regrow_prob=cfg_overrides.get("food_regrow_prob", 0.012),
        max_agents=cfg_overrides.get("max_agents", 300),
    )
    acfg = AgentConfig(
        initial_population=cfg_overrides.get("initial_population", 50),
        move_cost=cfg_overrides.get("move_cost", 0.25),
        reproduce_energy=cfg_overrides.get("reproduce_energy", 24.0),
        mutation_std=cfg_overrides.get("mutation_std", 0.08),
    )
    rng = np.random.default_rng(cfg_overrides.get("seed", 7))
    gene_rng = np.random.default_rng(cfg_overrides.get("seed", 7) + 1)
    world = World(wcfg, acfg, rng)
    world.spawn_founders(gene_rng)
    return world


class LiveHabitat(Habitat):
    """Tune an evolving population while the camera stays under user control."""

    def __init__(self, grid_size, depth, seed, steps_per_frame):
        self.settings = dict(grid_size=grid_size, depth=depth, seed=seed)
        self.steps_per_frame = steps_per_frame
        self.running = self.show_food = True
        self.world = _spawn(self.settings)
        self.shape = self.world.shape
        self.canvas("Live evolution", controls=True)
        self.samples = deque(maxlen=400)
        self.layer = self.slider([.12, .19, .26, .025], "Z (−1 all)", -1, depth-1, -1, 1)
        self.parameters = {
            "food_regrow_prob": self.slider([.12, .125, .26, .025], "Regrowth", 0, .05, .012),
            "mutation_std": self.slider([.12, .06, .26, .025], "Mutation", 0, .3, .08),
            "move_cost": self.slider([.57, .125, .26, .025], "Move cost", 0, 1, .25),
            "reproduce_energy": self.slider([.57, .06, .26, .025], "Reproduce at", 10, 60, 24, 1),
        }
        self.pause = self.button([.51, .18, .12, .052], "Pause", self.toggle)
        self.reset_button = self.button([.65, .18, .12, .052], "Reset", self.reset)
        self.food_button = self.button([.79, .18, .14, .052], "Hide food", self.visibility)
        self.layer.on_changed(self.redraw)
        self.fig.canvas.mpl_connect("key_press_event", self.key)
        self.timer = self.fig.canvas.new_timer(interval=80)
        self.timer.add_callback(self.advance)
        self.record()
        self.redraw()

    def record(self):
        self.samples.append((self.world.step_count, self.world.population()))

    def redraw(self, _=None):
        w = self.world
        self.history(*zip(*self.samples))
        self.render(w.step_count, w.pos[w.alive], w.energy[w.alive], w.food,
                    self.layer.val, self.show_food)
        self.fig.canvas.draw_idle()

    def advance(self):
        if not self.running:
            return
        self.world.wcfg.food_regrow_prob = self.parameters["food_regrow_prob"].val
        for name in ("mutation_std", "move_cost", "reproduce_energy"):
            setattr(self.world.acfg, name, self.parameters[name].val)
        for _ in range(self.steps_per_frame):
            self.world.step()
            self.record()
        self.redraw()

    def key(self, event):
        if event.key == " ":
            self.toggle()
        elif event.key == "r":
            self.reset()

    def toggle(self, _=None):
        self.running = not self.running
        self.pause.label.set_text("Pause" if self.running else "Resume")
        self.fig.canvas.draw_idle()

    def visibility(self, _=None):
        self.show_food = not self.show_food
        self.food_button.label.set_text("Hide food" if self.show_food else "Show food")
        self.redraw()

    def reset(self, _=None):
        self.settings["seed"] += 1
        self.settings.update({name: slider.val for name, slider in self.parameters.items()})
        self.world = _spawn(self.settings)
        self.samples.clear()
        self.record()
        self.redraw()


def run_gui(grid_size: int = 40, seed: int = 7, steps_per_frame: int = 2, depth: int = 1) -> None:
    if depth > 1:
        viewer = LiveHabitat(grid_size, depth, seed, steps_per_frame)
        viewer.timer.start()
        plt.show()
        return
    state = {
        "world": _spawn({"grid_size": grid_size, "seed": seed}),
        "running": True,
        "seed": seed,
    }

    fig = plt.figure(figsize=(10, 7))
    fig.canvas.manager.set_window_title("Primordia Ecosystem — tuner")

    # World panel.
    ax_world = fig.add_axes((0.04, 0.30, 0.55, 0.65))
    im = ax_world.imshow(
        state["world"].food, cmap=FOOD_CMAP, vmin=0, vmax=1, interpolation="nearest"
    )
    scat = ax_world.scatter([], [], s=24, c="#ffd166", edgecolors="#2b2b2b", linewidths=0.4)
    ax_world.set_xticks([])
    ax_world.set_yticks([])
    world_title = ax_world.set_title("", fontsize=10)

    # Stats panel.
    ax_stats = fig.add_axes((0.63, 0.55, 0.33, 0.40))
    ax_stats.set_axis_off()
    stats_text = ax_stats.text(
        0.0, 1.0, "", ha="left", va="top", family="monospace", fontsize=10
    )

    # Rolling population plot.
    ax_pop = fig.add_axes((0.63, 0.30, 0.33, 0.22))
    (pop_line,) = ax_pop.plot([], [], color="#2b7a0b")
    ax_pop.set_title("Population (last 400 steps)", fontsize=9)
    ax_pop.set_xticks([])
    ax_pop.grid(alpha=0.3)
    pop_history: list[int] = []

    # Sliders.
    def add_slider(y, label, lo, hi, init, step=None):
        ax = fig.add_axes((0.08, y, 0.52, 0.025))
        s = Slider(ax, label, lo, hi, valinit=init, valstep=step)
        return s

    s_food = add_slider(0.22, "food regrow p", 0.0, 0.05, 0.012)
    s_mut = add_slider(0.17, "mutation std", 0.0, 0.3, 0.08)
    s_move = add_slider(0.12, "move cost", 0.0, 1.0, 0.25)
    s_rep = add_slider(0.07, "reproduce E", 10.0, 60.0, 24.0, step=1.0)

    # Buttons.
    ax_pause = fig.add_axes((0.68, 0.17, 0.11, 0.05))
    btn_pause = Button(ax_pause, "Pause")
    ax_reset = fig.add_axes((0.81, 0.17, 0.11, 0.05))
    btn_reset = Button(ax_reset, "Reset")

    def apply_live_sliders():
        w = state["world"]
        w.wcfg.food_regrow_prob = float(s_food.val)
        w.acfg.mutation_std = float(s_mut.val)
        w.acfg.move_cost = float(s_move.val)
        w.acfg.reproduce_energy = float(s_rep.val)

    def on_pause(_evt):
        state["running"] = not state["running"]
        btn_pause.label.set_text("Resume" if not state["running"] else "Pause")

    def on_reset(_evt):
        state["seed"] += 1
        state["world"] = _spawn({
            "grid_size": grid_size,
            "seed": state["seed"],
            "food_regrow_prob": float(s_food.val),
            "mutation_std": float(s_mut.val),
            "move_cost": float(s_move.val),
            "reproduce_energy": float(s_rep.val),
        })
        pop_history.clear()
        world_title.set_text("")

    btn_pause.on_clicked(on_pause)
    btn_reset.on_clicked(on_reset)

    def update_frame(_frame_idx):
        if state["running"]:
            apply_live_sliders()
            for _ in range(steps_per_frame):
                state["world"].step()
        w = state["world"]
        im.set_data(w.food)
        live = np.where(w.alive)[0]
        if live.size:
            scat.set_offsets(w.pos[live][:, ::-1])
            max_gen = int(w.generation[live].max())
            frac = np.clip(w.generation[live] / max(1, max_gen or 1), 0, 1)
            colors = np.column_stack([
                1 - 0.4 * frac,
                0.75 - 0.75 * frac,
                0.3 + 0.6 * frac,
                np.ones_like(frac),
            ])
            scat.set_color(colors)
        else:
            scat.set_offsets(np.empty((0, 2)))
            max_gen = 0
        pop_history.append(w.population())
        if len(pop_history) > 400:
            pop_history.pop(0)
        pop_line.set_data(range(len(pop_history)), pop_history)
        ax_pop.set_xlim(0, max(50, len(pop_history)))
        ax_pop.set_ylim(0, max(10, max(pop_history) * 1.1))

        world_title.set_text(
            f"step {w.step_count} · pop {w.population()} · max-gen {max_gen}"
        )
        stats_text.set_text(
            f"step        {w.step_count:>6d}\n"
            f"population  {w.population():>6d} / {w.wcfg.max_agents}\n"
            f"max gen     {max_gen:>6d}\n"
            f"mean energy {w.mean_energy():>6.2f}\n"
            f"food on grid{int(w.food.sum()):>6d}\n"
            f"deaths total{len(w.death_age_log):>6d}\n"
            f"\n"
            f"food regrow p  {w.wcfg.food_regrow_prob:.3f}\n"
            f"mutation std   {w.acfg.mutation_std:.3f}\n"
            f"move cost      {w.acfg.move_cost:.3f}\n"
            f"reproduce E    {w.acfg.reproduce_energy:.1f}\n"
            f"\n"
            f"[space] pause/resume   [r] reset"
        )
        return im, scat, world_title, stats_text, pop_line

    def on_key(evt):
        if evt.key == " ":
            on_pause(evt)
        elif evt.key == "r":
            on_reset(evt)

    fig.canvas.mpl_connect("key_press_event", on_key)

    from matplotlib.animation import FuncAnimation

    anim = FuncAnimation(fig, update_frame, interval=40, blit=False, cache_frame_data=False)
    # Keep a reference so the animation isn't garbage collected.
    fig._primordia_anim = anim  # type: ignore[attr-defined]
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid-size", type=int, default=40)
    p.add_argument("--depth", type=int, default=1, help="Use a voxel habitat for depth > 1")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--steps-per-frame", type=int, default=2)
    args = p.parse_args()
    if min(args.depth, args.grid_size, args.steps_per_frame) < 1:
        p.error("dimensions and steps per frame must be positive")
    run_gui(grid_size=args.grid_size, depth=args.depth, seed=args.seed, steps_per_frame=args.steps_per_frame)


if __name__ == "__main__":
    main()
