"""Inspect a saved voxel run. Drag to orbit, scroll to zoom or scrub time."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize


class Replay:
    def __init__(self, folder):
        with np.load(folder / "snapshots.npz") as data:
            if "offsets" not in data:
                raise ValueError("Expected a voxel run. Train with --depth greater than 1.")
            self.steps = data["steps"]
            self.food = data["food"]
            self.offsets = data["offsets"]
            self.pos = data["agent_pos"]
            self.energy = data["agent_energy"]
        self.shape = self.food.shape[1:]

    def setup(self):
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable

        fig = self.fig = plt.figure(figsize=(10, 7), facecolor="#f6f8fb")
        ax = self.ax = fig.add_axes([.01, .16, .69, .75], projection="3d")
        ax.set_facecolor(fig.get_facecolor())
        h, w, depth = self.shape
        ax.set(xlim=(-.5, w-.5), ylim=(-.5, h-.5), zlim=(-.5, depth-.5),
               xlabel="X", ylabel="Y", zlabel="Z")
        ax.set_box_aspect((w, h, depth))
        ax.view_init(elev=22, azim=-48)
        self.norm = Normalize(0, 24, clip=True)
        self.resources = ax.scatter([], [], [], marker="s", s=12, color="#078574",
                                    alpha=.52, depthshade=False)
        self.agents = ax.scatter([], [], [], c=[], cmap="plasma", norm=self.norm,
                                 s=48, edgecolors="#202640", linewidths=.5, depthshade=False)
        fig.text(.06, .92, "Primordia   /   Voxel habitat", size=19, weight="bold", color="#192442")
        fig.text(.71, .78, f"{w} × {h} × {depth} cells", weight="bold", size=14)
        self.stats = fig.text(.71, .72, "", va="top", linespacing=1.75, size=12)
        fig.text(.71, .50, "■   Food", color="#078574", weight="bold")
        fig.colorbar(ScalarMappable(norm=self.norm, cmap="plasma"),
                     cax=fig.add_axes([.71, .41, .22, .024]), orientation="horizontal",
                     label="Agent energy", ticks=[0, 12, 24], extend="max")
        self.draw(0)

    def draw(self, frame, layer=-1, show_food=True):
        i = int(frame)
        rows = slice(*self.offsets[i:i+2])
        p, energy = self.pos[rows], self.energy[rows]
        food = np.argwhere(self.food[i]) if show_food else np.empty((0, 3))
        if layer >= 0:
            mask = p[:, 2] == layer
            p, energy = p[mask], energy[mask]
            food = food[food[:, 2] == layer]
        for artist, xyz in ((self.resources, food), (self.agents, p)):
            artist.set_offsets(xyz[:, [1, 0]])
            artist.set_3d_properties(xyz[:, 2], "z")
        self.agents.set_array(energy)
        area = "All layers" if layer < 0 else f"Layer {int(layer)}"
        self.stats.set_text(f"Tick {self.steps[i]:,}   ·   {area}\n{len(p)} agents\n"
                            + (f"{len(food)} food cells" if show_food else "Food hidden"))
        return self.resources, self.agents, self.stats

    def controls(self):
        from matplotlib.widgets import Button, Slider

        fig = self.fig
        timer = fig.canvas.new_timer(interval=150)
        time = Slider(fig.add_axes([.13, .105, .47, .03]), "Frame", 0,
                      max(1, len(self.steps)-1), valstep=1, valinit=0)
        layer = Slider(fig.add_axes([.13, .05, .47, .03]), "Z (−1 all)", -1,
                       self.shape[2]-1, valstep=1, valinit=-1)
        play = Button(fig.add_axes([.71, .075, .10, .055]), "Play")
        food = Button(fig.add_axes([.82, .075, .13, .055]), "Hide food")
        fig.text(.71, .24, "Drag to rotate\nScroll to zoom", color="#44516b")

        def redraw(_):
            self.draw(int(time.val) % len(self.steps), layer.val, food.label.get_text() == "Hide food")
            fig.canvas.draw_idle()

        def toggle(_):
            if play.label.get_text() == "Play":
                play.label.set_text("Pause")
                timer.start()
            else:
                play.label.set_text("Play")
                timer.stop()
            fig.canvas.draw_idle()

        def visibility(event):
            food.label.set_text("Show food" if food.label.get_text() == "Hide food" else "Hide food")
            redraw(event)

        def zoom(event):
            if event.inaxes is self.ax:
                for get, set_limits in ((self.ax.get_xlim, self.ax.set_xlim),
                                        (self.ax.get_ylim, self.ax.set_ylim),
                                        (self.ax.get_zlim, self.ax.set_zlim)):
                    limits = np.array(get())
                    center = limits.mean()
                    set_limits(center + (limits-center) * .9**event.step)
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("scroll_event", zoom)
        timer.add_callback(lambda: time.set_val((time.val+1) % len(self.steps)))
        time.on_changed(redraw)
        layer.on_changed(redraw)
        play.on_clicked(toggle)
        food.on_clicked(visibility)
        self.widgets = (time, layer, play, food, timer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--png", type=Path, help="Save a still without opening a window")
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    replay = Replay(args.run_dir)
    if not 0 <= args.frame < len(replay.steps):
        parser.error("frame outside snapshot range")
    replay.setup()
    if args.png:
        replay.draw(args.frame)
        replay.fig.savefig(args.png, dpi=150)
    else:
        replay.controls()
        replay.widgets[0].set_val(args.frame)
        plt.show()


if __name__ == "__main__":
    main()
