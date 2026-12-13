"""Inspect a saved voxel run. Drag to orbit, scroll to zoom or scrub time."""
import argparse
from pathlib import Path

import numpy as np
from .habitat import Habitat, MUTED


class Replay(Habitat):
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

    def setup(self, interactive=False):
        self.canvas("Replay", controls=interactive)
        self.history(self.steps, np.diff(self.offsets))
        self.draw(0)

    def draw(self, frame, layer=-1, show_food=True):
        i = int(frame)
        rows = slice(*self.offsets[i:i+2])
        return self.render(self.steps[i], self.pos[rows], self.energy[rows],
                           self.food[i], layer, show_food)

    def controls(self):
        fig = self.fig
        timer = fig.canvas.new_timer(interval=150)
        time = self.slider([.13, .145, .41, .03], "Frame", 0, max(1, len(self.steps)-1), 0, 1)
        layer = self.slider([.13, .075, .41, .03], "Z (−1 all)", -1, self.shape[2]-1, -1, 1)
        fig.text(.63, .075, "Drag to rotate   ·   Scroll to zoom", color=MUTED)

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

        play = self.button([.63, .135, .13, .055], "Play", toggle)
        food = self.button([.78, .135, .15, .055], "Hide food", visibility)
        timer.add_callback(lambda: time.set_val((time.val+1) % len(self.steps)))
        time.on_changed(redraw)
        layer.on_changed(redraw)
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
    replay.setup(interactive=not args.png)
    if args.png:
        replay.draw(args.frame)
        replay.fig.savefig(args.png, dpi=150)
    else:
        replay.controls()
        replay.widgets[0].set_val(args.frame)
        plt.show()


if __name__ == "__main__":
    main()
