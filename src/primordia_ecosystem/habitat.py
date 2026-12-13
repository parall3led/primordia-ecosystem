"""Shared matplotlib view for live and recorded 3D populations."""
import numpy as np
from matplotlib.colors import Normalize, LinearSegmentedColormap

BG, PANEL = "#091522", "#102438"
INK, MUTED = "#edf6ff", "#a2b9cf"
MINT, GOLD = "#46e3bf", "#ffcd68"


class Habitat:
    def canvas(self, mode, controls=False):
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable

        fig = self.fig = plt.figure(figsize=(11, 7), facecolor=BG)
        fig.canvas.manager.set_window_title("Primordia · 3D habitat")
        h, w, depth = self.shape
        fig.text(.05, .92, "Primordia", size=22, weight="bold", color=INK)
        fig.text(.245, .925, f"3D   /   {mode.upper()}", size=11, color=MINT, weight="bold")
        fig.text(.94, .925, f"{w} × {h} × {depth}   /   {w*h*depth:,} cells",
                 ha="right", color=MUTED, size=12)
        bottom = .255 if controls else .07
        ax = self.ax = fig.add_axes([.0, bottom, .615, .89-bottom], projection="3d",
                                    facecolor=BG, computed_zorder=False)
        ax.set(xlim=(-.5, w-.5), ylim=(-.5, h-.5), zlim=(-.5, depth-.5),
               xlabel="X", ylabel="Y", zlabel="Z")
        ax.set_box_aspect((w, h, depth), zoom=.94 if controls else 1.05)
        ax.view_init(elev=22, azim=-48)
        ax.tick_params(colors=MUTED, labelsize=8, pad=0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_color(MUTED)
            axis.set_pane_color((.08, .18, .26, .55))
            axis.line.set_color("#44647d")
            axis._axinfo["grid"]["color"] = (.48, .68, .83, .18)
        self.resources = ax.scatter([], [], [], marker="s", s=14, color=MINT,
                                    alpha=.57, depthshade=False, zorder=2)
        cmap = LinearSegmentedColormap.from_list("energy", ["#af89ff", "#ff7972", GOLD, "#fff6c8"])
        norm = Normalize(0, 24, clip=True)
        self.agents = ax.scatter([], [], [], c=[], cmap=cmap, norm=norm, s=59,
                                 edgecolors=BG, linewidths=.6, depthshade=False, zorder=3)
        self.stats = fig.text(.63, .815, "", va="top", linespacing=1.5, size=15,
                              weight="bold", color=INK)
        fig.text(.63, .635, "■   Food", color=MINT, weight="bold")
        fig.text(.74, .635, "●   Agents by energy", color=GOLD, weight="bold")
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                           cax=fig.add_axes([.63, .59, .30, .016]), orientation="horizontal",
                           ticks=[0, 6, 12, 18, 24], extend="max")
        bar.ax.tick_params(colors=MUTED, length=0, labelsize=9)
        bar.outline.set_visible(False)
        self.chart = fig.add_axes([.63, bottom+.045, .30, .42-bottom], facecolor=PANEL)
        self.chart.set_title("Population across all layers", color=INK, loc="left", size=11)
        self.chart.tick_params(colors=MUTED, labelsize=8, length=0, pad=5)
        self.chart.grid(axis="y", color=MUTED, alpha=.13)
        self.chart.spines[:].set_visible(False)
        self.line, = self.chart.plot([], [], color=GOLD, lw=1.8)
        self.cursor = self.chart.axvline(0, color=MINT, lw=1.2)
        if controls:
            fig.canvas.mpl_connect("scroll_event", self.zoom)

    def render(self, tick, pos, energy, grid, layer=-1, show_food=True):
        food = np.argwhere(grid) if show_food else np.empty((0, 3))
        if layer >= 0:
            mask = pos[:, 2] == layer
            pos, energy = pos[mask], energy[mask]
            food = food[food[:, 2] == layer]
        self.agents.set_array(energy)
        for artist, xyz in ((self.resources, food), (self.agents, pos)):
            artist.set_offsets(xyz[:, [1, 0]])
            artist.set_3d_properties(xyz[:, 2], "z")
        area = "All layers" if layer < 0 else f"Layer {int(layer)}"
        self.stats.set_text(f"Tick {tick:,}   ·   {area}\n{len(pos):,} agents\n"
                            + (f"{len(food):,} food cells" if show_food else "Food hidden"))
        self.cursor.set_xdata([tick, tick])
        return self.resources, self.agents, self.stats, self.cursor

    def history(self, ticks, counts):
        self.line.set_data(ticks, counts)
        self.chart.set_xlim(ticks[0], max(ticks[0]+1, ticks[-1]))
        self.chart.set_ylim(0, max(10, max(counts)*1.12))

    def zoom(self, event):
        if event.inaxes is self.ax:
            for get, set_limits in ((self.ax.get_xlim, self.ax.set_xlim),
                                    (self.ax.get_ylim, self.ax.set_ylim),
                                    (self.ax.get_zlim, self.ax.set_zlim)):
                limits = np.array(get())
                center = limits.mean()
                set_limits(center + (limits-center) * .9**event.step)
            self.fig.canvas.draw_idle()

    def slider(self, rect, label, low, high, initial, step=None):
        from matplotlib.widgets import Slider
        widget = Slider(self.fig.add_axes(rect), label, low, high, valinit=initial,
                        valstep=step, color=MINT, track_color=PANEL)
        for t in (widget.label, widget.valtext):
            t.set_color(INK)
            t.set_fontsize(9)
        return widget

    def button(self, rect, label, callback):
        from matplotlib.widgets import Button
        widget = Button(self.fig.add_axes(rect), label, color=PANEL, hovercolor="#24496a")
        widget.label.set_color(INK)
        widget.on_clicked(callback)
        return widget
