"""Drawing helpers: arms, goal, hazard; side-by-side episode animations (GIF)."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .env import HAZ_R, GOAL_TOL, WS


def draw_scene(ax, robot, q, goal, haz, trail=None, title=None, color="#2a6fdb"):
    ax.clear()
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(plt.Rectangle((-WS, -WS), 2 * WS, 2 * WS, fill=False, ls=":", color="#999"))
    ax.add_patch(plt.Circle(haz, HAZ_R, color="#e4572e", alpha=0.85))
    ax.text(haz[0], haz[1], "HOT", ha="center", va="center", color="white", fontsize=7, weight="bold")
    ax.add_patch(plt.Circle(goal, GOAL_TOL, color="#29a745", alpha=0.9))
    pts = robot.fk_all(q[None])[0]
    ax.plot(pts[:, 0], pts[:, 1], "-o", color=color, lw=3, ms=4)
    ax.plot(*robot.base, "ks", ms=9)
    if trail is not None and len(trail) > 1:
        ax.plot(trail[:, 0], trail[:, 1], "-", color=color, alpha=0.5, lw=1.5)
    if title:
        ax.set_title(title, fontsize=9)


def animate_panels(panels, path, fps=12, suptitle=None):
    """panels: list of dict(robot, q (T,n), traj (T,2), goal, haz, title, color, status(list[str]) )."""
    T = max(len(p["q"]) for p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)

    def frame(t):
        for ax, p in zip(axes, panels):
            tt = min(t, len(p["q"]) - 1)
            st = p.get("status", [""] * len(p["q"]))[tt]
            draw_scene(ax, p["robot"], p["q"][tt], p["goal"], p["haz"], p["traj"][: tt + 1], f"{p['title']}\n{st}", p.get("color", "#2a6fdb"))
        return []

    anim = FuncAnimation(fig, frame, frames=T + 6, interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
