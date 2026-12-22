"""Animation for the top of the README: reference joint vs hand model, before and after calibration.

Run from anywhere:  python scripts/make_animation.py   (about 40 seconds)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
from matplotlib.animation import FuncAnimation, PillowWriter  # type: ignore
from matplotlib.patches import Circle  # type: ignore

from actuator_model.calibrate import calibrate
from actuator_model.experiment import add_noise, calibration_voltage, real_joint, unseen_voltage
from actuator_model.model import CONTROL_PERIOD, simulate
from actuator_model.params import DATASHEET
from figstyle import EDGE_LW, FIG_WIDTH, FRAME_LW, PALETTE, TEXT_FS, TITLE_FS, full_frame

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: simulate the unseen motion
# What we have: datasheet parameters and calibrated parameters
# What we want: the reference angle and both predictions, 20 frames per second
# Why: this is the test that matters, motion the calibration never saw
# ---------------------------------------------------------------------------
train = calibration_voltage()
calibrated = calibrate(train, *add_noise(*real_joint(train), seed=1)).params
test = unseen_voltage()
FPS = 20
every = int(round(1 / (FPS * CONTROL_PERIOD)))
real = real_joint(test)[0][::every]  # rad
PANELS = [("Before calibration (datasheet)", simulate(test, DATASHEET)[0][::every], PALETTE["accent"]),
          ("After calibration", simulate(test, calibrated)[0][::every], PALETTE["secondary"])]

# ---------------------------------------------------------------------------
# STEP 2: draw
# What we have: angles for every frame
# What we want: the reference arm in gray behind, the hand model in color in front
# Why: when the model is right, the two arms line up
#   arm tip: (sin q, -cos q)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 6.6))
arms, texts = [], []
for ax, (title, _, color) in zip(axes, PANELS):
    ghost = ax.plot([], [], color=PALETTE["soft"], lw=26, solid_capstyle="round", zorder=2)[0]
    edge = ax.plot([], [], color=PALETTE["dark"], lw=14, solid_capstyle="round", zorder=3)[0]
    fill = ax.plot([], [], color=color, lw=10.8, solid_capstyle="round", zorder=4)[0]
    arms.append((ghost, edge, fill))
    ax.add_patch(Circle((0, 0), 0.17, fc="white", ec=PALETTE["dark"], lw=FRAME_LW, zorder=5))
    ax.add_patch(Circle((0, 0), 0.055, fc=PALETTE["dark"], ec=PALETTE["dark"], lw=EDGE_LW, zorder=6))
    texts.append(ax.text(0.5, 0.92, "", transform=ax.transAxes, ha="center", va="center",
                         fontsize=TITLE_FS, color=color))
    ax.set_title(title, fontsize=TITLE_FS, pad=10)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.2, 0.55)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    full_frame(ax)
clock = fig.text(0.012, 0.03, "", fontsize=TEXT_FS, color=PALETTE["dark"])
fig.text(0.988, 0.03, "gray: reference joint (MuJoCo)   color: my model", ha="right", fontsize=TEXT_FS,
         color=PALETTE["soft_dark"])
fig.subplots_adjust(left=0.012, right=0.988, top=0.92, bottom=0.09, wspace=0.03)


def draw(frame):
    for parts, text, (_, track, _) in zip(arms, texts, PANELS):
        for part, q in zip(parts, (real[frame], track[frame], track[frame])):
            part.set_data([0, np.sin(q)], [0, -np.cos(q)])
        text.set_text(f"off by {abs(np.degrees(track[frame] - real[frame])):.1f} deg")
    clock.set_text(f"t = {(frame * every + 1) * CONTROL_PERIOD:.1f} s")
    return []


if __name__ == "__main__":
    animation = FuncAnimation(fig, draw, frames=len(real), interval=1000 / FPS)
    animation.save(RESULT_DIR / f"before_after_{TIMESTAMP}.gif", writer=PillowWriter(fps=FPS), dpi=70)
    animation.save(FIGURE_DIR / "before_after.gif", writer=PillowWriter(fps=FPS), dpi=70)
    print("saved the figure")
    plt.show()
