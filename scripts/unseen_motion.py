"""Result 3: does calibration improve predictions of motion it has never seen?

Run from anywhere:  python scripts/unseen_motion.py   (about 20 seconds)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from actuator_model.calibrate import calibrate
from actuator_model.experiment import (add_noise, calibration_voltage, real_joint, times,
                                       unseen_voltage)
from actuator_model.model import simulate
from actuator_model.params import DATASHEET
from figstyle import FIG_WIDTH, PALETTE, SERIES_LW, framed_legend, style_axes

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: calibrate on sine waves, predict voltage steps
# What we have: two fits from the sine-wave data, and the datasheet values
# What we want: the angle and current for voltage steps, which no fit has seen
# Why: a model that only repeats its training data is not calibrated
# ---------------------------------------------------------------------------
train = calibration_voltage()
angles, currents = add_noise(*real_joint(train), seed=1)
CASES = [("Datasheet", DATASHEET),
         ("Calibrated, angle only", calibrate(train, angles).params),
         ("Calibrated, both sensors", calibrate(train, angles, currents).params)]

test = unseen_voltage()
real_angle, real_current = real_joint(test)


def rms(x):
    return np.sqrt(np.mean(x**2))


print(f"{'':<26}{'angle error (deg)':>19}{'current error (A)':>19}{'winding heat error':>20}")
predictions = {}
for name, params in CASES:
    angle, _, amps = simulate(test, params)
    predictions[name] = (angle, amps)
    heat = params[1] * np.mean(amps**2)  # W, R i^2
    real_heat = 0.5 * np.mean(real_current**2)  # W, true R = 0.5 ohm
    print(f"{name:<26}{np.degrees(rms(angle - real_angle)):>19.3f}{rms(amps - real_current):>19.3f}"
          f"{100 * (heat / real_heat - 1):>19.1f}%")

# ---------------------------------------------------------------------------
# STEP 2: figure
# What we have: real and predicted angle and current
# What we want: top, datasheet vs calibrated angle; bottom, what the angle-only fit gets wrong
# Why: the angle-only fit predicts motion perfectly and the current badly
# ---------------------------------------------------------------------------
t = times(len(test))
COLORS = [PALETTE["accent"], PALETTE["tertiary"], PALETTE["secondary"]]
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 11), sharex=True)
ax_top.plot(t, np.degrees(real_angle), color=PALETTE["dark"], lw=6, alpha=0.28, label="Reference (MuJoCo)")
for index in (0, 2):
    name = CASES[index][0]
    ax_top.plot(t, np.degrees(predictions[name][0]), color=COLORS[index], lw=SERIES_LW,
                label=name.replace(", both sensors", ""))
for (name, _), color in zip(CASES, COLORS):
    ax_bottom.plot(t, predictions[name][1] - real_current, color=color, lw=1.6, label=name)
ax_top.set_ylim(-75, 100)
ax_bottom.set_xlim(0, t[-1])
ax_bottom.set_ylim(-1.6, 2.6)
style_axes(ax_top, "Unseen motion: voltage steps", ylabel="Joint angle (deg)")
style_axes(ax_bottom, "The angle-only fit still gets the current wrong", "Time (s)", "Current error (A)")
framed_legend(ax_top, loc="upper right", ncol=3)
framed_legend(ax_bottom, loc="upper right", ncol=3)
fig.tight_layout()

fig.savefig(RESULT_DIR / f"unseen_motion_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "unseen_motion.png", dpi=150)
print("saved the figure")
plt.show()
