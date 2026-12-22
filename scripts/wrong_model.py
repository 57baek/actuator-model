"""Result 4: what happens when the joint has friction that the model does not know?

Run from anywhere:  python scripts/wrong_model.py   (about 25 seconds)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from actuator_model.calibrate import calibrate
from actuator_model.experiment import (ANGLE_NOISE, add_noise, calibration_voltage, real_joint,
                                       times)
from actuator_model.params import TRUE
from figstyle import EDGE_LW, FIG_WIDTH, PALETTE, REF_LW, SERIES_LW, TEXT_FS, framed_legend, style_axes

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: the same calibration on two joints
# What we have: joint 1 as before, joint 2 with extra friction at low speed (0.1 N*m)
# What we want: does the calibration report that something is missing for joint 2?
# Why: error bars assume the model is right, so they cannot warn us by themselves
#   chi2 = |residuals|^2 / (n_data - 5), where residuals are in units of the sensor noise
# ---------------------------------------------------------------------------
voltages = calibration_voltage()
JOINTS = [("No missing friction", 0.0, PALETTE["secondary"]),
          ("Friction missing from the model", 0.1, PALETTE["accent"])]
fits = []
for name, extra, _ in JOINTS:
    fit = calibrate(voltages, *add_noise(*real_joint(voltages, extra), seed=1))
    fits.append(fit)
    off = np.abs(fit.params - TRUE) / fit.std
    print(f"{name:<33} chi2 = {fit.chi2:.2f}   b: {100 * (fit.params[3] / TRUE[3] - 1):+.0f}% "
          f"({off[3]:.0f} error bars)   c: {100 * (fit.params[4] / TRUE[4] - 1):+.0f}% ({off[4]:.0f} error bars)")
print(f"chi2 stays within 1 +- {2 * np.sqrt(2 / len(fits[0].residuals)):.2f} (95%) if the model is right")

# ---------------------------------------------------------------------------
# STEP 2: figure
# What we have: residuals and estimates for both joints
# What we want: left, what is left over after the fit; right, the wrong answers and their bars
# Why: random leftovers mean noise, a pattern means missing physics
#   The angle residual is averaged over 0.1 s, which shrinks pure noise by sqrt(20)
# ---------------------------------------------------------------------------
window = 20  # samples, 0.1 s
t = times(len(voltages))[window - 1:]
band = 2.0 * 1000.0 * ANGLE_NOISE / np.sqrt(window)  # mrad
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 6.4), width_ratios=[1.5, 1])
for (name, _, color), fit in reversed(list(zip(JOINTS, fits))):
    angle_residual = 1000.0 * ANGLE_NOISE * fit.residuals[: len(voltages)]  # mrad
    smooth = np.convolve(angle_residual, np.ones(window) / window, mode="valid")
    ax_left.plot(t, smooth, color=color, lw=1.8, label=f"{name}, chi2 = {fit.chi2:.2f}")
for sign in (-1, 1):
    ax_left.axhline(sign * band, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9,
                    label="Expected from noise (95%)" if sign == 1 else None)
ax_left.set_xlim(0, 10)
ax_left.set_ylim(-9, 14)
style_axes(ax_left, "What the fit leaves over", "Time (s)", "Angle residual (mrad)")
framed_legend(ax_left, loc="upper left")

for (name, _, color), fit, shift in zip(JOINTS, fits, (-0.12, 0.12)):
    ax_right.errorbar(np.arange(5) + shift, 100 * (fit.params / TRUE - 1), yerr=100 * 1.96 * fit.std / TRUE,
                      fmt="o", ms=11, mfc=color, mec=PALETTE["dark"], mew=EDGE_LW, ecolor=PALETTE["dark"],
                      elinewidth=EDGE_LW, capsize=6, capthick=EDGE_LW, zorder=3)
ax_right.axhline(0.0, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=1)
ax_right.set_xticks(range(5), ["k", "R", "J rotor", "b", "c"])
ax_right.set_xlim(-0.5, 4.5)
ax_right.set_ylim(-50, 50)
style_axes(ax_right, "Small bars, wrong answers", "Parameter", "Error (%), with 95% error bars")
fig.tight_layout()

fig.savefig(RESULT_DIR / f"wrong_model_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "wrong_model.png", dpi=150)
print("saved the figure")
plt.show()
