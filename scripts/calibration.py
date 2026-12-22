"""Result 2: can the parameters be recovered, and how well?

Run from anywhere:  python scripts/calibration.py   (about 20 seconds)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from actuator_model.calibrate import calibrate, motion_groups
from actuator_model.experiment import add_noise, calibration_voltage, real_joint
from actuator_model.params import DATASHEET, NAMES, TRUE, UNITS
from figstyle import EDGE_LW, FIG_WIDTH, PALETTE, REF_LW, SERIES_LW, TEXT_FS, framed_legend, style_axes

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: noisy data and two calibrations
# What we have: 10 s of angle and current from the "real" joint, with sensor noise
# What we want: (k, R, J_rotor, b, c) with the angle sensor alone, then with both sensors
# Why: the comparison shows what the current sensor is worth
# ---------------------------------------------------------------------------
voltages = calibration_voltage()
angles, currents = add_noise(*real_joint(voltages), seed=1)
motion = calibrate(voltages, angles)
both = calibrate(voltages, angles, currents)

print(f"{'':<9}{'true':>10}{'datasheet':>11}{'angle only':>12}{'both':>10}{'+- 95%':>10}  unit")
for i, (name, unit) in enumerate(zip(NAMES, UNITS)):
    print(f"{name:<9}{TRUE[i]:>10.3g}{DATASHEET[i]:>11.3g}{motion.params[i]:>12.4g}{both.params[i]:>10.4g}"
          f"{1.96 * both.std[i]:>10.2g}  {unit}")
print(f"chi2: angle only {motion.chi2:.2f}, both {both.chi2:.2f} (about 1 means the model fits)")

# ---------------------------------------------------------------------------
# STEP 2: why the angle alone is not enough
# What we have: the singular values of the sensitivity matrix S
# What we want: is there a combination of parameters that leaves no trace in the data?
# Why: a singular value near zero means yes, and then no amount of data helps
#   The motion depends only on N k / R, b + N^2 k^2 / R, J_rotor and c: four numbers, five unknowns
# ---------------------------------------------------------------------------
for name, fit in [("angle only", motion), ("both", both)]:
    s = fit.singular_values
    print(f"{name:<11} smallest / largest singular value: {s[-1] / s[0]:.1e}")
ratio = motion_groups(motion.params) / motion_groups(TRUE)
print("angle only, the four combinations / true:", np.round(ratio, 3))

# ---------------------------------------------------------------------------
# STEP 3: figure
# What we have: both fits
# What we want: left, the line of (R, b) pairs that move identically; right, the error bars
# Why: the angle sensor cannot choose a point on the line, the current sensor can
#   drive a = N k / R and damping d = b + N^2 k^2 / R are fixed, so b = d - a^2 R
# ---------------------------------------------------------------------------
fig, (ax_line, ax_bars) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 6.4))
drive, damping, _, _ = motion_groups(motion.params)
r_line = np.linspace(0.0, damping / drive**2, 100)  # ohm
ax_line.plot(r_line, damping - drive**2 * r_line, color=PALETTE["soft_dark"], lw=SERIES_LW,
             label="Angle only: any point fits")
ax_line.plot(both.params[1], both.params[3], "o", ms=13, mfc=PALETTE["secondary"], mec=PALETTE["dark"],
             mew=EDGE_LW, ls="none", label="Angle + current")
ax_line.plot(TRUE[1], TRUE[3], "+", ms=26, mew=REF_LW, color=PALETTE["ref"], ls="none", label="True value")
ax_line.set_xlim(0, 0.62)
ax_line.set_ylim(-0.02, 0.85)
style_axes(ax_line, "Friction and back-EMF look the same", "Resistance R (ohm)", "Viscous friction b (N m s/rad)")
framed_legend(ax_line, loc="upper right")

error = 100.0 * (both.params / TRUE - 1.0)  # %
bar = 100.0 * 1.96 * both.std / TRUE  # %
ax_bars.axhline(0.0, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=1)
ax_bars.errorbar(range(5), error, yerr=bar, fmt="o", ms=12, mfc=PALETTE["secondary"], mec=PALETTE["dark"],
                 mew=EDGE_LW, ecolor=PALETTE["dark"], elinewidth=EDGE_LW, capsize=8, capthick=EDGE_LW, zorder=3)
ax_bars.text(4.4, 0.12, "true", color=PALETTE["ref"], fontsize=TEXT_FS, ha="right")
ax_bars.set_xticks(range(5), ["k", "R", "J rotor", "b", "c"])
ax_bars.set_xlim(-0.5, 4.5)
ax_bars.set_ylim(-3.2, 3.2)
style_axes(ax_bars, "Angle + current: all five recovered", "Parameter", "Error (%), with 95% error bars")
fig.tight_layout()

fig.savefig(RESULT_DIR / f"calibration_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "calibration.png", dpi=150)
print("saved the figure")
plt.show()
