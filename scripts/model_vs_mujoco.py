"""Result 1: is the hand model right? Compare it with MuJoCo, one effect at a time.

Run from anywhere:  python scripts/model_vs_mujoco.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from actuator_model.experiment import ANGLE_NOISE, calibration_voltage, times
from actuator_model.model import simulate
from actuator_model.mujoco_joint import run_joint
from actuator_model.params import TRUE, TRUE_INDUCTANCE
from figstyle import FIG_WIDTH, PALETTE, REF_LW, SERIES_LW, TEXT_FS, framed_legend, style_axes

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: three stages
# What we have: the same voltage and the same true parameters for both simulators
# What we want: the angle difference as each effect is switched on
# Why: A checks the equations; B and C show the size of what the hand model simplifies
#   A  no Coulomb friction, no inductance   same equations on both sides
#   B  + Coulomb friction                   smoothed by hand, a constraint in MuJoCo
#   C  + winding inductance                 ignored by hand; this is the "real" joint
# ---------------------------------------------------------------------------
voltages = calibration_voltage()
t = times(len(voltages))  # s
no_coulomb = TRUE * np.array([1, 1, 1, 1, 0])
STAGES = [("A: equations only", no_coulomb, 0.0, PALETTE["primary"]),
          ("B: + Coulomb friction", TRUE, 0.0, PALETTE["accent"]),
          ("C: + inductance", TRUE, TRUE_INDUCTANCE, PALETTE["secondary"])]

results = []
for name, params, inductance, color in STAGES:
    hand, _, _ = simulate(voltages, params)
    mujoco_angle, _, _ = run_joint(voltages, params, inductance)
    error = np.abs(hand - mujoco_angle)  # rad
    results.append((name, hand, mujoco_angle, error, color))
    print(f"{name:<24} largest angle difference {error.max():.1e} rad")

# ---------------------------------------------------------------------------
# STEP 2: figure
# What we have: angles and differences for the three stages
# What we want: top, hand model and MuJoCo together; bottom, their difference
# Why: the sensor noise line shows that the differences are too small to measure directly
# ---------------------------------------------------------------------------
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 11), sharex=True)
_, hand, mujoco_angle, _, color = results[2]
ax_top.plot(t, np.degrees(hand), color=color, lw=SERIES_LW, label="Hand model")
ax_top.plot(t[::40], np.degrees(mujoco_angle[::40]), "o", ms=9, mfc="white", mec=PALETTE["dark"], mew=2.0,
            label="MuJoCo (stage C)")
for name, _, _, error, color in results:
    ax_bottom.semilogy(t, np.maximum(error, 1e-14), color=color, lw=1.6, label=name)
ax_bottom.axhline(ANGLE_NOISE, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9)
ax_bottom.text(9.9, ANGLE_NOISE * 2, "sensor noise", color=PALETTE["ref"], fontsize=TEXT_FS, ha="right")
ax_top.set_ylim(-60, 85)
ax_bottom.set_xlim(0, 10)
ax_bottom.set_ylim(1e-14, 1e3)
ax_bottom.set_yticks([1e-12, 1e-9, 1e-6, 1e-3])
style_axes(ax_top, "Same voltage, hand model vs MuJoCo", ylabel="Joint angle (deg)")
style_axes(ax_bottom, "Difference, one effect at a time", "Time (s)", "Angle difference (rad)")
framed_legend(ax_top, loc="upper right", ncol=2)
framed_legend(ax_bottom, loc="upper left", ncol=3)
fig.tight_layout()

fig.savefig(RESULT_DIR / f"model_vs_mujoco_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "model_vs_mujoco.png", dpi=150)
print("saved the figure")
plt.show()
