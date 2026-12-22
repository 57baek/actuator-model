"""Are the error bars honest? Repeat the calibration with fresh noise and count.

Run from anywhere:  python scripts/check_error_bars.py   (2 minutes on 4 cores)
"""
from multiprocessing import Pool

import numpy as np  # type: ignore

from actuator_model.calibrate import calibrate
from actuator_model.experiment import add_noise, calibration_voltage, real_joint
from actuator_model.params import NAMES, TRUE

# ---------------------------------------------------------------------------
# STEP 1: many experiments
# What we have: one "real" joint, and noise we can redraw
# What we want: the estimates and predicted error bars from each repeat
# Why: a 95% error bar should contain the true value in about 95% of repeats
#   spread / predicted = std of the estimates / average predicted std, should be about 1
# ---------------------------------------------------------------------------
REPEATS = 100
VOLTAGES = calibration_voltage()


def one_experiment(seed):
    fit = calibrate(VOLTAGES, *add_noise(*REAL, seed=seed), start=TRUE)
    return fit.params, fit.std


REAL = real_joint(VOLTAGES)

if __name__ == "__main__":
    with Pool() as pool:
        results = pool.map(one_experiment, range(100, 100 + REPEATS))
    estimates, predicted = (np.array(x) for x in zip(*results))
    spread = estimates.std(axis=0, ddof=1) / predicted.mean(axis=0)
    offset = 100 * (estimates.mean(axis=0) / TRUE - 1)
    covered = 100 * (np.abs(estimates - TRUE) < 1.96 * predicted).mean(axis=0)
    print(f"{'':<9}{'spread / predicted':>20}{'average offset':>16}{'95% bar holds truth':>21}")
    for i, name in enumerate(NAMES):
        print(f"{name:<9}{spread[i]:>20.2f}{offset[i]:>15.2f}%{covered[i]:>20.0f}%")
