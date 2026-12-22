"""Calibration: find (k, R, J_rotor, b, c) from noisy data, with error bars.

Residuals, each divided by its sensor noise:
    r = (q_model(p) - q_data) / sigma_q      and, if measured,  (i_model(p) - i_data) / sigma_i
Best fit:       minimize |r(p)|^2                        (nonlinear least squares)
Sensitivity:    S = d r / d p                            (central differences)
Error bars:     cov(p) = (S^T S)^-1
Model check:    chi2 = |r|^2 / (n_data - n_params), about 1 if the model is right
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np  # type: ignore
from scipy.optimize import least_squares  # type: ignore

from .experiment import ANGLE_NOISE, CURRENT_NOISE
from .model import simulate
from .params import ARM, DATASHEET, Arm

SCALE = np.array([0.05, 0.5, 2e-4, 0.1, 0.1])  # typical sizes, so the solver sees numbers near 1


@dataclass
class Fit:
    params: np.ndarray  # (k, R, J_rotor, b, c)
    sensitivity: np.ndarray  # S, d residual / d (p / SCALE)
    residuals: np.ndarray  # 1, in units of the sensor noise
    chi2: float  # 1

    @property
    def covariance(self) -> np.ndarray:
        """cov(p). Only meaningful when all five parameters are identifiable."""
        return np.linalg.inv(self.sensitivity.T @ self.sensitivity) * np.outer(SCALE, SCALE)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))

    @property
    def singular_values(self) -> np.ndarray:
        """Of S. One near zero means one combination of parameters leaves no trace in the data."""
        return np.linalg.svd(self.sensitivity, compute_uv=False)


def residual(scaled, voltages, angles, currents):
    """Shape (n_data,) for one parameter set or (n_data, n_sets)."""
    scaled = np.asarray(scaled)
    model_angles, _, model_currents = simulate(voltages, (scaled.T * SCALE).T)
    parts = [(model_angles.T - angles).T / ANGLE_NOISE]
    if currents is not None:
        parts.append((model_currents.T - currents).T / CURRENT_NOISE)
    return np.concatenate(parts)


def sensitivity(scaled, voltages, angles, currents, step=1e-4):
    """S by central differences. All ten simulations run together."""
    shifts = np.hstack([step * np.eye(5), -step * np.eye(5)])
    r = residual(np.asarray(scaled)[:, None] + shifts, voltages, angles, currents)
    return (r[:, :5] - r[:, 5:]) / (2.0 * step)


def calibrate(voltages, angles, currents: Optional[np.ndarray] = None, start=DATASHEET) -> Fit:
    """Fit all five parameters. Leave out `currents` to use the angle sensor alone."""
    args = (voltages, angles, currents)
    start = np.maximum(np.asarray(start) / SCALE, 0.05)  # friction starts just above zero
    result = least_squares(residual, start, jac=sensitivity, args=args,
                           bounds=([1e-3, 1e-3, 0.0, 0.0, 0.0], np.full(5, 100.0)))
    chi2 = 2.0 * result.cost / (len(result.fun) - 5)
    return Fit(result.x * SCALE, sensitivity(result.x, *args), result.fun, chi2)


def motion_groups(params, arm: Arm = ARM) -> np.ndarray:
    """The four combinations that the motion depends on.

    drive    = N k / R                (N*m/V)
    damping  = b + N^2 k^2 / R        (N*m*s/rad)
    inertia  = J_arm + N^2 J_rotor    (kg*m^2)
    friction = c                      (N*m)
    """
    k, r, j_rotor, b, c = params
    n = arm.gear_ratio
    return np.array([n * k / r, b + n**2 * k**2 / r, arm.inertia + n**2 * j_rotor, c])
