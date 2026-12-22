"""The experiment: test voltages, sensors, and the noisy "real" data."""
import numpy as np  # type: ignore

from .model import CONTROL_PERIOD
from .mujoco_joint import run_joint
from .params import TRUE, TRUE_INDUCTANCE

ANGLE_NOISE = 2e-3  # rad, standard deviation of the angle sensor
CURRENT_NOISE = 0.05  # A, standard deviation of the current sensor


def times(n_periods: int) -> np.ndarray:
    """Sensor times (s): the end of each control period."""
    return (np.arange(n_periods) + 1) * CONTROL_PERIOD


def calibration_voltage(duration: float = 10.0) -> np.ndarray:
    """Four sine waves (V). Slow ones show friction and gravity, fast ones show inertia."""
    t = np.arange(int(duration / CONTROL_PERIOD)) * CONTROL_PERIOD
    phases = np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, 4)  # rad
    waves = zip([1.0, 0.8, 0.7, 0.6], [0.3, 0.7, 1.3, 2.9], phases)  # V, Hz, rad
    return sum(a * np.sin(2.0 * np.pi * f * t + p) for a, f, p in waves)


def unseen_voltage() -> np.ndarray:
    """Voltage steps (V), a different kind of motion from the calibration."""
    steps = [1.5, -1.0, 0.6, -1.7, 0.0, 1.2, -0.5, 1.7]  # V, 0.75 s each
    return np.repeat(steps, int(0.75 / CONTROL_PERIOD))


def real_joint(voltages, low_speed_friction: float = 0.0):
    """Noise-free angle (rad) and current (A) of the "real" joint."""
    angles, _, currents = run_joint(voltages, TRUE, TRUE_INDUCTANCE, low_speed_friction)
    return angles, currents


def add_noise(angles, currents, seed: int):
    """What the sensors report."""
    rng = np.random.default_rng(seed)
    return (angles + rng.normal(0.0, ANGLE_NOISE, angles.shape),
            currents + rng.normal(0.0, CURRENT_NOISE, currents.shape))
