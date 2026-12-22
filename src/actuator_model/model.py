"""Hand model of the joint, written so that many parameter sets run at once.

Electrical (current settles instantly, see docs/analysis.md):
    V = R i + k N q_dot                    i = (V - k N q_dot) / R

Mechanical, at the joint:
    (J_arm + N^2 J_rotor) q_ddot = N k i - b q_dot - c tanh(q_dot / eps) - G sin q

    q  arm angle from hanging down (rad)      G = m g L / 2 (N*m)
    N  gear ratio (1)                         N^2 J_rotor  reflected inertia (kg*m^2)

Parameters are an array (k, R, J_rotor, b, c), shape (5,) or (5, n_sets).
"""
import numpy as np  # type: ignore

from .params import ARM, Arm

SMOOTHING = 0.002  # rad/s, eps: width of the smoothed Coulomb friction
CONTROL_PERIOD = 0.005  # s, the voltage is held constant over each period
SUBSTEPS = 5  # RK4 steps per control period


def current(voltage, rate, params, arm: Arm = ARM):
    """Motor current (A)."""
    k, r = params[0], params[1]
    return (voltage - k * arm.gear_ratio * rate) / r


def acceleration(angle, rate, voltage, params, arm: Arm = ARM):
    """Joint acceleration (rad/s^2)."""
    k, _, j_rotor, b, c = params
    n = arm.gear_ratio
    torque = (n * k * current(voltage, rate, params, arm) - b * rate
              - c * np.tanh(rate / SMOOTHING) - arm.gravity_torque * np.sin(angle))
    return torque / (arm.inertia + n**2 * j_rotor)


def simulate(voltages, params, start_angle=0.0, start_rate=0.0, arm: Arm = ARM):
    """RK4 simulation. Returns angle (rad), rate (rad/s) and current (A).

    Row j is the state at the END of control period j, just before the voltage changes.
    The sensors are read there, so the current has had time to settle.
    Shapes are (n_periods,) for one parameter set or (n_periods, n_sets).
    """
    params = np.asarray(params, dtype=float)
    dt = CONTROL_PERIOD / SUBSTEPS
    angle = np.full(params.shape[1:], start_angle, dtype=float)
    rate = np.full(params.shape[1:], start_rate, dtype=float)
    angles, rates, currents = [], [], []
    for voltage in voltages:
        for _ in range(SUBSTEPS):
            v1, a1 = rate, acceleration(angle, rate, voltage, params, arm)
            v2 = rate + 0.5 * dt * a1
            a2 = acceleration(angle + 0.5 * dt * v1, v2, voltage, params, arm)
            v3 = rate + 0.5 * dt * a2
            a3 = acceleration(angle + 0.5 * dt * v2, v3, voltage, params, arm)
            v4 = rate + dt * a3
            a4 = acceleration(angle + dt * v3, v4, voltage, params, arm)
            angle = angle + dt / 6.0 * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
            rate = rate + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        angles.append(angle)
        rates.append(rate)
        currents.append(current(voltage, rate, params, arm))
    return np.array(angles), np.array(rates), np.array(currents)
