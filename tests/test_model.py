"""The hand model against MuJoCo, and against facts we can work out by hand."""
import numpy as np  # type: ignore
import pytest

from actuator_model.experiment import ANGLE_NOISE, calibration_voltage
from actuator_model.model import current, simulate
from actuator_model.mujoco_joint import run_joint
from actuator_model.params import ARM, TRUE, TRUE_INDUCTANCE

VOLTAGES = calibration_voltage(3.0)
NO_COULOMB = TRUE * np.array([1, 1, 1, 1, 0])


def test_arm_constants():
    assert ARM.inertia == pytest.approx(0.0533333, abs=1e-6)  # kg*m^2
    assert ARM.gravity_torque == pytest.approx(1.962)  # N*m


def test_equations_match_mujoco():
    hand, mujoco = simulate(VOLTAGES, NO_COULOMB), run_joint(VOLTAGES, NO_COULOMB)
    assert np.max(np.abs(hand[0] - mujoco[0])) < 1e-9  # rad
    assert np.max(np.abs(hand[2] - mujoco[2])) < 1e-8  # A


@pytest.mark.parametrize("inductance", [0.0, TRUE_INDUCTANCE])
def test_simplifications_stay_below_sensor_noise(inductance):
    hand, mujoco = simulate(VOLTAGES, TRUE), run_joint(VOLTAGES, TRUE, inductance)
    assert np.max(np.abs(hand[0] - mujoco[0])) < ANGLE_NOISE


def test_constant_voltage_settles_where_motor_balances_gravity():
    # at rest without Coulomb friction: N k V / R = G sin q
    voltage = 1.0  # V
    angle = simulate(np.full(2000, voltage), NO_COULOMB)[0][-1]
    k, r = TRUE[:2]
    assert ARM.gravity_torque * np.sin(angle) == pytest.approx(ARM.gear_ratio * k * voltage / r, rel=1e-6)


def test_no_current_at_no_load_speed():
    k = TRUE[0]
    assert current(6.0, 6.0 / (k * ARM.gear_ratio), TRUE) == pytest.approx(0.0, abs=1e-12)


def test_many_parameter_sets_at_once():
    sets = np.column_stack([TRUE, 1.1 * TRUE])
    together = simulate(VOLTAGES, sets)[0]
    assert np.allclose(together[:, 1], simulate(VOLTAGES, 1.1 * TRUE)[0])
