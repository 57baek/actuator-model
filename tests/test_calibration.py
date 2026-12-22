"""Can the calibration find the parameters, and does it know when it cannot?"""
import numpy as np  # type: ignore
import pytest

from actuator_model.calibrate import calibrate, motion_groups
from actuator_model.experiment import (add_noise, calibration_voltage, real_joint,
                                       unseen_voltage)
from actuator_model.model import simulate
from actuator_model.params import ARM, DATASHEET, TRUE

VOLTAGES = calibration_voltage()


@pytest.fixture(scope="module")
def data():
    return add_noise(*real_joint(VOLTAGES), seed=1)


@pytest.fixture(scope="module")
def both(data):
    return calibrate(VOLTAGES, *data)


@pytest.fixture(scope="module")
def angle_only(data):
    return calibrate(VOLTAGES, data[0])


def test_different_motors_can_move_identically():
    # k -> s k, R -> s R, b -> b + (1 - s) N^2 k^2 / R leaves the motion unchanged
    k, r, j_rotor, b, c = TRUE
    s = 1.05
    twin = np.array([s * k, s * r, j_rotor, b + (1 - s) * ARM.gear_ratio**2 * k**2 / r, c])
    original, copy = simulate(VOLTAGES, TRUE), simulate(VOLTAGES, twin)
    assert np.max(np.abs(original[0] - copy[0])) < 1e-9  # rad, same motion
    assert np.max(np.abs(original[2] - copy[2])) > 0.1  # A, different current


def test_both_sensors_recover_all_parameters(both):
    assert np.allclose(both.params / TRUE, 1.0, atol=0.03)
    assert both.chi2 == pytest.approx(1.0, abs=0.05)


def test_angle_only_recovers_combinations_but_not_parameters(angle_only):
    assert np.allclose(motion_groups(angle_only.params) / motion_groups(TRUE), 1.0, atol=0.03)
    assert angle_only.singular_values[-1] / angle_only.singular_values[0] < 1e-4


def test_calibration_predicts_unseen_motion(both):
    test = unseen_voltage()
    real = real_joint(test)[0]

    def error(params):
        return np.degrees(np.sqrt(np.mean((simulate(test, params)[0] - real) ** 2)))

    assert error(DATASHEET) > 5.0  # deg
    assert error(both.params) < 0.1  # deg


def test_chi2_flags_missing_friction():
    fit = calibrate(VOLTAGES, *add_noise(*real_joint(VOLTAGES, low_speed_friction=0.1), seed=1))
    assert fit.chi2 > 1.5
