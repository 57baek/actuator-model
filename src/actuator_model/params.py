"""Parameters of the joint: what we know and what we have to find.

The joint is a DC motor, an N:1 gearbox and a uniform arm that swings under gravity.
The arm angle is measured from hanging straight down.
"""
from dataclasses import dataclass

import numpy as np  # type: ignore

NAMES = ["k", "R", "J_rotor", "b", "c"]
UNITS = ["N*m/A", "ohm", "kg*m^2", "N*m*s/rad", "N*m"]


@dataclass(frozen=True)
class Arm:
    """Known values: read from a label, or measured with a scale and a ruler."""
    mass: float = 1.0  # kg
    length: float = 0.4  # m
    gravity: float = 9.81  # m/s^2
    gear_ratio: float = 10.0  # 1, motor turns per arm turn

    @property
    def inertia(self) -> float:
        """Uniform thin arm about its end: m L^2 / 3 (kg*m^2)."""
        return self.mass * self.length**2 / 3.0

    @property
    def gravity_torque(self) -> float:
        """Torque that holds the arm horizontal: m g L / 2 (N*m)."""
        return self.mass * self.gravity * self.length / 2.0


ARM = Arm()

# Unknown to the calibration, used only to generate the "real" data:
#   k        motor constant (N*m/A), also the back-EMF constant (V*s/rad)
#   R        winding resistance (ohm)
#   J_rotor  rotor inertia, on the motor side of the gearbox (kg*m^2)
#   b        viscous friction at the joint (N*m*s/rad)
#   c        Coulomb friction at the joint (N*m)
TRUE = np.array([0.05, 0.5, 2.0e-4, 0.05, 0.15])
TRUE_INDUCTANCE = 2.5e-4  # H, present in the "real" joint, ignored by the hand model

# A plausible datasheet: motor values are a bit off, friction is not listed at all.
DATASHEET = np.array([0.055, 0.42, 1.6e-4, 0.0, 0.0])
