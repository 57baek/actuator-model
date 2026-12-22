"""The "real" joint: MuJoCo mechanics plus a motor winding with inductance.

It is not a copy of the hand model, so the calibration is not fitting its own output:
  - MuJoCo treats Coulomb friction as a constraint, the hand model smooths it
  - the winding has inductance, L di/dt = V - R i - k N q_dot, the hand model has none
  - optionally, extra friction at low speed that the hand model does not know about

Mapping to MuJoCo:
    gear = N,  armature = N^2 J_rotor,  damping = b,  frictionloss = c
    without inductance, voltage in and back-EMF are one actuator:
        motor torque = (k / R) V - (k^2 / R) (N q_dot)     gainprm, biasprm
"""
import mujoco  # type: ignore
import numpy as np  # type: ignore

from .model import CONTROL_PERIOD
from .params import ARM, Arm

TIME_STEP = 0.00025  # s
# solreffriction and solimpfriction below make the friction constraint stiff. With the
# default (soft) setting MuJoCo lets the joint creep, and the rotor inertia fit is off by 4%.


def build_xml(params, inductance=0.0, arm: Arm = ARM) -> str:
    k, r, j_rotor, b, c = params
    n, length = arm.gear_ratio, arm.length
    center_inertia = arm.mass * length**2 / 12.0  # kg*m^2, thin arm about its center
    if inductance > 0:  # the winding is simulated in run_joint, ctrl is the motor torque
        actuator = f'<motor joint="joint" gear="{n}"/>'
    else:  # ctrl is the voltage
        actuator = (f'<general joint="joint" gear="{n}" gainprm="{k / r}" '
                    f'biastype="affine" biasprm="0 0 {-k**2 / r}"/>')
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <option gravity="0 0 -{arm.gravity}" timestep="{TIME_STEP}" integrator="RK4"/>
      <worldbody>
        <body name="arm">
          <inertial pos="0 0 {-length / 2}" mass="{arm.mass}"
                    diaginertia="{center_inertia} {center_inertia} 1e-6"/>
          <joint name="joint" type="hinge" axis="0 -1 0" armature="{n**2 * j_rotor}"
                 damping="{b}" frictionloss="{c}"
                 solreffriction="0.001 1" solimpfriction="0.95 0.99 0.001"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-length}" size="0.015" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <actuator>{actuator}</actuator>
    </mujoco>
    """


def run_joint(voltages, params, inductance=0.0, low_speed_friction=0.0, arm: Arm = ARM):
    """Same inputs, outputs and row convention as model.simulate().

    inductance (H) turns on the winding equation, solved exactly over each small step.
    low_speed_friction (N*m) adds  -s exp(-(q_dot / 0.3)^2) tanh(q_dot / 0.002).
    """
    k, r = params[0], params[1]
    n = arm.gear_ratio
    model = mujoco.MjModel.from_xml_string(build_xml(params, inductance, arm))
    data = mujoco.MjData(model)
    steps = int(round(CONTROL_PERIOD / TIME_STEP))
    amps = 0.0  # A
    angles, rates, currents = [], [], []
    for voltage in voltages:
        for _ in range(steps):
            rate = data.qvel[0]
            if inductance > 0:
                steady = (voltage - k * n * rate) / r  # A, where the current is heading
                amps_next = steady + (amps - steady) * np.exp(-TIME_STEP * r / inductance)
                data.ctrl[0] = k * 0.5 * (amps + amps_next)  # N*m, average over the step
                amps = amps_next
            else:
                data.ctrl[0] = voltage
            data.qfrc_applied[0] = (-low_speed_friction * np.exp(-(rate / 0.3) ** 2)
                                    * np.tanh(rate / 0.002))
            mujoco.mj_step(model, data)
        angles.append(data.qpos[0])
        rates.append(data.qvel[0])
        currents.append(amps if inductance > 0 else (voltage - k * n * data.qvel[0]) / r)
    return np.array(angles), np.array(rates), np.array(currents)
