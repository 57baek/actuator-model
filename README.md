# Actuator Model: Calibrating a Robot Joint, and Knowing When to Trust It

[![tests](https://github.com/57baek/actuator-model/actions/workflows/tests.yml/badge.svg)](https://github.com/57baek/actuator-model/actions/workflows/tests.yml)

One robot joint: a DC motor, a 10:1 gearbox and an arm swinging under gravity. I derive its model by hand, recover five unknown parameters from noisy sensor data, and test how far the calibrated model can be trusted.

![Before calibration the model is up to 14 deg off, after calibration it follows the reference joint](docs/figures/before_after.gif)

Motion that the calibration never saw. The reference joint is a separate MuJoCo simulation, not hardware.

## Results

| Question | Answer |
|---|---|
| Are the equations right? | They match MuJoCo to 5e-12 rad |
| Does calibration help on unseen motion? | Angle error drops from 6.9 deg to 0.02 deg |
| Is an angle sensor enough? | For motion, yes. For motor current and heat, no: heat is 14% off |
| Do small error bars mean the answer is right? | No. With missing physics they were tiny and up to 38% wrong, but the residuals gave it away |

Derivations: [docs/analysis.md](docs/analysis.md)

### 1. The hand model matches MuJoCo

![Hand model vs MuJoCo](docs/figures/model_vs_mujoco.png)

With the same physics on both sides, the two agree to rounding error. The hand model then makes two simplifications: it smooths Coulomb friction and ignores the winding's inductance. Both stay below the sensor noise.

### 2. The angle sensor alone cannot find all five parameters

![Calibration](docs/figures/calibration.png)

Friction and back-EMF both slow the joint down in the same way, so the motion fixes only a combination of them. Every point on the gray line moves identically. A current sensor picks out the right point, and all five parameters come back within about 1%.

| Parameter | True | Datasheet | Angle only | Angle + current |
|---|---|---|---|---|
| Motor constant k (N·m/A) | 0.0500 | 0.055 | 0.0549 | 0.04995 ± 0.00005 |
| Resistance R (ohm) | 0.500 | 0.42 | 0.549 | 0.4995 ± 0.0005 |
| Rotor inertia (kg·m²) | 2.00e-4 | 1.6e-4 | 2.004e-4 | 2.006e-4 ± 0.005e-4 |
| Viscous friction b (N·m·s/rad) | 0.0500 | not listed | 0.000 | 0.0497 ± 0.0007 |
| Coulomb friction c (N·m) | 0.150 | not listed | 0.152 | 0.1516 ± 0.0008 |

Error bars are 95% and include sensor noise only.

### 3. Good motion, wrong current

![Unseen motion](docs/figures/unseen_motion.png)

| Model | Angle error | Current error | Winding heat |
|---|---|---|---|
| Datasheet | 6.90 deg | 0.49 A | -10.5% |
| Calibrated, angle only | 0.02 deg | 0.21 A | -14.3% |
| Calibrated, angle + current | 0.02 deg | 0.007 A | 0.0% |

A model can predict motion perfectly and still be wrong about how hot the motor gets.

### 4. When the model is missing something

![Wrong model](docs/figures/wrong_model.png)

I gave the reference joint extra friction at low speed that my model does not have. The fit still converged with small error bars, but viscous friction came out 38% too low and Coulomb friction 24% too high. The warning is in the leftovers: chi2 rose from 1.02 to 1.89, when noise alone would keep it within 0.04 of 1.

## Limitations

- **Simulation only.** The reference joint has different friction and electrical physics from my model, but it is still a simulation. Real data is the next step.
- **Error bars cover noise, not model error.** Over 100 repeats, the predicted spread was right to about 10%, but the small simplifications shift the estimates. The 95% bar held the true Coulomb friction only 20% of the time, although it was off by just 0.8%. Run `scripts/check_error_bars.py` to see all five.
- The arm's mass, length and gear ratio are treated as exactly known.
- No backlash, gearbox flexibility, temperature effects or sensor delay.

## Run it

```bash
git clone https://github.com/57baek/actuator-model.git
cd actuator-model
conda env create -f environment.yml
conda activate actuator-model
pip install -e .
pytest
python scripts/calibration.py
```

| Script | Output |
|---|---|
| `scripts/model_vs_mujoco.py` | Result 1 |
| `scripts/calibration.py` | Result 2 |
| `scripts/unseen_motion.py` | Result 3 |
| `scripts/wrong_model.py` | Result 4 |
| `scripts/check_error_bars.py` | 100 repeated calibrations |
| `scripts/make_animation.py` | Animation |

## Layout

```
src/actuator_model/
    params.py         known values, true values, datasheet values
    model.py          hand model and RK4 simulation
    mujoco_joint.py   reference joint in MuJoCo
    experiment.py     test voltages and sensor noise
    calibrate.py      least squares, sensitivity, error bars, chi2
scripts/              one script per result, shared style in figstyle.py
tests/                model and calibration checks
docs/                 analysis and figures
```

## Related

- [inverted-pendulum-model](https://github.com/57baek/inverted-pendulum-model): the rod's equations of motion and its controllers, from P to MPC
- [motor-aware-motion-planning](https://github.com/57baek/motor-aware-motion-planning): RRT and trajectory optimization within real motor limits
- [pendulum-ros2-flight-recorder](https://github.com/57baek/pendulum-ros2-flight-recorder): the rod in ROS 2, with sensor faults found from the log alone
