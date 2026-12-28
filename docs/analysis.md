# Analysis: from the motor equations to the error bars

| Symbol | Meaning | Unit |
|---|---|---|
| $q$ | arm angle, 0 is hanging down | rad |
| $V, i$ | motor voltage and current | V, A |
| $N$ | gear ratio, motor turns per arm turn | 1 |
| $k$ | motor constant, for torque and for back-EMF | N·m/A = V·s/rad |
| $R, L$ | winding resistance and inductance | ohm, H |
| $J_{arm}, J_{rotor}$ | inertia of the arm about the joint, inertia of the rotor | kg·m² |
| $b, c$ | viscous and Coulomb friction at the joint | N·m·s/rad, N·m |
| $G = mgL_{arm}/2$ | gravity torque with the arm horizontal | N·m |

## 1. The model

**Motor.** The motor turns $N$ times faster than the arm, so its back-EMF is $kN\dot q$. Kirchhoff's voltage law:

$$V = R\thinspace i + L\frac{di}{dt} + kN\dot q$$

**Reflected inertia.** The rotor's kinetic energy is $\tfrac12 J_{rotor}(N\dot q)^2 = \tfrac12 (N^2 J_{rotor})\thinspace \dot q^2$, so at the joint the rotor feels $N^2$ times heavier. Here $N^2 J_{rotor} = 0.020$ kg·m², against 0.053 for the arm.

**Joint.** The motor torque $ki$ is multiplied by $N$ at the joint:

$$(J_{arm} + N^2 J_{rotor})\thinspace \ddot q = Nk\thinspace i - b\dot q - c\tanh(\dot q/\varepsilon) - G\sin q$$

## 2. Can we ignore the inductance?

The current settles in about $L/R = 0.5$ ms. The joint needs about $(J_{arm} + N^2J_{rotor})/(b + N^2k^2/R) = 133$ ms, roughly 270 times longer. Keeping both makes the problem stiff: RK4 would need steps below $2.785\thinspace L/R = 1.4$ ms just to stay stable.

So the hand model drops $L\thinspace di/dt$:

$$i = \frac{V - kN\dot q}{R}$$

**Check.** The reference joint keeps the inductance. The angle changes by less than 1e-3 rad, below the 2e-3 rad sensor noise.

## 3. What can the motion tell us?

Put the current into the joint equation:

$$(J_{arm} + N^2 J_{rotor})\thinspace \ddot q = \frac{Nk}{R}V - \left(b + \frac{N^2k^2}{R}\right)\dot q - c\tanh(\dot q/\varepsilon) - G\sin q$$

Five unknowns, but the motion depends on only four combinations:

$$\frac{Nk}{R}, \qquad b + \frac{N^2k^2}{R}, \qquad J_{rotor}, \qquad c$$

So there is one direction in which the parameters can change without changing the motion at all. For any $s$ close to 1:

$$k \to sk, \qquad R \to sR, \qquad b \to b + (1-s)\frac{N^2k^2}{R}$$

No amount of angle data can fix this. A current sensor can, because $i = (V - kN\dot q)/R$ does change with $s$.

**Check.** `test_different_motors_can_move_identically` simulates such a pair: same motion, different current.

## 4. The fit and its error bars

Divide each residual by its sensor noise, $r_j(p) = (y_j^{model}(p) - y_j^{data})/\sigma_j$, and minimize $|r(p)|^2$. With the sensitivity matrix $S_{jm} = \partial r_j/\partial p_m$, a small noise vector $e$ with unit variance moves the estimate by $(S^\top S)^{-1}S^\top e$, so

$$\text{cov}(p) = (S^\top S)^{-1}$$

The singular values of $S$ show what the data can see. With the angle alone, the smallest is 1.6e-6 of the largest: that is the invisible direction from section 3. With the current it is 1.9e-2, and all five parameters can be found.

**Check.** Over 100 repeats with fresh noise, the spread of the estimates matches this formula to about 10%.

## 5. When error bars are not enough

The formula assumes the model is right. Two checks do not:

**Residuals.** If only noise is left over, then

$$\chi^2 = \frac{|r|^2}{n - 5} \approx 1 \pm 2\sqrt{2/n}$$

With $n = 4000$ that is 1 ± 0.04. The normal fit gives 1.02. With low-speed friction missing from the model it gives 1.89.

**Unseen motion.** A wrong model can still fit its own data, so the calibrated model is tested on voltage steps after being fitted to sine waves.

**What even these miss.** With $\chi^2 = 1.02$, the estimates still carry small offsets, 0.8% for Coulomb friction. Removing the inductance from the reference joint removes most of it, so the cause is a known simplification. The offset is small in size but several error bars wide, because the error bars only describe noise.
