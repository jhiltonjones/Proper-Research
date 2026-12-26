# Code the dual-catheter project yourself

<p class="lead">This guide builds the whole project in 22 small files. You type each file, run it, and compare what it prints. In the end you have your own version of everything: the model of the two catheters with its Jacobian, the five controllers, vessel walls, and a controller that learns. It gives the same numbers as the project's code.</p>

The theory is in the companion, `STUDY_GUIDE.md`: every derivation, every controller, exercises and self-tests. Equation numbers are the same in both guides and in `DUAL_CATHETER_JACOBIAN_DERIVATION.md`.

- [How to work with this guide](#how-to-work-with-this-guide)
- [The project in a few pages](#the-project-in-a-few-pages)
- [Conventions](#conventions)
- [Step 1: The numbers of the instrument and the scene](#step-1-the-numbers-of-the-instrument-and-the-scene)
- [Step 2: Rotations](#step-2-rotations)
- [Step 3: The shape of the beam, and how its points move](#step-3-the-shape-of-the-beam-and-how-its-points-move)
- [Step 4: The field of a magnet](#step-4-the-field-of-a-magnet)
- [Step 5: The loads on the beam](#step-5-the-loads-on-the-beam)
- [Step 6: Energy, gradient and Hessian](#step-6-energy-gradient-and-hessian)
- [Step 7: The shape that the beam takes](#step-7-the-shape-that-the-beam-takes)
- [Step 8: The Jacobian](#step-8-the-jacobian)
- [Step 9: How firmly the beam is held](#step-9-how-firmly-the-beam-is-held)
- [Step 10: The robot arm](#step-10-the-robot-arm)
- [Step 11: What the robot may do](#step-11-what-the-robot-may-do)
- [Step 12: A solver for quadratic programs](#step-12-a-solver-for-quadratic-programs)
- [Step 13: One tip, and two ways to hold it from each place](#step-13-one-tip-and-two-ways-to-hold-it-from-each-place)
- [Step 14: The path, and the state of the robot](#step-14-the-path-and-the-state-of-the-robot)
- [Step 15: Linear controllers, and the closed loop](#step-15-linear-controllers-and-the-closed-loop)
- [Step 16: A plan over the whole path](#step-16-a-plan-over-the-whole-path)
- [Step 17: The map](#step-17-the-map)
- [Step 18: The multi-solution MPC](#step-18-the-multi-solution-mpc)
- [Step 19: Vessel walls](#step-19-vessel-walls)
- [Step 20: A beam that the controller does not know](#step-20-a-beam-that-the-controller-does-not-know)
- [Step 21: The model in C](#step-21-the-model-in-c)
- [Step 22: Letting go of the tip](#step-22-letting-go-of-the-tip)
- [From your steps to the project](#from-your-steps-to-the-project)
- [Changing things](#changing-things)
- [When something does not work](#when-something-does-not-work)
- [All numbers in one place](#all-numbers-in-one-place)

**Would you like a smaller start?** `one_variable.py` in the same folder is the whole project with a single variable: a compass needle on a spring, 93 lines. It has several positions of rest, a snap, a Jacobian, two ways to hold it, and one controller that fails and one that does not. The study guide begins with it.

## How to work with this guide

### Set up your folder

The finished files are in `proper_research/learning/phase8d_dual_catheter_overlap/from_scratch`. Write yours in a folder next to it:

```bash
cd proper_research/learning/phase8d_dual_catheter_overlap
mkdir my_version
cp from_scratch/check_against_project.py my_version/
cd my_version
```

Keep the file names, because each file imports from the ones before it. You need Python 3.12 with numpy and scipy, and matplotlib if you want to draw the figures again.

### For each step

1. Read the idea and the equations at the start of the chapter.
2. Type the code. Its blocks follow each other: together, the blocks of a chapter are the complete file.
3. Run it. Every file checks itself, and the chapter shows what it should print. Your last digits may differ, and so will the times.
4. Compare it with the project's own code: `python3 check_against_project.py 7` does this for step 7. (Steps 17, 18, 21 and 22 have no such comparison, see there.)

If a step does not want to work, copy the finished file and go on. Each step only uses what the earlier ones define, so you can come back to it.

### Two scenes

Most of the guide uses one scene: the weight of the tip magnets counts, the external magnet is a strong one of 50 × 50 mm, and the path is an S-bend. From step 15 on there is a second one, which you get with `LIGHT=1` in front of a command:

```bash
LIGHT=1 python3 step15_linear.py
```

It has the smaller magnet of 30 × 30 mm, tip magnets without weight, and a path into a side branch. The project needs both. In the first scene, a controller that knows about stability does well by itself. In the second, that knowledge leads it into a dead end, and only the map of step 17 finds the way out.

### What the checks tell you

Nearly every check compares a formula with finite differences: it changes an input by a small $h$ up and down, and divides the change of the output by $2h$. That is not exact either, as the figure shows for the Jacobian of step 8. With $h$ too large the curvature of the function spoils it, with $h$ too small the rounding of the computer does.

![How far the finite differences for one column of the Jacobian (length of the inner catheter) are from the formula of step 8. No step size gives all 16 digits.](figures/differences.svg)

All checks print `off`: the largest difference, divided by the largest number. Read it like this:

| Off by | Meaning |
|---|---|
| 1e-6 or less | The formula is right. What is left is the error of the finite differences |
| 1e-5 to 1e-3 | Fine where the chapter shows the same. Otherwise a small term is missing |
| 1e-2 to 1e-1 | A term is missing |
| 0.5, 1 or 2 | A factor of 2, a whole part that is missing, or a wrong sign |

### Milestones

| After step | You have |
|---|---|
| 9 | A beam that bends, is held firmly or loosely, and snaps |
| 13 | A formula for the two ways to hold the tip from any place of the magnet, and a robot that uses them |
| 15 | The first closed loops. Two of the three controllers lose the tip in one scene, the third in the other |
| 16 | A plan over the whole path, and the nonlinear MPC that follows it |
| 18 | The multi-solution MPC, the core of the project |
| 20 | Vessel walls, and a controller that learns a beam it does not know |
| 21 | The same with the compiled model, up to 40 times faster |
| 22 | A robot that lets go of the tip where that is better |

### How long the programs run

On a laptop with an M-series chip, one core per program:

| Steps | In Python | With `COMPILED=1` |
|---|---|---|
| 1 to 12 | Under a second each | |
| 13, 14, 19, 21 | 1 to 8 s | |
| 15 | 50 s | 6 s |
| 16 | 55 s | 13 s |
| 17 | 23 s | 5 s |
| 18 | 1.5 min | 25 s |
| 20 | 1 min | 10 s |
| 22 | 3 min | 35 s |

`COMPILED=1 python3 step18_multi_solution.py` uses the project's model in C (step 21) in place of your steps 7, 8 and 9. To use it before you get to step 21, copy the finished `step21_compiled.py` into your folder. It needs a C compiler; on a Mac, `xcode-select --install` provides one.

## The project in a few pages

### The task

A robot arm holds a magnet next to a patient's head. Inside the head there are two soft tubes, one inside the other: the catheters. They go in at a fixed point, and each has a small ring magnet at its tip. The two tip magnets point in opposite directions. By moving the magnet outside, and by feeding the two catheters, the tip of the inner catheter has to follow a path.

![The scene of all examples in this guide. The robot may not bring the magnet into the head or below the lowest height, and it has to stay outside the keep-out circle round the insertion point.](figures/scene.svg)

The controller has eight inputs, six joint angles and two lengths. This guide calls them

```math
z = [q_1, \ldots, q_6,\ L_i,\ L_o]
```

and it has to control three numbers: the place of the inner tip.

### From the inputs to the tip

![The parts of the project, and the steps in which you write them.](figures/chain.svg)

1. The arm turns joint angles into the place $r$ and the dipole $m$ of the external magnet (step 10).
2. For this magnet and these lengths, the beam takes the shape in which its energy is lowest: the energy of bending, plus that of the two tip magnets in the field, plus that of the push between them, plus that of their weight (steps 1 to 7). The shape is a list of 24 small bends $u$.
3. From the shape follow the tip, and how firmly it is held (step 9).
4. The Jacobian says how the tip changes with the eight inputs. It comes from a formula, without solving the beam again (step 8).
5. The controller uses all of this to choose the next change of $z$, ten times per second (steps 12 to 18).

### Why ordinary tracking is not enough

There are eight inputs for three outputs, so the same tip can be held in many ways. First of all, the magnet can be in many places. They are not equally good:

![The same tip, held by the magnet from two places round the head. In one the tip is held softly, and a small disturbance makes it snap. In the other it is held five times as firmly.](figures/the_dip.svg)

And even from one place there are two ways: the magnet can pull the tip or push it.

![Two ways to hold the tip from the same place of the magnet. Right: the magnet is lifted off the head. It gets weaker, and the two ways come together until they are the same. This point is called the gate.](figures/two_ways.svg)

Three numbers describe how good a way is. All of them come from step 9:

| | Name | Meaning |
|---|---|---|
| $k$ | Tip stiffness | The force that moves the tip by a given distance, in its weakest direction (mN/m) |
| $\rho$ | Stiffness ratio | How much of the beam's own stiffness the magnets leave. 1: all of it. 0: the beam snaps into another shape |
| $a$ | Alignment | Cosine between the tip magnet and the field. +1: attracted, −1: repelled, near 0: only turned |

A controller that only looks at the tip error does not see any of these. On the S-bend, two of the five controllers below follow the path perfectly until $\rho$ reaches zero. Then the tip jumps by up to 5 cm.

A controller that knows about them can still go wrong. It takes the next small step to a firmer hold, and this may lead away from the good ways: they lie far apart, and the way between them can get worse before it gets better. This is why the last controller first makes a map of all ways to hold the tip along the path. It compares the best way through the map with what it would do without it, and takes the better one.

### The five controllers

| Controller | Step | Looks ahead | Knows about stability | Ways it considers |
|---|---|---|---|---|
| Inverse Jacobian | 15 | 1 step | No | The one it is in |
| Linear MPC | 15 | 15 steps | No | The one it is in |
| Linear MPC with stability | 15 | 15 steps | Yes | The one it is in |
| One-start nonlinear MPC | 16 | The whole path | Yes | The one it is in |
| Multi-solution MPC | 18 | The whole path | Yes | The one it is in, and all that the map has |

The last three minimise the same cost over the steps $j$ of their horizon:

```math
J = \sum_j \Delta_j\Big(4\cdot 10^6\, h(e_j) + 0.002\,(\ln k_j)^2 + |v_j|^2\Big) + 4\sum_j |v_j - v_{j-1}|^2 \qquad (19)
```

$e_j$ is the tip error, $h$ is its square up to 0.5 mm and grows only linearly beyond, $k_j$ is the tip stiffness in N/m, $v_j$ the change of the eight inputs in one step (rad and m), and $\Delta_j$ the number of steps that stage $j$ stands for. In words: stay on the path, prefer a firm hold, and move little and smoothly. The limits come on top: speeds, joints, head, table, keep-out circle, and $\rho \ge 0.5$.

### The files

| File | Lines | What is in it | Uses steps |
|---|---|---|---|
| `step01_instrument.py` | 100 | All numbers: tubes, magnets, scene | |
| `step02_rotations.py` | 48 | Rotations and their derivative | |
| `step03_rod.py` | 49 | The shape for given bends | 1, 2 |
| `step04_dipole.py` | 39 | The field of a magnet and its derivatives | 1 |
| `step05_loads.py` | 108 | Forces and torques on the tip magnets | 1, 2, 4 |
| `step06_beam.py` | 118 | Energy, gradient, Hessian | 1, 2, 3, 5 |
| `step07_solve.py` | 63 | The shape in balance | 1, 6 |
| `step08_jacobian.py` | 80 | The Jacobian | 1, 2, 4, 6, 7 |
| `step09_stability.py` | 84 | $k$, $\rho$, $a$ and their slopes | 1, 6, 7, 8 |
| `step10_arm.py` | 104 | The robot arm | 1, 2 |
| `step11_limits.py` | 89 | Head, table, speeds | 1, 2, 10 |
| `step12_qp.py` | 79 | A solver for quadratic programs | |
| `step13_hold.py` | 150 | The two ways to hold one tip, and a formula for them | 1, 6 to 11 |
| `step14_state.py` | 143 | The path; everything a controller needs to know about one state | 1, 6 to 11, 13 |
| `step15_linear.py` | 189 | Three linear controllers, the closed loop | 1, 7, 9 to 14 |
| `step16_plan.py` | 283 | Plans by SQP, the one-start MPC | 10 to 12, 14, 15 |
| `step17_map.py` | 186 | The map and the best way through it | 1, 9 to 11, 13 to 16 |
| `step18_multi_solution.py` | 94 | The multi-solution MPC | 1, 14 to 17 |
| `step19_walls.py` | 95 | Vessel walls | 1, 5 |
| `step20_adapt.py` | 149 | The real beam, and learning it | 1, 2, 6 to 8, 10, 14 to 16, 18 |
| `step21_compiled.py` | 110 | The model in C | 1, 2, 6 |
| `step22_regrasp.py` | 123 | Letting go of the tip, and taking hold of it again | 1, 7, 10, 11, 14, 16 to 18 |

## Conventions

### Units and directions

Everything inside the code is in SI units: metres, newtons, radians, teslas, seconds. Only `print` and the figures use mm, mN/m and degrees. Bends $u$ are in rad/m: 10 rad/m is a circle with a radius of 100 mm.

There are three frames:

| Frame | Used for |
|---|---|
| Robot frame | All computations. Its origin is the base of the robot |
| Local frame (forward, sideways, up) | Paths, head, printing. It starts where the beam starts. Forward is where the straight beam points |
| Frame of a node, $R_j$ | Bends and moments of the tip magnets. The beam runs along its $-x$ axis, $e = (-1, 0, 0)$ |

> **The local frame is left-handed.** Its three axes in the robot frame are $(-1,0,0)$, $(0,1,0)$, $(0,0,1)$, and their determinant is −1. Never take a cross product in it: the result would have the wrong sign. Distances and dot products are fine.

### Shapes of the arrays

| Name | Shape | |
|---|---|---|
| `u` | (24, 3) | Bends of the 24 segments: twist, and bending in two directions |
| `p`, `t` | (25, 3) | Places and directions of the 25 nodes |
| `R` | (25, 3, 3) | Their frames |
| `H` | (72, 72) | $d^2E/du^2$, with `u` as one long list |
| `theta` | (8,) | Inputs of the beam: place of the magnet (3), its moment (3), $L_i$, $L_o$ |
| `z` | (8,) | Inputs of the controller: six joints, $L_i$, $L_o$ |
| `beam.J` | (6, 8) | d(inner tip, outer tip)/dθ |
| `state.J` | (3, 8) | d(inner tip)/dz |

A Jacobian always has one row per output and one column per input. "Slopes" means derivatives, "off" the largest relative difference.

### Names in the code and in the equations

| Code | Equations | |
|---|---|---|
| `h`, `w` | $h_j$, $w_j = h_j u_j$ | Length of a segment, and by how much it turns |
| `pivot` | $\bar p_j$ | The point in the middle of segment $j$ about which it turns |
| `W`, `C` | $W_j$, $C_j$ | How the end of the beam turns, and how a point moves, when bend $j$ changes |
| `c`, `F`, `tau` | $c_a$, $F_a$, $\tau_a$ | Place, force and torque of a load |
| `T`, `Q`, `V` | $T_a$, $Q_a$, $V_a$ | How $F$ and $\tau$ change when the load moves or turns |
| `v` | $v_j$ | Moment that all loads send through segment $j$ |
| `S`, `du` | $P_u$, $du/d\theta$ | Tips against bends, bends against inputs |
| `k`, `ratio`, `a` | $k$, $\rho$, $a$ | Tip stiffness, stiffness ratio, alignment |
| `share` | $\lvert m_0\rvert$ | Share of the external magnet's strength that is needed to hold the beam at one tip |
| `rho` | $\rho$ of Eq. 5 | A place seen from a magnet. Not the stiffness ratio |

## Step 1: The numbers of the instrument and the scene

**You write** one file with every number that the model needs, so that no later step contains one of its own.

### The idea

**Tubes.** What counts for bending is $EI$, the moment that it takes to bend a tube to a curvature of 1 rad/m. For twisting it is $GJ$. For a tube with outer diameter $D$ and inner diameter $d$:

```math
I = \frac{\pi}{64}\left(D^4 - d^4\right), \qquad J = 2I, \qquad G = \frac{E}{2(1+\nu)}
```

The fourth power is why two soft silicone tubes behave so differently: the outer tube is only twice as thick, but 13 times stiffer. Where both are, they bend together, and their stiffnesses add up.

**Segments.** The beam is cut into 24 pieces: 14 where both tubes are, and 10 where only the inner one is. Feeding a catheter makes the pieces longer; it does not add pieces. So the lengths of the segments depend on the two catheter lengths in the simplest possible way:

```math
h_j = \frac{L_o}{14} \quad (j < 14), \qquad h_j = \frac{L_i - L_o}{10} \quad (j \ge 14) \qquad (1)
```

The matrix `DH_DL` holds these factors. It is used twice: here for the lengths, and in step 8 for their derivatives.

**Magnets.** The strength of a magnet is its remanence times its volume, $B_r V/\mu_0$, in A m². The two tip magnets are rings with opposite signs. That sign is the whole difference between them. The magnet of the robot is a cylinder of 50 × 50 mm. The project began with one of 30 × 30 mm, and step 13 shows why that is too weak. With `LIGHT=1` you get the smaller magnet back, and rings without weight. That is the second scene, which steps 15 to 18 need.

**Weight.** The rings are made of an alloy that is seven times as dense as blood. In blood, each one weighs

```math
G = (7500 - 1060)\,\tfrac{\text{kg}}{\text{m}^3}\cdot 9.81\,\tfrac{\text{m}}{\text{s}^2}\cdot V
```

which is 0.25 mN for the inner ring and 0.30 mN for the outer one. That sounds like nothing, but the external magnet acts on them with forces of the same size. The tubes are left out: silicone rubber has 1030 kg/m³, almost the density of blood. (They even float a little, which would lift the tip by about 5 % of what the rings lower it.)

> **In air the tubes do not float.** There the inner one weighs 14 µN and the outer one 48 µN for every millimetre, several times as much as the rings. A test on the bench needs the beam in water.

### The code

*step01_instrument.py, lines 1 to 23*

```python
"""Step 1. Every number of the instrument and the scene, in SI units (m, N, Pa, T, A m^2)."""
import os
from dataclasses import dataclass

import numpy as np

LIGHT = "LIGHT" in os.environ  # LIGHT=1: a second scene for step 18, with a smaller magnet and rings without weight

KAPPA = 1e-7  # mu_0 / (4 pi), T m / A
MU_0 = 4.0 * np.pi * KAPPA

# --- the two tubes, one inside the other -------------------------------------------------------
YOUNG, POISSON = 2.4e6, 0.48  # of PDMS: Pa, -


def tube(outside, inside):
    """Stiffness [twist, bending, bending] = [GJ, EI, EI] of a tube, N m^2."""
    I = np.pi / 64.0 * (outside**4 - inside**4)  # second moment of area, m^4; for twist a tube has J = 2 I
    G = YOUNG / (2.0 * (1.0 + POISSON))  # shear modulus
    return np.array([G * 2.0 * I, YOUNG * I, YOUNG * I])


K_INNER, K_OUTER = tube(1.8e-3, 1.2e-3), tube(3.5e-3, 2.5e-3)
```

Stiffnesses are in the order twist, bending, bending, because the beam runs along the $x$ axis of its own frames.

*step01_instrument.py, lines 25 to 32*

```python
# --- how the beam is cut into segments ---------------------------------------------------------
N_OVERLAP, N_EXPOSED = 14, 10  # where both tubes are, and where only the inner one is
N = N_OVERLAP + N_EXPOSED
BEND_AT = 0.5  # a segment runs straight, turns at this part of its length, and runs straight again
E = np.array([-1.0, 0.0, 0.0])  # towards the tip, in the frame of a segment
# Eq. 1: the lengths of the 24 segments are DH_DL @ [L_inner, L_outer]
DH_DL = np.vstack([np.tile([0.0, 1.0 / N_OVERLAP], (N_OVERLAP, 1)),
                   np.tile([1.0 / N_EXPOSED, -1.0 / N_EXPOSED], (N_EXPOSED, 1))])
```

`E` points along $-x$, so the beam runs backwards along the $x$ axis of its frames. That is how the frames of the earlier single-catheter code lie. All steps use `E`, so you never need to think about it again.

*step01_instrument.py, lines 34 to 71*

```python
# --- the magnets -------------------------------------------------------------------------------
REMANENCE = 1.45  # T
MAGNET_DENSITY, BLOOD_DENSITY, GRAVITY = 7500.0, 1060.0, 0.0 if LIGHT else 9.81  # kg/m^3, kg/m^3, m/s^2


def volume(outside, inside, length):
    """Of a ring or a cylinder, m^3."""
    return np.pi / 4.0 * (outside**2 - inside**2) * length


def magnet_moment(outside, inside, length):
    """Its strength as a magnet: B_r / mu_0 times its volume, A m^2."""
    return REMANENCE / MU_0 * volume(outside, inside, length)


@dataclass(frozen=True)
class TipMagnet:
    outside: float
    inside: float
    length: float
    node: int    # the node of the beam that it is glued to
    sign: float  # +1: magnetised towards the tip, -1: away from it

    @property
    def moment(self):
        """In the frame of its node."""
        return self.sign * magnet_moment(self.outside, self.inside, self.length) * E

    @property
    def weight(self):
        """In blood, N: less the weight of the blood whose place it takes."""
        return (MAGNET_DENSITY - BLOOD_DENSITY) * GRAVITY * volume(self.outside, self.inside, self.length)


INNER = TipMagnet(2.0e-3, 1.2e-3, 2.0e-3, node=N, sign=+1.0)
OUTER = TipMagnet(3.5e-3, 2.5e-3, 1.0e-3, node=N_OVERLAP, sign=-1.0)
SIZE = 30e-3 if LIGHT else 50e-3  # m, diameter and length of the external magnet that the robot holds
SOURCE = magnet_moment(SIZE, 0.0, SIZE)  # and its strength
```

`node` says where on the beam a magnet sits: the outer ring at node 14, where the outer tube ends, and the inner one at node 24, the last. `BEND_AT` is a matter of step 3.

*step01_instrument.py, lines 73 to 100*

```python
# --- the scene, in the frame of the robot's base --------------------------------------------------
P0 = np.array([0.670575, -0.719727, -0.039627])  # where the beam starts,
R0 = np.diag([1.0, -1.0, -1.0])  # and its frame there. R0 @ E is the direction in which it starts
AXES = np.array([[-1.0, 0.0, 0.0],  # forward, along the straight beam
                 [0.0, 1.0, 0.0],   # sideways
                 [0.0, 0.0, 1.0]])  # up


def to_world(p):
    """From (forward, sideways, up), measured from the start of the beam, to the robot's frame."""
    return P0 + np.asarray(p) @ AXES


def to_local(p):
    return (np.asarray(p) - P0) @ AXES.T


def off(value, truth):
    """The largest difference, as a part of the largest number. All checks print this."""
    return np.abs(np.asarray(value) - truth).max() / np.abs(truth).max()


if __name__ == "__main__":
    print("EI inner, outer (N mm^2):", 1e6 * K_INNER[1], 1e6 * K_OUTER[1])
    print("the overlap is", (K_INNER + K_OUTER)[1] / K_INNER[1], "times stiffer than the inner tube alone")
    print("moments of the tip magnets (mA m^2):", 1e3 * INNER.moment[0], 1e3 * OUTER.moment[0])
    print("their weights in blood (mN):", 1e3 * INNER.weight, 1e3 * OUTER.weight)
    print("moment of the external magnet (A m^2):", SOURCE)
```

`to_world` and `to_local` change between the robot frame and (forward, sideways, up). `off` is the measure that all checks print.

### Run it

```text
$ python3 step01_instrument.py
EI inner, outer (N mm^2): 0.9924291192690157 13.076879420567517
the overlap is 14.176638176638178 times stiffer than the inner tube alone
moments of the tip magnets (mA m^2): -4.64 5.437500000000002
their weights in blood (mN): 0.25404737807392025 0.2977117711803754
moment of the external magnet (A m^2): 113.28125000000001
```

The outer magnet is a little stronger than the inner one, and points the other way. The magnet of the robot is over 20,000 times stronger than either.

### Easy to get wrong

- Millimetres. A stiffness that is off by $10^{12}$ comes from a diameter in mm.
- The polar moment $J = 2I$ holds for round tubes only.

**In the project:** `instrument_spec_dual.py`. There, the environment variable `DUAL_CATHETER_SETUP` chooses what is simulated:

| `DUAL_CATHETER_SETUP=` | External magnet | Weight of the rings | Segments bend |
|---|---|---|---|
| `50mm` (if you say nothing) | 50 × 50 mm | yes | in the middle |
| `30mm` | 30 × 30 mm | yes | in the middle |
| `30mm_weightless` | 30 × 30 mm | no | in the middle |
| `first_round` | 30 × 30 mm | no | at the end |

The last one is the first round of studies of this project. Every setup has its own folder for results.

## Step 2: Rotations

**You write** the exponential map, which turns a small bend into a rotation, and its derivative.

### The idea

A segment that bends by the rotation vector $w$ (its direction is the axis, its length the angle) turns the beam by $\exp([w]_\times)$. $[w]_\times$ is the matrix that does the cross product: $[w]_\times b = w \times b$. With $t = |w|$:

```math
\exp([w]_\times) = I + a\,[w]_\times + b\,[w]_\times^2, \qquad a = \frac{\sin t}{t}, \quad b = \frac{1-\cos t}{t^2}
```

When $w$ changes a little, the rotation changes too, but not simply by $dw$: rotations about different axes do not add up. The left Jacobian $J_l$ gives the right answer:

```math
\exp([w + dw]_\times) = \exp([J_l\, dw]_\times)\,\exp([w]_\times), \qquad J_l = I + b\,[w]_\times + c\,[w]_\times^2, \quad c = \frac{t-\sin t}{t^3}
```

For a straight segment $t = 0$, and all three fractions are $0/0$. That is where every computation starts, so use the power series instead. They have no such problem:

```math
a = \sum_n \frac{(-1)^n t^{2n}}{(2n+1)!}, \quad b = \sum_n \frac{(-1)^n t^{2n}}{(2n+2)!}, \quad c = \sum_n \frac{(-1)^n t^{2n}}{(2n+3)!}
```

The Hessian in step 6 also needs $b'/t$ and $c'/t$. Differentiating the series term by term gives them for free.

### The code

*step02_rotations.py, lines 1 to 20*

```python
"""Step 2. Rotations: [a]x, the exponential map, and its left Jacobian."""
from math import factorial

import numpy as np


def skew(a):
    """[a]x, the matrix with [a]x b = a x b. Works on one vector or on a stack of them."""
    a = np.asarray(a, float)
    S = np.zeros(a.shape + (3,))
    S[..., 0, 1], S[..., 0, 2] = -a[..., 2], a[..., 1]
    S[..., 1, 0], S[..., 1, 2] = a[..., 2], -a[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -a[..., 1], a[..., 0]
    return S


def cross(a, b):
    """a x b, for vectors or stacks of them. (np.cross gives the same, but takes far longer for a single
    vector.)"""
    return (skew(a) @ np.asarray(b)[..., None])[..., 0]
```

These work on one vector or on a whole stack, which is what `...` in the index is for.

*step02_rotations.py, lines 23 to 28*

```python
# With t = |w|, five functions of the angle are needed. As power series in t^2 they are exact at t = 0 too:
#   a = sin(t)/t,  b = (1 - cos t)/t^2,  c = (t - sin t)/t^3,  db = b'(t)/t,  dc = c'(t)/t
n = np.arange(15)
one_over = lambda first: 1.0 / np.array([float(factorial(2 * i + first)) for i in n])  # 1 / (2n + first)!
SERIES = (-1.0) ** n * np.array([one_over(1), one_over(2), one_over(3),
                                 -2.0 * (n + 1) * one_over(4), -2.0 * (n + 1) * one_over(5)])
```

`SERIES` has one row for each of the five functions, and one column for each power of $t^2$. With 15 terms the error is below the rounding of the computer for turns of up to about 3 rad. A segment turns by a few tenths at most.

*step02_rotations.py, lines 31 to 48*

```python
def rotation(w):
    """For a stack of rotation vectors w (n, 3): exp([w]x), the left Jacobian, and the functions b, c, db,
    dc."""
    powers = np.sum(w * w, axis=1)[:, None] ** n
    a, b, c, db, dc = (SERIES @ powers.T)[:, :, None, None]
    S = skew(w)
    return np.eye(3) + a * S + b * S @ S, np.eye(3) + b * S + c * S @ S, (b, c, db, dc)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    w, step = rng.normal(size=(1, 3)), 1e-6
    turn, J, _ = rotation(w)
    print("exp([w]x) is a rotation:", np.abs(turn[0] @ turn[0].T - np.eye(3)).max())
    for e in np.eye(3):  # exp([w + dw]x) = exp([J dw]x) exp([w]x)
        moved = rotation(w + step * e)[0][0] @ turn[0].T
        measured = np.array([moved[2, 1], moved[0, 2], moved[1, 0]]) / step
        print("column of the left Jacobian, off by", np.abs(measured - J[0] @ e).max())
```

### Run it

```text
$ python3 step02_rotations.py
exp([w]x) is a rotation: 2.220446049250313e-16
column of the left Jacobian, off by 1.937481913932837e-07
column of the left Jacobian, off by 9.198322609149656e-08
column of the left Jacobian, off by 3.219061864290218e-08
```

The second check turns by $w + dw$, takes away the turn by $w$, and reads the small rotation that is left off the matrix.

### Easy to get wrong

- With a minus sign in front of `b * S` you have the *right* Jacobian. It belongs to $\exp([w]_\times)\exp([J_r dw]_\times)$. The check then says 0.6.
- `1.0 / np.array(factorials)` with Python's large integers makes an array of objects, which is slow and breaks later on. Hence the `float(...)`.
- `np.cross` gives the same as `cross`, but is much slower for single vectors, and the model calls it thousands of times.

**In the project:** `_rotation` in `dual_catheter_analytic.py`.

## Step 3: The shape of the beam, and how its points move

**You write** `Rod`: from 24 bends and two lengths to the places of all nodes, and the lever of every bend on every point.

### The idea

Walk along the beam. Each segment runs straight for half of its length $h_j$, turns by its bend $w_j = h_j u_j$, and runs straight again. With $\bar p_j$ for the point in the middle:

```math
\bar p_j = p_j + \tfrac{1}{2}h_j R_j e, \qquad R_{j+1} = R_j \exp\left([h_j u_j]_\times\right), \qquad p_{j+1} = \bar p_j + \tfrac{1}{2}h_j R_{j+1} e \qquad (2)
```

Now change one bend $u_j$ a little. Everything before $\bar p_j$ stays. Everything after it turns as one rigid body, about $\bar p_j$. So a point $x$ further along moves like the end of a lever:

![Changing bend $j$ turns all that follows about $\bar p_j$. The point $x$ moves at a right angle to its lever, and the longer the lever, the further it moves.](figures/rod.svg)

```math
\frac{\partial \phi}{\partial u_j} = W_j = h_j R_j J_l(h_j u_j), \qquad \frac{\partial x}{\partial u_j} = -[x - \bar p_j]_\times W_j \qquad (3)
```

The first formula is how the frames turn, the second how points move. Both are zero for bends beyond the point. The minus sign comes from $d\phi \times r = -r \times d\phi$.

Everything else in the model rests on these two formulas. The forces of step 6 are levers times loads, and so is most of the Hessian.

### The code

*step03_rod.py, lines 1 to 28*

```python
"""Step 3. The shape of the beam for given strains, and how every point of it moves when a strain changes."""
import numpy as np

from step01_instrument import BEND_AT, DH_DL, E, INNER, N, OUTER, P0, R0, off
from step02_rotations import rotation, skew


class Rod:
    """The centre line for strains u (24, 3), in rad/m, and lengths [L_inner, L_outer]."""

    def __init__(self, u, lengths, p0=P0, R_start=R0):
        self.u = np.asarray(u, float).reshape(N, 3)
        self.h = DH_DL @ lengths           # Eq. 1: length of each segment
        self.w = self.h[:, None] * self.u  # by how much each segment turns
        turn, left_jacobian, self.functions = rotation(self.w)
        self.R = np.empty((N + 1, 3, 3))  # frames of the 25 nodes
        self.R[0] = R_start
        for j in range(N):
            self.R[j + 1] = self.R[j] @ turn[j]  # Eq. 2
        self.t = self.R @ E  # direction of the beam at each node
        before = BEND_AT * self.h[:, None] * self.t[:-1]  # the straight part of each segment before its turn,
        after = (1.0 - BEND_AT) * self.h[:, None] * self.t[1:]  # and the one after it
        # Eq. 2: places of the nodes, and of the points where the segments turn
        self.p = np.vstack([p0, p0 + np.cumsum(before + after, axis=0)])
        self.pivot = self.p[:-1] + before
        # Eq. 3: how strain j turns all that comes after it
        self.W = self.h[:, None, None] * (self.R[:-1] @ left_jacobian)
        self.tips = np.array([self.p[m.node] + m.length * self.t[m.node] for m in (INNER, OUTER)])
```

`cumsum` does the walk of Eq. 2 for the places. The frames need a loop, because each one depends on the last. `pivot` holds the points $\bar p_j$, and `W` has one 3 × 3 matrix for each segment. A tip lies one magnet length ahead of its node, so that the front of the magnet counts as the tip.

*step03_rod.py, lines 30 to 35*

```python
    def lever(self, x, node):
        """dx/du (3, 72) for a point x that is fixed to `node` (Eq. 3). Segments behind the node do not
        move it."""
        C = np.zeros((3, N, 3))
        C[:, :node] = (-skew(x - self.pivot[:node]) @ self.W[:node]).transpose(1, 0, 2)
        return C.reshape(3, 3 * N)
```

`self.pivot[:node]` are the points $\bar p_j$ of all segments before the node, `self.W[:node]` their $W_j$. The result has 72 columns: three bends for each of 24 segments.

*step03_rod.py, lines 38 to 49*

```python
if __name__ == "__main__":
    lengths = np.array([0.100, 0.075])
    u = np.zeros((N, 3))
    u[:, 2] = np.pi / 2 / lengths[0]  # the same bending everywhere: a quarter of a circle
    end = Rod(u, lengths).p[-1] - P0
    print("quarter circle: end at", 1e3 * end, "mm; a true circle ends at", 1e3 * lengths[0] / (np.pi / 2))
    rng = np.random.default_rng(0)
    u, du = rng.normal(0, 10, (N, 3)), rng.normal(size=(N, 3))
    rod, plus, minus = Rod(u, lengths), Rod(u + 1e-6 * du, lengths), Rod(u - 1e-6 * du, lengths)
    for name, i, node in (("inner", 0, INNER.node), ("outer", 1, OUTER.node)):
        measured = (plus.tips[i] - minus.tips[i]) / 2e-6
        print(f"{name} tip: d(tip)/du off by", off(rod.lever(rod.tips[i], node) @ du.reshape(-1), measured))
```

The second check changes all 72 bends at once, in a random direction `du`. If one column of the lever were wrong, the comparison would show it.

### Run it

```text
$ python3 step03_rod.py
quarter circle: end at [-63.6266431   63.63565294   0.        ] mm; a true circle ends at 63.66197723675813
inner tip: d(tip)/du off by 2.0432974742520378e-08
outer tip: d(tip)/du off by 4.0808580069518095e-08
```

**The first line is worth a thought.** A quarter of a circle should end at 63.66 mm in both directions, and this one is 0.04 mm off, with only 24 straight pieces. That is because the errors of the two halves of each segment cancel. Set `BEND_AT = 1.0` in step 1, and each segment runs straight and turns at its *end*. That rule looks just as good, and all checks pass with it, but the quarter circle is 2.6 mm off. The first round of the project used it. It was wrong about the stiffness of the hold as well, and most where the beam is soft: by a third in the worst case of the table at the end of this guide.

### Easy to get wrong

- Using $p_j$ or $p_{j+1}$ instead of $\bar p_j$ in the lever. The check then says 0.04 and 0.05.
- Using `rotation(self.u)` instead of `rotation(self.w)`: the bend is per metre, the turn is not.

**In the project:** the first part of `Configuration` in `dual_catheter_analytic.py`; the levers are in `lever` and `tip_strain_jacobian`.

## Step 4: The field of a magnet

**You write** the field of a dipole and its first two derivatives.

### The idea

From more than about two diameters away, a magnet looks like a point with a direction, a dipole of moment $m$. At a place $\rho$ seen from it, with $r = |\rho|$, $n = \rho/r$ and $\kappa = \mu_0/4\pi$:

```math
B = \frac{\kappa}{r^3}\left(3(m\cdot n)\,n - m\right), \qquad
G = \frac{\partial B}{\partial \rho} = \frac{3\kappa}{r^4}\left((m\cdot n)I + m n^T + n m^T - 5(m\cdot n)\,nn^T\right)
```

A second magnet with moment $M$ in this field feels the torque $M \times B$, which turns it into the field, and the force $F = GM$, which pulls it to where it fits the field better. For the Hessian we also need how that force changes from place to place:

```math
T = \frac{\partial F}{\partial \rho} = \frac{3\kappa}{r^5}\Big(M m^T + m M^T + (m\cdot M)I - 5\big(q n^T + n q^T + (m\cdot M)nn^T + (m\cdot n)(M\cdot n)I\big) + 35(m\cdot n)(M\cdot n)nn^T\Big)
```

with $q = (m\cdot n)M + (M\cdot n)m$. These three are Eq. 5. Note the powers: twice as far away, the field is 8 times weaker, the force 16 times, and its slope 32 times.

For the magnet of this project (50 mm wide and long) the dipole is at most 3 % off at 100 mm, and 1.2 % at 150 mm. (For one of 30 mm it is 1 % and 0.5 %.)

### The code

*step04_dipole.py, lines 1 to 26*

```python
"""Step 4. The field of a magnet, and its first and second derivatives (Eq. 5)."""
import numpy as np

from step01_instrument import KAPPA, SOURCE, off


def dipole(rho, m):
    """Field B (T) at the place rho, seen from a magnet of moment m, and G = dB/drho (T/m)."""
    r = np.linalg.norm(rho)
    n = rho / r
    mn = m @ n
    B = KAPPA / r**3 * (3.0 * mn * n - m)
    G = 3.0 * KAPPA / r**4 * (mn * np.eye(3) + np.outer(m, n) + np.outer(n, m) - 5.0 * mn * np.outer(n, n))
    return B, G


def curvature(rho, m, M):
    """T = dF/drho for the force F = G M on a second magnet of moment M (N/m)."""
    r = np.linalg.norm(rho)
    n = rho / r
    a, b, c = m @ n, M @ n, m @ M
    q = a * M + b * m
    nn, I = np.outer(n, n), np.eye(3)
    return 3.0 * KAPPA / r**5 * (np.outer(M, m) + np.outer(m, M) + c * I
                                 - 5.0 * (np.outer(q, n) + np.outer(n, q) + c * nn + a * b * I)
                                 + 35.0 * a * b * nn)
```

*step04_dipole.py, lines 29 to 39*

```python
if __name__ == "__main__":
    B, _ = dipole(np.array([0.1, 0.0, 0.0]), np.array([SOURCE, 0.0, 0.0]))
    print("field 100 mm in front of the external magnet:", 1e3 * B[0], "mT")
    rng = np.random.default_rng(0)
    rho, m, M, d = 0.1 * rng.normal(size=3), SOURCE * rng.normal(size=3), 0.005 * rng.normal(size=3), 1e-6
    B, G = dipole(rho, m)
    field, force = lambda x: dipole(x, m)[0], lambda x: dipole(x, m)[1] @ M
    differences = lambda f: np.column_stack([(f(rho + d * e) - f(rho - d * e)) / (2 * d) for e in np.eye(3)])
    print("G off by", off(G, differences(field)), " T off by", off(curvature(rho, m, M), differences(force)))
    print("div B = 0, so the trace of G is", np.trace(G) / np.abs(G).max())
    print("curl B = 0, so G is symmetric, but for", off(G, G.T))
```

### Run it

```text
$ python3 step04_dipole.py
field 100 mm in front of the external magnet: 22.65625 mT
G off by 6.875351014453291e-10  T off by 1.171900654418989e-09
div B = 0, so the trace of G is -3.7702271375120387e-16
curl B = 0, so G is symmetric, but for 0.0
```

The last two lines are physics rather than programming. A magnetic field has no sources, so the trace of $G$ is zero. Without electric currents it has no curl, so $G$ is symmetric. That is also why the force on a dipole can be written as $GM$. If your $G$ passes these two tests but not the first one, look at the factor in front.

### Easy to get wrong

- The direction of $\rho$: from the source to the place where you want the field. For $B$ the sign does not matter, for $G$ it does.

**In the project:** `dipole_field` and `field_curvature` in `dual_catheter_analytic.py`.

## Step 5: The loads on the beam

**You write** one description that fits all loads on the beam, and three of the four kinds: a tip magnet in the external field, its weight, and the push between the two tip magnets.

### The idea

**One interface.** A load sits at a place $c$ on a body that is fixed to one node. It has a force $F$ and a torque $\tau$. When the place moves by $dc$ and the body turns by $d\phi$, both change, and for every load in this project they do so in the same form:

```math
dF = T\,dc - Q\,d\phi, \qquad d\tau = -Q^T dc + V^T d\phi
```

So a load is completely described by $F$, $\tau$, $T$, $Q$ and $V$. Steps 6 to 8 use nothing else, and never ask what kind of load it is. That is why vessel walls can be added in step 19 without touching the model.

**A tip magnet in the external field.** With $F = GM$ and $\tau = M \times B$, moving and turning give

```math
T = \text{Eq. 5}, \qquad Q = G[M]_\times, \qquad V = [M]_\times[B]_\times
```

To see the second one: a turn changes the moment by $dM = d\phi \times M = -[M]_\times d\phi$, so the force changes by $G\,dM = -G[M]_\times d\phi$.

**The weight of a tip magnet** is the simplest load of all: a constant force at its centre, whatever the beam does. So $\tau$, $T$, $Q$ and $V$ are zero. Simple does not mean unimportant:

![Left: without the external magnet, the two rings pull the tip down by 15 mm. Right: the most that the external magnet can pull at the inner ring, against its weight. With the 30 mm magnet the two are equal at 128 mm, and the magnet works at 100 to 150 mm.](figures/weight.svg)

**The two tip magnets.** They sit only millimetres apart, so they are not dipoles for each other. But a uniformly magnetised ring has exactly the field of magnetic charge on its two end faces, positive where the magnetisation comes out and negative where it goes in. Charges are easy: each one pushes each other one along the line between them.

```math
E = \kappa\sum_{a,b}\frac{q_a s_b}{|d_{ab}|}, \qquad
F_a = \kappa q_a\sum_b \frac{s_b\, d_{ab}}{|d_{ab}|^3}, \qquad
T_a = \kappa q_a\sum_b s_b\left(\frac{I}{|d_{ab}|^3} - \frac{3\, d_{ab}d_{ab}^T}{|d_{ab}|^5}\right) \qquad (8)
```

Each charge $a$ of the inner magnet sits at $\rho_a$ from its centre. Adding up what happens when the magnet moves and turns gives

```math
Q = \sum_a T_a[\rho_a]_\times, \qquad V = \sum_a [\rho_a]_\times\left([F_a]_\times - T_a[\rho_a]_\times\right)
```

![The push between the two tip magnets. As dipoles they would push far too hard at close range. The real push turns round at 1.4 mm, because the inner magnet (2.0 mm wide) is pulled into the bore of the ring (2.5 mm).](figures/tip_magnets.svg)

### The code

*step05_loads.py, lines 1 to 32*

```python
"""Step 5. The loads on the beam, all described by the same quantities.

When the place of a load moves by dc and its body turns by dphi, the force and the moment change by
    dF = T dc - Q dphi,        dtau = -Q' dc + V' dphi.
"""
from dataclasses import dataclass, field

import numpy as np

from step01_instrument import INNER, KAPPA, OUTER
from step02_rotations import cross, skew
from step04_dipole import curvature, dipole

none = lambda *shape: field(default_factory=lambda: np.zeros(shape))


@dataclass
class Load:
    kind: str  # "field": a tip magnet in the external field, "weight", "pair": the push between them, "wall"
    node: int  # it is fixed to this node of the beam,
    ahead: float  # this far ahead of it (m)
    c: np.ndarray  # its place
    F: np.ndarray
    tau: np.ndarray = none(3)
    T: np.ndarray = none(3, 3)
    Q: np.ndarray = none(3, 3)
    V: np.ndarray = none(3, 3)
    energy: float = 0.0
    first: int = 0  # it bends the segments from `first` to its node
    part: float = 0.0  # for a wall: `ahead` is this part of the next segment, and grows with it
    M: np.ndarray = None  # for a magnet in the external field: its moment,
    rho: np.ndarray = None  # and its place, seen from the external magnet
```

`none(3, 3)` gives every new load its own array of zeros. A plain `np.zeros(...)` as a default would be shared by all loads, and dataclasses refuse it.

`first` says which segments a load bends. For most loads that is all segments before its node, but the outer magnet is pushed back exactly as hard as it pushes. On the segments before both magnets the two cancel, so this load only acts between node 14 and node 24.

*step05_loads.py, lines 35 to 50*

```python
def magnet_in_field(magnet, rod, source_place, source_moment) -> Load:
    """A tip magnet in the field of the external magnet (Eq. 5)."""
    ahead = 0.5 * magnet.length
    c, M = rod.p[magnet.node] + ahead * rod.t[magnet.node], rod.R[magnet.node] @ magnet.moment
    rho = c - source_place
    B, G = dipole(rho, source_moment)
    return Load("field", magnet.node, ahead, c, F=G @ M, tau=cross(M, B),
                T=curvature(rho, source_moment, M), Q=G @ skew(M),
                V=skew(M) @ skew(B), energy=-float(M @ B), M=M, rho=rho)


def weight_of(magnet, rod) -> Load:
    """The same force wherever the magnet is and however it is turned: so T, Q and V are zero."""
    ahead, F = 0.5 * magnet.length, np.array([0.0, 0.0, -magnet.weight])
    c = rod.p[magnet.node] + ahead * rod.t[magnet.node]
    return Load("weight", magnet.node, ahead, c, F=F, energy=-float(F @ c))
```

A magnet acts at its centre, half its length ahead of its node, and so does its weight. The energy of a weight is minus force times place: it grows when the magnet is lifted.

*step05_loads.py, lines 53 to 65*

```python
def end_charges(magnet, circles, points):
    """A uniformly magnetised ring has the field of magnetic charge on its two end faces: + where the
    magnetisation comes out, - where it goes in. Here the charge sits on a few circles, at Gauss points in
    r^2. Returns places from the centre of the magnet (n, 3), and charges (A m)."""
    x, w = np.polynomial.legendre.leggauss(circles)
    out, bore = (0.5 * magnet.outside) ** 2, (0.5 * magnet.inside) ** 2
    r = np.repeat(np.sqrt(0.5 * (out + bore) + 0.5 * (out - bore) * x), points)
    angle = np.tile(2.0 * np.pi * np.arange(points) / points, circles)
    axis = magnet.moment / np.linalg.norm(magnet.moment)
    charge = np.repeat(0.5 * w, points) / points * np.linalg.norm(magnet.moment) / magnet.length
    face = np.column_stack([0.0 * r, r * np.cos(angle), r * np.sin(angle)])
    half = 0.5 * magnet.length * axis
    return np.concatenate([face + half, face - half]), np.concatenate([charge, -charge])
```

The charge is spread evenly over a ring-shaped face. An integral over the radius, $\int f\,r\,dr$, is $\frac{1}{2}\int f\,d(r^2)$, so Gauss points in $r^2$ need very few circles: one or two are enough.

*step05_loads.py, lines 68 to 89*

```python
CLOSE = 4e-3  # with the two tips closer together than this, more charges are needed
FAR_CHARGES = end_charges(INNER, 1, 6), end_charges(OUTER, 2, 8)
CLOSE_CHARGES = end_charges(INNER, 2, 6), end_charges(OUTER, 2, 10)


def push_between_magnets(rod, charges) -> Load:
    """What the outer tip magnet does to the inner one (Eq. 8): every charge of one pushes every charge of
    the other."""
    (rho, q), (sigma, s) = charges
    c, c_outer = (rod.p[m.node] + 0.5 * m.length * rod.t[m.node] for m in (INNER, OUTER))
    rho, sigma = rho @ rod.R[INNER.node].T, sigma @ rod.R[OUTER.node].T  # turned with the magnets
    d = (c + rho)[:, None] - (c_outer + sigma)  # from each charge of the outer to each of the inner one
    r2 = np.sum(d * d, axis=2)
    energy = KAPPA * q[:, None] * s / np.sqrt(r2)
    push = energy / r2
    # The force on each charge of the inner magnet, and how it changes when that charge moves
    F = np.einsum("ab,abi->ai", push, d)
    T = np.sum(push, axis=1)[:, None, None] * np.eye(3) - 3.0 * np.einsum("ab,abi,abj->aij", push / r2, d, d)
    S = skew(rho)
    return Load("pair", INNER.node, 0.5 * INNER.length, c, F=F.sum(axis=0), tau=cross(rho, F).sum(axis=0),
                T=T.sum(axis=0), Q=(T @ S).sum(axis=0),
                V=(S @ skew(F) - S @ T @ S).sum(axis=0), energy=float(energy.sum()), first=OUTER.node)
```

`d` holds the lines between all pairs of charges, and `einsum` adds up Eq. 8. `T` has one 3 × 3 matrix for every charge of the inner magnet, until the last line adds them up.

*step05_loads.py, lines 92 to 108*

```python
if __name__ == "__main__":
    from step01_instrument import N, SOURCE, off, to_world
    from step03_rod import Rod
    print("push on the inner magnet, straight beam (positive: away from the outer one)")
    for gap in (10.0, 6.0, 4.1, 3.0, 2.0, 1.2, 0.9):
        rod = Rod(np.zeros((N, 3)), [0.100, 0.100 - 1e-3 * gap])
        load = push_between_magnets(rod, CLOSE_CHARGES if 1e-3 * gap < CLOSE else FAR_CHARGES)
        print(f"   tips {gap:4.1f} mm apart: {1e3 * load.F @ rod.t[-1]:8.1f} mN")
    # Do T, Q and V say how F and tau change? Bend the beam a little, and compare.
    rng, r, m = np.random.default_rng(0), to_world([0.12, 0.08, 0.03]), SOURCE * np.array([0.6, 0.0, 0.8])
    u, du = rng.normal(0, 5, (N, 3)), 1e-6 * rng.normal(size=(N, 3))
    rods = [Rod(u + f * du, [0.100, 0.075]) for f in (0.0, 1.0, -1.0)]
    here, plus, minus = (magnet_in_field(INNER, rod, r, m) for rod in rods)
    turned = rods[1].R[-1] @ rods[2].R[-1].T / 2.0
    dc, dphi = (plus.c - minus.c) / 2.0, np.array([turned[2, 1], turned[0, 2], turned[1, 0]])
    print("dF  off by", off(here.T @ dc - here.Q @ dphi, (plus.F - minus.F) / 2))
    print("dtau off by", off(-here.Q.T @ dc + here.V.T @ dphi, (plus.tau - minus.tau) / 2))
```

### Run it

```text
$ python3 step05_loads.py
push on the inner magnet, straight beam (positive: away from the outer one)
   tips 10.0 mm apart:      1.1 mN
   tips  6.0 mm apart:      6.5 mN
   tips  4.1 mm apart:     20.1 mN
   tips  3.0 mm apart:     41.7 mN
   tips  2.0 mm apart:     69.7 mN
   tips  1.2 mm apart:   -117.2 mN
   tips  0.9 mm apart:   -428.4 mN
dF  off by 1.0519721726969223e-08
dtau off by 4.5223120874598555e-08
```

The last two lines test $T$, $Q$ and $V$. The check bends the beam a little, so that the magnet moves and turns at the same time, and compares the change of $F$ and $\tau$ with the interface formula.

### Easy to get wrong

- The sign of $Q$. The check then says 0.5 for $dF$ and 3 for $d\tau$. In step 6 the same mistake shows up as a Hessian that is 7 % off, with a gradient that is perfect.
- $V$ transposed: `dtau off by 1.2`, and the Hessian is no longer symmetric.
- An even number of points on each circle keeps the charges mirror-symmetric. With an odd number, a magnet in the plane of the beam would push it slightly out of that plane.

**In the project:** `Load`, `Pair`, `weight_loads` and `end_faces` in `dual_catheter_analytic.py`. How many circles are enough was tested in `check_tip_magnets.py`: the tip is right to 0.001 mm down to 3 mm between the tips.

## Step 6: Energy, gradient and Hessian

**You write** the heart of the model: the energy of a bent beam, its slope, and its curvature.

### The idea

**The energy** is that of the bent tubes, plus that of every load:

```math
E = \frac{1}{2}\sum_j h_j u_j^T K_j u_j \;-\; M_i\cdot B(c_i) \;-\; M_o\cdot B(c_o) \;+\; E_{io} \;-\; G_i\cdot c_i \;-\; G_o\cdot c_o \qquad (4)
```

The last two terms are the weights $G_i$ and $G_o$ of the two rings, as vectors that point down.

The beam rests where the energy cannot fall any further. There its slope is zero, and its curvature is positive in every direction.

**The gradient** compares two moments at every segment: the one with which the tube resists its bend, and the one that the loads send through it.

```math
g_j = \frac{\partial E}{\partial u_j} = h_j K_j u_j - W_j^T v_j, \qquad v_j = \sum_a \left(\tau_a + (c_a - \bar p_j) \times F_a\right) \qquad (6)
```

$v_j$ is what you would compute by hand: each torque, plus each force times its lever, for all loads further along the beam. Where the two moments are equal at every segment, the beam is in balance.

**The Hessian** says how these moments change with the bends. For two segments $k \ge j$, where $j$ is nearer to the start:

```math
\begin{aligned}
H_{kj} = \sum_a \Big( &C_k^T Q_a W_j + W_k^T Q_a^T C_j - C_k^T T_a C_j - W_k^T V_a W_j - C_k^T [F_a]_\times W_j \Big) \\
&+ \delta_{kj}\left(h_j K_j + W_j^T [v_j]_\times W_j - D_j\right)
\end{aligned} \qquad (7)
```

with $C_j = \partial c_a/\partial u_j$ from Eq. 3. Each term has a meaning:

| Term | It says |
|---|---|
| $h_j K_j$ | The tube resists being bent further |
| $W^T V W$ | The torque changes when the magnet turns. Along the field this makes the beam firmer, against the field softer |
| $C^T T C$ | The force changes when the magnet moves |
| $C^T Q W$ and its mirror image | The force changes when the magnet turns, and the torque when it moves |
| $C^T[F]_\times W$, $W^T[v]_\times W$, $D_j$ | The levers themselves turn with the beam |

$D_j$ is how $W_j^T v_j$ changes with $u_j$ itself. With $w = h_j u_j$ and $y = R_j^T v_j$:

```math
D_j = h_j^2\left( b[y]_\times - \frac{b'}{t}(w\times y)w^T + \frac{c'}{t}\left((w\cdot y)w - t^2 y\right)w^T + c\left((w\cdot y)I + w y^T - 2 y w^T\right)\right)
```

This is why step 2 returns `b, c, db, dc`. The study guide derives all of it.

### The code

*step06_beam.py, lines 1 to 14*

```python
"""Step 6. The energy of the beam, its slope (the forces that are not balanced), and its curvature (the
stiffness)."""
from dataclasses import dataclass, field

import numpy as np

from step01_instrument import (AXES, INNER, K_INNER, K_OUTER, N, N_EXPOSED, N_OVERLAP, OUTER, P0, R0, SOURCE,
                               off, to_world)
from step02_rotations import cross, skew
from step03_rod import Rod
from step05_loads import CLOSE, CLOSE_CHARGES, FAR_CHARGES, magnet_in_field, push_between_magnets, weight_of

LOWER = np.kron(np.tril(np.ones((N, N))), np.ones((3, 3)))               # segments k >= j,
STRICTLY_LOWER = np.kron(np.tril(np.ones((N, N)), -1), np.ones((3, 3)))  # and k > j
```

`Model` holds everything that one can be wrong about. In step 20 the controller learns some of these numbers from the measured tip. `weight=False` gives the beam of the first round of the project, whose rings weighed nothing.

*step06_beam.py, lines 17 to 34*

```python
@dataclass(frozen=True)
class Model:
    """What one may be wrong about. Step 20 changes it to fit a real beam."""
    stiffness: tuple = (1.0, 1.0)  # of the inner and the outer tube, as a factor
    p0: np.ndarray = field(default_factory=lambda: P0)
    R0: np.ndarray = field(default_factory=lambda: R0)
    push: bool = True     # whether the two tip magnets push each other,
    weight: bool = True   # and whether they have a weight
    walls: object = None  # a vessel (step 19)

    @property
    def K(self):
        """Stiffness of each segment (24, 3)."""
        inner, outer = self.stiffness[0] * K_INNER, self.stiffness[1] * K_OUTER
        return np.vstack([np.tile(inner + outer, (N_OVERLAP, 1)), np.tile(inner, (N_EXPOSED, 1))])


NOMINAL = Model()
```

*step06_beam.py, lines 37 to 55*

```python
class Beam(Rod):
    """The beam at strains u, for theta = [place of the external magnet (3), its moment (3), L_inner,
    L_outer]."""

    def __init__(self, u, theta, model=NOMINAL):
        super().__init__(u, theta[6:], model.p0, model.R0)
        self.theta, self.model, self.K = np.asarray(theta, float), model, model.K
        self.loads = [magnet_in_field(magnet, self, theta[:3], theta[3:6]) for magnet in (INNER, OUTER)]
        if model.push:
            charges = CLOSE_CHARGES if theta[6] - theta[7] < CLOSE else FAR_CHARGES
            self.loads.append(push_between_magnets(self, charges))
        if model.weight:
            self.loads += [weight_of(magnet, self) for magnet in (INNER, OUTER)]
        if model.walls is not None:
            self.loads += model.walls.push(self)

    def energy(self) -> float:  # Eq. 4
        bending = 0.5 * np.sum(self.h[:, None] * self.K * self.u**2)
        return float(bending + sum(load.energy for load in self.loads))
```

A `Beam` is a `Rod` with loads. Making one computes the shape and all loads, for bends that need not be in balance.

*step06_beam.py, lines 57 to 68*

```python
    def moments(self):
        """v_j: the moment that all loads together send through each segment (24, 3)."""
        v = np.zeros((N, 3))
        for load in self.loads:
            s = slice(load.first, load.node)
            v[s] += load.tau + cross(load.c - self.pivot[s], load.F)
        return v

    def gradient(self):
        """dE/du (72,): zero where the beam is in balance (Eq. 6)."""
        elastic = self.h[:, None] * self.K * self.u
        return (elastic - np.einsum("jba,jb->ja", self.W, self.moments())).reshape(-1)
```

Now the Hessian. The formula holds for $k \ge j$ only, so the code computes it for all pairs, keeps the lower half, and mirrors it. `LOWER` and `STRICTLY_LOWER` are masks made of 3 × 3 blocks.

*step06_beam.py, lines 70 to 87*

```python
    def hessian(self, firm=True):
        """d2E/du2 (72, 72), Eq. 7. With `firm` False, walls push with their present force but add no
        stiffness (step 19)."""
        H, W_all = np.zeros((3 * N, 3 * N)), self.W.transpose(1, 0, 2).reshape(3, 3 * N)
        for load in self.loads:
            s = slice(3 * load.first, 3 * load.node)
            C, W = self.lever(load.c, load.node)[:, s], W_all[:, s]
            CQW = C.T @ load.Q @ W
            H[s, s] += CQW + CQW.T - W.T @ load.V @ W - C.T @ skew(load.F) @ W
            if firm or load.kind != "wall":
                H[s, s] -= C.T @ load.T @ C
        H = LOWER * H + (STRICTLY_LOWER * H).T  # the formula holds for k >= j; H is symmetric
        v = self.moments()
        blocks = self.W.transpose(0, 2, 1) @ skew(v) @ self.W - self._turning_of_W(v)
        blocks[:, range(3), range(3)] += self.h[:, None] * self.K
        for j in range(N):
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += blocks[j]
        return H
```

`firm=False` is for step 19: a wall pushes, but how firm it is must not count as firmness of the beam. For now, leave it at `True`.

*step06_beam.py, lines 89 to 97*

```python
    def _turning_of_W(self, v):
        """D_j = d(W_j' v_j)/du_j with the frame R_j and v_j held (Eq. 7)."""
        b, c, db, dc = self.functions
        w, y = self.w, np.einsum("jba,jb->ja", self.R[:-1], v)
        wy, w2 = np.sum(w * y, axis=1, keepdims=True), np.sum(w * w, axis=1, keepdims=True)
        outer = lambda p, q: p[:, :, None] * q[:, None, :]
        D = (b * skew(y) - db * outer(cross(w, y), w) + dc * outer(w * wy - y * w2, w)
             + c * (wy[:, :, None] * np.eye(3) + outer(w, y) - 2.0 * outer(y, w)))
        return self.h[:, None, None] ** 2 * D
```

*step06_beam.py, lines 100 to 118*

```python
def example_theta(degrees=180.0):
    """The external magnet 140 mm beside the tip, at the same height, with its dipole this far turned from
    the forward direction."""
    turn = np.radians(degrees)
    dipole = np.array([np.cos(turn), np.sin(turn), 0.0]) @ AXES
    return np.r_[to_world([0.100, 0.140, 0.0]), SOURCE * dipole, 0.100, 0.075]


if __name__ == "__main__":
    rng, theta = np.random.default_rng(0), example_theta()
    for gap in (0.025, 0.002):
        theta[7] = theta[6] - gap
        u, du, step = rng.normal(0, 5, 3 * N), rng.normal(size=3 * N), 1e-5
        beam, plus, minus = Beam(u, theta), Beam(u + step * du, theta), Beam(u - step * du, theta)
        H = beam.hessian()
        print(f"tips {1e3 * gap:.0f} mm apart:")
        print("   gradient off by", off(beam.gradient() @ du, (plus.energy() - minus.energy()) / (2 * step)))
        print("   Hessian off by", off(H @ du, (plus.gradient() - minus.gradient()) / (2 * step)))
        print("   Hessian not symmetric by", off(H, H.T))
```

`example_theta` is the example that the next steps share: the magnet stands 100 mm beside the tip, and its dipole can be turned.

### Run it

```text
$ python3 step06_beam.py
tips 25 mm apart:
   gradient off by 4.976067312050083e-10
   Hessian off by 1.34296913843206e-10
   Hessian not symmetric by 6.8248788128606676e-18
tips 2 mm apart:
   gradient off by 1.04009399031573e-07
   Hessian off by 4.0869729374749195e-10
   Hessian not symmetric by 8.378704914430506e-18
```

The check uses random bends, twist included, once with the tips 25 mm apart and once with 2 mm, where the push between the tip magnets is strong.

### If the Hessian is wrong

It is the hardest formula of the project. These are the numbers that typical mistakes give, for the first case (25 mm):

| What is wrong | Gradient off | Hessian off | Not symmetric by |
|---|---|---|---|
| Nothing | 5e-10 | 1e-10 | 7e-18 |
| $D_j$ left out | 5e-10 | 0.009 | 0.02 |
| $W^T[v]_\times W$ left out | 5e-10 | 0.02 | 0.04 |
| $C^T[F]_\times W$ left out | 5e-10 | 0.02 | 0.02 |
| Sign of $Q$ (step 5) | 5e-10 | 0.06 | 7e-18 |
| $V$ transposed (step 5) | 5e-10 | 0.02 | 0.007 |
| Mirrored with the diagonal counted twice | 5e-10 | 0.04 | 0.02 |
| The push of the tip magnets on all segments | 0.002 | 0.01 | 5e-18 |
| Lever from $p_{j+1}$ instead of $\bar p_j$ in $v_j$ | 0.008 | 0.005 | 6e-4 |

A Hessian that is not symmetric lacks one of the terms for levers that turn. One that is symmetric but wrong has a mistake in $T$, $Q$ or $V$. A gradient that is off means that a force or a lever is wrong, and then the Hessian is wrong too.

**In the project:** `Configuration.energy`, `gradient`, `hessian` and `_rotation_curvature` in `dual_catheter_analytic.py`.

## Step 7: The shape that the beam takes

**You write** the solver: from any shape downhill to one in balance.

### The idea

Newton's method pretends that the energy is a parabola, and steps to its lowest point: $H\,s = -g$. Close to the solution every step doubles the number of correct digits. Far from it, two things can go wrong, and both happen here all the time.

**The energy may curve down.** Between two stable shapes there is a ridge. Newton's method would climb onto it, because the slope is zero there too. The remedy is to look at the directions one by one. In the eigenvectors $e_i$ of $H$, with eigenvalues $\lambda_i$, take

```math
s = -\sum_i \frac{g \cdot e_i}{|\lambda_i|}\, e_i
```

Where the energy curves up, this is Newton's step. Where it curves down, the absolute value turns the step round, so that it always goes downhill.

**The step may be too long.** So halve it until the energy has really fallen.

**Units.** Twist and bending, long and short segments have different stiffnesses. The code measures each bend in units in which a beam without magnets has $H = I$. This makes the steps equally good in all directions. And it gives a very useful number for nothing: the smallest eigenvalue of $H$ in these units is the stiffness ratio $\rho$.

### The code

*step07_solve.py, lines 1 to 44*

```python
"""Step 7. The shape that the beam takes: downhill in the energy with Newton steps, until nothing is out of
balance."""
import os

import numpy as np

from step01_instrument import N
from step06_beam import NOMINAL, Beam, example_theta

ROUNDING = 1e-16  # J: smaller changes of the energy mean nothing


def solve(theta, u=None, model=NOMINAL, tol=1e-7, max_step=10.0, max_iter=200):
    """The stable shape that the beam slides into from strains u (straight, if none are given); None if it
    finds none.

    The shape comes with `ratios`: its two smallest stiffnesses, relative to a beam without magnets. At 0
    the beam snaps."""
    beam = Beam(np.zeros(3 * N) if u is None else u, theta, model)
    # in these units a beam without magnets has H = I
    scale = 1.0 / np.sqrt(beam.h[:, None] * beam.K).reshape(-1)
    for iteration in range(1, max_iter + 1):
        energy, g = beam.energy(), beam.gradient()
        values, modes = np.linalg.eigh(scale[:, None] * beam.hessian() * scale)
        # downhill, also where the energy curves down
        step = -scale * (modes @ ((modes.T @ (scale * g)) / np.maximum(np.abs(values), 1e-6)))
        size = np.abs(step).max()
        if size < tol:  # rad/m: the shape does not change any more
            if values[0] <= 0.0:
                return None  # balanced on a ridge
            beam = Beam(beam.u.reshape(-1) + step, theta, model)
            if model.walls is not None:  # the ratios are those of tube and magnets alone (step 19)
                values, modes = np.linalg.eigh(scale[:, None] * beam.hessian(firm=False) * scale)
            beam.ratios, beam.modes, beam.iterations = values[:2], scale[:, None] * modes[:, :2], iteration
            return beam
        step *= min(1.0, max_step / size)
        fraction = 1.0
        while True:  # shorter, until the energy really falls
            trial = Beam(beam.u.reshape(-1) + fraction * step, theta, model)
            if trial.energy() <= energy + 1e-4 * fraction * (g @ step) + ROUNDING or fraction < 1e-8:
                break
            fraction *= 0.5
        beam = trial
    return None
```

The solver returns `None` if the shape is balanced on a ridge, or if it does not settle. Close to an external magnet the energy of a dipole has no lowest point, so this can happen, and every later step has to expect it.

*step07_solve.py, lines 47 to 48*

```python
if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import solve
```

These two lines let step 21 put the compiled model in place of this one. They do nothing until you set `COMPILED=1`.

*step07_solve.py, lines 51 to 63*

```python
if __name__ == "__main__":
    from time import perf_counter

    from step01_instrument import to_local
    theta = example_theta()
    clock = perf_counter()
    beam = solve(theta)
    print(f"{beam.iterations} iterations, {1e3 * (perf_counter() - clock):.0f} ms")
    print(f"what is left of the gradient: {np.abs(beam.gradient()).max():.0e} N m^2")
    print("inner tip (forward, sideways, up):", 1e3 * to_local(beam.tips[0]), "mm")
    print("outer tip                        :", 1e3 * to_local(beam.tips[1]), "mm")
    print("energy (uJ):", 1e6 * beam.energy(), "; of the loads:", *(1e6 * load.energy for load in beam.loads))
    print("stiffness ratios:", beam.ratios)
```

### Run it

```text
$ python3 step07_solve.py
5 iterations, 5 ms
what is left of the gradient: 1e-21 N m^2
inner tip (forward, sideways, up): [100.30020914  13.44748877  -9.58471626] mm
outer tip                        : [75.19778096  7.58253099 -6.2212254 ] mm
energy (uJ): -25.80554013236196 ; of the loads: -24.73288504800115 19.403209668284234 0.3009950805309763 -12.47274420343341 -13.63064452475912
stiffness ratios: [0.51018803 0.87307947]
```

Five iterations from a straight beam. The energies of the loads come in the order of step 6: the two magnets in the field, the push between them, the two weights. That of the inner magnet in the field is negative (it is attracted), that of the outer one is positive (it is repelled), as it must be with two opposite magnets. The magnets have taken away half of the beam's own stiffness: the ratio is 0.51.

The external magnet is at the same height as the beam, and yet the tip hangs 9.6 mm lower. That is the weight of the rings. The magnetic forces alone keep the beam in its plane: with `Model(weight=False)` the last number of each tip is exactly zero.

### The starting shape matters

A magnet in one place can hold the beam in several shapes. Which one you get depends on where you start: `solve(theta)` starts from a straight beam, `solve(theta, u)` from the bends `u`. A real beam starts from the shape it was in. So everywhere in this project the last shape is passed on, and a snap shows up as a shape that is suddenly far away.

### Easy to get wrong

- Newton without the absolute value works in most cases. In step 9 it fails at the snap: `solve` ends on a ridge and returns `None`.
- `ROUNDING`: energies are around $10^{-6}$ J, and changes below $10^{-16}$ J are noise. Without this allowance the line search never accepts the last step.

**In the project:** `solve` in `dual_catheter_analytic.py`.

## Step 8: The Jacobian

**You write** how the shape and the tips change with the inputs, from a formula.

### The idea

You could change each input a little and solve the beam again: 16 solves for 8 inputs. There is a better way. Along the way of stable shapes the gradient stays zero, whatever the inputs do: $g(u(\theta), \theta) = 0$. Differentiate this once:

```math
H\,\frac{du}{d\theta} + G_\theta = 0 \quad\Rightarrow\quad \frac{du}{d\theta} = -H^{-1}G_\theta, \qquad J_\theta = P_\theta + P_u\frac{du}{d\theta} \qquad (12)
```

$G_\theta = \partial g/\partial\theta$ says how the balance is disturbed when an input changes and the bends stay as they are. $H^{-1}$ says how the bends make up for it. $P_u$ says how the tips follow the bends (the levers of step 3), and $P_\theta$ how the inputs move the tips directly, by making segments longer.

So the work is in $G_\theta$, and it has three parts.

**The magnet moves.** The beam stays where it is. What counts for the forces is the place of the tip magnet *as seen from the external magnet*, so moving the external magnet by $dr$ is the same as moving the tip magnet by $-dr$. We know what that does: $T$ and $Q$ from step 5.

**The magnet turns or gets stronger.** The energy $M \cdot B$ is symmetric in the two moments, so the force is also linear in the external one:

```math
dF = G(\rho; M)\,dm, \qquad d\tau = M \times dB, \quad dB = \frac{\kappa}{r^3}\left(3nn^T - I\right)dm \qquad (9)
```

**A catheter gets longer.** Segments grow, and all that follows moves ($p'$) and turns ($\phi'$), although the bends per metre stay the same:

```math
\begin{aligned}
\phi'_{j+1} &= \phi'_j + h'_j R_j u_j \\
\bar p\,'_j &= p'_j + \tfrac{1}{2}\left(h'_j t_j + h_j \phi'_j \times t_j\right), \qquad p'_{j+1} = \bar p\,'_j + \tfrac{1}{2}\left(h'_j t_{j+1} + h_j \phi'_{j+1} \times t_{j+1}\right) \\
\frac{\partial g_j}{\partial L} &= h'_j\left(K_j u_j - R_{j+1}^T v_j\right) - W_j^T\left(v'_j - \phi'_j \times v_j\right)
\end{aligned} \qquad (10)
```

with $t_j = R_j e$, the direction of the beam at node $j$. The first half of a segment lies along $t_j$, the second along $t_{j+1}$.

### The code

*step08_jacobian.py, lines 1 to 25*

```python
"""Step 8. How shape and tips change with the inputs: the Jacobian, without solving the beam again."""
import os

import numpy as np

from step01_instrument import BEND_AT, DH_DL, INNER, KAPPA, N, OUTER
from step02_rotations import skew
from step04_dipole import dipole
from step06_beam import example_theta
from step07_solve import solve


def slopes_of_gradient(beam):
    """dg/dtheta at fixed strains (72, 8), Eq. 9-10, and what theta does to the two tips directly (6, 8)."""
    dh = np.hstack([np.zeros((N, 6)), DH_DL])  # only the two lengths change the segments
    # How the nodes turn (phi) and move (dp) when a length changes and the strains stay as they are
    phi, dp = np.zeros((N + 1, 3, 8)), np.zeros((N + 1, 3, 8))
    phi[1:] = np.cumsum((beam.R[:-1] @ beam.u[:, :, None]) * dh[:, None, :], axis=0)
    dt = -skew(beam.t) @ phi
    stretch = lambda part, t, dt: part * (t[:, :, None] * dh[:, None, :] + beam.h[:, None, None] * dt)
    before = stretch(BEND_AT, beam.t[:-1], dt[:-1])
    dp[1:] = np.cumsum(before + stretch(1.0 - BEND_AT, beam.t[1:], dt[1:]), axis=0)
    d_pivot = dp[:-1] + before
    at = lambda node, ahead: dp[node] + ahead * dt[node]  # the same for a point ahead of a node
    d_tips = np.vstack([at(m.node, m.length) for m in (INNER, OUTER)])
```

`phi` and `dp` have eight columns, one for each input, although only the last two are not zero here. This way the lengths, the place and the moment of the magnet go through the same lines below.

*step08_jacobian.py, lines 27 to 47*

```python
    v, dv, turn_of_source = beam.moments(), np.zeros((N, 3, 8)), np.eye(3, 8, k=3)
    for load in beam.loads:
        a, dc = load.node, at(load.node, load.ahead)
        if load.part:  # a point between two nodes also moves when its segment grows
            dc = dc + load.part * np.outer(beam.t[a], dh[a if load.part > 0.0 else a - 1])
        if load.kind == "field":
            move, turn = dc - np.eye(3, 8), phi[a]  # what counts is its place, seen from the external magnet
            n, r = load.rho / np.linalg.norm(load.rho), np.linalg.norm(load.rho)
            # the field for another moment
            dB = KAPPA / r**3 * (3.0 * np.outer(n, n) - np.eye(3)) @ turn_of_source
            dF, dtau = dipole(load.rho, load.M)[1] @ turn_of_source, skew(load.M) @ dB
        elif load.kind == "pair":  # what counts is the motion in the frame of the outer magnet
            b = OUTER.node
            c_outer = beam.p[b] + 0.5 * OUTER.length * beam.t[b]
            move, turn = dc - at(b, 0.5 * OUTER.length) + skew(load.c - c_outer) @ phi[b], phi[a] - phi[b]
            dF, dtau = -skew(load.F) @ phi[b], -skew(load.tau) @ phi[b]
        else:  # a weight, or a wall (step 19): the magnet and the lengths do not change it
            move, turn, dF, dtau = dc, phi[a], 0.0, 0.0
        dF, dtau = dF + load.T @ move - load.Q @ turn, dtau - load.Q.T @ move + load.V.T @ turn
        s = slice(load.first, a)
        dv[s] += dtau - skew(load.F) @ (dc - d_pivot[s]) + skew(load.c - beam.pivot[s]) @ dF
```

Read the loop as "how do $F$ and $\tau$ of this load change, and what does that do to $v_j$". For the magnet in the external field, `dc - np.eye(3, 8)` is the motion seen from the external magnet: the first three inputs move that magnet, so they count negative. For the push between the tip magnets, only the motion of the inner one *in the frame of the outer one* counts. The outer one also turns, and takes the force along: that is the first `dF, dtau`. A weight does not change at all. Only its lever does.

*step08_jacobian.py, lines 49 to 63*

```python
    dg = (beam.K * beam.u - np.einsum("jba,jb->ja", beam.R[1:], v))[:, :, None] * dh[:, None, :]
    dg = dg - beam.W.transpose(0, 2, 1) @ (dv + skew(v) @ phi[:-1])
    return dg.reshape(3 * N, 8), d_tips


def add_slopes(beam):
    """Fills in `du`, how the strains follow the inputs (72, 8), and `J`, how the two tips do (6, 8): Eq.
    11-12."""
    G, d_tips = slopes_of_gradient(beam)
    beam.H = beam.hessian()
    beam.du = -np.linalg.solve(beam.H, G)
    # d(tips)/du
    beam.S = np.vstack([beam.lever(beam.tips[0], INNER.node), beam.lever(beam.tips[1], OUTER.node)])
    beam.J = d_tips + beam.S @ beam.du
    return beam
```

*step08_jacobian.py, lines 66 to 80*

```python
if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import add_slopes


if __name__ == "__main__":
    from step01_instrument import off
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    theta = example_theta()
    beam = add_slopes(solve(theta))
    measured = np.empty((6, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-5), np.full(3, 1e-3), 1e-5, 1e-5]):
        plus, minus = (solve(theta + sign * step * np.eye(8)[i], beam.u) for sign in (1, -1))
        measured[:, i] = (plus.tips - minus.tips).reshape(-1) / (2 * step)
    print("d(inner tip)/d[place of the magnet, its moment, L_inner, L_outer]\n", beam.J[:3])
    print("each column off by", [f"{off(beam.J[:, i], measured[:, i]):.0e}" for i in range(8)])
```

### Run it

```text
$ python3 step08_jacobian.py
d(inner tip)/d[place of the magnet, its moment, L_inner, L_outer]
 [[ 0.012 -0.105 -0.019  0.     0.     0.    -0.792 -0.107]
 [-0.001 -0.72  -0.058  0.    -0.     0.     1.228 -0.739]
 [-0.006 -0.113  0.085  0.     0.    -0.    -0.067 -0.174]]
each column off by ['5e-08', '4e-07', '2e-08', '3e-10', '8e-10', '4e-09', '2e-07', '7e-08']
```

The rows are the three axes of the robot frame, in which forward is the negative first axis. The last two columns are worth a look. Feeding the inner catheter by 1 mm moves the tip 0.8 mm forward and 1.2 mm sideways, towards the magnet: soft tube is added where the magnet bends it. Feeding the outer catheter by 1 mm moves the tip *back* by 0.7 mm, because it replaces soft tube by stiff tube.

Without the weight, moving the magnet within the plane of the beam would not move the tip up or down at all. Here it does, because the tip hangs below that plane.

### Easy to get wrong

| What is wrong | The check says |
|---|---|
| $P_\theta$ left out (`J = S @ du`) | Columns 7 and 8 off by 0.8 and 1 |
| The loads do not move with the lengths (`dc - d_pivot` left out) | Columns 7 and 8 off by 0.2 |
| The pivots do not move (`dc` instead of `dc - d_pivot`) | Columns 7 and 8 off by 0.05 |
| The push does not turn with the outer magnet | Column 8 off by 2e-4 instead of 7e-8 |

$R_{j+1}$ in Eq. 10 is not a slip of the pen. With $R_j$ instead, this check does not notice: in balance, each bend is nearly parallel to the moment that causes it, and a turn about that axis changes nothing. `check_against_project.py 8` compares $G_\theta$ for shapes that are not in balance, and says 0.04.

**In the project:** `Configuration.parameter_derivatives` and `jacobian` in `dual_catheter_analytic.py`.

## Step 9: How firmly the beam is held

**You write** the three measures of stability, their slopes, the distance to a snap, and a small experiment in which the beam snaps.

### The idea

**Tip stiffness.** Push the tip with a small force $f$. The bends give way by $H^{-1}S^T f$, where $S$ is the lever of the tip, and so the tip moves by

```math
\Delta x = \underbrace{S H^{-1} S^T}_{\text{softness}}\; f, \qquad k = \frac{1}{\lambda_{\max}\left(S H^{-1} S^T\right)} \qquad (20)
```

The softness is a 3 × 3 matrix, because the tip gives way more in some directions than in others. $k$ is the stiffness in the weakest one.

**Stiffness ratio.** $\rho$ is the smallest eigenvalue of the Hessian, in units of the beam's own stiffness (step 7). It tells how far the beam is from a snap: at $\rho = 0$ there is a direction in which nothing holds the shape any more.

Why two numbers? $k$ is what you feel at the tip, and what the cost should improve. $\rho$ warns of a snap anywhere in the beam, and is what the limit should watch.

**Alignment.** The cosine between tip magnet and field, $a = \hat M\cdot\hat B$. The energy has $M\cdot B$ and the torque has $M\times B$, and $(M\cdot B)^2 + |M\times B|^2 = |M|^2|B|^2$, so $a$ follows from the load without computing the field again.

**Slopes.** A controller that is to improve the stiffness needs $d\ln k/d\theta$ and $d\rho/d\theta$. The formula for $dH$ would be long. But moving along the way of stable shapes is cheap, because step 8 gives $du/d\theta$: take a tiny step there, compute $H$ once, and compare. This needs no new solve.

**Distance to a snap.** $\rho$ says that a snap is near, but not how near in millimetres and degrees. The slope of $\rho$ does. Close to a snap, $\rho$ falls like a square root: $\rho^2 = c\,(x_{\text{snap}} - x)$, where $x$ is how far the magnet has moved or turned. The slope of both sides gives $2\rho\,|\rho'| = c$, and so

```math
x_{\text{snap}} - x = \frac{\rho}{2\,|\nabla\rho|} \qquad (33)
```

$|\nabla\rho|$ is the slope in the direction in which $\rho$ falls fastest, so this is the *shortest* way to a snap. A straight line through $\rho$ would promise twice as much.

### The code

*step09_stability.py, lines 1 to 29*

```python
"""Step 9. How firmly the beam is held: tip stiffness, stiffness ratio and alignment, how they change, what a
snap is, and how far away it is."""
import os

import numpy as np

from step01_instrument import N
from step06_beam import Beam, example_theta
from step07_solve import solve
from step08_jacobian import add_slopes


def tip_stiffness(beam):
    """k (N/m): the force that moves the inner tip by a small distance, in its weakest direction; and that
    direction."""
    if beam.ratios[0] <= 0.0:  # only a wall keeps the beam in this shape (step 19)
        return 1e-6, np.array([1.0, 0.0, 0.0])
    S = beam.lever(beam.tips[0], N)
    softness = S @ np.linalg.solve(beam.hessian(firm=False), S.T)  # d(tip)/d(force on the tip), 3 x 3
    values, directions = np.linalg.eigh(softness)
    return 1.0 / values[-1], directions[:, -1]


def alignment(beam):
    """Cosine between the inner tip magnet and the field there. +1: attracted, -1: repelled, 0: only
    turned."""
    load = beam.loads[0]
    MB = -load.energy  # M.B, and its torque is M x B
    return MB / np.hypot(MB, np.linalg.norm(load.tau))  # because (M.B)^2 + |M x B|^2 = (|M||B|)^2
```

*step09_stability.py, lines 32 to 46*

```python
def stability_slopes(beam):
    """d[ln k, first ratio, second ratio]/dtheta (3, 8), by a small step along the curve of stable shapes.
    No new solve is needed, because `beam.du` says how the strains follow, and because k and the ratios do
    not depend on small errors of their directions."""
    k, e = tip_stiffness(beam)
    slopes, moment = np.empty((3, 8)), np.linalg.norm(beam.theta[3:6])
    steps = np.r_[np.full(3, 1e-6), np.full(3, 1e-5 * moment), 1e-7, 1e-7]
    for i, step in enumerate(steps):
        moved = Beam(beam.u.reshape(-1) + step * beam.du[:, i], beam.theta + step * np.eye(8)[i], beam.model)
        H, s = moved.hessian(firm=False), moved.lever(moved.tips[0], N).T @ e
        elastic = (moved.h[:, None] * moved.K).reshape(-1)
        ratios = np.sum(beam.modes * (H @ beam.modes), axis=0) / (elastic @ beam.modes**2)
        # d(ln k) = -k d(1/k)
        slopes[:, i] = np.r_[1.0 - k * s @ np.linalg.solve(H, s), ratios - beam.ratios] / step
    return slopes
```

The trick here is that $k$ and $\rho$ sit at the top and bottom of something. $1/k$ is the *largest* softness over all directions, and $\rho$ the *smallest* stiffness. At a maximum or minimum, a small error of the direction does not matter to first order. So the old direction `e` and the old `modes` are good enough, and there is no new eigenvalue problem.

*step09_stability.py, lines 49 to 58*

```python
if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import alignment, stability_slopes, tip_stiffness


def distance_to_snap(beam):
    """About how little the external magnet has to move (m), or its dipole to turn (rad), for a snap (Eq. 33).
    Close to one, the ratio falls like the square root of the distance, so that is ratio / (2 |slope|)."""
    slope, m = stability_slopes(beam)[1], beam.theta[3:6]
    for_turning = np.linalg.norm(np.cross(m, slope[3:6]))  # only what is across the dipole turns it
    return beam.ratios[0] / 2.0 / np.linalg.norm(slope[:3]), beam.ratios[0] / 2.0 / for_turning
```

`distance_to_snap` is Eq. 33, once for moving the magnet and once for turning its dipole. A change of the dipole along itself makes the magnet stronger and does not turn it, so only the part across it counts.

*step09_stability.py, lines 61 to 84*

```python
if __name__ == "__main__":
    from step01_instrument import off, to_local

    def describe(beam):
        sideways, k = 1e3 * to_local(beam.tips[0])[1], 1e3 * tip_stiffness(beam)[0]
        shift, turn = distance_to_snap(add_slopes(beam))
        return (f"tip {sideways:+6.1f} mm sideways, k {k:5.1f} mN/m, ratio {beam.ratios[0]:.2f}, alignment "
                f"{alignment(beam):+.2f}, snap about {1e3 * shift:3.0f} mm or {np.degrees(turn):3.0f} deg away")

    beam = add_slopes(solve(example_theta()))
    measured = np.empty((3, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-5), np.full(3, 1e-3), 1e-5, 1e-5]):
        a, b = (solve(beam.theta + sign * step * np.eye(8)[i], beam.u) for sign in (1, -1))
        change = np.log(tip_stiffness(a)[0] / tip_stiffness(b)[0])
        measured[:, i] = np.r_[change, a.ratios - b.ratios] / (2 * step)
    pairs = zip(stability_slopes(beam), measured)
    print("slopes of ln k and of the two ratios, off by", [f"{off(mine, true):.0e}" for mine, true in pairs])

    print("The same magnet, turned slowly. The beam follows:")
    u = solve(example_theta(0)).u
    for degrees in np.arange(0, 361, 15):
        beam = solve(example_theta(degrees), u)
        u = beam.u
        print(f"   dipole at {degrees:3d} deg: {describe(beam)}")
```

### Run it

```text
$ python3 step09_stability.py
slopes of ln k and of the two ratios, off by ['4e-05', '2e-05', '2e-05']
The same magnet, turned slowly. The beam follows:
   dipole at   0 deg: tip   -7.9 mm sideways, k  24.5 mN/m, ratio 0.52, alignment -0.90, snap about  38 mm or  65 deg away
   dipole at  15 deg: tip   -4.3 mm sideways, k  19.5 mN/m, ratio 0.38, alignment -0.82, snap about   7 mm or   5 deg away
   dipole at  30 deg: tip  +44.9 mm sideways, k  48.1 mN/m, ratio 0.48, alignment +0.94, snap about  31 mm or 114 deg away
   dipole at  45 deg: tip  +43.0 mm sideways, k  45.4 mN/m, ratio 0.51, alignment +0.96, snap about  34 mm or 161 deg away
   dipole at  60 deg: tip  +40.9 mm sideways, k  42.6 mN/m, ratio 0.53, alignment +0.97, snap about  39 mm or 213 deg away
   dipole at  75 deg: tip  +38.3 mm sideways, k  39.6 mN/m, ratio 0.54, alignment +0.98, snap about  55 mm or 245 deg away
   dipole at  90 deg: tip  +35.1 mm sideways, k  36.3 mN/m, ratio 0.55, alignment +0.98, snap about  80 mm or 230 deg away
   dipole at 105 deg: tip  +31.3 mm sideways, k  33.1 mN/m, ratio 0.56, alignment +0.97, snap about  35 mm or 214 deg away
   dipole at 120 deg: tip  +26.9 mm sideways, k  29.9 mN/m, ratio 0.57, alignment +0.97, snap about  22 mm or 240 deg away
   dipole at 135 deg: tip  +22.2 mm sideways, k  27.0 mN/m, ratio 0.58, alignment +0.96, snap about  19 mm or 307 deg away
   dipole at 150 deg: tip  +17.8 mm sideways, k  25.1 mN/m, ratio 0.58, alignment +0.97, snap about  17 mm or 412 deg away
   dipole at 165 deg: tip  +14.5 mm sideways, k  24.3 mN/m, ratio 0.57, alignment +0.99, snap about  15 mm or 143 deg away
   dipole at 180 deg: tip  +13.4 mm sideways, k  23.8 mN/m, ratio 0.51, alignment +0.97, snap about  10 mm or  43 deg away
   dipole at 195 deg: tip  +15.6 mm sideways, k  21.6 mN/m, ratio 0.39, alignment +0.84, snap about   5 mm or  19 deg away
   dipole at 210 deg: tip  +21.8 mm sideways, k  17.8 mN/m, ratio 0.24, alignment +0.71, snap about   2 mm or  20 deg away
   dipole at 225 deg: tip  +27.4 mm sideways, k  25.5 mN/m, ratio 0.28, alignment +0.63, snap about   8 mm or  18 deg away
   dipole at 240 deg: tip  +26.7 mm sideways, k  33.6 mN/m, ratio 0.34, alignment +0.60, snap about   7 mm or  68 deg away
   dipole at 255 deg: tip  +22.9 mm sideways, k  31.6 mN/m, ratio 0.31, alignment +0.56, snap about   6 mm or 400 deg away
   dipole at 270 deg: tip  +17.3 mm sideways, k  29.9 mN/m, ratio 0.32, alignment +0.51, snap about   8 mm or 117 deg away
   dipole at 285 deg: tip  +11.0 mm sideways, k  28.9 mN/m, ratio 0.35, alignment +0.42, snap about  11 mm or  79 deg away
   dipole at 300 deg: tip   +4.9 mm sideways, k  28.1 mN/m, ratio 0.39, alignment +0.30, snap about  17 mm or  80 deg away
   dipole at 315 deg: tip   -0.4 mm sideways, k  27.3 mN/m, ratio 0.42, alignment +0.12, snap about  25 mm or  87 deg away
   dipole at 330 deg: tip   -4.5 mm sideways, k  26.4 mN/m, ratio 0.46, alignment -0.16, snap about  32 mm or  93 deg away
   dipole at 345 deg: tip   -7.2 mm sideways, k  25.5 mN/m, ratio 0.50, alignment -0.56, snap about  38 mm or  95 deg away
   dipole at 360 deg: tip   -7.9 mm sideways, k  24.5 mN/m, ratio 0.52, alignment -0.90, snap about  38 mm or  65 deg away
```

This is the most important output so far. The magnet stays in its place, and its dipole turns once round, slowly. At 0° the tip is pushed away a little. Between 15° and 30° it jumps by 49 mm. When the dipole has gone all the way round, everything is back where it began.

![Left: the way of the tip. After the snap, turning the magnet back does not bring the beam back. It stays attracted down to 0°. Right: the energy of the beam with its tip held at one place. The beam rests in the hollow on the left. As the dipole turns, the hollow gets shallower, and at 19.7° it is gone.](figures/snap.svg)

The figure shows why. A stable shape is a hollow in the energy. Turning the magnet does not lift the beam out of its hollow. It makes the hollow disappear. Just before that, the hollow is flat: $\rho$ goes to zero, and the tip gets soft. This is what the limit $\rho \ge 0.5$ guards against.

Now read the last numbers of the line at 15°: a snap is about 5° away. The snap comes at 19.7°, that is 4.7° further. The estimate used nothing but the slope of $\rho$ at 15°.

Two more things are in this list. At 0° and at 195° the ratios are 0.52 and 0.39, which does not look very different. But at 0° the magnet may move by 38 mm before anything happens, and at 195° by 5 mm. And from 195° to 300° the tip is attracted ($a > 0$), and the ratio is still below 0.4. **Being attracted is not the same as being safe.**

### Easy to get wrong

- Use `np.linalg.solve(H, ...)`, not an inverse of $H$. Close to a snap the inverse loses digits.
- `beam.lever(beam.tips[0], N)`: the tip belongs to the last node.
- Two shapes can both be right for the same `theta`: at 0° in the figure, the tip can be at −8 mm or at +49 mm. Always say which one you mean, by passing `u`.
- Far from a snap, Eq. 33 is only a rough number. It says 412° at one place, which means no more than "not near".

**In the project:** `alignment`, `tip_stiffness` and `scaled_hessian` in `dual_catheter_configurations.py`, `stability_slopes` in `dual_catheter_multibranch_mpc.py`. The energy landscape of the figure, and the barrier between two shapes, come from `energy_map` and `barrier` in the first of these files. `dual_catheter_snap_margin.py` compares Eq. 33 with the true distance for hundreds of poses.

## Step 10: The robot arm

**You write** the way from joint angles to the magnet, its Jacobian, and the way back.

### The idea

**Forwards.** Each joint of the UR10e is described by four numbers (Denavit and Hartenberg): turn about $z$ by the joint angle, move along $z$ by $d$, move along the new $x$ by $a$, turn about that $x$ by $\alpha$. Multiplying the six 4 × 4 matrices gives the frame of the flange. The magnet hangs 0.43 m below it, with its dipole across the tool.

**Its Jacobian** needs no derivatives. Joint $i$ turns everything behind it about its axis $\omega_i$ through its origin $o_i$, so the magnet moves by $\omega_i \times (r - o_i)$ and turns by $\omega_i$. The dipole turns along: $dm = \omega_i \times m$. This gives the last link of the chain, from slopes in $\theta$ to slopes in $z$:

```math
J = \begin{bmatrix} J_r J_v + J_m\left[\omega_1\times m \;\cdots\; \omega_6\times m\right] & J_{L_i} & J_{L_o} \end{bmatrix} \qquad (13)
```

**Backwards.** The map of step 17 works with poses of the magnet, and needs joint angles for them. Newton's method finds them: compute the error of the pose, solve the Jacobian for the change of the joints, repeat. The little number on the diagonal ($10^{-4}$) keeps the steps short where the arm is nearly stretched.

A pose of the magnet is its place and the direction of its dipole: five numbers. The arm has six joints, so one freedom is left, the turn about the dipole. `upright` uses it to keep the tool as vertical as possible.

### The code

*step10_arm.py, lines 1 to 19*

```python
"""Step 10. The robot arm: where it holds the magnet, how that changes with the joints, and the joints for
a wanted pose."""
import numpy as np

from step01_instrument import SOURCE, to_world
from step02_rotations import cross

# Calibrated Denavit-Hartenberg numbers of the UR10e, one row for each joint:
# a (m), d (m), alpha (rad), offset of the angle (rad)
DH = np.array([[+0.000016232, +0.180705862, +1.570808577, -0.000020755],
               [-0.612707414, -0.000021071, -0.000767866, -0.000430171],
               [-0.571567078, -0.000021064, +0.002107055, +0.001323391],
               [+0.000035035, +0.174128955, +1.570525216, -0.000191301],
               [-0.000028907, +0.119877239, -1.571676408, -0.000400639],
               [+0.000023862, +0.116464877, +0.000385808, +0.000515131]])
TOOL = 0.43  # the magnet hangs this far below the flange (m)
# and its dipole lies across the tool. In the frame of the flange:
DIPOLE = np.array([0.910293410, -0.413963475, 0.000386004])
DIPOLE = DIPOLE / np.linalg.norm(DIPOLE)
```

*step10_arm.py, lines 22 to 36*

```python
def arm(q):
    """Place of the magnet (3), its frame (3, 3), and the Jacobian [place; turning] (6, 6), for six joint
    angles."""
    T, origins, axes = np.eye(4), [], []
    for angle, (a, d, alpha, offset) in zip(q, DH):
        origins.append(T[:3, 3])
        axes.append(T[:3, 2])  # this joint turns about the z axis of the frame before it
        c, s, ca, sa = np.cos(angle + offset), np.sin(angle + offset), np.cos(alpha), np.sin(alpha)
        T = T @ np.array([[c, -s * ca, s * sa, a * c],
                          [s, c * ca, -c * sa, a * s],
                          [0, sa, ca, d],
                          [0, 0, 0, 1]])
    r = T[:3, 3] + TOOL * T[:3, 2]
    axes = np.array(axes)
    return r, T[:3, :3], np.vstack([cross(axes, r - np.array(origins)).T, axes.T])
```

`axes` and `origins` are collected before the matrix of the joint is applied, because a joint turns about the $z$ axis of the frame *before* it.

*step10_arm.py, lines 39 to 50*

```python
def theta_of(z):
    """The inputs of the beam for z = [six joint angles, L_inner, L_outer]."""
    r, R, _ = arm(z[:6])
    return np.r_[r, SOURCE * R @ DIPOLE, z[6:]]


def to_joints(slopes, z):
    """From slopes in theta (n, 8) to slopes in z (n, 8), Eq. 13."""
    _, R, J = arm(z[:6])
    m = SOURCE * R @ DIPOLE
    dm = cross(J[3:].T, m).T  # a turning magnet turns its moment: dm = omega x m
    return np.hstack([slopes[:, :3] @ J[:3] + slopes[:, 3:6] @ dm, slopes[:, 6:]])
```

*step10_arm.py, lines 53 to 62*

```python
def upright(dipole):
    """The frame that points the dipole along `dipole` (robot frame), with the tool as vertical as that
    allows."""
    up = np.array([0.0, 0.0, 1.0])
    tool = dipole[2] * dipole - up  # downwards, but across the dipole
    tool /= np.linalg.norm(tool)
    across = DIPOLE - DIPOLE[2] * up
    across /= np.linalg.norm(across)
    wanted = np.column_stack([dipole, cross(tool, dipole), tool])
    return wanted @ np.column_stack([across, cross(up, across), up]).T
```

`wanted` has the dipole, the direction across, and the tool as its columns, and the second matrix has the same three in the frame of the flange. Their product is the frame that takes one into the other.

*step10_arm.py, lines 65 to 79*

```python
def joints_for(q, place, dipole, tolerance=1e-8, iterations=100):
    """Joint angles near q that bring the magnet to `place` with its dipole along `dipole` (robot frame):
    damped Newton steps. None if out of reach."""
    goal = upright(dipole)
    for _ in range(iterations):
        r, R, J = arm(q)
        E = goal @ R.T  # the turn that is still missing, as a rotation vector
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        s = np.linalg.norm(w)
        error = np.r_[place - r, w * (np.arctan2(s, 0.5 * (np.trace(E) - 1.0)) / s if s > 1e-9 else 1.0)]
        if np.abs(error).max() < 1e-9:
            return q
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(6), J.T @ error)
        q = q + step * min(1.0, 0.2 / np.abs(step).max())
    return q if np.abs(error).max() < tolerance else None
```

*step10_arm.py, lines 82 to 104*

```python
# the arm above the head, with the tool pointing down
POSTURE = np.radians([111.0, -48.0, 62.0, 77.0, 90.0, 26.0])


if __name__ == "__main__":
    from step01_instrument import AXES, off, to_local
    from step07_solve import solve
    from step08_jacobian import add_slopes
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    r, R, J = arm(POSTURE)
    print("magnet at (forward, sideways, up)", 1e3 * to_local(r), "mm, dipole along", AXES @ R @ DIPOLE)
    place = lambda q: arm(q)[0]
    measured = np.column_stack([(place(POSTURE + e) - place(POSTURE - e)) / 2e-6 for e in 1e-6 * np.eye(6)])
    print("Jacobian of the arm off by", off(J[:3], measured))
    q = joints_for(POSTURE, to_world([0.10, 0.14, 0.0]), np.array([-1.0, 0.0, 0.0]) @ AXES)
    print("joints for the example of step 6:", np.degrees(q), "deg")
    z = np.r_[q, 0.100, 0.075]
    beam = add_slopes(solve(theta_of(z)))
    J, tip = to_joints(beam.J[:3], z), lambda z: solve(theta_of(z), beam.u).tips[0]
    measured = np.column_stack([(tip(z + e) - tip(z - e)) / 2e-5 for e in 1e-5 * np.eye(8)])
    print("d(inner tip)/d[six joints] in mm per degree, and /d[L_inner, L_outer]:")
    print(J * np.r_[np.full(6, 1e3 * np.pi / 180), 1, 1])
    print("off by", off(J, measured))
```

### Run it

```text
$ python3 step10_arm.py
magnet at (forward, sideways, up) [209.221   2.83   -7.368] mm, dipole along [-0.943  0.333 -0.002]
Jacobian of the arm off by 1.5512120016468646e-10
joints for the example of step 6: [122.169 -53.165  69.815  73.348  89.951  56.647] deg
d(inner tip)/d[six joints] in mm per degree, and /d[L_inner, L_outer]:
[[-0.92  -0.106 -1.045 -0.954  0.43  -0.007 -0.792 -0.107]
 [-7.202 -1.549 -7.135 -5.939  3.646  0.027  1.228 -0.739]
 [-1.16  -1.509 -1.755 -0.682  0.654 -0.026 -0.067 -0.174]]
off by 2.311140910662507e-07
```

The last table is the full Jacobian of the project: how the tip moves when a single joint turns by one degree. The first and the third joint move it by 7 mm per degree. This is why the controller may turn a joint by at most 0.02 rad (1.1°) in one step.

### Easy to get wrong

- The dipole is given in the frame of the flange. Multiply it by `R`, and only then use `AXES` for printing.
- `np.arctan2(s, ...) / s` is $0/0$ when the pose is right. Hence the `if`.
- Two sets of joint angles can hold the magnet in the same pose. `joints_for` finds the one near the angles that it starts from. Pass it the present angles, and the arm does not have to swing round.

**In the project:** `arm`, `upright` and `joints_near` in `dual_catheter_multibranch_mpc.py`, `joints_near` in `dual_catheter_multisolution_mpc.py`, and in C `arm` in `dual_catheter_fast.py`.

## Step 11: What the robot may do

**You write** all limits, as numbers that must not become negative, together with their slopes.

### The idea

**One form for all limits.** Every distance to a limit becomes a *margin*: positive while the limit holds, negative when it is broken. They are counted in units of 5 mm, so that 1 means the same everywhere. Eight of them concern the robot: the distance of the magnet to the insertion point (at least 150 mm), of five points along the tool to the head, of the magnet to the lowest height, and the difference of the two lengths. The outer catheter only has to stay the shorter one. There is no minimum distance between the tips.

**The distance to the head.** The head is an ellipsoid with semi-axes $a$. From a point $x$, the closest point $y$ on the skin is where the line to $x$ stands at a right angle on the skin. The skin faces the direction $y/a^2$ (component by component), so $x - y = t\,y/a^2$ for some number $t$, and

```math
y = \frac{a^2 x}{a^2 + t}, \qquad \sum_i \left(\frac{a_i x_i}{a_i^2 + t}\right)^2 = 1
```

That is one equation for one unknown. Its left side falls steadily and is curved upwards, so Newton's method, started on the left of the solution, walks to it without ever overshooting.

**Slopes.** When the magnet moves by $dr$, its distance changes by $n\cdot dr$, with $n$ the direction away from the skin. A point further up the tool, $r - s\,\hat t$, also moves when the tool turns: by $dr - s\,\omega\times\hat t$.

### The code

*step11_limits.py, lines 1 to 20*

```python
"""Step 11. What the robot may do: speeds, joint angles, lengths, and the distance to the head, the table
and the insertion point."""
import numpy as np

from step01_instrument import AXES, P0, SIZE, to_local
from step02_rotations import cross
from step10_arm import arm

DT = 0.1  # s, one step of the controller
STEP = np.r_[np.full(6, 0.02), 0.003, 0.003]  # most change of z in one step: rad for a joint, m for a length
# and of the magnet along each axis: m, rad (50 mm/s and 0.3 rad/s)
MAGNET_STEP = np.r_[np.full(3, 0.005), np.full(3, 0.03)]
Z_MIN = np.r_[np.full(5, -2.5), -2 * np.pi, 0.040, 0.030]
Z_MAX = np.r_[np.full(5, 2.5), 2 * np.pi, 0.150, 0.135]
KEEP_OUT = 0.150  # m: the magnet stays this far from the point where the catheters go in
LEAST_GAP = 5e-4  # m: the outer catheter has to stay the shorter one
TABLE = -0.060  # m: the magnet stays above this height
# m up the tool: points that must clear the head. The first is the magnet itself
TOOL_POINTS = np.array([0.0, 0.04, 0.08, 0.14, 0.22])
LEAST_RATIO = 0.5  # the loads may take at most half of the beam's own stiffness away
```

`STEP` and `MAGNET_STEP` are the largest changes in one step of 0.1 s. They serve as units as well: a change of 1 means "as fast as allowed". `LEAST_RATIO` is the limit on $\rho$: the magnets may take away at most half of the beam's own stiffness. The project found this number by asking how far away a snap is (Eq. 33). Of the poses with a ratio of 0.5 to 0.6, the one closest to a snap still allows the external magnet of 50 mm to move by 8 mm or to turn by 7° in the worst direction. With 0.3 to 0.4 it is 1.6 mm or 2.5°. The first is more than a robot arm is wrong by, the second is not. (With the magnet of 30 mm, 0.5 alone does not guarantee that much; see chapter 13 of the study guide.)

*step11_limits.py, lines 23 to 46*

```python
class Head:
    """An ellipsoid that the magnet may not enter. Places are (forward, sideways, up)."""
    # m: a head of 220 x 152 x 194 mm
    centre, axes = np.array([0.100, 0.0, 0.0]), np.array([0.110, 0.076, 0.097])
    clearance = 1e-3 * np.ceil(1e3 * np.hypot(SIZE, SIZE) / 2)  # 36 mm from the skin to the middle of the magnet

    def distance(self, place):
        """Distance to the skin, negative inside, and the direction away from it. The closest point of the
        skin is y = a^2 x / (a^2 + t), with t the largest root of sum (a x / (a^2 + t))^2 = 1. Newton's
        method finds it from the left."""
        x, a = np.asarray(place) - self.centre, self.axes
        i = np.argmin(a)
        t = a[i] * abs(x[i]) - a[i] ** 2
        if np.sum((x / a) ** 2) > 1.0:
            t = max(t, 0.0)
        for _ in range(50):
            q = a * x / (a * a + t)
            step = (q @ q - 1.0) / (2.0 * np.sum(q * q / (a * a + t)))
            t += step
            if abs(step) < 1e-16:
                break
        y = a * a * x / (a * a + t)
        away = y / a**2 / np.linalg.norm(y / a**2)
        return (x - y) @ away, away
```

*step11_limits.py, lines 48 to 55*

```python
    def touching(self, direction):
        """The place where a magnet touches the head on the side where the skin faces `direction`."""
        n = np.asarray(direction, float) / np.linalg.norm(direction)
        return self.centre + self.axes**2 * n / np.linalg.norm(self.axes * n) + self.clearance * n


HEAD = Head()
UNIT = 0.005  # m: distances to a limit are counted in units of 5 mm
```

`touching` answers the opposite question: where is the magnet when it touches the head on the side that faces a given direction? The map of step 17 is made of such places.

*step11_limits.py, lines 58 to 74*

```python
def robot_margins(z):
    """How far the robot is from its limits, in units of 5 mm (negative: broken), and the slopes in z (8,
    8): distance to the insertion point, to the head for five points of the tool, to the table, and between
    the tips."""
    r, R, J = arm(z[:6])
    away, tool = (r - P0) / np.linalg.norm(r - P0), R[:, 2]
    margins, slopes = [np.linalg.norm(r - P0) - KEEP_OUT], [away @ J[:3]]
    for up in TOOL_POINTS:
        distance, normal = HEAD.distance(to_local(r - up * tool))
        normal = normal @ AXES
        margins.append(distance - HEAD.clearance)
        # the point r - up tool moves by dr - up omega x tool
        slopes.append(normal @ J[:3] + up * cross(normal, tool) @ J[3:])
    margins.append(to_local(r)[2] - TABLE)
    slopes.append(AXES[2] @ J[:3])
    slopes = np.vstack([np.hstack([slopes, np.zeros((len(slopes), 2))]), np.r_[np.zeros(6), 1.0, -1.0]])
    return np.r_[margins, z[6] - z[7] - LEAST_GAP] / UNIT, slopes / UNIT
```

*step11_limits.py, lines 77 to 89*

```python
if __name__ == "__main__":
    from step01_instrument import off, to_world
    from step10_arm import POSTURE, joints_for
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    top = HEAD.touching([0, 0, 1])
    print("closest place above the head (mm):", 1e3 * top, " from the skin:", 1e3 * HEAD.distance(top)[0])
    place = to_world(HEAD.touching([0.3, 0.6, 1.0]))
    z = np.r_[joints_for(POSTURE, place, np.array([0.0, 1.0, 0.0])), 0.100, 0.075]
    margins, slopes = robot_margins(z)
    of = lambda z: robot_margins(z)[0]
    measured = np.column_stack([(of(z + e) - of(z - e)) / 2e-6 for e in 1e-6 * np.eye(8)])
    print("margins (mm):", 1e3 * UNIT * margins)
    print("slopes off by", off(slopes, measured))
```

### Run it

```text
$ python3 step11_limits.py
closest place above the head (mm): [100.   0. 133.]  from the skin: 36.00000000000001
margins (mm): [ 37.911   0.     34.905  71.894 129.183 207.116 173.794  24.5  ]
slopes off by 1.9039191556659995e-10
```

The second margin is 0: the magnet touches the head, as asked. "Touches" means that its middle is 36 mm from the skin, so that not even a corner of the 50 mm magnet gets there.

### Easy to get wrong

- Working with $|\,x/a\,| - 1$ as if it were a distance. It is zero on the skin, but its slope is not 1, so 5 mm would mean something different on each side of the head.
- Mixing frames: `HEAD` works in the local frame, the arm in the robot frame. A direction goes back with `normal @ AXES`.

**In the project:** `Head` in `dual_catheter_head_map.py`, `robot_margins` and `robot_slopes` in `dual_catheter_multisolution_mpc.py`.

## Step 12: A solver for quadratic programs

**You write** the engine of all controllers.

### The idea

Every controller in this project asks the same question again and again: *what is the best change of $z$, if the tip follows the Jacobian and certain limits must hold?* The cost is a quadratic function of the change, and the limits are straight lines. That is a quadratic program (QP):

```math
\min_x\ \tfrac{1}{2}x^T P x + q^T x \qquad \text{with} \qquad l \le A x \le h
```

**What the solution looks like.** Either the lowest point of the cost is allowed, and you are done. Or a limit is in the way. Then the solution lies on the limit, and the limit pushes back with just the force that the cost pulls with. That force is the multiplier $\lambda$ of the limit.

![Left: the wish is outside the limit. The solution is the closest allowed point, where the pull of the cost and the push of the limit cancel. Right: a soft limit cannot push harder than its price, here 1. It would need 1.6, so the solution goes beyond it.](figures/qp.svg)

**Soft limits.** What if no change keeps all limits, for example because the magnet is already too close to the head? Then a QP with hard limits has no solution, and the controller no command. So the limits of the beam and the magnet are soft: they may be broken, at a price for each unit. If the price is higher than the push that the limit needs, the limit holds exactly. If not, it gives way as little as possible.

**How to find it.** An interior-point method starts in the middle of the allowed region, and approaches the limits from inside. Write the limits as $Gx + s - t = h$, with slack $s \ge 0$, and for soft rows the amount $t \ge 0$ by which they are broken. At the solution

```math
\begin{aligned}
Px + q + G^T y &= 0, & Gx + s - t &= h, \\
s_i\, y_i &= 0, & t_i\, w_i &= 0, \quad w = 1 - y
\end{aligned} \qquad (21)
```

The two products say: a limit with room left does not push, and a limit that is not broken costs nothing. The method replaces the zeros by a small number $\mu$, takes Newton steps, and lets $\mu$ shrink. All of a Newton step can be boiled down to one linear system for $x$, with the matrix $P + G^T D G$. In an MPC, each stage only touches its neighbours, so this matrix has a narrow band, and solving it takes well under a millisecond.

### The code

*step12_qp.py, lines 1 to 18*

```python
"""Step 12. A solver for quadratic programs, by an interior-point method (Mehrotra's).

    minimise 1/2 x'Px + q'x   with   low <= Ax <= high

Rows marked `soft` may be broken, at a cost of 1 for each unit. So there is always a solution."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cho_solve_banded, cholesky_banded


def solve_qp(P, q, A, low, high, soft, band, iterations=60):
    """`band`: how far from the diagonal P and A'A have entries. In an MPC each stage only touches its
    neighbours, so this is 3 * 8 - 1, and one linear system takes well under 1 ms. None if no solution is
    found."""
    bounds = np.r_[high, -low]  # both sides as Gx <= h, without those at infinity
    used = np.isfinite(bounds)
    G, h, soft = sp.vstack([A, -A]).tocsr()[used], bounds[used], np.r_[soft, soft][used].astype(float)
    Gt, scale, count = G.T.tocsr(), 1.0 + np.abs(q).max(), len(h) + soft.sum()
```

A price of 1 is built in. To give a limit another price, multiply its row by that price: then one unit of the row *is* the price. The controllers all do that.

*step12_qp.py, lines 20 to 27*

```python
    def factor(weight):  # of P + G' diag(weight) G, in banded form
        K = (P + Gt @ G.multiply(weight[:, None]).tocsr()).tocoo()
        lower, banded = K.row >= K.col, np.zeros((band + 1, len(q)))
        banded[(K.row - K.col)[lower], K.col[lower]] = K.data[lower]
        return cholesky_banded(banded, lower=True), True

    def longest(pairs):  # how far one can go before a number that must stay positive reaches 0
        return min([1.0] + [0.995 * np.min(-v[dv < 0] / dv[dv < 0], initial=np.inf) for v, dv in pairs])
```

*step12_qp.py, lines 29 to 41*

```python
    # Gx + s - t = h, with slack s >= 0 (its multiplier is y >= 0), and for soft rows the amount t >= 0 by
    # which they are broken (its multiplier is w = 1 - y >= 0)
    try:
        x = cho_solve_banded(factor(np.ones(len(h))), Gt @ h - q)
        gap = h - G @ x
        s, y = np.maximum(gap, 0.01), 1.0 - 0.5 * soft
        t, w = np.maximum(-gap, 0.01) * soft, 1.0 - 0.5 * soft
        for _ in range(iterations):
            dual, primal, mu = P @ x + q + Gt @ y, G @ x + s - t - h, (s @ y + t @ w) / count
            if max(np.abs(dual).max() / scale, np.abs(primal).max(), 100.0 * mu / scale) < 1e-9:
                return x
            D = 1.0 / (s / y + t / w)
            chol = factor(D)
```

`dual` and `primal` are what is left of the first two equations, and `mu` the average product. When all are near zero, `x` is the solution.

*step12_qp.py, lines 43 to 59*

```python
            def direction(sy, tw):  # Newton's step towards s y = sy and t w = tw being taken away
                push = primal - sy / y + tw / w
                dx = cho_solve_banded(chol, -dual - Gt @ (D * push))
                dy = D * (G @ dx + push)
                ds, dt, dw = -(sy + s * dy) / y, -(tw - t * dy) / w, -dy * soft
                return (dx, ds, dy, dt, dw), longest(((s, ds), (y, dy), (t, dt), (w, dw)))

            # 1. straight for the solution: how far can one get?
            (_, ds, dy, dt, dw), size = direction(s * y, t * w)
            ahead = ((s + size * ds) @ (y + size * dy) + (t + size * dt) @ (w + size * dw)) / count
            # 2. again, with some distance to the walls, and corrected for the bend
            centre = (ahead / mu) ** 3 * mu
            change, size = direction(s * y + ds * dy - centre, (t * w + dt * dw - centre) * soft)
            x, s, y, t, w = (v + size * dv for v, dv in zip((x, s, y, t, w), change))
    except LinAlgError:
        pass
    return None
```

This is Mehrotra's trick. First compute the step straight to the solution, and look how far it gets. If it gets far, aim close to zero in the second step; if not, stay further inside. The second step uses the same factorised matrix, so it costs almost nothing.

*step12_qp.py, lines 62 to 79*

```python
if __name__ == "__main__":
    from scipy.optimize import minimize
    P, q, A = 2.0 * sp.eye(2).tocsr(), np.array([-2.0, -5.0]), sp.csr_matrix([[1.0, 2.0]])
    low, high = np.array([-np.inf]), np.array([2.0])
    nearest = lambda soft: solve_qp(P, q, A, low, high, soft, band=1)
    print("nearest point to (1, 2.5) with x + 2y <= 2:", nearest(np.zeros(1)), "by hand: 0.2, 0.9")
    print("the same, if the limit may be broken      :", nearest(np.ones(1)), "by hand: 0.5, 1.5")
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(20):  # against another solver
        B, q, A = rng.normal(size=(4, 4)), rng.normal(size=4), rng.normal(size=(6, 4))
        P, high = B @ B.T + 0.1 * np.eye(4), rng.uniform(0.1, 1.0, 6)
        cost = lambda x: 0.5 * x @ P @ x + q @ x
        x = solve_qp(sp.csr_matrix(P), q, sp.csr_matrix(A), np.full(6, -np.inf), high, np.zeros(6), band=3)
        within = {"type": "ineq", "fun": lambda x: high - A @ x}
        other = minimize(cost, np.zeros(4), jac=lambda x: P @ x + q, constraints=within, method="SLSQP",
                         tol=1e-12)
        worst = max(worst, abs(cost(x) - other.fun))
    print("20 random problems, against SLSQP: cost off by", worst)
```

### Run it

```text
$ python3 step12_qp.py
nearest point to (1, 2.5) with x + 2y <= 2: [0.2 0.9] by hand: 0.2, 0.9
the same, if the limit may be broken      : [0.5 1.5] by hand: 0.5, 1.5
20 random problems, against SLSQP: cost off by 5.733036267940861e-11
```

Work the first two lines out by hand once. They are in the study guide, with the reason why a price of 1 is too low here and 1.6 would be enough.

### Easy to get wrong

- `band` too small: the system is then a different one, and the solver returns nonsense or `None`.
- Rows with an infinite bound have to go (`used`), or every product with them is infinite.
- The problem here has $\frac{1}{2}x^TPx$. The controllers have their cost without the half, so they pass `2.0 * P`.

**In the project:** `solve_qp` in `dual_catheter_multibranch_mpc.py`. The method is the same. Very rarely it goes round in circles close to the solution; the project's version then takes simpler steps, and returns the best point it has found. A general solver (OSQP) was tried too. It needs over 10,000 iterations on these problems, because the tip error weighs so much more than everything else.

## Step 13: One tip, and two ways to hold it from each place

**You write** the observation on which the whole project rests: one place for the tip, and all ways to hold it there.

### The idea

Put the magnet at some place, and fix the length of the outer catheter. Which direction of the dipole, and which length of the inner catheter, bring the tip to a wanted place? That is three unknowns (two angles, one length) for three equations. The Jacobian of step 8 is there, so Newton's method solves it in a few steps, if it starts close to an answer.

So where should it start, and how many answers are there? You could try random dipoles. There is something better: a formula.

**The natural shape.** Forget the external magnet for a moment. Take the beam whose tip is at the target because somebody *pushes* it there, with a small force across its end. All shapes that hold the tip at the same place look nearly like this one, so its slopes will do for all of them.

**What a dipole must do.** Now put the magnet back, with a dipole direction $d$ of length 1. In this shape, the slope of the energy is $g_0 - G d$: $g_0$ is what the beam, its weight and the push between the tips want, and $G d$ is what the magnet does. It is linear in $d$, because the field is. The beam gives way by $\delta u = H^{-1}(G d - g_0)$, and the tip moves by $S\,\delta u$. That must be nothing, except in the direction in which feeding the inner catheter moves the tip (nearly the direction of the beam's end). There, the feed can make up for it. This leaves two equations for the three numbers of $d$:

```math
A\,d = b, \qquad A = X G, \quad b = X g_0, \quad X = \begin{bmatrix} n_1^T \\ n_2^T \end{bmatrix} S H^{-1}
```

with $n_1$ and $n_2$ at a right angle to that direction.

**A line meets a sphere.** Two equations for three numbers are a straight line: its point closest to zero, $m_0 = A^+ b$, plus any multiple of the direction $n$ in which $A$ does nothing. But the magnet always has its full strength, so $|d| = 1$, and that is a sphere. A line meets a sphere twice:

```math
d = m_0 \pm \sqrt{1 - |m_0|^2}\; n \qquad (32)
```

This is worth a pause. $|m_0|$ is **the share of the dipole that holds the beam**. The rest of the dipole has to go somewhere without moving the tip, and there are exactly two directions for it, $+n$ and $-n$. One of them gives a field along the tip magnet: the pose that *pulls*. The other gives a field against it: the pose that *pushes*.

- $|m_0| < 1$: two ways to hold the tip from this place.
- $|m_0| > 1$: none. The magnet is too weak, or too far away.
- $|m_0| = 1$: both are the same pose. This is **the gate**. To get from pushing to pulling without letting go of the tip, the magnet has to pass a place where it can only just hold the beam.

![Left and middle: the two ways from one place. Right: the magnet is lifted off the head. It needs more and more of its dipole to hold the beam, the two ways come together, and at 98 % they are one. The estimate is not exact, or it would be 100 %.](figures/two_ways.svg)

**In balance is not stable.** Eq. 32 gives shapes in which all forces cancel. That can also be on a ridge of the energy. So each answer is only a start for Newton's method, which brings the tip exactly to the target and says whether the beam stays there.

### The code

*step13_hold.py, lines 1 to 41*

```python
"""Step 13. One place for the tip, and the two ways to hold it from each place of the magnet: the idea behind the
whole controller."""
import numpy as np

from step01_instrument import AXES, INNER, N, SOURCE, to_local, to_world
from step06_beam import NOMINAL, Beam
from step07_solve import solve
from step08_jacobian import add_slopes, slopes_of_gradient
from step09_stability import alignment, tip_stiffness
from step10_arm import POSTURE, joints_for
from step11_limits import HEAD, LEAST_RATIO


def hold_tip(place, dipole, L_inner, L_outer, target, u=None, model=NOMINAL, iterations=15):
    """Turns the dipole of a magnet at `place`, and feeds the inner catheter, until the inner tip is at
    `target` (all in the robot's frame): three unknowns, three equations, Newton's method. Returns (dipole,
    L_inner, beam), or None if it gets nowhere."""
    dipole, last = dipole / np.linalg.norm(dipole), np.inf
    for n in range(iterations):
        beam = solve(np.r_[place, SOURCE * dipole, L_inner, L_outer], u, model)
        if beam is None:
            return None
        u, miss = beam.u, target - beam.tips[0]
        size = np.abs(miss).max()
        if size < 1e-6:
            return dipole, L_inner, beam
        if n >= 4 and size > 0.5 * last:  # it is not getting there
            return None
        last = size
        J = add_slopes(beam).J[:3]
        across = np.linalg.svd(dipole[None])[2][1:].T  # the two directions in which a unit vector can turn
        A = np.column_stack([J[:, 3:6] @ (SOURCE * across), J[:, 6]])
        if np.linalg.cond(A / np.abs(A).max(axis=0)) > 1e10:
            return None
        step = np.linalg.solve(A, miss)
        step *= min(1.0, 0.25 / max(np.linalg.norm(step[:2]), 1e-12), 0.01 / max(abs(step[2]), 1e-12))
        dipole = dipole + across @ step[:2]
        dipole, L_inner = dipole / np.linalg.norm(dipole), L_inner + step[2]
        if not L_outer + 0.002 < L_inner < 0.150:
            return None
    return None
```

`across` holds two directions at a right angle to the dipole, in which it can turn. The loop gives up when the error does not halve any more. This is not a flaw: at some places there simply is no answer.

*step13_hold.py, lines 44 to 66*

```python
class NaturalShape:
    """The beam with its tip at `target` because a force pushes there, across the end of the beam, and with no
    external magnet. This is close to every shape that holds the tip there, so its slopes tell which dipoles
    can do it."""
    NOWHERE = np.r_[0.0, 0.0, 50.0, np.zeros(3)]  # for the external magnet: far away, and without strength

    def __init__(self, target, L_outer, model=NOMINAL):
        u, L_inner = np.zeros(3 * N), 1.02 * np.linalg.norm(target - model.p0)
        for _ in range(30):
            beam = Beam(u, np.r_[self.NOWHERE, L_inner, L_outer], model)
            S, along = beam.lever(beam.tips[0], INNER.node), slopes_of_gradient(beam)[1][:3, 6]
            # what the strains do: `free` if nothing pushes at the tip, and `soft` for each newton there
            H, miss = beam.hessian(), target - beam.tips[0]
            soft, free = np.linalg.solve(H, S.T), -np.linalg.solve(H, beam.gradient())
            # unknown: the force (3), and how far the catheter is fed. The force is across the end of the beam
            A = np.block([[S @ soft, along[:, None]], [along[None], np.zeros((1, 1))]])
            answer = np.linalg.solve(A, np.r_[miss - S @ free, 0.0])
            du = free + soft @ answer[:3]
            if np.abs(du).max() < 1e-6 and np.abs(miss).max() < 1e-8:
                break
            part = min(1.0, 8.0 / np.abs(du).max())
            u, L_inner = u + part * du, L_inner + part * answer[3]
        self.beam, self.S, self.H, self.along, self.g = beam, S, H, along, beam.gradient()
```

The natural shape is found by Newton's method as well. Unknown are the force at the tip, and how far the catheter is fed. The last row says that the force has no part in the direction of the feed: feeding does that job.

*step13_hold.py, lines 68 to 92*

```python
    def two_ways(self, place):
        """Eq. 32, for a magnet at `place`: how much of the dipole it takes to hold the beam in this shape. Then,
        for the dipole that pulls at the tip and for the one that pushes: its direction, the length of the inner
        catheter, and the strains."""
        beam, (L_inner, L_outer) = self.beam, self.beam.theta[6:]
        slope = lambda d: Beam(beam.u, np.r_[place, SOURCE * d, L_inner, L_outer], beam.model).gradient()
        G = np.column_stack([self.g - slope(d) for d in np.eye(3)])  # the slope is linear in the dipole d
        # the tip stays, across the end of the beam, if A d = b: two equations
        across = np.linalg.svd(self.along[None])[2][1:]
        X = across @ np.linalg.solve(self.H, self.S.T).T
        A, b = X @ G, X @ self.g
        m0, n = np.linalg.pinv(A) @ b, np.cross(A[0], A[1])  # the shortest solution, and what may be added
        share, n = np.linalg.norm(m0), n / np.linalg.norm(n)
        if share >= 1.0:  # the magnet is too weak. The best that it can do
            dipoles = [m0 / share]
        else:  # a line meets a sphere in two points
            dipoles = [m0 + np.sqrt(1.0 - share**2) * n, m0 - np.sqrt(1.0 - share**2) * n]
        ways = []
        for d in dipoles:
            du = np.linalg.solve(self.H, G @ d - self.g)
            feed = -self.along @ (self.S @ du) / (self.along @ self.along)
            ways.append((d, L_inner + feed, beam.u + du.reshape(N, 3)))
        # the one that pulls first: there the energy of the tip magnet in the field is lower
        energy = lambda d: Beam(beam.u, np.r_[place, SOURCE * d, L_inner, L_outer], beam.model).loads[0].energy
        return share, sorted(ways, key=lambda way: energy(way[0]))
```

`G` has one column for each axis of the dipole: the slope of the energy without the magnet, minus that with it. If the magnet is too weak, the function returns the one direction that comes closest.

*step13_hold.py, lines 95 to 110*

```python
def ways_to_hold(place, target, L_outer):
    """The share of the dipole that holds the beam, and the poses that pull and push, made exact. There is None
    in place of a pose that no stable beam can take."""
    share, ways = NaturalShape(target, L_outer).two_ways(place)
    return share, [hold_tip(place, d, L_inner, L_outer, target, u) for d, L_inner, u in ways]


def start_state(place, target, L_outer, pull=True):
    """z and the strains for the pose that pulls at the tip, or the one that pushes it, with the magnet at this
    place (forward, sideways, up)."""
    _, poses = ways_to_hold(to_world(place), to_world(target), L_outer)
    pose = poses[0 if pull else -1]
    if pose is None or pose[2].ratios[0] < LEAST_RATIO:
        raise ValueError("there is no such pose")
    q = joints_for(POSTURE, to_world(place), pose[0])
    return np.r_[q, pose[1], L_outer], pose[2].u
```

`start_state` gives the starting poses of all later steps.

*step13_hold.py, lines 113 to 150*

```python
if __name__ == "__main__":
    L_OUTER = 0.040
    past_the_crown = HEAD.touching([1, 0, 0])
    places = {"above the head": HEAD.touching([0, 0, 1]), "beside the head": HEAD.touching([0, 1, 0]),
              "past the crown, 60 mm lower": np.array([*past_the_crown[:2], -0.060])}
    # the tip dips by 15 mm
    way_down = [np.array([0.105 + 0.003 * f, 0.0, -0.015 * f]) for f in np.linspace(0, 1, 11)]

    def describe(dipole, beam):
        return (f"dipole {np.round(AXES @ dipole, 2)}, k {1e3 * tip_stiffness(beam)[0]:.1f} mN/m, "
                f"ratio {beam.ratios[0]:.2f}, alignment {alignment(beam):+.2f}")

    for name, place in places.items():
        share, poses = ways_to_hold(to_world(place), to_world(way_down[0]), L_OUTER)
        print(f"magnet {name}: {share:.0%} of its dipole holds the beam")
        for way, pose in zip(("pull", "push"), poses):
            if pose is None:
                print(f"   {way}: not stable")
                continue
            dipole, L_inner, beam = pose
            print(f"   {way}: {describe(dipole, beam)}")
            for target in way_down[1:]:  # the magnet stays where it is, and turns
                pose = hold_tip(to_world(place), dipole, L_inner, L_OUTER, to_world(target), beam.u)
                if pose is None:
                    print(f"      cannot follow the tip below {1e3 * to_local(beam.tips[0])[2]:.1f} mm")
                    break
                dipole, L_inner, beam = pose
            else:
                print(f"      15 mm lower: {describe(dipole, beam)}")

    print("another tip, 78 mm straight ahead, and a magnet above the head that is lifted off:")
    away = np.array([0.3, 0.0, 1.0])
    for lift in np.arange(0.0, 0.031, 0.005):
        place = HEAD.touching(away) + lift * away / np.linalg.norm(away)
        share, poses = ways_to_hold(to_world(place), to_world(np.array([0.078, 0.0, 0.0])), 0.060)
        told = [f"{way} " + ("-" if pose is None else f"{alignment(pose[2]):+.2f} (ratio {pose[2].ratios[0]:.2f})")
                for way, pose in zip(("pull", "push"), poses)]
        print(f"   {1e3 * lift:2.0f} mm: {share:4.0%} of the dipole; alignment: {', '.join(told)}")
```

### Run it

```text
$ python3 step13_hold.py
magnet above the head: 27% of its dipole holds the beam
   pull: dipole [-0.49 -0.   -0.87], k 9.6 mN/m, ratio 0.42, alignment +0.76
      15 mm lower: dipole [ 0.11 -0.   -0.99], k 6.8 mN/m, ratio 0.39, alignment +0.72
   push: not stable
magnet beside the head: 39% of its dipole holds the beam
   pull: not stable
   push: not stable
magnet past the crown, 60 mm lower: 38% of its dipole holds the beam
   pull: dipole [-0.23 -0.   -0.97], k 20.4 mN/m, ratio 0.78, alignment +0.79
      15 mm lower: dipole [ 0.69 -0.   -0.73], k 38.8 mN/m, ratio 0.91, alignment +0.99
   push: not stable
another tip, 78 mm straight ahead, and a magnet above the head that is lifted off:
    0 mm:  68% of the dipole; alignment: pull +0.88 (ratio 0.79), push +0.03 (ratio 0.56)
    5 mm:  77% of the dipole; alignment: pull +0.83 (ratio 0.78), push +0.17 (ratio 0.66)
   10 mm:  87% of the dipole; alignment: pull +0.76 (ratio 0.76), push +0.32 (ratio 0.72)
   15 mm:  98% of the dipole; alignment: pull +0.60 (ratio 0.74), push +0.60 (ratio 0.74)
   20 mm: 109% of the dipole; alignment: pull -
   25 mm: 122% of the dipole; alignment: pull -
   30 mm: 135% of the dipole; alignment: pull -
```

Read this output slowly, because the rest of the guide only automates it. In the first part, the tip has to dip by 15 mm.

- **Magnet above the head.** It takes 27 % of the dipole to hold the beam. Only the pose that pulls is stable, and it is a soft one. To push the tip down, the dipole turns nearly straight down, and only 39 % of the beam's own stiffness is left.
- **Magnet beside the head.** The formula has two answers, and neither of them is stable.
- **Magnet past the crown.** It pulls the tip down, and holds it nearly six times as firmly as the magnet above the head.

A controller that starts with the magnet above the head has to bring it past the crown *in time*, before the tip gets there. The Jacobian at the start does not say so.

The second part lifts the magnet off the head: the picture on the right in the figure above. At 0 mm there are two very different ways, at 15 mm both are the same, at 20 mm there is none.

**Why the external magnet has 50 mm.** With one of 30 mm the field at the same distance is less than a quarter, so the share is over four times as large. The project tried 29,760 combinations of a place on the head, a point on a path and an outer length. With 50 mm the magnet is too weak in 18 % of them, with 30 mm in 79 %.

### Easy to get wrong

- Restarting from a straight beam at every Newton step. Pass `u`, or the beam may settle in another shape halfway.
- The target must be further away than the outer catheter is long, or the inner one would have to be shorter than the outer.
- Taking the sign of the alignment for the way. Close to a gate, both ways have the same sign. Which of the two poses has the lower energy in the field is always clear.

**In the project:** `hold_tip` and `NaturalShape` in `dual_catheter_paths.py`. `dual_catheter_two_sheets.py` counts the ways for thousands of places, and compares the formula with random guesses: starting from its two answers finds 99 % of the poses that random starts find.

## Step 14: The path, and the state of the robot

**You write** two things that all controllers share: where the tip has to be at each moment, and everything there is to know about one state $z$.

### The idea

**The path** is a smooth curve through a few corners. The tip should start and stop gently, so the speed rises, stays constant, and falls, like a trapezoid. The place is the integral of that: a parabola, a straight line, a parabola. At the end, the tip is held for 4.8 s.

![Left: the timing of a path. Middle: what a tip error costs. Right: the times at which a plan has a stage (both in step 16).](figures/shapes_of_the_cost.svg)

**The state.** For a given $z$ and belief about the beam, one function computes the tip, $\ln k$, all margins, and the pose of the magnet, and a second one their slopes. The controllers only use these two functions, and never call the beam model themselves.

The two are separate for a reason. To see whether a step is any good you need the values only. The slopes are needed once it is accepted.

### The code

*step14_state.py, lines 1 to 23*

```python
"""Step 14. The path of the tip, and all that a controller wants to know about one state of the robot: values,
limits, and their slopes."""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from step01_instrument import to_world
from step06_beam import NOMINAL, Model
from step07_solve import solve
from step08_jacobian import add_slopes
from step09_stability import alignment, stability_slopes, tip_stiffness
from step10_arm import arm, theta_of, to_joints
from step11_limits import LEAST_RATIO, robot_margins

HOLD = 48  # steps for which the tip is held at the end of its path


def trapezoid(x, ramp=0.25):
    """Part of the way after the part x of the time: the speed rises, stays, and falls at the end."""
    top = 1.0 / (1.0 - ramp)  # the constant speed in the middle
    first, last = 0.5 * top * x**2 / ramp, 1.0 - 0.5 * top * (1.0 - x) ** 2 / ramp
    return np.where(x < ramp, first, np.where(x > 1.0 - ramp, last, top * (x - 0.5 * ramp)))
```

*step14_state.py, lines 26 to 49*

```python
@dataclass
class Path:
    """A smooth curve through corners (forward, sideways, up) in mm. The tip waits at its start for `wait` steps,
    travels in `steps` steps, and is held at the end."""
    corners: tuple
    steps: int = 192
    wait: int = 0

    def __post_init__(self):
        corners = 1e-3 * np.array(self.corners, float)
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
        self.curve = CubicSpline(chord, corners, bc_type="natural")(np.linspace(0, chord[-1], 4001))
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.curve, axis=0), axis=1))]
        way = np.r_[np.zeros(self.wait), trapezoid(np.linspace(0, 1, self.steps + 1)), np.ones(HOLD)]
        self.travelled, self.last = self.s[-1] * way, len(way) - 1  # the way at every step, and the last step
        # where the tip has to be at every step, in the robot's frame
        self.goals = to_world(self.at(self.travelled))

    def at(self, travelled):
        """The place after so many metres (forward, sideways, up)."""
        return np.column_stack([np.interp(travelled, self.s, self.curve[:, i]) for i in range(3)])

    def goal(self, step):
        return self.goals[np.minimum(step, len(self.goals) - 1)]
```

The spline gives a dense curve, and `s` its length up to each point. `at` finds the place after a given way, `goals` the place at every step.

*step14_state.py, lines 52 to 56*

```python
PATHS = {"down": Path(((105, 0, 0), (106, 0, -5), (107, 0, -10), (108, 0, -15))),
         "side branch": Path(((80, 0, 0), (90, 0, 2), (100, -6, 5), (105, -16, 7), (107, -28, 7))),
         "S-bend": Path(((78, 0, 0), (86, 7, 4), (94, 12, 10), (102, 4, 15), (108, -9, 15), (113, -20, 10))),
         "loop": Path(((82, 0, 0), (92, 8, 2), (98, 16, 10), (96, 14, 20), (100, 2, 25), (108, -10, 20),
                       (113, -14, 10)), steps=256)}
```

These paths are made up. The S-bend is the example of this guide.

*step14_state.py, lines 59 to 68*

```python
@dataclass
class Belief:
    """What the controller takes the beam to be. Step 20 changes it while the controller runs."""
    model: Model = NOMINAL
    # how much longer the two catheters are than the robot thinks, m
    feed: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # tip error that the model does not explain, m
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # the inner catheter may be softer than the model by this factor: keep a margin for that
    softer: float = 1.0
```

`Belief` is empty for now: the controller believes in the model as it is. In step 20 it gets another stiffness, a start of the beam that is turned, and an offset of the tip.

*step14_state.py, lines 71 to 93*

```python
BELIEF = Belief()
RATIO_UNIT = 0.01  # the stiffness ratio is counted in hundredths
MARGIN = 0.01  # stay this many units (0.05 mm) inside every limit: the QP takes them to be straight


@dataclass
class State:
    """The beam and the limits at one z. A limit holds while its margin is not negative. The last two margins
    are those of the stiffness ratio."""
    z: np.ndarray
    u: np.ndarray  # strains, to start the solver from at a state near this one
    beam: object
    tip: np.ndarray
    log_k: float  # of the tip stiffness in N/m, or 0 if it is above 1 N/m: firmer than that is no better
    margins: np.ndarray
    magnet: tuple  # its place and its frame
    alignment: float
    softer: float                 # that of the belief
    robot_slopes: np.ndarray      # of all margins but the last two
    magnet_slope: np.ndarray      # (6, 8): how the magnet moves and turns
    tip_slope: np.ndarray = None  # (3, 8), and so on: what `slopes` adds
    log_k_slope: np.ndarray = None
    margin_slopes: np.ndarray = None
```

*step14_state.py, lines 96 to 110*

```python
def look(z, u=None, belief=BELIEF) -> State | None:
    """None if the beam has no stable shape there."""
    if z[6] - z[7] < 2.5e-4:
        return None
    theta = theta_of(z) + np.r_[np.zeros(6), belief.feed]
    beam = solve(theta, u, belief.model)
    if beam is None:
        return None
    robot, robot_slopes = robot_margins(z)
    r, R, J = arm(z[:6])
    ratios = 1.0 - belief.softer * (1.0 - beam.ratios)  # the magnets take more from a softer beam
    margins = np.r_[robot - MARGIN, (ratios - LEAST_RATIO) / RATIO_UNIT]
    log_k = min(0.0, float(np.log(tip_stiffness(beam)[0])))
    return State(z, beam.u, beam, beam.tips[0] + belief.offset, log_k, margins, (r, R), alignment(beam),
                 belief.softer, robot_slopes, np.hstack([J, np.zeros((6, 2))]))
```

Three details in `look`:

- The limit $\rho \ge 0.5$ becomes a margin too, in units of 0.01.
- $\ln k$ is cut off at $k$ = 1 N/m. The cost punishes $(\ln k)^2$, so without the cut it would start to punish a beam that is held *too* firmly.
- All margins of the robot are made 0.05 mm smaller. A QP takes curved limits for straight ones, and this makes up for the difference.

*step14_state.py, lines 113 to 119*

```python
def slopes(state) -> State:
    """Adds how everything changes with z."""
    beam = add_slopes(state.beam)
    rows = to_joints(np.vstack([beam.J[:3], stability_slopes(beam)]), state.z)
    state.tip_slope, state.log_k_slope = rows[:3], rows[3] * (state.log_k < 0.0)
    state.margin_slopes = np.vstack([state.robot_slopes, state.softer * rows[4:] / RATIO_UNIT])
    return state
```

*step14_state.py, lines 122 to 143*

```python
if __name__ == "__main__":
    from time import perf_counter

    from step01_instrument import off
    from step11_limits import HEAD
    from step13_hold import start_state
    path = PATHS["S-bend"]
    speed = 1e4 * np.diff(path.travelled).max()
    print(f"S-bend: {1e3 * path.s[-1]:.0f} mm in {path.steps / 10:.1f} s; fastest {speed:.1f} mm/s")
    z, u = start_state(HEAD.touching([0.3, 0.0, 1.0]), path.at([0.0])[0], 0.060, pull=False)
    clock = perf_counter()
    state = slopes(look(z, u))
    print(f"one state with all slopes: {1e3 * (perf_counter() - clock):.0f} ms")
    measured = []
    for e in 1e-5 * np.eye(8):
        a, b = look(z + e, state.u), look(z - e, state.u)
        measured.append(np.r_[a.tip - b.tip, a.log_k - b.log_k, a.margins - b.margins] / 2e-5)
    measured = np.array(measured).T
    print(f"slopes off by: tip {off(state.tip_slope, measured[:3]):.0e}, ln k "
          f"{off(state.log_k_slope, measured[3]):.0e}, limits {off(state.margin_slopes, measured[4:]):.0e}")
    print(f"start: k {1e3 * np.exp(state.log_k):.1f} mN/m, alignment {state.alignment:+.2f}, "
          f"ratio {state.beam.ratios[0]:.2f}, z = {np.round(z, 3)}")
```

### Run it

```text
$ python3 step14_state.py
S-bend: 63 mm in 19.2 s; fastest 4.4 mm/s
one state with all slopes: 8 ms
slopes off by: tip 5e-07, ln k 7e-06, limits 1e-05
start: k 47.2 mN/m, alignment +0.03, ratio 0.56, z = [ 1.993 -0.825  0.818  1.57   1.552 -2.293  0.076  0.06 ]
```

The start of the example: the magnet stands above the head, in the pose that pushes. The weight of the rings takes so much of the dipole that the field is almost at a right angle to the tip magnet (alignment +0.03). The pose holds the tip quite firmly, at 47 mN/m, but nearly half of the beam's own stiffness is gone.

### Easy to get wrong

- A state for which the beam finds no shape is `None`. Every caller has to expect that.
- `goal(step)` may be asked for steps after the end of the path. It then returns the last point.

**In the project:** `TipPath` in `dual_catheter_paths.py`; `Belief`, `Stage`, `solve_stage`, `add_slopes` and `evaluate` in `dual_catheter_multisolution_mpc.py`.

## Step 15: Linear controllers, and the closed loop

**You write** three controllers, the last safety check in front of the robot, the simulated beam, and the loop that connects them.

### The idea

**Linear MPC.** At every step, take the slopes at the present state, and pretend that they hold for the next 15 steps. Let $x_j$ be the change of $z$ from now to stage $j$. Then the tip will be at $y + J x_j$, and the best changes solve one QP:

```math
\min_{x_1 \ldots x_M} \sum_{j=1}^{M} \Big( w_j\,|y + J x_j - y^*_j|^2 + |v_j|^2 + 4\,|v_j - v_{j-1}|^2 + 0.002\,(\ln k + g^T x_j)^2 \Big), \qquad v_j = x_j - x_{j-1} \qquad (22)
```

The limits are linear too: margin + slope · $x_j \ge 0$ for each one, and $|v_j|$ below the speed limit. Only the first step is carried out. Then the robot moves, and everything starts again from the new state. This is what makes it feedback, although each QP is only a prediction.

**Three controllers in one.** With one stage instead of 15, Eq. 22 is the inverse Jacobian: move so that the tip gets to the next goal, with as little motion as possible. The last term, with $g$ the slope of $\ln k$, and the limit on $\rho$ make the difference between the other two.

**The price of a tip error** is its square, but only up to 0.5 mm. Beyond, it grows in proportion. Otherwise a large error, for example after a snap, would drown everything else in the QP. A QP can only do squares, so the weight is lowered instead: `pull` returns $\min(1, e_0/e)$, which gives the right slope at the present error.

**The last check.** `allowed` stands between controller and robot. It uses the geometry of the robot only, not the beam, so it holds even when the model is wrong. A command that would break a limit is bent along that limit, and cut short if that is not enough.

**The beam that is controlled** follows the robot in small steps, and always from the shape that it has. If the tip moves by more than 1 mm within 1/100 of a step, that is a snap.

### The code

*step15_linear.py, lines 1 to 28*

```python
"""Step 15. The closed loop, and three controllers that follow the slopes of the model at the present state:

    inverse Jacobian         LinearController(path, horizon=1)
    linear MPC               LinearController(path, horizon=15)
    linear MPC, stability    LinearController(path, horizon=15, stable=True)
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from step01_instrument import LIGHT
from step07_solve import solve
from step09_stability import alignment, tip_stiffness
from step10_arm import arm, theta_of
from step11_limits import HEAD, MAGNET_STEP, STEP, Z_MAX, Z_MIN, robot_margins
from step12_qp import solve_qp
from step14_state import BELIEF, PATHS, look, slopes

# weights: tip error^2 (m), change of z^2, change of that^2, (ln k)^2
W_TRACK, W_SPEED, W_RATE, W_STABLE = 4e6, 1.0, 4.0, 0.002
KNEE = 5e-4  # m: up to here a tip error counts with its square, beyond in proportion
PRICE_ROBOT, PRICE_RATIO = 1000.0, 1.0  # for breaking a limit, by unit


def pull(miss):
    """Weight for tip errors `miss` (n, 3): 1 up to the knee, and less beyond, so that the cost only grows in
    proportion there."""
    return np.minimum(1.0, KNEE / np.maximum(np.linalg.norm(miss, axis=1), 1e-12))
```

*step15_linear.py, lines 31 to 53*

```python
class LinearController:
    """Takes the tip to move by J dz over the whole horizon."""

    def __init__(self, path, horizon=15, stable=False):
        self.path, self.horizon, self.stable, self.v_last = path, horizon, stable, np.zeros(8)

    def step(self, now, z, u, belief=BELIEF):
        """The change of z for the next step."""
        state = look(z, u, belief)
        if state is None:  # the model has no stable shape here: stand still
            self.v_last = np.zeros(8)
            return self.v_last
        state, M = slopes(state), self.horizon
        # Unknown: x, the changes of z from now to each of the M stages, in units of STEP
        back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1], shape=(M, M))  # stage j minus stage j - 1
        V = sp.kron(back, sp.diags(STEP)).tocsr()  # x -> the speed v at every stage
        J, miss = state.tip_slope * STEP, state.tip - self.path.goal(now + 1 + np.arange(M))
        weight = W_TRACK * pull(miss)
        P = sp.kron(sp.diags(weight), J.T @ J) + W_SPEED * V.T @ V
        q = (weight[:, None] * miss @ J).reshape(-1)
        if M > 1:  # an MPC also avoids sudden changes of the speed
            A = sp.kron(back, sp.eye(8)) @ V
            P, q = P + W_RATE * A.T @ A, q + W_RATE * A.T @ np.r_[-self.v_last, np.zeros(8 * (M - 1))]
```

The unknowns are the changes *from now* to each stage. `back` is the matrix that subtracts neighbours: multiplied by the changes it gives the speeds, and once more, the changes of the speeds. `sp.kron` repeats an 8 × 8 pattern for every stage.

*step15_linear.py, lines 54 to 75*

```python
        margins, rows = state.margins, state.margin_slopes * STEP
        prices = np.r_[np.full(len(margins) - 2, PRICE_ROBOT), PRICE_RATIO, PRICE_RATIO]
        if self.stable:  # raise ln k along its slope
            g = state.log_k_slope * STEP
            P = P + sp.kron(sp.eye(M), W_STABLE * np.outer(g, g))
            q = q + np.tile(W_STABLE * state.log_k * g, M)
        else:  # it does not know about stability
            margins, rows, prices = margins[:-2], rows[:-2], prices[:-2]
        # Hard limits: the speeds, and the range of z
        hard = sp.vstack([sp.kron(back, sp.eye(8)), sp.eye(8 * M)])
        # Soft limits, times their prices: the speed of the magnet, and all others
        turning = PRICE_ROBOT * state.magnet_slope * STEP / MAGNET_STEP[:, None]
        soft = sp.vstack([sp.kron(back, sp.csr_matrix(turning)),
                          sp.kron(sp.eye(M), sp.csr_matrix(prices[:, None] * rows))])
        one, turn = np.ones(8 * M), np.full(6 * M, PRICE_ROBOT)
        room = lambda bound: np.tile((bound - z) / STEP, M)
        x = solve_qp(sp.csr_matrix(2.0 * P), 2.0 * q, sp.vstack([hard, soft]).tocsr(),
                     np.r_[-one, room(Z_MIN), -turn, np.tile(-prices * margins, M)],
                     np.r_[one, room(Z_MAX), turn, np.full(M * len(margins), np.inf)],
                     np.r_[np.zeros(16 * M), np.ones(6 * M + M * len(margins))], band=23)
        self.v_last = np.zeros(8) if x is None else np.clip(x[:8], -1.0, 1.0) * STEP
        return self.v_last
```

*step15_linear.py, lines 78 to 105*

```python
def allowed(z, v):
    """The state to which a command v takes the robot. A command that would break a limit is bent along that
    limit and, if this is not enough, cut short. Nothing here depends on the beam: the robot stays within its
    limits even if the model is wrong."""
    r0, R0, _ = arm(z[:6])
    least = np.minimum(robot_margins(z)[0], 0.0)  # where it is too close already, it may only move away

    def fine(new):
        r, R, _ = arm(new[:6])
        moved = np.r_[r - r0, Rotation.from_matrix(R @ R0.T).as_rotvec()] / MAGNET_STEP
        return np.abs(moved).max() < 1.001 and np.all(robot_margins(new)[0] > least - 1e-6)

    new = np.clip(z + np.clip(v, -STEP, STEP), Z_MIN, Z_MAX)
    for _ in range(5):
        margins, rows = robot_margins(new)
        short = least - margins
        if short.max() < 1e-6:
            break
        over = short > -0.01
        wanted = np.maximum(short[over] + 1e-4, 0.0)
        new = np.clip(new + STEP * np.linalg.lstsq(rows[over] * STEP, wanted, rcond=1e-6)[0], Z_MIN, Z_MAX)
    if fine(new):
        return new
    low, high = 0.0, 1.0
    for _ in range(12):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if fine(z + middle * (new - z)) else (low, middle)
    return z + low * (new - z)
```

*step15_linear.py, lines 108 to 145*

```python
SNAP = 0.001  # m: a tip that moves further than this within 1/100 of a step has snapped


class RealBeam:
    """The beam that is controlled. It follows the robot in small steps, so it always slides into the next
    stable shape, as a real one does."""

    def __init__(self, z, u, truth=BELIEF):
        """`truth`: what this beam is really like. Here that is just what the controller believes; step 20
        makes the two differ."""
        self.truth, self.z, self.beam, self.jumps = truth, z, None, []
        self.beam = self.settle(z, u)

    def move(self, z_new):
        def follow(a, b, parts):
            biggest = 0.0
            for f in np.arange(1, parts + 1) / parts:
                new = self.settle(a + f * (b - a), self.beam.u)
                biggest, self.beam = max(biggest, np.linalg.norm(new.tips[0] - self.beam.tips[0])), new
            return biggest

        for part in range(5):
            a, b = (self.z + f / 5 * (z_new - self.z) for f in (part, part + 1))
            before = self.beam
            if follow(a, b, 1) > SNAP:  # a snap, or only a fast move? Look closer
                self.beam = before
                jump = follow(a, b, 20)
                if jump > SNAP:
                    self.jumps.append(jump)
        self.z = z_new

    def settle(self, z, u):
        rng, theta = np.random.default_rng(0), theta_of(z) + np.r_[np.zeros(6), self.truth.feed]
        for push in (0.0, 1e-2, 1.0, 10.0):  # balanced on a ridge: a small push decides
            beam = solve(theta, u + push * rng.normal(size=u.shape), self.truth.model, max_iter=1000)
            if beam is not None:
                return beam
        raise RuntimeError("the beam has no stable shape")
```

`move` first goes a fifth of the step at a time. If the tip moves suspiciously far, it goes back and repeats that part in 20 smaller steps. A fast but smooth motion gets smaller with the step size; a snap does not.

*step15_linear.py, lines 148 to 168*

```python
def run(controller, path, real, measure=None):
    """The closed loop until the end of the hold. `measure(now, real)` can change what the controller believes
    (step 20)."""
    log = []
    for now in range(path.last + 1):
        b = real.beam
        log.append(dict(z=real.z, u=b.u, tip=b.tips[0], error=np.linalg.norm(b.tips[0] - path.goal(now)),
                        k=tip_stiffness(b)[0], ratio=b.ratios[0], alignment=alignment(b), beam=b.p,
                        magnet=arm(real.z[:6])[0]))
        if now < path.last:
            u, belief = (b.u, BELIEF) if measure is None else measure(now, real)
            real.move(allowed(real.z, controller.step(now, real.z, u, belief)))
    return {**{name: np.array([entry[name] for entry in log]) for name in log[0]}, "jumps": real.jumps}


def summary(log):
    error = 1e3 * log["error"][16:]  # after the first moments, in which the tip has to find the path
    snaps = f"; {len(log['jumps'])} SNAPS of up to {1e3 * max(log['jumps']):.0f} mm" if log["jumps"] else ""
    return (f"tip error up to {error.max():.2f} mm, in the end {error[-1]:.2f} mm; in the end k "
            f"{1e3 * log['k'][-1]:.1f} mN/m, alignment {log['alignment'][-1]:+.2f}; lowest ratio "
            f"{log['ratio'].min():.2f}{snaps}")
```

*step15_linear.py, lines 171 to 189*

```python
def example():
    """The path and the start that the next steps share, with the magnet above the head: the S-bend, in the pose that
    pushes. With LIGHT=1 (step 1) it is the side branch, in the pose that pulls."""
    from step13_hold import start_state
    path = PATHS["side branch" if LIGHT else "S-bend"]
    return path, *start_state(HEAD.touching([0.3, 0.0, 1.0]), path.at([0.0])[0], 0.060, pull=LIGHT)


def try_out(name, options):
    path, z, u = example()
    return f"{name}: {summary(run(LinearController(path, **options), path, RealBeam(z, u)))}"


if __name__ == "__main__":
    from multiprocessing import Pool
    kinds = [("inverse Jacobian", {"horizon": 1}), ("linear MPC", {}),
             ("linear MPC, stability", {"stable": True})]
    with Pool(3) as pool:  # side by side, because each run takes some seconds
        print(*pool.starmap(try_out, kinds), sep="\n")
```

### Run it

```text
$ python3 step15_linear.py
inverse Jacobian: tip error up to 47.58 mm, in the end 0.00 mm; in the end k 2.7 mN/m, alignment +0.59; lowest ratio 0.01; 52 SNAPS of up to 51 mm
linear MPC: tip error up to 55.43 mm, in the end 0.00 mm; in the end k 4.5 mN/m, alignment +0.77; lowest ratio 0.01; 16 SNAPS of up to 53 mm
linear MPC, stability: tip error up to 0.14 mm, in the end 0.02 mm; in the end k 82.0 mN/m, alignment +1.00; lowest ratio 0.56
```

This is the first main result. Nothing in the cost of the first two controllers tells them what is coming. After 4 s the stiffness ratio has fallen to 0.01, and the tip snaps by up to 5 cm, again and again. In the end both are back on the path, by luck, and hold the tip at 3 and 5 mN/m. The third one sees $\rho$ fall and turns the magnet away from the snap, from the pose that pushes into one that pulls. It ends at 82 mN/m, thirty times as firm as the first.

![The first moments of the third controller. At every moment there are two ways to hold the tip from where the magnet is (step 13). The robot starts in the one that pushes. After 0.8 s the two are the same, and it goes on in the one that pulls. That is the gate.](figures/through_the_gate.svg)

### The other scene

Is it enough, then, to know about stability? Run the same file with `LIGHT=1`. It takes the smaller magnet and rings without weight (step 1), and the side branch as the path. The start is as good as it gets: the magnet above the head pulls, and holds the tip at 71 mN/m. (`COMPILED=1` needs step 21. Without it, the same takes about a minute.)

```text
$ LIGHT=1 COMPILED=1 python3 step15_linear.py
inverse Jacobian: tip error up to 0.00 mm, in the end 0.00 mm; in the end k 26.1 mN/m, alignment +0.80; lowest ratio 0.64
linear MPC: tip error up to 0.01 mm, in the end 0.00 mm; in the end k 26.4 mN/m, alignment +0.80; lowest ratio 0.65
linear MPC, stability: tip error up to 24.05 mm, in the end 24.00 mm; in the end k 23.7 mN/m, alignment -0.22; lowest ratio 0.43
```

Now it is the other way round. The first two follow without trouble, if softly. The third one, which knows about stability, loses the tip by 24 mm. Print its lengths, and you see why. Within 1.6 s it feeds the outer catheter from 60 to 75 mm, until that ends right behind the inner tip. This makes the hold firmer, and that is what it was told to do. But then the tip is as stiff as the outer tube, and this magnet cannot bend it into the branch any more. The controller has walked into a dead end, one small improvement after the other. (The first two do the opposite. They pull the outer catheter back, which makes the tip soft and easy to bend.)

To avoid that, a controller has to look at the whole path before it starts. That is what the next three steps are for.

**Try it:** set `W_STABLE` to 0.001, half its value. In the light scene the third controller now finds its way, and ends at 74 mN/m. So is it just a question of tuning? You can only tell afterwards, and for each path anew. The project tried four other weights from all of its 100 starts (study guide, chapter 35).

### Easy to get wrong

- Units: the unknowns are in parts of `STEP`. Every slope has to be multiplied by `STEP` before it goes into the QP.
- The change of speed at the first stage is measured against the *last command* (`v_last`). Without it the commands jitter.
- Do not test the controllers on a beam that is solved from a straight line at every step. It would jump out of a bad shape for free, and you would never see a snap.

**In the project:** `LinearController`, `allowed`, `Beam` and `simulate` in `dual_catheter_multisolution_mpc.py`.

## Step 16: A plan over the whole path

**You write** an optimiser that improves a whole motion at once, and the nonlinear MPC that follows its result. This is the longest step.

### The idea

A linear controller uses the slopes of the present state for its whole horizon. A **plan** has a state of its own at every stage, each with its own beam, stiffness, margins and slopes. **SQP** (sequential quadratic programming) improves all stages together, again and again:

1. Take the slopes at every stage.
2. Solve one QP for the best change of all stages at once.
3. Solve the beam at the changed states, and compute the real cost, Eq. 19.
4. If it fell, keep the change. If not, try again with a smaller one.

In every round the QP is

```math
\min_x \sum_j \Delta_j\Big(4\cdot 10^6\, w_j\,|e_j + J_j x_j|^2 + 0.004\,\ln k_j\; g_j^T x_j + \tfrac{1}{2}x_j^T B_j x_j\Big) + \text{motion}, \qquad |x_j| \le \text{trust} \qquad (23)
```

with $x_j$ the change of stage $j$, $e_j$ its tip error, $J_j$ and $g_j$ the slopes of tip and $\ln k$ there, and $w_j$ the weight from `pull`. Seven ideas make this work in practice.

**Few stages.** The plan reaches to the end of the hold, 240 steps ahead. It has a stage at each of the next 6 steps, then every 8 steps, then every 16: 25 in all (right part of the figure in step 14). The far ones lie at multiples of 16 steps, so they stay the same as time goes on, and their beams need not be solved again.

**A trust box.** Slopes are only right close by. So no input may change by more than `trust` in one round. If the real cost falls as the QP said, the box grows, otherwise it shrinks.

**Learnt curvature.** The QP takes the tip and $\ln k$ to be straight lines. But when all eight inputs move while the tip stays on its path, the first thing that goes wrong is the curvature. $B_j$ learns it from how the slopes changed in the last rounds (the BFGS formula). Without it, only very short steps work.

**First loose, then tight.** An error of 0.5 mm costs 1 per step, a soft hold of 3 mN/m only 0.07. So with the full weight on the tip error, a new plan can only creep along the path: every step that lets the tip slip a little looks bad. A plan therefore starts with 1 % of that weight, finds its way, and then gets the full weight.

![The cost of one plan during SQP, at the full weight, against the QPs solved. The low weight at the beginning gets to the good region sooner. The learnt curvature decides how good the plan gets in the end.](figures/sqp.svg)

**First cheap, then expensive limits.** For the same reason, breaking a limit of the robot costs little at first. If the finished plan still breaks one, the price goes up to 1000, which nothing can pay.

**A final test.** The stages of a plan are up to 1.6 s apart, and the beam could snap in between. `usable` walks through the whole plan in small steps, with a beam that follows, and rejects the plan if the tip ends up anywhere else.

**Following the plan.** The MPC does one round of SQP in every step of 0.1 s, and sends the first change of the plan to the robot. The plan from the last step is an excellent starting point, so one round is enough.

### The code

*step16_plan.py, lines 1 to 37*

```python
"""Step 16. A plan over the whole path, made by SQP (sequential quadratic programming): take the slopes at
every stage of the plan, solve a QP for the best change of all stages, keep the change if the real cost
falls, and repeat. And the MPC that follows such a plan."""
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from step10_arm import arm
from step11_limits import MAGNET_STEP, STEP, Z_MAX, Z_MIN
from step12_qp import solve_qp
from step14_state import BELIEF, Path, look, slopes
from step15_linear import (KNEE, PRICE_RATIO, W_RATE, W_SPEED, W_STABLE, W_TRACK, LinearController, RealBeam,
                           pull, run)

END_WEIGHT = 24  # the last stage counts for this many steps more: for the time after the plan
PRICES = 1.0, 1000.0  # for breaking a limit of the robot: a low one, and one that no plan can pay
LOOSE = 0.01  # part of the weight of the tip error with which a new plan begins
KEPT = 0.05  # units (of 5 mm, or of one step) by which a plan may break them, in all


@dataclass
class Plan:
    path: Path
    times: np.ndarray  # the steps at which it has a stage
    states: list       # and the robot and the beam there
    name: str = "local plan"
    bends: list = None  # what was learnt about the curvature at each stage
    trust: float = 1.0  # most change of a stage in one iteration, in units of STEP
    price: float = PRICES[0]
    tight: float = 1.0  # the weight of the tip error is this times W_TRACK
    cost: float = np.inf
    parts: dict = field(default_factory=dict)

    def __post_init__(self):
        self.bends = self.bends or [None] * len(self.states)
```

A `Plan` is a list of states with their times. The other fields are the memory of SQP: learnt curvature, trust, price and weight.

*step16_plan.py, lines 40 to 63*

```python
def stage_times(path, now):
    """Every one of the next 6 steps, then every 8th up to 64 steps ahead, and then every 16th until the
    end of the hold."""
    end = 16 * int(np.ceil(max(path.last, now + 16) / 16))
    later = np.arange(now + 7, end + 1)
    return np.r_[now + np.arange(1, 7), later[(later % 16 == 0) | (later % 8 == 0) & (later <= now + 64)]]


def travel(states, z):
    """How far the magnet moves and turns on the way to each stage (M, 6), in units of its limits for one
    step."""
    poses = [arm(z[:6])[:2], *(s.magnet for s in states)]
    way = lambda a, b: np.r_[b[0] - a[0], Rotation.from_matrix(b[1] @ a[1].T).as_rotvec()]
    return np.array([way(a, b) for a, b in zip(poses, poses[1:])]) / MAGNET_STEP


def within_speed(Z, z, dt):
    """The motion through the stages Z (M, 8), dt steps apart, starting at z, held back wherever it is faster
    than the robot."""
    out = []
    for new, steps in zip(Z, dt):
        z = z + np.clip(new - z, -steps * STEP, steps * STEP)
        out.append(z)
    return np.array(out)
```

*step16_plan.py, lines 66 to 82*

```python
def cost_of(plan, states, now, z, v_last):
    """What a plan with these states costs, and the parts of it."""
    if any(s is None for s in states):  # the beam has no stable shape at some stage
        return np.inf, {}
    dt = np.diff(np.r_[now, plan.times]).astype(float)
    weight = dt + END_WEIGHT * (plan.times == plan.times[-1])
    v = np.diff(np.vstack([z, *(s.z for s in states)]), axis=0) / dt[:, None]
    miss = np.linalg.norm(np.array([s.tip for s in states]) - plan.path.goal(plan.times), axis=1)
    small = np.minimum(miss, KNEE)
    broken = np.maximum(-np.array([s.margins for s in states]), 0.0)
    robot = broken[:, :-2].sum() + np.maximum(np.abs(travel(states, z)) - dt[:, None], 0.0).sum()
    changes = np.diff(np.vstack([v_last, v]), axis=0)
    parts = {"tracking": plan.tight * W_TRACK * weight @ (small * (2.0 * miss - small)),
             "stability": W_STABLE * weight @ np.array([s.log_k**2 for s in states]),
             "motion": W_SPEED * dt @ np.sum(v**2, axis=1) + W_RATE * np.sum(changes**2),
             "limits": PRICE_RATIO * broken[:, -2:].sum() + plan.price * robot}
    return sum(parts.values()), {**parts, "robot": robot}
```

`cost_of` is the judge: the real cost, with the real beam at every stage. It returns its parts as well, because "why does this plan cost so much?" is the question you will ask most often. The last stage counts for 24 steps more. It stands for the time after the plan, and so the plan also cares about how the tip is held in the end.

*step16_plan.py, lines 85 to 110*

```python
def diagonal(blocks):
    return sp.block_diag([sp.csr_matrix(block) for block in blocks])


def best_change(plan, now, z, v_last):
    """The change of every stage (M, 8) that costs least if all curves are straight, and by how much the cost
    should then fall."""
    states, M = plan.states, len(plan.states)
    dt = np.diff(np.r_[now, plan.times]).astype(float)
    weight = dt + END_WEIGHT * (np.arange(M) == M - 1)
    Z = np.array([s.z for s in states])
    v = np.diff(np.vstack([z, Z]), axis=0) / dt[:, None]
    miss = np.array([s.tip for s in states]) - plan.path.goal(plan.times)
    # Unknown: x, the changes of all stages, in units of STEP
    back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1], shape=(M, M))
    V = sp.kron(sp.diags(1.0 / dt) @ back, sp.diags(STEP)).tocsr()  # x -> changes of the speeds
    A = sp.kron(back, sp.eye(8)) @ V  # x -> changes of the changes of speed
    VW = V.T @ sp.diags(np.repeat(W_SPEED * dt, 8))
    q = VW @ v.reshape(-1) + W_RATE * A.T @ (v - np.vstack([v_last, v[:-1]])).reshape(-1)
    blocks, force = [], plan.tight * W_TRACK * weight * pull(miss)
    for j, (s, bend) in enumerate(zip(states, plan.bends)):
        J, g = s.tip_slope * STEP, s.log_k_slope * STEP
        bent = W_STABLE * np.outer(g, g) if bend is None else 0.5 * bend
        blocks.append(force[j] * J.T @ J + weight[j] * bent)
        q[8 * j:8 * j + 8] += force[j] * miss[j] @ J + weight[j] * W_STABLE * s.log_k * g
    P = (VW @ V + W_RATE * A.T @ A + diagonal(blocks)).tocsr()
```

This is Eq. 22 again, but with each stage's own slopes, and with unequal times between the stages.

*step16_plan.py, lines 111 to 130*

```python
    # Hard limits: the speeds, then the range of z together with the trust box
    hard = sp.vstack([sp.kron(back, sp.eye(8)), sp.eye(8 * M)])
    gone, speed = (np.diff(np.vstack([z, Z]), axis=0) / STEP).reshape(-1), np.repeat(dt, 8)
    room = lambda bound: ((bound - Z) / STEP).reshape(-1)
    least = np.r_[-speed - gone, np.maximum(-plan.trust, room(Z_MIN))]
    most = np.r_[speed - gone, np.minimum(plan.trust, room(Z_MAX))]
    # Soft limits, times their prices: the speed of the magnet, and all others
    prices = np.r_[np.full(len(states[0].margins) - 2, plan.price), PRICE_RATIO, PRICE_RATIO]
    turning = diagonal([plan.price * s.magnet_slope * STEP / MAGNET_STEP[:, None] for s in states])
    others = diagonal([prices[:, None] * s.margin_slopes * STEP for s in states])
    soft = sp.vstack([sp.kron(back, sp.eye(6)) @ turning, others]).tocsr()
    gone, speed = plan.price * travel(states, z).reshape(-1), plan.price * np.repeat(dt, 6)
    low = np.r_[-speed - gone, np.concatenate([-prices * s.margins for s in states])]
    high = np.r_[speed - gone, np.full(M * len(prices), np.inf)]
    x = solve_qp(2.0 * P, 2.0 * q, sp.vstack([hard, soft]).tocsr(), np.r_[least, low], np.r_[most, high],
                 np.r_[np.zeros(16 * M), np.ones(len(low))], band=23)
    if x is None:
        return None, 0.0
    broken = lambda rows: np.sum(np.maximum(low - rows, 0.0) + np.maximum(rows - high, 0.0))
    return x.reshape(M, 8) * STEP, broken(np.zeros(len(low))) - broken(soft @ x) - x @ (P @ x) - 2.0 * q @ x
```

`gone` is the way that the plan covers already. A limit on the speed of the new plan is a limit on the change, minus what is gone. The function also returns by how much the cost should fall if all lines were straight. `improve` compares this with what really happens.

*step16_plan.py, lines 133 to 148*

```python
def learn_bend(bend, old, new, miss, tight, trusted):
    """How the slope of (stability term + tracking term) changes with z at one stage, from the slopes
    before and after a step: a damped BFGS update. Without it the QP takes the curves to be straight, and
    only very short steps work."""
    force = 2.0 * tight * W_TRACK * miss * min(1.0, KNEE / max(np.linalg.norm(miss), 1e-12))
    slope = lambda s: (2.0 * W_STABLE * s.log_k * s.log_k_slope + force @ s.tip_slope) * STEP
    x, y = (new.z - old.z) / STEP, slope(new) - slope(old)
    B = None if bend is None else trusted * bend
    if np.linalg.norm(x) < 3e-3:
        return B
    if B is None:
        B = max(x @ y / (x @ x), 0.1 * np.linalg.norm(y) / np.linalg.norm(x)) * np.eye(8)
    Bx = B @ x
    if x @ y < 0.2 * x @ Bx:  # keeps B positive definite, so that the QP has one solution
        y = Bx + 0.8 * x @ Bx / (x @ Bx - x @ y) * (y - Bx)
    return B - np.outer(Bx, Bx) / (x @ Bx) + np.outer(y, y) / (x @ y)
```

$x$ is the last change, $y$ how the slope changed with it. After the update, $Bx = y$: the curvature explains what was just seen. Eq. 24:

```math
B \leftarrow B - \frac{Bx\,(Bx)^T}{x^T B x} + \frac{y\,y^T}{x^T y} \qquad (24)
```

The damping before it makes sure that $x^Ty > 0$. Otherwise $B$ could curve downwards, and the QP would have no lowest point.

*step16_plan.py, lines 151 to 177*

```python
def improve(plan, now, z, v_last, iterations=1, attempts=6, belief=BELIEF):
    """SQP iterations. A step is taken only if the real cost falls. If it does not, the next one is
    shorter."""
    plan = replace(plan)
    plan.cost, plan.parts = cost_of(plan, plan.states, now, z, v_last)
    done, left = 0, attempts * iterations
    while done < iterations and left and np.isfinite(plan.cost):
        left -= 1
        change, expected = best_change(plan, now, z, v_last)
        if change is not None and expected < 2e-5 * plan.cost:  # nothing more to gain
            break
        cost = np.inf
        if change is not None:
            states = [look(s.z + d, s.u, belief) for s, d in zip(plan.states, change)]
            cost, parts = cost_of(plan, states, now, z, v_last)
        if not cost < plan.cost:
            plan.trust = max(0.35 * plan.trust, 0.01)
            continue
        good = (plan.cost - cost) / expected  # 1 if the QP was right about the gain
        miss = np.array([s.tip for s in states]) - plan.path.goal(plan.times)
        states = [slopes(s) for s in states]
        both = zip(plan.bends, plan.states, states, miss)
        plan.bends = [learn_bend(*stage, plan.tight, np.clip(2.0 - good, 0.25, 1.0)) for stage in both]
        change = 2.0 if good > 0.5 else 0.5 if good < 0.1 else 1.0
        plan.trust = float(np.clip(change * plan.trust, 0.01, 4.0))
        plan.states, plan.cost, plan.parts, done = states, cost, parts, done + 1
    return plan
```

*step16_plan.py, lines 180 to 194*

```python
def settle(plan, now, z, v_last, iterations=200, belief=BELIEF):
    """SQP until 8 iterations gain little. First with a low weight on the tip error: near a curved path only
    short steps keep the tip on it, and a new plan has a long way to go. Then with the full weight; and if the
    plan still breaks a limit of the robot, at the high price."""
    rounds = (LOOSE, PRICES[0], 0.02), (1.0, PRICES[0], 0.005), (1.0, PRICES[1], 0.005)
    for plan.tight, plan.price, gain in rounds:
        plan.bends, plan.trust, before = [None] * len(plan.states), 1.0, np.inf
        for _ in range(iterations // 8):
            plan = improve(plan, now, z, v_last, 8, 6, belief)
            if not plan.cost < (1.0 - gain) * before:
                break
            before = plan.cost
        if not np.isfinite(plan.cost) or plan.tight == 1.0 and plan.parts["robot"] < KEPT:
            break
    return plan
```

*step16_plan.py, lines 197 to 209*

```python
def usable(plan, belief=BELIEF):
    """Whether the plan keeps all limits, and the beam really takes these shapes when it goes through the plan
    in small steps."""
    if not np.isfinite(plan.cost) or plan.parts["limits"] > max(1.0, plan.price) * KEPT:
        return False
    beam, z = RealBeam(plan.states[0].z, plan.states[0].u, belief), plan.states[0].z
    for state, steps in zip(plan.states[1:], np.diff(plan.times)):
        for part in np.arange(1, steps + 1) / steps:
            beam.move(z + part * (state.z - z))
        z = state.z
        if beam.jumps or np.linalg.norm(beam.beam.tips[0] + belief.offset - state.tip) > 1e-4:
            return False
    return True
```

`settle` runs through three rounds, each until 8 iterations gain less than 2 % (then 0.5 %): loose, tight, and tight with the high price. It stops after the second if no limit of the robot is broken.

*step16_plan.py, lines 212 to 223*

```python
def plan_from(path, motion, strains, name):
    """A plan from z at every step (n, 8), with strains to start the beam solver from. None if the beam has no
    stable shape at some stage."""
    times = stage_times(path, 0)
    states = [look(motion[i], strains[i]) for i in np.minimum(times, len(motion) - 1)]
    return None if any(s is None for s in states) else Plan(path, times, [slopes(s) for s in states], name)


def local_plan(path, z, u):
    """The plan that SQP finds from what the linear MPC with stability does."""
    log = run(LinearController(path, stable=True), path, RealBeam(z, u))
    return settle(plan_from(path, log["z"], log["u"], "local plan"), 0, z, np.zeros(8))
```

A plan needs a first guess. For the local plan, that is what the linear MPC with stability does: SQP starts from its motion.

*step16_plan.py, lines 226 to 251*

```python
class PlanController:
    """Follows one plan, and improves it by one SQP iteration at every step."""

    def __init__(self, path, plan):
        self.path, self.plan, self.v_last = path, plan, np.zeros(8)

    def refresh(self, plan, now, z, belief):
        """The plan as it is from here on: stages in the past drop out, new ones come in, and all are within
        reach from z."""
        times = np.array(sorted({*stage_times(self.path, now), *(t for t in plan.times if t > now)}))
        old = np.array([s.z for s in plan.states])
        Z = np.column_stack([np.interp(times, plan.times, old[:, i]) for i in range(8)])
        stages = []
        for t, new in zip(times, within_speed(Z, z, np.diff(np.r_[now, times]))):
            nearest = int(np.argmin(np.abs(plan.times - t)))
            state = plan.states[nearest]
            if state.beam.model is belief.model and np.abs(new - state.z).max() < 1e-12:
                state = replace(state, tip=state.beam.tips[0] + belief.offset)  # only this can be new
            else:
                state = look(new, state.u, belief)
                state = state and slopes(state)
            if state is not None:
                stages.append((t, state, plan.bends[nearest]))
        times, states, bends = zip(*stages)
        return replace(plan, times=np.array(times), states=list(states), bends=list(bends),
                       trust=min(1.0, 2.0 * plan.trust))
```

`refresh` moves the plan on by one step. The past drops out, new stages come in, and the way to every stage has to be possible from where the robot really is.

*step16_plan.py, lines 253 to 267*

```python
    def command(self, now, z):
        self.v_last = np.clip((self.plan.states[0].z - z) / (self.plan.times[0] - now), -STEP, STEP)
        return self.v_last

    def improved(self, plan, now, z, belief, iterations, attempts):
        plan = improve(self.refresh(plan, now, z, belief), now, z, self.v_last, iterations, attempts, belief)
        # it pays to break a limit of the robot now: raise the price
        if plan.price < PRICES[1] and plan.parts and plan.parts["robot"] > KEPT:
            plan.price = PRICES[1]
            plan = improve(plan, now, z, self.v_last, 3, 3, belief)
        return plan

    def step(self, now, z, u, belief=BELIEF):
        self.plan = self.improved(self.plan, now, z, belief, 1, 1)
        return self.command(now, z)
```

> **If the robot stands still for no reason,** look at `improved`. With the low price, a plan may go straight through the head: it pays. The robot never does (`allowed`), so it stops at the head, and the plan never notices why. This happens when the beam is not like the model, in step 20. The remedy is to raise the price as soon as a plan breaks a limit of the robot.

*step16_plan.py, lines 270 to 283*

```python
if __name__ == "__main__":
    from time import perf_counter

    from step15_linear import example, summary
    path, z, u = example()
    clock = perf_counter()
    plan = local_plan(path, z, u)
    parts = " + ".join(f"{plan.parts[k]:.2f} ({k})" for k in ("tracking", "stability", "motion", "limits"))
    print(f"local plan: cost {plan.cost:.2f} = {parts}")
    print(f"   k in the end {1e3 * np.exp(plan.states[-1].log_k):.1f} mN/m, usable: {usable(plan)}"
          f"  ({perf_counter() - clock:.0f} s)")
    clock = perf_counter()
    log = run(PlanController(path, plan), path, RealBeam(z, u))
    print(f"one-start MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
```

### Run it

```text
$ python3 step16_plan.py
local plan: cost 3.64 = 0.00 (tracking) + 3.60 (stability) + 0.04 (motion) + 0.00 (limits)
   k in the end 82.8 mN/m, usable: True  (21 s)
one-start MPC: tip error up to 0.08 mm, in the end 0.00 mm; in the end k 82.8 mN/m, alignment +1.00; lowest ratio 0.56  (32 s)
```

Nearly the whole cost of the local plan is stability: it counts, at every step, how softly the tip is held. In the end that is 83 mN/m. The MPC that follows this plan keeps the tip within 0.08 mm of its path, and the stiffness ratio never falls below that of the start.

And the light scene?

```text
$ LIGHT=1 COMPILED=1 python3 step16_plan.py
local plan: cost 54168.81 = 8427.62 (tracking) + 6.85 (stability) + 0.09 (motion) + 45734.25 (limits)
   k in the end 31.1 mN/m, usable: False  (12 s)
one-start MPC: tip error up to 39.42 mm, in the end 36.10 mm; in the end k 67.0 mN/m, alignment -0.09; lowest ratio 0.94  (11 s)
```

SQP starts from what the linear MPC with stability does, and here that is a dead end. No small change of the motion leads out of it: every one of them makes things worse at first. That is what "local" means. The plan is far off the path and breaks limits, so `usable` rejects it. The MPC follows it all the same, `allowed` stops the robot before it does any harm, and the tip stays behind while its path goes on.

### Easy to get wrong

- Comparing costs of plans that have different weights or prices. `settle` always ends with the full weight, and step 18 relies on it when it compares two plans.
- Keeping $B$ from the loose phase for the tight one. It has learnt a different cost.
- Forgetting the strains `s.u` when you look at a changed state. The beam may then settle in another shape, and the cost jumps.

**In the project:** `cost_of`, `qp_step`, `learn_curvature`, `improve`, `settle`, `usable`, `rollout`, `local_plan` and `NonlinearController` in `dual_catheter_multisolution_mpc.py`, with parts from `dual_catheter_multibranch_mpc.py`. It has a few more refinements:

- four prices (1, 10, 100, 1000) instead of two;
- a second attempt that corrects for the bend of the path when a step fails;
- more stages where two neighbours are more than 25° or 25 mm apart;
- a local plan that is the better one of two first guesses, standing still and the linear MPC.

## Step 17: The map

**You write** the search that sees all ways at once: a map of poses along the path, and the cheapest route through it.

### The idea

SQP finds the bottom of the valley in which it starts. To find other valleys, look from above. Step 13 showed how: hold the tip at one point, and collect all poses that do it.

**Poses.** Take a point every 6 mm along the path, 114 places of the magnet round the head, and four lengths of the outer catheter. For each combination Eq. 32 says where the two ways to hold the tip are, if there are any. `hold_tip` makes them exact, and a pose goes on the map if it is stable enough and the arm can reach it. (Without the formula, one would have to try random dipoles everywhere. In the project's test, two tries with the formula find as many poses as sixteen random ones.)

**Moves.** Two poses are neighbours if the robot can go from one to the other without surprises: at the same or the next point of the path, not too far apart, with similar dipoles, and with a similar angle between tip magnet and field. The number of steps for a move follows from the speed limits.

**The cheapest route.** Now the problem is a graph: at each step wait or move, and every step costs $c_i = 0.002\,(\ln k_i)^2$. Going through all routes is hopeless, but there is no need to. Richard Bellman's idea: the cheapest cost from here to the end is the cost of the next move, plus the cheapest cost *from there* to the end.

```math
V_t(i) = \min\Big( c_i + V_{t+1}(i),\ \min_j\ n_{ij}\,(c_j + c_{\text{move}}) + V_{t+n_{ij}}(j) \Big), \qquad V_T(i) = 24\,c_i \qquad (25)
```

Start at the end, where nothing is left to pay, and work back to now. One pass through the table gives the best route from *every* pose.

![The same idea with three poses and five steps. The number in each circle is the least cost from there to the end. From the soft pose, the best way first goes through an even softer one, because the firm pose on the other side saves more later. A controller that only compares neighbours would stay where it is.](figures/bellman.svg)

**Six ends.** One table gives one best route. But it is good to know the different solutions. So make six tables, each allowing only one kind of pose at the end: the magnet on the + side, above, or on the − side, attracting or repelling.

**Waiting.** Sometimes there is no route at all, because the tip sets off too early: the magnet would need more time to get to a better place. Then the tip can wait at the start of its path. The poses and the moves do not depend on time. Only the table of when each pose may be used does, so a map with a wait costs next to nothing.

### The code

*step17_map.py, lines 1 to 35*

```python
"""Step 17. The map: both ways to hold the tip from every place of the magnet, at points along its path; the moves
between them; and the cheapest way through by dynamic programming."""
from copy import copy
from dataclasses import replace

import numpy as np

from step01_instrument import to_local, to_world
from step09_stability import alignment, tip_stiffness
from step10_arm import DIPOLE, POSTURE, arm, joints_for
from step11_limits import HEAD, KEEP_OUT, LEAST_RATIO, MAGNET_STEP, STEP, Z_MAX, Z_MIN, robot_margins
from step13_hold import NaturalShape, hold_tip
from step15_linear import W_STABLE
from step16_plan import END_WEIGHT, within_speed

SPACING = 0.006              # m along the path between two points of the map
OUTER = 0.040, 0.050, 0.060, 0.070  # m, lengths of the outer catheter that are tried
TURN = np.radians(15)        # round the head between two places of the magnet
# between neighbours: magnet place, its dipole, L_outer, and the field on the tip magnet
FURTHEST = 0.050, np.radians(50), 0.0151, np.radians(30)
MOVE_COST = 2e-4  # of each step of a move, so that the robot does not move for nothing
KINDS = ("+ side, attract", "above, attract", "- side, attract",
         "+ side, repel", "above, repel", "- side, repel")


def magnet_places():
    """Places (forward, sideways, up) where the magnet touches the head, from one side over the top to the
    other. Below the widest line of the head it goes straight down, because its tool comes from above."""
    places = []
    for along in TURN * np.arange(-5, 6):
        for around in TURN * np.arange(-6, 7):
            outward = [np.sin(along), np.cos(along) * np.sin(around), np.cos(along) * np.cos(around)]
            depths = (0.0, 0.02, 0.04, 0.06) if abs(around) > 1.5 else (0.0,)
            places += [HEAD.touching(outward) - [0.0, 0.0, depth] for depth in depths]
    return np.array([place for place in places if np.linalg.norm(place) > KEEP_OUT + 1e-4])
```

`FURTHEST` says what counts as neighbours. The dipole gets 50° although two places are only 15° apart, for a good reason. When a magnet goes round the tip and keeps the field there the same, its dipole has to turn about twice as fast as it goes round.

*step17_map.py, lines 38 to 66*

```python
def kind_of(place, a):
    """Which of KINDS: the side of the head, and whether the tip magnet is attracted."""
    angle = np.degrees(np.arctan2(place[..., 2] - HEAD.centre[2], place[..., 1] - HEAD.centre[1]))
    side = np.where((angle > 60) & (angle < 120), 1, np.where((angle >= 120) | (angle < -90), 2, 0))
    return side + 3 * (np.asarray(a) < 0)


def poses_for(point, target, L_outer):
    """The poses that hold the tip at `target` with this outer length: from every place the one that pulls and the
    one that pushes, if they are stable enough and within reach of the arm."""
    if np.linalg.norm(target) < L_outer + 0.004:  # too close to the insertion point for this outer length
        return []
    natural, poses = NaturalShape(to_world(target), L_outer), []
    for place in magnet_places():
        share, ways = natural.two_ways(to_world(place))
        for dipole, L_inner, u in ways if share < 1.1 else []:  # Eq. 32 is not exact, so try a little beyond
            pose = hold_tip(to_world(place), dipole, L_inner, L_outer, to_world(target), u, iterations=10)
            if pose is None or pose[2].ratios[0] < LEAST_RATIO:
                continue
            dipole, L_inner, beam = pose
            if any(place is other[0] and dipole @ other[1] > np.cos(np.radians(4)) for other in poses):
                continue  # both have become the same
            q = joints_for(POSTURE, to_world(place), dipole)
            if q is None or np.any(np.abs(q[:5]) >= Z_MAX[:5]):
                continue
            if robot_margins(np.r_[q, L_inner, L_outer])[0].min() > -0.6:  # 3 mm are forgiven
                poses.append((place, dipole, L_inner, L_outer, point, np.log(tip_stiffness(beam)[0]),
                              alignment(beam), q, beam.u))
    return poses
```

`poses_for` does the work for one point of the path and one outer length: the natural shape once, and the two ways from every place. The formula is not exact, so a share of up to 1.1 still gets a try.

*step17_map.py, lines 69 to 100*

```python
class Map:
    """Places are (forward, sideways, up), dipoles in the robot's frame."""

    def __init__(self, path, run):
        """`run` is itertools.starmap, or that of a pool."""
        self.points = np.linspace(0.0, path.s[-1], int(round(path.s[-1] / SPACING)) + 1)
        targets = path.at(self.points)
        jobs = [(point, targets[point], L_outer) for L_outer in OUTER for point in range(len(targets))]
        poses = [pose for some in run(poses_for, jobs) for pose in some]
        (self.place, self.dipole, self.L_inner, self.L_outer, self.point, self.log_k, self.a, self.q,
         self.u) = (np.array(column) for column in zip(*poses))
        self.cost = W_STABLE * self.log_k**2  # of holding a pose for one step
        self.kind = kind_of(self.place, self.a)
        self.set_times(path)
        links = []
        for i in range(len(poses)):  # from each pose to its neighbours at the same or at the next point
            n = self.steps_to(self.q[i], self.place[i], self.dipole[i], self.L_outer[i], self.a[i])
            n[i] = 0
            j = np.flatnonzero((n > 0) & ((self.point == self.point[i]) | (self.point == self.point[i] + 1)))
            links.append(np.array([np.full(len(j), i), j, n[j]]))
        self.links = np.hstack(links)

    def set_times(self, path):
        # (steps, poses): the tip is near there
        self.path = path
        self.open = np.abs(self.points[self.point] - path.travelled[:, None]) <= 0.7 * self.points[1]

    def waiting(self, wait):
        """The same map for a tip that waits so many steps at the start of its path."""
        later = copy(self)
        later.set_times(replace(self.path, wait=wait))
        return later
```

`links` has three rows: from, to, and steps needed. `open` is a table of steps and poses. It says at which steps a pose can be used, which is whenever the tip should be near its point. `waiting` makes a copy of the map in which only this table is new.

*step17_map.py, lines 102 to 113*

```python
    def steps_to(self, q, place, dipole, L_outer, a):
        """How many steps the robot needs to every pose of the map; 0 if it is no neighbour."""
        move, feed, joints = np.abs(self.place - place), np.abs(self.L_outer - L_outer), np.abs(self.q - q)
        # the last joint may turn either way
        joints[:, 5] = np.abs((joints[:, 5] + np.pi) % (2 * np.pi) - np.pi)
        turn = np.arccos(np.clip(self.dipole @ dipole, -1, 1))
        field = np.abs(np.arccos(np.clip(self.a, -1, 1)) - np.arccos(np.clip(a, -1, 1)))
        near = np.linalg.norm(move, axis=1) <= FURTHEST[0]
        near &= (turn <= FURTHEST[1]) & (feed <= FURTHEST[2]) & (field <= FURTHEST[3])
        steps = np.max([joints.max(axis=1) / STEP[0], move.max(axis=1) / MAGNET_STEP[0],
                        turn / MAGNET_STEP[3], feed / STEP[7]], axis=0)
        return np.where(near, np.maximum(1, np.ceil(steps)), 0).astype(int)
```

*step17_map.py, lines 115 to 145*

```python
    def value(self, kind):
        """V[t, i]: the least cost from pose i at step t to the end of the hold, if the last pose is of this
        kind. From the end backwards: the best of waiting for one step, and of moving to a neighbour."""
        T, (i, j, n) = self.path.last, self.links
        V = np.full((T + 1, len(self.cost)), np.inf)
        V[T] = np.where(self.open[T] & (self.kind == kind), END_WEIGHT * self.cost, np.inf)
        for t in range(T - 1, -1, -1):
            V[t] = V[t + 1] + self.cost
            go = self.open[t, i] & (t + n <= T)
            np.minimum.at(V[t], i[go], V[t + n[go], j[go]] + n[go] * (self.cost[j[go]] + MOVE_COST))
            V[t, ~self.open[t]] = np.inf
        return V

    def route(self, V, z, a):
        """The cheapest way from where the robot is: its cost, and the steps and poses along it. None if there is
        none."""
        (r, R, _), T, (i, j, n) = arm(z[:6]), len(V) - 1, self.links
        steps = self.steps_to(z[:6], to_local(r), R @ DIPOLE, z[7], a)
        then = V[np.minimum(steps, T), np.arange(len(steps))]
        cost = np.where((steps > 0) & (steps <= T), then + steps * (self.cost + MOVE_COST), np.inf)
        here = int(np.argmin(cost))
        if not np.isfinite(cost[here]):
            return None
        t, way = steps[here], [(steps[here], here)]
        while t < T:  # at each pose, do what gave V its value
            on = (i == here) & (t + n <= T)
            wait = V[t + 1, here] + self.cost[here]
            best = int(np.argmin(np.r_[wait, V[t + n[on], j[on]] + n[on] * (self.cost[j[on]] + MOVE_COST)]))
            t, here = (t + 1, here) if best == 0 else (t + n[on][best - 1], int(j[on][best - 1]))
            way.append((t, here))
        return cost.min(), way
```

`value` is Eq. 25, for all poses at once. `np.minimum.at` handles the case that many moves start at the same pose. `route` reads the table from the present state: find the best first pose, and then, at each pose, do whatever gave it its value.

*step17_map.py, lines 147 to 158*

```python
    def motion(self, way, z, u):
        """z at every step along a way, with its corners rounded off and within the speed limits, and strains to
        start the solver from."""
        t, i = (np.array(c) for c in zip(*way))
        q = np.unwrap(np.vstack([z[:6], self.q[i]]), axis=0)  # the last joint goes the short way
        known, steps = np.r_[0, t], np.arange(self.path.last + 1)
        corners = np.column_stack([q, np.r_[z[6], self.L_inner[i]], np.r_[z[7], self.L_outer[i]]])
        x = np.column_stack([np.interp(steps, known, column) for column in corners.T])
        padded = np.vstack([2 * x[0] - x[4:0:-1], x, np.tile(x[-1], (4, 1))])
        x = np.column_stack([np.convolve(column, np.ones(9) / 9, "valid") for column in padded.T])
        x = np.vstack([z, within_speed(np.clip(x[1:], Z_MIN, Z_MAX), z, np.ones(len(x) - 1))])
        return x, np.concatenate([u[None], self.u[i]])[np.argmin(np.abs(steps[:, None] - known), axis=1)]
```

`motion` makes a smooth motion of it. The last joint can turn by more than a full turn, so `unwrap` makes it go the short way. The corners of the route are rounded with a moving average, and the result is held back wherever it is faster than the robot.

*step17_map.py, lines 161 to 186*

```python
if __name__ == "__main__":
    from multiprocessing import Pool
    from time import perf_counter

    from step14_state import look
    from step15_linear import example
    path, z, u = example()
    clock = perf_counter()
    with Pool() as pool:
        the_map = Map(path, lambda job, jobs: pool.starmap(job, jobs, chunksize=1))
        print(f"{len(magnet_places())} magnet places, {len(the_map.points)} points of the path, "
              f"{len(the_map.cost)} poses ({np.sum(the_map.a < 0)} repel the tip), {the_map.links.shape[1]} moves "
              f"({perf_counter() - clock:.0f} s)")
        for wait in (0, 16):
            print(f"if the tip waits for {0.1 * wait:.1f} s:")
            later = the_map.waiting(wait)
            for kind, V in enumerate(pool.map(later.value, range(len(KINDS)))):
                found = later.route(V, z, look(z, u).alignment)
                if found is None:
                    print(f"   {KINDS[kind]:15s}: no way there")
                    continue
                cost, way = found
                end = way[-1][1]
                place, k = np.round(1e3 * later.place[end]), 1e3 * np.exp(later.log_k[end])
                print(f"   {KINDS[kind]:15s}: cost {cost:5.2f}; in the end magnet at {place} mm, k {k:.1f} mN/m")
    print(f"({perf_counter() - clock:.0f} s in all)")
```

### Run it

```text
$ python3 step17_map.py
114 magnet places, 12 points of the path, 1424 poses (2 repel the tip), 45932 moves (23 s)
if the tip waits for 0.0 s:
   + side, attract: no way there
   above, attract : no way there
   - side, attract: no way there
   + side, repel  : no way there
   above, repel   : no way there
   - side, repel  : no way there
if the tip waits for 1.6 s:
   + side, attract: cost  5.99; in the end magnet at [242.  16.  22.] mm, k 15.5 mN/m
   above, attract : cost  4.78; in the end magnet at [230. -23.  54.] mm, k 36.7 mN/m
   - side, attract: cost  4.25; in the end magnet at [214. -59.  47.] mm, k 73.6 mN/m
   + side, repel  : no way there
   above, repel   : no way there
   - side, repel  : no way there
(23 s in all)
```

![The map at the start of the S-bend, unrolled round the head. Left: the places from which the magnet can hold the tip by pulling. Right: by pushing. The darker, the firmer. From most places the magnet is too weak to hold the beam at all.](figures/the_map.svg)

There is no route from the start, unless the tip waits. The robot starts in a pose that pushes, and nearly all poses of the map pull. So it has to pass a gate first, and on this coarse map, with 15° between two places, the first moves take four seconds. With 1.6 s of waiting there are three routes. The firmest ends on the − side, with 74 mN/m.

In the light scene there are routes at once, and they are very different:

```text
$ LIGHT=1 COMPILED=1 python3 step17_map.py
102 magnet places, 9 points of the path, 2217 poses (562 repel the tip), 77950 moves (3 s)
if the tip waits for 0.0 s:
   + side, attract: no way there
   above, attract : cost  7.10; in the end magnet at [173. -35.  89.] mm, k 8.5 mN/m
   - side, attract: cost  4.36; in the end magnet at [145. -88.  35.] mm, k 63.6 mN/m
   + side, repel  : no way there
   above, repel   : no way there
   - side, repel  : no way there
if the tip waits for 1.6 s:
   + side, attract: no way there
   above, attract : cost  7.24; in the end magnet at [200. -28.  70.] mm, k 8.9 mN/m
   - side, attract: cost  4.56; in the end magnet at [145. -88.  35.] mm, k 63.6 mN/m
   + side, repel  : no way there
   above, repel   : no way there
   - side, repel  : no way there
(3 s in all)
```

The cheapest ends on the − side with 64 mN/m, and the other one above the head with 9 mN/m. The costs are only estimates. They count the stiffness of the poses, and leave out tip errors and real motions. SQP makes proper plans of the routes in the next step.

### Easy to get wrong

- A map that is too coarse. With 22.5° between the places, families of poses fall apart into islands without links, and good routes disappear. With 15° they hang together.
- Forgetting the angle between tip magnet and field in the test for neighbours. Two poses can look alike and belong to different shapes of the beam, with a snap in between.
- Judging the table by eye. Test it: follow a route, add up its costs by hand, and compare with $V$.

**In the project:** `dual_catheter_paths.py` (`magnet_grid`, `_poses_for`, `build_map`, `RouteMap`). The map is finer: 8° between the places, 4 mm along the path, five outer lengths from 30 to 75 mm. That gives 3,200 to 10,800 poses for each path.

## Step 18: The multi-solution MPC

**You write** the controller that the project is about. All the parts are there, so it is short.

### The idea

1. **Two candidates.** The cheapest way on the map that SQP can make into a plan, and the local plan of step 16.
2. **Take the cheaper one** of those that are good: a good plan keeps all limits, and the tip never leaves its path by more than 0.5 mm. So this controller never sets off with a worse plan than the one-start MPC.
3. **If neither is good, wait.** Try again with a tip that waits 0.8 s, then 1.6 s, and so on. If even 12.8 s do not help, the robot must not start from this pose at all.
4. **Follow the plan** exactly like the one-start MPC: one round of SQP in every step.

All that is new happens *before* the robot moves. (Step 22 adds a third candidate, for which the robot lets go of the tip while it waits.) The first version of this project did more. It kept up to four plans, brought all of them up to date while it moved, looked at the map again and again, and could change its plan on the way. It was twice as long, and its tips ended no firmer: if the best way is known at the start, there is nothing left to choose later.

### The code

*step18_multi_solution.py, lines 1 to 39*

```python
"""Step 18. The multi-solution MPC. Before the robot moves, the map tells which ways to hold the tip there are at the
end of the path, and how to get to each of them. The cheapest becomes a plan. The robot follows it if it costs less
than the local plan of step 16. If neither is good, the tip waits."""
import os
import pickle
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from step01_instrument import LIGHT, to_local
from step14_state import look
from step15_linear import KNEE, RealBeam, example, run, summary
from step16_plan import PlanController, local_plan, plan_from, settle, usable
from step17_map import KINDS, Map

WAITS = 0, 8, 16, 24, 32, 48, 64, 96, 128  # steps for which the tip may wait at the start of its path


def routes_from(the_map, z, a, run):
    """(cost, kind, way) for every kind of last pose that the robot can get to, the cheapest first."""
    values = run(the_map.value, [(kind,) for kind in range(len(KINDS))])
    found = [(kind, the_map.route(V, z, a)) for kind, V in enumerate(values)]
    return sorted((route[0], kind, route[1]) for kind, route in found if route is not None)


def good(plan):
    """A plan can keep all limits by letting the tip go. So look at the tip as well."""
    off = np.array([s.tip for s in plan.states]) - plan.path.goal(plan.times)
    return np.linalg.norm(off, axis=1).max() < KNEE and usable(plan)


def plan_along(the_map, kind, way, z, u):
    """A way on the map as a plan. None if SQP does not make a good plan of it."""
    plan = plan_from(the_map.path, *the_map.motion(way, z, u), KINDS[kind])
    plan = plan and settle(plan, 0, z, np.zeros(8))
    return plan if plan and good(plan) else None
```

`routes_from` asks the map for its six tables and sorts the routes by their cost. `plan_along` turns one of them into a plan. `good` looks at the tip as well as at the limits. This is not the same: SQP can keep all limits of the robot and pay with a tip that falls behind.

*step18_multi_solution.py, lines 42 to 57*

```python
def plan_ahead(the_map, z, u, run):
    """The local plan, and the cheapest way on the map that makes a plan: those of them that are good, the cheapest
    first. The robot follows that one. If there is none, the tip waits, as briefly as possible. If that does not help
    either, the list is empty, and the robot must not start from here."""
    a, plans = look(z, u).alignment, []
    for wait in WAITS:
        later = the_map.waiting(wait)
        plans = [plan for plan in [local_plan(later.path, z, u)] if good(plan)]
        for _, kind, way in routes_from(later, z, a, run):
            plan = plan_along(later, kind, way, z, u)
            if plan is not None:
                plans.append(plan)
                break
        if plans:
            break
    return sorted(plans, key=lambda plan: plan.cost)
```

This function is the whole multi-solution MPC. What it returns goes to the `PlanController` of step 16.

*step18_multi_solution.py, lines 60 to 94*

```python
# the plan and the map of the example, for step 20 and for the figures
FILE = Path(tempfile.gettempdir()) / f"from_scratch_plan{'_light' * LIGHT}{os.environ.get('COMPILED', '')}.pkl"


def describe(plan):
    end = plan.states[-1]
    return (f"cost {plan.cost:5.2f}; in the end magnet at {np.round(1e3 * to_local(end.magnet[0]))} mm, "
            f"k {1e3 * np.exp(end.log_k):.1f} mN/m, alignment {end.alignment:+.2f}")


if __name__ == "__main__":
    path, z, u = example()
    clock = perf_counter()
    with Pool() as pool:
        run_all = lambda job, jobs: pool.starmap(job, jobs, chunksize=1)
        the_map = Map(path, run_all)
        print(f"map: {len(the_map.cost)} poses ({perf_counter() - clock:.0f} s)")
        clock = perf_counter()
        plans = plan_ahead(the_map, z, u, run_all)
        plan = plans[0]
        print(f"plans if the tip waits for {0.1 * plan.path.wait:.1f} s ({perf_counter() - clock:.0f} s):")
        for found in plans:
            print(f"   {found.name:15s}: {describe(found)}")
        pickle.dump((plan.path, z, u, plan, the_map), open(FILE, "wb"))
        print("all ways on the map, made into plans:")
        for wait in sorted({plan.path.wait, 16}):
            later = the_map.waiting(wait)
            routes = routes_from(later, z, look(z, u).alignment, run_all)
            ways = run_all(plan_along, [(later, kind, way, z, u) for _, kind, way in routes])
            print(f"   wait {0.1 * wait:.1f} s:" + " none" * (not routes))
            for (_, kind, _), found in zip(routes, ways):
                print(f"      {KINDS[kind]:15s}: {describe(found) if found else 'SQP finds no plan'}")
    clock = perf_counter()
    log = run(PlanController(plan.path, plan), plan.path, RealBeam(z, u))
    print(f"multi-solution MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
```

The six tables are made side by side, on all cores. The file with the results is what step 20 and the figures start from.

### Run it

```text
$ python3 step18_multi_solution.py
map: 1424 poses (23 s)
plans if the tip waits for 0.0 s (21 s):
   local plan     : cost  3.64; in the end magnet at [196. -76.  44.] mm, k 82.8 mN/m, alignment +1.00
all ways on the map, made into plans:
   wait 0.0 s: none
   wait 1.6 s:
      - side, attract: cost  3.84; in the end magnet at [197. -76.  43.] mm, k 82.9 mN/m, alignment +1.00
      above, attract : cost  3.86; in the end magnet at [197. -76.  43.] mm, k 82.9 mN/m, alignment +1.00
      + side, attract: cost  3.85; in the end magnet at [196. -75.  47.] mm, k 82.5 mN/m, alignment +1.00
multi-solution MPC: tip error up to 0.08 mm, in the end 0.00 mm; in the end k 82.8 mN/m, alignment +1.00; lowest ratio 0.56  (33 s)
```

On the S-bend, the local plan wins. The map has no route without a wait, and with one, all three routes become the same plan in the hands of SQP. It ends exactly where the local plan ends. The map has not brought a better plan here, but something else: now you *know* that there is none.

```text
$ LIGHT=1 COMPILED=1 python3 step18_multi_solution.py
map: 2217 poses (3 s)
plans if the tip waits for 0.0 s (15 s):
   - side, attract: cost  4.19; in the end magnet at [154. -87.  26.] mm, k 72.3 mN/m, alignment +1.00
all ways on the map, made into plans:
   wait 0.0 s:
      - side, attract: cost  4.19; in the end magnet at [154. -87.  26.] mm, k 72.3 mN/m, alignment +1.00
      above, attract : cost  4.24; in the end magnet at [140. -92.  18.] mm, k 70.0 mN/m, alignment +0.98
   wait 1.6 s:
      - side, attract: cost  4.40; in the end magnet at [154. -87.  26.] mm, k 72.3 mN/m, alignment +1.00
      above, attract : cost  4.71; in the end magnet at [169. -81.  27.] mm, k 65.0 mN/m, alignment +1.00
multi-solution MPC: tip error up to 0.00 mm, in the end 0.00 mm; in the end k 73.9 mN/m, alignment +1.00; lowest ratio 0.90  (6 s)
```

In the light scene the map is what saves the tip. The local plan is not usable, and the map has two ways that are. The tip never leaves its path by a visible distance, and is held at 74 mN/m, three times as firmly as by the simple controllers.

![The S-bend. The first two controllers lose the tip after 4 s and after 16 s. The other three know about stability and never do. The one-start and the multi-solution MPC follow the same plan here, so their lines are the same.](figures/controllers.svg)

![The light scene. Now the two that know about stability, but not about the map, lose the tip. The two simple ones hold it three times less firmly than the multi-solution MPC.](figures/controllers_light.svg)

![The way of the magnet in the light scene. The multi-solution MPC first takes the magnet to the + side, although it has to end on the − side.](figures/round_the_head_light.svg)

![The same from the point of view of the map. Dark: the tip can be held firmly from there. In the beginning every place is good. In the end only a band on the − side is left.](figures/landscape_light.svg)

### When does the map pay?

The project ran all five controllers from 100 starts on 20 paths, in four settings. In two of them the tip magnets have their weight, in the other two they are balanced, as if small floats carried them. In how many runs was the tip lost?

| Tips lost, of 100 | 50 mm magnet, weight | 50 mm, balanced | 30 mm, weight | 30 mm, balanced |
|---|---|---|---|---|
| Inverse Jacobian | 10 | 28 | 77 | 30 |
| Linear MPC | 9 | 24 | 77 | 28 |
| Linear MPC that knows about stability | 0 | 6 | 5 | 11 |
| Nonlinear MPC, one solution | 0 | 4 | 3 | 5 |
| Multi-solution MPC | 0 | 0 | 0 | 0 |

Knowing about stability makes most of the difference. The map, the wait and the regrasp of step 22 take care of the rest: the starts from which local plans run into a dead end. Without the comparison you would not know which ones these are.

### Try it yourself

- **Another path.** In `example` (step 15), take `PATHS["down"]` and an outer length of 0.050, and run steps 16 and 18 with `LIGHT=1`. The local plan is usable this time, but it stays in front of the head and ends with 16 mN/m. The map finds the way down past the crown, and 27 mN/m.
- **Turn off the map.** Let `routes_from` return an empty list. You have the one-start MPC back, only that its tip may wait.

### Easy to get wrong

- Running it with a file from an older version of the code. Run step 18 again after every change of steps 1 to 17.
- Expecting the same plans every time. Small differences in rounding can lead SQP into the same valley by another way, so the third digit changes. Compare the end and the stiffness.

**In the project:** `plan_ahead`, `look_up`, `make_branch`, `local_plan` and `NonlinearController` in `dual_catheter_multisolution_mpc.py`. What it does beyond this step:

- It can still keep several plans and search on the way (`first_plans`, `new_branches`). `dual_catheter_route_search.py` uses this to show that it brings nothing.
- It can take vessel walls into account, and limit the push on them (`MOST_PUSH`, off by default).

## Step 19: Vessel walls

**You write** a vessel, as one more load on the beam. The Jacobian then knows what a wall does to the tip, without a change to steps 6 to 9.

### The idea

**The vessel** is a tube of radius $R$ round a smooth centre line $c(s)$. For a point $x$ of the beam, find the closest point of that line. Then

```math
d = |x - c(s)|, \qquad n = \frac{x - c(s)}{d}, \qquad \varphi = d - (R - r) \qquad (14)
```

$\varphi$ is how deep the point is in the wall, for a catheter of radius $r$. The wall is a stiff spring that only pushes: with $\psi = \frac{1}{2}k_w\varphi^2$ for $\varphi > 0$,

```math
F = -k_w\,\varphi\, n \qquad (15)
```

**How the push changes** when the point moves is all that the model needs to know. Deeper means more push. Sliding round the vessel or along a bend turns the direction $n$:

```math
T = \frac{\partial F}{\partial x} = -k_w\left(nn^T + \varphi\left(\frac{I - nn^T - tt^T}{d} - \frac{\kappa}{1-d\kappa}\,tt^T\right)\right), \qquad \kappa = c''\cdot n \qquad (16)
```

with $t$ the direction of the vessel. A wall applies no torque, so $\tau = Q = V = 0$. That is a complete load in the sense of step 5.

**A wall is no firm hold.** It is hundreds of times stiffer than the tip, but it can only push. If its stiffness counted, a beam that leans on the wall would look firmly held, and the controller would seek the wall. So $k$ and $\rho$ use the Hessian with the present push of the wall, but without $T$. This is what `firm=False` in step 6 does.

### The code

*step19_walls.py, lines 1 to 20*

```python
"""Step 19. Vessel walls: one more load on the beam, so the Jacobian knows what a wall does to the tip."""
import numpy as np
from scipy.interpolate import CubicSpline

from step01_instrument import BEND_AT, INNER, N, N_OVERLAP, OUTER, to_local, to_world
from step05_loads import Load

STIFFNESS = 60.0  # N/m at each point of the beam: 100 to 1000 times stiffer than the tip
PARTS = 6  # points per segment that can touch the wall
# The points: 144 along the beam, and the front ends of the two magnets. Each is fixed to a node: it lies some part
# of a segment ahead of the node before it, or behind the one after it if the segment turns in between (then the
# part is negative), or some length ahead of it
COUNT = np.arange(1, PARTS * N + 1)
SEGMENT, WHERE = (COUNT - 1) // PARTS, 1.0 - (-COUNT % PARTS) / PARTS  # the segment, and how far along it (0 to 1)
AFTER = WHERE > BEND_AT
NODE = np.r_[SEGMENT + AFTER, INNER.node, OUTER.node]
PART = np.r_[WHERE - AFTER, 0.0, 0.0]
LENGTH_OF = np.r_[SEGMENT, 0, 0]  # the segment whose length counts
AHEAD = np.r_[np.zeros(PARTS * N), INNER.length, OUTER.length]
RADIUS = np.r_[np.where(COUNT <= PARTS * N_OVERLAP, 1.75e-3, 0.9e-3), 0.9e-3, 1.75e-3]  # of the tube there
```

The beam can touch the wall between two nodes as well, so 146 points are checked: 6 for each segment, and the front ends of the two magnets. `PART` says how far a point is on its way to the next node. When a catheter is fed, that distance grows, which is what `load.part` in step 8 is for.

*step19_walls.py, lines 23 to 53*

```python
class Vessel:
    """A tube of one radius (m) around a smooth curve through the points `line` (forward, sideways, up)."""

    def __init__(self, line, radius):
        self.points = to_world(line)
        self.along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.radius, self.curve, self.room = radius, CubicSpline(self.along, self.points), radius - RADIUS

    def push(self, beam):
        """A Load for every point of the beam that is pressed into the wall (Eq. 14-16)."""
        ahead = PART * beam.h[LENGTH_OF] + AHEAD
        x = beam.p[NODE] + ahead[:, None] * beam.t[NODE]
        apart = np.linalg.norm(x[:, None] - self.points, axis=2)
        loads = []
        for i in np.flatnonzero(apart.min(axis=1) > self.room):
            s = self.along[np.argmin(apart[i])]
            for _ in range(50):  # Newton, to the closest point of the curve
                off, t, bent = x[i] - self.curve(s), self.curve(s, 1), self.curve(s, 2)
                move = (off @ t) / max(t @ t - off @ bent, 0.2)
                s = np.clip(s + move, 0.0, self.along[-1])
                if abs(move) < 1e-12:
                    break
            d = np.linalg.norm(off)
            n, phi = off / d, d - self.room[i]  # towards the wall, and how far the point is in it
            if phi > 0.0:
                nn, tt, curved = np.outer(n, n), np.outer(t, t), bent @ n
                turning = (np.eye(3) - nn - tt) / d - curved / max(1.0 - d * curved, 0.01) * tt  # dn/dx
                loads.append(Load("wall", NODE[i], ahead[i], x[i], F=-STIFFNESS * phi * n,
                                  T=-STIFFNESS * (nn + phi * turning), energy=0.5 * STIFFNESS * phi**2,
                                  part=PART[i]))
        return loads
```

The closest sample of the line is the first guess, and Newton's method finds the exact point on the curve.

*step19_walls.py, lines 56 to 65*

```python
def vessel_along(path, radius):
    """A vessel from the insertion point to the path of the tip, along it, and 20 mm straight on, with the
    corner at the start of the path rounded off."""
    start, end = path.at(np.array([0.0]))[0], path.at(path.s[-1] - np.array([1e-3, 0.0]))
    before = np.linspace(np.zeros(3), start, int(start[0] / 5e-4))[:-1]
    beyond = end[1] + np.arange(0.0, 0.02, 5e-4)[:, None] * (end[1] - end[0]) / 1e-3
    line = np.vstack([before, path.at(np.arange(0.0, path.s[-1], 5e-4)), beyond])
    padded = np.vstack([2 * line[0] - line[8:0:-1], line, 2 * line[-1] - line[-2:-10:-1]])
    smooth = np.column_stack([np.convolve(column, np.ones(17) / 17, "valid") for column in padded.T])
    return Vessel(smooth, radius)
```

*step19_walls.py, lines 68 to 95*

```python
if __name__ == "__main__":
    from step01_instrument import off
    from step06_beam import Model
    from step07_solve import solve
    from step08_jacobian import add_slopes
    from step09_stability import tip_stiffness
    from step10_arm import theta_of
    from step15_linear import example
    np.set_printoptions(precision=2, suppress=True, linewidth=110)
    path, z, u = example()
    model, free, held = Model(walls=vessel_along(path, 3.5e-3)), None, None
    for fed in np.arange(0.0, 0.021, 0.002):  # feed the inner catheter: the vessel leads it round the bend
        theta = theta_of(z) + np.r_[np.zeros(6), fed, 0.0]
        free, held = solve(theta, free.u if free else u), solve(theta, held.u if held else u, model)
    free, held = add_slopes(free), add_slopes(held)
    pushes = [1e3 * np.linalg.norm(load.F) for load in held.loads if load.kind == "wall"]
    print("inner tip without the vessel:", 1e3 * to_local(free.tips[0]), "mm")
    print("inner tip in the vessel     :", 1e3 * to_local(held.tips[0]), "mm")
    print(f"{len(pushes)} points touch the wall, with {sum(pushes):.1f} mN in all; the deepest is "
          f"{max(pushes) / STIFFNESS:.3f} mm in the wall")
    print(f"tip stiffness without the vessel {1e3 * tip_stiffness(free)[0]:.1f} mN/m, "
          f"in it (not counting the wall) {1e3 * tip_stiffness(held)[0]:.1f} mN/m")
    measured = np.empty((3, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-6), np.full(3, 1e-4), 1e-6, 1e-6]):
        a, b = (solve(theta + sign * step * np.eye(8)[i], held.u, model) for sign in (1, -1))
        measured[:, i] = (a.tips[0] - b.tips[0]) / (2 * step)
    print(f"in the vessel, the Jacobian with the walls is off by {off(held.J[:3], measured):.0e}, "
          f"and the one without them by {off(free.J[:3], measured):.0%}")
```

### Run it

```text
$ python3 step19_walls.py
inner tip without the vessel: [85.08  0.   30.73] mm
inner tip in the vessel     : [92.98  9.94 11.53] mm
4 points touch the wall, with 2.4 mN in all; the deepest is 0.016 mm in the wall
tip stiffness without the vessel 65.0 mN/m, in it (not counting the wall) 0.0 mN/m
in the vessel, the Jacobian with the walls is off by 3e-05, and the one without them by 89%
```

![The inner catheter is fed by 20 mm at the start of the path. Pale: without a vessel, dark: with it. The arrows show how the tip moves when it is fed further. The model without the wall gets the direction wrong.](figures/vessel.svg)

A push of 2.4 mN moves the tip by 23 mm, and the Jacobian without the walls is off by 89 %. A controller that leaves the vessel out of its model steers in a wrong direction. And look at the last number of the tip stiffness: 0.0 mN/m. Without the wall, the beam would not stay in this shape at all. Only the wall holds it there.

### Easy to get wrong

- Leaving out the part of $T$ with $\varphi$. In a straight vessel it is small, on the inside of a bend it is not.
- Testing derivatives where a point just begins to touch. There the slope jumps, and differences show the average of both sides.

**In the project:** `touch_walls` in `dual_catheter_fast.c`, `Model.set_walls` in `dual_catheter_fast.py`. It adds up the loads from the tip to the start (Eq. 18), so that a contact costs almost nothing. It also returns how the total push changes with the inputs (Eq. 17), which lets the MPC limit it. The simulated *real* wall is another one, the project's own `contact.py` (`dual_catheter_lumen_contact.py`). (`check_against_project.py 19` finds one pose in which the two Jacobians differ by 0.6 %. Each is right for its own vessel. The project smooths the centre line a little differently, and in a sharp bend that changes its curvature.)

## Step 20: A beam that the controller does not know

**You write** a real beam that differs from the model, and an estimator that learns the difference while the controller runs.

### The idea

Until now the controlled beam was exactly the one in the model. A real one is softer or stiffer, starts at a slightly different place and angle, and its catheters are a little longer than the robot thinks. These are eight numbers:

```math
x = \Big[\ln\frac{EI_i}{EI_i^0},\ \ln\frac{EI_o}{EI_o^0},\ \alpha,\ \beta,\ \Delta y,\ \Delta z,\ \Delta L_i,\ \Delta L_o\Big]
```

two stiffnesses, two angles and two shifts of the start, and two lengths. The controller sees only the tip, with 0.05 mm of noise. The estimator learns on two levels.

**The parameters.** Find the $x$ with which the model explains the last 13 measured tips, without straying far from what was assumed ($x = 0$, give or take $\sigma_i$):

```math
\min_x\ \sum_i \left(\frac{x_i}{\sigma_i}\right)^2 + \sum_n \frac{|y_n - \hat y_n(x)|^2}{s^2} \qquad (26)
```

The first term is needed because three numbers per tip cannot always tell eight parameters apart. A softer tube and a start that is turned a little can look nearly the same. Then the first term decides for the smaller change. With $H = \partial\hat y/\partial x$, one Gauss-Newton step is

```math
\Delta x = C\left(\frac{H^T(y - \hat y)}{s^2} - \Sigma^{-1}x\right), \qquad C = \left(\Sigma^{-1} + \frac{H^TH}{s^2}\right)^{-1}, \qquad \Sigma = \text{diag}(\sigma_i^2) \qquad (27)
```

$C$ also says how sure the estimate is. That becomes a safety margin: the limit on $\rho$ has to hold for a beam that is one standard deviation softer as well.

**The offset.** Whatever tip error the fitted model does not explain is simply added to every prediction, $\hat y + d$. This is the classical way to remove a constant error from an MPC, and it corrects the tip quickly. But it knows nothing about stiffness or snaps.

**The slopes** $H$ come from the model, again without a new solve. For the stiffnesses, only the elastic part of the gradient changes. For the start of the beam there is a neat trick: moving the start of the beam is the same as moving *everything*, and then moving the external magnet back. The first is trivial, and the second is in the Jacobian already:

```math
\frac{\partial y}{\partial\,\text{shift}} = I - J_r, \qquad \frac{\partial y}{\partial\,\text{turn}} = -[y - p_0]_\times + J_r[r - p_0]_\times + J_m[m]_\times \qquad (28)
```

### The code

*step20_adapt.py, lines 1 to 26*

```python
"""Step 20. Adaptation: a real beam that is not like the model, and an estimator that learns the difference
from the measured tip."""
import os
import pickle
from multiprocessing import Pool

import numpy as np

from step01_instrument import AXES, K_INNER, K_OUTER, N, N_OVERLAP, P0, R0
from step02_rotations import cross, rotation, skew
from step06_beam import Model
from step07_solve import solve
from step08_jacobian import add_slopes
from step10_arm import theta_of
from step14_state import Belief
from step15_linear import RealBeam, run, summary
from step16_plan import PlanController
from step18_multi_solution import FILE

# The eight parameters x: ln of the two stiffnesses, relative to the model; the start of the beam turned
# sideways and up (rad), and shifted sideways and up (m); how much longer the two catheters are (m)
PRIOR = np.array([0.25, 0.25, 0.06, 0.06, 1.5e-3, 1.5e-3, 2e-3, 2e-3])  # how far they may be from 0 (1 sigma)
LEAST_NOISE = 1e-4  # m: the fit never trusts a measured tip more than this
WINDOW, SPACING = 13, 8  # samples that the fit uses, and steps between them
# axes for turning the start of the beam: sideways, up
TURNS = np.column_stack([cross(AXES[0], AXES[1]), cross(AXES[0], AXES[2])])
```

*step20_adapt.py, lines 29 to 32*

```python
def belief_for(x) -> Belief:
    """The beam with parameters x."""
    turned = rotation((TURNS @ x[2:4])[None])[0][0]
    return Belief(Model(tuple(np.exp(x[:2])), P0 + x[4:6] @ AXES[1:], turned @ R0), feed=x[6:8].copy())
```

*step20_adapt.py, lines 35 to 55*

```python
def slopes_in_x(beam, x):
    """How the inner tip changes with the eight parameters (3, 8). `beam` has its slopes already."""
    J, r, m, p0 = beam.J[:3], beam.theta[:3], beam.theta[3:6], beam.model.p0
    K = np.stack([np.tile(np.exp(x[0]) * K_INNER, (N, 1)), np.tile(np.exp(x[1]) * K_OUTER, (N, 1))], axis=2)
    K[N_OVERLAP:, :, 1] = 0.0  # the outer tube ends there
    elastic = (beam.h[:, None] * beam.u)[:, :, None] * K  # dg/d(ln stiffness)
    soft = np.linalg.solve(beam.H, beam.S[:3].T).T  # d(tip)/d(force on the strains)
    stiffer = -soft @ elastic.reshape(3 * N, 2)
    # Moving the start of the beam is the same as moving everything, and then the external magnet back. Turning it
    # is the same too, but then the direction of the weights also has to be turned back
    shift = np.eye(3) - J[:, :3]
    turn = -skew(beam.tips[0] - p0) + J[:, :3] @ skew(r - p0) + J[:, 3:6] @ skew(m)
    for load in beam.loads:
        if load.kind == "weight":
            turn = turn + soft @ beam.lever(load.c, load.node).T @ skew(load.F)
    turned = rotation((TURNS @ x[2:4])[None])[1][0] @ TURNS
    return np.column_stack([stiffer, turn @ turned, shift @ AXES[1:].T, J[:, 6:]])


if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import slopes_in_x
```

`TURNS` holds the two axes for turning the start sideways and up. They come from cross products in the *robot* frame. In the left-handed local frame their signs would be wrong.

*step20_adapt.py, lines 58 to 77*

```python
class Estimator:
    def __init__(self, parameters=True):
        self.parameters, self.x, self.C, self.samples = parameters, np.zeros(8), np.diag(PRIOR**2), []
        self.belief = belief_for(self.x)

    def compare(self, x, with_slopes=False):
        """For every sample: what is left of the measured tip, and how the model's tip changes with x."""
        belief, miss, slopes = belief_for(x), [], []
        for sample in self.samples:
            z, tip, u = sample
            beam = solve(theta_of(z) + np.r_[np.zeros(6), belief.feed], u, belief.model)
            if beam is None:  # no stable shape with these parameters
                miss.append(np.full(3, 0.01))
                slopes.append(np.zeros((3, 8)))
                continue
            miss.append(tip - beam.tips[0])
            if with_slopes:
                sample[2] = beam.u
                slopes.append(slopes_in_x(add_slopes(beam), x))
        return np.concatenate(miss), np.vstack(slopes) if with_slopes else None
```

*step20_adapt.py, lines 79 to 93*

```python
    def fit(self):
        """One Gauss-Newton step towards the parameters that fit the measured tips best, each weighed
        against what was assumed beforehand. The worse the fit, the less the tips count: what the model
        does not know must not pass for a softer catheter."""
        miss, H = self.compare(self.x, with_slopes=True)
        noise2 = max(LEAST_NOISE**2, np.mean(miss**2))
        A = np.diag(PRIOR**-2.0) + H.T @ H / noise2
        self.C = np.linalg.inv(A)
        step = self.C @ (H.T @ miss / noise2 - self.x / PRIOR**2)
        step *= min(1.0, 1.0 / np.abs(step / PRIOR).max())  # at most one sigma at a time,
        worth = lambda x, miss: np.sum((x / PRIOR) ** 2) + miss @ miss / noise2
        for part in (1.0, 0.5, 0.2):  # and only to a better fit
            if worth(self.x + part * step, self.compare(self.x + part * step)[0]) < worth(self.x, miss):
                self.x = self.x + part * step
                break
```

`noise2` is the mean squared error that is left, but at least (0.1 mm)². If something disturbs the beam that is not among the eight parameters, the errors stay large, the tips count less, and the parameters stay near what was assumed.

*step20_adapt.py, lines 95 to 110*

```python
    def update(self, now, z, tip, u):
        """Takes in one measured tip. Returns the strains of the model there, and what the controller should
        believe."""
        if self.parameters and now % SPACING == 0:
            self.samples = [*self.samples, [z, tip, u]][-WINDOW:]
            for _ in range(3 if now < SPACING else 1):
                self.fit()
            self.belief = belief_for(self.x)
            # the limit on the ratio also holds for a beam one sigma softer
            self.belief.softer = float(np.exp(np.sqrt(self.C[0, 0])))
        beam = solve(theta_of(z) + np.r_[np.zeros(6), self.belief.feed], u, self.belief.model)
        if beam is None:
            return u, self.belief
        # what is still left. With the parameters off, this is all there is
        self.belief.offset = tip - beam.tips[0]
        return beam.u, self.belief
```

*step20_adapt.py, lines 113 to 131*

```python
# how the real beam differs
REAL = np.array([-0.25, 0.10, np.radians(3.0), np.radians(-2.0), 1.0e-3, -0.5e-3, 1.0e-3, -0.5e-3])


def closed_loop(learns):
    """The multi-solution MPC of step 18 on a beam that it does not know."""
    path, z, u, plan, _ = pickle.load(open(FILE, "rb"))
    real, estimator = RealBeam(z, u, belief_for(REAL)), Estimator(learns == "parameters and offset")
    rng, strains = np.random.default_rng(0), u

    def measure(now, real):
        nonlocal strains
        if learns != "nothing":
            tip = real.beam.tips[0] + 5e-5 * rng.normal(size=3)  # the camera has 0.05 mm of noise
            strains, _ = estimator.update(now, real.z, tip, strains)
        return strains, estimator.belief

    log = run(PlanController(path, plan), path, real, measure)
    return learns, log, estimator
```

Every 8 steps a new sample comes in and the parameters are fitted; the offset is renewed at every step.

*step20_adapt.py, lines 134 to 149*

```python
if __name__ == "__main__":
    from step01_instrument import off
    path, z, u, *_ = pickle.load(open(FILE, "rb"))
    x, measured = 0.5 * REAL, np.empty((3, 8))
    predict = lambda x: solve(theta_of(z) + np.r_[np.zeros(6), x[6:8]], u, belief_for(x).model)
    for i, e in enumerate(1e-5 * np.eye(8)):
        measured[:, i] = (predict(x + e).tips[0] - predict(x - e).tips[0]) / 2e-5
    mine = slopes_in_x(add_slopes(predict(x)), x)
    print("slopes in the parameters off by", [f"{off(mine[:, i], measured[:, i]):.0e}" for i in range(8)])
    with Pool(3) as pool:
        for learns, log, estimator in pool.imap(closed_loop, ("nothing", "offset", "parameters and offset")):
            print(f"learns {learns}: mean tip error {1e3 * log['error'][16:].mean():.2f} mm; {summary(log)}")
    readable = lambda x: np.round(np.r_[100 * np.expm1(x[:2]), np.degrees(x[2:4]), 1e3 * x[4:]], 1)
    print("            stiffness (%)  turned (deg)  shifted (mm)  longer (mm)")
    for name, x in (("real beam", REAL), ("learnt", estimator.x), ("1 sigma", np.sqrt(np.diag(estimator.C)))):
        print(f"{name:10s}", "".join(f"  {a:+5.1f} {b:+5.1f} " for a, b in readable(x).reshape(4, 2)))
```

### Run it

Run step 18 first: this step starts from its plans.

```text
$ COMPILED=1 python3 step20_adapt.py
slopes in the parameters off by ['2e-09', '4e-09', '2e-10', '5e-10', '1e-09', '1e-08', '5e-07', '1e-07']
learns nothing: mean tip error 3.92 mm; tip error up to 4.95 mm, in the end 3.27 mm; in the end k 75.9 mN/m, alignment +1.00; lowest ratio 0.56
learns offset: mean tip error 0.08 mm; tip error up to 0.20 mm, in the end 0.07 mm; in the end k 83.3 mN/m, alignment +1.00; lowest ratio 0.38
learns parameters and offset: mean tip error 0.08 mm; tip error up to 0.20 mm, in the end 0.07 mm; in the end k 83.5 mN/m, alignment +1.00; lowest ratio 0.56
            stiffness (%)  turned (deg)  shifted (mm)  longer (mm)
real beam    -22.1 +10.5    +3.0  -2.0    +1.0  -0.5    +1.0  -0.5 
learnt        -8.2  +5.3    +3.5  -1.6    +0.3  -1.0    +0.8  -0.7 
1 sigma      +21.9  +8.9    +0.8  +1.2    +1.1  +1.2    +0.2  +1.0 
```

![Left: the tip error with three levels of learning. Middle and right: two of the eight learnt parameters with one standard deviation, and the true values (dashed).](figures/learning.svg)

- **Without learning** the tip stays about 4 mm off its path, as far as the wrong model puts it.
- **With an offset only** the tip soon follows the path. But the model still has the wrong stiffness, so it also has the wrong idea of where the beam snaps. The stiffness ratio of the real beam falls to 0.38, and the controller, which wants to keep it above 0.5, does not know.
- **With parameters and offset** the tip error is as small, and the limit holds.

The learnt parameters are not the true ones. The inner tube is learnt as 8 % softer, and really is 22 % softer; the standard deviation says ±22 %. That is honest: these tips cannot tell more. And it is enough, because the estimate is right in the combinations that matter for the tip.

One run is an example and no proof. In the project the same comparison has 240 cases, 60 in each of the four settings. There, learning only the offset loses 18 tips, 12 of them with the magnet of 30 mm and weight. Learning the parameters as well loses none.

### Easy to get wrong

- With the low price for the robot's limits, learning made things *worse* in an early version of this step. The beam was not where the plan expected it, the plan went through a limit to catch up, `allowed` stopped the robot, and it stood still. The method `improved` in step 16 cures that.
- The noise of the camera must go into the measured tip only, never into the beam.
- Print the stiffness as $e^x - 1$. $x = -0.25$ is 22 % softer, not 25 %.

**In the project:** `dual_catheter_adaptive.py`. It knows more ways to be wrong: slack at the groin, feed that arrives only in part, friction, a weaker magnet, and a vessel that is not quite where the image shows it. The estimator lets the two lengths drift, can also learn a correction of the Jacobian, and keeps an extra margin for the push between the tip magnets.

## Step 21: The model in C

**You write** an adapter that puts the project's compiled model behind the names of your steps 7 to 9.

### The idea

Your model takes about 10 ms for a shape with all its slopes. A plan has 25 stages, and SQP takes about 150 rounds for a new plan. The project therefore has the same model a second time in C (`dual_catheter_fast.c`, 899 lines). It is worth reading next to your steps: `build` is steps 3 to 5, `hessian_of` is step 6, `solve` step 7, `parameter_slopes` and `describe` steps 8 and 9.

Three things make it fast, besides being compiled:

- **Sums from the tip.** All loads beyond a segment move as one rigid body when it bends. Adding them up once, from the tip to the start, replaces a 72 × 72 matrix for every load (Eq. 18).
- **Better first guesses.** $du/d\theta$ predicts the next shape, so Newton's method starts closer to it.
- **Only the lowest eigenvalues**, and a factorisation that works on four columns at a time.

The adapter is what lets the two exist side by side. Every step only uses `solve`, `add_slopes`, `tip_stiffness` and so on, so whoever provides these names provides the model.

### The code

*step21_compiled.py, lines 1 to 28*

```python
"""Step 21. The same beam in C: the project's compiled model (dual_catheter_fast.c) behind the names of steps
7, 8 and 9. With COMPILED=1 all steps use it, for example

    COMPILED=1 python3 step18_multi_solution.py"""
import sys
from pathlib import Path

import numpy as np

from step01_instrument import AXES, BEND_AT, INNER, N, OUTER
from step02_rotations import cross, rotation

sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))
import dual_catheter_fast as fast

TRANSLATED = {}


def translated(model):
    """The Model of step 6 as the structure that the C code reads."""
    if id(model) not in TRANSLATED:
        struct = fast.Model.nominal(model.p0, [1.0, 0.0, 0.0, 0.0], model.stiffness)
        struct.set(R0=model.R0, weight=[[0.0, 0.0, -model.weight * m.weight] for m in (INNER, OUTER)])
        struct.bend_at = BEND_AT
        if model.walls is not None:
            struct.set_walls(model.walls.points, model.walls.radius)
        TRANSLATED[id(model)] = struct, model  # the model is kept too, so that its id is not used again
    return TRANSLATED[id(model)][0]
```

`translated` hands over what can differ from the project's own numbers: stiffness, start of the beam, weights, the place where a segment bends, and walls.

*step21_compiled.py, lines 31 to 75*

```python
class CompiledBeam:
    """The part of a Beam that the later steps use."""

    def __init__(self, shape, theta, model):
        self.theta, self.model, self.iterations = np.array(theta, float), model, shape.iterations
        self.shape, self.u, self.p = shape, shape.u.reshape(N, 3), shape.nodes.copy()
        self.tips, self.ratios = shape.tips.copy(), shape.ratios.copy()
        self.k, self.weakest, self.a = shape.tip_stiffness, shape.weakest.copy(), shape.alignment

    def __getstate__(self):  # what goes to another process: no pointers into C
        return {name: value for name, value in self.__dict__.items() if name != "shape"}


def solve(theta, u=None, model=None, tol=1e-7, max_step=10.0, max_iter=200):
    if model is None:
        from step06_beam import NOMINAL as model
    shape = fast.solve(translated(model), theta, u, tol=tol, max_step=max_step, max_iter=max_iter)
    return None if shape is None else CompiledBeam(shape, theta, model)


def add_slopes(beam):
    shape = beam.shape
    shape.add_slopes()
    beam.J, beam.d_beam = shape.d_tips.reshape(6, 8).copy(), shape.d_beam.copy()
    beam.stability = np.vstack([shape.d_log_k, shape.d_ratios])
    return beam


def tip_stiffness(beam):
    return beam.k, beam.weakest


def alignment(beam):
    return beam.a


def stability_slopes(beam):
    return beam.stability


def slopes_in_x(beam, x):
    turns = np.column_stack([cross(AXES[0], AXES[1]), cross(AXES[0], AXES[2])])
    D = beam.d_beam  # in ln stiffness (2), turn (3) and shift (3) of the start
    turned = rotation((turns @ x[2:4])[None])[1][0] @ turns
    return np.column_stack([D[:, :2], D[:, 2:5] @ turned, D[:, 5:] @ AXES[1:].T, beam.J[:3, 6:]])
```

A `CompiledBeam` offers the parts of `Beam` that later steps use, but nothing else: there is no `gradient()` or `hessian()`. If you need those, leave `COMPILED` out.

*step21_compiled.py, lines 78 to 110*

```python
if __name__ == "__main__":
    from time import perf_counter

    import step07_solve
    import step08_jacobian
    import step09_stability
    from step01_instrument import SOURCE, off, to_world
    assert step07_solve.solve is not solve, "this check compares the two versions: run it without COMPILED=1"
    rng, worst, seconds, count = np.random.default_rng(0), {}, np.zeros(4), 0
    for _ in range(60):  # random poses of the magnet
        direction, dipole = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        L_outer = rng.uniform(0.04, 0.09)
        place = to_world(np.array([0.1, 0, 0]) + 0.1 * direction)
        theta = np.r_[place, SOURCE * dipole, L_outer + rng.uniform(0.002, 0.04), L_outer]
        clock = [perf_counter()]
        mine = step07_solve.solve(theta)
        clock.append(perf_counter())
        theirs = solve(theta)
        clock.append(perf_counter())
        if mine is None or theirs is None or mine.ratios[0] < 0.05:
            continue
        stability = step09_stability.stability_slopes(step08_jacobian.add_slopes(mine))
        clock.append(perf_counter())
        add_slopes(theirs)
        seconds, count = seconds + np.diff([*clock, perf_counter()]), count + 1
        k = step09_stability.tip_stiffness(mine)[0]
        found = {"tips": (mine.tips, theirs.tips), "Jacobian": (mine.J, theirs.J), "k": (k, theirs.k),
                 "ratios": (mine.ratios, theirs.ratios), "their slopes": (stability, theirs.stability)}
        worst = {name: max(worst.get(name, 0.0), off(*both)) for name, both in found.items()}
    print(f"{count} shapes; Python and C differ by", {name: f"{value:.0e}" for name, value in worst.items()})
    seconds *= 1e3 / count
    print(f"a shape: {seconds[0]:.2f} ms in Python, {seconds[1]:.2f} ms in C")
    print(f"its slopes: {seconds[2]:.2f} ms in Python, {seconds[3]:.2f} ms in C")
```

### Run it

```text
$ python3 step21_compiled.py
39 shapes; Python and C differ by {'tips': '1e-15', 'Jacobian': '3e-13', 'k': '1e-13', 'ratios': '1e-09', 'their slopes': '3e-04'}
a shape: 23.20 ms in Python, 4.34 ms in C
its slopes: 6.69 ms in Python, 0.20 ms in C
```

Two programs that share no code agree to about 14 digits. That is the strongest check of the whole model, because a mistake would have to be made twice.

### Easy to get wrong

- The first import compiles the C code and takes some seconds. `python3 ../scripts/dual_catheter_fast.py` checks it on its own.
- `COMPILED=1` uses the project's tubes and tip magnets. After you have changed those in step 1, or a formula in steps 3 to 6, stay with Python.
- Do not mix the two in one file of plans. `FILE` in step 18 therefore has a different name for each.

## Step 22: Letting go of the tip

**You write** the last piece of the controller: a plan for which the robot lets go of the tip, and takes hold of it again in a better pose.

### The idea

Some starts have no good way out. The magnet pushes at the tip, all firm poses pull, and the way through a gate is long or does not exist. (If the tip lies on the axis of the tubes and nothing weighs it down, it takes no force to hold it. Then the share of the dipole is 0 wherever the magnet is, and the two ways never meet.)

But must the magnet hold the tip all the time? While the tip waits at the start of its path, the tubes can hold it alone, if only the external magnet does not move it. For that, the magnet need not go far away. The two tip magnets point in opposite directions, so what a field does to the tip through one of them, it partly undoes through the other. With the tips about 5.5 mm apart, the two effects cancel. The catheter is **switched off**: the magnet can turn as it likes, and the tip hardly moves. (Chapter 27 of the study guide has the calculation.)

This gives a new kind of first guess, the **regrasp**:

1. Feed the outer catheter until the tip magnets are 5.5 mm apart.
2. Take the magnet round the head to the pose from which the cheapest of all ways on the map starts, and turn it on the way.
3. Draw the outer catheter back to where that pose wants it, and follow the map.

The tip waits for as long as this takes. Every step of waiting costs as much as holding the pose, so a regrasp has to be worth it. SQP then improves the whole motion, as it does with every other first guess.

### The code

*step22_regrasp.py, lines 1 to 31*

```python
"""Step 22. Letting go of the tip and taking hold of it again. Where the two tip magnets are about 5.5 mm
apart, their opposite moments cancel each other: the external magnet can turn as it likes, and the tip hardly
moves. So while the tip waits at the start of its path, the robot can get from any pose to the best one of the
map. Run it with LIGHT=1."""
import os
import pickle
import tempfile
from dataclasses import replace

import numpy as np

from step01_instrument import SOURCE, to_local, to_world
from step07_solve import solve
from step10_arm import DIPOLE, arm, joints_for
from step11_limits import HEAD, MAGNET_STEP, STEP
from step14_state import Path
from step16_plan import plan_from, settle
from step17_map import KINDS
from step18_multi_solution import good

OFF = 0.0055  # m between the two tip magnets: the catheter is switched off
LOGS = os.path.join(tempfile.gettempdir(), "from_scratch_regrasp.pkl")  # the example, for the figures


def moved_by_turning(apart):
    """The magnet above the head turns into six directions. Returns the largest distance between two of the
    six places of the tip (m), if the tip magnets are `apart` from each other."""
    place, six = to_world(HEAD.touching([0.3, 0.0, 1.0])), np.vstack([np.eye(3), -np.eye(3)])
    beams = [solve(np.r_[place, SOURCE * d, 0.080, 0.080 - apart]) for d in six]
    tips = np.array([beam.tips[0] for beam in beams])
    return np.linalg.norm(tips[:, None] - tips, axis=2).max()
```

`moved_by_turning` is an experiment. The controller does not need it, but it shows that the place exists, and where.

*step22_regrasp.py, lines 34 to 61*

```python
def switched_off(z, place, dipole, L_inner, L_outer):
    """z at every step on a way to another pose of the magnet: the outer catheter is fed until the tip magnets
    are OFF apart, the external magnet goes round the head while it turns, and the outer catheter is drawn
    back. None if the arm cannot do that."""
    r, R, _ = arm(z[:6])
    ends, dipoles = np.array([to_local(r), place]), np.array([R @ DIPOLE, dipole])
    sides = np.array([HEAD.distance(p)[1] for p in ends])  # where the skin faces at both ends of the way,
    more = ends - [HEAD.touching(side) for side in sides]  # and how far they are from touching it there
    heading, rise = np.arctan2(dipoles[:, 1], dipoles[:, 0]), np.arcsin(dipoles[:, 2])
    turn = (heading[1] - heading[0] + np.pi) % (2 * np.pi) - np.pi  # about the vertical, the short way
    mix = lambda pair, part: (1.0 - part) * pair[0] + part * pair[1]
    stops = [z, np.r_[z[:7], max(z[7], z[6] - OFF)]]
    steps = [0.0, (stops[1][7] - z[7]) / STEP[7]]
    for part in np.linspace(0.025, 1.0, 40):
        along, up, inner = heading[0] + part * turn, mix(rise, part), mix((z[6], L_inner), part)
        d = np.array([np.cos(up) * np.cos(along), np.cos(up) * np.sin(along), np.sin(up)])
        q = joints_for(stops[-1][:6], to_world(HEAD.touching(mix(sides, part)) + mix(more, part)), d)
        if q is None:
            return None
        before, now = arm(stops[-1][:6]), arm(q)
        turned = np.arccos(np.clip((before[1] @ DIPOLE) @ (now[1] @ DIPOLE), -1.0, 1.0))
        steps.append(max(np.abs(q - stops[-1][:6]).max() / STEP[0], turned / MAGNET_STEP[3],
                         np.abs(now[0] - before[0]).max() / MAGNET_STEP[0]))
        stops.append(np.r_[q, inner, max(inner - OFF, mix((z[7], L_outer), part))])
    steps.append((stops[-1][7] - L_outer) / STEP[7])
    stops.append(np.r_[stops[-1][:7], L_outer])
    when = np.cumsum(1.05 * np.array(steps))
    return np.column_stack([np.interp(np.arange(np.ceil(when[-1]) + 1), when, c) for c in np.array(stops).T])
```

`switched_off` is geometry only; no beam is solved. The magnet has to go round the head and not through it. So the function does not mix the two places, but the directions in which the skin faces there. The dipole turns about the vertical and nods up or down, because the tool has to stay upright. And each of the 40 pieces of the way gets as many steps as the slowest part of the robot needs for it.

*step22_regrasp.py, lines 64 to 84*

```python
def regrasp(the_map, z, u, run):
    """The plan that lets go of the tip and takes hold of it where the cheapest of all ways on the map starts.
    None if there is no good one."""
    V = min(run(the_map.value, [(kind,) for kind in range(len(KINDS))]), key=lambda V: V[0].min())
    best = int(np.argmin(V[0]))  # from this pose, the whole path costs least
    if not np.isfinite(V[0, best]):
        return None
    there = np.r_[the_map.q[best], the_map.L_inner[best], the_map.L_outer[best]]
    first = switched_off(z, the_map.place[best], the_map.dipole[best], *there[6:])
    if first is None:
        return None
    wait = 8 * int(np.ceil((len(first) - 1) / 8))  # so long the tip has to wait
    first = first[np.minimum(np.arange(wait), len(first) - 1)]
    there[:6] = first[-1, :6]  # the last joint may have made a turn more
    then, strains = the_map.motion(the_map.route(V, there, the_map.a[best])[1], there, the_map.u[best])
    part = (np.arange(wait) / wait)[:, None, None]  # switched off, the solver starts from a straight beam
    before = np.where(part < 0.1, u, np.where(part > 0.9, the_map.u[best], 0.0))
    path = replace(the_map.path, wait=wait)
    plan = plan_from(path, np.vstack([first, then]), np.concatenate([before, strains]), "regrasp")
    plan = plan and settle(plan, 0, z, np.zeros(8))
    return plan if plan and good(plan) else None
```

`regrasp` finds its goal in the tables of step 17. `V[0]` is what the whole path costs from each pose, so the smallest entry belongs to the best pose to start from, wherever the robot is now. The rest is known: `route`, `motion`, `plan_from`, `settle` and `good` treat this first guess like any other.

*step22_regrasp.py, lines 87 to 123*

```python
if __name__ == "__main__":
    from multiprocessing import Pool
    from time import perf_counter

    from step13_hold import start_state
    from step15_linear import RealBeam, run, summary
    from step16_plan import PlanController, local_plan
    from step17_map import Map
    from step18_multi_solution import describe

    gaps = 0.003, 0.004, 0.005, 0.006, 0.007, 0.010, 0.020
    print("tip magnets apart (mm):   " + "".join(f"{1e3 * gap:6.0f}" for gap in gaps))
    moved = [1e3 * moved_by_turning(gap) for gap in gaps]
    print("turning moves the tip by  " + "".join(f"{distance:6.2f}" for distance in moved) + " mm")

    path = Path(((87, 0, 0), (92, -11, 3), (104, -13, 2), (113, -5, 6), (115, 3, 12)))
    z, u = start_state(np.array([0.165, 0.0675, 0.0638]), path.at([0.0])[0], 0.075, pull=False)
    clock = perf_counter()
    with Pool() as pool:
        run_all = lambda job, jobs: pool.starmap(job, jobs, chunksize=1)
        the_map = Map(path, run_all)
        print(f"another path, and a start that pushes. Map: {len(the_map.cost)} poses "
              f"({perf_counter() - clock:.0f} s)")
        plans, logs = [local_plan(path, z, u), regrasp(the_map, z, u, run_all)], {}
    for plan in plans:
        print(f"{plan.name}: {describe(plan)}")
        log = run(PlanController(plan.path, plan), plan.path, RealBeam(z, u))
        wait, gap = plan.path.wait, 1e3 * (log["z"][:, 6] - log["z"][:, 7])
        logs[plan.name] = wait, log
        told = f"\n   {summary(log)}"
        if wait:
            moved = 1e3 * log["error"][:wait].max()
            told += (f"\n   the tip waits for {0.1 * wait:.1f} s, and moves by {moved:.2f} mm meanwhile; "
                     f"the tip magnets come as close as {gap[:wait].min():.1f} mm")
        print(told[1:])
    pickle.dump(logs, open(LOGS, "wb"))
    print(f"({perf_counter() - clock:.0f} s)")
```

### Run it

```text
$ LIGHT=1 COMPILED=1 python3 step22_regrasp.py
tip magnets apart (mm):        3     4     5     6     7    10    20
turning moves the tip by    0.69  0.65  0.59  0.74  1.10  2.30  7.23 mm
another path, and a start that pushes. Map: 2046 poses (5 s)
local plan: cost  9.58; in the end magnet at [217.  24. -47.] mm, k 12.9 mN/m, alignment -0.23
   tip error up to 0.00 mm, in the end 0.00 mm; in the end k 13.2 mN/m, alignment -0.25; lowest ratio 0.50
regrasp: cost  6.05; in the end magnet at [213.  18.  58.] mm, k 36.5 mN/m, alignment +0.98
   tip error up to 0.00 mm, in the end 0.00 mm; in the end k 36.7 mN/m, alignment +0.98; lowest ratio 0.83
   the tip waits for 4.8 s, and moves by 0.00 mm meanwhile; the tip magnets come as close as 3.5 mm
(37 s)
```

![Top left: how far the magnet above the head can move the tip by turning. The others: the run of the example with the local plan and with the regrasp. While the tip waits (grey), the two tips come close together, and the magnet swings round from pushing to pulling.](figures/regrasped.svg)

The magnet pushes at the start. The local plan stays with that, and holds the tip with 13 mN/m at the end. The regrasp takes 4.8 s first. In the first two of them the tip magnets come to 4 mm from each other, and the magnet swings round until it pulls. The tip moves by less than 0.01 mm meanwhile. Then it follows its path, and is held nearly three times as firmly at the end.

### When does it pay?

In the project, this plan is the third candidate, next to the best way on the map and the local plan. It is only made if it has a chance to be cheaper than those two. With tip magnets that carry themselves, it was the best plan in 52 of 400 runs, and in 7 of them the only one. With weight it was never the best. There are good regrasps there as well, but a tip that nobody holds sags by 7 mm. So the magnet has to carry it all the time, and the detour costs more than it brings.

### Try it yourself

- **With weight.** Use the start of the S-bend, `example()` of step 15, without `LIGHT=1`. The regrasp exists. It ends in the same pose as the local plan, waits 3.2 s for it, and costs 4.03 instead of 3.64.
- **A shorter wait.** The first guess sets the wait, and SQP cannot change it. But the figure shows that the magnet has arrived after 2.3 s. Make the wait shorter by 0.8 s at a time, start SQP from the plan before, and see how much cheaper it gets.
- **As in the project.** Let `plan_ahead` of step 18 call `regrasp` and put its plan into the list.

### Easy to get wrong

- Taking the joints of the map for the end of the way. The last joint may arrive there one full turn further, which is the same pose, but not for the speed limits. That is why `there[:6]` is replaced.
- Starting the solver with the strains of the first pose all the way. When the catheter is switched off, it is nearly straight, and Newton's method finds that shape best from zero.
- Leaving out the price of waiting. Then the robot would let go of the tip for every small gain.

**In the project:** `switched_off`, `regrasp` and `plan_ahead` in `dual_catheter_multisolution_mpc.py`. There, the magnet may turn either way about the vertical, and the shorter way is taken.

## From your steps to the project

You now have everything that the project has, in its simplest form. This chapter is the bridge to the real files in `scripts/`.

### Where your code lives there

| Your step | Project |
|---|---|
| 1 | `instrument_spec_dual.py` |
| 2 to 8 | `dual_catheter_analytic.py`, and once more in C: `dual_catheter_fast.c` with `dual_catheter_fast.py` |
| 9 | `dual_catheter_configurations.py`, and `stability_slopes` in `dual_catheter_multibranch_mpc.py` |
| 10, 12 | `dual_catheter_multibranch_mpc.py` |
| 11 | `dual_catheter_head_map.py` (the head), `dual_catheter_multisolution_mpc.py` (the margins) |
| 13, 17 | `dual_catheter_paths.py` |
| 14, 15, 16, 18, 22 | `dual_catheter_multisolution_mpc.py` |
| 19 | `dual_catheter_fast.c` |
| 20 | `dual_catheter_adaptive.py` |

A good order for reading: `dual_catheter_analytic.py` first. You will recognise nearly every line. Then `dual_catheter_paths.py`, `dual_catheter_multisolution_mpc.py` and `dual_catheter_adaptive.py`, and the C code last. The names there are a little different: a state is a `Stage`, a plan a `Branch`, a margin a row of `margins`, and `Plan.tight` and `Plan.price` are handled in `priced` and `judged`.

### What the project does beyond your version

| Where | More |
|---|---|
| Map | 8° instead of 15° between the places, 4 instead of 6 mm along the path, five outer lengths. It also keeps softer poses, down to a ratio of 0.3, for comparison |
| Plans | Four prices for the limits, second attempts for a step that failed, more stages where the magnet moves far |
| Vessels | The plan follows the beam from its present shape, because in a vessel there can be several; a limit on the push on the wall |
| Real beam | Slack and lost feed at the groin, friction, a weaker magnet, vessels that are not where the image shows them, `contact.py` as another wall |
| Estimator | Lengths that drift, a learnt correction of the Jacobian, an extra margin for the push between the tip magnets |

### The files that are not in your steps

| File | What it does |
|---|---|
| `dual_catheter_multisolution_study.py` | The studies behind the paper: all controllers on 20 paths, starts that were never used before, random first guesses, weights, learning |
| `dual_catheter_two_sheets.py` | How often there are two ways, one, or none to hold the tip (the census), how good the first guesses for them are, and where the two rings cancel each other |
| `dual_catheter_route_search.py` | Whether several plans, waiting, or other ways to choose bring anything |
| `dual_catheter_snap_margin.py` | How much has to go wrong before a held tip snaps |
| `dual_catheter_equilibria.py` | All stable shapes and ridges along a path, energies, snaps |
| `dual_catheter_lumen_contact.py` | The learning runs again with `contact.py` as the real wall |
| `check_lumen_contact.py`, `check_tip_magnets.py`, `validate_dual_catheter_analytic.py` | Checks of `contact.py`, of the push between the tip magnets, and of all derivatives |
| `dual_catheter_multisolution_numbers.py` | Every number of the results, from the stored runs |
| `plot_dual_catheter_multisolution.py`, `plot_dual_catheter_route_search.py` | The figures |
| `dual_catheter_model.py`, `dual_catheter_mpc_sim.py`, `dual_catheter_mpc_modes.py` | How the project began: the first model, the first MPC on a square, and the preference for attracting or repelling |
| `dual_catheter_multibranch_mpc.py` | The version with two branches and one path. Parts of it are still in use |

### Running the studies

`DUAL_CATHETER_SETUP` says in which setting everything is computed. The results of each setting are in a folder of their own, so nothing is overwritten:

| Setting | External magnet | Weight | Segments bend | What for |
|---|---|---|---|---|
| `50mm` (usual) | 50 × 50 mm | Yes | In the middle | The recommended rig |
| `50mm_weightless` | 50 × 50 mm | No | In the middle | The same, if the tip magnets are balanced |
| `30mm` | 30 × 30 mm | Yes | In the middle | The present magnet |
| `30mm_weightless` | 30 × 30 mm | No | In the middle | The present magnet with balanced tip magnets |
| `first_round` | 30 × 30 mm | No | At the end | The first round of results, now replaced |

```bash
cd proper_research/learning/phase8d_dual_catheter_overlap/scripts
export DUAL_CATHETER_SETUP=50mm
python3 dual_catheter_multisolution_study.py compare unseen tuned restarts weights adapt 10
python3 dual_catheter_equilibria.py 6
python3 dual_catheter_two_sheets.py census guesses changes neutral 10
python3 dual_catheter_snap_margin.py 10
python3 dual_catheter_multisolution_numbers.py
python3 plot_dual_catheter_multisolution.py
```

The first of these takes one to two hours on 10 cores for each setting. Every run is stored as soon as it is done, so you can stop and go on. To repeat a study, delete its folder in `runs/phase8d_dual_catheter_overlap_wide_ring_weight_50mm/multisolution/`. (The other settings have folders of their own, with `weight_30mm`, `no_weight_50mm` and `no_weight_30mm` at the end.)

## Changing things

### Small changes

| You want | Change | Then |
|---|---|---|
| Another path | Add corners in mm to `PATHS` (step 14). The first one must be at least 4 mm further out than the outer catheter is long | Run steps 15 and 18 with it in `example` |
| Another external magnet | `SIZE` in step 1. Its strength and the distance from the head follow | All steps from 13 on. The map tells you whether it is strong enough |
| Other tubes or tip magnets | The numbers in step 1 | Run the checks of steps 1 to 9. The comparison with the project no longer applies |
| Another head, or none | `Head` in step 11. For none, make its axes very small | Step 18: the map has to be made again |
| Another weight | The constants at the top of step 15 | Compare `parts` of the plans: they show which term the controller pays for |
| A slower robot | `STEP` and `MAGNET_STEP` in step 11 | Give the path more steps as well |
| More steps ahead for the linear MPC | `horizon` in step 15 | It still cannot see round the head. Try it |
| No weight | `GRAVITY` in step 1, or `Model(weight=False)` for one beam | The map finds many more poses that push. See the next section |

### A new limit

Add a row to `robot_margins` (step 11): a distance that is positive while the limit holds, divided by a sensible unit, and its slope in $z$. Everything after it (all controllers, the plans, the map, and `allowed`) picks it up by itself. Test the slope with the check of step 11.

### A new term in the cost

Say you want the controllers to prefer attraction, with a term $(1 - a)^2$. You need its value and its slope for every state (`look` and `slopes` in step 14), and then the same line in three places of step 16: `cost_of` (the value), `best_change` (value times slope, and slope times slope for the curvature), and `slope` inside `learn_bend`. If the first two do not match, the QP promises gains that never come, `good` gets small, and SQP stops early. That is the sign to look for.

### A new load

Step 5 promised that a new load needs no change anywhere else. Try it with a steady pull on the tip, from the blood that streams past, or from a thread with which you measure the tip stiffness on the rig. In step 6, add this function (and `Load` to the import from step 5),

```python
def steady_pull(beam, force):
    """A constant force (N, in the robot's frame) on the front end of the inner catheter."""
    c = beam.p[INNER.node] + INNER.length * beam.t[INNER.node]
    return Load("pull", INNER.node, INNER.length, c, F=force, energy=-float(force @ c))
```

and in `Beam.__init__`, before the walls, `self.loads.append(steady_pull(self, np.array([0.0, 2e-4, 0.0])))`. A constant force does not change when the beam moves, so $T = Q = V = 0$, and that is all. The checks of steps 6 and 8 pass at once, including the Jacobian. In the example of step 7, this pull of 0.2 mN to the side moves the tip by 8 mm.

The weight of the tip magnets came into the project in the same way. It was left out at first, because it looked small: 0.25 and 0.30 mN in blood. But the external magnet only pushes or pulls the inner tip magnet with 0.1 to 1.2 mN. With the weight, most poses that push the tip away can no longer hold it, and all studies had to be done again. **Before you leave something out, compare it with the forces that are there.**

### Another rule for the segments

A smooth beam is not made of 24 straight pieces, so the pieces need a rule: where in each segment does the bend sit? The first version of this project had it at the end, `BEND_AT` = 1. Now it is in the middle, 0.5. Change that one number, and all checks still pass, because each rule has its own exact derivatives. But only one of them is close to a real beam. This is how far the tip is from that of a beam with six times as many segments:

| State | Tip off, bend at the end | Tip off, bend in the middle | $k$, at the end | $k$, in the middle | $k$, fine beam |
|---|---|---|---|---|---|
| Start of the example | 0.04 mm | 0.005 mm | 54.1 | 47.2 | 47.2 mN/m |
| End of the best plan | 0.6 mm | 0.03 mm | 81.7 | 82.8 | 82.6 mN/m |
| `example_theta(180)` | 1.3 mm | 0.02 mm | 26.8 | 23.8 | 23.7 mN/m |
| `example_theta(210)`, soft and strongly bent | 3.8 mm | 0.08 mm | 23.3 | 17.8 | 17.6 mN/m |

The difference costs nothing to compute. **Exact derivatives do not make a model right.** They are exact for the model that you have. That is why you should compare it with a finer one as well.

### To the real robot

Four things have to be replaced, and nothing else:

| In the simulation | On the rig |
|---|---|
| `RealBeam.move(z)` | Send the joints and the two lengths. The project has `RobotSink` and `AdvancerSink` for this, in `proper_research/hardware/online/` |
| `real.beam.tips[0]` | The tip from the camera (`CameraSource`). It has to be in 3D; the present camera sees one plane only |
| `real.z` | The *measured* joints, not the commanded ones |
| The loop in `run` | A clock with 0.1 s steps (`OnlineMPCRunner`), and a plan that is ready in time |

The order matters: `Estimator.update` with the new tip, then `controller.step`, then `allowed`, then the robot. Add the delay before the first run. The command that is computed now takes effect one or two steps later, so plan from the state at that time. The delay-aware MPC of the single catheter does this already.

## When something does not work

| What you see | Likely cause | Look at |
|---|---|---|
| The gradient check fails | A lever with the wrong point, or a load on the wrong segments | Step 3, `first` in step 5 |
| Gradient right, Hessian wrong | See the table in step 6 | Steps 5 and 6 |
| `solve` returns `None` often | Tip too close to the external magnet; lengths swapped; mm instead of m | `print(theta)` |
| The tip leaves the plane although the magnet is in it | A cross product in the local frame; an odd number of charges on a circle | Steps 1 and 5 |
| Jacobian right in free space, wrong in a vessel | Compared at a pose where a point just begins to touch; `load.part` left out | Steps 8 and 19 |
| The QP returns `None` | `band` too small; not a number in the slopes | Step 12 |
| A linear controller moves in jerks | Slopes not multiplied by `STEP`; `v_last` not kept | Step 15 |
| SQP stops at once | Cost and QP do not belong together. Print `good`: it should be near 1 for small steps | Step 16 |
| SQP creeps | Full weight on the tip error from the start, or curvature not learnt | `settle`, `learn_bend` |
| `usable` rejects a good plan | The beam reaches the pose by another shape. Look at where the tip first differs | Step 16 |
| "No way there" for all six kinds | The magnet cannot get to the next good pose in time. Let the tip wait, let go of it, or try another `L_outer`, or more lengths in `OUTER` | Steps 17, 18, 22 |
| The robot stands still, the error grows | The plan goes through a limit, `allowed` stops it. Or a dead end, as in the light scene | `improved` in step 16, `plan_ahead` in step 18 |
| Learning makes it worse | Steps standing still (see above); measured tip and `z` not from the same moment | Step 20 |
| Different numbers with `COMPILED=1` | You changed the Python model, but not the C code | Step 21 |
| Everything is as before, although you changed a step | An old file with the plan or the map in the temporary folder | Run step 18 again |

Three habits save most of the time:

1. **Test a formula the moment it is written.** A wrong derivative does not crash. It makes everything after it a little worse, and you will look for the reason in the controller.
2. **Look at the parts of a cost, not at the sum.** They say at once whether the problem is tracking, stability, motion or limits.
3. **Draw the beam.** `beam.p @ AXES.T` after subtracting `P0`, and three lines of matplotlib, show in a second what a list of numbers hides.

## All numbers in one place

| Quantity | Value | Step |
|---|---|---|
| Inner tube, outside / inside | 1.8 / 1.2 mm | 1 |
| Outer tube, outside / inside | 3.5 / 2.5 mm | 1 |
| Young's modulus, Poisson's ratio | 2.4 MPa, 0.48 | 1 |
| $EI$ inner / outer / both | 0.99 / 13.1 / 14.1 N mm² | 1 |
| Segments: overlap / inner tube alone | 14 / 10 | 1 |
| Inner tip magnet, ring | 2.0 / 1.2 mm, 2 mm long, 4.64 mA m² | 1 |
| Outer tip magnet, ring | 3.5 / 2.5 mm, 1 mm long, 5.44 mA m², opposite | 1 |
| Weight of the inner / outer tip magnet in blood | 0.254 / 0.298 mN | 1 |
| External magnet, cylinder | 50 × 50 mm, 113 A m² (light scene: 30 × 30 mm, 24.5 A m²) | 1 |
| Where a segment bends | In its middle, 0.5 | 1 |
| Start of the beam in the robot frame | (0.6706, −0.7197, −0.0396) m | 1 |
| Charges per face, tips over / under 4 mm apart | 6 and 16 / 12 and 20 | 5 |
| Magnet below the flange | 0.43 m | 10 |
| Step of the controllers | 0.1 s | 11 |
| Speed limits, joints / feed | 0.02 rad / 3 mm per step | 11 |
| Speed limits of the magnet, per axis | 5 mm / 0.03 rad per step | 11 |
| Lengths, inner / outer | 40 to 150 / 30 to 135 mm | 11 |
| Keep-out round the insertion point | 150 mm | 11 |
| Head | 220 × 152 × 194 mm, 36 mm (light scene: 22 mm) from skin to the middle of the magnet | 11 |
| Lowest height of the magnet | 60 mm below the insertion point | 11 |
| Least stiffness ratio | 0.5 | 11 |
| Path / hold | 192 (loop: 256) / 48 steps | 14 |
| Weights: tip error, motion, its change, stability | $4\cdot10^6$ m⁻², 1, 4, 0.002 | 15 |
| Knee of the tip error | 0.5 mm | 15 |
| Horizon of the linear MPC | 15 steps | 15 |
| Extra weight of the last stage | 24 steps | 16 |
| Prices of the robot's limits | 1, then 1000 per 5 mm | 16 |
| Map: along the path / round the head / outer lengths | 6 mm / 15° / 40, 50, 60, 70 mm | 17 |
| Largest share of the dipole that still gets a try | 1.1 | 17 |
| Waiting times that are tried | 0, 0.8, 1.6, 2.4, 3.2, 4.8, 6.4, 9.6, 12.8 s | 18 |
| Stiffness of a wall | 60 N/m at each point | 19 |
| Samples of the estimator | 13, 8 steps apart | 20 |
| Assumed spread: stiffness, angle, shift, length | 25 %, 3.4°, 1.5 mm, 2 mm | 20 |
| Distance of the tip magnets at which the catheter is switched off | 5.5 mm | 22 |
