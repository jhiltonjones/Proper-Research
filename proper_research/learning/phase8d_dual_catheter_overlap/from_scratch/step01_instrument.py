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

# --- how the beam is cut into segments ---------------------------------------------------------
N_OVERLAP, N_EXPOSED = 14, 10  # where both tubes are, and where only the inner one is
N = N_OVERLAP + N_EXPOSED
BEND_AT = 0.5  # a segment runs straight, turns at this part of its length, and runs straight again
E = np.array([-1.0, 0.0, 0.0])  # towards the tip, in the frame of a segment
# Eq. 1: the lengths of the 24 segments are DH_DL @ [L_inner, L_outer]
DH_DL = np.vstack([np.tile([0.0, 1.0 / N_OVERLAP], (N_OVERLAP, 1)),
                   np.tile([1.0 / N_EXPOSED, -1.0 / N_EXPOSED], (N_EXPOSED, 1))])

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
