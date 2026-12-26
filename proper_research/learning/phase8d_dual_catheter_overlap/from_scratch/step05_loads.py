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
