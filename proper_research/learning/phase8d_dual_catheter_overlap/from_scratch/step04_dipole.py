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
