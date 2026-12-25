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


# With t = |w|, five functions of the angle are needed. As power series in t^2 they are exact at t = 0 too:
#   a = sin(t)/t,  b = (1 - cos t)/t^2,  c = (t - sin t)/t^3,  db = b'(t)/t,  dc = c'(t)/t
n = np.arange(15)
one_over = lambda first: 1.0 / np.array([float(factorial(2 * i + first)) for i in n])  # 1 / (2n + first)!
SERIES = (-1.0) ** n * np.array([one_over(1), one_over(2), one_over(3),
                                 -2.0 * (n + 1) * one_over(4), -2.0 * (n + 1) * one_over(5)])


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
