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

    def factor(weight):  # of P + G' diag(weight) G, in banded form
        K = (P + Gt @ G.multiply(weight[:, None]).tocsr()).tocoo()
        lower, banded = K.row >= K.col, np.zeros((band + 1, len(q)))
        banded[(K.row - K.col)[lower], K.col[lower]] = K.data[lower]
        return cholesky_banded(banded, lower=True), True

    def longest(pairs):  # how far one can go before a number that must stay positive reaches 0
        return min([1.0] + [0.995 * np.min(-v[dv < 0] / dv[dv < 0], initial=np.inf) for v, dv in pairs])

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
