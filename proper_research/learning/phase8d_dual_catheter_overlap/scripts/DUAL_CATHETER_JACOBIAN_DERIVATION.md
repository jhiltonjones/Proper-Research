# Two catheters with opposite-facing tip magnets: model and Jacobian

- Code: `dual_catheter_analytic.py` (comments refer to the equation numbers here)
- Checks: `validate_dual_catheter_analytic.py`
- MPC run using it: `dual_catheter_mpc_sim_analytic.py`

The existing code does not use these files: the single-catheter model
(`simulation/magnetic_beam/`), `dual_catheter_model.py` and
`dual_catheter_mpc_sim.py` work exactly as before.

## What stays and what changes

The last step is the same as for one catheter. At equilibrium the energy
gradient is zero, and differentiating that condition gives

```math
J_\theta = P_\theta - P_u H^{-1} G_\theta
```

Everything that goes into it changes:

| | One catheter (`magnetic_beam`) | Two catheters |
|---|---|---|
| Magnetic energy | $-\int m\cdot B\ ds$ along the magnetic tip | two point magnets of opposite sign, plus their effect on each other |
| Magnetic load | force and torque per unit length | one force and one torque per magnet |
| Which sections are loaded | one continuous beam | overlap: both magnets, partly cancelling. Exposed tube: inner magnet only |
| Stiffness | one profile $K(s)$ | $K_i + K_o$ in the overlap, $K_i$ beyond it (14 times softer in bending) |
| Inputs $\theta$ | 7 (one length) | 8 (two lengths) |
| Outputs | one tip (3) | two tips (6) |
| $H$ and $G_\theta$ | finite differences of the gradient | closed form |

## 1. Geometry

The tubes are bonded, so they are one beam with a change of stiffness where
the outer tube ends:

```
base                          node 14                      node 24
 o========= overlap ============o-------- exposed ------------o
   both tubes, K_i + K_o      <- M_o     inner tube, K_i       -> M_i
   length L_o, 14 segments             length L_i - L_o, 10 segments
```

The unknowns are the strains $u_j$ of each segment (one twist, two
curvatures), so $u$ has 72 entries. Segment lengths:

```math
h_j = \frac{L_o}{14} \quad (j < 14), \qquad h_j = \frac{L_i - L_o}{10} \quad (j \ge 14) \qquad (1)
```

With $e = (-1, 0, 0)$ pointing towards the tip in the body frame:

```math
p_{j+1} = p_j + h_j R_j e, \qquad R_{j+1} = R_j \exp\left([h_j u_j]_\times\right) \qquad (2)
```

Straining segment $j$ turns everything beyond it, as a rigid body, about
$p_{j+1}$. So for any point $x$ fixed to node $n > j$, with $\phi_n$ the
rotation of that node:

```math
\frac{\partial \phi_n}{\partial u_j} = W_j = h_j R_j J_l(h_j u_j), \qquad
\frac{\partial x}{\partial u_j} = -[x - p_{j+1}]_\times W_j \qquad (3)
```

Both are zero for $j \ge n$. $J_l$ is the left Jacobian of the rotation:

```math
J_l(w) = I + b[w]_\times + c[w]_\times^2, \qquad b = \frac{1-\cos|w|}{|w|^2}, \qquad c = \frac{|w| - \sin|w|}{|w|^3}
```

## 2. Energy: where the opposite direction enters

Each magnet is a dipole fixed to the end of its own tube, centred at
$c_a = p_{n_a} + \tfrac{1}{2}\ell_a R_{n_a} e$, half a magnet length past the
node. The two moments have opposite signs:

```math
M_i = +\mu R_{24} e, \qquad M_o = -\mu R_{14} e
```

```math
\Pi = \frac{1}{2}\sum_j h_j u_j^T K_j u_j - M_i\cdot B(c_i) - M_o\cdot B(c_o) - M_i\cdot B_o(c_i) \qquad (4)
```

$B$ is the field of the external magnet. $B_o(c_i)$ is the field of the outer
tip magnet at the inner one, which has no equivalent with one catheter. The
sign of $M_o$ is the only place the opposite direction is put in; everything
below inherits it.

## 3. Force and torque on each magnet

With $\rho = c - r_s$, $n = \rho/|\rho|$, $\kappa = \mu_0/4\pi$, a source of
moment $m$ and a tip magnet of moment $M$:

```math
\begin{aligned}
B &= \frac{\kappa}{|\rho|^3}\left(3(m\cdot n)n - m\right) \\
G &= \frac{\partial B}{\partial \rho} = \frac{3\kappa}{|\rho|^4}\left((m\cdot n)I + m n^T + n m^T - 5(m\cdot n)nn^T\right) \\
F &= G M, \qquad \tau = M \times B \\
T &= \frac{\partial F}{\partial \rho} = \frac{3\kappa}{|\rho|^5}\Big(M m^T + m M^T + (m\cdot M)I - 5\big(q n^T + n q^T + (m\cdot M)nn^T + (m\cdot n)(M\cdot n)I\big) + 35(m\cdot n)(M\cdot n)nn^T\Big)
\end{aligned} \qquad (5)
```

where $q = (m\cdot n)M + (M\cdot n)m$. All of these are linear in $M$, so
reversing a magnet reverses its force, its torque and their derivatives.

## 4. Equilibrium

```math
g_j = \frac{\partial \Pi}{\partial u_j} = h_j K_j u_j - W_j^T v_j = 0, \qquad
v_j = \sum_{a:\, n_a > j} \left(\tau_a + (c_a - p_{j+1}) \times F_a\right) \qquad (6)
```

This is the single-catheter virtual-work gradient (`-∫(f·dp + τ·dθ)ds` in
`magnetic_energy_gradient_u_virtual_work_analytic`), with the integral replaced
by a sum over magnets. $v_j$ is the moment the magnets send through segment $j$.
Only magnets beyond segment $j$ count, so the overlap carries both and the
exposed tube carries only the inner one. In-plane values at the MPC start
state (µN·m):

| | Base | End of overlap | Start of exposed | Tip |
|---|---|---|---|---|
| Inner magnet | +50.0 | +26.4 | +25.5 | +17.2 |
| Outer magnet | -12.5 | -4.6 | 0 | 0 |
| Net | +37.5 | +21.8 | +25.5 | +17.2 |

The outer magnet works against the inner one here. If both faced the same
way, the tip would deflect 22.5 mm instead of 17.4 mm.

## 5. Hessian

This is where the opposite directions matter most. For $k \ge j$ (segment $j$
nearer the base), with $C_j = \partial c_a/\partial u_j$ from Eq. 3:

```math
\begin{aligned}
H_{kj} = \sum_{a:\, n_a > k} \Big( &- W_k^T [M_a]_\times [B_a]_\times W_j - C_k^T T_a C_j - C_k^T [F_a]_\times W_j \\
&+ C_k^T G_a [M_a]_\times W_j + \left(C_j^T G_a [M_a]_\times W_k\right)^T \Big) \\
&+ \delta_{kj}\left(h_j K_j + W_j^T [v_j]_\times W_j - D_j\right)
\end{aligned} \qquad (7)
```

and $H_{jk} = H_{kj}^T$. $D_j$ is the derivative of $W_j^T v_j$ with $R_j$ and
$v_j$ held fixed. With $w = h_j u_j$ and $y = R_j^T v_j$:

```math
D_j = h_j^2\left( b[y]_\times - \frac{b'}{|w|}(w\times y)w^T + \frac{c'}{|w|}\left((w\cdot y)w - |w|^2 y\right)w^T + c\left((w\cdot y)I + w y^T - 2 y w^T\right)\right)
```

| Term | Meaning |
|---|---|
| `Wᵀ[M]×[B]×W` | alignment: a magnet pointing along the field resists turning, one pointing against it wants to flip |
| `CᵀTC` | moving a magnet through a non-uniform field changes the force on it |
| `CᵀG[M]×W` and its transpose | turning a magnet changes the force on it |
| `Cᵀ[F]×W`, `Wᵀ[v]×W`, `D` | the lever arms and bending axes turn with the beam |

If the field is similar at both magnets, the one pointing against it softens the
beam. The table gives the smallest and largest
eigenvalues of $H$ relative to the elastic stiffness, at the start state (below
1 is softer than the beam alone, above 1 is stiffer):

| Magnets included | Smallest, $\lambda$ | Largest |
|---|---|---|
| None | 1 | 1 |
| Outer only ($M_o\cdot B$ = +10.1 µJ, along the field) | 0.985 | 1.18 |
| Inner only ($M_i\cdot B$ = -7.9 µJ, against the field) | 0.098 | 1.40 |
| Both | 0.160 | 1.43 |

- The inner magnet makes the beam's softest shape about 10 times softer. The
  outer magnet, facing the other way, gives part of that stiffness back.
- The Jacobian contains $H^{-1}$, so a small $\lambda$ means a very sensitive tip.
- $\lambda = 0$ is a snap. The beam jumps to another shape and no Jacobian
  exists there. `Solution.stiffness_ratio` returns $\lambda$ as a warning.
- Giving the outer magnet the inner one's sign at this shape drops $\lambda$ to
  0.018 and makes the Jacobian wrong by more than a factor of 10.

## 6. The tip magnets acting on each other

The last term of Eq. 4 needs no new formulas. It is Eqs. 5-7 again with the
outer tip magnet as the source ($r_s \to c_o$, $m \to M_o$), acting on the
exposed segments only. On every segment before both magnets the pair cancels:

```math
\tau_i + \tau_o + c_i \times F_i + c_o \times F_o = 0 \qquad (8)
```

Opposed magnets repel, but mostly along the beam, so the effect on bending is
small until the gap nearly closes (same inputs, $L_i$ = 100 mm):

| Gap $L_i - L_o$ | Inner tip moves | Jacobian changes |
|---|---|---|
| 15 mm or more | 0.001 mm or less | under 0.1% |
| 10 mm | 0.006 mm | 0.1% |
| 6 mm | 0.02 mm | 0.7% |
| 4 mm | 0.06 mm | 4.5% |
| 3 mm | 0.19 mm | 33% |

`dual_catheter_model.py` leaves this term out. Over the last MPC run (gaps of
18-27 mm) that makes less than 0.001 mm of difference. Treat the 3-4 mm rows as
rough: a point dipole is a poor approximation that close, and below 2 mm the
two magnets (each 2 mm long) would overlap.

## 7. Derivatives with respect to the inputs

$\theta = [r_s, m_s, L_i, L_o]$. For the external magnet's position and moment,
at fixed strain:

```math
\frac{\partial g}{\partial r_s} = \sum_a \left(W^T [M_a]_\times G_a + C^T T_a\right), \qquad
\frac{\partial g}{\partial m_s} = -\sum_a \left(W^T [M_a]_\times \frac{\partial B_a}{\partial m} + C^T G(\rho_a; M_a)\right) \qquad (9)
```

with $\partial B/\partial m = \kappa(3nn^T - I)/|\rho|^3$, and $G(\rho; M)$
meaning Eq. 5 with $m$ replaced by $M$.

For a length $L$, let a prime mean $\partial/\partial L$ at fixed strain. $L_o$
stretches the overlap ($h' = 1/14$) and shrinks the exposed part
($h' = -1/10$). $L_i$ only stretches the exposed part ($h' = 1/10$).

```math
\begin{aligned}
\phi'_{j+1} &= \phi'_j + h'_j R_j u_j, \qquad p'_{j+1} = p'_j + h'_j R_j e + h_j \phi'_j \times R_j e \\
\frac{\partial g_j}{\partial L} &= h'_j\left(K_j u_j - R_{j+1}^T v_j\right) - W_j^T\left(v'_j - \phi'_j \times v_j\right)
\end{aligned} \qquad (10)
```

$v'_j$ is Eq. 6 differentiated with $M'_a = \phi'_{n_a} \times M_a$ and
$c'_a = p'_{n_a} + \tfrac{1}{2}\ell_a \phi'_{n_a} \times R_{n_a} e$.

Summing $\phi'$ for $L_o$ gives the mean curvature of the overlap minus the mean
curvature of the exposed tube. In words, extending the outer catheter swaps
soft, curved tube for stiff, straighter tube, which is why it reduces the
deflection.

## 8. The Jacobian

The measured tips are $y_a = p_{n_a} + \ell_a R_{n_a} e$. Their strain
derivatives come from Eq. 3:

```math
P_u = \begin{bmatrix} \partial y_i/\partial u_{0\ldots13} & \partial y_i/\partial u_{14\ldots23} \\ \partial y_o/\partial u_{0\ldots13} & 0 \end{bmatrix} \qquad (11)
```

The zero block says that strain beyond the outer tip cannot move it directly.
The inner catheter still affects the outer tip through $H^{-1}$. With
$P_\theta$ from $p'$ and $\phi'$ (zero for $r_s$ and $m_s$):

```math
\frac{du}{d\theta} = -H^{-1}G_\theta, \qquad J_\theta = P_\theta - P_u H^{-1} G_\theta \in \mathbb{R}^{6\times 8} \qquad (12)
```

The robot chain is unchanged. With $J_v$ and $\omega_i$ the linear part and the
joint axes of the UR geometric Jacobian:

```math
J = \begin{bmatrix} J_r J_v + J_m\left[\omega_1\times m_s \;\cdots\; \omega_6\times m_s\right] & J_{L_i} & J_{L_o} \end{bmatrix} \in \mathbb{R}^{6\times 8} \qquad (13)
```

## Checks

| Compared with | Largest difference |
|---|---|
| Autograd: energy, $g$, $H$, $G_\theta$, $P_u$, $P_\theta$ at random 3D shapes | 2e-14 relative |
| Finite differences of re-solved equilibria: $J_\theta$ | 3e-6 relative |
| Existing LBFGS solver, both from a straight beam: tip positions | 2e-6 mm |
| Closed-loop MPC, original run's 9.5 mm square and 24 steps | same tracking (0.07 mm mean, 0.29 mm max), joints within 0.0003 rad |

The solver reached a stable shape from a straight beam in 1000 of 1000 random
poses. One solve plus Jacobian takes 3-5 ms, against 3-4 s for `linearize()`
in the MPC script. A full MPC run takes about 4 s instead of about 3 minutes.

## Using it

To run the MPC with this model:

```
python3 dual_catheter_mpc_sim_analytic.py
```

It imports the original MPC script, swaps in `linearize` and `q_to_output` from
`dual_catheter_analytic.py`, uses 48 steps, and saves to its own folder,
`mpc_sim_analytic`. The last run tracked an 11.9 mm square with 0.02 mm mean and
0.16 mm maximum error.

Squares of up to 17 mm track well in 48 steps:

| Side | Steps | Inner tip error, mean / max |
|---|---|---|
| 9.5 mm | 48 | 0.02 / 0.09 mm |
| 12 mm | 48 | 0.02 / 0.17 mm |
| 15 mm | 48 | 0.05 / 0.25 mm |
| 17 mm | 48 | 0.04 / 0.18 mm |
| 18 mm | 48 | 1.27 / 7.96 mm |
| 18 mm | 96 | 0.03 / 0.42 mm |
| 22 mm | 48 | 0.27 / 3.19 mm |
| 22 mm | 96 | 8.09 / 31.89 mm |

`DUAL_CATHETER_MPC_GUIDE.md` explains the change above 17 mm.

The search in the MPC script that sizes the square is not reliable. It stops
after 12 iterations, and changing the start state by about 1e-6 (rad and m)
moves its answer anywhere between 25 and 60 mm of reach. The 27.2 mm it gave for
the original run is one of those stopping points, not the maximum.

For other uses, `solve()` returns the shape and
`solve(...).configuration.jacobian()` returns $J_\theta$. With `mutual=False`
the magnet-to-magnet term is dropped, and the model matches
`dual_catheter_model.py` to solver precision.

## Not included

- **Wall contact and gravity.** The single-catheter model supports both. Each
  would add its own terms to $g$, $H$ and the length columns of $G_\theta$.
- **Clearance or sliding between the tubes.** They are treated as bonded.
- **Magnet shape.** Each magnet is a point dipole at its centre.
- **The external magnet's body.** Nothing stops the tip from entering it. The
  point-dipole energy has no lower bound there, so `solve` reports that it did
  not converge and `linearize` raises an error.
