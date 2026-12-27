# Two catheters with opposite-facing tip magnets: model and Jacobian

- Code: `dual_catheter_analytic.py` (comments refer to the equation numbers here), and the same in C with vessel
  walls: `dual_catheter_fast.c`
- Checks: `validate_dual_catheter_analytic.py`, `dual_catheter_fast.py` for the walls, and `check_tip_magnets.py`
  for the two tip magnets
- MPC run using it: `dual_catheter_mpc_sim_analytic.py`

**What is new since the first version.** The two tip magnets have a weight, and each segment bends in its middle
instead of at its end (Eq. 2). Section 10 has the two ways to hold the tip from one place of the magnet, and where the two
tip magnets cancel each other. Section 11 has the distance to a snap. `DUAL_CATHETER_SETUP` chooses what is modelled
(`instrument_spec_dual.py`):

| `DUAL_CATHETER_SETUP` | External magnet | Weight | Segments bend |
|---|---|---|---|
| `50mm` (if nothing is said) | 50 × 50 mm, 113.3 A m² | yes | in the middle |
| `50mm_weightless` | 50 × 50 mm | no | in the middle |
| `30mm` | 30 × 30 mm, 24.5 A m² (the paper's) | yes | in the middle |
| `30mm_weightless` | 30 × 30 mm | no | in the middle |
| `first_round` | 30 × 30 mm | no | at the end, as in `dual_catheter_model.py` |

The numbers in sections 4 to 6 and under "Using it" are for `first_round`, because the older scripts that they
compare with have no weight. The outer ring is the one that fits over the inner catheter (3.5/2.5 mm, 1 mm long). The
ring of the paper (2.0/1.2 mm) does not; `DUAL_CATHETER_RING=paper` brings it back.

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
| Magnetic energy | $-\int m\cdot B\ ds$ along the magnetic tip | two magnets of opposite sign, plus their push on each other |
| Magnetic load | force and torque per unit length | one force and one torque per magnet |
| Weight | of the whole beam | of the two magnets. In blood, the tubes weigh nearly nothing |
| Which sections are loaded | one continuous beam | overlap: both magnets, partly cancelling. Exposed tube: inner magnet only |
| Stiffness | one profile $K(s)$ | $K_i + K_o$ in the overlap, $K_i$ beyond it (14 times softer in bending) |
| Inputs $\theta$ | 7 (one length) | 8 (two lengths) |
| Outputs | one tip (3) | two tips (6) |
| $H$ and $G_\theta$ | finite differences of the gradient | closed form |
| Vessel walls | in $H$ and $G_\theta$ by finite differences | closed form, one more kind of load (section 9) |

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

Each segment runs straight for half of its length, turns there by its whole bend, and runs straight again. With
$e = (-1, 0, 0)$ pointing towards the tip in the body frame, and $\bar p_j$ for the place where it turns:

```math
\bar p_j = p_j + \tfrac{1}{2}h_j R_j e, \qquad R_{j+1} = R_j \exp\left([h_j u_j]_\times\right), \qquad
p_{j+1} = \bar p_j + \tfrac{1}{2}h_j R_{j+1} e \qquad (2)
```

(In the code, the part of the length before the turn is `BEND_AT` = 0.5. In the first version it was 1: the
segment turned at its end.) Why the middle: a piece of a circle ends where two straight halves with one corner end, up
to an error of the third order in the angle. With the corner at the end, the error is of the second order, and all
segments add up in the same direction. Against 144 segments, the inner tip is now 0.005 to 0.08 mm off instead of 0.04 to 3.8 mm, and
its stiffness 0 to 1 % instead of 1 to 30 % (four poses of the 50 mm magnet).

Straining segment $j$ turns everything beyond it, as a rigid body, about
$\bar p_j$. So for any point $x$ fixed to node $n > j$, with $\phi_n$ the
rotation of that node:

```math
\frac{\partial \phi_n}{\partial u_j} = W_j = h_j R_j J_l(h_j u_j), \qquad
\frac{\partial x}{\partial u_j} = -[x - \bar p_j]_\times W_j \qquad (3)
```

Both are zero for $j \ge n$. $J_l$ is the left Jacobian of the rotation:

```math
J_l(w) = I + b[w]_\times + c[w]_\times^2, \qquad b = \frac{1-\cos|w|}{|w|^2}, \qquad c = \frac{|w| - \sin|w|}{|w|^3}
```

## 2. Energy: where the opposite direction enters

Each magnet is fixed to the end of its own tube, with its centre at
$c_a = p_{n_a} + \tfrac{1}{2}\ell_a R_{n_a} e$, half a magnet length past the
node. In the field of the external magnet it is a dipole. The two moments have
opposite signs:

```math
M_i = +\mu R_{24} e, \qquad M_o = -\mu R_{14} e
```

```math
\Pi = \frac{1}{2}\sum_j h_j u_j^T K_j u_j - M_i\cdot B(c_i) - M_o\cdot B(c_o) + \Pi_{io} - w_i\cdot c_i - w_o\cdot c_o \qquad (4)
```

$B$ is the field of the external magnet. $\Pi_{io}$ is the energy between the
two tip magnets (section 6), which has no equivalent with one catheter.
$w_a = -(\varrho_{\text{magnet}} - \varrho_{\text{blood}})\,V_a\,g\,\hat z$ is the weight of a magnet in blood: 0.25 mN for the
inner one, 0.30 mN for the outer one (7500 and 1060 kg/m³). That is as much as the forces of the external magnet, so
it cannot be left out. The tubes can: silicone (1030 kg/m³) has nearly the density of blood. They even float a little,
by 0.4 and 1.4 µN per mm, which would lift the tip by about 5 % of what the magnets pull it down. In air they would weigh 14 and
48 µN per mm, more than the magnets, so the rig needs water or a fluid like blood. The
opposite direction only enters through the sign of $M_o$ and of the charges of
the outer magnet in $\Pi_{io}$; everything below inherits it.

## 3. Force and torque, and how they change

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

When the magnet moves by $dc$ and turns by $d\phi$, they change by

```math
dF = T\,dc - Q\,d\phi, \qquad d\tau = -Q^T dc + V^T d\phi
```

Every load in this document has this form. Only the five quantities differ:

| Load | $F$ | $\tau$ | $T$ | $Q$ | $V$ |
|---|---|---|---|---|---|
| A tip magnet in the external field | $GM$ | $M\times B$ | Eq. 5 | $G[M]_\times$ | $[M]_\times[B]_\times$ |
| The inner tip magnet, pushed by the outer one (section 6) | $\sum F_a$ | $\sum \rho_a\times F_a$ | $\sum T_a$ | $\sum T_a[\rho_a]_\times$ | $\sum [\rho_a]_\times\left([F_a]_\times - T_a[\rho_a]_\times\right)$ |
| The weight of a tip magnet | $w_a$ | 0 | 0 | 0 | 0 |
| A point that touches a wall (section 9) | Eq. 15 | 0 | Eq. 16 | 0 | 0 |

## 4. Equilibrium

```math
g_j = \frac{\partial \Pi}{\partial u_j} = h_j K_j u_j - W_j^T v_j = 0, \qquad
v_j = \sum_{a:\, n_a > j} \left(\tau_a + (c_a - \bar p_j) \times F_a\right) \qquad (6)
```

with $a$ over all loads. The weight is one of them: it adds $(c_a - \bar p_j)\times w_a$ here, and
$-C_k^T[w_a]_\times W_j$ to the Hessian of the next section, because its lever turns with the beam.

This is the single-catheter virtual-work gradient (`-∫(f·dp + τ·dθ)ds` in
`magnetic_energy_gradient_u_virtual_work_analytic`), with the integral replaced
by a sum over magnets. $v_j$ is the moment the magnets send through segment $j$.
Only magnets beyond segment $j$ count, so the overlap carries both and the
exposed tube carries only the inner one. In-plane values at the MPC start
state (µN·m), without weight and without the push between the magnets:

| | Base | End of overlap | Start of exposed | Tip |
|---|---|---|---|---|
| Inner magnet | +50.2 | +26.5 | +25.6 | +17.2 |
| Outer magnet | -14.1 | -5.2 | 0 | 0 |
| Net | +36.1 | +21.3 | +25.6 | +17.2 |

The outer magnet works against the inner one here. If both faced the same
way, the tip would deflect 22.9 mm instead of 17.1 mm.

## 5. Hessian

This is where the opposite directions matter most. For $k \ge j$ (segment $j$
nearer the base), with $C_j = \partial c_a/\partial u_j$ from Eq. 3:

```math
\begin{aligned}
H_{kj} = \sum_{a:\, n_a > k} \Big( &C_k^T Q_a W_j + W_k^T Q_a^T C_j - C_k^T T_a C_j - W_k^T V_a W_j - C_k^T [F_a]_\times W_j \Big) \\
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
| `WᵀVW` | alignment: a magnet pointing along the field resists turning, one pointing against it wants to flip |
| `CᵀTC` | moving a magnet through a non-uniform field changes the force on it |
| `CᵀQW` and its transpose | turning a magnet changes the force on it |
| `Cᵀ[F]×W`, `Wᵀ[v]×W`, `D` | the lever arms and bending axes turn with the beam |

If the field is similar at both magnets, the one pointing against it softens the
beam. The table gives the smallest and largest
eigenvalues of $H$ relative to the elastic stiffness, at the start state (below
1 is softer than the beam alone, above 1 is stiffer):

| Magnets included | Smallest, $\lambda$ | Largest |
|---|---|---|
| None | 1 | 1 |
| Outer only ($M_o\cdot B$ = +11.8 µJ, along the field) | 0.983 | 1.20 |
| Inner only ($M_i\cdot B$ = -8.1 µJ, against the field) | 0.087 | 1.40 |
| Both | 0.158 | 1.44 |

- The inner magnet makes the beam's softest shape about 11 times softer. The
  outer magnet, facing the other way, gives part of that stiffness back.
- The Jacobian contains $H^{-1}$, so a small $\lambda$ means a very sensitive tip.
- $\lambda = 0$ is a snap. The beam jumps to another shape and no Jacobian
  exists there. `Solution.stiffness_ratio` returns $\lambda$ as a warning.
- Giving the outer magnet the inner one's sign at this shape drops $\lambda$ to
  -0.006: the shape would not even be stable, and the Jacobian is wrong by a
  factor of 50.

## 6. The tip magnets acting on each other

**The energy.** A uniformly magnetised ring has exactly the field of magnetic
charge on its two end faces: $+\mu/\ell$ where the magnetisation leaves it and
$-\mu/\ell$ at the other end. The model puts the charge of each face on a few
points. With the charges $q_a$ of the inner magnet at $x_a = c_i + \rho_a$, those
of the outer one, $s_b$, at $y_b$, and $d_{ab} = x_a - y_b$:

```math
\Pi_{io} = \kappa\sum_{a,b}\frac{q_a s_b}{|d_{ab}|}, \qquad
F_a = \kappa q_a\sum_b \frac{s_b\, d_{ab}}{|d_{ab}|^3}, \qquad
T_a = \frac{\partial F_a}{\partial x_a} = \kappa q_a\sum_b s_b\left(\frac{I}{|d_{ab}|^3} - \frac{3\, d_{ab}d_{ab}^T}{|d_{ab}|^5}\right) \qquad (8)
```

So each charge of the inner magnet is a point on which a force acts that changes
with its place. The table in section 3 adds these up.

The push acts on the exposed segments only. On every segment before both magnets
it cancels, because the outer magnet is pushed back just as hard:

```math
F_i + F_o = 0, \qquad \tau_i + \tau_o + c_i \times F_i + c_o \times F_o = 0
```

**The charges.** They sit on circles whose radii are Gauss points in $r^2$, which
makes a few enough:

| Gap $L_i - L_o$ | Inner magnet, each face | Outer magnet, each face | Pairs |
|---|---|---|---|
| 4 mm or more | 1 circle of 6 | 2 circles of 8 | 384 |
| Less | 2 circles of 6 | 2 circles of 10 | 960 |

The numbers on a circle are even, so that a magnet in the plane of the beam moves
the beam in that plane only.

**How exact it is.** Against 192 and 480 charges (`check_tip_magnets.py`), at 60
random poses of the external magnet for each gap:

| Gap | Centres apart | Push | Inner tip off by at most | $\lambda$ off by at most | Push with two dipoles instead |
|---|---|---|---|---|---|
| 10 mm | 10.5 mm | 1.1 mN | under 0.001 mm | under 0.001 | 10 % too strong |
| 6 mm | 6.5 mm | 6.5 mN | under 0.001 mm | under 0.001 | 30 % too strong |
| 4.1 mm | 4.6 mm | 20.1 mN | 0.001 mm | under 0.001 | 68 % too strong |
| 3 mm | 3.5 mm | 41.7 mN | 0.001 mm | under 0.001 | 2.4 times too strong |
| 2 mm | 2.5 mm | 69.7 mN | 0.007 mm | 0.001 | 5.6 times too strong |
| 1.5 mm | 2.0 mm | 31.5 mN | 0.03 mm | 0.007 | 30 times too strong |
| 1.2 mm | 1.7 mm | -115 mN | 0.13 mm | 0.010 | wrong direction |
| 0.9 mm | 1.4 mm | -431 mN | 0.11 mm | 0.014 | wrong direction |
| 0.5 mm | 1.0 mm | -640 mN | 0.002 mm | 0.001 | wrong direction |

The inner magnet is narrower than the bore of the ring. Below a gap of 1.4 mm
the ring no longer pushes it away but pulls it in, and up to nine times as hard.

**What it does to the beam** (same inputs, $L_i$ = 100 mm):

| Gap | Inner tip moves | Jacobian changes | $\lambda$ without and with it |
|---|---|---|---|
| 15 mm or more | 0.005 mm or less | under 0.1 % | 0.22, 0.22 |
| 10 mm | 0.012 mm | 0.2 % | 0.34, 0.34 |
| 6 mm | 0.018 mm | 0.7 % | 0.54, 0.55 |
| 4 mm | 0.027 mm | 1.7 % | 0.67, 0.69 |
| 3 mm | 0.034 mm | 2.4 % | 0.74, 0.79 |
| 2 mm | 0.036 mm | 3.0 % | 0.81, 0.89 |
| 1.5 mm | 0.022 mm | 8.6 % | 0.85, 0.88 |
| 1.2 mm | 0.019 mm | 35 % | 0.88, 0.70 |
| 0.9 mm | 0.11 mm | 37 % | 0.91, 0.36 |
| 0.5 mm | 0.007 mm | 8 % | 0.94, 0.80 |

- Down to 1.5 mm the push is mostly along the beam, so it hardly matters for the
  bending. It makes the tube between the magnets a little firmer: the field of the
  wide ring points the inner magnet back to the axis.
- Between about 1.3 and 0.6 mm the end faces pass each other. There the magnets push each
  other sideways, and the tube between them gets much softer. The MPC needs no
  smallest gap for this. Its limit $\lambda \ge 0.3$ covers it.
- The ring of the paper folds the tube instead. At 3 mm $\lambda$ falls from 0.69 to
  0.58, and at 2.5 mm, half a millimetre before the magnets touch, from 0.73 to
  0.27.

`dual_catheter_model.py` leaves this term out.

## 7. Derivatives with respect to the inputs

$\theta = [r_s, m_s, L_i, L_o]$. For the external magnet's position and moment,
at fixed strain:

```math
\frac{\partial g}{\partial r_s} = \sum_a \left(W^T [M_a]_\times G_a + C^T T_a\right), \qquad
\frac{\partial g}{\partial m_s} = -\sum_a \left(W^T [M_a]_\times \frac{\partial B_a}{\partial m} + C^T G(\rho_a; M_a)\right) \qquad (9)
```

summed over the two magnets in the external field, with
$\partial B/\partial m = \kappa(3nn^T - I)/|\rho|^3$, and $G(\rho; M)$ meaning Eq. 5
with $m$ replaced by $M$.

For a length $L$, let a prime mean $\partial/\partial L$ at fixed strain. $L_o$
stretches the overlap ($h' = 1/14$) and shrinks the exposed part
($h' = -1/10$). $L_i$ only stretches the exposed part ($h' = 1/10$).

```math
\begin{aligned}
\phi'_{j+1} &= \phi'_j + h'_j R_j u_j, \qquad \bar p\,'_j = p'_j + \tfrac{1}{2}\left(h'_j R_j e + h_j \phi'_j \times R_j e\right) \\
p'_{j+1} &= \bar p\,'_j + \tfrac{1}{2}\left(h'_j R_{j+1} e + h_j \phi'_{j+1} \times R_{j+1} e\right) \\
\frac{\partial g_j}{\partial L} &= h'_j\left(K_j u_j - R_{j+1}^T v_j\right) - W_j^T\left(v'_j - \phi'_j \times v_j\right)
\end{aligned} \qquad (10)
```

$v'_j$ is Eq. 6 differentiated. A magnet in the external field moves by
$c'_a = p'_{n_a} + \tfrac{1}{2}\ell_a \phi'_{n_a} \times R_{n_a} e$ and turns by
$\phi'_{n_a}$, and section 3 says how $F$ and $\tau$ follow. A weight stays as it is, and only its lever changes. The push between the magnets
only depends on how the inner one moves in the frame of the outer one:

```math
\begin{aligned}
\delta &= c'_i - c'_o - \phi'_o \times (c_i - c_o), \qquad \omega = \phi'_i - \phi'_o \\
F' &= \phi'_o \times F + T\delta - Q\omega, \qquad \tau' = \phi'_o \times \tau - Q^T\delta + V^T\omega
\end{aligned}
```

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

## 9. Vessel walls

**The wall is one more load.** Let the vessel be a tube of radius $R$ around the
centre line $c(s)$, with unit tangent $t$, and let $r$ be the radius of the
catheter. The beam is checked at 146 points: the nodes, five points between any
two of them, and the ends of both magnets. For each point $x_i$, find the
nearest point $c(s_i)$ of the centre line. With

```math
(x_i - c(s_i))\cdot t = 0, \quad d_i = |x_i - c(s_i)|, \quad n_i = \frac{x_i - c(s_i)}{d_i}, \quad
\varphi_i = d_i - (R - r), \qquad \Pi \leftarrow \Pi + \sum_i \psi(\varphi_i) \qquad (14)
```

$\varphi_i$ is how far the point is in the wall, and $\psi$ the energy that this
costs. The push on the beam and its change when the point moves are

```math
F_i = -\psi'(\varphi_i)\, n_i \qquad (15)
```

```math
T_i = \frac{\partial F_i}{\partial x_i} = -\psi'' n_i n_i^T
- \psi'\left(\frac{I - n_i n_i^T - t t^T}{d_i} - \frac{\kappa_i}{1 - d_i\kappa_i}\, t t^T\right),
\qquad \kappa_i = \frac{d^2c}{ds^2}\cdot n_i \qquad (16)
```

| Term of $T_i$ | Meaning |
|---|---|
| $-\psi'' n n^T$ | pressing deeper raises the push |
| $-\psi'(I - nn^T - tt^T)/d$ | sliding round the vessel turns it |
| $+\psi'\,\kappa/(1-d\kappa)\ tt^T$ | sliding along a bend turns it too. On the inside of a bend $\kappa > 0$: the beam tends to slide off, as from a hump |

So a contact is a load like the magnets, only without a torque
($\tau = Q = V = 0$ in section 3). It joins the sums, and nothing else changes:

- $v_j$ in Eq. 6 gets $(x_i - \bar p_j)\times F_i$;
- $H_{kj}$ in Eq. 7 gets $-C_k^T T_i C_j - C_k^T[F_i]_\times W_j$;
- $v'_j$ in Eq. 10 gets $(x_i - \bar p_j)\times T_i x'_i + (x'_i - \bar p\,'_j)\times F_i$.

Eq. 9 stays as it is, because the external magnet does not act on the wall. The
Jacobian is Eq. 12 with these $H$ and $G_\theta$. A point between two nodes lies on one of the two straight halves
of segment $j$. In the first half it moves with node $n = j$, in the second with node $n = j + 1$. At the fraction $\alpha$ of the
way from that node to the bend it is $x_i = p_n + \alpha(\bar p_j - p_n)$, with the levers of node $n$ (Eq. 3) and
$x'_i = p'_n + \alpha(\bar p\,'_j - p'_n)$. The end of a magnet is the tip $y_a$.

Two choices for $\psi$ are in use:

| | $\psi(\varphi)$ | Used for |
|---|---|---|
| Springs | $\tfrac{1}{2}k\varphi_+^2$, $k$ = 60 N/m | the model inside the MPC |
| `contact.py` | $\tfrac{1}{2}k_l\Delta s\,\tilde\varphi^2$ with $\tilde\varphi = \tfrac{1}{2}\left(\varphi + \sqrt{\varphi^2+\epsilon^2}\right)$, $k_l$ = 10⁸ N/m² | the simulated real vessel |

**How the push changes with the inputs.** The points move with the inputs
directly and through the strains, and $du/d\theta$ is known from Eq. 12. With
the sum of all pushes $N$:

```math
\frac{dx_i}{d\theta} = x'_i + C_i\frac{du}{d\theta}, \qquad
\frac{dF_i}{d\theta} = T_i \frac{dx_i}{d\theta}, \qquad
N = \sum_i \psi'(\varphi_i), \quad \frac{dN}{d\theta} = \sum_i \psi''(\varphi_i)\, n_i^T \frac{dx_i}{d\theta} \qquad (17)
```

($x'_i$ is zero for $r_s$ and $m_s$.) Eq. 13 turns this into derivatives with
respect to the joints and the two lengths, so an MPC can limit the push on the
vessel (`MOST_PUSH` in `dual_catheter_multisolution_mpc.py`, off by default). With springs, both Jacobians jump where another
point begins to touch: there they hold for the side on which the beam is. The
smooth $\tilde\varphi$ of `contact.py` spreads the jump over about
$\epsilon$ = 0.01 mm.

**Stability without the wall's help.** The wall is far stiffer than the beam, but
it can only push. If $T_i$ were counted, leaning on it would look like a firm
hold. The tip stiffness and $\lambda$ therefore use $H$ with $F_i$ but without
$T_i$: how firmly tube and magnets hold the beam while the walls push with their
present force. $\lambda < 0$ then means that only the wall holds it.

**Why it stays fast.** Taken literally, Eq. 7 needs a 72 × 72 matrix for each
contact, and a beam along a wall has dozens of them. But strain in one segment
moves everything beyond it as one rigid body. So the loads beyond segment $k$ can
be added up first. With $r = x - \bar p_k$ for each of them:

```math
\begin{aligned}
f &= \sum F, \quad S = \sum T, \quad Y = \sum Y_a, \quad Y_a = [r]_\times T - Q^T, \\
X &= \sum\left(V - Y_a[r]_\times + [r]_\times\left([F]_\times - Q\right)\right) \\
H_{kj} &= -W_k^T\left(X - Y\,[\bar p_k - \bar p_j]_\times\right)W_j \quad (k \ge j), \quad\text{and } \delta_{kj}(\ldots) \text{ as in Eq. 7}
\end{aligned} \qquad (18)
```

$S$, $Y$ and $X$ say how the total force and moment change when everything beyond
is moved or turned. One segment nearer to the base, with $e = \bar p_k - \bar p_{k-1}$, they
follow from the last ones, and only the loads at node $k$ are new:

```math
Y_{new} = Y + [e]_\times S, \qquad X_{new} = X - Y_{new}[e]_\times + [e]_\times\left(Y^T + [f]_\times\right)
```

The work no longer depends on the number of contacts, nor on the number of
charges, each of which is added like a contact. (The push of Eq. 8 is kept in sums of its own,
for the exposed segments.) Two more things save time:

- $du/d\theta$ also predicts the next shape, so the solver starts closer to it.
- With $W = I$, Eq. 18 gives the change of $g$ when the start of the beam is
  moved or turned. This makes the slopes that the adaptive controller needs for
  its beam parameters exact too, instead of eight extra solves.

| Median time along closed loops | Before | Now |
|---|---|---|
| Shape in contact | 0.42 ms | 0.20 ms |
| $J$ and the slopes of the stability measures, in contact | 0.35 ms | 0.10 ms, with $dN/d\theta$ |
| Shape, free | 0.20 ms | 0.16 ms |
| $J$ and the slopes of the stability measures, free | 0.28 ms | 0.08 ms |

"Before" had two dipoles in place of the up to 960 pairs of charges, and no $dN/d\theta$.

**For the single catheter.** `simulation/magnetic_beam/sensitivity_optimized.py`
gets $H$ and $G_\theta$ with contact from finite differences. Eq. 16 with the
$\psi$ of `contact.py` would replace those of the wall exactly:
$\psi' = k_l\Delta s\,\tilde\varphi\tilde\varphi'$ and
$\psi'' = k_l\Delta s\,(\tilde\varphi'^2 + \tilde\varphi\tilde\varphi'')$. That code is
not changed.

## 10. Two ways to hold the tip from one place of the magnet

The external magnet stands at $r_s$, with a dipole of fixed strength $\mu_s$ and direction $d$, $|d| = 1$. The outer
length is given. Which $d$ and which inner length $L_i$ bring the inner tip to the target $y^*$? These are three unknowns
for three equations, so the solutions are separate points. How many are there, and where?

**The natural shape.** Take the beam *without* the external magnet, with its tip held at $y^*$ by a force $f$ at the tip
alone. Feeding the inner catheter moves the tip in the direction $y' = \partial y/\partial L_i$, so in this direction no
force is needed: $f\cdot y' = 0$. The shape follows from Newton's method for $u$, $f$ and $L_i$:

```math
\begin{bmatrix} S C & y' \\ y'^T & 0 \end{bmatrix}\begin{bmatrix} f \\ \Delta L_i \end{bmatrix}
= \begin{bmatrix} y^* - y + S H^{-1} g \\ 0 \end{bmatrix}, \qquad C = H^{-1}S^T, \qquad \Delta u = C f - H^{-1}g
```

with $S$ the first three rows of $P_u$. All shapes that hold the tip at $y^*$ with this outer length look nearly like this one, so its
$H$, $S$ and $g_0 = g$ serve for all of them.

**What the dipole has to do.** Now the magnet replaces the force. Eq. 5 and 6 are linear in the dipole, so the gradient
becomes $g_0 - G_d\,d$ with

```math
G_d = \mu_s\sum_a\left(W^T [M_a]_\times \frac{\partial B_a}{\partial m} + C_a^T G(\rho_a; M_a)\right)
```

which is $-\mu_s\,\partial g/\partial m_s$ of Eq. 9. The beam gives way by $\Delta u = H^{-1}(G_d\,d - g_0)$. The tip stays where it is
if $S\Delta u$ has no part across $y'$, because the feed takes care of the rest. With two unit vectors $n_1, n_2 \perp y'$:

```math
A\,d = b, \qquad A = X G_d, \quad b = X g_0, \quad X = \begin{bmatrix} n_1^T \\ n_2^T \end{bmatrix} S H^{-1} \qquad (19)
```

**A line and a sphere.** These are two equations for three numbers: a line. Its point nearest to zero is $m_0 = A^T(AA^T)^{-1}b$,
and its direction the unit vector $n$ with $A n = 0$. Since $m_0 \perp n$ and $|d| = 1$:

```math
d = m_0 \pm \sqrt{1 - |m_0|^2}\ n \qquad (20)
```

($m_0$ is the least dipole that holds the beam, in units of $\mu_s$.)

- $|m_0| < 1$: **two ways**. In one the field at the inner tip magnet points along its moment, so the external magnet
  *pulls*. In the other it points against it, and the magnet *pushes*.
- $|m_0| > 1$: none. From this place the magnet is too weak.
- $|m_0| = 1$: both are the same. This is **the gate**. The poses that pull and those that push are two sheets over the
  places of the magnet, and they are joined only along the edge where the whole dipole is needed. Without a snap, and
  without letting go of the tip, the magnet gets from one sheet to the other only there.

**Letting go of the tip.** Now move the two tip magnets closer together. Their moments are opposite, so their effects on
the tip work against each other. For a uniform field that turns the inner one with the torque $\tau$ and the outer one,
which is 17 % stronger, with $-1.17\,\tau$, small bends of a straight beam move the tip by

```math
y = \tau\left[\frac{L_e(L_e/2+e)}{EI_i} - 0.17\,\frac{L_o(L_o/2+L_e+e)}{EI_i+EI_o}\right], \qquad L_e = L_i - L_o
```

with $e = 2$ mm for the inner tip magnet itself. The first term wins for a long free part, the second for a short one. In
between they cancel, and then $A$ vanishes: the catheter is **switched off**. With the real field of the magnet this
happens at $L_e \approx 5.5$ mm. There, the 50 mm magnet moves the tip by 0.3 mm at most whichever way it turns, and the
30 mm magnet by 0.1 mm (medians over the places round the head; at $L_e = 20$ mm it is 7.1 and 2.1 mm). So the magnet can
turn from a push to a pull right at the head. The price is that only the tubes hold the tip meanwhile
(`dual_catheter_two_sheets.py neutral`; the controller's plan for it is `regrasp` in `dual_catheter_multisolution_mpc.py`).

**How exact it is.** The two directions are starts for Newton's method (`hold_tip` in `dual_catheter_paths.py`), which
then finds the exact pose, or finds that there is none. The exact dipoles are 3° to 10° away (medians of the four
settings). Newton's method from both directions finds 98 to 99.7 % of all poses that 48 different starts find at the same places.
Random directions find 40 to 49 % after two tries, and need 16 tries for 98 to 99 %. Following the poses to neighbouring places and
to the next point of the path finds the rest (`dual_catheter_two_sheets.py guesses`).

**Two at most?** That is a statement to first order. On the maps of the 20 paths in all four settings, 99 of 699,778
combinations of place, target and outer length have more than two solutions. With 48 different starts at each of 11,920 random
combinations, it was 2.

**Do the runs pass there?** In 108 of the first 400 runs of the multi-solution MPC, the magnet changes from one sheet to the other: 43 times with
$L_e < 10$ mm, and in 63 of the other 65 where $0.83 \le |m_0| \le 1.18$ (`dual_catheter_two_sheets.py changes`).

**Being in balance is not being stable.** Eq. 20 finds places where the gradient is zero. With the 50 mm magnet and weight, 92 % of the
solutions that push are saddles, not minima. `dual_catheter_two_sheets.py census` counts this.

## 11. How far a snap is

Near a snap, two shapes meet and vanish: a fold. There $\lambda$ goes to zero like the square root of the distance $s$
that is left, $\lambda \approx c\sqrt{s}$. So $|d\lambda/ds| = \lambda/2s$, and with the slope of $\lambda$, which the model has anyway,

```math
s \approx \frac{\lambda}{2\,|\nabla\lambda|} \qquad (21)
```

for a motion of the magnet in the worst direction. In control, this is the distance to the closest bifurcation of
Dobson and Lu (1993). `dual_catheter_snap_margin.py` compares it with real snaps, found by moving the magnet from 840 to 1600 poses
in each setting until the beam jumps. The result is the reason for the limit $\lambda \ge 0.5$ in the plans: with the 50 mm
magnet, no pose above it is closer to a snap than 7 mm or 7°. With the 30 mm magnet and weight, every fifth pose between 0.5 and 0.6 still
snaps within 5 mm.

## Checks

| Compared with | Largest difference |
|---|---|
| Autograd: energy, $g$, $H$, $G_\theta$, $P_u$, $P_\theta$ at random 3D shapes, half of them with gaps of 0.5 to 4 mm | 5e-12 relative |
| Finite differences of re-solved equilibria: $J_\theta$ | 5e-7 relative |
| Existing LBFGS solver, both from a straight beam: tip positions (`first_round`) | 3e-7 mm |
| Model in C against the one in Python, 300 poses: tips, $J_\theta$ | 1e-11 relative |
| In a vessel, 100 poses pushed with 0.1 to 5 mN, finite differences: $J_\theta$ | 6e-7 relative |
| The same: $dN/d\theta$ | 9e-4 relative |
| The same: change of the tip with stiffness and start of the beam | 2e-5 relative |
| Along closed-loop runs in vessels, 517 poses pushed with up to 19 mN (`first_round`): $J_\theta$ and $dN/d\theta$ | 6e-7 and 5e-4 relative |
| Exact tip magnets, 60 poses for each gap (`first_round`): inner tip | 0.16 mm, from a gap of 2 mm on 0.007 mm |
| External magnet in the plane of the beam, no weight, 4700 poses: tip out of that plane | 1e-9 mm |
| The equations of this document as the paper prints them, against finite differences of Eq. 4 (`../paper/check_equations.py`) | 4e-7 relative |

Poses where a point just begins to touch are left out, because there are no
finite differences there.

**The plane of the beam.** Magnetic forces alone never push the beam out of a plane that contains the magnet, its dipole and
the start of the beam. Weight does, unless that plane is upright: it pulls down. At the start of the example of the guides the beam
sags by 5.5 mm without an external magnet.

## Using it

To run the MPC with this model:

```
python3 dual_catheter_mpc_sim_analytic.py
```

It imports the original MPC script, swaps in `linearize` and `q_to_output` from
`dual_catheter_analytic.py`, uses 48 steps, and saves to its own folder,
`mpc_sim_analytic`. The last run tracked a 6.0 mm square with 0.01 mm mean and
0.02 mm maximum error.

Squares of up to 17 mm track well in 48 steps:

| Side | Steps | Inner tip error, mean / max | With the ring of the paper |
|---|---|---|---|
| 9.5 mm | 48 | 0.01 / 0.07 mm | 0.01 / 0.09 mm |
| 12 mm | 48 | 0.02 / 0.16 mm | 0.02 / 0.17 mm |
| 15 mm | 48 | 0.06 / 0.41 mm | 0.05 / 0.25 mm |
| 17 mm | 48 | 0.11 / 0.55 mm | 0.04 / 0.18 mm |
| 18 mm | 48 | 3.83 / 16.50 mm | 1.27 / 7.96 mm |
| 18 mm | 96 | 0.34 / 4.98 mm | 0.03 / 0.42 mm |
| 22 mm | 48 | 0.61 / 3.44 mm | 0.27 / 3.19 mm |
| 22 mm | 96 | 7.28 / 30.94 mm | 8.09 / 31.89 mm |

`DUAL_CATHETER_MPC_GUIDE.md` explains the change above 17 mm.

The search in the MPC script that sizes the square is not reliable. It stops
after 12 iterations, and changing the start state by about 1e-6 (rad and m)
moves its answer anywhere between 25 and 60 mm of reach. The side of the square
is 35 % of that, so it can differ from one run to the next without any meaning.

For other uses, `solve()` returns the shape and
`solve(...).configuration.jacobian()` returns $J_\theta$. With `mutual=False`
the magnet-to-magnet term is dropped, and the model matches
`dual_catheter_model.py` to solver precision.

## Not included

- **Friction.** The walls of the model only push at right angles. The simulated
  real beam of `dual_catheter_adaptive.py` has friction, and the controller
  learns its effect from the measured tip.
- **The weight of the tubes.** In blood they float a little, and would lift the tip by about 5 % of what the weight of the
  magnets lowers it (section 2). In air their weight is the largest force of all.
- **Clearance between the tubes.** They always bend together, as if they were
  bonded.
- **Stretching of the tubes.** Neither can stretch or slide in the other. Plain
  PDMS tubes would: the push between the magnets makes 100 mm of the inner
  catheter up to 2 mm longer. If the lengths differ by 4 mm or more, the gap is
  then at most 0.6 mm larger than the model has it. If they differ by 0.5 mm, it is really
  2 to 2.6 mm, and the inner magnet does not get into the ring. So results with
  gaps below about 3 mm are for tubes that are stiff lengthwise. Section 7 of
  `DUAL_CATHETER_MULTISOLUTION_GUIDE.md` has test runs with tubes that stretch.
- **Contact between the inner magnet and the ring** once it is inside. There is
  0.25 mm of room all round.
- **The external magnet's body.** Nothing stops the tip from entering it. The
  point-dipole energy has no lower bound there, so `solve` reports that it did
  not converge and `linearize` raises an error.
