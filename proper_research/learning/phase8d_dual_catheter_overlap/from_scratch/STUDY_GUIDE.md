# Understand the dual-catheter project

<p class="lead">All equations and ideas of the project, from a bent tube to a controller that learns. For each formula: where it comes from, what it means, and what it says in numbers.</p>

The companion, `IMPLEMENTATION_GUIDE.md`, turns the same ideas into code, step by step. Equation numbers are the same in both guides and in `DUAL_CATHETER_JACOBIAN_DERIVATION.md`.

- [How to study this](#how-to-study-this)
- [The project on one page](#the-project-on-one-page)
- [The whole project in one variable](#the-whole-project-in-one-variable)
- [Symbols](#symbols)
- **[Part I: The beam](#part-i-the-beam)**
  - [1. Rotations](#1-rotations)
  - [2. A tube that bends](#2-a-tube-that-bends)
  - [3. How a point moves when a segment bends](#3-how-a-point-moves-when-a-segment-bends)
  - [4. From one catheter to two](#4-from-one-catheter-to-two)
- **[Part II: Magnets](#part-ii-magnets)**
  - [5. The field of a magnet](#5-the-field-of-a-magnet)
  - [6. Force and torque](#6-force-and-torque)
  - [7. Attracted, turned, repelled](#7-attracted-turned-repelled)
  - [8. Two magnets millimetres apart](#8-two-magnets-millimetres-apart)
- **[Part III: Shape and stability](#part-iii-shape-and-stability)**
  - [9. Balance](#9-balance)
  - [10. The Hessian](#10-the-hessian)
  - [11. Finding the shape](#11-finding-the-shape)
  - [12. Several shapes, and the snap](#12-several-shapes-and-the-snap)
  - [13. How firmly is the tip held?](#13-how-firmly-is-the-tip-held)
- **[Part IV: The Jacobian](#part-iv-the-jacobian)**
  - [14. Slopes without solving again](#14-slopes-without-solving-again)
  - [15. To the joints, and the freedom that is left](#15-to-the-joints-and-the-freedom-that-is-left)
  - [16. Vessel walls](#16-vessel-walls)
  - [17. Adding up from the tip](#17-adding-up-from-the-tip)
  - [18. Is it right?](#18-is-it-right)
- **[Part V: Optimisation](#part-v-optimisation)**
  - [19. What is a good motion?](#19-what-is-a-good-motion)
  - [20. Quadratic programs](#20-quadratic-programs)
  - [21. How the solver finds it](#21-how-the-solver-finds-it)
  - [22. Improving a whole motion: SQP](#22-improving-a-whole-motion-sqp)
- **[Part VI: The controllers](#part-vi-the-controllers)**
  - [23. The loop they all share](#23-the-loop-they-all-share)
  - [24. Inverse Jacobian](#24-inverse-jacobian)
  - [25. Linear MPC](#25-linear-mpc)
  - [26. Nonlinear MPC with one solution](#26-nonlinear-mpc-with-one-solution)
  - [27. The map](#27-the-map)
  - [28. The multi-solution MPC](#28-the-multi-solution-mpc)
  - [29. The five side by side](#29-the-five-side-by-side)
- **[Part VII: Learning](#part-vii-learning)**
  - [30. What can be wrong with a model?](#30-what-can-be-wrong-with-a-model)
  - [31. An offset](#31-an-offset)
  - [32. A learnt Jacobian](#32-a-learnt-jacobian)
  - [33. Fitting the beam](#33-fitting-the-beam)
  - [34. How sure is the controller?](#34-how-sure-is-the-controller)
- **[Part VIII: The evidence](#part-viii-the-evidence)**
  - [35. What the studies show, and how to read them](#35-what-the-studies-show-and-how-to-read-them)
  - [36. What changed, and what is not shown yet](#36-what-changed-and-what-is-not-shown-yet)
- **[Part IX: Practice](#part-ix-practice)**
  - [37. Exercises](#37-exercises)
  - [38. Solutions](#38-solutions)
  - [39. Answers to "Check yourself"](#39-answers-to-check-yourself)
  - [40. Questions you may be asked](#40-questions-you-may-be-asked)
  - [41. All equations](#41-all-equations)
  - [42. Words](#42-words)
  - [43. What to read next](#43-what-to-read-next)

## How to study this

| Part | The question it answers | Steps in the implementation guide |
|---|---|---|
| I. The beam | How does a tube bend, and where does its tip go? | 1 to 3 |
| II. Magnets | What do magnets do to each other? | 4, 5 |
| III. Shape and stability | Which shape does the beam take, and how firmly? | 6, 7, 9 |
| IV. The Jacobian | How does the tip answer to the robot? | 8, 10, 19 |
| V. Optimisation | How does one compute the best motion? | 12, 15, 16 |
| VI. The controllers | What do the five controllers do, and when does each of them fail? | 13 to 18 |
| VII. Learning | What if the real beam is another one? | 20 |
| VIII. Evidence | What did the studies show, and what not? | |
| IX. Practice | Exercises, solutions, questions you may be asked, all equations | |

**Go through it three times.** First read the sentence at the start of each chapter, the figures and the tables. Then do the derivations again with pen and paper; the steps are small on purpose. Then answer the questions under "Check yourself" and solve the exercises. Answers and solutions are in Part IX.

**You need** vectors, matrices and eigenvalues, derivatives and the chain rule, and an idea of force and moment. Everything else is explained.

## The project on one page

A robot arm holds a magnet next to a patient's head. In the head are two soft tubes, one inside the other. Each has a small ring magnet at its tip, and the two point in opposite directions. By moving the magnet and feeding the tubes, the tip of the inner one has to follow a path.

![The parts of the project.](figures/chain.svg)

The whole project follows from three facts:

1. **The beam takes the shape of least energy.** Bending costs energy, and magnets give or take some. From the energy follow the shape, the tip, how firmly it is held, and how all of this changes with the inputs. (Parts I to IV)
2. **There are eight inputs for three outputs.** So the same tip can be held in many ways: from many places of the magnet, and from each of them by pulling the tip or by pushing it. They are not equally good. The best ones hold the tip 20 to 40 times as firmly as the softest, and some end in a snap. (Part VI)
3. **The good ways lie far apart.** A controller that only looks at the tip may follow its path straight into a snap. One that also knows about stability avoids that, but it takes one small step after the other, and can walk into a dead end. Ours first makes a map of all ways to hold the tip along the path. It takes the best one if that is better than its own plan. And if the best pose cannot be reached while the magnet holds the tip, the robot lets go of it for a moment. (Parts V and VI)

And because no model is right, the controller learns the difference between the beam in its model and the real one from the measured tip. (Part VII)

## The whole project in one variable

> **In one sentence:** a compass needle on a spring already shows nearly everything: several positions of rest, snaps, the Jacobian, stability, and why a controller must look at more than the tip.

Do this chapter with pen and paper. All of Parts I to IV is the same again, with 72 variables instead of one.

**The model.** A magnetic needle (the tip magnet) sits on a spring (the tube). Its angle $\varphi$ is what we want to control. The field has the direction $\theta$ and the strength $b$, in units of the spring. Those are the two inputs. With $\delta = \theta - \varphi$, the angle between needle and field, the energy is

```math
E = \tfrac{1}{2}\varphi^2 - b\cos\delta
```

**Rest.** The needle turns until the slope of the energy is zero: $E' = \varphi - b\sin\delta = 0$. The spring pulls back as strongly as the field turns.

**Firmness.** The curvature there is $E'' = 1 + b\cos\delta$. Call it $\rho$. Without a field it is 1. A field that attracts the needle ($\cos\delta > 0$) makes it firmer, one that repels it makes it softer. At $\rho = 0$ nothing holds the needle any more, and it flips over: a *snap*.

**Two ways to hold it.** For one angle $\varphi$ and one strength $b$, the condition $\sin\delta = \varphi/b$ has two solutions, $\delta$ and $180° - \delta$. They are not equally firm:

```math
\rho = 1 \pm\sqrt{b^2 - \varphi^2}, \qquad \text{for } \varphi = 0.4,\ b = 1:\quad \rho = 1.92 \text{ or } 0.08
```

**The gate.** Now make the field weaker, while the needle stays at $\varphi = 0.4$. The two ways come together:

| Strength $b$ | 0.60 | 0.45 | 0.41 | 0.40 | below 0.40 |
|---|---|---|---|---|---|
| Angle between needle and field | 42° or 138° | 63° or 117° | 77° or 103° | 90° | none |

At $b = \varphi$ both are the same. The whole field is needed to hold the needle, and none of it is left to make the hold firmer or softer. This is the only place where one can go from one way to the other without moving the needle. Remember it: it is the *gate* of chapter 27.

**The Jacobian.** The needle is at rest before *and* after a small change of the inputs, so $E'$ does not change: $\rho\,d\varphi - b\cos\delta\,d\theta - \sin\delta\,db = 0$. Hence

```math
d\varphi = \frac{1}{\rho}\big(b\cos\delta\,d\theta + \sin\delta\,db\big)
```

The softer the needle, the more strongly it answers. At a snap it answers without limit.

**Freedom.** Two inputs, one output. Along $(d\theta, db) = (-\sin\delta,\ b\cos\delta)$ the needle does not move (put it in), but $\rho$ changes, at the rate $b$. So one can make the hold firmer without anyone seeing it from the angle.

**How far is the snap?** $\rho$ alone does not say. But near a snap, $\rho^2$ falls along a straight line as the field turns. So with the slope $\rho'$ one knows where it will be zero: after a further turn of $\rho/2|\rho'|$. For the needle at $\theta = 3.0$, $b = 1.15$ this gives 0.17 rad. If you really turn the field, the needle flips after 0.19 rad.

**Two controllers.** The needle starts repelled. Its angle has to go from 0.9 up to 1.3 and then down to 0.2 rad. The first controller makes the smallest motion that brings $\varphi$ to the next goal. The second does the same, but also counts a soft needle as a cost.

![Middle: every point is a way to hold the needle. Along a grey line its angle is the same. On the pink line it snaps. Both controllers start at the circle and hold the same angles at the same times.](figures/needle.svg)

The first one follows the path perfectly, until the needle flips by 81° at step 118. Nothing in its cost said that $\rho$ was falling. The second one uses its freedom early. It passes the gate while $\varphi$ is large, so that the field attracts the needle afterwards, and ends with $\rho = 2.2$.

| Here | In the project |
|---|---|
| The angle $\varphi$ | The 72 strains of the beam, and its tip |
| $\theta$ and $b$ | Place and direction of the magnet, and two lengths |
| $\rho = 1 + b\cos\delta$ | The smallest eigenvalue of the Hessian |
| $\cos\delta$ | The alignment $a$ |
| A grey line | All ways to hold the tip at one point: the map |
| The two halves of a grey line | The pose that pushes, and the pose that pulls |
| Its lowest point, $b = \varphi$ | The gate |
| The black and the yellow line | Inverse Jacobian and linear MPC with stability |

**What one variable cannot show.** Here, the way of rising $\rho$ always leads to the best hold. In the full problem it can lead into a dead end: a pose that is firm, but from which the tip cannot follow its path any further. And the head can be in the way, so that a tip has to be held *more softly* for a while to be held firmly in the end. That is why the project also needs a map.

The whole chapter is a program of 93 lines, `from_scratch/one_variable.py`. Run it, and change the path, the limits of $b$ and the weights.

> **Check yourself**
> 1. How strong must the field be for a snap to be possible at all?
> 2. The needle is repelled and held at $\varphi = 0.5$. At which $b$ does it snap?
> 3. Verify that $\rho$ changes at the rate $b$ along $(-\sin\delta,\ b\cos\delta)$ if $\varphi$ stays.
> 4. The field can only be made as weak as $b = 1.1$. At which angles of the needle can the controller change from pushing to pulling?

## Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $L_i,\ L_o$ | Inserted lengths of the inner and outer catheter | m |
| $h_j$ | Length of segment $j$, for $j = 0 \ldots 23$ | m |
| $u_j$ | Its strains: twist, and bending in two directions | rad/m |
| $p_j,\ R_j$ | Place and frame of node $j$, for $j = 0 \ldots 24$ | m, – |
| $\bar p_j$ | The middle of segment $j$, about which it turns | m |
| $e = (-1,0,0)$ | Direction of the beam, seen in the frame of a node | – |
| $K_j$ | Stiffness of segment $j$: $\text{diag}(GJ, EI, EI)$ | N m² |
| $r,\ m$ | Place and moment of the external magnet | m, A m² |
| $M_i,\ M_o$ | Moments of the two tip magnets | A m² |
| $G_i,\ G_o$ | Their weights in blood, pointing down (chapter 9) | N |
| $d,\ m_0$ | Direction of the external dipole, and the part of it that holds the beam (chapter 27) | – |
| $\rho,\ n$ | A place seen from a magnet, and its direction (chapters 5 to 8 only) | m, – |
| $B,\ G$ | Field, and how it changes from place to place | T, T/m |
| $F,\ \tau$ | Force and torque of a load | N, N m |
| $T,\ Q,\ V$ | How $F$ and $\tau$ change when the load moves or turns | N/m, N, N m |
| $E$ | Energy. In material constants: Young's modulus | J, Pa |
| $g,\ H$ | Slope and curvature of the energy in the strains (72, and 72 × 72) | |
| $\theta = [r, m, L_i, L_o]$ | The eight inputs of the beam | |
| $z = [q_1 \ldots q_6, L_i, L_o]$ | The eight inputs of the controller; $q$ are joint angles | rad, m |
| $y_i,\ y_o$ | Tips of the two catheters | m |
| $J$ | Jacobian: change of the tip per change of an input | |
| $k,\ \rho,\ a$ | Tip stiffness, stiffness ratio, alignment (chapter 13) | N/m, –, – |
| $[w]_\times$ | The matrix of a cross product: $[w]_\times b = w \times b$ | |

$\rho$ has two meanings, as in the literature. In the chapters on magnets it is a place, everywhere else the stiffness ratio. Vessel walls (chapter 16) use $\varphi$ for a depth, and small turns are $\phi$.

# Part I: The beam

## 1. Rotations

> **In one sentence:** a small turn is a vector, a large one is the exponential of a vector, and that is why turns do not simply add up.

### Cross products as matrices

A cross product with a fixed vector is linear, so it is a matrix:

```math
a\times b = [a]_\times b, \qquad [a]_\times = \begin{bmatrix} 0 & -a_3 & a_2 \\ a_3 & 0 & -a_1 \\ -a_2 & a_1 & 0\end{bmatrix}
```

Five rules are used again and again. Learn them first:

| Rule | Why |
|---|---|
| $[a]_\times b = -[b]_\times a$ | The cross product changes its sign when swapped |
| $[a]_\times^T = -[a]_\times$ | See the matrix |
| $[a]_\times^2 = aa^T - \lvert a\rvert^2 I$ | $a\times(a\times b) = a(a\cdot b) - b\,\lvert a\rvert^2$ |
| $[a]_\times[b]_\times - [b]_\times[a]_\times = [a\times b]_\times$ | The Jacobi identity, written with matrices |
| $R\,[a]_\times R^T = [Ra]_\times$ | Turning both vectors turns their cross product |

### From spinning to the exponential

Let a point $x$ spin about the axis $w$ for one unit of time, with the angle $t = |w|$ in all:

```math
\frac{dx}{ds} = w\times x = [w]_\times x \quad\Rightarrow\quad x(1) = \exp([w]_\times)\,x(0), \qquad \exp(A) = I + A + \tfrac{1}{2}A^2 + \tfrac{1}{6}A^3 + \ldots
```

For a cross-product matrix this series is short. From the third rule, $[w]_\times^3 = -t^2[w]_\times$. So all odd powers are multiples of $[w]_\times$, and all even ones of $[w]_\times^2$. Collecting them gives the sine and the cosine:

```math
\exp([w]_\times) = I + \underbrace{\frac{\sin t}{t}}_{a}[w]_\times + \underbrace{\frac{1-\cos t}{t^2}}_{b}[w]_\times^2
```

This is Rodrigues' formula. A test: for $w = (0, 0, \pi/2)$, it turns $x$ into $y$ and $y$ into $-x$, as a quarter turn about $z$ should.

### Turns do not add up

Turn a book by 90° about $x$ and then by 90° about $z$. Then do it in the other order. It lies differently, and neither is what you get from turning about $(\frac{\pi}{2}, 0, \frac{\pi}{2})$ at once. So if $w$ grows by $dw$, the rotation does *not* simply get an extra turn by $dw$. What does it get?

Let $\varepsilon(s)$ be the extra turn that has built up at time $s$, so that $R$ becomes $(I + [\varepsilon]_\times)R$. Differentiate $\frac{dR}{ds} = [w]_\times R$ for the changed $w$, and use the fourth rule:

```math
\frac{d\varepsilon}{ds} = dw + w\times\varepsilon, \quad \varepsilon(0) = 0 \qquad\Rightarrow\qquad \varepsilon(1) = \int_0^1 \exp(s[w]_\times)\,ds\ dw = J_l(w)\,dw
```

In words: an extra turn made early is carried round by the rest of the motion. Integrating the formula above gives

```math
J_l(w) = I + b\,[w]_\times + c\,[w]_\times^2, \qquad c = \frac{t - \sin t}{t^3}, \qquad\qquad \exp([w+dw]_\times) = \exp([J_l\,dw]_\times)\exp([w]_\times)
```

$J_l$ is the *left Jacobian* of the rotation. For small turns it is $I + \frac{1}{2}[w]_\times$, so using $dw$ alone is wrong by half the angle: 5 % for a segment that turns by 0.1 rad.

The same integral gives a formula for later. If a beam bends by $u$ per metre over the length $h$, then

```math
h\,J_l(hu) = \int_0^h \exp(s[u]_\times)\,ds \quad\Rightarrow\quad \frac{d}{dh}\big(h\,J_l(hu)\big) = \exp([hu]_\times)
```

> **Check yourself**
> 1. Show that $[w]_\times^3 = -|w|^2[w]_\times$.
> 2. Why does $J_l(w)\,w = w$? What does it mean?
> 3. Where does the code use power series instead of $\sin t/t$, and why?

## 2. A tube that bends

> **In one sentence:** bending by the curvature $\kappa$ costs the energy $\frac{1}{2}EI\kappa^2$ per metre, and a beam is a chain of 24 pieces that each bend by their own amount.

### Why $EI$

![Left: when a tube bends, the fibres on the outside get longer, those on the inside shorter. Right: the two tubes of this project. The outer one is twice as wide, and 13 times as stiff.](figures/bending.svg)

A fibre at the distance $y$ from the middle is stretched by the part $\kappa y$. It pulls back with the stress $E\kappa y$, where $E$ is Young's modulus. Adding up over the cross-section gives the moment and the energy per length:

```math
M = \int y\,(E\kappa y)\,dA = EI\,\kappa, \qquad \frac{dE}{ds} = \int \tfrac{1}{2}E(\kappa y)^2 dA = \tfrac{1}{2}EI\,\kappa^2, \qquad I = \int y^2 dA = \frac{\pi}{64}\left(D^4 - d^4\right)
```

$I$ grows with the *fourth* power of the diameter. In numbers, with $E = 2.4$ MPa (silicone):

| | Diameters | $I$ | $EI$ |
|---|---|---|---|
| Inner tube | 1.8 / 1.2 mm | 0.41 mm⁴ | 0.99 N mm² |
| Outer tube | 3.5 / 2.5 mm | 5.45 mm⁴ | 13.1 N mm² |
| Both together | | | 14.1 N mm² |

Twist works in the same way, with $GJ$ in place of $EI$. For a round tube $J = 2I$, and $G = E/2(1+\nu)$, so $GJ = EI/(1+\nu) = 0.68\,EI$.

**What is left out:** the tubes get neither longer nor thinner (a *Kirchhoff rod*). A pull of 1 mN makes 40 mm of the inner tube 0.012 mm longer. The same force across its tip moves it by 21 mm.

### The shape from the strains

At each place, a frame $R$ sits on the beam, with $e$ pointing along it. Moving on by $ds$, the frame turns by $u\,ds$: that is what the strain $u$ is, one twist and two bends per metre, in the frame's own axes. So

```math
\frac{dR}{ds} = R\,[u]_\times, \qquad \frac{dp}{ds} = R\,e
```

Now cut the beam into 24 segments, 14 where both tubes are and 10 where only the inner one is, and keep $u$ constant in each:

```math
h_j = \frac{L_o}{14}\ (j < 14), \qquad h_j = \frac{L_i - L_o}{10}\ (j \ge 14) \qquad (1)
```

Each segment runs straight to its middle $\bar p_j$, turns there, and runs straight on:

```math
\bar p_j = p_j + \tfrac{1}{2}h_j R_j e, \qquad R_{j+1} = R_j\exp([h_ju_j]_\times), \qquad p_{j+1} = \bar p_j + \tfrac{1}{2}h_j R_{j+1} e \qquad (2)
```

Feeding a catheter makes segments longer and does not add any. This is a trick: the lengths become ordinary inputs, with ordinary derivatives.

> **Eq. 2 is exact for the frames, and nearly so for the places.** With constant strain, the exact end of a segment is $p_j + h_jR_jJ_l(w)\,e$ with $w = h_ju_j$, by the last formula of chapter 1. In powers of $w$ this is $I + \frac{1}{2}[w]_\times + \frac{1}{6}[w]_\times^2$. Eq. 2 gives $\frac{1}{2}(I + \exp[w]_\times) = I + \frac{1}{2}[w]_\times + \frac{1}{4}[w]_\times^2$. So the first two terms are right, and the error is only $\frac{1}{12}$ of the square of the angle. The project first bent each segment at its *end*, which puts $I$ for $J_l$ and misses already the second term. Chapter 18 compares the two.

### How firm is a tube? A calculation by hand

Hold a tube at one end, and push its tip sideways by a small force $f$. At a place $x$ metres before the tip, the moment is $f x$, the curvature $fx/EI$, and the tip moves by $x$ times that. Adding up:

```math
\frac{1}{k} = \int \frac{x^2}{EI(x)}\,dx \qquad\Rightarrow\qquad k = \frac{3EI}{L^3}\ \text{ for a tube that is the same everywhere}
```

Do it for the start of our example, with the outer tube 60 mm and the inner one 76.4 mm long, and the tip 2 mm beyond (the length of its magnet). With $x$ from 2 to 18.4 mm for the inner tube alone, and from 18.4 to 78.4 mm for both:

```math
\frac{1}{k} = \frac{18.4^3 - 2^3}{3\cdot 0.99} + \frac{78.4^3 - 18.4^3}{3\cdot 14.1} = 2095 + 11245 = 13340\ \frac{\text{mm}}{\text{N}} \quad\Rightarrow\quad k = 75\ \text{mN/m}
```

(The model with 24 segments says 75.1.) So without the external magnet, one millinewton moves this tip by 13 mm. Remember this number. The external magnet pushes and pulls with some tenths of a millinewton, and the two tip magnets weigh 0.55 mN together.

> **Check yourself**
> 1. What happens to $k$ if the free part of a uniform tube gets twice as long?
> 2. What would the $EI$ of the outer tube be with an outer diameter of 3.0 instead of 3.5 mm?
> 3. Which strain does a straight, untwisted tube have? And one that forms a circle of 100 mm radius?

## 3. How a point moves when a segment bends

> **In one sentence:** when one segment bends a little more, everything beyond it turns as one rigid body about the middle of that segment.

![Changing bend $j$ turns all that follows about $\bar p_j$.](figures/rod.svg)

Give segment $j$ a little more strain, $du_j$. By chapter 1, its rotation $\exp([h_ju_j]_\times)$ gets the extra turn $J_l h_jdu_j$ on its left. Seen from the robot, the extra turn is

```math
d\phi = R_jJ_l(h_ju_j)\,h_j\,du_j = W_j\,du_j
```

The point $\bar p_j$ stays where it is, because $R_j$ does. All frames beyond turn by $d\phi$, and all points beyond move like the end of a lever about $\bar p_j$: $dx = d\phi\times(x - \bar p_j)$. That is

```math
\frac{\partial\phi}{\partial u_j} = W_j = h_jR_jJ_l(h_ju_j), \qquad \frac{\partial x}{\partial u_j} = -[x - \bar p_j]_\times W_j \qquad (3)
```

Both are zero for a point that lies before $\bar p_j$. The minus sign comes from $d\phi\times r = -r\times d\phi$.

**In numbers.** One more rad/m in a segment of 5 mm turns the rest by 0.005 rad. A tip 80 mm further on moves by 0.4 mm.

For the inner tip, all 24 blocks side by side make a matrix $S$ with 3 rows and 72 columns: how the tip follows the strains. For both tips it is $P_u$ (Eq. 11).

> **Check yourself**
> 1. In which direction can a tip move when its segment only twists?
> 2. Why does Eq. 3 not contain the strains beyond segment $j$?

## 4. From one catheter to two

> **In one sentence:** the two tubes are one beam with a step in its stiffness, two loads of opposite sign, and two lengths.

The step from the single-catheter model to this one is smaller than it looks:

| | One catheter | Two catheters |
|---|---|---|
| Stiffness | The same everywhere | $K_i + K_o$ where both tubes are, $K_i$ beyond |
| Tip magnets | One | Two, with opposite signs. The outer one sits in the middle of the beam, at node 14 |
| What bends a segment | All loads | Only the loads beyond it: both magnets for segments 0 to 13, the inner one for 14 to 23 |
| Between the magnets | Nothing | A push, which only bends the segments between them |
| Weight | One ring at the tip | Two rings. The outer one hangs in the middle of the beam |
| Inputs | $r, m, L$ | $r, m, L_i, L_o$ |
| Feeding the outer catheter | | Makes the first part longer *and* the second part shorter |

Two things are assumed. The tubes do not slide apart sideways where they overlap, so they bend together. And they do not rub: feeding one does not pull the other along.

The *opposite signs* need no new formula. All magnetic quantities are proportional to the moment of the tip magnet, so the outer one simply enters with a minus sign. But they change the behaviour a lot: a field that attracts the inner tip repels the outer one, and the part of the force that they share cancels.

> **Why feed the outer catheter to steer?** It replaces soft, bent tube by stiff, straighter tube. The tip then moves *back* towards the straight line. In the example of step 8, 1 mm more inner catheter moves the tip 1.2 mm sideways, 1 mm more outer catheter moves it 0.7 mm back.

# Part II: Magnets

## 5. The field of a magnet

> **In one sentence:** from some distance, a magnet is an arrow $m$, and its field falls with the third power of the distance.

The strength of a magnet is its *moment*, $m = B_rV/\mu_0$: remanence times volume. For the cylinder on the robot (50 × 50 mm, 1.45 T) this is 113 A m². The tip magnets have 0.0046 and 0.0054 A m², over 20,000 times less.

Far away, only the moment counts, not the shape. The field follows from a potential, just like that of two opposite charges close together. With $\rho$ the place seen from the magnet, $r = |\rho|$, $n = \rho/r$ and $\kappa = \mu_0/4\pi = 10^{-7}$:

```math
\Phi = \kappa\,\frac{m\cdot\rho}{r^3}, \qquad B = -\nabla\Phi = \frac{\kappa}{r^3}\big(3(m\cdot n)\,n - m\big)
```

(To check: $\nabla(m\cdot\rho) = m$ and $\nabla r^{-3} = -3\rho\,r^{-5}$.) Two cases are worth knowing by heart:

| Where | Field | At 140 mm |
|---|---|---|
| In front of a pole, $n \parallel m$ | $2\kappa m/r^3$, along $m$ | 8.3 mT |
| Beside the magnet, $n \perp m$ | $\kappa m/r^3$, against $m$ | 4.1 mT |

**How the field changes from place to place** is the matrix $G$. Differentiate $B$ once more:

```math
G = \frac{\partial B}{\partial\rho} = \frac{3\kappa}{r^4}\Big((m\cdot n)I + mn^T + nm^T - 5(m\cdot n)\,nn^T\Big)
```

Two laws of physics are hidden in it. A magnetic field has no sources, so the trace of $G$ is zero. And away from electric currents it has no curl, so $G$ is symmetric. Both are good tests for the code.

**How good is the dipole?** For this magnet it is off by at most 3.1 % at 100 mm, 2.0 % at 120 mm and 1.2 % at 150 mm. That is about as well as one knows the strength of a magnet. (A smaller magnet looks more like a dipole: with 30 × 30 mm it is 1.0, 0.7 and 0.5 %.)

> **Check yourself**
> 1. How much weaker is the field at twice the distance? And $G$?
> 2. Verify that the trace of $G$ is zero.

## 6. Force and torque

> **In one sentence:** a magnet in a field turns until it points along the field, and is pulled to where that field is stronger.

A tip magnet with moment $M$ in the field $B$ has the energy $-M\cdot B$. Everything follows from it.

**Force.** Move the magnet by $dc$ without turning it. The energy changes by $-M\cdot G\,dc$, so the force is $F = G^TM = GM$.

**Torque.** Turn it by $d\phi$ without moving it. Its moment changes by $dM = d\phi\times M$, the energy by $-(d\phi\times M)\cdot B = -d\phi\cdot(M\times B)$. So the torque is $\tau = M\times B$.

**The slope of the force** is needed for the Hessian. Differentiating $GM$ once more (long, but only the product rule):

```math
T = \frac{\partial F}{\partial\rho} = \frac{3\kappa}{r^5}\Big(Mm^T + mM^T + (m\cdot M)I - 5\big(qn^T + nq^T + (m\cdot M)nn^T + (m\cdot n)(M\cdot n)I\big) + 35(m\cdot n)(M\cdot n)\,nn^T\Big)
```

with $q = (m\cdot n)M + (M\cdot n)m$. $B$, $G$, $F$, $\tau$ and $T$ together are Eq. 5.

| At | Field in front of the pole | Largest force | Largest torque | The same with the 30 mm magnet |
|---|---|---|---|---|
| 100 mm | 22.7 mT | 3.15 mN | 105 µN m | 4.9 mT, 0.68 mN, 23 µN m |
| 120 mm | 13.1 mT | 1.52 mN | 61 µN m | 2.8 mT, 0.33 mN, 13 µN m |
| 150 mm | 6.7 mT | 0.62 mN | 31 µN m | 1.5 mT, 0.13 mN, 7 µN m |
| 200 mm | 2.8 mT | 0.20 mN | 13 µN m | 0.6 mT, 0.04 mN, 3 µN m |

These are for the inner tip magnet. The force falls with $r^{-4}$, the torque with $r^{-3}$.

**Compare them with the weight.** In blood, the inner tip magnet weighs 0.25 mN and the outer one 0.30 mN. The external magnet is usually 120 to 150 mm away from the tip, because the head is between them. There the small magnet can hardly carry the rings. This is the reason for the large one.

### Every load in one form

When a tip magnet moves by $dc$ and turns by $d\phi$, how do $F$ and $\tau$ change? With $dM = d\phi\times M = -[M]_\times d\phi$ and $dB = G\,dc$:

```math
\begin{aligned}
dF &= T\,dc + G\,dM = T\,dc - G[M]_\times d\phi \\
d\tau &= M\times dB + dM\times B = [M]_\times G\,dc + [B]_\times[M]_\times d\phi
\end{aligned}
```

Call $Q = G[M]_\times$ and $V = [M]_\times[B]_\times$. Then, for the tip magnet *and for every other load in this project*,

```math
dF = T\,dc - Q\,d\phi, \qquad d\tau = -Q^Tdc + V^Td\phi
```

| Load | $F$ | $\tau$ | $T$ | $Q$ | $V$ |
|---|---|---|---|---|---|
| Tip magnet in the field | $GM$ | $M\times B$ | above | $G[M]_\times$ | $[M]_\times[B]_\times$ |
| Push of the outer tip magnet (chapter 8) | $\sum F_a$ | $\sum\rho_a\times F_a$ | $\sum T_a$ | $\sum T_a[\rho_a]_\times$ | $\sum[\rho_a]_\times([F_a]_\times - T_a[\rho_a]_\times)$ |
| Vessel wall (chapter 16) | $-k_w\varphi n$ | 0 | Eq. 16 | 0 | 0 |
| Weight | constant | 0 | 0 | 0 | 0 |

This table is the most useful trick of the model. The energy, the equilibrium, the Hessian and the Jacobian need nothing but these five quantities. To add a new kind of load, fill in a new row.

That the same $Q$ appears in both lines is no accident. Force and torque come from one energy, and mixed second derivatives do not depend on their order. There is one more relation, which chapter 10 needs: turning magnet and field together changes nothing, and from that follows

```math
V - V^T = [\tau]_\times
```

For the tip magnet this is the fourth rule of chapter 1, with $\tau = M\times B$.

> **Check yourself**
> 1. In a field that is the same everywhere, what happens to a magnet?
> 2. Fill in the row for a spring that pulls a point of the beam towards a fixed place $x_0$.
> 3. Why is $V$ not symmetric, although second derivatives are?

## 7. Attracted, turned, repelled

> **In one sentence:** an attracted tip is held like a pendulum that hangs, a repelled one like a pendulum that stands on its head.

![The same external magnet and three directions of the tip magnet. Grey: field lines.](figures/field.svg)

The cosine between the tip magnet and the field tells the three apart. This is the *alignment*:

```math
a = \frac{M\cdot B}{|M||B|}, \qquad a > 0.5\text{: attracted}, \quad |a|\le 0.5\text{: turned (torque)}, \quad a < -0.5\text{: repelled}
```

### What turning does

Let the tip magnet point nearly along the field, turned away by a small angle $\alpha$. Its energy is $-|M||B|\cos\alpha \approx -|M||B|(1 - \frac{1}{2}\alpha^2)$. That is a spring of stiffness $|M||B|$ which turns it back. Against the field, the sign is the other way round, and the spring pushes it further. In between, only the part along the field counts: $M\cdot B = a|M||B|$.

In step 9 with the dipole at 0°, $M\cdot B = -14.4$ µN m. The free inner tube resists turning with $EI/\ell = 0.99/25$ N mm = 40 µN m. So this effect takes away about a third of its stiffness.

### What moving does

Let the tip sit in front of a pole, on the axis of the magnet, and point along the axis. Eq. 5 becomes simple:

| | Attracted | Repelled |
|---|---|---|
| Force along the axis | pulls in, $6\kappa mM/r^4$ | pushes away, the same |
| Stiffness along the axis | $-24\,\kappa mM/r^5$: the closer, the stronger the pull | $+24\,\kappa mM/r^5$ |
| Stiffness sideways, each direction | $+12\,\kappa mM/r^5$: brought back to the axis | $-12\,\kappa mM/r^5$: slides off to the side |

At 140 mm, $12\kappa mM/r^5$ is 12 mN/m, at 110 mm it is 39 mN/m, half as much as the tube alone has (75 mN/m in chapter 2). A beam that points at the magnet needs help sideways, because along its own axis it is stiff anyway. **That is why an attracted tip is held more firmly than the tube alone would hold it, and a repelled one less firmly.**

### No magnet can hold a magnet

The three stiffnesses above add up to zero: $-24 + 12 + 12 = 0$. This holds for every arrangement of magnets, because the trace of $T$ is always zero. (It is the trace rule for $G$, differentiated once more.) So magnets that give stiffness in one direction take it away in another. This is Earnshaw's theorem, and it has a consequence for this project: *the tube must provide what the magnets take.* A controller has to choose poses in which the magnets take where the tube has plenty.

### Why steering by torque is risky

If the tip magnet stands across the field ($a \approx 0$), it is bent mainly by torque. Then moving and turning work together: when the tip turns towards the field, the force on it changes too (that is $Q$), it moves, the field there is stronger, and it turns further. One can split the stiffness of the softest way to bend into the terms of the Hessian. 1 is what the tube has on its own:

| State | $a$ | Turning, $V$ | Moving, $T$ | Both together, $Q$ | Levers | Left: $\rho$ |
|---|---|---|---|---|---|---|
| Start of the example, torque | +0.03 | +0.01 | −0.09 | −0.38 | −0.06 | **0.56** |
| Dipole at 0° (step 9), repelled | −0.90 | −0.45 | 0 | −0.05 | 0 | **0.52** |
| Dipole at 15°, turning | −0.82 | −0.46 | +0.09 | −0.24 | −0.04 | **0.38** |
| Dipole at 19.6°, just before the snap | −0.54 | −0.38 | +0.10 | −0.63 | −0.12 | **0.06** |
| End of the plan, attracted | +1.00 | −0.02 | 0 | −0.01 | −0.10 | **0.92** |

(Inner tip magnet only. The outer one, the push between the two and their weight add at most 0.09 in these states, which is the difference to the last column.)

A pure repulsion takes half of the stiffness. It is the *coupling* that brings the beam to a snap, and the coupling is largest between repulsion and attraction. So a controller that turns the dipole to steer walks towards the snap.

> **Attraction is not always safe.** Where the inner tip magnet is attracted, the outer one is repelled, because it points the other way. In step 9 with the dipole at 210°, the inner one has $a = +0.71$ and takes 0.16 of the stiffness. The outer one takes 0.60, and only $\rho = 0.24$ is left. The alignment does not show this. $\rho$ does.

> **Check yourself**
> 1. Which way does the tip escape if it is repelled along the axis?
> 2. Why can the alignment of the outer tip magnet be negative when the inner one is attracted?
> 3. At which distance would the repelled inner tip magnet, in front of the pole, take away all the stiffness $EI/\ell$ of 28 mm of inner tube?

## 8. Two magnets millimetres apart

> **In one sentence:** close together, a magnet is no longer an arrow but two charged faces, and that changes even the direction of the push.

![The push between the two tip magnets when both catheters are straight.](figures/tip_magnets.svg)

A dipole is only good far away, and the two tip magnets come within millimetres of each other. But there is an exact picture for a magnet with uniform magnetisation: its field is that of *magnetic charge* on the two end faces, positive where the magnetisation comes out and negative where it goes in. (Inside, each positive end cancels the negative one of its neighbour, and only the faces are left.)

Charges are easy. With $q_a$ at $x_a$ on the inner magnet and $s_b$ at $y_b$ on the outer one, and $d_{ab} = x_a - y_b$:

```math
E = \kappa\sum_{a,b}\frac{q_as_b}{|d_{ab}|}, \qquad F_a = \kappa q_a\sum_b\frac{s_b\,d_{ab}}{|d_{ab}|^3}, \qquad T_a = \frac{\partial F_a}{\partial x_a} = \kappa q_a\sum_bs_b\left(\frac{I}{|d_{ab}|^3} - \frac{3\,d_{ab}d_{ab}^T}{|d_{ab}|^5}\right) \qquad (8)
```

**From charges to a load.** Charge $a$ sits at $\rho_a$ from the centre of the inner magnet. When the magnet moves by $dc$ and turns by $d\phi$, the charge moves by $dx_a = dc - [\rho_a]_\times d\phi$. Then $dF_a = T_a\,dx_a$, and the torque is $\sum\rho_a\times F_a$, where $\rho_a$ turns as well. Sorting by $dc$ and $d\phi$ gives the second row of the table in chapter 6.

**Which segments does it bend?** Only those between the two magnets. The outer magnet is pushed back exactly as hard, and on every segment before both, the two moments cancel.

**How many charges?** The integral over a ring is one over the circle and one over the radius. Round the circle, equally spaced points are very accurate for a smooth function. Over the radius, $\int f\,r\,dr = \frac{1}{2}\int f\,d(r^2)$, so Gauss points in $r^2$ need only one or two circles. From 4 mm between the tips on, 6 and 16 charges per face are enough; closer, 12 and 20.

**What to remember.** From 10 mm on the push hardly matters (1.1 mN and less). It rises to 70 mN at 2 mm, turns round at 1.4 mm, and then pulls the inner magnet into the ring. There the tube between the tips gets soft. No rule for a minimum distance is needed, because the limit $\rho \ge 0.5$ sees it.

> **Check yourself**
> 1. Which two mistakes would a dipole make at 1.2 mm?
> 2. Why does the push not appear in the moments at the base of the beam?

# Part III: Shape and stability

## 9. Balance

> **In one sentence:** the beam rests where every segment carries exactly the moment that all loads beyond it send through it.

The energy is that of the bent tubes plus that of the loads:

```math
E = \frac{1}{2}\sum_jh_ju_j^TK_ju_j - M_i\cdot B(c_i) - M_o\cdot B(c_o) + E_{io} - G_i\cdot c_i - G_o\cdot c_o \qquad (4)
```

with $c_a$ the centres of the tip magnets, $E_{io}$ the energy between them (Eq. 8), and $G_a$ their weights in blood, 0.25 and 0.30 mN downwards. The last two terms are the height of each magnet times its weight. The beam slides downhill until the energy cannot fall any more. There the slope $g = \partial E/\partial u$ is zero.

**The slope.** Bend segment $j$ by $du_j$. The tube part gives $h_jK_ju_j\cdot du_j$. A load that moves by $dc$ and turns by $d\phi$ gives $-F\cdot dc - \tau\cdot d\phi$. By chapter 3, $d\phi = W_jdu_j$ and $dc = d\phi\times(c - \bar p_j)$, so with $\ell = c - \bar p_j$

```math
F\cdot(d\phi\times\ell) + \tau\cdot d\phi = d\phi\cdot(\ell\times F + \tau)
```

Adding all loads beyond the segment:

```math
g_j = \frac{\partial E}{\partial u_j} = h_jK_ju_j - W_j^Tv_j, \qquad v_j = \sum_{a\text{ beyond }j}\Big(\tau_a + (c_a - \bar p_j)\times F_a\Big) \qquad (6)
```

$v_j$ is what you would compute by hand: the moment about $\bar p_j$ of everything that acts further on. $g = 0$ says that the tube carries it. Newton's third law and the bending of beams are both in this one line.

**In numbers.** At the start of the example, the inner tip magnet lifts the beam. It sends 36 µN m through the first segment. The outer one works against it with 28, and the weight of the two pulls down with another 36. The tube carries the rest, 28 µN m. If both magnets pointed the same way, the tip would stand 22 mm higher. And without the external magnet, the weight alone would lower the straight beam by 5.5 mm.

**Weight breaks a symmetry.** Without it, a magnet that moves in the plane of the beam keeps the beam in that plane, whichever way the plane is turned. The project began with such a case, a magnet at the height of the beam. With weight the beam hangs out of the horizontal plane by itself, and only a vertical plane is still a plane of symmetry.

> **Check yourself**
> 1. Which $v_j$ does a beam without loads have, and which shape?
> 2. Why does the push between the two magnets not appear in $v_j$ for $j < 14$?

## 10. The Hessian

> **In one sentence:** the Hessian says how the unbalanced moments change when the beam bends, and so how stiff each way of bending is.

It is the longest derivation of the model. It has four steps, and each is short.

**Step 1: what changes.** Take a segment $k$ and look at $g_k = h_kK_ku_k - W_k^Tv_k$. Now bend a segment $j$ *nearer to the start* ($j < k$) by $du_j$. Segment $k$ and all loads beyond it turn together by $\phi = W_jdu_j$. The strain $u_k$ stays. So

```math
dg_k = -dW_k^Tv_k - W_k^Tdv_k, \qquad dW_k = [\phi]_\times W_k
```

**Step 2: the moments.** Each load moves by $dc = C_jdu_j$ and turns by $\phi$, and its lever $\ell = c - \bar p_k$ turns too, $d\ell = \phi\times\ell$. With the common form of chapter 6:

```math
dv_k = \sum_a\Big(\underbrace{-Q^TC_jdu_j + V^T\phi}_{d\tau} + \underbrace{(\phi\times\ell)\times F}_{\text{lever turns}} + \underbrace{\ell\times(T\,C_jdu_j - Q\phi)}_{\text{force changes}}\Big)
```

**Step 3: sort.** From Eq. 3, $C_k^T = W_k^T[\ell]_\times$. So everything with a lever in front becomes a $C_k$. What remains are three terms with $F$ and $\tau$. The Jacobi identity $\phi\times(\ell\times F) + F\times(\phi\times\ell) = -\ell\times(F\times\phi)$ and the relation $V - V^T = [\tau]_\times$ reduce them to two:

```math
W_k^T\big(\phi\times\tau - V^T\phi\big) - C_k^T[F]_\times\phi = -W_k^TV\phi - C_k^T[F]_\times\phi
```

**Step 4: the segment itself.** For $j = k$ the frame $R_k$ does not turn (only what comes after it does), but $J_l$ inside $W_k$ changes with $u_k$. So take back the term with $dW_k$, and add the elastic stiffness and the true derivative $D_k$ of $W_k^Tv_k$. Altogether, for $k \ge j$:

```math
\begin{aligned}
H_{kj} = \sum_a\Big(&C_k^TQ_aW_j + W_k^TQ_a^TC_j - C_k^TT_aC_j - W_k^TV_aW_j - C_k^T[F_a]_\times W_j\Big) \\
&+ \delta_{kj}\big(h_jK_j + W_j^T[v_j]_\times W_j - D_j\big)
\end{aligned} \qquad (7)
```

The other half follows from $H_{jk} = H_{kj}^T$.

**$D_j$.** With $w = h_ju_j$, $y = R_j^Tv_j$ and $W_j^Tv_j = h_jJ_l(w)^Ty$, write out $J_l(w)^Ty = y - b\,(w\times y) + c\,\big(w(w\cdot y) - |w|^2y\big)$, and differentiate it in $w$. Remember that $b$ and $c$ depend on $|w|$ as well:

```math
D_j = h_j^2\left(b[y]_\times - \frac{b'}{|w|}(w\times y)w^T + \frac{c'}{|w|}\big((w\cdot y)w - |w|^2y\big)w^T + c\big((w\cdot y)I + wy^T - 2yw^T\big)\right)
```

| Term | What it says | Softens or stiffens |
|---|---|---|
| $h_jK_j$ | The tube resists | Stiffens |
| $-W^TVW$ | The magnet turns in the field | Stiffens if attracted, softens if repelled |
| $-C^TTC$ | The magnet moves to a place with another field | Both, in different directions; the sum is zero (chapter 7) |
| $C^TQW$ and its mirror image | Turning changes the force, moving changes the torque | Usually softens when the beam is steered by torque |
| $-C^T[F]_\times W$, $W^T[v]_\times W$, $D$ | The levers turn with the beam | A pull along the beam stiffens it, a push makes it buckle |

**Why bother?** Finite differences of $g$ would need 72 more evaluations for each Hessian and lose half of the digits. With Eq. 7, a solve takes 5 steps instead of many, and the Jacobian of Part IV comes nearly for free.

> **Check yourself**
> 1. What is $H$ without magnets?
> 2. A force pushes the tip back along a straight beam. Which term makes the beam softer, and what happens if the force is large enough?

## 11. Finding the shape

> **In one sentence:** Newton's method jumps to the lowest point of the parabola that fits the energy here, and near the solution each jump doubles the number of correct digits.

Close to the shape $u$, the energy is $E(u+s) \approx E + g^Ts + \frac{1}{2}s^THs$. Its lowest point is where $g + Hs = 0$:

```math
s = -H^{-1}g
```

For the example of step 7, starting from a straight beam, the tip is off by 17, 1.6, 0.13, 0.00016 and 0.000000001 mm after 0 to 4 jumps. This is *quadratic convergence*: the error after a step is about a constant times the square of the error before it.

Far from the solution, three things have to be added:

| Problem | Remedy |
|---|---|
| $H$ curves downwards in some direction. Newton would climb to a ridge | Use $\lvert\lambda_i\rvert$ for each eigenvalue: then every part of the step goes downhill |
| The step overshoots, and the energy rises | Halve the step until the energy falls by a fair part of what the slope promises (Armijo's rule) |
| Twist, bending, long and short segments have different stiffness | Scale: $x_j = \sqrt{h_jK_j}\,u_j$. Without magnets, $H$ is then the unit matrix |

**A solution that is no solution.** At a ridge the slope is zero too. The solver therefore checks at the end that all eigenvalues are positive. If there is no stable shape near, it says so. Close to the external magnet that can happen, because the energy of a dipole has no lowest point.

> **Check yourself**
> 1. Do two steps of Newton's method by hand for $E(x) = x^4/4 - x$, from $x = 1.5$.
> 2. Why does the solver not simply try all shapes and take the one with the least energy?

## 12. Several shapes, and the snap

> **In one sentence:** a snap is not a sudden push; the hollow in which the beam rests becomes flat, and is gone.

![The magnet turns slowly. Left: the tip. Right: the energy of the beam, if its tip is held at one place.](figures/snap.svg)

For one position of the magnet, the beam can have several stable shapes. In the figure, the tip rests at −8 mm (repelled) or at +49 mm (attracted), with a ridge between them. As the magnet turns, the hollow on the left gets shallower, and at 19.7° hollow and ridge meet. Then nothing holds the beam there, and it falls into the other hollow. If the magnet turns back, it stays there. This is *hysteresis*: the shape depends on the history.

### The simplest snap

Near that point, *every* snap looks the same. Along the softest direction $x$ the energy is

```math
E(x) = \tfrac{1}{3}x^3 - \mu x, \qquad \mu = \text{how far the input still is from the snap}
```

Solve it by hand; it takes four lines:

| | | Near the snap |
|---|---|---|
| Stable shape, $E' = x^2 - \mu = 0$ | $x = \sqrt{\mu}$; the ridge is at $-\sqrt{\mu}$ | They meet |
| Stiffness $E''$ | $2\sqrt{\mu}$ | Falls to zero |
| Speed of the shape, $dx/d\mu$ | $1/(2\sqrt{\mu})$ | Grows without limit |
| Height of the ridge, $E(-\sqrt{\mu}) - E(\sqrt{\mu})$ | $\frac{4}{3}\mu^{3/2}$ | Falls fastest of all |

The full model with its 72 strains does exactly this:

![Left: the energy of the simplest snap for three values of µ. The others: the beam of step 9 on its way to its snap. Dashed: the powers from the table.](figures/fold.svg)

| Degrees before the snap | Stiffness ratio $\rho$ | Tip speed | Barrier |
|---|---|---|---|
| 4 | 0.35 | 0.71 mm/° | 1019 nJ |
| 1 | 0.19 | 1.8 mm/° | 127 nJ |
| 0.25 | 0.095 | 4.0 mm/° | 16 nJ |

Four times closer: the ratio halves, the tip moves more than twice as fast, the barrier is eight times lower.

### What this means for a controller

- **The Jacobian warns too late.** It grows like $1/\sqrt{\mu}$. A controller that only uses $J$ sees a tip that answers better and better, and drives on.
- **$\rho$ is the better warning.** It falls steadily and is zero at the snap. At $\rho = 0.5$ this beam is still 11° away from it, at 0.3 only 3°.
- **The limit cannot be found by trying.** After the snap, going back does not help.
- **A disturbance needs less and less energy** to push the beam over the ridge. The barrier falls much faster than the stiffness.

> **Check yourself**
> 1. Halving the distance to the snap changes $\rho$, the speed and the barrier by which factors?
> 2. Can a tip be soft without being near a snap?

## 13. How firmly is the tip held?

> **In one sentence:** $k$ is what the tip feels, $\rho$ warns of a snap anywhere in the beam, and $a$ tells how the magnet holds it.

### Tip stiffness $k$

Push the tip with a small force $f$. The energy gets an extra $-f\cdot y$, and the strains give way until $H\,du = S^Tf$, with $S$ from chapter 3. The tip moves by

```math
dy = S\,H^{-1}S^T f, \qquad k = \frac{1}{\lambda_{\max}(S\,H^{-1}S^T)} \qquad (20)
```

$SH^{-1}S^T$ is the *softness*, a 3 × 3 matrix. Its largest eigenvalue belongs to the direction in which the tip gives way most, and $k$ is the stiffness in that direction. For a straight tube without magnets it is the $k$ of chapter 2.

### Stiffness ratio $\rho$

Compare the energy of a small bend with what the tube alone would need for it, and take the worst case:

```math
\rho = \min_x\frac{x^THx}{x^TDx}, \qquad D = \text{diag}(h_jK_j)
```

This is the smallest eigenvalue of $D^{-1/2}HD^{-1/2}$. Without magnets $\rho = 1$. At $\rho = 0.5$ the magnets have taken half of the tube's stiffness in some way of bending, at 0 all of it.

### Why both?

| | $k$ | $\rho$ |
|---|---|---|
| Depends on | Tube length, magnets | Magnets only: it is relative to the tube |
| Sees | The tip | Every part of the beam, also a snap of the tube between the two tip magnets |
| Can be fooled | A long tube is soft without any danger | Pulling back the outer catheter raises $\rho$, but the tip gets softer |
| Used as | Cost: hold the tip as firmly as possible | Limit: $\rho \ge 0.5$ |

The **barrier** is the energy to the lowest point of the ridge. It is the true measure of safety against a disturbance, but finding a ridge takes many solves. So it is used to explain results, not in the controller.

**A wall is no firm hold.** It is about a thousand times stiffer than the tip, but it only pushes. If it counted in $k$ and $\rho$, a beam that leans on a wall would look perfect. Both therefore use $H$ with the present push of the walls, but without their stiffness $T$.

### The slopes of $k$ and $\rho$

A controller wants to *raise* the stiffness, so it needs $d\ln k/d\theta$ and $d\rho/d\theta$. An eigenvalue makes this easy. Let $\lambda = e^TAe$ with $|e| = 1$. When $A$ changes,

```math
d\lambda = e^TdA\,e + 2\,de^TAe = e^TdA\,e + 2\lambda\,de^Te = e^TdA\,e
```

because $e$ keeps its length, so $de$ is at a right angle to it. *The direction may stay as it is.* So: move the beam by a tiny step along $du/d\theta$ (chapter 14), compute $H$ there once, and use the old directions:

```math
d\ln k = -k\ e^Td\big(SH^{-1}S^T\big)e, \qquad d\rho = \frac{x^TH_{\text{new}}x}{x^TD_{\text{new}}x} - \rho
```

That costs 8 Hessians, but no new solve.

### How far away is the snap?

"$\rho = 0.4$" is hard to picture. "The magnet may move by 5 mm" is not. The table of chapter 12 leads from one to the other. Close to a snap, $\rho = c\sqrt\mu$, where $\mu$ is how far the input still is from the snap. Differentiate:

```math
\Big|\frac{d\rho}{d\mu}\Big| = \frac{c}{2\sqrt\mu} = \frac{\rho}{2\mu} \qquad\Rightarrow\qquad \mu = \frac{\rho}{2\,|d\rho/d\mu|}
```

So $\rho$ and its slope, both of which are there already, tell how far away the snap is. With several inputs, the worst direction is the one in which $\rho$ falls fastest:

```math
\text{distance to a snap} \approx \frac{\rho}{2\,|\nabla\rho|} \qquad (33)
```

It is used twice, for moving the magnet (in mm) and for turning its dipole (in degrees). In step 9, with the dipole at 15°, the formula says 5°. In fact the beam snaps 4.7° later. At 0° it says 65°, and in fact it is 20°. So the formula is good near a snap, and tells no more than "far" elsewhere.

**Why the limit is 0.5.** The project took some 1000 poses in each of its settings, turned or shifted the magnet of each one in the worst direction, and followed the beam until it snapped. The table gives the *closest* snap of all poses in a group, so the worst case and not the usual one:

| $\rho$ of the pose | Magnet of 50 mm | 50 mm, balanced tips | Magnet of 30 mm | 30 mm, balanced tips |
|---|---|---|---|---|
| 0.3 to 0.4 | 2.5° or 1.6 mm | 2.8° or 3.0 mm | 0.8° or 0.4 mm | 0.8° or 0.9 mm |
| 0.4 to 0.5 | 3.8° or 7.8 mm | 3.5° or 5.1 mm | 1.0° or 0.6 mm | 1.5° or 1.4 mm |
| 0.5 to 0.6 | 7.4° or 7.7 mm | 10.9° or 9.3 mm | 0.9° or 0.6 mm | 2.9° or 3.0 mm |
| 0.6 to 0.8 | 19° or 20 mm | 49° or 15 mm | 2.5° or 1.7 mm | 7.0° or 7.9 mm |
| over 0.8 | 54°, none within 60 mm | 89° or 37 mm | 9.7° or 5.5 mm | 69° or 32 mm |

The magnet is easily a millimetre or two away from where the model has it, if only because the beam does not start exactly where one thinks. With the large magnet, a ratio of 0.3 leaves no room for this, and 0.5 does. (The first version of the project had 0.3.)

With the small magnet, 0.5 is *not* enough by itself: every fifth pose with a ratio between 0.5 and 0.6 snaps within 5 mm. Two things help there. The controller also pays for a soft hold, so it goes to firm poses: none of its first 100 runs with the small magnet and weight came within 10 mm of a snap. (With balanced tips two did, but none within 5 mm.) And Eq. 33 says which poses are close. A limit on that distance would be the better limit, and it is a good next step.

**What if the robot has to pull back in an emergency?** Then the direction matters. The project took the magnet 40 cm away from each of 10,346 poses along its first 400 runs. *Straight away from the middle of the head*, the tip never snapped. On this way the field at the tip only gets weaker and hardly turns (4° after 10 cm, median). *Straight up*, the tip snapped from 7 % of the poses with the small magnet and weight, all with the magnet to the side of the crown. On this way the field turns, by 43° after 10 cm.

> **Check yourself**
> 1. A tip is held at 10 mN/m. How far does a force of 0.1 mN push it?
> 2. Why is the cost $(\ln k)^2$ with $k$ in N/m, and not $k$ itself?
> 3. Give an example with small $k$ and large $\rho$.
> 4. A beam has $\rho = 0.4$, and it falls by 0.05 for each mm that the magnet moves. How far may the magnet move?

# Part IV: The Jacobian

## 14. Slopes without solving again

> **In one sentence:** along the way of stable shapes the balance always holds, and differentiating that sentence gives the Jacobian.

### With one variable

A mass on a spring that gets stiffer: $E(x) = \frac{1}{2}x^2 + \frac{1}{4}x^4 - \theta x$. It rests where $g = x + x^3 - \theta = 0$. How does $x$ change with $\theta$? One could solve for $\theta + d\theta$. Or: $g$ is zero before *and* after, so its total change is zero,

```math
\underbrace{(1+3x^2)}_{H}\,dx + \underbrace{(-1)}_{G_\theta}\,d\theta = 0 \quad\Rightarrow\quad \frac{dx}{d\theta} = -H^{-1}G_\theta = \frac{1}{1+3x^2}
```

No second solve is needed, and $H$ is there already from Newton's method. This is the *implicit function theorem*.

### With the beam

The tips depend on the strains and, through the lengths, directly on the inputs: $y = y(u,\theta)$, with

```math
P_u = \frac{\partial y}{\partial u} = \begin{bmatrix} \partial y_i/\partial u_{0\ldots13} & \partial y_i/\partial u_{14\ldots23} \\ \partial y_o/\partial u_{0\ldots13} & 0\end{bmatrix}, \qquad P_\theta = \frac{\partial y}{\partial\theta}\Big|_u \qquad (11)
```

The zero says that bends beyond the outer tip do not move it. Then

```math
\frac{du}{d\theta} = -H^{-1}G_\theta, \qquad J_\theta = P_\theta + P_u\frac{du}{d\theta} = P_\theta - P_uH^{-1}G_\theta \qquad (12)
```

Read it aloud: *an input disturbs the balance ($G_\theta$), the beam bends to restore it ($H^{-1}$), and the bends move the tip ($P_u$). Longer tubes also move it directly ($P_\theta$).* Because of $H^{-1}$, a beam near a snap answers very strongly.

What is new for each input is only $G_\theta = \partial g/\partial\theta$ at fixed strains.

### The external magnet moves or turns

The beam does not care whether it moves by $+dr$ or the magnet by $-dr$. So a tip magnet sees $dc = -dr$, and chapter 6 gives $dF = -T\,dr$, $d\tau = Q^Tdr$. Into Eq. 6, with $C^T = W^T[\ell]_\times$ and $Q^T = -[M]_\times G$:

```math
\frac{\partial g}{\partial r} = \sum_a\big(W^T[M_a]_\times G_a + C^TT_a\big), \qquad \frac{\partial g}{\partial m} = -\sum_a\Big(W^T[M_a]_\times\frac{\partial B_a}{\partial m} + C^TG(\rho_a; M_a)\Big) \qquad (9)
```

The second one uses that the energy $M\cdot B$ is symmetric in the two moments. So the force is just as linear in $m$ as in $M$: $G(\rho;m)M = G(\rho;M)m$. And $\partial B/\partial m = \kappa(3nn^T - I)/r^3$.

### A catheter gets longer

Now all segments of one part grow by $h'_j$ per metre of feed, while the strains stay. Frames and places follow from differentiating Eq. 2:

```math
\begin{aligned}
\phi'_{j+1} &= \phi'_j + h'_jR_ju_j \\
\bar p\,'_j &= p'_j + \tfrac{1}{2}\big(h'_jt_j + h_j\,\phi'_j\times t_j\big), \qquad p'_{j+1} = \bar p\,'_j + \tfrac{1}{2}\big(h'_jt_{j+1} + h_j\,\phi'_{j+1}\times t_{j+1}\big) \\
\frac{\partial g_j}{\partial L} &= h'_j\big(K_ju_j - R_{j+1}^Tv_j\big) - W_j^T\big(v'_j - \phi'_j\times v_j\big)
\end{aligned} \qquad (10)
```

with $t_j = R_je$ the direction of the beam at node $j$. The two halves of a segment appear one after the other, each with its own direction.

For the last line: $W_j = R_j\cdot h_jJ_l(h_ju_j)$ changes for two reasons. Its frame turns, $[\phi'_j]_\times W_j$. And its length grows: by the last formula of chapter 1 the derivative of $hJ_l(hu)$ is $\exp([hu]_\times)$, and $R_j\exp([h_ju_j]_\times) = R_{j+1}$. That is where the $R_{j+1}$ comes from. $v'_j$ is Eq. 6 differentiated, with the changes of $F$ and $\tau$ from chapter 6 and that of the lever, $c'_a - \bar p\,'_j$. For the push between the tip magnets, only the motion of the inner one *in the frame of the outer one* counts.

**What feeding does.** Adding up $\phi'$ for the outer catheter gives the mean curvature of the first part minus that of the second. Soft, bent tube is replaced by stiff, straighter tube.

### What it costs

One linear system with 8 right-hand sides, and the factorised $H$ is already there. Central differences would need 16 solves of the whole beam, and would be less accurate.

> **Check yourself**
> 1. Which part of Eq. 12 is zero for the external magnet, and why?
> 2. Why does the Jacobian not exist at a snap?
> 3. The tip magnets are in the plane of the beam, and so is the external magnet. Which entries of $J$ must be zero?

## 15. To the joints, and the freedom that is left

> **In one sentence:** the joints move the magnet, the magnet moves the tip, and with eight inputs for three outputs there is a lot of freedom, which the controller uses for stability.

### The arm

Each joint $i$ of the UR10e turns everything behind it about its axis $\omega_i$ through its origin $o_i$. So the magnet moves by $\omega_i\times(r - o_i)$ and its moment by $\omega_i\times m$, for each radian. The first gives the matrix $J_v$. The chain rule does the rest:

```math
J = \begin{bmatrix} J_rJ_v + J_m[\,\omega_1\times m\ \cdots\ \omega_6\times m\,] & J_{L_i} & J_{L_o}\end{bmatrix} \qquad (13)
```

$J_r$, $J_m$, $J_{L_i}$ and $J_{L_o}$ are the columns of $J_\theta$. For the inner tip, $J$ has 3 rows and 8 columns.

### The freedom

Three equations for eight unknowns leave five directions in which the tip does not move: the *null space* of $J$. One of them is dull: turning the magnet about its own dipole. The other four change how the tip is held. In step 13 the same freedom shows up as many poses that hold the same tip.

**An experiment.** At the start of the example, take the direction in the null space that raises $\ln k$ fastest, without going closer to the head. Go there in small steps, each a tenth of what the robot can do in 0.1 s:

| | Tip has moved by | $k$ | Alignment |
|---|---|---|---|
| Before | | 47 mN/m | +0.03 |
| After 10 small steps | 0.25 mm | 69 mN/m | +0.45 |
| After 20 | 0.37 mm | 81 mN/m | +0.74 |
| After 30 | 0.42 mm | 85 mN/m | +0.86 |

The tip has hardly moved, and is held almost twice as firmly. On the way, the magnet has changed from pushing to pulling: this is the way through the gate, without any map. A controller that only tracks never uses it. (The steps have to be small. If the robot goes at full speed, the first step alone moves the tip by 1.8 mm, because the null space is only right *here*. This matters in chapter 22.)

### Redundancy is not enough

The null space only shows where to go *from here*. Along the way the slope can become zero, at the best pose of the neighbourhood, while a much better one lies on the other side of the head. Or worse, the best pose of the neighbourhood is one from which the tip cannot go on. This is the difference between "raise the stability step by step" and "choose a solution", and the reason for Part VI.

> **Check yourself**
> 1. The dipole can point in every direction, but turning the magnet about its dipole does nothing. How many of the six joint directions really matter for the beam?
> 2. When would the null space have more than five dimensions?

## 16. Vessel walls

> **In one sentence:** a wall is a stiff spring that only pushes, and because it fits the common form of a load, the Jacobian learns about it by itself.

![A point of the catheter in the wall of a bent vessel.](figures/wall.svg)

The vessel is a tube of radius $R$ round a centre line $c(s)$ with direction $t$. For a point $x$ of the beam, the closest point of the line is where $(x - c(s))\cdot t = 0$. Then

```math
d = |x - c(s)|, \qquad n = \frac{x - c(s)}{d}, \qquad \varphi = d - (R - r), \qquad E \leftarrow E + \sum\psi(\varphi) \qquad (14)
```

with $r$ the radius of the catheter there. $\psi = \frac{1}{2}k_w\varphi^2$ if $\varphi > 0$, else 0. The push is

```math
F = -\psi'(\varphi)\,n \qquad (15)
```

### How the push changes

Move $x$ by $dx$. The closest point slides along the line by some $ds$. Differentiating $(x - c)\cdot t = 0$, with $t' = c''$ and $\kappa = c''\cdot n$:

```math
(dx - t\,ds)\cdot t + d\,\kappa\,ds = 0 \quad\Rightarrow\quad ds = \frac{t\cdot dx}{1 - d\kappa}
```

The depth changes by $n\cdot dx$ only, because sliding along the line does not change the shortest distance. The direction $n = (x-c)/d$ changes by

```math
dn = \frac{1}{d}(I - nn^T)(dx - t\,ds) = \left(\frac{I - nn^T - tt^T}{d} - \frac{\kappa}{1 - d\kappa}\,tt^T\right)dx
```

(Use $\frac{1}{d}\big(1 - \frac{1}{1-d\kappa}\big) = -\frac{\kappa}{1-d\kappa}$ for the part along $t$.) Both together give

```math
T = \frac{\partial F}{\partial x} = -\psi''\,nn^T - \psi'\left(\frac{I - nn^T - tt^T}{d} - \frac{\kappa}{1-d\kappa}\,tt^T\right) \qquad (16)
```

| Part of $T$ | Meaning |
|---|---|
| $-\psi''nn^T$ | Pressing deeper raises the push. This is the largest part by far |
| $-\psi'(I - nn^T - tt^T)/d$ | Sliding round the vessel turns the push |
| $+\psi'\kappa/(1-d\kappa)\,tt^T$ | Sliding along a bend turns it as well. On the inside of a bend $\kappa > 0$: the beam tends to slide off, as from a hump |

Now fill in the row of the table in chapter 6 ($\tau = Q = V = 0$), and $g$, $H$, $G_\theta$ and $J$ contain the wall.

### What a wall does to the tip

One dimension says it all. A tip with stiffness $k$ would like to be at $x_{\text{free}}(\theta)$, and a wall of stiffness $k_w$ stands at $x_w$:

```math
k(x - x_{\text{free}}) + k_w(x - x_w) = 0 \quad\Rightarrow\quad \frac{dx}{d\theta} = \frac{k}{k + k_w}\,\frac{dx_{\text{free}}}{d\theta}
```

With 10 mN/m against 60 N/m, the tip loses all but 1/6000 of its motion *into* the wall, and keeps its motion *along* the wall. A model without the wall believes in both. In the example of step 19 its Jacobian is off by 89 %, because there the wall is all that keeps the beam in its shape.

### The push itself

With $dx_i/d\theta = x'_i + C_i\,du/d\theta$ for each point that touches,

```math
N = \sum_i\psi'(\varphi_i), \qquad \frac{dN}{d\theta} = \sum_i\psi''(\varphi_i)\,n_i^T\frac{dx_i}{d\theta} \qquad (17)
```

So an MPC can also limit the force on the vessel. In the one-dimensional picture, $N$ grows by $k\,dx_{\text{free}}$: pushing on with the inputs does not move the tip any more, but it presses it harder.

**Where a point just begins to touch, the slope jumps.** On one side the wall is there, on the other it is not. Every formula and every controller only knows the side on which the beam is.

> **Check yourself**
> 1. Why does friction not fit into this scheme?
> 2. How deep does a point go into a wall of 60 N/m if it is pressed with 1 mN?

## 17. Adding up from the tip

> **In one sentence:** all loads beyond a segment move as one rigid body when it bends, so they can be added up once instead of one by one.

This is pure speed, and it can wait for a second reading. In Eq. 7, each load needs a 72 × 72 matrix of its own. A beam along a wall has dozens of contacts, and the push between the tip magnets 384 pairs of charges.

Take segment $k$, and let $r = x - \bar p_k$ be the lever of each load beyond it. If everything beyond is moved by $dx$ and turned by $\phi$ about $\bar p_k$, the total force and the total moment change by sums that do not know the single loads any more:

```math
\begin{aligned}
f &= \sum F, \quad S = \sum T, \quad Y = \sum Y_a, \quad Y_a = [r]_\times T - Q^T, \\
X &= \sum\big(V - Y_a[r]_\times + [r]_\times([F]_\times - Q)\big), \\
H_{kj} &= -W_k^T\big(X - Y[\bar p_k - \bar p_j]_\times\big)W_j + \delta_{kj}(\ldots)
\end{aligned} \qquad (18)
```

$S$ is how the force changes when all is moved, $Y$ how the moment does, $X$ how the moment changes when all is turned. Going one segment towards the start, with $e = \bar p_k - \bar p_{k-1}$, only the reference point changes:

```math
Y_{\text{new}} = Y + [e]_\times S, \qquad X_{\text{new}} = X - Y_{\text{new}}[e]_\times + [e]_\times\big(Y^T + [f]_\times\big)
```

and then the loads at the node between them are added. One walk from the tip to the start gives all sums. The same idea computes the dynamics of robots with many joints in linear time.

Together with a compiled program and a better first guess ($u + \frac{du}{d\theta}d\theta$), a solve takes 0.15 ms and all slopes 0.08 ms. In contact it is 0.19 and 0.11 ms.

## 18. Is it right?

> **In one sentence:** never trust a derivative that has not been compared with differences, and never trust a model that has not been compared with a finer one.

### Checking a slope

Change an input by $+h$ and $-h$, and divide the difference by $2h$. The error has two parts. The curve is not straight, which costs about $h^2$. And the computer rounds, which costs about $\epsilon/h$, with $\epsilon$ the precision of the function. The best $h$ is in between, near $\epsilon^{1/3}$.

![One column of the Jacobian against differences of different size.](figures/differences.svg)

If the difference never falls below 1 % for any $h$, a term is missing. If it is 1e-6 at its best, the formula is right.

A second program that shares no code finds what differences cannot find: a wrong *energy*. Here the model exists twice, in Python and in C, and they agree to 14 digits.

### Checking the model itself

A correct derivative of a coarse model is still coarse. In its first version, the project let each segment run straight and bend at its *end*. All slopes of that model were right to eight digits. But compare its 24 segments with 144:

| State | Tip off, bend at the end | Tip off, bend in the middle | $k$: at the end, in the middle, exact |
|---|---|---|---|
| Start of the example | 0.04 mm | 0.005 mm | 54.1, 47.2, 47.2 mN/m |
| End of the plan | 0.6 mm | 0.03 mm | 81.7, 82.8, 82.6 mN/m |
| Step 7 | 1.3 mm | 0.02 mm | 26.8, 23.8, 23.7 mN/m |
| Soft and strongly bent (step 9, 210°) | 3.8 mm | 0.08 mm | 23.3, 17.8, 17.6 mN/m |

A bend at the end is a rule of *first order*: half the segment length gives half the error. With the bend in the middle (Eq. 2), the errors of the two halves cancel. That is a rule of *second order*: half the length, a quarter of the error. It costs nothing, and all formulas stay the same except for the point about which a segment turns. Where the beam is soft, the old rule made it look firmer than it is, and so it was wrong on the dangerous side.

> **Check yourself**
> 1. Your formula is off by exactly a factor of 2 for every $h$. What do you look for?
> 2. The error of a model falls from 1.0 to 0.5 mm when you double the number of segments. How many more doublings until 0.05 mm? And with the second-order rule?

# Part V: Optimisation

## 19. What is a good motion?

> **In one sentence:** a cost turns "follow the path, hold the tip firmly, move little" into one number, and its weights are exchange rates.

A motion is a list of states $z_1, z_2, \ldots$, with the speeds $v_j$ between them (change of $z$ per step of 0.1 s). $\Delta_j$ is the number of steps that stage $j$ stands for. The cost of a motion is

```math
\sum_j\Delta_j\Big(4\cdot10^6\,h(e_j) + 0.002\,(\ln k_j)^2 + |v_j|^2\Big) + 4\sum_j|v_j - v_{j-1}|^2 \qquad (19)
```

with $e$ the distance of the tip from its goal in metres, and $k$ the tip stiffness in N/m. The last stage counts for 24 steps more in the first two terms, for the time after the plan.

| Term | What it costs per step |
|---|---|
| Tip error | 1.0 for 0.5 mm, 0.01 for 0.05 mm |
| Soft hold | 0.068 at 3 mN/m, 0.025 at 30 mN/m, 0.012 at 83 mN/m |
| Motion | 0.0004 for one joint at full speed, 0.000009 for one catheter at full speed |
| Sudden change of speed | Four times that for a stop from full speed |

**Weights are exchange rates.** Holding the tip at 83 instead of 3 mN/m saves 0.055 per step. The same amount is paid for a tip error of $\sqrt{0.055/4\cdot10^6}$ m = 0.12 mm. So the controller accepts a steady error of a tenth of a millimetre for a firm hold, but not one of a millimetre. This is how to choose weights: write down two situations that should be equally good, and let their costs be equal.

**Why these shapes?**

- **$(\ln k)^2$** compares ratios. Twice as firm is worth something at any level, and more so when the tip is soft: 0.015 from 3 to 6 mN/m, 0.008 from 40 to 80.
- **$h(e)$** is $e^2$ up to $e_0 = 0.5$ mm, and then the straight line $e_0(2e - e_0)$ (a *Huber* cost). With a pure square, a tip that is 50 mm off after a snap would cost 10,000 per step, and nothing else would count.
- **$|v|^2$ is small but needed.** Five directions of motion do not move the tip. Without a cost for motion the best one would not be unique, and the robot would drift.
- **$|v_j - v_{j-1}|^2$** makes the motion smooth.

A known weakness: $v$ is in radians and metres, not in units of its limits. So at full speed, feeding a catheter costs 44 times less than turning a joint, and the MPC likes to feed for the smallest gain.

**Limits are not costs.** What must not happen is a limit; what should be good is a cost. The limits of this project:

| Limit | Value | Kind |
|---|---|---|
| Speed of joints and lengths | 0.02 rad and 3 mm per step | Hard |
| Range of joints and lengths | | Hard |
| Speed of the magnet | 5 mm and 0.03 rad per step and axis | High price |
| Magnet to the insertion point | 150 mm | High price |
| Magnet and tool to the head, magnet above the table | 36 mm to the centre of the magnet (22 mm for the small one) | High price |
| Inner catheter longer than the outer one | | High price |
| Stiffness ratio | $\rho \ge 0.5$ (chapter 13) | Low price |

There is no minimum distance between the two tips. Whatever makes that dangerous shows in $\rho$.

> **Check yourself**
> 1. What would the weight 0.002 have to be if a tip error of 1 mm (with a pure square) should be worth a hold of 83 instead of 3 mN/m?
> 2. Why is $\rho \ge 0.5$ not simply another cost?

## 20. Quadratic programs

> **In one sentence:** at the best allowed point, the pull of the cost and the push of the limits cancel.

All controllers here end in the same kind of problem, a cost with a quadratic function and limits with straight lines:

```math
\min_x\ \tfrac{1}{2}x^TPx + q^Tx \qquad\text{with}\qquad Gx \le h
```

![Left: the wish is outside the limit. Right: a soft limit cannot push harder than its price.](figures/qp.svg)

**An example to do by hand.** Which point with $x + 2y \le 2$ is closest to $(1, 2.5)$?

Without the limit it would be $(1, 2.5)$ itself, but there $x + 2y = 6$. So the solution lies on the limit. There, the slope of the cost must be balanced by the limit, which can only push at a right angle to its own line, so in the direction $(1, 2)$, with some strength $\lambda$:

```math
2(x - 1) + \lambda = 0, \qquad 2(y - 2.5) + 2\lambda = 0, \qquad x + 2y = 2 \quad\Rightarrow\quad \lambda = 1.6,\ x = 0.2,\ y = 0.9
```

**What $\lambda$ means.** It is the *price* of the limit. If the limit is loosened a little, to $x + 2y \le 2 + \epsilon$, the cost falls by $1.6\,\epsilon$. An MPC whose $\lambda$ on "distance to the head" is large would like to get closer to the head.

**The general rule** (Karush, Kuhn and Tucker). $x$ is the solution if there are numbers $y_i$, one per limit, with

| Condition | In words |
|---|---|
| $Px + q + G^Ty = 0$ | The pulls and pushes cancel |
| $Gx \le h$ | All limits hold |
| $y_i \ge 0$ | A limit can only push back, never pull |
| $y_i\,(h - Gx)_i = 0$ | A limit that is not touched does not push |

If $P$ curves upwards in every direction, there is exactly one solution, and these conditions find it. That is why quadratic programs are so useful: no local minima, and a proof when you are done.

**Soft limits.** Sometimes no $x$ keeps all limits, for example when the magnet already is too close to the head. Then allow the limit to be broken by $t \ge 0$, at a price $c$ per unit: add $c\,t$ to the cost. A limit now pushes with $c$ at most. In the example it needs 1.6. With $c = 2$ the solution does not change at all. With $c = 1$ the limit gives way: $\lambda = 1$, $x = 0.5$, $y = 1.5$, broken by 1.5. *A price above the push that is needed keeps the limit exactly, and a price below bends it.* This is why the price for the robot's limits goes up to 1000.

> **Check yourself**
> 1. Verify that the cost falls by 1.6 per unit when the limit is loosened.
> 2. Why must the price be linear in $t$? What would $t^2$ do?

## 21. How the solver finds it

> **In one sentence:** it walks to the solution through the middle of the allowed region, and lets the limits come closer in every step.

The difficult part of the rule is $y_is_i = 0$, with $s = h - Gx$ the room that is left: for each limit one has to know whether it is touched. A plan has over 1000 limits, so there are over $2^{1000}$ cases. An *interior-point method* replaces the zero by a small number $\mu$ and solves

```math
\begin{aligned}
Px + q + G^Ty &= 0, & Gx + s - t &= h, \\
s_iy_i &= \mu, & t_iw_i &= \mu, \quad w = 1 - y
\end{aligned} \qquad (21)
```

(with $\mu = 0$ at the solution; $t$ and $w$ belong to the soft limits, whose price is scaled to 1). Now every limit pushes a little, even from afar, and the solution stays inside. As $\mu$ shrinks, it moves to the true one.

**By hand:** $\min\frac{1}{2}(x-2)^2$ with $x \le 1$. Here $y = 2 - x$ and $s = 1 - x$, so $(1-x)(2-x) = \mu$:

| $\mu$ | 1 | 0.1 | 0.01 | 0 |
|---|---|---|---|---|
| $x$ | 0.38 | 0.91 | 0.990 | 1 |
| Push $y$ | 1.62 | 1.09 | 1.010 | 1 |

**One Newton step.** Eq. 21 has four groups of unknowns, but three can be eliminated. Take $ds$ and $dt$ from the products, put them into the second equation, and get $dy = D(G\,dx + \ldots)$. What remains is

```math
\big(P + G^TDG\big)\,dx = \ldots, \qquad D_i = \frac{1}{s_i/y_i + t_i/w_i}
```

So a limit acts like an extra spring of stiffness $D_i$. Far away ($s$ large, $y$ small) it is nearly zero. Close to an active limit it becomes very stiff.

**Two things make it fast.**

- *Mehrotra's trick.* First compute the step straight to $\mu = 0$, and look how far one gets before some $s$ or $y$ would become negative. If far, aim close to zero; if not, stay further inside. Then correct for the products $ds\cdot dy$, which Newton's method neglects. The second step uses the same factorised matrix.
- *The band.* A stage of a plan only touches its neighbours, so far from the diagonal all entries of $P + G^TDG$ are zero. For 25 stages of 8 unknowns, solving takes $n\,b^2 \approx 10^5$ operations instead of $n^3/3 \approx 2.7\cdot10^6$.

About 25 such steps solve a QP of these controllers, in 10 ms. A popular general solver, OSQP, takes many cheap steps instead. On these problems it needs over 10,000 of them, because the tip error weighs so much more than all else.

> **Check yourself**
> 1. Derive $(1-x)(2-x) = \mu$, and solve it for $\mu = 0.1$.
> 2. Why may $s$ and $y$ never become exactly zero on the way?

## 22. Improving a whole motion: SQP

> **In one sentence:** take the slopes at every stage, solve a QP for the best change of the whole motion, check it with the real beam, and repeat.

A plan over the whole path has 25 stages with 8 inputs, so 200 unknowns. Tip, stiffness and margins are curved functions of them. *Sequential quadratic programming* handles curved problems by solving many straight ones:

```math
\min_x\sum_j\Delta_j\Big(4\cdot10^6\,w_j\,|e_j + J_jx_j|^2 + 0.004\,\ln k_j\,g_j^Tx_j + \tfrac{1}{2}x_j^TB_jx_j\Big) + \text{motion}, \qquad |x_j| \le \text{trust} \qquad (23)
```

$x_j$ is the change of stage $j$, $e_j$ its tip error now, $J_j$ and $g_j$ the slopes of tip and $\ln k$ *at that stage*, and $w_j = \min(1, e_0/e_j)$ takes care of the Huber cost.

### Where the curvature comes from

Take a cost that is a square, $r(x)^2$. Its second derivative is

```math
\frac{d^2}{dx^2}r^2 = 2r'^2 + 2r\,r''
```

The first part only needs the slope $r'$. The second needs the curvature of $r$, but it is multiplied by $r$. If $r$ is small at the solution, one can leave it out. That is the *Gauss-Newton* method, and Eq. 23 uses it for the tip error.

For this project it is not enough. $\ln k$ is not small at the solution (−2.5 at 83 mN/m). And when all eight inputs move along the path of constant tip position, the tip leaves that path like a tangent leaves a circle, with a weight of 4 million on the difference. So the missing part must come from somewhere.

**BFGS: learn it from what happened.** After a step $x$, the slope of the cost has changed by $y$. A good curvature matrix would have predicted that: $Bx = y$. The formula with this property that changes $B$ least, and keeps it symmetric and positive, is

```math
B \leftarrow B - \frac{Bx\,(Bx)^T}{x^TBx} + \frac{yy^T}{x^Ty} \qquad (24)
```

The second term removes what $B$ said about the direction $x$, the third puts in what was seen. By hand: $B = I$, $x = (1, 0)$, $y = (4, 1)$ gives

```math
B = \begin{bmatrix}1&0\\0&1\end{bmatrix} - \begin{bmatrix}1&0\\0&0\end{bmatrix} + \frac{1}{4}\begin{bmatrix}16&4\\4&1\end{bmatrix} = \begin{bmatrix}4&1\\1&1.25\end{bmatrix}, \qquad Bx = (4, 1)
```

If $x^Ty \le 0$, the cost curves downwards there. The QP would then have no lowest point, so $y$ is mixed with $Bx$ until $x^Ty$ is safely positive (*damping*).

![The cost of one plan during SQP.](figures/sqp.svg)

Without the learnt curvature, this plan is still at a cost of 4.06 after 200 QPs, instead of 3.83. The difference looks small, but most of the cost cannot be avoided by any plan.

### Making it robust

| Idea | Reason |
|---|---|
| **Accept a change only if the real cost falls**, computed with the real beam at every stage | The QP only knows straight lines |
| **Trust box:** no input may change by more than so much. If the cost falls as promised, the box doubles; if it rises, it shrinks to a third | Slopes are right only close by |
| **First loose, then tight:** begin with 1 % of the weight on the tip error | Holding the tip exactly allows only a narrow, curved valley to walk in. If the tip may slip by a few millimetres, the plan can cut across |
| **First cheap, then expensive limits** | For the same reason |
| **Few stages:** every step at first, later every 16th | The near future needs detail, the far future only a direction |
| **Test the finished plan** in small steps | The beam could snap between two stages |

### What SQP cannot do

It only goes downhill. So it ends at the bottom of the valley in which it starts. On the S-bend there is only one valley: plans from three different routes and the plan that starts from the linear MPC all become the same motion. In the light scene there are three. Two routes of the map end at costs of 4.19 and 4.24. The plan that starts from the linear MPC ends in a dead end, where the tip cannot follow its path. No improvement of SQP changes that. One has to start elsewhere, and that is what the map is for.

> **Check yourself**
> 1. For $r = x^2 - 2$ at $x = 1.4$, how large are the two parts of the second derivative of $r^2$?
> 2. Do one more BFGS update of the example, with $x = (0, 1)$ and $y = (1, 2)$.
> 3. Why is $B$ thrown away when the weight changes from loose to tight?

# Part VI: The controllers

## 23. The loop they all share

> **In one sentence:** a controller never carries out its plan; it makes the first move, looks again, and plans anew.

Every 0.1 s the same things happen:

1. The camera measures the tip. The model says which shape the beam should have now.
2. The controller chooses the best change $v$ of the eight inputs.
3. `allowed` checks the geometry: head, insertion point, table, speeds. If $v$ would break a limit, it is bent along that limit or cut short.
4. The robot moves by $v$, the beam follows, and the next round begins.

This is *model predictive control* (MPC): predict with a model, optimise over a *horizon*, use only the first move. Throwing most of the plan away is what makes it feedback. If the beam did not do what the model said, the next plan starts from where the beam really is.

**Where are the dynamics?** In most textbooks, an MPC predicts with equations of motion: $x_{t+1} = f(x_t, v_t)$. Here the state is $z$, and $z_{t+1} = z_t + v_t$. The beam is assumed to be at rest at every moment (*quasi-static*), so its shape follows from $z$ through the energy. That fits, because the tip only moves with 3 to 4 mm/s. But there is one thing that $z$ does not say: *which* of several stable shapes the beam has. So the strains $u$ belong to the state too. Every solve starts from the shape before.

**The simulated beam** follows the robot in small steps, and slides from shape to shape as a real one does. It can snap. If one solved it anew at every step from a straight line, it would jump out of a bad shape for free, and no controller would ever fail.

**`allowed` knows nothing about the beam.** That is on purpose. A safety check should not depend on the part of the system that is most likely to be wrong.

> **What is missing for the rig:** the arm reacts with a delay. The project's MPC for one catheter (`delay_aware_mpc.py`) predicts the state at the moment when its command will arrive, and plans from there. The new controllers do not do this yet.

> **Check yourself**
> 1. Why is it dangerous to test controllers on a beam that is solved from a straight line each time?
> 2. The camera shows the tip. Which part of the state does it not show?

## 24. Inverse Jacobian

> **In one sentence:** it asks for the smallest motion that puts the tip on its next goal.

```math
\min_v\ w\,|y + Jv - y^*|^2 + |v|^2 \qquad\text{within the limits of the robot}
```

Without limits, the solution is a formula. Set the slope to zero and solve:

```math
v = J^T\Big(JJ^T + \tfrac{1}{w}I\Big)^{-1}(y^* - y)
```

For large $w$, this is the *pseudo-inverse* of $J$. Of all motions that do the job, it takes the shortest one. The part $1/w$ (*damping*) keeps $v$ finite when $J$ has a direction in which the tip hardly answers.

**What it is good at.** It is simple and fast, and it follows any path almost exactly, as long as the tip answers as the Jacobian says.

**What it cannot see.** Stability is not in its problem at all. Worse, it asks for the *shortest* motion, and a soft beam needs less motion for the same way of the tip. So a beam that gets softer looks like progress. On the way to a snap, its commands get smaller and smaller while the tip follows perfectly.

**How it fails.** On the S-bend, it tracks without any visible error for 3.5 seconds. Then the tip snaps, by up to 5 cm, again and again.

> **Check yourself**
> 1. Derive the formula from the cost. (Use $(J^TJ + \epsilon I)^{-1}J^T = J^T(JJ^T + \epsilon I)^{-1}$.)
> 2. Which of the five free directions does it use?

## 25. Linear MPC

> **In one sentence:** the same, but for 15 steps at once, as if the slopes of now would last.

```math
\min\sum_{j=1}^{15}\Big(w_j\,|y + Jx_j - y_j^*|^2 + |v_j|^2 + 4|v_j - v_{j-1}|^2 + 0.002\,(\ln k + g^Tx_j)^2\Big), \qquad v_j = x_j - x_{j-1} \qquad (22)
```

$x_j$ is the change of $z$ from now to stage $j$.

**What the horizon brings.** The controller sees the corner of the path and the limit of a joint 1.5 s before they come. It can slow down in time, and its motion is smooth.

**What it does not bring.** All 15 stages use the same $J$. So the horizon contains no knowledge about the beam that the present moment does not have. In the study with the large magnet, the linear MPC without the last term loses the tip in 9 of 100 runs, the inverse Jacobian in 10. With the small one, both lose 77.

**With the last term, and the limit on $\rho$,** it is another controller. $g$, the slope of $\ln k$, tells it where the tip is held more firmly, and it uses its free directions to go there. It loses none of the 100 tips with the large magnet, and 5 with the small one. This is, in short, what "raise the stability step by step" means in the literature.

![The first moments of the S-bend with this controller. Thin: the two ways to hold the tip from where the magnet is. The robot starts in the one that pushes, and changes to the one that pulls where both are the same.](figures/through_the_gate.svg)

The figure shows what the last term does. The robot starts in a pose that pushes. The controller follows the slope of $\ln k$, and that leads it to the only place where one can change from pushing to pulling without letting go of the tip. All ten starts of the study in which the large magnet pushes end in this way.

**How it still fails.** It is greedy: it takes what makes the hold firmer *now*. In the light scene it starts in a good pose. It could follow the path if it did nothing special. But feeding the outer catheter makes the hold firmer at once, so it feeds it, until it ends right behind the inner tip. Now the tip is held very firmly, but nothing soft is left that could bend into the side branch. The tip is lost by 24 mm.

![The light scene. The two controllers that know about stability, but do not have the map, lose the tip.](figures/controllers_light.svg)

> **Check yourself**
> 1. The horizon gets twice as long. Which mistakes does that cure?
> 2. Why does $(\ln k + g^Tx)^2$ not simply push the controller to infinity along $g$?

## 26. Nonlinear MPC with one solution

> **In one sentence:** it knows the real, curved model over the whole path, but it only improves the plan that it has.

Now every stage has a beam of its own (chapter 22), and the horizon reaches to the end of the path. A first plan is made before the start: SQP improves the motion of the linear MPC until nothing more is gained. Then, at each step, one round of SQP keeps the plan up to date. One is enough, because the plan of 0.1 s ago is almost right. (This is known as *real-time iteration*.)

**What it brings.** It uses its freedom early, because it sees that a soft place comes later. It also tracks better than the linear MPC with stability (0.000 against 0.05 mm on average with the large magnet), because its slopes are right at every stage.

**How it fails.** Everything it does is a small improvement of something it already has. In the light scene, that something is the dead end of the linear MPC. To get out of it, the plan would have to become worse first, and SQP takes back every step that does. So it ends in the same place.

It is worth being exact here, because reviewers will ask. The obstacle between the two solutions is not the energy barrier of chapter 12. That one lies between two *shapes of the beam* at the same inputs. This one lies between two *motions of the robot*, in the cost.

## 27. The map

> **In one sentence:** list all poses that hold the tip, connect those between which the robot can move, and find the cheapest way through the net from its end.

### Which poses are there?

Count the freedom. Eight inputs are three numbers for the place of the magnet, two for the direction of its dipole, one for its turn about the dipole, and two lengths. The turn does nothing. The tip has to be at a given point: three equations. So $8 - 1 - 3 = 4$ numbers can be chosen freely. The map chooses them like this:

| Number | In the map |
|---|---|
| Distance from the head | None: as close as allowed, because a close magnet holds best |
| Place round the head (2) | 114 places in the steps, 348 in the project |
| Length of the outer catheter (1) | 4 or 5 values |
| Direction of the dipole (2), length of the inner catheter | Solved, so that the tip is at the point |

The last row has three unknowns and three equations, so it has only separate solutions. How many, and where?

### Two ways from one place

The warm-up has the answer in small. There, the field had to supply $b\sin\delta = \varphi$ to hold the needle. What was left of its strength, $b\cos\delta = \pm\sqrt{b^2 - \varphi^2}$, could point one way or the other. The beam does the same.

**The natural shape.** Take the beam with its tip at the right place, held there by a small push on its end instead of by the magnet. Near this shape, everything may be treated as linear.

**What a dipole does to it.** Let the dipole have the direction $d$, a vector of length 1. The field is linear in the dipole, so the slope of the energy is $g_0 - G\,d$: $g_0$ is what the tubes, the weight and the push between the tips contribute, and the three columns of $G$ are the effect of a dipole along each axis. The beam gives way by $H^{-1}(Gd - g_0)$, and the tip moves by $SH^{-1}(Gd - g_0)$. This must be zero, except in the direction in which feeding the inner catheter moves the tip (nearly the direction of the beam's end), because there the feed makes up for it. With $n_1$ and $n_2$ at a right angle to that direction,

```math
A\,d = b, \qquad A = XG, \quad b = Xg_0, \quad X = \begin{bmatrix}n_1^T\\n_2^T\end{bmatrix}SH^{-1}
```

**A line and a sphere.** These are two equations for the three numbers of $d$, so a straight line. Its point closest to zero is $m_0 = A^T(AA^T)^{-1}b$, and its direction is the $n$ with $An = 0$. But $d$ has the length 1, which is a sphere. Because $m_0$ and $n$ are at a right angle, the two meet where $|m_0|^2 + s^2 = 1$:

```math
d = m_0 \pm\sqrt{1 - |m_0|^2}\;n \qquad (32)
```

| | In the warm-up | In the beam |
|---|---|---|
| What must hold the tip | $b\sin\delta = \varphi$ | $m_0$ |
| What is left over | $b\cos\delta$, along the needle or against it | $\sqrt{1 - \lvert m_0\rvert^2}$, along $n$ or against it |
| Two ways: the field attracts, or it repels | $b > \varphi$ | $\lvert m_0\rvert < 1$ |
| The gate: both are the same | $b = \varphi$ | $\lvert m_0\rvert = 1$ |
| The magnet is too weak | $b < \varphi$ | $\lvert m_0\rvert > 1$ |

So $|m_0|$ is the *share of the magnet that is needed to hold the beam*. It is a very useful number. It tells whether a place of the magnet can work at all, before any beam is solved. And it says how the magnet can get from pushing to pulling: it has to go to a place where it can only just hold the beam.

![Left and middle: the two ways from one place. Right: the magnet is lifted off the head, until both ways are the same.](figures/two_ways.svg)

**What the formula cannot say.** It treats the beam as linear near one shape. In the figure the two ways really meet at 98 %, and in the runs with the large magnet at 83 to 89 %. And balance is not stability: some of the solutions lie on a ridge. So each one is only a start for Newton's method, which needs about six steps to make it exact, and says whether the beam stays there.

**It finds nearly everything.** The project compared it with random starts for Newton's method, at thousands of combinations of a place on the head, a point on a path, and an outer length. Share of all poses that were found:

| Tries for each combination | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Eq. 32 (it has only two) | 99 % | 99.3 % | | | |
| Random directions | 26 % | 46 % | 72 % | 91 % | 98.9 % |

(With the large magnet. The better of its two ways is tried first.)

**Are there never more than two?** The proof only holds to first order. So 48 different starts were tried at each of 11,920 combinations, in all four settings. More than two solutions turned up at 2 of them.

### How often are there two ways?

29,760 random combinations, on 20 paths:

| Of all combinations | 50 mm magnet, with weight | 50 mm, balanced | 30 mm, with weight | 30 mm, balanced |
|---|---|---|---|---|
| Magnet too weak, $\lvert m_0\rvert \ge 1$ | 18 % | 8 % | 79 % | 28 % |
| **Of the others:** pulling is allowed | 41 % | 50 % | 43 % | 64 % |
| Pushing is allowed | 1.3 % | 1.1 % | 7 % | 9 % |
| Both are | 1.3 % | 0.8 % | 6 % | 7 % |
| Pushing gives a balance, but not a stable one | 92 % | 93 % | 72 % | 62 % |
| Allowed pushes that really repel the tip ($a < -0.5$) | 0 of 321 | 179 of 290 | 6 of 449 | 1489 of 1854 |

("Allowed": stable, $\rho \ge 0.5$, and within the limits of the robot. The others fail because of one of these. "Balanced": the tip magnets are carried by something, for example by small floats, so that they have no weight. Our instrument is not like that. It shows what the weight changes.)

Three lessons. *The formula always has two answers, but the beam usually accepts only one of them.* The strong magnet makes this worse: where it pushes, it pushes the beam over. And with weight, a push that is allowed is hardly a push any more. A small magnet needs nearly its whole dipole to carry the rings, and where that is so, both ways are nearly the same. In one sentence: **a magnet that is strong enough to carry the rings is too strong to repel them.** So with weight, the choice is rarely "push or pull". It is mostly "from where".

![The map at the start of the S-bend, unrolled round the head. The darker, the more firmly the tip is held.](figures/the_map.svg)

### The catheter can be switched off

There is one more way from a push to a pull, and it does not pass the gate. Look at the matrix $A$ again. It says how the tip moves when the dipole changes. It is a sum of two parts, one for each tip magnet, and the two work against each other, because the tip magnets point in opposite directions.

**By hand.** Let a uniform field turn the inner tip magnet with the torque $\tau$. The outer one is 17 % stronger and points the other way, so it gets $-1.17\,\tau$. For small bends of a straight tube, a torque bends every part before it by $\tau/EI$, and each bend moves the tip by its distance from it. In the overlap, only $-0.17\,\tau$ is left of the two torques. The free part of the inner tube feels $\tau$ alone. With $e = 2$ mm for the inner tip magnet itself, which does not bend, the tip moves by

```math
y = \tau\left[\frac{L_e\,(L_e/2 + e)}{EI_i} - 0.17\,\frac{L_o\,(L_o/2 + L_e + e)}{EI_i + EI_o}\right]
```

With a long free part the first term wins, with a short one the second. In between, they cancel: for a tube of 80 mm at $L_e = 7.2$ mm. A real magnet does not make a uniform field. It also pulls, and for the magnet close to the head, the model finds the place at 5.5 mm:

| Distance of the tips $L_e$ (mm) | 3 | 4 | 5.5 | 7 | 10 | 20 |
|---|---|---|---|---|---|---|
| By turning, the 50 mm magnet can move the tip sideways by up to ± (mm) | 0.9 | 0.6 | 0.3 | 0.7 | 1.9 | 7.1 |
| The 30 mm magnet | 0.25 | 0.18 | 0.10 | 0.21 | 0.57 | 2.1 |

(Medians over some 30 places of the magnet round the head.)

At this distance the catheter is as good as *switched off*. The magnet can turn from pushing to pulling right at the head, and the tip hardly notices. The price: nobody holds it meanwhile but the tubes. A balanced tip stays where it is. One with weight sags by 7 mm, if the magnet does not carry it.

This was not planned. SQP had a plan to improve in which the magnet went far away from the head to turn there. What came back was a plan in which it turned at the head, with the tips 4 to 6 mm apart. The explanation came afterwards. (Others had seen the effect: Xu, Li and Zuo (2026) park a catheter in this way while they steer another one.)

**Do the runs use these two doors?** Yes. In 108 of the project's first 400 runs, the magnet changes from pushing to pulling. In 43 of them it does so with the tips less than 10 mm apart. In 63 of the other 65, $|m_0|$ is between 0.83 and 1.18 at that moment: the gate.


### The cheapest way

Poses are the dots of a net, moves its links. A link takes as many steps as the speed limits demand. Each step in pose $i$ costs $c_i = 0.002\,(\ln k_i)^2$. In the example there are 1424 poses, 45,932 links and 240 steps. From a single pose at the start, that makes up to $10^{34}$ different ways.

Richard Bellman's idea needs no search through them. Let $V_t(i)$ be the least cost from pose $i$ at time $t$ to the end. If the best way from $i$ goes through $j$, then what follows after $j$ must be the best way *from $j$*. Otherwise one could replace it by a better one. So

```math
V_t(i) = \min\Big(c_i + V_{t+1}(i),\ \min_jn_{ij}\,(c_j + c_{\text{move}}) + V_{t+n_{ij}}(j)\Big), \qquad V_T(i) = 24\,c_i \qquad (25)
```

with $n_{ij}$ the steps for a move. Start at the end, where the cost is known, and work back to now. Every link is looked at once per step: $240\cdot45{,}932 \approx 11$ million operations, done in a thirtieth of a second.

![The same with three poses and five steps.](figures/bellman.svg)

**Do the figure by hand.** The last column counts double: 8, 12, 2. One step before the end, from the middle pose: staying costs $6 + 12$, going up $4 + 8 = 12$, going down $1 + 2 = 3$. So $V = 3$. Continue to the left. At the left end the soft pose has the value 12: it goes through the softer one, because the firm one saves more later. Staying would cost $5\cdot4 + 8 = 28$. A controller that takes what is best *now* would stay.

**What it needs.** The cost must be a sum over time, and the pose must say everything that matters for the future. That includes the shape of the beam. So two poses count as neighbours only if the angle between tip magnet and field is similar as well. If not, there is a snap in between.

**Waiting.** The tip sets off at a fixed time. If the magnet starts in a bad place, there may be no way that is fast enough. Then the tip can wait at the start of its path. Poses and links do not depend on time, so a map with a wait needs no new poses. Only the table of when each pose may be used is shifted.

**Six ends.** One table gives the best way of all. The project wants *several different* ones, so it makes six tables. Each allows only one kind of end: attracting or repelling, with the magnet on the + side, above, or on the − side.

> **Check yourself**
> 1. Fill in the values of the Bellman figure from right to left.
> 2. Why does a table of values help when the robot is not where the route wanted it to be?
> 3. The map keeps the magnet as close to the head as allowed. When could that be wrong?
> 4. Balanced tips: the strong magnet has an allowed push in 1 % of the cases, the small one in 9 %. Why does the *weaker* magnet leave more of them?
> 5. Why can a catheter with a single tip magnet not be switched off?

## 28. The multi-solution MPC

> **In one sentence:** the map is coarse but sees everything, SQP is exact but sees only its valley, and together they find the best motion.

**Before the start**

1. Make the map and the six tables of values.
2. Follow each table from the start pose. Take the cheapest route, turn it into a smooth motion, and improve it with SQP. If that gives no good plan, take the next route.
3. Make the plan of the one-solution MPC as well.
4. If neither of the two is good, let the tip wait at its start, 0.8 s, 1.6 s, and so on, and begin again with step 2.
5. If it has a chance to be cheaper still, make a **regrasp**: while the tip waits, switch the catheter off (chapter 27), take the magnet to the pose from which the cheapest of all routes starts, and switch the catheter on again. SQP improves this, too.
6. Follow the cheapest plan of all.

A plan is *good* if it keeps all limits, and the tip never leaves its path by more than 0.5 mm.

**Every 0.1 s**

7. One round of SQP for the plan. Send its first move.

**Two promises follow from this,** and neither needs a statistic. By its own model, the controller never sets off with a worse plan than the one-solution MPC, because that plan is always a candidate. And it never sets off with a plan that breaks a limit or loses the tip. If there is none, it says so *before* the robot moves.

**Why let go of the tip?** Imagine a balanced tip that is to be held on the axis of the straight tubes. It takes no force to hold it there: $m_0 = 0$, wherever the magnet is. The magnet can pull or push along the tube, but it can go nowhere where $|m_0| = 1$. So there is no gate, and a robot that starts with a push cannot get to a pull while it holds the tip there. No map can show a way, because there is none. All paths of the study begin on this axis. The way is free only when the tip has left it, and that can be too late: from 4 of the 200 balanced starts, there was no good plan at all. Yet it is easy to help: let go, turn, take hold again. From 19 more of them a good plan existed, but letting go was cheaper.

![The same start with the local plan and with a regrasp. In the first two seconds the two tip magnets come close together, and the magnet swings round from pushing to pulling.](figures/regrasped.svg)

**Why not keep several plans on the way?** The first version of this controller did. It brought up to four plans up to date while it moved, asked the map again every few seconds, and changed its plan when another one became cheaper. The project ran both from all 300 starts. The version with several plans had one or two at the start, never changed over to another one on the way, and ended every run with the same stiffness as the one that chooses once. So choosing once is enough, and the controller became half as long. It would be different if the world changed on the way, for example if the head moved.

**What it costs.** On one core of a laptop, the project makes the map of a path once, in 45 s (20 to 60 s). Planning then takes 27 s (median) before the robot moves, and nearly all of it is SQP. After that, a step takes 24 ms (median) of the 100 ms that it has, and 2 of 1000 steps take longer than that. Inside a vessel it is 50 ms, and one step in five takes too long. That is not fast enough yet for a real robot.

![The light scene. The multi-solution MPC first takes the magnet to the + side, although it has to end on the − side.](figures/round_the_head_light.svg)

![The same from the point of view of the map. Colour: the firmest hold that is possible at that time with the magnet at that angle round the head.](figures/landscape_light.svg)

The second picture is worth a long look. At the start all places are good, so nothing tells a controller that a choice has to be made. At the end only a band on the − side holds the tip firmly. The map knows this from the start, because it is made from the end.

**What it does not promise.** It is not a proof of the best solution. The map has gaps, it keeps the magnet as close to the head as allowed, and only one of its routes and one regrasp are made into plans.

> **Check yourself**
> 1. Why not run SQP from 1000 random starts instead of building a map?
> 2. Why is the plan of the one-solution MPC always among the candidates?
> 3. Both plans exist, and the local one is cheaper. Was the map useless?
> 4. For tip magnets with weight, a regrasp was never the best plan. Why?

## 29. The five side by side

![Tip error, stiffness and stiffness ratio on the S-bend.](figures/controllers.svg)

| | Inverse Jacobian | Linear MPC | Linear MPC with stability | Nonlinear, one solution | Nonlinear, several solutions |
|---|---|---|---|---|---|
| Looks ahead | 1 step | 15 steps | 15 steps | to the end | to the end |
| Beam it assumes later | as now | as now | as now | solved at every stage | solved at every stage |
| Knows $k$ and $\rho$ | no | no | their slopes | yes | yes |
| Finds another valley | no | no | no | no | yes |
| Can let the tip wait, or let go of it | no | no | no | no | yes |

The project ran all five from the same 100 starts on 20 paths, in four settings:

| Of 100 runs | Inverse Jacobian | Linear MPC | Linear MPC that knows about stability | Nonlinear MPC, one solution | Multi-solution MPC |
|---|---|---|---|---|---|
| Tip lost, 50 mm magnet, with weight | 10 | 9 | 0 | 0 | 0 |
| Tip lost, 50 mm, balanced | 28 | 24 | 6 | 4 | 0 |
| Tip lost, 30 mm, with weight | 77 | 77 | 5 | 3 | 0 |
| Tip lost, 30 mm, balanced | 30 | 28 | 11 | 5 | 0 |
| Firm at the end, 50 mm magnet, with weight | 2 | 2 | 98 | 100 | 100 |
| Firm at the end, 50 mm, balanced | 0 | 0 | 78 | 92 | 100 |
| Firm at the end, 30 mm, with weight | 0 | 0 | 91 | 96 | 100 |
| Firm at the end, 30 mm, balanced | 0 | 0 | 69 | 91 | 100 |

Firm at the end: the tip is held at most 10 % softer than by the firmest hold that any of the five reached on the same path.

Read the table from left to right, as a series of experiments. Each column adds one thing:

- **A horizon** alone brings little.
- **Knowing about stability** brings nearly all of the safety, and the firm hold.
- **The curved model over the whole path** brings a tip that stays on its path to within a few µm, and a few more firm ends.
- **The map, the wait and the regrasp** bring the rest.

And read it from top to bottom, as a lesson about the instrument. With the strong magnet and weight, any controller that knows about stability will do. In the other three settings it will not. A small magnet that has to carry the tips is only just strong enough, and what helps there is to wait until it is in place. A balanced catheter can also be held by a push, well enough to stay there. Then one has to look beyond the present pose, or let go of the tip. *Whether a clever controller is needed depends on the hardware.* That is a result too, and an honest paper has to say it.

> **Check yourself**
> 1. Which single number of the table would you show to somebody who has 10 seconds?
> 2. With the strong magnet and weight, the linear MPC with stability is as safe as ours. Name two reasons to use ours all the same.

# Part VII: Learning

## 30. What can be wrong with a model?

> **In one sentence:** every kind of error leaves its own trace in the measured tip, and one has to correct it at the place where it arises.

| What differs from the model | In the studies | What it does |
|---|---|---|
| Stiffness of the two tubes | up to ±30 % | The tip answers more or less strongly, and snaps come at another place |
| Strength of the external magnet | up to ±10 % | Looks almost like tubes that are stiffer or softer |
| Place and direction of the start | 1 mm, 3° | Shifts and turns everything |
| Slack at the groin, feed that arrives only in part | up to 5 mm, 80 to 100 % | The lengths are wrong, by an amount that depends on the past |
| Vessel, compared with the image | 0.7 mm | The beam touches earlier or later |
| Friction at the wall | coefficient up to 0.3 | The tip lags behind |
| Camera | 0.05 mm of noise | |

There are three ways to correct a prediction:

```math
y(z) \approx \hat y(z, x) + d + \Delta J\,(z - z_{\text{now}}) \qquad (29)
```

| | What is learnt | Where it holds | How fast |
|---|---|---|---|
| $d$ | The tip error that is left: 3 numbers | Here | At once |
| $\Delta J$ | How the tip answers differently: 24 numbers | Near here | After some moves |
| $x$ | The beam itself: 8 numbers | Everywhere | After some seconds |

For a controller that follows one path, "here" may be enough. A controller that *chooses* between far apart solutions must know how the beam behaves where it has never been. So the third way is needed for this project, and it is the reason why choice and learning belong in one paper.

## 31. An offset

> **In one sentence:** compare the measured tip with the model, and add the difference to every prediction.

After each step, set $d = y_{\text{real}} - \hat y(z)$. Then the model is right at the present pose. What about the next step? Take one input, with the slope $J_m$ in the model and $J_r$ in reality. The controller chooses the move that should bring the tip to $y^*$, so it moves by $(y^* - y)/J_m$. The real tip answers with $J_r$ times that. What is left of the error is

```math
y_{\text{new}} - y^* = \Big(1 - \frac{J_r}{J_m}\Big)(y - y^*)
```

| $J_r/J_m$ | 0.5 | 1 | 1.5 | 2 | 2.5 | −0.5 |
|---|---|---|---|---|---|---|
| Error after each step | × 0.5 | 0 | × −0.5 | × −1 | × −1.5 | × 1.5 |

So an offset works even if the model's slope is wrong by half. That is the power of feedback, and it is why the offset does most of the *tracking*. It fails in two cases: if the real beam answers more than twice as strongly, and if it answers in the wrong direction. The first is what happens near a snap. The second can happen at a wall that the model does not know.

And an offset only corrects the tip. The model keeps its wrong stiffness, and with it the wrong idea of where the snap is.

> **Check yourself**
> 1. The model has tubes that are twice as stiff as the real ones, and no magnets are near. Does the loop with an offset converge?
> 2. Why does the MPC not see the wrong $\rho$ in its data?

## 32. A learnt Jacobian

> **In one sentence:** after each move, compare how far the tip went with how far it should have gone, and correct the slope in the direction that was just used.

In step $n$, the inputs moved by $s$ (in units of their limits), and the tip by $\Delta y$, while the model said $\Delta\hat y$. The surprise is $\Delta y - \Delta\hat y = \Delta J\,s + \text{noise}$. One move says nothing about directions in which it did not go. A *Kalman filter* keeps account of that: beside the estimate, it holds a matrix $P$ that says how unsure each direction still is.

**With one number,** it is easy. Let $x$ be unknown, with variance $P$. We measure $e = s\,x + \text{noise}$ of variance $R$, and correct $x$ by $g\,(e - s\,x)$. Which gain $g$ is best? The variance afterwards is $(1 - gs)^2P + g^2R$. Its slope in $g$ is zero at

```math
g = \frac{Ps}{s^2P + R}, \qquad P_{\text{new}} = (1 - gs)P
```

If the measurement is good ($R$ small), $g \approx 1/s$: believe it. If it is poor, $g \approx 0$. In the project the same is done for the three rows of $\Delta J$ and all eight directions:

```math
g = \frac{Ps}{s^TPs + R}, \qquad \Delta J \leftarrow \Delta J + (\Delta y - \Delta\hat y - \Delta J\,s)\,g^T, \qquad P \leftarrow P - g\,(s^TP) + P_{\text{drift}} \qquad (30)
```

At the start, $\sqrt P$ = 0.3 mm per full step, and the noise $\sqrt R$ = 0.05 mm. So one full step already corrects 97 % in its direction. A step of a tenth corrects a quarter. $P_{\text{drift}}$ lets old knowledge fade.

**What it brought.** Less than hoped. With it, the tip error is smaller in 123 of 240 cases, which is what a coin would give. On top of the fitted parameters of the next chapter, it makes the error even 3 to 5 % larger. It learns the slope *here*, and the MPC has gone somewhere else by the time it could use it.

> **Check yourself**
> 1. The robot moves only one joint for ten steps. Which columns of $\Delta J$ are known then?

## 33. Fitting the beam

> **In one sentence:** find the beam that explains the last measured tips, but do not believe in large differences without evidence.

The unknowns are eight numbers: two stiffnesses (as logarithms), two angles and two shifts of the start, and two lengths.

### Where the formula comes from

Before any measurement, we believe that $x$ is near zero, give or take $\sigma_i$: a probability $\propto\exp\big(-\frac{1}{2}\sum(x_i/\sigma_i)^2\big)$. If $x$ were true, the measured tips would lie around $\hat y(x)$ with noise $s$: a probability $\propto\exp\big(-\frac{1}{2}\sum|y_n - \hat y_n(x)|^2/s^2\big)$. By Bayes' rule, what we should believe afterwards is the product of both. It is largest where

```math
\min_x\ \sum_i\Big(\frac{x_i}{\sigma_i}\Big)^2 + \sum_n\frac{|y_n - \hat y_n(x)|^2}{s^2} \qquad (26)
```

This is called the *maximum a posteriori* estimate. With $H = \partial\hat y/\partial x$, one Gauss-Newton step (chapter 22) is

```math
\Delta x = C\left(\frac{H^T(y - \hat y)}{s^2} - \Sigma^{-1}x\right), \qquad C = \Big(\Sigma^{-1} + \frac{H^TH}{s^2}\Big)^{-1}, \qquad \Sigma = \text{diag}(\sigma_i^2) \qquad (27)
```

and $C$ is the variance of what is left unknown.

**By hand, with one parameter:** $\sigma = 1$, one measurement $y = 2$ of $x$ itself, with $s = 0.5$. Then $C = 1/(1 + 4) = 0.2$ and $x = 0.2\cdot8 = 1.6$, give or take 0.45. The estimate lies between what was believed (0) and what was measured (2), closer to the better known one.

**With two parameters of which only the sum can be seen:** $\hat y = 2x_1 + 2x_2$, again $y = 2$ and $s = 0.5$. Then $x_1 = x_2 = 0.48$, each give or take 0.72. But their *sum* is known to ±0.25, and their *difference* only to ±1.41, exactly as before the measurement. $C$ knows all of this.

### What can be seen, and what not

![Left: turn and shift of the start. Right: the two stiffnesses. The ellipses show what is still possible after 1, 4 and 13 samples along the example path.](figures/fit.svg)

One picture of the tip gives three numbers, for eight unknowns. A start that is turned by 1° and one that is shifted by 1.3 mm move the tip nearly alike, so at first only a combination is known: a long, thin ellipse. As the beam takes other shapes, the ellipse shrinks. A straight beam says nothing about its stiffness at all.

The estimate does not have to be true in every number. It must be right in the combinations that move the tip, and in $\rho$. That is why the fitted stiffness in step 20 can say −8 % where −22 % is true, and the controller still does well.

**The external magnet is left out on purpose.** A weaker magnet looks like stiffer tubes, so the data could never tell them apart. Leaving one of the two out changes no prediction much, and keeps the estimate calm.

### The slopes in the parameters

$H$ needs no new solve either. For a stiffness, only the elastic part of the balance changes: $\partial g/\partial\ln EI = h\,K u$, and then Eq. 12.

For the start of the beam there is a trick. Move *everything*, beam and magnet, by $dp$: the tip moves by $dp$ too. Then move the magnet back by $dp$: the tip moves by $-J_rdp$. Only the start has been moved in the end. Turning works in the same way:

```math
\frac{\partial y}{\partial\,\text{shift}} = I - J_r, \qquad \frac{\partial y}{\partial\,\text{turn}} = -[y - p_0]_\times + J_r[r - p_0]_\times + J_m[m]_\times \qquad (28)
```

(In a vessel this is not exact, because the walls would have to move too.)

### Errors that are not on the list

Friction, or a wall that the model does not have, also moves the tip. The fit must not explain them by softer tubes. So the noise $s$ is not fixed: it is what the fit could not explain in the last round, at least 0.1 mm. If something unknown is at work, the errors stay large, the measurements count less, and $x$ stays near zero. The offset takes care of the rest.

> **Check yourself**
> 1. In the example with one parameter, what do you get with $s = 2$?
> 2. Derive the first formula of Eq. 28 in your own words.
> 3. The camera is replaced by one that also sees the direction of the tip. What would change in the figure?

## 34. How sure is the controller?

> **In one sentence:** the limit on $\rho$ must hold not only for the beam it believes in, but also for one that is worse by one standard deviation.

$1 - \rho$ is the part of the stiffness that the magnets take. For tubes that are softer by a factor $s$, the same magnets take $s$ times as large a part. So

```math
\rho_{\text{worse}} = 1 - s\,\big(1 - \rho + p(d - \delta) - p(d)\big) \ge 0.5 \qquad (31)
```

$s = e^{\sqrt{C_{11}}}$ comes from the variance of the inner stiffness. At the start $\sqrt{C_{11}} = 0.25$ and $s = 1.28$, so the model has to keep $\rho \ge 0.61$. As the fit gets surer, the limit relaxes to 0.5 by itself.

The other part is for the push between the two tip magnets, which changes quickly with their distance $d$. $p(d)$ is what it takes from $\rho$ (0.01 at 2 mm, 0.2 at 1.2 mm, 0.6 at 0.9 mm), and $\delta$ is how much closer the tips may be than the model thinks: 2.8 mm at the start.

This is the simplest form of *robust* control: be careful in proportion to what you do not know.

### What each level brings

60 cases, each with a beam that differs from the model in all the ways of chapter 30:

| What is learnt | Lost of 60: 50 mm, with weight / balanced; 30 mm, with weight / balanced | Tip error with the 50 mm magnet (mm): no vessel / unknown vessel / known vessel | Error of the predicted tip stiffness in poses never visited: 50 mm / 30 mm |
|---|---|---|---|
| Nothing | 29 / 29; 32 / 31 | 1.08 / 4.69 / 4.00 | |
| Offset | 2 / 0; 12 / 4 | 0.09 / 0.19 / 0.21 | 9 % / 13 % |
| Offset and Jacobian | 1 / 0; 13 / 2 | 0.10 / 0.17 / 0.24 | |
| Parameters and offset | **0 / 0; 0 / 0** | 0.09 / 0.19 / 0.13 | 2 % / 3 % |
| All three | 0 / 0; 0 / 0 | 0.09 / 0.18 / 0.21 | |

(Tip error: rms along the path, median of 20 cases. Last column: median, without a vessel.)

With an offset the tip is on its path, because the camera says where it is. But the controller does not know where the *real* beam snaps. With the large magnet that hardly matters: the distances to a snap are large, and 2 of 120 tips are lost. With the small one and weight it costs 12 of 60, and fitting the beam saves them all (p = 0.0005). Over the four settings it is 18 of 240 with the offset alone, and none with the fitted beam.

There is a limit to it. If the beam lies on a wall that the model does not know, the fit makes the predicted *tip* better (4.8 to 3.5 mm in poses never visited), but not the predicted stiffness (11 and 10 % off). A wall is not one of the eight parameters. This is one more reason to put the vessel from the image into the model.

> **Check yourself**
> 1. The estimator is very sure, but wrong, because the model lacks something. What protects the beam then?
> 2. Why does learning nothing lead to many lost tips, but no snap?

# Part VIII: The evidence

## 35. What the studies show, and how to read them

> **In one sentence:** the same starts for all controllers, a rule for "lost" that was fixed before, and tests that only look at the pairs in which two controllers differ.

**The comparison.** 20 paths, four designed and 16 random. Five start poses on each: the firmest one, and four drawn at random. That makes 100 starts, and five controllers from each. The beam is the one in the model. "Lost" means that the beam snapped, or the tip was more than 1 mm off its path after the first 1.6 s.

**Four settings.** The whole comparison was done four times: with the strong external magnet of 50 mm or the present one of 30 mm, and with tip magnets that have their weight or are balanced. With weight, the first is the recommended rig, and the second is what stands in the lab now. The balanced ones are no real rig (their tip magnets would have to float), but they show what the weight changes, and they are the settings in which a choice matters most.

**Pairs.** All controllers start from the same 100 states. So compare them start by start, not just the totals. If both succeed or both fail, that says nothing about which is better. Only the starts count in which exactly one fails.

**How likely is chance?** Take the linear MPC with stability, with the small magnet and balanced tips. It lost 11 tips, and the multi-solution MPC none. So 11 pairs differ, and all in the same direction. If both were equally good, each such pair would be the toss of a coin, and the chance that all 11 fall on the same side is $2\cdot(1/2)^{11} = 0.001$. This is the *sign test*. With the small magnet and weight it is 5 to 0, so $p = 0.06$: probably real, but not certain. With the large magnet and weight it is 0 to 0, and there is nothing to test.

**But the starts are not independent.** 100 starts lie on 20 paths, and what goes wrong once on a path will often go wrong there again. So the tosses of the coin are fewer than they look, and the p-values above are too good. The cure is to count paths instead of starts. The one-solution MPC lost the tip in 12 of all 400 runs, but on only 5 of the 20 paths. By start, that is $2\cdot(1/2)^{12} = 0.0005$; by path, $2\cdot(1/2)^5 = 0.06$. If one also counts the runs that end more than 10 % softer than with ours, it is 21 runs on 10 paths, $p = 0.002$, and none the other way round. For the linear MPC with stability it is 64 runs on 19 paths, $p = 0.000004$. The paper gives the numbers by path.

**Tested on what it learnt from?** The controller got its wait and its regrasp because some of these 400 starts had no good plan without them. So it is no surprise that it now passes them all. A pupil who has seen the questions before the exam proves little. When the controller was finished, it therefore had to start from 400 new places that it had never seen. From these, the linear MPC with stability lost 24 tips, the MPC with one solution 11, and ours none. All but one of our 400 runs ended firm, and that one at 89 %. By path: the MPC with one solution lost the tip or held it over 10 % softer than ours on 11 of the 20, and never the other way round ($p = 0.001$). This is the most honest number of the whole study. (Two remarks. The new starts lie on the same 20 paths, so new *paths* would be harder still. And the first guess of the regrasp was improved once more while the new starts were being computed, though only by looking at the old ones.)

**Zero is not never.** If the true loss rate were 3 %, one would still see no loss in 100 runs with a chance of 5 % ($0.97^{100}$). So "0 of 100" means: probably below 3 %. For 0 of 60 it is 5 %. (*Rule of three:* $3/n$.)

**Is the competitor weak because it was tuned badly?** One must ask this of every comparison, and here it is a serious question: in the light scene, the linear MPC with stability does find its way if stability counts half as much, or if it looks 30 steps ahead instead of 15. So the project ran it from all 100 starts with four other weights:

| Stability counts … times as much | 0.1 | 0.3 | 1 | 3 | 10 | The best of the five for each run, chosen afterwards |
|---|---|---|---|---|---|---|
| 50 mm: lost / firm of 100 | 0 / 40 | 0 / 78 | 0 / 98 | 0 / 100 | 0 / 100 | 0 / 100 |
| 30 mm | 8 / 49 | 6 / 83 | 5 / 91 | 3 / 94 | 2 / 90 | 2 / 96 |
| 30 mm, balanced | 13 / 27 | 11 / 54 | 11 / 69 | 13 / 72 | 12 / 74 | 8 / 75 |
| 50 mm, balanced | 6 / 21 | 6 / 46 | 6 / 78 | 6 / 85 | 7 / 85 | 3 / 88 |

With the large magnet and weight, the linear MPC with a well chosen weight is as good as the multi-solution MPC. That is worth knowing: it needs a fraction of the computing. In the other settings no weight saves all tips. Even somebody who sees all results first and then picks the best weight for every single run would lose 3 tips with the large magnet and balanced tips, and with the small magnet 2 with weight and 8 without. The multi-solution MPC loses none, with the same weight everywhere. So the ranking does not hang on the tuning.

**Other checks** that make the result believable. Every closed loop was computed with a model that a second program confirms to 14 digits. For each of the 400 starts, SQP was also started from 20 random motions, which takes two to four times as long. From 63 of them, none of the 20 led to a plan at all. But from 6, all with the large magnet and balanced tips, the best guess was *cheaper* than our plan, by 4 to 18 %. In the two clearest of these, the magnet turns from pushing to pulling while the tip is already on its way, with the catheter nearly switched off. Our regrasp always lets the tip wait for that. So here is something left to improve. From all other starts, no guess was cheaper by more than about 2 %. And stability may count four times as much or a quarter in the cost: 762 of 800 plans then end as they did before.

> **Check yourself**
> 1. Controller A fails in 9 starts in which B succeeds, and B in 1 in which A succeeds. How likely is that by chance?
> 2. Why is the median reported for the tip stiffness, and not the mean?

## 36. What changed, and what is not shown yet

> **In one sentence:** a force that was left out was as large as those that were in, and adding it changed the answer.

### The weight

The first round of all studies was done without the weight of the tip magnets. It looked negligible: two rings of 30 and 35 mg. Then this guide was written, and the table of chapter 6 put the forces next to each other: 0.25 mN of weight, and 0.1 to 0.5 mN from the external magnet of 30 mm. So the weight went into the model, the segments got their bend in the middle, and everything was computed again. This is what changed:

| | 30 mm magnet, balanced | 30 mm, with weight | 50 mm, balanced | 50 mm, with weight |
|---|---|---|---|---|
| Too weak to hold the beam | from 28 % of the places | from 79 % | from 8 % | from 18 % |
| Starts that push | 38 of 100 | none | 33 | 10 |
| The two simple controllers lose | 28 and 30 of 100 tips | 77 | 24 and 28 | 9 and 10 |
| An MPC with one solution loses | 5 | 3 | 4 | none |
| What saves these tips | the map, a wait, a regrasp | a wait | a regrasp | |

So the first result (a controller has to choose between pushing and pulling) was right for its model, and not for the rig. What stayed is that stability has to be in the problem, that an MPC must look at the whole path, and that some starts need a wait. What was new is the question that the paper now asks: *how many solutions are there, and when does it pay to choose?*

The four settings also answer a question that one of them alone leaves open: is it the weight that decides, or the strength of the magnet? It takes both. A strong magnet can carry the tips, and then it is too strong to push them. A weak one can push, but not if it has to carry them. Only a balanced catheter leaves many poses that push.

It is also a good lesson. The model agreed with a second program to 14 digits, all slopes were right to eight, and still it left out a force of the same size as those it contained. *Checks of the mathematics say nothing about what was never written down.* An estimate on the back of an envelope does.

### What is still left out

| Left out or simplified | How large it is | What it could change |
|---|---|---|
| Weight of the tubes | In blood they float a little (silicone has 1030 kg/m³, blood 1060), and lift the tip by about 5 % of what the rings lower it. In air 14 and 48 µN for every mm | Little in the body. On a bench in air it is the largest force of all, so test in water |
| Tubes do not stretch | 0.6 mm at the tip for 10 cm of tube, 2 mm for a whole metre | Learning halves it |
| Blood flow | Roughly 3 mN on 28 mm of tube at 0.3 m/s straight across; far less along the vessel (own estimate) | A lot, wherever the tube lies across the flow |
| Inertia and drag | Tip mass times acceleration is far below 0.001 mN; drag about 0.01 mN at 3 mm/s (own estimate) | Little. But 0.01 mN can move a tip that is held at 3 mN/m by a millimetre or more |
| Delay of the robot arm | | Tracking on the rig |
| Camera | The MPC needs the tip in 3D, one camera sees a plane | A second camera is needed |
| Vessels | Made up, wide, with sharp edges at the bends | Peaks of the push on the wall mean little |
| All five controllers in vessels | Only ours was tested there | |
| Experiments | None yet with two catheters | Everything |

> **Check yourself**
> 1. The tip is held at 3 mN/m. How far would a weight of 0.25 mN push it down? And at 80 mN/m?
> 2. Name one experiment that could refute the main claim.

# Part IX: Practice

## 37. Exercises

### With pen and paper

**A1. Field.** At which distance in front of its pole does the external magnet (113 A m²) give 5 mT? How large is the force on the inner tip magnet there, if that points at the pole? Compare it with the weight of that magnet. What happens to field and force at twice the distance?

**A2. Two tubes.** The free part of the inner catheter is 28 mm long. How stiff is its tip if the outer catheter is a rigid clamp? And with 56 mm?

**A3. Buckling.** A tube that is clamped at one end folds if it is pushed along its axis with more than $\pi^2EI/4L^2$. How much is that for free lengths of 28, 10, 6 and 2 mm? Compare with the push between the tip magnets: 1.1 mN at 10 mm, 6.5 mN at 6 mm, 70 mN at 2 mm. Does it fold the tube?

**A4. Newton's method.** Find the lowest point of $E(x) = x^4/4 - x$, with two steps from $x = 1.5$.

**A5. The implicit function theorem.** For $E(x) = \frac{1}{2}x^2 + \frac{1}{4}x^4 - \theta x$, the shape at $\theta = 2$ is $x = 1$. Predict it at $\theta = 2.4$ without solving again. Then check.

**A6. The fold.** The beam of chapter 12 moves by 1.8 mm per degree at $\rho = 0.19$. Estimate its speed at $\rho = 0.1$. How far is the snap at $\rho = 0.19$, if $\rho$ falls there by 0.09 per degree (Eq. 33)?

**A7. A QP with two limits.** Which point with $x \le 1$ and $x + y \le 2$ is closest to $(3, 2)$? Find both multipliers, and check their signs.

**A8. Bellman.** In the figure of chapter 27, the pose in the middle costs 10 instead of 6 per step. What is the best way from the soft pose now, and what does it cost? Up to which cost of the middle pose is it worth going through?

**A9. A fit.** A parameter is believed to be $0 \pm 1$. A measurement says $2 \pm 2$. What is the best estimate, and how sure is it?

**A10. Statistics.** Method A fails where B succeeds in 9 cases, the other way round in 1. How likely is a result at least this uneven if both are equally good?

**A11. A new load.** A thin thread pulls the outer tip towards a fixed point $x_0$ with the force $c\,(x_0 - x)$. Fill in the row of the table in chapter 6. Which terms of the Hessian does it add?

**A12. Counting.** One more tip magnet is added in the middle of the inner catheter. Which parts of the model change, and which do not?

**A13. Two ways.** In a problem with a dipole in the plane, $d = (d_1, d_2)$ with $d_1^2 + d_2^2 = 1$, the tip stays where it should if $3d_1 + 4d_2 = 2.5$. Find $m_0$, the share of the magnet that holds the beam, and both directions of the dipole. By which factor may the field get weaker until the gate is reached?

**A14. Weight.** Hang the two rings (0.25 and 0.30 mN) on the straight beam of chapter 2 without any external magnet. Estimate how far the tip sags. (The weight of the outer ring acts 60 mm from the start, that of the inner one 77 mm. Bend only the thick part, $EI = 14.1$ N mm².)

**A15. Switched off.** The inner tube is 80 mm long, and its tip magnet has no length ($e = 0$). For which free length $L_e$ does a uniform field not move the tip? Use the formula of chapter 27 with $(EI_i + EI_o)/EI_i = 14.2$. What would change if both tip magnets were equally strong? And if the outer one were the weaker one?

### With the 22 steps

Run these in the folder `from_scratch`. Put `COMPILED=1` in front of `python3` for those that run a controller.

**B1. Free motion.** Make the hold firmer without moving the tip:

```python
import numpy as np
from step11_limits import STEP
from step14_state import look, slopes
from step15_linear import example

path, z, u = example()
s = slopes(look(z, u))
fixed = np.vstack([s.tip_slope, s.margin_slopes[1]]) * STEP  # the tip, and the distance to the head
free = np.linalg.svd(fixed)[2][4:].T                         # the four directions that change neither
way = free @ (free.T @ (s.log_k_slope * STEP))
new = look(z + 0.1 * way / np.abs(way).max() * STEP, u)
print(1e3 * np.linalg.norm(new.tip - s.tip), "mm;", 1e3 * np.exp(s.log_k), "->", 1e3 * np.exp(new.log_k), "mN/m")
```

Repeat it 20 times, each time from the new state. Then replace the factor 0.1 by 1. What changes, and why?

**B2. A closer magnet.** Take `example_theta()` of step 6, and move the magnet from 140 to 130, 120 and 110 mm beside the start line. How do $k$ and $\rho$ change? Is firmer always safer?

**B3. A wrong Hessian.** In step 6, leave out the terms with $Q$. Does Newton's method still find the shape? How many iterations does it take? What about $\rho$?

**B4. Both magnets the same way round.** Set `sign=+1.0` for the outer magnet in step 1. What happens to the deflection and to $\rho$ in `example_theta()`?

**B5. A longer horizon.** Give the linear MPC of step 15 a horizon of 5 and 30 steps. Does it avoid the snap?

**B6. One step is enough.** Give `LinearController` a horizon of 1 *and* `stable=True`. What has to be true for the inverse Jacobian to avoid the snap?

**B7. The exchange rate.** Set `W_STABLE` in step 15 to 0.0002 and to 0.02, in both scenes. Where does the linear MPC with stability end? Then set it back, and give it a horizon of 30 in the light scene. What do you conclude, and what may you *not* conclude?

**B8. In one variable.** In `one_variable.py`, let the path only rise to 1.0 instead of 1.3. Explain what happens with the help of the middle picture of the warm-up. Then find a value of `B_MIN` with which the path works again.

**B9. Where is it switched off?** Call `moved_by_turning` of step 22 with `LIGHT=1`, for distances from 3 to 24 mm. Then do it again with an outer tip magnet that is twice as strong (`sign=-2.0` in step 1). What does the formula of chapter 27 predict for both?

## 38. Solutions

**A1.** $2\kappa m/r^3 = 5$ mT gives $r = 165$ mm. The force is $6\kappa mM/r^4 = 0.42$ mN, less than twice the weight of the ring. At twice the distance, the field is 8 times weaker and the force 16 times: a tenth of the weight.

**A2.** $3EI/L^3 = 136$ mN/m, and 17 mN/m: eight times less. The clamp is not rigid in reality. With an outer catheter of 50 mm the first number becomes 55 (do it as in chapter 2, with $x$ from 0 to 28 mm and from 28 to 78 mm).

**A3.** 3.1, 24, 68 and 612 mN. The push stays below that by a factor of about 9 or more, so it does not fold the tube. Both grow when the tips come together. But this only holds for a push along the axis. If the inner magnet stands a little to the side, the push has a sideways part, and it becomes dangerous below 1.4 mm, where the magnets turn from pushing to pulling.

**A4.** $E' = x^3 - 1$ and $E'' = 3x^2$. First step: $1.5 - 2.375/6.75 = 1.148$. Second: 1.018. The solution is 1. The error goes from 0.5 to 0.15, 0.018 and 0.0003.

**A5.** $dx/d\theta = 1/(1 + 3x^2) = 0.25$, so $x \approx 1.10$. The true value is 1.093.

**A6.** Speed and $\rho$ are inversely proportional near a fold: $1.8\cdot0.19/0.1 = 3.4$ mm per degree. The model says about 3.8. The rule is exact only at the fold itself. The snap is $0.19/(2\cdot0.09) = 1.1°$ away. In the model it is 1.0°.

**A7.** Without limits the answer would be $(3, 2)$. With $x \le 1$ alone it is $(1, 2)$, which breaks the other one. So both are active: $x = 1$, $y = 1$. From $2(y - 2) + \lambda_2 = 0$ comes $\lambda_2 = 2$, and from $2(x - 3) + \lambda_1 + \lambda_2 = 0$ comes $\lambda_1 = 2$. Both are positive, so this is the solution.

**A8.** Still through the middle at once: $10 + 1 + 1 + 1 + 1 + 2 = 16$, against $5\cdot4 + 8 = 28$ for staying. It is worth it up to a cost of 22, where both cost 28.

**A9.** $C = 1/(1 + 1/4) = 0.8$, and $x = 0.8\cdot2/4 = 0.4$, give or take 0.89. A poor measurement changes little.

**A10.** $2\cdot(1 + 10)/2^{10} = 0.021$.

**A11.** $F = c(x_0 - x)$, $\tau = 0$, $T = -cI$, $Q = V = 0$. With the energy $\frac{1}{2}c|x - x_0|^2$. The Hessian gets $+c\,C^TC$, which stiffens in every direction, and the terms with the levers of $F$.

**A12.** One more load with `node` in the exposed part, and two more pushes, with each of the other magnets. If the node does not exist, the segments have to be cut anew. Balance, Hessian, Jacobian, stiffness, the QP, SQP, the map and the learning stay as they are.

**A13.** With $A = (3, 4)$ and $b = 2.5$: $m_0 = A^Tb/(AA^T) = (0.3, 0.4)$, so the share is 0.5. $n = (0.8, -0.6)$ and $\sqrt{1 - 0.25} = 0.866$, so $d = (0.99, -0.12)$ or $(-0.39, 0.92)$. The field may fall to half: then the whole dipole is needed.

**A14.** A force $f$ at the distance $a$ from the start bends a beam so that a point at $L \ge a$ sinks by $f a^2(3L - a)/6EI$. For the outer ring: $0.30\cdot10^{-3}\cdot60^2\cdot(3\cdot78 - 60)/(6\cdot14.1) = 2.2$ mm. For the inner one, $0.25\cdot10^{-3}\cdot77^2\cdot(3\cdot78 - 77)/(6\cdot14.1) = 2.8$ mm. Together 5.0 mm. The model says 5.5, because the last 16 mm are thinner.

**A15.** Without the common factor, $L_e^2/2 = 0.17\,(80 - L_e)(80 + L_e)/(2\cdot14.2)$, because $L_o/2 + L_e = (80 + L_e)/2$. So $L_e^2 = 0.012\,(6400 - L_e^2)$ and $L_e = 8.7$ mm. With equal magnets nothing is left of the two torques in the overlap. Only the free part bends, and only $L_e = 0$ is switched off. With a weaker outer magnet, both parts bend the same way, and there is no such place. So it needs an outer magnet that is a little stronger than the inner one, as ours is.

**B1.** After one small step, the tip has moved by 0.04 mm, and $k$ has gone from 47 to 50 mN/m. After 20 it is 0.37 mm and 81 mN/m, and the pose has changed from pushing to pulling. With the factor 1, the first step alone moves the tip by 1.8 mm. The slopes belong to one state, and a full step goes too far from it. A controller therefore needs small steps, or curvature, or feedback.

**B2.** The tip is drawn towards the magnet by 13, 48, 55 and 57 mm. $k$ rises from 24 to 54, 190 and 328 mN/m, but $\rho$ *falls* from 0.51 to 0.34, 0.25 and 0.15. The tip nearly sits at the magnet and is held firmly, while the tube behind it is close to a snap. $k$ alone would be a bad guide.

**B3.** It finds the same shape, but in 15 instead of 5 iterations. The *gradient* decides where the solution is, the Hessian only how quickly it is found. But $\rho$ comes out as 0.65 instead of 0.51, and the Jacobian is wrong. That is why a wrong Hessian is dangerous: the shape does not show it.

**B4.** The tip hardly moves (12.7 instead of 13.4 mm sideways), but $\rho$ rises from 0.51 to 0.89. In this pose it is the outer magnet, standing against the field, that takes most of the stiffness. Now it stands along the field. (At the start of the S-bend the same change lifts the tip by 22 mm.) Always compute; intuition about signs fails quickly with two magnets.

**B5.** No. With 5, 15 and 30 steps the tip snaps 70, 16 and 7 times. The longer horizon repeats the same slopes more often.

**B6.** Then it avoids the snap, and ends at 72 mN/m. Not the horizon matters, but that stability is in the problem. (In the light scene it runs into the same dead end as with 15 steps.)

**B7.** On the S-bend every weight does the job: 73, 82 and 83 mN/m. In the light scene, a tenth of the weight ends at 71 mN/m, the usual one and ten times as much lose the tip by 24 mm. With 30 steps ahead, the usual weight works as well (74 mN/m). You may conclude that this controller *can* do it. You may not conclude that a smaller weight or a longer horizon is better: which setting works is only known afterwards, and for this path (chapter 35). One example proves that something is possible, not that it is usual.

**B8.** The needle flips at step 114. To get from the right half of the picture to the left while the needle stays at $\varphi$, the way leads over the lowest point of its grey line, at $\delta = 90°$ and $b = \varphi$. That is only allowed if $\varphi \ge$ `B_MIN` = 1.1. So the path has to rise above 1.1 for a while. With `B_MIN = 0.9` the passage is open again, and the end is firm ($\rho = 2.0$).

**B9.** The tip moves least at 5 mm, by 0.6 mm, and with the stronger magnet at 18 mm, by 2.5 mm. In the formula, 0.17 becomes $2\cdot1.17 - 1 = 1.34$, and it says 7.2 and 22 mm. So it is a few millimetres off both times, because the field of a real magnet is not uniform, but it explains why the place exists and which way it moves.

## 39. Answers to "Check yourself"

**The project in one variable.** (1) $b > 1$. Below that, the spring is stronger than any field. (2) $1 = \sqrt{b^2 - 0.25}$, so $b = 1.12$. (3) $d\rho = \cos\delta\,db - b\sin\delta\,d\delta$, and $d\delta = d\theta$ because $\varphi$ stays. This gives $b\cos^2\delta + b\sin^2\delta = b$. (4) The gate is at $b = \varphi$, so only while the needle stands at 1.1 or more.

**1. Rotations.** (1) $[w]_\times^3 b = w\times(w\times(w\times b))$. With $a\times(a\times c) = a(a\cdot c) - |a|^2c$ and $c = w\times b$, which is at a right angle to $w$, only $-|w|^2\,w\times b$ is left. (2) $[w]_\times w = 0$. If a turn grows about its own axis, turns do add up. (3) For tiny angles, $\sin t/t$ and its relatives become $0/0$. The first terms of the series are exact enough there.

**2. A tube that bends.** (1) It is eight times softer. (2) $2.4\cdot\frac{\pi}{64}(3.0^4 - 2.5^4) = 4.9$ N mm² instead of 13.1. (3) $u = 0$, and a bending strain of 10 rad/m.

**3. Points and segments.** (1) Sideways, at a right angle to the segment, and only if the beam beyond is bent. With a straight beam beyond, it does not move at all. (2) They do not move the end of segment $j$, about which everything turns. They only appear in $x$ itself.

**5. Field.** (1) 8 times, and 16 times. (2) The trace of $I$ is 3, that of $mn^T$ is $m\cdot n$, that of $nn^T$ is 1: $3 + 1 + 1 - 5 = 0$ times $(m\cdot n)$.

**6. Force and torque.** (1) It turns until it points along the field, but nothing pulls it away. (2) See A11. (3) Turns do not add up, so "second derivative in two turns" depends on the order. The difference is $[\tau]_\times$, which is zero when the torque is.

**7. Attracted, turned, repelled.** (1) To the side, because the stiffness there is negative, while along the axis it is positive. (2) The two magnets point in opposite directions, and the field at both is similar. (3) $|M||B| = EI/\ell$ needs 7.6 mT, which is at 144 mm. So this magnet can really do it from outside the head. The small one would have to come to 86 mm.

**8. Two magnets.** (1) Its push would be too strong, and it would point the wrong way. (2) The outer magnet is pushed back just as hard, along the same line. All moments before both cancel.

**9. Balance.** (1) Zero, and it is straight. (2) For the same reason as above.

**10. Hessian.** (1) Only the blocks $h_jK_j$ on the diagonal. (2) The ones with $[F]_\times$ and $[v]_\times$: the lever of the force grows when the beam bends. If the push reaches $\pi^2EI/4L^2$, the beam buckles, and $\rho = 0$.

**11. Finding the shape.** (1) See A4. (2) A real beam cannot jump over a ridge. It stays in the hollow where it is, even if a deeper one exists elsewhere. And close to a magnet, the deepest one is not even physical.

**12. Snaps.** (1) $\rho$ by 0.71, the speed by 1.41, the barrier by 0.35. (2) Yes. A long tube without any magnets has $\rho = 1$ and a very soft tip.

**13. Firmness.** (1) 10 mm. (2) What counts is the ratio. A gain from 3 to 6 is as useful as one from 30 to 60, or more so. With $k$ itself, the cost would mostly reward making a firm hold firmer. (3) A long tube without magnets. (4) $0.4/(2\cdot0.05) = 4$ mm until it snaps, so in practice much less.

**14. Slopes.** (1) $P_\theta$: at fixed strains, the magnet does not move the tip. (2) $H$ has the eigenvalue 0 there and no inverse. The tip moves infinitely fast. (3) By symmetry, those of the tip out of the plane with respect to motions in the plane, and those in the plane with respect to motions out of it.

**15. Freedom.** (1) Five: three for the place, two for the direction. (2) If the tip cannot move in some direction, whatever the inputs do, for example into a rigid wall.

**16. Walls.** (1) Friction depends on the direction of motion and on the past. It has no energy, so no shape can be found by going downhill. (2) By 1/60 mm.

**18. Is it right?** (1) A term counted twice, or a missing factor $\frac{1}{2}$, often from a symmetric matrix of which both halves were added. (2) Four more: 0.25, 0.125, 0.06, 0.03 mm. With the second-order rule two: 0.125, 0.03 mm.

**19. Cost.** (1) $4\cdot10^6\cdot(10^{-3})^2 = 4$ must equal the weight times $(\ln0.003)^2 - (\ln0.083)^2 = 27.6$, so 0.145, which is 73 times more. (2) A cost can be bought off by another one. A snap must not be.

**20. QPs.** (1) The distance squared from $(1, 2.5)$ to the line $x + 2y = c$ is $(6-c)^2/5$. Its slope at $c = 2$ is $-1.6$. (2) $t^2$ has no slope at $t = 0$. A limit would then always be broken a little, however high the price.

**21. Interior point.** (1) $y = 2 - x$ and $s = 1 - x$, so $x^2 - 3x + 2 - \mu = 0$ and $x = (3 - \sqrt{1 + 4\mu})/2 = 0.908$. (2) Once at zero, the products can never become $\mu$ again, and the matrix has an infinite entry.

**22. SQP.** (1) $2r'^2 = 15.7$ and $2rr'' = -0.16$. Near the solution the first part is nearly everything. (2) $\begin{bmatrix}3.7&1\\1&2\end{bmatrix}$. (3) It contains the curvature of the tracking term with 1 % of its weight. With the full weight, the curvature is up to 100 times larger.

**23. The loop.** (1) It leaves a bad shape for free, so no snap is ever seen. (2) Which of several shapes the beam has, and everything about its stiffness.

**24. Inverse Jacobian.** (1) The slope of the cost: $wJ^T(Jv - e) + v = 0$, so $v = (J^TJ + I/w)^{-1}J^Te$, and the rule in brackets turns it round. (2) None. Any motion along them would make $v$ longer.

**25. Linear MPC.** (1) Late reactions to corners and speed limits. Not the ones that come from wrong slopes. (2) The square has its lowest point where the *predicted* $\ln k$ is zero, that is at 1 N/m, and the motion costs something too.

**27. The map.** (1) Top row, from left to right: 12, 11, 10, 9, 12, 8. Middle row: 7, 6, 5, 4, 3, 12. Bottom row: 7, 6, 5, 4, 3, 2. (2) It contains the best way from *every* pose, so one can go on from wherever the robot is. (3) If a very close magnet brings the tube near a snap (B2), or if the arm cannot reach that place. (4) A magnet that repels works against the tube, and it takes more of its stiffness the stronger it is. The strong one takes more than there is, so the balance is not stable. (5) There is no second moment that could cancel the first. Every torque on its tip moves it, unless the tube has no length.

**28. Several solutions.** (1) One can, but it takes minutes, and one never knows whether the next guess would have been better. The map shows all kinds of solutions at once. (2) So that the new controller is never worse than the usual one, by its own plan. (3) No. Without it, nobody knows whether there is something better. This is like a second opinion that agrees with the first. (4) While the catheter is switched off, only the tubes carry the tip. With weight it would sag by 7 mm, so the magnet has to go on carrying it, and the detour becomes long.

**29. The five.** (1) The number of lost tips with the present magnet: 77 without stability in the problem, 0 with it, a map and a wait. (2) The tip stays closer to its path, and one knows before the start that the plan works, and that there is no better one of another kind.

**31. Offset.** (1) $J_r/J_m \approx 2$ for the bending by magnets, so the error hardly shrinks, or not at all. (2) The tip is where it should be. Only pushing it, or coming close to the snap, would show the difference.

**32. Learnt Jacobian.** (1) Only the one of that joint, and only as long as the beam has not changed much.

**33. Fit.** (1) See A9. (2) Seen from the beam, it makes no difference whether it moves one way or the magnet the other way. (3) The ellipse on the left would become short and round: a turned start changes the direction of the tip, a shifted one does not.

**34. Margin.** (1) The limit $\rho \ge 0.5$ itself, which leaves room even with $s = 1$, and the offset. Not much else: that is an honest weakness. (2) The controller carries out its plan with the first margin, far from any snap in the model, and does not chase the tip. So it is off, but calm. (This is the likely reason. It was not tested on its own.)

**35. Evidence.** (1) See A10. (2) The firmest possible hold differs from path to path, and a few very firm ends would dominate a mean.

**36. Limits.** (1) By 83 mm, which only says that such a pose cannot exist with this weight. At 80 mN/m by 3 mm. (2) Hold the tip at one point from two places of the magnet, one that the model calls firm and one that it calls soft, and push it. If both are equally firm, the project has no subject.

## 40. Questions you may be asked

**What is new here, in one sentence?**
A formula that says how many ways there are to hold the tip of a magnetic catheter from a given place of the magnet, and a controller that uses it to compare all of them over a whole path. We found no earlier one that does.

**But stabilising by redundancy is known.**
Yes. Edelmann, Petruska and Nelson (2017) raise the stability step by step with spare degrees of freedom. Our "linear MPC with stability" is our version of that idea. With the strong magnet and weight it is nearly as good as ours, and the paper says so. In the other settings it sometimes walks into a dead end.

**Several equilibria are known as well.**
Yes. Lin et al. (2024) and Peyron et al. (2018, 2022) compute them and predict the snaps. They avoid snaps, but do not choose between solutions. And theirs are several *shapes* for one pose of the magnet. Ours are several *poses of the magnet* for one place of the tip.

**Is the closed form exact?**
No. It treats the beam as linear near the shape in which a small push holds the tip. Its two answers are starts for Newton's method, and lead to 99 % of all poses that many random starts find. That there are at most two families, and that they meet where the whole dipole is needed, is what it explains. (A test with 48 starts at each of 11,920 places found more than two only twice.)

**What is new about the Jacobian?**
Not its principle. New, as far as we found, are the two catheters that slide in each other with tip magnets that act on each other, the slopes of the tip *stiffness* and of the margin to the snap, and the contact with a wall in the same form.

**Is the result globally optimal?**
No. The map has gaps, and gives one route per kind of end. From 394 of the 400 starts, SQP from 20 random motions found nothing that is cheaper by more than about 2 %. From the other 6 it did, by 4 to 18 %. And by the model it is never worse than the plan of the usual nonlinear MPC.

**You changed the controller after you had seen where it failed. Is the comparison still fair?**
That is why there is a second one. The wait and the regrasp were added because some of the first 400 starts had no good plan without them. After that, the controllers had to start from 400 new places. From there ours lost none, the MPC with one solution 11, and the linear MPC with stability 24. So the result does not come from tuning on the old starts. The paths were the same 20, though.

**What is a regrasp?**
A plan for which the robot lets go of the tip while it waits. With the two tip magnets 5.5 mm apart, their opposite moments cancel, and the magnet can swing round from pushing to pulling right at the head without moving the tip. For balanced tip magnets it is often the best plan, and sometimes the only one. With weight, the magnet has to carry the tip all the time, and it never was the best.

**Is the switched-off catheter new?**
The effect is not. Xu, Li and Zuo (2026) draw two opposite magnets together to park one catheter while they steer another one in the same field. That the robot uses it to get from a push to a pull is what we have not found elsewhere. We only searched for a short time.

**Why not learn a policy, or sample trajectories?**
Both would need a model as well, and could use this one. Here the good solutions can be listed, because holding the tip leaves only few free numbers. That is cheaper than sampling, and one can see why a solution was chosen. A comparison with a sampling planner has not been made.

**Why two catheters?**
The outer one sets how much soft tube is free. That gives a direct handle on stiffness which a single catheter does not have.

**Why does $\rho$ have to stay above 0.5?**
Because of the distance to a snap. At 0.5 to 0.6, the magnet can move by several millimetres in the worst direction before the beam snaps, at 0.3 to 0.4 only by one or two (chapter 13). With an uncertain beam, the limit moves up by itself.

**Why a magnet of 50 mm?**
With weight, the present one of 30 mm cannot hold the beam from 79 % of the places round the head. The large one fails in 18 %. It is also about 4.6 times as heavy, so the arm and its safety have to be looked at again.

**Why is the stiffness of the wall not counted?**
A wall pushes, but does not pull. A beam that leans on it is held in one direction only, and the controller would seek the wall.

**What happens if the model is wrong?**
The tip is off its path, and the margin to a snap is not what the controller thinks. This was tested in 60 cases per setting, in which the tubes, their start, the feed or the magnet differ from the model, 40 of them with a vessel and friction. A controller that learns nothing lost about half of the tips. With a measured offset it lost 18 of 240, and with eight fitted parameters as well none. What it cannot learn is a wall that the model does not have: then the predicted stiffness stays 10 to 18 % off.

**How fast is it?**
One shape with its Jacobian and all slopes takes 0.23 ms in C, on one core of a laptop. A step of the controller takes 24 ms (median) of its 100 ms, and only 2 of 1000 take longer than that. Inside a vessel it is 50 ms, and one step in five takes too long, so the contact has to become faster before it runs on a robot. Before the start, one core needs 45 s for the map and 27 s for the plans.

**Are the vessels realistic?**
No, and the paper has to say so. They are test paths. Each tests something: a deep dip, a branch, two bends, a loop.

**What is the largest weakness?**
There is no experiment with two catheters yet. Everything rests on the model.

**When does the map bring nothing?**
With the strong magnet and weight, it changed the result of no run. There it is only a check that the local plan is as good as any. It pays when the magnet is weak, or when there are several ways to hold the tip.

**What would the first experiment be?**
Hang the beam in water without any magnet, and compare its sag with the model: that tests stiffness and weight. Then hold the tip at one point from two places of the magnet, one firm and one soft, turn the magnet slowly until the tip snaps, and compare the angle with the prediction. One camera is enough for that.

## 41. All equations

| | Equation | Chapter |
|---|---|---|
| 1 | $h_j = L_o/14$ and $(L_i - L_o)/10$ | 2 |
| 2 | $\bar p_j = p_j + \frac{1}{2}h_jR_je$, $\ R_{j+1} = R_j\exp([h_ju_j]_\times)$, $\ p_{j+1} = \bar p_j + \frac{1}{2}h_jR_{j+1}e$ | 2 |
| 3 | $\partial\phi/\partial u_j = W_j = h_jR_jJ_l(h_ju_j)$, $\ \partial x/\partial u_j = -[x - \bar p_j]_\times W_j$ | 3 |
| 4 | $E = \frac{1}{2}\sum h_ju_j^TK_ju_j - \sum M_a\cdot B(c_a) + E_{io} - \sum G_a\cdot c_a$ | 9 |
| 5 | $B$, $G$, $\ F = GM$, $\ \tau = M\times B$, $\ T = \partial F/\partial\rho$ of a dipole | 5, 6 |
| 6 | $g_j = h_jK_ju_j - W_j^Tv_j$, $\ v_j = \sum(\tau_a + (c_a - \bar p_j)\times F_a)$ | 9 |
| 7 | $H_{kj} = \sum(C_k^TQW_j + W_k^TQ^TC_j - C_k^TTC_j - W_k^TVW_j - C_k^T[F]_\times W_j) + \delta_{kj}(\ldots)$ | 10 |
| 8 | $E_{io}$, $F_a$, $T_a$ from charges on the end faces | 8 |
| 9 | $\partial g/\partial r$ and $\partial g/\partial m$ | 14 |
| 10 | $\phi'$, $\bar p\,'$, $p'$ and $\partial g/\partial L$ for the two lengths | 14 |
| 11 | $P_u = \partial y/\partial u$, for both tips | 14 |
| 12 | $J_\theta = P_\theta - P_uH^{-1}G_\theta$ | 14 |
| 13 | $J = [\,J_rJ_v + J_m[\omega_i\times m]\ \ J_{L_i}\ \ J_{L_o}]$ | 15 |
| 14 | $\varphi = d - (R - r)$, $\ E \leftarrow E + \sum\psi(\varphi)$ | 16 |
| 15 | $F = -\psi'(\varphi)\,n$ | 16 |
| 16 | $T = -\psi''nn^T - \psi'\big(\frac{I - nn^T - tt^T}{d} - \frac{\kappa}{1 - d\kappa}tt^T\big)$ | 16 |
| 17 | $N = \sum\psi'$, $\ dN/d\theta = \sum\psi''n_i^Tdx_i/d\theta$ | 16 |
| 18 | Sums $f, S, Y, X$ from the tip | 17 |
| 19 | The cost of a motion | 19 |
| 20 | $dy = SH^{-1}S^Tf$, $\ k = 1/\lambda_{\max}(SH^{-1}S^T)$ | 13 |
| 21 | $Px + q + G^Ty = 0$, $\ s_iy_i = \mu$, $\ t_iw_i = \mu$ | 21 |
| 22 | The linear MPC | 25 |
| 23 | The QP of one SQP round | 22 |
| 24 | $B \leftarrow B - Bx(Bx)^T/x^TBx + yy^T/x^Ty$ | 22 |
| 25 | $V_t(i) = \min\big(c_i + V_{t+1}(i),\ \min_jn_{ij}(c_j + c_{\text{move}}) + V_{t+n_{ij}}(j)\big)$ | 27 |
| 26 | $\min_x\sum(x_i/\sigma_i)^2 + \sum\lvert y_n - \hat y_n(x)\rvert^2/s^2$ | 33 |
| 27 | $C = (\Sigma^{-1} + H^TH/s^2)^{-1}$, $\ \Delta x = C(H^T(y - \hat y)/s^2 - \Sigma^{-1}x)$ | 33 |
| 28 | Slopes of the tip when the start is shifted or turned | 33 |
| 29 | $y \approx \hat y(z, x) + d + \Delta J(z - z_{\text{now}})$ | 30 |
| 30 | $g = Ps/(s^TPs + R)$, $\ \Delta J \leftarrow \Delta J + (\ldots)g^T$ | 32 |
| 31 | $\rho_{\text{worse}} = 1 - s(1 - \rho + p(d - \delta) - p(d)) \ge 0.5$ | 34 |
| 32 | $d = m_0 \pm\sqrt{1 - \lvert m_0\rvert^2}\,n$: the two ways to hold a tip from one place | 27 |
| 33 | Distance to a snap $\approx \rho/(2\lvert\nabla\rho\rvert)$ | 13 |

## 42. Words

| Word | Meaning |
|---|---|
| Alignment $a$ | Cosine of the angle between tip magnet and field. +1: attracted, −1: repelled |
| Barrier | Energy that is needed to push the beam from its shape over the next ridge |
| BFGS | Rule that learns a curvature from how slopes have changed |
| Bifurcation, fold | A stable shape and a ridge meet and vanish. The beam snaps |
| Charge model | A magnet as two charged end faces; exact for uniform magnetisation |
| Condensing, band | Ways to solve the large but sparse systems of an MPC quickly |
| Dipole | A magnet seen from far away: an arrow $m$ |
| Dynamic programming | Bellman's way to find the cheapest route, from the end to the start |
| Envelope theorem | The slope of an extreme value does not need the slope of where it is taken |
| Equilibrium | A shape in which every segment carries just the moment that acts on it |
| Dead end | A pose that is good now, but from which the tip cannot follow its path any further |
| Feedback | Using what was measured to choose the next command |
| Gate | A pose in which the whole dipole is needed to hold the beam. Pushing and pulling are the same there |
| Gauss-Newton | Second derivatives from slopes only; good when the errors are small |
| Hessian $H$ | Second derivative of the energy: the stiffness of the whole beam |
| Horizon | How far ahead an MPC plans |
| Huber cost | Square for small errors, straight for large ones |
| Hysteresis | The present state depends on the past |
| Implicit function theorem | Differentiate the balance to get the slope of the solution |
| Interior-point method | Solves a QP from inside the allowed region |
| Jacobian $J$ | How the tip answers to each input |
| Kalman filter | Best mix of what was believed and what was measured, step by step |
| Kirchhoff rod | A beam that bends and twists, but does not stretch or shear |
| KKT conditions | Pulls and pushes cancel; how to recognise the solution of a problem with limits |
| Left Jacobian $J_l$ | Turns a small change of a rotation vector into a small turn |
| Local minimum, valley | No small change helps, but a large one may |
| MAP estimate | The most believable parameters, after belief and measurement |
| MPC | Plan with a model, make the first move, look again |
| Multiplier $\lambda$ | How hard a limit pushes; the price of loosening it |
| Null space | Motions of the inputs that do not move the tip |
| Observability | Whether the measurements can tell two parameters apart |
| Offset | The measured tip minus the predicted one |
| Pseudo-inverse | The shortest motion that moves the tip as wanted |
| Quasi-static | The beam is at rest at every moment |
| Receding horizon | The plan always reaches equally far ahead, or to the same end, and is made anew each step |
| Redundancy | More inputs than outputs |
| Regrasp | A plan for which the robot lets go of the tip while it waits, and takes hold of it again in a better pose |
| Slack | Tube that is pushed in at the groin and does not arrive at the head |
| Share of the magnet $\lvert m_0\rvert$ | How much of its dipole is needed to hold the beam. Above 1 it is too weak |
| Snap | The sudden jump to another shape |
| SQP | Solves curved problems by a sequence of QPs |
| Stiffness ratio $\rho$ | What the magnets leave of the tube's stiffness, in the weakest way of bending |
| Strain $u$ | Twist and bending per metre |
| Tip stiffness $k$ | Force per displacement of the tip in its weakest direction |
| Switched off | State of the catheter in which its two tip magnets are so close together that turning the external magnet hardly moves the tip |
| Trust region | How far the slopes are believed |
| Two ways, sheets | The pose that pulls and the pose that pushes, for the same tip and the same place of the magnet |

## 43. What to read next

**Textbooks**

| Subject | Book | Chapters |
|---|---|---|
| Rotations, Jacobians, robot arms | Lynch and Park, [*Modern Robotics*](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) (free) | 3, 5 |
| Snaps and folds | Strogatz, *Nonlinear Dynamics and Chaos* | 3 |
| Magnets | Griffiths, *Introduction to Electrodynamics* | 5, 6 |
| Quadratic programs, duality, interior points | Boyd and Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/) (free) | 4, 5, 11 |
| Trust regions, BFGS, Gauss-Newton, SQP | Nocedal and Wright, *Numerical Optimization* | 4, 6, 10, 12, 16, 18 |
| Predictive control | Rawlings, Mayne and Diehl, [*Model Predictive Control*](https://sites.engineering.ucsb.edu/~jbraw/mpc/) (free) | 1, 8 |
| Kalman filter, estimation | Thrun, Burgard and Fox, *Probabilistic Robotics* | 2, 3 |

**Papers behind the methods**

- Rods: Bergou et al., [Discrete Elastic Rods (2008)](https://www.cs.columbia.edu/cg/pdfs/143-rods.pdf); Rucker and Webster, [Statics and Dynamics of Continuum Robots (2011)](https://doi.org/10.1109/TRO.2011.2160469)
- One SQP round per step: Diehl, Bock and Schlöder, [A Real-Time Iteration Scheme (2005)](https://lirias.kuleuven.be/retrieve/80044)
- Interior points: Mehrotra, [On the Implementation of a Primal-Dual Interior Point Method (1992)](https://doi.org/10.1137/0802028)

**Papers about magnetic catheters.** Read these five first, and in full:

1. Edelmann, Petruska and Nelson, [Magnetic control of continuum devices (2017)](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443): model, Jacobian, and stability by redundancy. The closest earlier work.
2. Lin et al., [catheters with opposite magnets and their several shapes (2024)](https://ieeexplore.ieee.org/document/9992259/).
3. Pratt et al., [predictive control on hardware (2023)](https://www.mdpi.com/2218-6581/12/1/11/html).
4. Wang et al., [an MPC whose Jacobian adapts to contact (2026)](https://doi.org/10.1109/ICIA69307.2026.11780083).
5. Xu, Li and Zuo, [a catheter with two magnets that can be drawn together until they cancel (2026)](https://spj.science.org/doi/10.34133/cbsystems.0675).

More are in section 5 of `MULTISOLUTION_PAPER_PLAN.md`, with what each of them does and does not do.
