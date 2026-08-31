# The power flow has two answers

An interactive tutorial on **alternate power-flow solutions**, built on a
two-bus system small enough to solve by hand.

Solve $x^2 = 4$ and nobody is surprised there are two answers. Solve a power
flow and the same thing happens, but here the answers are operating points of
a real network, and one of them is a place you never want the system to be.
This page shows where that second solution comes from, when it exists, and why
Newton–Raphson will hand it to you without warning.

---

## The claim, and why it's provable

For two buses the power-flow equations reduce *exactly* to a quadratic. Treat
$\cos\theta_2$ and $\sin\theta_2$ as the unknowns, since the equations are linear in
them. Invert the resulting scaled rotation, then impose
$\cos^2 + \sin^2 = 1$. The cross terms cancel and what's left is

$$|y|^2 u^2 + \bigl[2(PG - QB) - |y|^2\bigr] u + (P^2 + Q^2) = 0,
\qquad u = V_2^2$$

A quadratic has two roots, both positive here. So there are always **two
complete, exact solutions**:

- the **operational** one: healthy voltage, the answer you want;
- the **alternative** one: low voltage, wide angle, several times the current.

The second is not a numerical artifact and not something a better solver would
remove. It's a genuine root of the physics. The discriminant tells you when
they exist: positive means two, zero means they collide (voltage collapse),
negative means the line cannot carry the power at any voltage.

### What the second solution means physically

Both solutions move the same power. Power is roughly voltage times current, so
at a fraction of the voltage the current has to climb to compensate, and
heating goes with the square of current. On a strong line the alternative
solution needs about five times the current and burns over half the transferred
power in the conductor itself.

The deeper point is that a real network does not pick a root. It has dynamics,
and it settles wherever those dynamics come to rest. Only one root is a resting
place: the operational solution is stable, so a disturbance decays and the
network returns to it. The alternative solution is unstable, so a disturbance
grows and the network runs away from it. No system can hold that point.

So the second solution is not a second place to operate. It is the edge, and
the distance between your operating point and that edge is a safety margin you
can actually compute. When the two merge at the nose, the stable operating
point does not move somewhere worse, it stops existing, and voltage falls
continuously instead of settling. That is voltage collapse.

Which is why the solver matters: it reports whichever root it lands on and has
no idea there was another. Converge onto the low-voltage root and the mismatch
really is zero, so nothing looks wrong, and a tipping point gets handed over as
an operating plan.

This is implemented in `power_flow_solutions.py` and verified against the
iterative solver in `test_power_flow_solutions.py`. The closed-form roots
satisfy the power-flow equations to ~1e-16.

## The page

Five sections, revealed as you work through them:

| | Section | What it does |
|---|---|---|
| 01 | The question | The two-bus setup and the claim that there are two answers. |
| 02 | Two answers | The quadratic, then both solutions drawn as phasors beside a table comparing voltage, current, and line losses. Both deliver identical $P$ and $Q$; the alternative needs several times the current. |
| 03 | Existence | The nose curve. Sweep the loading multiplier $\lambda$ and watch the two branches approach and merge. Collapse is not voltage falling to zero, it is the two solutions running out of room to differ. |
| 04 | Which one | The magnet analogy: two magnets under a table, a ball rolling to whichever pulls harder. Interactive: click to drop, drag the strengths. |
| 05 | Explore | The convergence map. Click any starting guess; the app runs Newton–Raphson and **names which of the two solutions it reached**. |

Section 05's four views update together: the ROC heatmap (with ★ markers at the
two exact solutions), a one-line diagram, per-iteration diagnostics (mismatch,
step size, `cond(J)`), and the raw iterate table.

## The model

- **Bus 1**, the slack bus, held at $1\angle 0^\circ$.
- **Bus 2**, with specified complex power, $P = -2.0$, $Q = -1.0$ pu.
- One line of impedance $Z = R + jX$, admittance $y = 1/Z = G + jB$.

**A note on sign convention.** Under the convention in `solver.py`,
`P_SPEC = -2.0` means bus 2 pushes 2.0 pu *into* the line, so it is a **source,
not a load**. That's why the operational solution sits above 1.0 pu with a
leading angle, and why voltage rises rather than sags as loading grows. The
alternate-solution story is identical either way, and the precomputed
convergence map was generated under this convention, so it is kept as-is rather
than flipped. Test section 7 asserts the direction of flow directly so this
can't drift.

## Requirements

Python 3.11+, plus:

```
pip install dash plotly numpy
```

`generate_images.py` additionally needs `kaleido`. There is no
`requirements.txt`.

## Running

```
python app.py
```

Starts on <http://127.0.0.1:8050>.

**It runs on a fresh clone.** Sections 01–04 are computed from closed form and
need nothing but numpy. Only the convergence map in section 05 needs the
precomputed grid described below; without it that one section shows a
placeholder and the rest works normally.

To check the math:

```
python test_power_flow_solutions.py
```

Eight groups of assertions: closed-form residuals, root ordering, agreement
with Newton–Raphson from a spread of starting points, the current penalty at
the low-voltage solution, discriminant behavior at the nose, branch merging,
flow direction, and angle normalization.

## The data file

The convergence map reads `data/roc_data_with_masks.npz`, which is gitignored
(it's large) and **not in a fresh clone**. Expected keys:

| Key | Contents |
|---|---|
| `Vm_range`, `Va_range` | Grid axes: voltage magnitude (pu) and angle (**radians**; converted to degrees for display) |
| `Z_list` | Complex line impedances, one per slider position |
| `All_High_data`, `All_High_mask` | Per-impedance iteration counts for starts reaching the **operational** solution, as masked-array parts |
| `All_Low_data`, `All_Low_mask` | Same, for the **alternative** solution |
| `Z_values` | Loaded but unused by the app |

Each `All_*` entry is indexed by impedance; element `i` is a 2D grid shaped
`(len(Va_range), len(Vm_range))`. `app.py:combined_map` merges the pair into one
signed map (operational positive, alternative negative), which produces the
diverging orange/purple colorscale.

## Files

| File | Role |
|---|---|
| `app.py` | The Dash app: layout, Plotly figure builders, callbacks |
| `power_flow_solutions.py` | Closed-form solution pair, loading limit, nose curve, endpoint classification and normalization |
| `test_power_flow_solutions.py` | Verification of the above against `solver.py` |
| `solver.py` | Two-bus Newton–Raphson; `honest_NR_trace` returns every iterate rather than just the root |
| `roc_data_loader.py` | Reads the precomputed `.npz` and rebuilds the masked arrays |
| `magnet_toy_2d.py` | The interactive 2D toy: potential field, ball rolling, basin figure |
| `magnet_viz.py` | The static 3D magnet landscape |
| `generate_images.py` | One-off PNG export of the 3D magnet views. Not used by the app. |
| `assets/style.css` | All page styling; Python only configures the plots |
| `assets/scroll passthrough.js` | Stops Plotly swallowing wheel events so the page scrolls over 3D plots |

## Notes

`honest_NR_trace` is named for what it does: it does **not** quietly restart,
damp, or clamp a diverging run. If Newton–Raphson fails from your starting
point, you see the failure. That's the pedagogy.

One consequence is worth knowing. The equations are invariant under
$(V_m, \theta) \to (-V_m, \theta + \pi)$, so Newton–Raphson genuinely converges
to *negative* voltage magnitudes, with angles wound through several turns. It's
the same physical operating point written differently, and
`power_flow_solutions.normalize_solution` puts it back into canonical form
before anything is displayed.
