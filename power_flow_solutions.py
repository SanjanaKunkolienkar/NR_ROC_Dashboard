"""
power_flow_solutions.py
=======================

Closed-form solutions of the two-bus power flow, and the loading sweep that
shows where they come from and where they go.

Why this module exists
----------------------
`solver.py` answers "where does Newton-Raphson end up if I start here?".
This module answers the prior question: "what are the answers, all of them?"

For the two-bus system the power-flow equations reduce *exactly* to a quadratic
in u = Vm^2, so the whole alternate-solution story is visible in closed form --
no iteration, no initial guess, no basins. Two roots, always. Their existence
and collision is the entire plot of the tutorial.

The derivation
--------------
With bus 1 slack at 1 angle 0 and the sign convention used in `solver.py`:

    P = Vm*(G cos Va + B sin Va) - Vm^2 G
    Q = Vm*(G sin Va - B cos Va) + Vm^2 B

Group the trig terms and treat (cos Va, sin Va) as the unknowns:

    [  Vm G   Vm B ] [cos Va]   [P + Vm^2 G]
    [ -Vm B   Vm G ] [sin Va] = [Q - Vm^2 B]

That 2x2 is a scaled rotation, determinant Vm^2 |y|^2, so it inverts cleanly:

    cos Va = ( G(P + u G) - B(Q - u B) ) / (Vm |y|^2)
    sin Va = ( B(P + u G) + G(Q - u B) ) / (Vm |y|^2)

Imposing cos^2 + sin^2 = 1 collapses the cross terms and leaves

    (P + u G)^2 + (Q - u B)^2 = u |y|^2                       [u = Vm^2]

which is the quadratic

    |y|^2 u^2  +  [2(PG - QB) - |y|^2] u  +  (P^2 + Q^2)  =  0

Both roots share a sign (their product is (P^2+Q^2)/|y|^2 > 0), so a feasible
case gives two positive u, hence two voltage magnitudes:

    high-voltage (operational) root -> u = (-b + sqrt(disc)) / 2a
    low-voltage  (alternative) root -> u = (-b - sqrt(disc)) / 2a

and the discriminant is the whole existence story:

    disc > 0  ->  two distinct solutions
    disc = 0  ->  they collide; this is the nose / voltage-collapse point
    disc < 0  ->  no solution at all; the load cannot be served

Verified against `solver.honest_NR_trace` in `test_power_flow_solutions.py`.
"""

import numpy as np


# ----- Model constants (shared with solver.py) ------------------------------
V_SLACK = 1.0
P_SPEC = -2.0
Q_SPEC = -1.0


# ----- Palette (matched to the ROC map and the magnet toy) ------------------
COLOR_HIGH = "#F26419"   # orange - operational, high-voltage solution
COLOR_LOW = "#6A4C93"    # purple - alternative, low-voltage solution


def admittance(Z):
    """Series admittance of the line: Y = 1/Z -> (G, B)."""
    Y = 1.0 / Z
    return float(np.real(Y)), float(np.imag(Y))


def solution_pair(G, B, P=P_SPEC, Q=Q_SPEC):
    """
    Both closed-form solutions of the two-bus power flow.

    Returns a dict:
        exists      : bool  -- True when the discriminant is non-negative
        disc        : float -- the discriminant itself (the margin to collapse)
        high, low   : (Vm, Va) in (pu, radians), or None when exists is False

    The two entries are the *same* power-flow problem solved two different
    ways round: both deliver exactly the specified P and Q at bus 2.
    """
    a = G * G + B * B                      # |y|^2
    b = 2.0 * (P * G - Q * B) - a
    c = P * P + Q * Q

    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return {"exists": False, "disc": float(disc), "high": None, "low": None}

    root = np.sqrt(disc)
    u_high = (-b + root) / (2.0 * a)
    u_low = (-b - root) / (2.0 * a)

    def recover(u):
        """Given u = Vm^2, recover (Vm, Va) from the rotation solved above."""
        if u <= 0.0:
            return None
        Vm = float(np.sqrt(u))
        cos_va = (G * (P + u * G) - B * (Q - u * B)) / (Vm * a)
        sin_va = (B * (P + u * G) + G * (Q - u * B)) / (Vm * a)
        return Vm, float(np.arctan2(sin_va, cos_va))

    return {
        "exists": True,
        "disc": float(disc),
        "high": recover(u_high),
        "low": recover(u_low),
    }


def solution_metrics(Vm, Va, G, B):
    """
    Physical consequences of operating at a given solution.

    Both solutions deliver the same P and Q to the load. What separates them
    is the *current* required to do it -- and current is what melts equipment
    and burns real power in the line. This is the quantitative version of
    "mathematically valid, operationally terrible".
    """
    V1 = complex(V_SLACK, 0.0)
    V2 = Vm * np.exp(1j * Va)
    y = complex(G, B)

    I = (V2 - V1) * y
    I_mag = float(np.abs(I))
    loss = float(np.real(V1 * np.conj((V1 - V2) * y) + V2 * np.conj((V2 - V1) * y)))

    return {"Vm": float(Vm), "Va": float(Va), "I_mag": I_mag, "loss": abs(loss)}


def loading_limit(G, B, P0=P_SPEC, Q0=Q_SPEC):
    """
    The loading multiplier at which the two solutions collide.

    Scaling the load as (lambda*P0, lambda*Q0) and setting the discriminant to
    zero gives a quadratic in lambda:

        4(k^2 - a m) lambda^2  -  4 a k lambda  +  a^2  =  0

    with a = |y|^2, k = P0 G - Q0 B, m = P0^2 + Q0^2. The smallest positive
    root is the nose: load beyond it and no solution exists.
    """
    a = G * G + B * B
    k = P0 * G - Q0 * B
    m = P0 * P0 + Q0 * Q0

    quad = [4.0 * (k * k - a * m), -4.0 * a * k, a * a]
    if abs(quad[0]) < 1e-14:                      # degenerate -> linear
        if abs(quad[1]) < 1e-14:
            return None
        roots = np.array([-quad[2] / quad[1]])
    else:
        roots = np.roots(quad)

    real = [float(np.real(r)) for r in roots
            if abs(np.imag(r)) < 1e-9 and np.real(r) > 0.0]
    return min(real) if real else None


def nose_curve(G, B, P0=P_SPEC, Q0=Q_SPEC, n=240):
    """
    The classic PV curve: both voltage solutions against loading.

    Sweeps lambda from ~0 up to the collapse point and evaluates both roots.
    The upper branch is the operational solution, the lower branch the
    alternative one; they meet at the nose. Returns (lam, vm_high, vm_low,
    lam_max) with NaN past the point where solutions stop existing.
    """
    lam_max = loading_limit(G, B, P0, Q0)
    if lam_max is None or not np.isfinite(lam_max):
        lam_max = 1.5

    # Bunch samples toward the nose: that is where the two branches turn
    # sharply, and uniform spacing renders the tip as an ugly blunt corner.
    t = np.linspace(0.0, 1.0, n)
    lam = lam_max * (1.0 - (1.0 - t) ** 2)
    lam[0] = lam_max * 1e-4                 # lambda = 0 exactly is degenerate
    lam[-1] = lam_max * (1.0 - 1e-12)       # stay inside, disc >= 0

    vm_high = np.full(n, np.nan)
    vm_low = np.full(n, np.nan)

    for i, L in enumerate(lam):
        sol = solution_pair(G, B, L * P0, L * Q0)
        if not sol["exists"]:
            continue
        if sol["high"]:
            vm_high[i] = sol["high"][0]
        if sol["low"]:
            vm_low[i] = sol["low"][0]

    return lam, vm_high, vm_low, float(lam_max)


def normalize_solution(Vm, Va):
    """
    Put an NR endpoint into canonical form: positive magnitude, angle in
    (-180, 180].

    The equations are blind to the substitution (Vm, Va) -> (-Vm, Va + pi):
    flipping the sign of the magnitude and rotating the angle half a turn
    reproduces exactly the same P and Q. So Newton-Raphson quite often reports
    a *negative* voltage magnitude, and its angle can wind through several
    turns on the way there.

    That is not a second family of solutions -- it is the same physical
    operating point written differently -- so anything user-facing must
    normalize first, or the display will show impossible things like
    "-0.390 pu" and "-797 deg".
    """
    Vm = float(Vm)
    Va = float(Va)
    if Vm < 0.0:
        Vm = -Vm
        Va = Va + np.pi
    Va = float(np.angle(np.exp(1j * Va)))     # unwind to (-pi, pi]
    return Vm, Va


def classify_endpoint(Vm, Va, G, B, P=P_SPEC, Q=Q_SPEC, tol=1e-3):
    """
    Which solution did an NR run actually land on?

    Compares a converged endpoint against both closed-form roots. Returns
    "high", "low", or None when it matches neither (a diverged or stalled run).
    This is what lets the explorer *name* the answer instead of only coloring
    it.

    The endpoint is normalized first -- see `normalize_solution` -- so a run
    that converged to the negative-magnitude form is still recognized.
    """
    sol = solution_pair(G, B, P, Q)
    if not sol["exists"]:
        return None

    Vm, Va = normalize_solution(Vm, Va)

    best, best_d = None, np.inf
    for key in ("high", "low"):
        if sol[key] is None:
            continue
        vm_ref, va_ref = sol[key]
        d = np.hypot(Vm - vm_ref, np.angle(np.exp(1j * (Va - va_ref))))
        if d < best_d:
            best, best_d = key, d

    return best if best_d < tol else None
