"""
Verification for power_flow_solutions.py.

The closed form claims to produce *exact* roots of the same equations that
solver.py iterates on. That claim is worth checking, because everything the
tutorial asserts about alternate solutions rests on it.

Run directly -- no pytest needed, no data file needed:

    python test_power_flow_solutions.py
"""

import numpy as np

from solver import honest_NR_trace, power_mismatch
from power_flow_solutions import (
    admittance, solution_pair, loading_limit, nose_curve,
    classify_endpoint, solution_metrics, normalize_solution, P_SPEC, Q_SPEC,
)

# A spread of realistic line impedances: low to high R/X, low to high |Z|.
Z_CASES = [
    0.02 + 0.20j,
    0.04 + 0.25j,
    0.01 + 0.10j,
    0.06 + 0.30j,
    0.10 + 0.40j,
    0.03 + 0.15j,
]

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


print("\n1. Closed-form roots satisfy the power-flow equations exactly")
for Z in Z_CASES:
    G, B = admittance(Z)
    sol = solution_pair(G, B)
    if not sol["exists"]:
        print(f"  ..  Z={Z}  no solution (disc={sol['disc']:.3e}) - skipped")
        continue
    for key in ("high", "low"):
        Vm, Va = sol[key]
        residual = float(np.linalg.norm(power_mismatch(Vm, Va, G, B)))
        check(f"Z={Z}  {key:<4} Vm={Vm:.6f} Va={np.rad2deg(Va):+8.3f}deg",
              residual < 1e-9, f"residual={residual:.2e}")


print("\n2. The two roots are genuinely distinct, and ordered high > low")
for Z in Z_CASES:
    G, B = admittance(Z)
    sol = solution_pair(G, B)
    if not sol["exists"]:
        continue
    vh, vl = sol["high"][0], sol["low"][0]
    check(f"Z={Z}  high={vh:.4f} > low={vl:.4f}", vh > vl)


print("\n3. Newton-Raphson converges to one of the two closed-form roots")
for Z in Z_CASES:
    G, B = admittance(Z)
    sol = solution_pair(G, B)
    if not sol["exists"]:
        continue
    hits = set()
    # Start from a spread of guesses; every converged run must land on a root.
    for Vm0 in (0.3, 0.6, 0.9, 1.1):
        for Va0 in np.deg2rad([-40, -15, 0, 15]):
            trace, ok = honest_NR_trace(Vm0, Va0, G, B)
            if not ok:
                continue
            Vm, Va = trace[-1]
            label = classify_endpoint(Vm, Va, G, B)
            check(f"Z={Z}  start({Vm0:.1f},{np.rad2deg(Va0):+.0f}deg) -> {label}",
                  label is not None)
            hits.add(label)
    check(f"Z={Z}  both roots reachable from some start", hits == {"high", "low"},
          f"reached={sorted(str(h) for h in hits)}")


print("\n4. The low-voltage root is the operationally bad one (more current)")
for Z in Z_CASES:
    G, B = admittance(Z)
    sol = solution_pair(G, B)
    if not sol["exists"]:
        continue
    mh = solution_metrics(*sol["high"], G, B)
    ml = solution_metrics(*sol["low"], G, B)
    check(f"Z={Z}  I_low={ml['I_mag']:.3f} > I_high={mh['I_mag']:.3f}",
          ml["I_mag"] > mh["I_mag"])


print("\n5. At the loading limit the two roots collide (discriminant -> 0)")
for Z in Z_CASES:
    G, B = admittance(Z)
    lam = loading_limit(G, B)
    if lam is None:
        check(f"Z={Z}  loading limit exists", False)
        continue
    at = solution_pair(G, B, lam * P_SPEC, lam * Q_SPEC)
    check(f"Z={Z}  lambda_max={lam:.4f}  disc={at['disc']:.2e}",
          abs(at["disc"]) < 1e-8)
    # Just past the nose there must be no solution at all.
    beyond = solution_pair(G, B, lam * 1.02 * P_SPEC, lam * 1.02 * Q_SPEC)
    check(f"Z={Z}  no solution 2% past the nose", not beyond["exists"])
    # And just inside it, two.
    inside = solution_pair(G, B, lam * 0.98 * P_SPEC, lam * 0.98 * Q_SPEC)
    check(f"Z={Z}  two solutions 2% inside the nose", inside["exists"])


print("\n6. Nose curve branches converge as loading approaches the limit")
for Z in Z_CASES:
    G, B = admittance(Z)
    lam, vh, vl, lam_max = nose_curve(G, B)
    gap_start = vh[0] - vl[0]
    finite = np.isfinite(vh) & np.isfinite(vl)
    gap_end = (vh[finite] - vl[finite])[-1]
    check(f"Z={Z}  gap {gap_start:.4f} -> {gap_end:.4f} at nose",
          gap_end < gap_start and gap_end < 0.05)


print("\n7. Bus 2 injects power here, so its voltage RISES with loading")
# Sign check. Under solver.py's convention, P_SPEC = -2.0 means bus 2 pushes
# 2.0 pu *into* the line -- it is a source, not a load. So the operational
# branch climbs above 1.0 pu rather than sagging. This is asserted directly
# below rather than left as a comment, because the tutorial text depends on
# describing the direction of flow correctly.
for Z in Z_CASES[:3]:
    G, B = admittance(Z)
    prev = None
    monotone = True
    for L in (0.2, 0.4, 0.6, 0.8, 1.0):
        s = solution_pair(G, B, L * P_SPEC, L * Q_SPEC)
        if not s["exists"]:
            continue
        v = s["high"][0]
        if prev is not None and v < prev:
            monotone = False
        prev = v
    check(f"Z={Z}  operational branch rises as injection grows", monotone)

    Vm, Va = solution_pair(G, B)["high"]
    V1, V2, y = 1 + 0j, Vm * np.exp(1j * Va), complex(G, B)
    P21 = float(np.real(V2 * np.conj((V2 - V1) * y)))
    check(f"Z={Z}  bus 2 exports P21={P21:+.4f} pu (source, not load)",
          abs(P21 - (-P_SPEC)) < 1e-6)


print("\n8. Negative-magnitude endpoints normalize to the same solution")
for Z in Z_CASES[:3]:
    G, B = admittance(Z)
    sol = solution_pair(G, B)
    for key in ("high", "low"):
        Vm, Va = sol[key]
        # (Vm, Va) -> (-Vm, Va + pi) is the same physical point, and NR
        # genuinely lands there from some starting guesses.
        flipped = normalize_solution(-Vm, Va + np.pi)
        check(f"Z={Z}  {key}: flipped form normalizes back",
              abs(flipped[0] - Vm) < 1e-12 and abs(flipped[1] - Va) < 1e-12)
        wound = normalize_solution(-Vm, Va + np.pi - 4 * np.pi)
        check(f"Z={Z}  {key}: multi-turn wound angle unwinds",
              abs(wound[0] - Vm) < 1e-12 and abs(wound[1] - Va) < 1e-9)


print("\n" + "=" * 62)
if failures:
    print(f"{len(failures)} FAILURE(S):")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("All checks passed.")
