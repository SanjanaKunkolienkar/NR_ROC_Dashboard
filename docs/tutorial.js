'use strict';
/*
 * Static browser port of the Dash tutorial's mathematics.
 *
 * Everything the server used to compute is recomputed here: GitHub Pages has
 * no Python runtime, so the closed-form solver, Newton-Raphson and the magnet
 * toy are all reimplemented below. They are direct translations of
 * power_flow_solutions.py, solver.py and magnet_toy_2d.py -- keep them in step
 * with those files, and re-run test_power_flow_solutions.py after touching the
 * maths, since that suite still guards the Python side only.
 *
 * The one thing that cannot be recomputed in the browser is the convergence
 * map, which was precomputed offline over 45000 starting points per impedance.
 * It arrives as one small PNG per slider position, built by export_web_data.py.
 */

// ---------------------------------------------------------------- palette
var INK = '#1c1c1c', INK_SOFT = '#4a4a4a', INK_MUTED = '#7a7a7a';
var GRID_SOFT = 'rgba(28, 28, 28, 0.06)';
var ACCENT = '#1F4E79', ACCENT_WARM = '#E07B39', ACCENT_MUTED = '#7F7F7F';

// Sections 02-04: conventional blue/red for the two solutions.
var COLOR_HIGH = '#1F77B4', COLOR_LOW = '#C62828';
// Section 05 keeps the convergence map's original palette, so anything
// labelling a map result uses these instead.
var MAP_COLOR_HIGH = '#F26419', MAP_COLOR_LOW = '#6A4C93';

var CUSTOM_COLORSCALE = [
  [0.00, '#4B0082'], [0.20, '#6A4C93'], [0.35, '#9F86C0'],
  [0.50, '#E0D4A3'], [0.65, '#F6AE2D'], [0.80, '#F26419'],
  [1.00, '#B23A00']
];

var V_SLACK = 1.0, P_SPEC = -2.0, Q_SPEC = -1.0;

function baseLayout() {
  return {
    plot_bgcolor: 'rgba(0,0,0,0)',
    paper_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, system-ui, sans-serif', color: INK, size: 14 },
    hoverlabel: {
      bgcolor: 'white', bordercolor: INK_SOFT,
      font: { family: 'JetBrains Mono, monospace', size: 12, color: INK }
    }
  };
}

var PCONF = { displaylogo: false, responsive: true };

// ------------------------------------------------------ closed form (exact)
function admittance(r, x) {
  var d = r * r + x * x;
  return [r / d, -x / d];
}

function solutionPair(G, B, P, Q) {
  P = (P === undefined) ? P_SPEC : P;
  Q = (Q === undefined) ? Q_SPEC : Q;
  var a = G * G + B * B;
  var b = 2.0 * (P * G - Q * B) - a;
  var c = P * P + Q * Q;
  var disc = b * b - 4.0 * a * c;
  if (disc < 0.0) return { exists: false, disc: disc, high: null, low: null };

  var root = Math.sqrt(disc);
  function recover(u) {
    if (u <= 0.0) return null;
    var Vm = Math.sqrt(u);
    var cosVa = (G * (P + u * G) - B * (Q - u * B)) / (Vm * a);
    var sinVa = (B * (P + u * G) + G * (Q - u * B)) / (Vm * a);
    return [Vm, Math.atan2(sinVa, cosVa)];
  }
  return {
    exists: true, disc: disc,
    high: recover((-b + root) / (2.0 * a)),
    low: recover((-b - root) / (2.0 * a))
  };
}

function solutionMetrics(Vm, Va, G, B) {
  // I = (V2 - V1) y, with V1 = V_SLACK + 0j
  var v2r = Vm * Math.cos(Va), v2i = Vm * Math.sin(Va);
  var dr = v2r - V_SLACK, di = v2i;
  var Ir = dr * G - di * B, Ii = dr * B + di * G;
  // Re( V1 conj(-I) + V2 conj(I) )
  var loss = -Ir + (v2r * Ir + v2i * Ii);
  return { Vm: Vm, Va: Va, I_mag: Math.hypot(Ir, Ii), loss: Math.abs(loss) };
}

function loadingLimit(G, B, P0, Q0) {
  P0 = (P0 === undefined) ? P_SPEC : P0;
  Q0 = (Q0 === undefined) ? Q_SPEC : Q0;
  var a = G * G + B * B, k = P0 * G - Q0 * B, m = P0 * P0 + Q0 * Q0;
  var A = 4.0 * (k * k - a * m), Bq = -4.0 * a * k, C = a * a;
  var roots;
  if (Math.abs(A) < 1e-14) {
    if (Math.abs(Bq) < 1e-14) return null;
    roots = [-C / Bq];
  } else {
    var d = Bq * Bq - 4.0 * A * C;
    if (d < 0) return null;
    var s = Math.sqrt(d);
    roots = [(-Bq + s) / (2.0 * A), (-Bq - s) / (2.0 * A)];
  }
  var pos = roots.filter(function (r) { return isFinite(r) && r > 0.0; });
  return pos.length ? Math.min.apply(null, pos) : null;
}

function noseCurve(G, B, P0, Q0, n) {
  P0 = (P0 === undefined) ? P_SPEC : P0;
  Q0 = (Q0 === undefined) ? Q_SPEC : Q0;
  n = n || 240;
  var lamMax = loadingLimit(G, B, P0, Q0);
  if (lamMax === null || !isFinite(lamMax)) lamMax = 1.5;
  var lam = [], vh = [], vl = [];
  for (var i = 0; i < n; i++) {
    var t = i / (n - 1);
    // Samples bunch toward the nose, where the branches turn sharply.
    var L = lamMax * (1.0 - Math.pow(1.0 - t, 2));
    if (i === 0) L = lamMax * 1e-4;
    if (i === n - 1) L = lamMax * (1.0 - 1e-12);
    lam.push(L);
    var sol = solutionPair(G, B, L * P0, L * Q0);
    vh.push(sol.exists && sol.high ? sol.high[0] : null);
    vl.push(sol.exists && sol.low ? sol.low[0] : null);
  }
  return { lam: lam, vh: vh, vl: vl, lamMax: lamMax };
}

function wrapAngle(a) { return Math.atan2(Math.sin(a), Math.cos(a)); }

function normalizeSolution(Vm, Va) {
  // The equations are blind to (Vm, Va) -> (-Vm, Va + pi), so NR genuinely
  // reports negative magnitudes with angles wound through several turns.
  if (Vm < 0.0) { Vm = -Vm; Va = Va + Math.PI; }
  return [Vm, wrapAngle(Va)];
}

function classifyEndpoint(Vm, Va, G, B, tol) {
  tol = tol || 1e-3;
  var sol = solutionPair(G, B);
  if (!sol.exists) return null;
  var nv = normalizeSolution(Vm, Va);
  var best = null, bestD = Infinity;
  ['high', 'low'].forEach(function (key) {
    if (!sol[key]) return;
    var d = Math.hypot(nv[0] - sol[key][0], wrapAngle(nv[1] - sol[key][1]));
    if (d < bestD) { best = key; bestD = d; }
  });
  return bestD < tol ? best : null;
}

// ----------------------------------------- iterative (deliberately undamped)
function powerMismatch(Vm, Va, G, B) {
  var P = Vm * V_SLACK * (G * Math.cos(Va) + B * Math.sin(Va)) - Vm * Vm * G;
  var Q = Vm * V_SLACK * (G * Math.sin(Va) - B * Math.cos(Va)) + Vm * Vm * B;
  return [P_SPEC - P, Q_SPEC - Q];
}

function jacobian(Vm, Va, G, B) {
  var c = Math.cos(Va), s = Math.sin(Va);
  return [
    [V_SLACK * (G * c + B * s) - 2 * Vm * G, -Vm * V_SLACK * (G * s - B * c)],
    [V_SLACK * (G * s - B * c) + 2 * Vm * B, Vm * V_SLACK * (G * c + B * s)]
  ];
}

function cond2x2(J) {
  // Condition number via the eigenvalues of J^T J -- numpy.linalg.cond has no
  // browser equivalent, and for 2x2 the closed form is exact.
  var a = J[0][0], b = J[0][1], c = J[1][0], d = J[1][1];
  var m00 = a * a + c * c, m01 = a * b + c * d, m11 = b * b + d * d;
  var tr = m00 + m11, det = m00 * m11 - m01 * m01;
  var disc = Math.max(tr * tr / 4.0 - det, 0.0);
  var l1 = tr / 2.0 + Math.sqrt(disc), l2 = tr / 2.0 - Math.sqrt(disc);
  if (l2 <= 0) return Infinity;
  return Math.sqrt(l1 / l2);
}

// No damping, no restart, no clamping: a diverging run has to stay visible,
// because that failure is the pedagogical point.
function honestNRTrace(Vm0, Va0, G, B, tol, maxIter) {
  tol = tol || 1e-6;
  maxIter = maxIter || 20;
  var Vm = Vm0, Va = Va0, trace = [[Vm, Va]];
  for (var it = 0; it < maxIter; it++) {
    var mis = powerMismatch(Vm, Va, G, B);
    if (Math.hypot(mis[0], mis[1]) < tol) return { trace: trace, ok: true };
    var J = jacobian(Vm, Va, G, B);
    var det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    if (!isFinite(det) || det === 0) return { trace: trace, ok: false };
    var dVm = (mis[0] * J[1][1] - J[0][1] * mis[1]) / det;
    var dVa = (J[0][0] * mis[1] - mis[0] * J[1][0]) / det;
    Vm += dVm; Va += dVa;
    if (!isFinite(Vm) || !isFinite(Va)) return { trace: trace, ok: false };
    trace.push([Vm, Va]);
  }
  return { trace: trace, ok: false };
}

function traceDiagnostics(trace, G, B) {
  var vm = [], va = [], mis = [], step = [], cond = [];
  for (var i = 0; i < trace.length; i++) {
    vm.push(trace[i][0]);
    va.push(trace[i][1]);
    var m = powerMismatch(trace[i][0], trace[i][1], G, B);
    mis.push(Math.hypot(m[0], m[1]));
    cond.push(cond2x2(jacobian(trace[i][0], trace[i][1], G, B)));
    step.push(i === 0 ? 0 : Math.hypot(vm[i] - vm[i - 1], va[i] - va[i - 1]));
  }
  return { vm: vm, va: va, misN: mis, stepN: step, cond: cond };
}

function computeFlows(Vm, Va, G, B) {
  // I12 = (V1 - V2) y ; S12 = V1 conj(I12), so with V1 real the real part of
  // conj(I12) is Ir and the imaginary part is -Ii.
  var v2r = Vm * Math.cos(Va), v2i = Vm * Math.sin(Va);
  var dr = V_SLACK - v2r, di = -v2i;
  var Ir = dr * G - di * B, Ii = dr * B + di * G;
  return { P12: Ir, Q12: -Ii, I12: Math.hypot(Ir, Ii) };
}

// ---------------------------------------------------------- magnet toy (2D)
var MAG_A = [-1.2, 0.0], MAG_B = [1.2, 0.0];
var X_MIN = -3.0, X_MAX = 3.0, Y_MIN = -2.0, Y_MAX = 2.0;
var GRID_RES = 121, EPS = 0.08;
var COLOR_A_SOFT = '#D6E6F2', COLOR_B_SOFT = '#F7DCDA';

function gradPotential(x, y, sa, sb) {
  var dxA = x - MAG_A[0], dyA = y - MAG_A[1];
  var rA = Math.sqrt(dxA * dxA + dyA * dyA + EPS * EPS);
  var dxB = x - MAG_B[0], dyB = y - MAG_B[1];
  var rB = Math.sqrt(dxB * dxB + dyB * dyB + EPS * EPS);
  return [
    sa * dxA / Math.pow(rA, 3) + sb * dxB / Math.pow(rB, 3),
    sa * dyA / Math.pow(rA, 3) + sb * dyB / Math.pow(rB, 3)
  ];
}

function computeBasins(sa, sb) {
  var xs = [], ys = [], z = [], i, j;
  for (i = 0; i < GRID_RES; i++) {
    xs.push(X_MIN + (X_MAX - X_MIN) * i / (GRID_RES - 1));
  }
  for (j = 0; j < GRID_RES; j++) {
    ys.push(Y_MIN + (Y_MAX - Y_MIN) * j / (GRID_RES - 1));
  }
  for (j = 0; j < GRID_RES; j++) {
    var row = [];
    for (i = 0; i < GRID_RES; i++) {
      var rA = Math.sqrt(Math.pow(xs[i] - MAG_A[0], 2) +
                         Math.pow(ys[j] - MAG_A[1], 2) + EPS * EPS);
      var rB = Math.sqrt(Math.pow(xs[i] - MAG_B[0], 2) +
                         Math.pow(ys[j] - MAG_B[1], 2) + EPS * EPS);
      row.push((sa / rA >= sb / rB) ? 1.0 : -1.0);
    }
    z.push(row);
  }
  return { xs: xs, ys: ys, z: z };
}

function rollBall(x0, y0, sa, sb) {
  var maxSteps = 200, stepSize = 0.04, captureR = 0.18;
  var xs = [x0], ys = [y0], target = null;
  var x = x0, y = y0;
  for (var k = 0; k < maxSteps; k++) {
    if (Math.hypot(x - MAG_A[0], y - MAG_A[1]) < captureR) {
      target = 'A'; xs.push(MAG_A[0]); ys.push(MAG_A[1]); break;
    }
    if (Math.hypot(x - MAG_B[0], y - MAG_B[1]) < captureR) {
      target = 'B'; xs.push(MAG_B[0]); ys.push(MAG_B[1]); break;
    }
    var g = gradPotential(x, y, sa, sb);
    var gn = Math.hypot(g[0], g[1]);
    if (gn < 1e-9) break;
    x -= stepSize * g[0] / gn;
    y -= stepSize * g[1] / gn;
    x = Math.min(Math.max(x, X_MIN), X_MAX);
    y = Math.min(Math.max(y, Y_MIN), Y_MAX);
    xs.push(x); ys.push(y);
  }
  if (target === null) {
    var eA = Math.hypot(xs[xs.length - 1] - MAG_A[0], ys[ys.length - 1] - MAG_A[1]);
    var eB = Math.hypot(xs[xs.length - 1] - MAG_B[0], ys[ys.length - 1] - MAG_B[1]);
    target = (eA <= eB) ? 'A' : 'B';
  }
  return { xs: xs, ys: ys, target: target };
}

window.PF = {
  admittance: admittance,
  solutionPair: solutionPair,
  solutionMetrics: solutionMetrics,
  loadingLimit: loadingLimit,
  noseCurve: noseCurve,
  normalizeSolution: normalizeSolution,
  classifyEndpoint: classifyEndpoint,
  honestNRTrace: honestNRTrace,
  traceDiagnostics: traceDiagnostics,
  computeFlows: computeFlows,
  powerMismatch: powerMismatch,
  jacobian: jacobian,
  wrapAngle: wrapAngle,
  computeBasins: computeBasins,
  rollBall: rollBall,
  MAG_A: MAG_A, MAG_B: MAG_B, GRID_RES: GRID_RES,
  X_MIN: X_MIN, X_MAX: X_MAX, Y_MIN: Y_MIN, Y_MAX: Y_MAX,
  baseLayout: baseLayout, PCONF: PCONF,
  COLOR_HIGH: COLOR_HIGH, COLOR_LOW: COLOR_LOW,
  COLOR_A_SOFT: COLOR_A_SOFT, COLOR_B_SOFT: COLOR_B_SOFT,
  MAP_COLOR_HIGH: MAP_COLOR_HIGH, MAP_COLOR_LOW: MAP_COLOR_LOW,
  CUSTOM_COLORSCALE: CUSTOM_COLORSCALE,
  ACCENT: ACCENT, ACCENT_WARM: ACCENT_WARM, ACCENT_MUTED: ACCENT_MUTED,
  INK: INK, INK_SOFT: INK_SOFT, INK_MUTED: INK_MUTED, GRID_SOFT: GRID_SOFT,
  V_SLACK: V_SLACK, P_SPEC: P_SPEC, Q_SPEC: Q_SPEC
};
