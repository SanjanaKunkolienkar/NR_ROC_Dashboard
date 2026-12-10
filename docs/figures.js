'use strict';
/*
 * Figures and interaction for the static build.
 *
 * Mirrors the Plotly figures that app.py builds server-side. The maths all
 * lives in tutorial.js (window.PF); this file is presentation and wiring only.
 */

var PF = window.PF;
var C = window.CONTENT;
var Z_TUT = C.Z_TUTORIAL;

var MAP = null;          // manifest.json once loaded
var mapCache = {};       // decoded grids, keyed by slider position
var traceStore = null;   // last NR run, shared by the one-line and diagnostics
var currentZ = 0;

function fmt(v, n) { return (v >= 0 ? '' : '') + v.toFixed(n); }
function signed(v, n) { return (v >= 0 ? '+' : '') + v.toFixed(n); }
function deg(rad) { return rad * 180 / Math.PI; }
function wrapDeg(d) { var x = ((d + 180) % 360 + 360) % 360 - 180; return x; }

// ------------------------------------------------------- prose and reveal

/*
 * Render markdown without letting it eat the LaTeX.
 *
 * Markdown treats a backslash before ASCII punctuation as an escape, so
 * marked.parse turns `\,` into `,`, `\;` into `;`, `\bigl[` into `[` and the
 * `\\` row separator of a bmatrix into a single backslash. The prose here is
 * LaTeX-heavy, so run straight through marked the quadratic arrives at MathJax
 * as "|y|^2, u^2; +; [, ...". dcc.Markdown avoided this server-side by keeping
 * the two passes apart, and so must this.
 *
 * Math spans are lifted out first and replaced by placeholders that markdown
 * has no reason to touch, then put back verbatim afterwards for MathJax.
 */
function renderMarkdownWithMath(src) {
  var stash = [];
  function keep(match) {
    stash.push(match);
    return 'zzMATHzz' + (stash.length - 1) + 'zzENDzz';
  }
  // Display math first, so its inner dollars cannot be read as inline math.
  var protected_ = src
    .replace(/\$\$[\s\S]+?\$\$/g, keep)
    .replace(/\$[^$\n]+?\$/g, keep);

  var html = marked.parse(protected_);
  return html.replace(/zzMATHzz(\d+)zzENDzz/g, function (_, i) {
    return stash[Number(i)];
  });
}

/*
 * Typeset once MathJax is actually available.
 *
 * The MathJax script is loaded with `async` and the page sets
 * startup.typeset = false, so MathJax never typesets of its own accord -- this
 * is the only thing that asks it to. On a warm cache it has usually replaced
 * window.MathJax (its config object) with the real API before DOMContentLoaded,
 * but on a cold cache it has not, and a bare `if (window.MathJax.typesetPromise)`
 * guard then skips silently and leaves raw $$...$$ on screen for exactly the
 * first-time visitors who matter. Wait for it instead of testing once.
 */
function typesetMath(attempt) {
  attempt = attempt || 0;
  var mj = window.MathJax;
  var ready = mj && mj.startup && mj.startup.promise;
  if (!ready) {
    if (attempt > 400) {          // ~20 s; the CDN is not coming
      console.error('MathJax never loaded; equations left as source');
      return;
    }
    setTimeout(function () { typesetMath(attempt + 1); }, 50);
    return;
  }
  mj.startup.promise
    .then(function () { return mj.typesetPromise(); })
    .catch(function (err) { console.error('MathJax typeset failed', err); });
}

function renderProse() {
  document.querySelectorAll('[data-md]').forEach(function (el) {
    var key = el.getAttribute('data-md');
    if (C[key] === undefined) return;
    el.innerHTML = renderMarkdownWithMath(C[key]);
  });
  typesetMath();
}

// --------------------------------------------------- 02: phasors and table
function phasorFigure(zr, zx) {
  var gb = PF.admittance(zr, zx), G = gb[0], B = gb[1];
  var sol = PF.solutionPair(G, B);

  var data = [];
  var th = [], cx = [], cy = [];
  for (var i = 0; i <= 180; i++) {
    th.push(i * 2 * Math.PI / 180);
    cx.push(Math.cos(th[i]));
    cy.push(Math.sin(th[i]));
  }
  data.push({
    x: cx, y: cy, mode: 'lines', hoverinfo: 'skip', showlegend: false,
    line: { color: 'rgba(28,28,28,0.15)', width: 1, dash: 'dot' }
  });

  function phasor(Vm, Va, color, name) {
    data.push({
      x: [0, Vm * Math.cos(Va)], y: [0, Vm * Math.sin(Va)],
      mode: 'lines+markers', name: name,
      line: { color: color, width: 3 },
      marker: { size: [0, 11], color: color, line: { width: 1.5, color: 'white' } },
      hovertemplate: name + '<br>' + 'Vm %{customdata:.4f} pu<extra></extra>',
      customdata: [Vm, Vm]
    });
  }

  phasor(PF.V_SLACK, 0, PF.INK, 'V1 slack');
  if (sol.exists && sol.high) phasor(sol.high[0], sol.high[1], PF.COLOR_HIGH, 'V2 operational (high)');
  if (sol.exists && sol.low) phasor(sol.low[0], sol.low[1], PF.COLOR_LOW, 'V2 alternative (low)');

  var lim = 1.45;
  if (sol.exists && sol.high) lim = Math.max(lim, sol.high[0] * 1.25);
  var layout = PF.baseLayout();
  layout.height = 380;
  layout.margin = { l: 50, r: 20, t: 20, b: 50 };
  layout.xaxis = {
    range: [-lim, lim], title: 'real [pu]', zeroline: true,
    zerolinecolor: PF.GRID_SOFT, gridcolor: PF.GRID_SOFT,
    tickfont: { size: 11, color: PF.INK_SOFT },
    title_font: { size: 12, color: PF.INK_SOFT }
  };
  layout.yaxis = {
    range: [-lim, lim], title: 'imag [pu]', zeroline: true,
    zerolinecolor: PF.GRID_SOFT, gridcolor: PF.GRID_SOFT,
    scaleanchor: 'x', scaleratio: 1,
    tickfont: { size: 11, color: PF.INK_SOFT },
    title_font: { size: 12, color: PF.INK_SOFT }
  };
  layout.legend = {
    orientation: 'h', yanchor: 'bottom', y: 1.01,
    xanchor: 'center', x: 0.5, font: { size: 11 },
    bgcolor: 'rgba(0,0,0,0)'
  };
  layout.showlegend = true;
  return { data: data, layout: layout };
}

function solutionTable(zr, zx) {
  var gb = PF.admittance(zr, zx), G = gb[0], B = gb[1];
  var sol = PF.solutionPair(G, B);
  if (!sol.exists || !sol.high || !sol.low) {
    return '<p class="prose">No solution exists for this impedance: the line ' +
           'cannot carry the specified power at any voltage.</p>';
  }
  var mh = PF.solutionMetrics(sol.high[0], sol.high[1], G, B);
  var ml = PF.solutionMetrics(sol.low[0], sol.low[1], G, B);

  var rows = [
    ['Voltage magnitude  V<sub>2</sub>', mh.Vm.toFixed(4) + ' pu', ml.Vm.toFixed(4) + ' pu'],
    ['Voltage angle  &theta;<sub>2</sub>', signed(deg(sol.high[1]), 2) + '&deg;', signed(deg(sol.low[1]), 2) + '&deg;'],
    ['Line current  |I|', mh.I_mag.toFixed(3) + ' pu', ml.I_mag.toFixed(3) + ' pu'],
    ['Current, relative', '1.00&times;', (ml.I_mag / mh.I_mag).toFixed(2) + '&times;'],
    ['Line loss', mh.loss.toFixed(3) + ' pu', ml.loss.toFixed(3) + ' pu'],
    ['Loss, share of 2.0 pu moved', (100 * mh.loss / 2.0).toFixed(1) + '%', (100 * ml.loss / 2.0).toFixed(1) + '%']
  ];

  var html = '<table><thead><tr><th></th>' +
    '<th class="col-high">operational</th>' +
    '<th class="col-low">alternative</th></tr></thead><tbody>';
  rows.forEach(function (r) {
    html += '<tr><th scope="row">' + r[0] + '</th>' +
            '<td class="col-high">' + r[1] + '</td>' +
            '<td class="col-low">' + r[2] + '</td></tr>';
  });
  html += '</tbody></table>';
  return html;
}

function updateSection02() {
  var i = parseInt(document.getElementById('tut-z-slider').value, 10);
  var Z = Z_TUT[i];
  var gb = PF.admittance(Z.r, Z.x);
  var fig = phasorFigure(Z.r, Z.x);
  Plotly.react('phasor-graph', fig.data, fig.layout, PF.PCONF);
  document.getElementById('solution-table').innerHTML = solutionTable(Z.r, Z.x);
  document.getElementById('tut-z-readout').textContent =
    'Z = ' + Z.r.toFixed(3) + ' + j' + Z.x.toFixed(3) + ' pu   ·   ' +
    'G = ' + signed(gb[0], 3) + ', B = ' + signed(gb[1], 3);
}

// ------------------------------------------------------- 03: the nose curve
function noseFigure(zr, zx, lam) {
  var gb = PF.admittance(zr, zx), G = gb[0], B = gb[1];
  var nose = PF.noseCurve(G, B);
  var data = [
    {
      x: nose.lam, y: nose.vh, mode: 'lines', name: 'operational branch',
      line: { color: PF.COLOR_HIGH, width: 3 }, connectgaps: false,
      hovertemplate: 'λ %{x:.3f}<br>V2 %{y:.4f} pu<extra></extra>'
    },
    {
      x: nose.lam, y: nose.vl, mode: 'lines', name: 'alternative branch',
      line: { color: PF.COLOR_LOW, width: 3 }, connectgaps: false,
      hovertemplate: 'λ %{x:.3f}<br>V2 %{y:.4f} pu<extra></extra>'
    }
  ];

  var sol = PF.solutionPair(G, B, lam * PF.P_SPEC, lam * PF.Q_SPEC);
  if (sol.exists && sol.high && sol.low) {
    data.push({
      x: [lam, lam], y: [sol.high[0], sol.low[0]], mode: 'markers',
      name: 'at this λ', showlegend: false,
      marker: {
        size: 11, color: [PF.COLOR_HIGH, PF.COLOR_LOW],
        line: { width: 2, color: 'white' }
      },
      hovertemplate: 'V2 %{y:.4f} pu<extra></extra>'
    });
  }

  var layout = PF.baseLayout();
  layout.height = 400;
  layout.margin = { l: 66, r: 24, t: 16, b: 60 };
  layout.xaxis = {
    title: 'loading multiplier  λ  (×  specified P, Q)',
    gridcolor: PF.GRID_SOFT, zeroline: false,
    tickfont: { size: 11, color: PF.INK_SOFT },
    title_font: { size: 12, color: PF.INK_SOFT }
  };
  layout.yaxis = {
    title: 'V₂ magnitude  [pu]', rangemode: 'tozero',
    gridcolor: PF.GRID_SOFT, zeroline: false,
    tickfont: { size: 11, color: PF.INK_SOFT },
    title_font: { size: 12, color: PF.INK_SOFT }
  };
  layout.legend = {
    orientation: 'h', yanchor: 'bottom', y: 1.01,
    xanchor: 'right', x: 1, font: { size: 11 }, bgcolor: 'rgba(0,0,0,0)'
  };
  layout.shapes = [{
    type: 'line', x0: lam, x1: lam, y0: 0, y1: 1, yref: 'paper',
    line: { color: PF.INK_MUTED, width: 1, dash: 'dot' }
  }];
  if (nose.lamMax) {
    layout.shapes.push({
      type: 'line', x0: nose.lamMax, x1: nose.lamMax, y0: 0, y1: 1,
      yref: 'paper', line: { color: PF.ACCENT_WARM, width: 1.5, dash: 'dash' }
    });
  }
  return { data: data, layout: layout, lamMax: nose.lamMax };
}

function updateSection03() {
  var i = parseInt(document.getElementById('nose-z-slider').value, 10);
  var lam = parseFloat(document.getElementById('nose-lambda-slider').value);
  var Z = Z_TUT[i];
  var gb = PF.admittance(Z.r, Z.x), G = gb[0], B = gb[1];
  var fig = noseFigure(Z.r, Z.x, lam);
  Plotly.react('nose-graph', fig.data, fig.layout, PF.PCONF);

  var lamMax = PF.loadingLimit(G, B);
  var sol = PF.solutionPair(G, B, lam * PF.P_SPEC, lam * PF.Q_SPEC);
  var text;
  if (lamMax === null) {
    text = 'No collapse point found for this impedance.';
  } else if (!sol.exists) {
    text = 'At λ = ' + lam.toFixed(2) + ' there is no solution at all. ' +
           'this line collapses at λ = ' + lamMax.toFixed(3) + '.';
  } else {
    var gap = sol.high[0] - sol.low[0];
    var margin = 100 * (lamMax - lam) / lamMax;
    text = 'At λ = ' + lam.toFixed(2) + ' the two solutions sit ' +
           gap.toFixed(3) + ' pu apart. Collapse is at λ = ' +
           lamMax.toFixed(3) + ', a margin of ' + margin.toFixed(0) + '%.';
  }
  document.getElementById('nose-readout').textContent = text;
}

// ------------------------------------------------------------ 04: magnets
/*
 * The 3D landscape, matching magnet_viz.make_magnet_fig_3d.
 *
 * The wells are Gaussians, not the 1/r potential the 2D toy uses. That matters
 * visually: 1/r goes to negative infinity at each centre, so the surface renders
 * as two spikes hanging under a plate rather than as a landscape with two
 * basins. This figure is a cartoon of the analogy, so smoothness wins; the 2D
 * toy below it is the one whose gradient a ball actually follows.
 */
function magnet3dFigure() {
  var M1 = [-0.5, -0.8], M2 = [1.4, 0.6];
  var sHV = 1.5, sLV = 0.7, sigma = 0.9;
  var n = 80, xs = [], ys = [], z = [], i, j;
  for (i = 0; i < n; i++) xs.push(-3.0 + 6.0 * i / (n - 1));
  for (j = 0; j < n; j++) ys.push(-3.0 + 6.0 * j / (n - 1));

  var zmax = -Infinity;
  for (j = 0; j < n; j++) {
    var row = [];
    for (i = 0; i < n; i++) {
      var d1 = Math.pow(xs[i] - M1[0], 2) + Math.pow(ys[j] - M1[1], 2);
      var d2 = Math.pow(xs[i] - M2[0], 2) + Math.pow(ys[j] - M2[1], 2);
      var v = -(sHV * Math.exp(-d1 / (sigma * sigma)) +
                sLV * Math.exp(-d2 / (sigma * sigma)));
      if (v > zmax) zmax = v;
      row.push(v);
    }
    z.push(row);
  }
  for (j = 0; j < n; j++) {
    for (i = 0; i < n; i++) z[j][i] -= zmax * 0.1;
  }

  var layout = PF.baseLayout();
  layout.height = 460;
  layout.margin = { l: 10, r: 10, t: 10, b: 10 };
  layout.scene = {
    xaxis: { zeroline: false, gridcolor: 'rgba(0,0,0,0.08)', tickfont: { size: 11 } },
    yaxis: { zeroline: false, gridcolor: 'rgba(0,0,0,0.08)', tickfont: { size: 11 } },
    zaxis: { zeroline: false, gridcolor: 'rgba(0,0,0,0.08)', tickfont: { size: 11 } },
    aspectmode: 'manual',
    aspectratio: { x: 1.1, y: 1.1, z: 0.7 },
    camera: { eye: { x: 1.7, y: 1.6, z: 1.3 }, up: { x: 0, y: 0, z: 1 } }
  };
  return {
    data: [{
      type: 'surface', x: xs, y: ys, z: z, showscale: false,
      colorscale: 'Viridis', opacity: 0.85,
      hovertemplate: 'x: %{x:.2f}<br>y: %{y:.2f}<br>' +
                     'Potential: %{z:.3f}<extra></extra>'
    }, {
      x: [M1[0], M2[0]], y: [M1[1], M2[1]],
      z: [0.15, 0.15], type: 'scatter3d', mode: 'markers+text',
      text: ['A', 'B'], textposition: 'top center',
      textfont: { size: 14, color: PF.INK },
      marker: {
        size: [11, 8], color: [PF.COLOR_HIGH, PF.COLOR_LOW],
        line: { width: 1, color: 'white' }
      },
      hoverinfo: 'skip', showlegend: false
    }],
    layout: layout
  };
}

function magnetToyFigure(sa, sb, traj, target) {
  var basins = PF.computeBasins(sa, sb);
  var data = [{
    type: 'heatmap', x: basins.xs, y: basins.ys, z: basins.z,
    showscale: false, zmin: -1, zmax: 1,
    // Must NOT be hoverinfo:'skip'. The heatmap is the only trace covering the
    // table, and 'skip' takes a trace out of hover *and click* detection, so a
    // real mouse click emitted no plotly_click and the ball never dropped.
    // magnet_toy_2d.py carries this hovertemplate; keep the two in step.
    hovertemplate: "<span style='font-size:11px'>click here to drop a ball at" +
      "<br>(x = %{x:.2f}, y = %{y:.2f})</span><extra></extra>",
    colorscale: [
      [0.0, PF.COLOR_B_SOFT], [0.5, PF.COLOR_B_SOFT],
      [0.5, PF.COLOR_A_SOFT], [1.0, PF.COLOR_A_SOFT]
    ]
  }];

  if (traj) {
    data.push({
      x: traj.xs, y: traj.ys, mode: 'lines',
      line: { color: PF.INK, width: 2 }, hoverinfo: 'skip', showlegend: false
    });
    data.push({
      x: [traj.xs[0]], y: [traj.ys[0]], mode: 'markers', showlegend: false,
      marker: { size: 11, symbol: 'x', color: PF.INK, line: { width: 2 } },
      hovertemplate: 'dropped here<extra></extra>'
    });
  }

  data.push({
    x: [PF.MAG_A[0]], y: [PF.MAG_A[1]], mode: 'markers+text',
    text: ['A'], textposition: 'top center', showlegend: false,
    textfont: { size: 14, color: PF.INK },
    marker: {
      size: 16 + 10 * sa, color: PF.COLOR_HIGH,
      line: { width: 2, color: 'white' }
    },
    hovertemplate: 'Magnet A, strength ' + sa.toFixed(2) + '<extra></extra>'
  });
  data.push({
    x: [PF.MAG_B[0]], y: [PF.MAG_B[1]], mode: 'markers+text',
    text: ['B'], textposition: 'top center', showlegend: false,
    textfont: { size: 14, color: PF.INK },
    marker: {
      size: 16 + 10 * sb, color: PF.COLOR_LOW,
      line: { width: 2, color: 'white' }
    },
    hovertemplate: 'Magnet B, strength ' + sb.toFixed(2) + '<extra></extra>'
  });

  // Framing matches make_magnet_toy_fig: equal unit scale anchored on x, so
  // the basin boundary is not distorted, with the axes left visible.
  var layout = PF.baseLayout();
  layout.height = 420;
  layout.margin = { l: 50, r: 20, t: 20, b: 50 };
  layout.xaxis = {
    title: 'x', range: [PF.X_MIN, PF.X_MAX],
    showgrid: false, zeroline: false,
    scaleanchor: 'y', scaleratio: 1,
    tickfont: { size: 11, color: '#6b6b6b' },
    title_font: { size: 12, color: '#6b6b6b' }
  };
  layout.yaxis = {
    title: 'y', range: [PF.Y_MIN, PF.Y_MAX],
    showgrid: false, zeroline: false,
    tickfont: { size: 11, color: '#6b6b6b' },
    title_font: { size: 12, color: '#6b6b6b' }
  };
  return { data: data, layout: layout };
}

var toyState = { x0: null, y0: null };

function updateToy(fromClick) {
  var sa = parseFloat(document.getElementById('magnet-a-strength').value);
  var sb = parseFloat(document.getElementById('magnet-b-strength').value);
  var traj = null, target = null, status;

  if (toyState.x0 !== null) {
    var r = PF.rollBall(toyState.x0, toyState.y0, sa, sb);
    traj = r; target = r.target;
    var steps = r.xs.length - 1;
    status = fromClick
      ? 'Dropped at (' + signed(toyState.x0, 2) + ', ' + signed(toyState.y0, 2) +
        ')  →  captured by Magnet ' + target + ' in ' + steps + ' steps.'
      : 'Same start (' + signed(toyState.x0, 2) + ', ' + signed(toyState.y0, 2) +
        '), new strengths  →  now captured by Magnet ' + target +
        ' in ' + steps + ' steps.';
  } else {
    status = 'Click anywhere on the table to drop a ball.';
  }

  var fig = magnetToyFigure(sa, sb, traj, target);
  Plotly.react('magnet-toy-graph', fig.data, fig.layout, PF.PCONF);
  document.getElementById('magnet-toy-status').textContent = status;
}

// -------------------------------------------------- 05: the convergence map
function loadMap(j) {
  if (mapCache[j]) return Promise.resolve(mapCache[j]);
  return new Promise(function (resolve, reject) {
    var img = new Image();
    img.onload = function () {
      var cv = document.createElement('canvas');
      cv.width = img.width; cv.height = img.height;
      var ctx = cv.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      var px = ctx.getImageData(0, 0, img.width, img.height).data;
      var nVm = img.width, nVa = img.height;
      // Plotly wants z[y][x] = z[Vm][Va]; the PNG is stored (Va rows, Vm cols).
      var z = [], absIter = [], basin = [];
      for (var vm = 0; vm < nVm; vm++) {
        var zr = new Array(nVa), ar = new Array(nVa), br = new Array(nVa);
        for (var va = 0; va < nVa; va++) {
          var v = px[(va * nVm + vm) * 4] - MAP.bias;
          if (v === -MAP.bias) { zr[va] = null; ar[va] = null; br[va] = ''; }
          else { zr[va] = v; ar[va] = Math.abs(v); br[va] = v >= 0 ? 'High' : 'Low'; }
        }
        z.push(zr); absIter.push(ar); basin.push(br);
      }
      mapCache[j] = { z: z, absIter: absIter, basin: basin };
      resolve(mapCache[j]);
    };
    img.onerror = function () { reject(new Error('map ' + j + ' failed to load')); };
    img.src = 'data/roc_' + String(j).padStart(3, '0') + '.png';
  });
}

function rocFigure(grid, j, trace) {
  var Z = MAP.Z[j];
  var gb = PF.admittance(Z.r, Z.x), G = gb[0], B = gb[1];
  var vmax = MAP.vmax;

  var data = [{
    type: 'heatmap', z: grid.z, x: MAP.Va_deg, y: MAP.Vm_range,
    text: grid.absIter, customdata: grid.basin,
    colorscale: PF.CUSTOM_COLORSCALE, zmin: -vmax, zmax: vmax,
    colorbar: {
      title: { text: 'Iterations<br>(+ HV / − LV)', font: { size: 13, color: PF.INK_SOFT } },
      tickfont: { size: 12, color: PF.INK_SOFT },
      thickness: 22, len: 0.92, ticks: 'outside', ticklen: 5,
      x: 1.02, xpad: 10, outlinewidth: 0
    },
    hovertemplate: 'Vₐ %{x:.1f}°  ·  Vₘ %{y:.3f} pu<br>' +
                   'Basin: %{customdata}  ·  Iter: %{text}<extra></extra>'
  }];

  var sol = PF.solutionPair(G, B);
  if (sol.exists) {
    [['high', PF.MAP_COLOR_HIGH, 'operational solution'],
     ['low', PF.MAP_COLOR_LOW, 'alternative solution']].forEach(function (t) {
      if (!sol[t[0]]) return;
      data.push({
        x: [wrapDeg(deg(sol[t[0]][1]))], y: [sol[t[0]][0]], mode: 'markers',
        name: t[2],
        marker: { size: 17, symbol: 'star', color: t[1], line: { width: 1.5, color: 'white' } },
        hovertemplate: '<b>' + t[2] + '</b><br>Vm ' + sol[t[0]][0].toFixed(4) +
                       ' pu<br>Va ' + signed(deg(sol[t[0]][1]), 2) + 'deg<extra></extra>'
      });
    });
  }

  if (trace && trace.length) {
    var vmMin = MAP.Vm_range[0], vmMax = MAP.Vm_range[MAP.Vm_range.length - 1];
    var vaMin = MAP.Va_deg[0], vaMax = MAP.Va_deg[MAP.Va_deg.length - 1];
    var tx = [], ty = [], inside = [];
    trace.forEach(function (p) {
      var d = wrapDeg(deg(p[1]));
      tx.push(d); ty.push(p[0]);
      inside.push(p[0] >= vmMin && p[0] <= vmMax && d >= vaMin && d <= vaMax);
    });
    if (inside.some(function (v) { return v; })) {
      data.push({
        x: tx, y: ty, mode: 'lines+markers', name: 'NR trace',
        line: { color: PF.INK, width: 2 },
        marker: { size: 6, color: PF.INK, line: { width: 1, color: 'white' } },
        hovertemplate: 'iterate<br>Vm %{y:.4f}<br>Va %{x:.2f}°<extra></extra>'
      });
      if (inside[0]) {
        data.push({
          x: [tx[0]], y: [ty[0]], mode: 'markers', name: 'Start',
          marker: { size: 14, symbol: 'x', color: PF.INK, line: { width: 2 } }
        });
      }
      var last = tx.length - 1;
      if (inside[last]) {
        data.push({
          x: [tx[last]], y: [ty[last]], mode: 'markers', name: 'End',
          marker: { size: 15, color: PF.ACCENT_WARM, line: { width: 2, color: 'white' } }
        });
      }
    }
  }

  var layout = PF.baseLayout();
  layout.height = 600;
  layout.margin = { l: 60, r: 104, t: 14, b: 96 };
  layout.uirevision = 'keep';
  layout.xaxis = {
    range: [MAP.Va_deg[0], MAP.Va_deg[MAP.Va_deg.length - 1]],
    title: 'V angle  [deg]', showgrid: true, gridcolor: PF.GRID_SOFT,
    zeroline: false, ticks: 'outside', ticklen: 4, tickcolor: PF.INK_MUTED,
    tickfont: { size: 12, color: PF.INK_SOFT },
    title_font: { size: 13, color: PF.INK_SOFT }
  };
  layout.yaxis = {
    range: [MAP.Vm_range[0], MAP.Vm_range[MAP.Vm_range.length - 1]],
    title: 'V magnitude  [pu]', showgrid: true, gridcolor: PF.GRID_SOFT,
    zeroline: false, ticks: 'outside', ticklen: 4, tickcolor: PF.INK_MUTED,
    tickfont: { size: 12, color: PF.INK_SOFT },
    title_font: { size: 13, color: PF.INK_SOFT }
  };
  // Below the axis title: a legend inside the axes would cover the basin
  // boundary and swallow the clicks this map exists to receive.
  layout.legend = {
    orientation: 'h', yanchor: 'top', y: -0.135, xanchor: 'center', x: 0.5,
    bgcolor: 'rgba(0,0,0,0)', font: { size: 11.5 }, itemsizing: 'constant'
  };
  return { data: data, layout: layout };
}

function onelineFigure(Vm, Va, G, B) {
  var nv = PF.normalizeSolution(Vm, Va);
  Vm = nv[0]; Va = nv[1];
  var flows = PF.computeFlows(Vm, Va, G, B);
  var x1 = 0.15, x2 = 0.85;
  var width = 4 + 6 * Math.min(1.0, Math.abs(flows.P12) / 3.0);

  var data = [
    {
      x: [x1], y: [0], mode: 'markers+text',
      marker: { size: 30, symbol: 'square', color: PF.INK, line: { width: 2, color: 'white' } },
      text: ['Bus 1<br><span style="font-size:11px;color:#7a7a7a">slack · 1∠0°</span>'],
      textposition: 'bottom center', showlegend: false,
      textfont: { size: 14, color: PF.INK },
      hovertemplate: 'Slack bus<extra></extra>'
    },
    {
      x: [x2], y: [0], mode: 'markers+text',
      marker: { size: 30, symbol: 'square', color: PF.INK, line: { width: 2, color: 'white' } },
      text: ['Bus 2<br><span style="font-size:11px;color:#7a7a7a">' +
             Vm.toFixed(3) + ' pu · ' + wrapDeg(deg(Va)).toFixed(1) + '°</span>'],
      textposition: 'bottom center', showlegend: false,
      textfont: { size: 14, color: PF.INK },
      hovertemplate: 'PQ bus<extra></extra>'
    }
  ];

  var layout = PF.baseLayout();
  layout.height = 186;
  layout.margin = { l: 10, r: 10, t: 10, b: 10 };
  layout.xaxis = { visible: false, range: [0, 1], fixedrange: true };
  layout.yaxis = { visible: false, range: [-0.42, 0.58], fixedrange: true };
  layout.showlegend = false;
  layout.shapes = [{
    type: 'line', x0: x1, y0: 0, x1: x2, y1: 0,
    line: { color: PF.INK, width: width }
  }];
  layout.annotations = [
    {
      x: 0.5, y: 0.80, xref: 'paper', yref: 'paper', showarrow: false,
      align: 'center', font: { size: 13, color: PF.INK },
      text: '<span style="font-family:JetBrains Mono,monospace;color:#1c1c1c">' +
            'P = ' + signed(flows.P12, 3) + '  ·  Q = ' + signed(flows.Q12, 3) +
            '</span><br><span style="font-size:10px;color:#7a7a7a">pu, bus 1 → bus 2</span>'
    }
  ];
  return { data: data, layout: layout };
}

function diagFigure(store) {
  var layout = PF.baseLayout();
  if (!store) {
    layout.height = 132;
    layout.margin = { l: 20, r: 20, t: 20, b: 20 };
    layout.xaxis = { visible: false };
    layout.yaxis = { visible: false };
    layout.annotations = [{
      x: 0.5, y: 0.5, xref: 'paper', yref: 'paper', xanchor: 'center',
      yanchor: 'middle', showarrow: false,
      text: '<span style="font-size:14px;color:#7a7a7a">' +
            'Click any starting point on the map above<br>' +
            'to see Newton–Raphson diagnostics here.</span>'
    }];
    return { data: [], layout: layout };
  }

  var k = store.vm.map(function (_, i) { return i; });
  var logMis = store.misN.map(function (v) { return Math.log10(Math.max(v, 1e-16)); });
  var logCond = store.cond.map(function (v) {
    return Math.log10(Math.max(isFinite(v) ? v : 1e16, 1));
  });

  function tr(y, name, color, axis) {
    return {
      x: k, y: y, name: name, mode: 'lines+markers',
      line: { width: 2.5, color: color },
      marker: { size: 6, color: color, line: { width: 1.5, color: 'white' } },
      xaxis: axis.x, yaxis: axis.y
    };
  }

  var data = [
    tr(logMis, 'log₁₀ ‖ΔP, ΔQ‖', PF.ACCENT, { x: 'x', y: 'y' }),
    tr(store.stepN, '‖ΔVₘ, ΔVₐ‖', PF.ACCENT_WARM, { x: 'x2', y: 'y2' }),
    tr(logCond, 'log₁₀ cond(J)', PF.ACCENT_MUTED, { x: 'x3', y: 'y3' })
  ];

  var ax = {
    gridcolor: PF.GRID_SOFT, gridwidth: 0.5,
    tickfont: { size: 11, color: PF.INK_SOFT },
    title_font: { size: 12, color: PF.INK_SOFT },
    ticks: 'outside', ticklen: 4, tickcolor: PF.INK_MUTED
  };
  function withAx(extra) { return Object.assign({}, ax, extra); }

  layout.height = 520;
  layout.margin = { l: 60, r: 20, t: 40, b: 70 };
  layout.showlegend = false;
  layout.hovermode = 'x unified';
  layout.grid = { rows: 3, columns: 1, pattern: 'independent' };
  layout.xaxis = withAx({ domain: [0, 1], anchor: 'y', showticklabels: false });
  layout.yaxis = withAx({ domain: [0.70, 1.0], anchor: 'x' });
  layout.xaxis2 = withAx({ domain: [0, 1], anchor: 'y2', showticklabels: false });
  layout.yaxis2 = withAx({ domain: [0.37, 0.65], anchor: 'x2' });
  layout.xaxis3 = withAx({ domain: [0, 1], anchor: 'y3', title: 'NR iteration' });
  layout.yaxis3 = withAx({ domain: [0.0, 0.30], anchor: 'x3', title: 'log₁₀' });
  layout.annotations = [
    ['Power mismatch  ·  ‖ΔP, ΔQ‖  (log)', 1.0],
    ['Newton step size  ·  ‖ΔVₘ, ΔVₐ‖', 0.65],
    ['Jacobian conditioning  ·  cond(J)  (log)', 0.30]
  ].map(function (t) {
    return {
      x: 0, y: t[1], xref: 'paper', yref: 'paper', xanchor: 'left',
      yanchor: 'bottom', showarrow: false, text: t[0],
      font: { size: 12, color: PF.INK_SOFT }
    };
  });
  return { data: data, layout: layout };
}

function setVerdict(text, cls) {
  var el = document.getElementById('solution-verdict');
  el.textContent = text;
  el.className = cls;
}

function runFromClick(vm0, vaDeg) {
  var Z = MAP.Z[currentZ];
  var gb = PF.admittance(Z.r, Z.x), G = gb[0], B = gb[1];
  var out = PF.honestNRTrace(vm0, vaDeg * Math.PI / 180, G, B);
  var end = out.trace[out.trace.length - 1];
  var nv = PF.normalizeSolution(end[0], end[1]);
  var which = out.ok ? PF.classifyEndpoint(nv[0], nv[1], G, B) : null;
  var iters = out.trace.length - 1;

  if (which === 'high') {
    setVerdict('Converged to the OPERATIONAL solution: ' + nv[0].toFixed(4) +
      ' pu at ' + signed(deg(nv[1]), 2) + '°, in ' + iters + ' iterations.',
      'verdict verdict--high');
  } else if (which === 'low') {
    setVerdict('Converged to the ALTERNATIVE solution: ' + nv[0].toFixed(4) +
      ' pu at ' + signed(deg(nv[1]), 2) + '°. Valid mathematically, ' +
      'unusable operationally.', 'verdict verdict--low');
  } else if (out.ok) {
    setVerdict('Converged to ' + nv[0].toFixed(4) + ' pu at ' +
      signed(deg(nv[1]), 2) + '°, which matches neither closed-form ' +
      'solution.', 'verdict verdict--odd');
  } else {
    setVerdict('Did not converge within ' + iters + ' iterations. This start ' +
      'has no answer to give.', 'verdict verdict--fail');
  }

  var lines = [
    'Initial guess  →  Vm = ' + vm0.toFixed(4) + ',  Va = ' + wrapDeg(vaDeg).toFixed(2) + '°',
    'Convergence    →  ' + (out.ok ? 'SUCCESS' : 'FAIL'),
    'Solution found →  ' + (which || (out.ok ? 'none matched' : 'n/a')),
    'Iterations     →  ' + iters,
    '',
    '  step       Vm           Va°',
    '  ────  ───────────  ───────────'
  ];
  out.trace.forEach(function (p, i) {
    lines.push('  ' + String(i).padStart(3) + '   ' +
      p[0].toFixed(6).padStart(10) + '   ' +
      wrapDeg(deg(p[1])).toFixed(4).padStart(10));
  });
  if (out.trace[out.trace.length - 1][0] < 0) {
    lines.push('', 'Note: the raw endpoint has a negative magnitude. That is the',
      'same operating point written as (-Vm, Va + 180°); normalized',
      'it is ' + nv[0].toFixed(6) + ' pu at ' + signed(deg(nv[1]), 4) + '°.');
  }
  document.getElementById('trace-output').textContent = lines.join('\n');

  traceStore = PF.traceDiagnostics(out.trace, G, B);
  return out.trace;
}

function updateSection05(trace) {
  var Z = MAP.Z[currentZ];
  var gb = PF.admittance(Z.r, Z.x), G = gb[0], B = gb[1];

  document.getElementById('roc-z-readout').textContent =
    (currentZ + 1) + ' / ' + MAP.n + '   ·   Z = ' +
    Z.r.toExponential(1) + ' + j' + Z.x.toFixed(4) + ' pu   ·   B = ' +
    signed(B, 3);

  var vm, va;
  if (traceStore) {
    vm = traceStore.vm[traceStore.vm.length - 1];
    va = traceStore.va[traceStore.va.length - 1];
  } else {
    var def = PF.honestNRTrace(1.0, 0.0, G, B);
    var e = def.trace[def.trace.length - 1];
    vm = e[0]; va = e[1];
  }
  var ol = onelineFigure(vm, va, G, B);
  Plotly.react('oneline-graph', ol.data, ol.layout, PF.PCONF);

  var dg = diagFigure(traceStore);
  Plotly.react('diag-graph', dg.data, dg.layout, PF.PCONF);

  return loadMap(currentZ).then(function (grid) {
    // Past a certain reactance the discriminant is negative, so no solution
    // exists at any voltage and nothing converged anywhere on the grid. That
    // is 212 of the 1000 source impedances. Without a word it just looks like
    // a blank map, so say what it is.
    if (!traceStore && !PF.solutionPair(G, B).exists) {
      setVerdict('No solution exists at this impedance: the line cannot carry ' +
        'the specified power at any voltage, so no starting point converges. ' +
        'This is the region past the nose in section 03.',
        'verdict verdict--odd');
    }
    var fig = rocFigure(grid, currentZ, trace);
    return Plotly.react('roc-graph', fig.data, fig.layout, PF.PCONF);
  });
}

// ------------------------------------------------------------------- boot
function boot() {
  renderProse();

  // 02
  var tz = document.getElementById('tut-z-slider');
  tz.max = String(Z_TUT.length - 1);
  tz.addEventListener('input', updateSection02);
  updateSection02();

  // 03
  var nz = document.getElementById('nose-z-slider');
  nz.max = String(Z_TUT.length - 1);
  nz.addEventListener('input', updateSection03);
  document.getElementById('nose-lambda-slider').addEventListener('input', updateSection03);
  updateSection03();

  // 04
  var m3 = magnet3dFigure();
  Plotly.newPlot('magnet-3d-graph', m3.data, m3.layout,
                 { displaylogo: false, responsive: true });
  ['magnet-a-strength', 'magnet-b-strength'].forEach(function (id) {
    document.getElementById(id).addEventListener('input', function () { updateToy(false); });
  });
  updateToy(false);
  document.getElementById('magnet-toy-graph').on('plotly_click', function (ev) {
    if (!ev.points || !ev.points.length) return;
    toyState.x0 = ev.points[0].x;
    toyState.y0 = ev.points[0].y;
    updateToy(true);
  });

  // 05
  fetch('data/manifest.json').then(function (r) { return r.json(); }).then(function (m) {
    MAP = m;
    var zs = document.getElementById('z-slider');
    zs.max = String(MAP.n - 1);
    zs.addEventListener('input', function () {
      currentZ = parseInt(zs.value, 10);
      updateSection05(null);
    });
    document.getElementById('clear-btn').addEventListener('click', function () {
      traceStore = null;
      document.getElementById('trace-output').textContent = '';
      setVerdict('No run yet.', 'verdict verdict--idle');
      updateSection05(null);
    });
    return updateSection05(null);
  }).then(function () {
    document.getElementById('roc-graph').on('plotly_click', function (ev) {
      if (!ev.points || !ev.points.length) return;
      var p = ev.points[0];
      var trace = runFromClick(p.y, p.x);
      updateSection05(trace);
    });
  }).catch(function (err) {
    document.getElementById('solution-verdict').textContent =
      'Could not load the convergence map: ' + err.message;
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
