import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from solver import honest_NR_trace
from roc_data_loader import load_data
from magnet_viz import make_magnet_fig_3d

from magnet_toy_2d import make_magnet_toy_fig, roll_ball
from power_flow_solutions import (
    admittance, solution_pair, solution_metrics, nose_curve, loading_limit,
    classify_endpoint, normalize_solution,
)


# ==============================
# Tutorial impedances
#
# Sections 01-04 teach the alternate-solution story from closed form, so they
# use this self-contained ladder of line impedances and work with no data file
# present. Only the convergence map in section 05 needs the precomputed .npz.
# ==============================
Z_TUTORIAL = [
    0.010 + 0.10j,
    0.015 + 0.15j,
    0.020 + 0.20j,
    0.030 + 0.25j,
    0.040 + 0.30j,
    0.060 + 0.35j,
    0.080 + 0.42j,
    0.100 + 0.50j,
]


# ==============================
# Data
#
# The ROC map is precomputed and gitignored. Rather than crashing at import
# when it is absent, the app drops the map and keeps the rest of the tutorial
# working -- the closed-form sections need nothing but numpy.
# ==============================
try:
    Vm_range, Va_range, Z_values, Z_list, All_High, All_Low = load_data()
    HAVE_ROC_DATA = True
    ROC_DATA_ERROR = ""
except Exception as exc:                                    # noqa: BLE001
    HAVE_ROC_DATA = False
    ROC_DATA_ERROR = f"{type(exc).__name__}: {exc}"
    Vm_range = np.linspace(0.05, 1.50, 2)
    Va_range = np.deg2rad(np.linspace(-180.0, 180.0, 2))
    Z_values, Z_list = [], list(Z_TUTORIAL)
    All_High, All_Low = [], []

Va_deg = np.rad2deg(Va_range)

# ==============================
# Plot palette (kept here because it goes into Plotly, not CSS)
# ==============================
INK = "#1c1c1c"
INK_SOFT = "#4a4a4a"
INK_MUTED = "#7a7a7a"
GRID_SOFT = "rgba(28, 28, 28, 0.06)"
ACCENT = "#1F4E79"        # navy - UI and structural plot elements
ACCENT_WARM = "#E07B39"   # muted orange - secondary highlight
ACCENT_MUTED = "#7F7F7F"  # gray - tertiary series

# The convergence map keeps its original purple-to-orange scale. It is the
# centrepiece figure and is deliberately exempt from the blue/red palette used
# by the other plots. The sign of `combined_map` carries basin identity, so
# position 0.0 is the alternative solution and 1.0 the operational one, with
# magnitude standing for iteration count.
CUSTOM_COLORSCALE = [
    [0.00, "#4B0082"],
    [0.20, "#6A4C93"],
    [0.35, "#9F86C0"],
    [0.50, "#E0D4A3"],
    [0.65, "#F6AE2D"],
    [0.80, "#F26419"],
    [1.00, "#B23A00"],
]

# Solution markers drawn *on* the convergence map, matched to that map's own
# scale rather than to COLOR_HIGH / COLOR_LOW, so section 05 reads as one
# figure. Everything outside the map uses the blue/red pair below.
MAP_COLOR_HIGH = "#F26419"   # orange - operational, on the map
MAP_COLOR_LOW = "#6A4C93"    # purple - alternative, on the map

# ==============================
# Layout sizing (used by Plotly figures only; page layout is in CSS)
# ==============================
# The lab columns are fractional (1fr / 2fr in CSS), so the figures take their
# width from the column and only their height is pinned here.
ROC_H = 600

# ==============================
# Model constants
# ==============================
V_SLACK = 1.0
P_SPEC = -2.0
Q_SPEC = -1.0


# ==============================
# Numerical helpers
# ==============================
def wrap_deg(a):
    return ((np.asarray(a) + 180.0) % 360.0) - 180.0


def rad_to_wrapped_deg(a):
    return wrap_deg(np.rad2deg(a))


def combined_map(z_idx: int) -> np.ndarray:
    high = np.array(All_High[z_idx].filled(np.nan), dtype=float)
    low = np.array(All_Low[z_idx].filled(np.nan), dtype=float)
    out = np.full_like(high, np.nan, dtype=float)
    mh = ~np.isnan(high)
    ml = ~np.isnan(low)
    out[mh] = high[mh]
    out[ml] = -low[ml]
    return out


def power_mismatch(Vm, Va, G, B):
    P = Vm * V_SLACK * (G * np.cos(Va) + B * np.sin(Va)) - Vm**2 * G
    Q = Vm * V_SLACK * (G * np.sin(Va) - B * np.cos(Va)) + Vm**2 * B
    return np.array([P_SPEC - P, Q_SPEC - Q])


def jacobian(Vm, Va, G, B):
    dP_dVm = V_SLACK * (G * np.cos(Va) + B * np.sin(Va)) - 2 * Vm * G
    dP_dVa = -Vm * V_SLACK * (G * np.sin(Va) - B * np.cos(Va))
    dQ_dVm = V_SLACK * (G * np.sin(Va) - B * np.cos(Va)) + 2 * Vm * B
    dQ_dVa = Vm * V_SLACK * (G * np.cos(Va) + B * np.sin(Va))
    return np.array([[dP_dVm, dP_dVa], [dQ_dVm, dQ_dVa]])


def compute_trace_diagnostics(trace_points, G, B):
    n = len(trace_points)
    vm = np.array([v for v, _ in trace_points], dtype=float)
    va = np.array([a for _, a in trace_points], dtype=float)

    misN = np.empty(n)
    stepN = np.zeros(n)
    cond = np.empty(n)
    for i in range(n):
        misN[i] = float(np.linalg.norm(power_mismatch(vm[i], va[i], G, B)))
        try:
            cond[i] = float(np.linalg.cond(jacobian(vm[i], va[i], G, B)))
        except Exception:
            cond[i] = np.inf
        if i > 0:
            stepN[i] = float(np.hypot(vm[i] - vm[i - 1], va[i] - va[i - 1]))

    return {
        "vm": vm.tolist(),
        "va": va.tolist(),
        "misN": misN.tolist(),
        "stepN": stepN.tolist(),
        "cond": cond.tolist(),
    }


def compute_flows(Vm, Va, G, B):
    V1 = 1.0 + 0j
    V2 = Vm * (np.cos(Va) + 1j * np.sin(Va))
    y = G + 1j * B
    I12 = (V1 - V2) * y
    S12 = V1 * np.conj(I12)
    I21 = (V2 - V1) * y
    S21 = V2 * np.conj(I21)
    return {
        "P12": float(np.real(S12)),
        "Q12": float(np.imag(S12)),
        "P21": float(np.real(S21)),
        "Q21": float(np.imag(S21)),
    }


# ==============================
# Plotly figure builders
# (CSS handles container styling; these only configure the plot itself)
# ==============================
PLOT_LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color=INK, size=14),
)


def make_missing_data_fig(height=600):
    """Stand-in for the ROC map when the precomputed .npz is absent."""
    fig = go.Figure()
    fig.add_annotation(
        text=(
            "<span style='font-size:15px;color:#4a4a4a'>"
            "<b>Convergence map unavailable</b></span>"
            "<br><br><span style='font-size:13px;color:#7a7a7a'>"
            "This section needs the precomputed grid at"
            "<br><b>data/roc_data_with_masks.npz</b>, which is not in the "
            "repository.<br><br>"
            "Everything above runs from closed form and needs no data file."
            "</span>"
        ),
        x=0.5, y=0.5, xref="paper", yref="paper",
        xanchor="center", yanchor="middle", showarrow=False, align="center",
    )
    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        height=height, hovermode=False,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


def make_roc_fig(z_idx, trace_points=None):
    if not HAVE_ROC_DATA:
        return make_missing_data_fig(ROC_H)

    Z = Z_list[z_idx]
    z = combined_map(z_idx)
    finite = z[np.isfinite(z)]
    vmax = max(int(np.ceil(np.nanmax(np.abs(finite)))) if finite.size else 1, 1)

    z_plot = z.T
    abs_iter = np.where(np.isfinite(z_plot), np.abs(z_plot), np.nan)
    basin = np.empty_like(z_plot, dtype=object)
    basin[z_plot >= 0] = "High"
    basin[z_plot < 0] = "Low"
    basin[~np.isfinite(z_plot)] = ""

    tick_vals = list(range(
        int(np.floor(-vmax / 5) * 5),
        int(np.ceil(vmax / 5) * 5) + 1,
        5,
    ))

    heat = go.Heatmap(
        z=z_plot, x=Va_deg, y=Vm_range,
        text=abs_iter, customdata=basin,
        colorscale=CUSTOM_COLORSCALE,
        zmin=-vmax, zmax=vmax,
        colorbar=dict(
            title=dict(
                text="Iterations<br>(+ HV / − LV)",
                font=dict(size=13, color=INK_SOFT),
            ),
            tickfont=dict(size=12, color=INK_SOFT),
            tickmode="array",
            tickvals=tick_vals,
            ticktext=[str(v) for v in tick_vals],
            thickness=22,
            len=0.92,
            ticks="outside",
            ticklen=5,
            x=1.02,
            xpad=10,
            outlinewidth=0,
        ),
        hovertemplate=(
            "Vₐ %{x:.1f}°  ·  Vₘ %{y:.3f} pu<br>"
            "Basin: %{customdata}  ·  Iter: %{text:.0f}<extra></extra>"
        ),
    )

    fig = go.Figure([heat])

    # Mark where the two exact solutions actually are. The heatmap colors say
    # *which* solution each start reaches; these markers say where those two
    # solutions live, so the basins can be read as "pulling toward" them.
    G_z, B_z = admittance(Z)
    sol = solution_pair(G_z, B_z)
    if sol["exists"]:
        for key, color, label in (
            ("high", MAP_COLOR_HIGH, "operational solution"),
            ("low", MAP_COLOR_LOW, "alternative solution"),
        ):
            if sol[key] is None:
                continue
            vm_s, va_s = sol[key]
            fig.add_trace(go.Scatter(
                x=[wrap_deg(np.rad2deg(va_s))], y=[vm_s],
                mode="markers",
                marker=dict(size=17, symbol="star", color=color,
                            line=dict(width=1.5, color="white")),
                name=label,
                hovertemplate=(f"<b>{label}</b><br>"
                               f"Vm {vm_s:.4f} pu<br>"
                               f"Va {np.rad2deg(va_s):+.2f}deg<extra></extra>"),
            ))

    if trace_points:
        vm_raw = np.array([p[0] for p in trace_points], dtype=float)
        va_d = wrap_deg(np.rad2deg([p[1] for p in trace_points]))
        vm_min, vm_max = float(np.min(Vm_range)), float(np.max(Vm_range))
        va_min, va_max = float(np.min(Va_deg)), float(np.max(Va_deg))
        inside = (vm_raw >= vm_min) & (vm_raw <= vm_max) & \
                 (va_d >= va_min) & (va_d <= va_max)
        if np.any(inside):
            vm_v = vm_raw[inside]
            va_v = va_d[inside]
            fig.add_trace(go.Scatter(
                x=va_v, y=vm_v,
                mode="lines+markers",
                line=dict(width=2.5, color="#1c1c1c"),
                marker=dict(size=7, color="#1c1c1c",
                            line=dict(width=1.5, color="white")),
                name="NR trace",
            ))
            if inside[0]:
                fig.add_trace(go.Scatter(
                    x=[va_v[0]], y=[vm_v[0]],
                    mode="markers",
                    marker=dict(size=14, symbol="x", color="#1c1c1c",
                                line=dict(width=2)),
                    name="Start",
                ))
            if inside[-1]:
                fig.add_trace(go.Scatter(
                    x=[va_v[-1]], y=[vm_v[-1]],
                    mode="markers",
                    marker=dict(size=15, color=ACCENT_WARM,
                                line=dict(width=2, color="white")),
                    name="End",
                ))

    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        xaxis_title="V angle  [deg]",
        yaxis_title="V magnitude  [pu]",
        margin=dict(l=60, r=104, t=14, b=96),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.135,
            xanchor="center", x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5),
            itemsizing="constant",
        ),
        hoverlabel=dict(
            bgcolor="white", bordercolor=INK_SOFT,
            font=dict(family="JetBrains Mono, monospace",
                      size=12, color=INK),
        ),
        uirevision="keep",
        autosize=True, height=ROC_H,
    )
    fig.update_xaxes(
        range=[float(np.min(Va_deg)), float(np.max(Va_deg))],
        showgrid=True, gridcolor=GRID_SOFT, gridwidth=0.5,
        zeroline=False,
        tickfont=dict(size=12, color=INK_SOFT),
        title_font=dict(size=13, color=INK_SOFT),
        ticks="outside", ticklen=4, tickcolor=INK_MUTED,
    )
    fig.update_yaxes(
        range=[float(np.min(Vm_range)), float(np.max(Vm_range))],
        showgrid=True, gridcolor=GRID_SOFT, gridwidth=0.5,
        zeroline=False,
        tickfont=dict(size=12, color=INK_SOFT),
        title_font=dict(size=13, color=INK_SOFT),
        ticks="outside", ticklen=4, tickcolor=INK_MUTED,
    )
    return fig


def make_oneline_figure(Vm, Va, G, B):
    # NR frequently converges to the (-Vm, Va + pi) form of a solution, and
    # its angle can wind through several turns. Same physical point, but it
    # would print as "-0.390 pu" and "-797 deg" if shown raw.
    Vm, Va = normalize_solution(Vm, Va)
    flows = compute_flows(Vm, Va, G, B)
    P12 = flows["P12"]
    x1, y1 = 0.15, 0.0
    x2, y2 = 0.85, 0.0
    width = 4 + 6 * min(1.0, abs(P12) / 3.0)

    fig = go.Figure()

    # line first so markers sit on top
    fig.add_shape(
        type="line",
        x0=x1, y0=y1, x1=x2, y1=y2,
        line=dict(color=ACCENT, width=width),
    )

    # arrow indicating flow direction
    if P12 >= 0:
        ax, ay, bx, by = x1 + 0.15, y1, x2 - 0.15, y2
    else:
        ax, ay, bx, by = x2 - 0.15, y2, x1 + 0.15, y1
    fig.add_annotation(
        x=bx, y=by, ax=ax, ay=ay,
        showarrow=True, arrowhead=3, arrowsize=1.2,
        arrowwidth=max(2, width - 2),
        arrowcolor=ACCENT_WARM,
    )

    # Bus 1, slack
    fig.add_trace(go.Scatter(
        x=[x1], y=[y1],
        mode="markers+text",
        marker=dict(size=30, symbol="square", color=ACCENT,
                    line=dict(width=2, color="white")),
        text=["Bus 1<br><span style='font-size:11px;color:#7a7a7a'>slack · 1∠0°</span>"],
        textposition="bottom center",
        textfont=dict(size=14, color=INK,
                      family="Inter, system-ui, sans-serif"),
        hovertemplate="Slack bus<extra></extra>",
        name="Bus 1", showlegend=False,
    ))

    # Bus 2, PQ
    fig.add_trace(go.Scatter(
        x=[x2], y=[y2],
        mode="markers+text",
        marker=dict(size=30, symbol="square", color=ACCENT_WARM,
                    line=dict(width=2, color="white")),
        text=[
            f"Bus 2<br><span style='font-size:11px;color:#7a7a7a'>"
            f"{Vm:.3f} pu · {wrap_deg(np.rad2deg(Va)):.1f}°</span>"
        ],
        textposition="bottom center",
        textfont=dict(size=14, color=INK,
                      family="Inter, system-ui, sans-serif"),
        hovertemplate="PQ bus<extra></extra>",
        name="Bus 2", showlegend=False,
    ))

    fig.add_annotation(
        x=0.5, y=0.80, xref="paper", yref="paper",
        text=(
            f"<span style='font-family:JetBrains Mono,monospace;"
            f"color:#1c1c1c'>P = {flows['P12']:+.3f}  ·  "
            f"Q = {flows['Q12']:+.3f}</span>"
            f"<br><span style='font-size:10px;color:#7a7a7a'>pu, bus 1 → bus 2</span>"
        ),
        showarrow=False, align="center",
        font=dict(size=13, color=INK),
    )

    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        autosize=True, height=186,
        xaxis=dict(visible=False, range=[0, 1], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.42, 0.58], fixedrange=True),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    return fig


COLOR_HIGH = "#1F77B4"    # blue - operational, high-voltage solution
COLOR_LOW = "#C62828"     # red  - alternative, low-voltage solution


def make_phasor_figure(Z):
    """
    Both solutions drawn as voltage phasors, on one dial.

    This is the picture that makes "two answers" concrete: one slack phasor,
    and two candidate bus-2 phasors that are each an exact solution of the
    same equations. The low-voltage one is visibly short and swung far round
    -- which is precisely why it needs so much more current.
    """
    G, B = admittance(Z)
    sol = solution_pair(G, B)

    fig = go.Figure()

    if not sol["exists"]:
        fig.add_annotation(
            text=("<span style='font-size:14px;color:#7a7a7a'>"
                  "No solution exists at this impedance.<br>"
                  "The line is too weak to carry the specified power.</span>"),
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        fig.update_layout(**PLOT_LAYOUT_DEFAULTS, height=380,
                          xaxis=dict(visible=False), yaxis=dict(visible=False),
                          margin=dict(l=20, r=20, t=20, b=20))
        return fig

    def phasor(Vm, Va, color, label, dash=None):
        x, y = Vm * np.cos(Va), Vm * np.sin(Va)
        fig.add_trace(go.Scatter(
            x=[0, x], y=[0, y], mode="lines",
            line=dict(width=3.5, color=color, dash=dash),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers",
            marker=dict(size=13, color=color,
                        line=dict(width=2, color="white")),
            name=label,
            hovertemplate=(f"{label}<br>Vm %{{customdata[0]:.4f}} pu"
                           f"<br>Va %{{customdata[1]:+.2f}}deg<extra></extra>"),
            customdata=[[Vm, np.rad2deg(Va)]],
            showlegend=True,
        ))

    # Unit circle for scale reference
    th = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(
        x=np.cos(th), y=np.sin(th), mode="lines",
        line=dict(width=1, color="rgba(28,28,28,0.15)", dash="dot"),
        hoverinfo="skip", showlegend=False,
    ))

    phasor(1.0, 0.0, INK, "V₁ slack (1∠0°)")
    phasor(*sol["high"], COLOR_HIGH, "V₂ operational (high)")
    phasor(*sol["low"], COLOR_LOW, "V₂ alternative (low)")

    lim = max(1.25, sol["high"][0] * 1.15)
    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        height=380,
        margin=dict(l=40, r=20, t=20, b=40),
        xaxis=dict(range=[-lim, lim], title="real [pu]", zeroline=True,
                   zerolinecolor=GRID_SOFT, showgrid=True,
                   gridcolor=GRID_SOFT, scaleanchor="y", scaleratio=1,
                   tickfont=dict(size=11, color=INK_SOFT)),
        yaxis=dict(range=[-lim, lim], title="imag [pu]", zeroline=True,
                   zerolinecolor=GRID_SOFT, showgrid=True,
                   gridcolor=GRID_SOFT,
                   tickfont=dict(size=11, color=INK_SOFT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="center", x=0.5, font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def make_nose_figure(Z, lam_now=1.0):
    """
    The PV / nose curve: both solution branches against loading.

    The upper branch is the operational solution, the lower one the
    alternative. Following either toward the nose shows them approaching each
    other until they meet and vanish together. That collision *is* voltage
    collapse -- not the voltage falling to zero, but the two answers running
    out of room to be different.
    """
    G, B = admittance(Z)
    lam, vm_high, vm_low, lam_max = nose_curve(G, B)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=lam, y=vm_high, mode="lines", name="operational (high V)",
        line=dict(width=3, color=COLOR_HIGH),
        hovertemplate="load ×%{x:.3f}<br>Vm %{y:.4f} pu<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=lam, y=vm_low, mode="lines", name="alternative (low V)",
        line=dict(width=3, color=COLOR_LOW),
        hovertemplate="load ×%{x:.3f}<br>Vm %{y:.4f} pu<extra></extra>",
    ))

    # The nose itself
    finite = np.isfinite(vm_high)
    if np.any(finite):
        x_nose = float(lam[finite][-1])
        y_nose = float(vm_high[finite][-1])
        fig.add_trace(go.Scatter(
            x=[x_nose], y=[y_nose], mode="markers+text",
            marker=dict(size=13, color=INK, symbol="circle",
                        line=dict(width=2, color="white")),
            text=["  collapse"], textposition="middle right",
            textfont=dict(size=11, color=INK_SOFT),
            name="collapse point",
            hovertemplate=(f"Both solutions meet here<br>"
                           f"load ×{x_nose:.4f}<extra></extra>"),
            showlegend=False,
        ))

    # Where we are now
    sol_now = solution_pair(G, B, lam_now * P_SPEC, lam_now * Q_SPEC)
    if sol_now["exists"]:
        fig.add_trace(go.Scatter(
            x=[lam_now, lam_now],
            y=[sol_now["high"][0], sol_now["low"][0]],
            mode="markers",
            marker=dict(size=11, color=[COLOR_HIGH, COLOR_LOW],
                        symbol="diamond",
                        line=dict(width=2, color="white")),
            name="current loading", showlegend=False,
            hovertemplate="load ×%{x:.3f}<br>Vm %{y:.4f} pu<extra></extra>",
        ))
        fig.add_shape(type="line", x0=lam_now, x1=lam_now,
                      y0=0, y1=sol_now["high"][0],
                      line=dict(color=INK_MUTED, width=1, dash="dot"))

    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        height=400,
        margin=dict(l=60, r=20, t=20, b=55),
        xaxis=dict(title="loading multiplier  λ  (×  specified P, Q)",
                   showgrid=True, gridcolor=GRID_SOFT, zeroline=False,
                   tickfont=dict(size=11, color=INK_SOFT),
                   title_font=dict(size=12, color=INK_SOFT)),
        yaxis=dict(title="V₂ magnitude  [pu]", rangemode="tozero",
                   showgrid=True, gridcolor=GRID_SOFT, zeroline=False,
                   tickfont=dict(size=11, color=INK_SOFT),
                   title_font=dict(size=12, color=INK_SOFT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="center", x=0.5, font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    return fig


def make_solution_table(Z):
    """
    Side-by-side numbers for the two solutions.

    An HTML table rather than a Plotly one: it is text, it should be
    selectable, and CSS already styles the rest of the page.
    """
    G, B = admittance(Z)
    sol = solution_pair(G, B)

    if not sol["exists"]:
        return html.P(
            "No solution exists at this impedance. The line cannot carry "
            "the specified power at any voltage.",
            className="solution-empty",
        )

    hi = solution_metrics(*sol["high"], G, B)
    lo = solution_metrics(*sol["low"], G, B)

    moved = abs(P_SPEC)          # real power pushed through the line, pu

    rows = [
        ("Voltage magnitude V₂", f"{hi['Vm']:.4f} pu", f"{lo['Vm']:.4f} pu"),
        ("Voltage angle ∠V₂", f"{np.rad2deg(hi['Va']):+.2f}°",
         f"{np.rad2deg(lo['Va']):+.2f}°"),
        ("Line current |I|", f"{hi['I_mag']:.3f} pu", f"{lo['I_mag']:.3f} pu"),
        ("Real power lost in line", f"{hi['loss']:.4f} pu",
         f"{lo['loss']:.4f} pu"),
        ("Lost as share of power moved", f"{100 * hi['loss'] / moved:.1f}%",
         f"{100 * lo['loss'] / moved:.0f}%"),
    ]

    ratio = lo["I_mag"] / hi["I_mag"] if hi["I_mag"] > 0 else float("nan")
    loss_ratio = lo["loss"] / hi["loss"] if hi["loss"] > 0 else float("nan")

    return html.Div(
        [
            html.Table(
                [
                    html.Thead(html.Tr([
                        html.Th(""),
                        html.Th("Operational", className="col-high"),
                        html.Th("Alternative", className="col-low"),
                    ])),
                    html.Tbody([
                        html.Tr([
                            html.Td(label),
                            html.Td(a, className="num col-high"),
                            html.Td(b, className="num col-low"),
                        ]) for label, a, b in rows
                    ]),
                ],
                className="solution-table",
            ),
            html.P(
                f"Both columns solve the same equations exactly, and both move "
                f"the same {moved:.1f} pu through the line. The alternative "
                f"solution does it with {ratio:.1f}× the current, so the line "
                f"itself burns {loss_ratio:.0f}× as much power getting it "
                f"there.",
                className="solution-note",
            ),
        ]
    )


def make_diag_figure(store):
    has_data = bool(store and store.get("misN"))

    if not has_data:
        fig = go.Figure()
        fig.add_annotation(
            text=(
                "<span style='font-size:14px;color:#7a7a7a'>"
                "Click any starting point on the map above"
                "<br>to see Newton–Raphson diagnostics here.</span>"
            ),
            x=0.5, y=0.5, xref="paper", yref="paper",
            xanchor="center", yanchor="middle",
            showarrow=False,
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(
            **PLOT_LAYOUT_DEFAULTS,
            margin=dict(l=20, r=20, t=20, b=20),
            height=132, hovermode=False,
        )
        return fig

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.18,
        row_heights=[0.33, 0.33, 0.34],
        subplot_titles=(
            "Power mismatch  ·  ‖ΔP, ΔQ‖  (log)",
            "Newton step size  ·  ‖ΔVₘ, ΔVₐ‖",
            "Jacobian conditioning  ·  cond(J)  (log)",
        ),
    )

    # Style the subplot titles via the layout's annotations
    for a in fig["layout"]["annotations"]:
        a.font = dict(family="Fraunces, serif", color=INK, size=14)
        a.x = 0.0
        a.xanchor = "left"
        a.yshift = 12

    k = np.arange(len(store["misN"]))
    log_mis = np.log10(np.maximum(np.array(store["misN"], dtype=float), 1e-16))
    stepN = np.array(store["stepN"], dtype=float)
    log_cond = np.log10(np.maximum(np.array(store["cond"], dtype=float), 1.0))

    def _trace(y, name, color):
        return go.Scatter(
            x=k, y=y, name=name,
            mode="lines+markers",
            line=dict(width=2.5, color=color),
            marker=dict(size=6, color=color,
                        line=dict(width=1.5, color="white")),
        )

    fig.add_trace(_trace(log_mis, "log₁₀ ‖ΔP, ΔQ‖", ACCENT), row=1, col=1)
    fig.add_trace(_trace(stepN, "‖ΔVₘ, ΔVₐ‖", ACCENT_WARM), row=2, col=1)
    fig.add_trace(_trace(log_cond, "log₁₀ cond(J)", ACCENT_MUTED), row=3, col=1)

    axis_kwargs = dict(
        gridcolor=GRID_SOFT, gridwidth=0.5,
        tickfont=dict(size=11, color=INK_SOFT),
        title_font=dict(size=12, color=INK_SOFT),
        ticks="outside", ticklen=4, tickcolor=INK_MUTED,
    )
    fig.update_yaxes(title_text="log₁₀", row=1, col=1, **axis_kwargs)
    fig.update_yaxes(title_text="step", zeroline=True,
                     zerolinewidth=0.5, zerolinecolor=GRID_SOFT,
                     row=2, col=1, **axis_kwargs)
    fig.update_yaxes(title_text="log₁₀", row=3, col=1, **axis_kwargs)
    fig.update_xaxes(title_text="NR iteration", row=3, col=1, **axis_kwargs)
    fig.update_xaxes(**axis_kwargs, row=1, col=1)
    fig.update_xaxes(**axis_kwargs, row=2, col=1)

    fig.update_layout(
        **PLOT_LAYOUT_DEFAULTS,
        height=520,
        margin=dict(l=60, r=20, t=40, b=70),
        hovermode="x unified",
        showlegend=False,
        hoverlabel=dict(
            bgcolor="white", bordercolor=INK_SOFT,
            font=dict(family="JetBrains Mono, monospace", size=11),
        ),
    )
    return fig


# ==============================
# Markdown content blocks
# ==============================
INTRO_MD = r"""
### A question with more than one answer

Solve $x^2 = 4$ and nobody is surprised that there are two answers. Solve a
**power flow** and the same thing happens. Here it matters a great deal more,
because the answers are operating points of a real network, and one of them is
a place the network cannot actually stay.

This page is about that second answer: where it comes from, what it means
physically, when it exists, and why the algorithm you use can hand it to you
without ever mentioning which one you got.

---

#### The system

Two buses and one line, the smallest network that still has the problem:

- **Bus 1**, the slack bus, held at $1\angle 0^\circ$.
- **Bus 2**, with specified complex power: $P$ and $Q$ fixed.
- One line of impedance $Z = R + jX$, admittance $y = 1/Z = G + jB$.

The unknowns are the voltage magnitude $V_2$ and angle $\theta_2$ at bus 2,
tied to $P$ and $Q$ by two nonlinear equations:

$$P = V_2\,(G\cos\theta_2 + B\sin\theta_2) - V_2^2\,G$$

$$Q = V_2\,(G\sin\theta_2 - B\cos\theta_2) + V_2^2\,B$$

Two equations, two unknowns. It looks like it should have one answer.

It has two.
"""

ALGEBRA_MD = r"""
### Two answers, and both are exactly right

You do not need an iterative solver to see the second solution. For two buses
the equations collapse by hand.

Treat $\cos\theta_2$ and $\sin\theta_2$ as the unknowns. The two equations are
then *linear* in them:

$$\begin{bmatrix} V_2 G & V_2 B \\ -V_2 B & V_2 G \end{bmatrix}
\begin{bmatrix} \cos\theta_2 \\ \sin\theta_2 \end{bmatrix} =
\begin{bmatrix} P + V_2^2 G \\ Q - V_2^2 B \end{bmatrix}$$

That matrix is a scaled rotation, so it always inverts. Solve it, then impose
the one fact you have not used yet, $\cos^2\theta_2 + \sin^2\theta_2 = 1$.
The cross terms cancel and everything reduces to a **quadratic** in
$u = V_2^2$:

$$|y|^2\,u^2 \;+\; \bigl[\,2(PG - QB) - |y|^2\,\bigr]\,u \;+\; (P^2 + Q^2) \;=\; 0$$

A quadratic has two roots. Both are positive, so both give a real voltage
magnitude, and each comes with its own angle. **Two complete, exact solutions,
always.**

The larger root is the **operational** solution: the healthy one, near nominal
voltage. The smaller is the **alternative** solution: low voltage, wide angle.
It is not an artifact, not a numerical error, and not something a better solver
would eliminate. It is a genuine root of the physics.

Pick an impedance below and look at both.
"""

ALGEBRA_AFTER_MD = r"""
### What the second solution actually is

Look at the last rows of the table. Both solutions move **exactly the same $P$
and $Q$** through the line. That was the specification, and both satisfy it to
machine precision. What separates them is the **current** it takes.

Power is carried as roughly voltage times current, so with the power fixed, the
two have to trade off. The operational solution moves that power at high
voltage and modest current. The alternative moves the identical power at a
fraction of the voltage, so the current climbs to compensate. Heating in the
line goes with the *square* of current, so the penalty is not gentle: on a
strong line the alternative solution needs roughly five times the current and
burns well over half of the transferred power in the conductor itself. A real
line carrying that would overheat, sag, and trip.

#### The real network is not solving equations

This is the part the algebra hides, and it is the reason any of this matters.

A power system does not pick a root. It has **dynamics**: generators, exciters,
governors, tap changers, and loads that draw differently as voltage moves. The
system ends up wherever those dynamics come to rest. Of the two roots, only one
is a resting place.

- The **operational** solution is **stable**. Nudge the voltage down and the
  physics pushes it back up. The network settles there and stays.
- The **alternative** solution is **unstable**. Nudge it and it runs away
  rather than recovering. No network can hold that point.

So the second solution is not a second place to operate. It is the **edge**. It
marks how far voltage can be pushed before recovery stops working and collapse
takes over. That is why it matters even though nobody ever operates there: the
distance between your operating point and that edge is your safety margin, and
because you can compute the edge, you can put a number on the margin.

#### Which is why the solver matters

A solver reports whatever root it lands on, and has no idea there was another
one. Converge onto the low-voltage root and the software reports success: the
mismatch really is zero, the equations really are satisfied. Nothing looks
wrong. What you are holding is a tipping point that has been handed to you as
an operating plan.
"""

NOSE_MD = r"""
### Where the second solution comes from, and where both go

The discriminant of that quadratic decides everything:

$$\Delta \;=\; \bigl[\,2(PG - QB) - |y|^2\,\bigr]^2 \;-\; 4\,|y|^2\,(P^2+Q^2)$$

- $\Delta > 0$: **two** distinct solutions.
- $\Delta = 0$: the two solutions **collide** into one.
- $\Delta < 0$: **no** solution exists. The line cannot carry the power at any
  voltage whatsoever.

Now scale the specified power by a loading multiplier $\lambda$ and watch. The
plot below traces both roots as $\lambda$ grows. The operational branch climbs,
flattens out, then bends back down. The alternative branch rises to meet it.
They touch at the tip and there the curve simply stops.

#### What that meeting is, in the network

Remember what the two branches are: a stable resting point, and the unstable
edge sitting beside it. As loading rises, that edge creeps closer to where you
are actually operating. Your margin is shrinking. That is a physical statement
about how much disturbance the network can absorb, not a numerical one.

At the tip they touch and both vanish. The stable operating point does not move
somewhere worse. It **stops existing**. A network in that condition has nowhere
to settle, so voltage does not sag to some new low value and hold. It falls
continuously. This is **voltage collapse**, it develops over seconds to minutes,
and it is a recognised blackout mechanism rather than a slow degradation
somebody could watch and correct.

There is an intuitive reason a limit like this has to exist. Pushing more power
through a fixed impedance takes more current, and more current costs more
voltage across the line. Past a certain point the extra current costs more than
the extra power gains, so transfer capability turns over and starts falling. No
amount of forcing gets you past the tip. The two solutions merging is the
algebra's way of reporting that ceiling.
"""

MAGNET_MD = r"""
### So which one does the solver actually find?

Two solutions exist. An algorithm returns one of them. Which?

Imagine two magnets hidden under a smooth table. Drop a steel ball anywhere on
the surface and it rolls toward whichever magnet pulls hardest. Every starting
position belongs to one **basin of attraction** or the other, and the boundary
between them can be intricate.

Newton–Raphson behaves the same way. The operational solution acts as one
magnet, the alternative solution as the other, and **your initial guess decides
which basin you are in**. Nothing about the algorithm prefers the sensible
answer. It simply runs downhill from wherever you put it.

Worth being clear about what this analogy is and is not. The rolling ball is
the *solver* searching, not the network behaving. A real network does not try
candidate voltages and settle on one. The basins below describe where your
arithmetic ends up, not where the power system goes.
"""

ROA_MD = r"""
### The convergence map

Now the same picture for the real problem. Each pixel is a starting guess
$(\theta_2, V_2)$, colored by which solution Newton–Raphson reaches from there:

- **Orange**: converges to the **operational** (high-voltage) solution.
- **Purple**: converges to the **alternative** (low-voltage) solution.

The two star markers show where those solutions actually sit, the same two
roots of the quadratic, now plotted on the map their basins fill. Color
intensity is the iteration count, so you can also see where convergence is
slow.

Read the boundary carefully. It is not a tidy line. Near it, two starting
guesses a hair apart end up at completely different operating points. A flat
start of $1\angle 0^\circ$ usually lands in the orange basin, which is why it
is the standard initialization, but "usually" is doing real work in that
sentence. It tends to fail exactly when the system is stressed and you most
need a trustworthy answer.

Click around and watch the verdict line. Every orange result is an operating
point you could plan around. Every purple one is the tipping point wearing the
same "converged" label.
"""

HELP_MD = r"""
1. **Pick** a line impedance with the slider.
2. **Click** anywhere on the map to start Newton–Raphson from that
   $(V_2, \theta_2)$ guess.
3. The readout names **which solution** you landed on, or reports failure.
4. The one-line diagram on the left updates to that operating point.
5. Diagnostics below show mismatch, step size, and Jacobian conditioning at
   each iteration. Watch $\mathrm{cond}(J)$ climb when a run struggles.
"""


# ==============================
# Layout helpers
# ==============================
def md(text):
    """Markdown block with prose styling."""
    return dcc.Markdown(text, className="prose", mathjax=True)


def build_header():
    return html.Header(
        [
            html.H1("The power flow has two answers"),
        ],
        className="header",
    )


def z_slider(slider_id, default=2):
    """Impedance ladder shared by the closed-form tutorial sections."""
    return dcc.Slider(
        id=slider_id,
        allow_direct_input=False,
        min=0, max=len(Z_TUTORIAL) - 1, step=1, value=default,
        marks={
            0: {"label": "strong line"},
            len(Z_TUTORIAL) - 1: {"label": "weak line"},
        },
    )


def build_intro_section():
    return html.Section(
        [
            html.Div("01 · The question", className="section-label"),
            md(INTRO_MD),
            html.Div(
                [
                    html.Button(
                        "Continue → Why there are two",
                        id="next-1",
                        className="btn btn--primary",
                    ),
                ],
                className="btn-row",
            ),
        ],
        id="section-1",
        className="section",
    )


def build_algebra_section():
    return html.Section(
        [
            html.Div("02 · Two answers", className="section-label"),
            md(ALGEBRA_MD),

            html.Div(
                [
                    html.Div("Line impedance", className="slider-label"),
                    z_slider("tut-z-slider"),
                    html.Div(id="tut-z-readout", className="z-readout"),
                ],
                className="slider-card",
            ),

            html.Div(
                [
                    html.Div(
                        dcc.Graph(
                            id="phasor-graph",
                            config={"displaylogo": False,
                                    "displayModeBar": False},
                        ),
                        className="solutions__left",
                    ),
                    html.Div(
                        id="solution-table",
                        className="solutions__right",
                    ),
                ],
                className="solutions card card--feature",
            ),

            md(ALGEBRA_AFTER_MD),

            html.Div(
                [
                    html.Button(
                        "Continue → When do they exist?",
                        id="next-2",
                        className="btn btn--primary",
                    ),
                ],
                className="btn-row",
            ),
        ],
        id="section-2",
        className="section hidden",
    )


def build_nose_section():
    return html.Section(
        [
            html.Div("03 · Existence", className="section-label"),
            md(NOSE_MD),

            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Line impedance", className="slider-label"),
                            z_slider("nose-z-slider"),
                        ],
                        className="nose-control",
                    ),
                    html.Div(
                        [
                            html.Div("Loading multiplier  λ",
                                     className="slider-label"),
                            dcc.Slider(
                                id="nose-lambda-slider",
                                allow_direct_input=False,
                                min=0.05, max=1.0, step=0.01, value=1.0,
                                marks={0.05: {"label": "light"},
                                       1.0: {"label": "specified"}},
                                tooltip=None,
                            ),
                        ],
                        className="nose-control",
                    ),
                ],
                className="slider-card nose-controls",
            ),

            html.Div(
                dcc.Graph(
                    id="nose-graph",
                    config={"displaylogo": False, "displayModeBar": False},
                ),
                className="card card--feature",
            ),

            html.Div(id="nose-readout", className="nose-readout"),

            html.Details(
                [
                    html.Summary("Why the margin matters"),
                    html.Div(
                        md(
                            r"""
The gap between the two branches is a **distance to collapse**, and it is
measurable. Operators track it under names like *voltage stability margin*,
meaning how much more load the system could absorb before the two solutions
merge and the operating point ceases to exist.

Drag the impedance toward a weaker line and watch the whole curve shrink:
the nose arrives at a much lower $\lambda$. A weak line collapses sooner,
which is the quantitative version of "this corridor is the constraint".
"""
                        ),
                        className="details-body",
                    ),
                ],
                className="collapsible mt-5",
            ),

            html.Div(
                [
                    html.Button(
                        "Continue → Which one do you get?",
                        id="next-3",
                        className="btn btn--primary",
                    ),
                ],
                className="btn-row",
            ),
        ],
        id="section-3",
        className="section hidden",
    )


def build_magnet_section():
    return html.Section(
        [
            html.Div("04 · Which one", className="section-label"),
            md(MAGNET_MD),

            # 3D visualization (unchanged)
            html.Div(
                dcc.Graph(
                    id="magnet-graph",
                    figure=make_magnet_fig_3d(),
                    config={
                        "displaylogo": False,
                        "scrollZoom": False,
                        "displayModeBar": False,
                    },
                    className="plot",
                ),
                className="card card--feature",
            ),

            # NEW: interactive 2D toy
            html.Div(
                [
                    html.H3("Try it: drop a ball, see which magnet wins",
                            className="toy-title"),
                    html.P(
                        "Click anywhere on the table below to drop a ball. "
                        "It will roll downhill toward whichever magnet pulls "
                        "harder. The colored regions show the basin of "
                        "attraction of each magnet. Every starting point "
                        "in the blue region rolls to A, every starting "
                        "point in red rolls to B.",
                        className="toy-caption",
                    ),

                    # Status line, fills in after each click
                    html.Div(
                        id="magnet-toy-status",
                        children="Click anywhere on the table to drop a ball.",
                        className="toy-status",
                    ),

                    # The interactive figure
                    dcc.Graph(
                        id="magnet-toy-graph",
                        figure=make_magnet_toy_fig(1.0, 1.0),
                        config={
                            "displaylogo": False,
                            "scrollZoom": False,
                            "displayModeBar": False,
                            "doubleClick": False,
                        },
                    ),

                    # Magnet-strength controls
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label(
                                        "Magnet A strength",
                                        className="toy-slider-label",
                                    ),
                                    dcc.Slider(
                                        id="magnet-a-strength",
                                        allow_direct_input=False,
                                        min=0.2, max=2.0, step=0.05, value=1.0,
                                        marks={},   # see .toy-slider rules in style.css
                                    ),
                                ],
                                className="toy-slider toy-slider--a",
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Magnet B strength",
                                        className="toy-slider-label",
                                    ),
                                    dcc.Slider(
                                        id="magnet-b-strength",
                                        allow_direct_input=False,
                                        min=0.2, max=2.0, step=0.05, value=1.0,
                                        marks={},   # see .toy-slider rules in style.css
                                    ),
                                ],
                                className="toy-slider toy-slider--b",
                            ),
                        ],
                        className="toy-sliders",
                    ),

                    # Pedagogical hint
                    html.Details(
                        [
                            html.Summary("What does this teach?"),
                            html.Div(
                                dcc.Markdown(
                                    """
- Try **clicking near the boundary** between blue and red. Tiny
  changes in starting position send the ball to completely different
  magnets. That is exactly what happens to Newton–Raphson near a basin
  boundary in the real problem.
- **Drag Magnet A's strength down** while leaving B at 1.0. Watch
  A's basin shrink. Push A low enough and *most starting points*
  end up at B. This previews **voltage collapse**: as the system
  becomes harder to solve (loading increases, line impedance grows),
  the desirable solution's basin shrinks, and bad starting guesses
  become much more likely to land you at the wrong solution.
- The Region of Convergence map you'll see in the next section is
  the same idea, but with bus voltage and angle on the axes
  instead of x and y.
                                    """,
                                    className="prose",
                                ),
                                className="details-body",
                            ),
                        ],
                        className="collapsible mt-5",
                    ),
                ],
                className="card card--feature mt-5",
            ),

            html.Div(
                [
                    html.Button(
                        "Continue → The convergence map",
                        id="next-4",
                        className="btn btn--primary",
                    ),
                ],
                className="btn-row",
            ),
        ],
        id="section-4",
        className="section hidden",
    )


def build_lab_section():
    return html.Section(
        [
            html.Div("05 · Explore", className="section-label"),
            md(ROA_MD),

            html.Details(
                [
                    html.Summary("How to use this tool"),
                    html.Div(md(HELP_MD), className="details-body"),
                ],
                className="collapsible",
            ),

            # Slider card
            html.Div(
                [
                    html.Div("Line impedance", className="slider-label"),
                    dcc.Slider(
                        id="z-slider",
                        allow_direct_input=False,
                        min=0, max=len(Z_list) - 1, step=1, value=0,
                        marks={
                            0: {"label": "low |Z|"},
                            len(Z_list) - 1: {"label": "high |Z|"},
                        },
                        tooltip=None,
                    ),
                    html.Div(id="roc-z-readout", className="z-readout"),
                ],
                className="slider-card",
            ),

            # Interactive lab, two columns
            html.Div(
                [
                    # left: one-line diagram
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("One-line", className="section-label"),
                                    dcc.Graph(
                                        id="oneline-graph",
                                        config={"displaylogo": False,
                                                "displayModeBar": False},
                                    ),
                                ],
                                className="card",
                            ),
                        ],
                        className="lab__left",
                    ),

                    # right: ROC + diagnostics
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span(
                                        "Click anywhere on the map to run "
                                        "Newton–Raphson from that initial "
                                        "(Vₘ, Vₐ).",
                                        className="hint__text",
                                    ),
                                    html.Button(
                                        "Clear trace",
                                        id="clear-btn",
                                        className="btn btn--ghost",
                                    ),
                                ],
                                className="hint",
                            ),
                            # Names the solution that was actually reached --
                            # the payoff of the whole tutorial, so it gets its
                            # own line rather than hiding in the raw trace.
                            html.Div(
                                id="solution-verdict",
                                className="verdict verdict--idle",
                                children="No run yet.",
                            ),
                            html.Div(
                                dcc.Graph(
                                    id="roc-graph",
                                    config={
                                        "displaylogo": False,
                                        "responsive": True,
                                        "modeBarButtonsToRemove": [
                                            "zoom2d", "lasso2d",
                                            "select2d", "autoScale2d",
                                        ],
                                        "toImageButtonOptions": {
                                            "format": "png",
                                            "filename": "nr_roc",
                                        },
                                    },
                                ),
                                className="plot-wrap",
                            ),
                            html.Div(
                                dcc.Graph(
                                    id="diag-graph",
                                    config={"displaylogo": False,
                                            "responsive": True},
                                ),
                                className="plot-wrap mt-3",
                            ),
                        ],
                        className="lab__right",
                    ),
                ],
                className="lab",
            ),

            # Raw trace
            html.Details(
                [
                    html.Summary("Show raw NR trace"),
                    html.Div(
                        html.Pre(id="trace-output", className="trace-output"),
                        className="details-body",
                    ),
                ],
                className="collapsible mt-5",
            ),
        ],
        id="section-5",
        className="section hidden",
    )


# ==============================
# App
# ==============================
app = dash.Dash(__name__)
app.title = "The power flow has two answers"

app.layout = html.Div(
    [
        html.Div(
            [
                build_header(),
                build_intro_section(),
                build_algebra_section(),
                build_nose_section(),
                build_magnet_section(),
                build_lab_section(),
                dcc.Store(id="trace-store"),
                dcc.Store(id="step-store", data=1),
                dcc.Store(id="magnet-toy-store"),
                html.Div(id="scroll-dummy", className="hidden"),
            ],
            className="container",
        ),
    ],
    className="page",
)


# ==============================
# Callbacks
# ==============================
# Store for the most recent ball trajectory
# (add this dcc.Store inside your app.layout, next to the existing trace-store)
#     dcc.Store(id="magnet-toy-store"),

@app.callback(
    Output("magnet-toy-graph", "figure"),
    Output("magnet-toy-status", "children"),
    Output("magnet-toy-store", "data"),
    Input("magnet-toy-graph", "clickData"),
    Input("magnet-a-strength", "value"),
    Input("magnet-b-strength", "value"),
    State("magnet-toy-store", "data"),
)
def magnet_toy_update(clickData, sa, sb, store):
    """
    Two paths:
    - User moved a slider -> redraw the basin map, keep last trajectory
      (re-rolled with new strengths so the visualization stays consistent).
    - User clicked the plot -> roll a new ball from the click point.
    """
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    # Default state: no trajectory
    trajectory = None
    target = None
    status = "Click anywhere on the table to drop a ball."

    # New click -> roll a fresh ball
    if trigger == "magnet-toy-graph" and clickData:
        x0 = clickData["points"][0]["x"]
        y0 = clickData["points"][0]["y"]
        tx, ty, target = roll_ball(x0, y0, sa, sb)
        trajectory = (tx, ty)
        store = {"x0": float(x0), "y0": float(y0)}
        n_steps = len(tx) - 1
        status = (
            f"Dropped at ({x0:+.2f}, {y0:+.2f})  →  "
            f"captured by Magnet {target} in {n_steps} steps."
        )

    # Slider change -> re-roll the previous start point with new strengths
    elif trigger in ("magnet-a-strength", "magnet-b-strength") and store:
        x0 = store.get("x0")
        y0 = store.get("y0")
        if x0 is not None and y0 is not None:
            tx, ty, target = roll_ball(x0, y0, sa, sb)
            trajectory = (tx, ty)
            n_steps = len(tx) - 1
            status = (
                f"Same start ({x0:+.2f}, {y0:+.2f}), new strengths  →  "
                f"now captured by Magnet {target} in {n_steps} steps."
            )

    fig = make_magnet_toy_fig(sa, sb,
                              trajectory=trajectory,
                              last_target=target)
    return fig, status, store

@app.callback(
    Output("roc-graph", "figure"),
    Output("trace-output", "children"),
    Output("trace-store", "data"),
    Output("solution-verdict", "children"),
    Output("solution-verdict", "className"),
    Input("z-slider", "value"),
    Input("roc-graph", "clickData"),
    Input("clear-btn", "n_clicks"),
)
def build_roc_and_trace(z_idx, clickData, _clear):
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    idle = ("No run yet.", "verdict verdict--idle")

    if not HAVE_ROC_DATA:
        return (make_roc_fig(z_idx, None),
                "The convergence map needs data/roc_data_with_masks.npz, "
                "which is not present.\n\nSections 01-04 above are unaffected "
                "they run entirely from closed form.",
                None, "Map data unavailable.", "verdict verdict--idle")

    if trigger == "clear-btn":
        return make_roc_fig(z_idx, None), "Trace cleared.", None, *idle

    info = "No trace yet. Click the map above to run Newton–Raphson."
    trace_points = None
    store = None
    verdict, verdict_cls = idle

    if trigger == "roc-graph" and clickData:
        va_deg_click = clickData["points"][0]["x"]
        vm_click = clickData["points"][0]["y"]
        Va0 = np.deg2rad(va_deg_click)
        Vm0 = float(vm_click)

        Y = 1 / Z_list[z_idx]
        G, B = Y.real, Y.imag

        trace_points, success = honest_NR_trace(Vm0, Va0, G, B)
        store = compute_trace_diagnostics(trace_points, G, B)

        # Name the destination. This is the whole point of the tutorial:
        # a converged run is not automatically the *right* answer.
        vm_end, va_end = normalize_solution(*trace_points[-1])
        which = classify_endpoint(vm_end, va_end, G, B) if success else None

        if which == "high":
            verdict = (f"Converged to the OPERATIONAL solution: "
                       f"{vm_end:.4f} pu at {np.rad2deg(va_end):+.2f}°, "
                       f"in {len(trace_points) - 1} iterations.")
            verdict_cls = "verdict verdict--high"
        elif which == "low":
            verdict = (f"Converged to the ALTERNATIVE solution: "
                       f"{vm_end:.4f} pu at {np.rad2deg(va_end):+.2f}°. "
                       f"Valid mathematically, unusable operationally.")
            verdict_cls = "verdict verdict--low"
        elif success:
            verdict = (f"Converged to {vm_end:.4f} pu at "
                       f"{np.rad2deg(va_end):+.2f}°, which matches neither "
                       f"closed-form solution.")
            verdict_cls = "verdict verdict--odd"
        else:
            verdict = (f"Did not converge within {len(trace_points) - 1} "
                       f"iterations. This start has no answer to give.")
            verdict_cls = "verdict verdict--fail"

        lines = [
            f"Initial guess  →  Vm = {Vm0:.4f},  Va = {wrap_deg(va_deg_click):.2f}°",
            f"Convergence    →  {'SUCCESS' if success else 'FAIL'}",
            f"Solution found →  {which or ('none matched' if success else 'n/a')}",
            f"Iterations     →  {len(trace_points)}",
            "",
            "  step       Vm           Va°",
            "  ────  ───────────  ───────────",
        ]
        for i, (vm, va) in enumerate(trace_points):
            lines.append(f"  {i:>3d}   {vm:>10.6f}   {wrap_deg(np.rad2deg(va)):>10.4f}")

        # NR often lands on the (-Vm, Va+pi) form; say so rather than letting
        # a negative magnitude in the table look like a bug.
        if trace_points[-1][0] < 0:
            lines += [
                "",
                "Note: the raw endpoint has a negative magnitude. That is the",
                "same operating point written as (-Vm, Va + 180°); normalized",
                f"it is {vm_end:.6f} pu at {np.rad2deg(va_end):+.4f}°.",
            ]
        info = "\n".join(lines)

    return make_roc_fig(z_idx, trace_points), info, store, verdict, verdict_cls


@app.callback(
    Output("oneline-graph", "figure"),
    Input("z-slider", "value"),
    Input("trace-store", "data"),
)
def update_oneline(z_idx, store):
    Y = 1 / Z_list[z_idx]
    G, B = Y.real, Y.imag

    if store and store.get("vm"):
        Vm_star = float(store["vm"][-1])
        Va_star = float(store["va"][-1])
    else:
        tr_def, _ = honest_NR_trace(1.0, 0.0, G, B)
        Vm_star, Va_star = tr_def[-1]

    return make_oneline_figure(Vm_star, Va_star, G, B)


@app.callback(
    Output("diag-graph", "figure"),
    Input("trace-store", "data"),
)
def update_diag_graph(store):
    return make_diag_figure(store)


@app.callback(
    Output("roc-z-readout", "children"),
    Input("z-slider", "value"),
)
def update_roc_z_readout(z_idx):
    """Section 05: name the impedance the slider is currently on.

    `Z_list` from the .npz holds many positions and the slider only carries
    "low |Z|" / "high |Z|" marks, so without this there is no way to tell
    which line the map is showing.
    """
    z_idx = int(z_idx)
    Z = Z_list[z_idx]
    _, B = admittance(Z)
    # Only the reactance varies across the shipped grid, and G rounds to zero
    # at this R, so |Z| would restate X and G would read as +0.0000. R is
    # still shown rather than assumed constant, in case the grid is regenerated.
    return (
        f"{z_idx + 1} / {len(Z_list)}   ·   "
        f"Z = {Z.real:.1e} + j{Z.imag:.4f} pu   ·   "
        f"B = {B:+.3f}"
    )


@app.callback(
    Output("phasor-graph", "figure"),
    Output("solution-table", "children"),
    Output("tut-z-readout", "children"),
    Input("tut-z-slider", "value"),
)
def update_solution_pair(z_idx):
    """Section 02: both closed-form solutions for the chosen impedance."""
    Z = Z_TUTORIAL[int(z_idx)]
    G, B = admittance(Z)
    readout = (
        f"Z = {Z.real:.3f} + j{Z.imag:.3f} pu   ·   "
        f"G = {G:+.3f}, B = {B:+.3f}"
    )
    return make_phasor_figure(Z), make_solution_table(Z), readout


@app.callback(
    Output("nose-graph", "figure"),
    Output("nose-readout", "children"),
    Input("nose-z-slider", "value"),
    Input("nose-lambda-slider", "value"),
)
def update_nose(z_idx, lam):
    """Section 03: the loading sweep and the distance to collapse."""
    Z = Z_TUTORIAL[int(z_idx)]
    G, B = admittance(Z)
    lam = float(lam)

    lam_max = loading_limit(G, B)
    sol = solution_pair(G, B, lam * P_SPEC, lam * Q_SPEC)

    if lam_max is None:
        text = "No collapse point found for this impedance."
    elif not sol["exists"]:
        text = (
            f"At λ = {lam:.2f} there is no solution at all. "
            f"this line collapses at λ = {lam_max:.3f}."
        )
    else:
        gap = sol["high"][0] - sol["low"][0]
        margin = 100.0 * (lam_max - lam) / lam_max
        text = (
            f"At λ = {lam:.2f} the two solutions sit {gap:.3f} pu apart. "
            f"Collapse is at λ = {lam_max:.3f}, a margin of {margin:.0f}%."
        )
    return make_nose_figure(Z, lam), text


@app.callback(
    Output("section-2", "className"),
    Output("section-3", "className"),
    Output("section-4", "className"),
    Output("section-5", "className"),
    Output("step-store", "data"),
    Input("next-1", "n_clicks"),
    Input("next-2", "n_clicks"),
    Input("next-3", "n_clicks"),
    Input("next-4", "n_clicks"),
    State("step-store", "data"),
)
def advance_steps(n1, n2, n3, n4, step):
    if step is None:
        step = 1

    ctx = dash.callback_context
    if ctx.triggered:
        trig = ctx.triggered[0]["prop_id"].split(".")[0]
        reached = {"next-1": 2, "next-2": 3, "next-3": 4, "next-4": 5}
        if trig in reached:
            step = max(step, reached[trig])

    def cls(n):
        return "section" if step >= n else "section hidden"

    return cls(2), cls(3), cls(4), cls(5), step


# Smooth scroll to current section
app.clientside_callback(
    """
    function(step) {
        if (!step) { return ''; }
        var el = document.getElementById('section-' + step);
        if (!el || !el.scrollIntoView) { return ''; }

        var reduce = window.matchMedia &&
            window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        // The section is revealed by a display:none -> block swap, so at this
        // moment its Plotly graphs have not been sized yet and the document
        // height is still about to change. Scrolling now aims at a target
        // that then moves, which is what made the transition feel jumpy.
        // Two frames plus a short settle lets layout finish first.
        requestAnimationFrame(function() {
            requestAnimationFrame(function() {
                setTimeout(function() {
                    el.scrollIntoView({
                        behavior: reduce ? 'auto' : 'smooth',
                        block: 'start'
                    });
                }, 220);
            });
        });
        return '';
    }
    """,
    Output("scroll-dummy", "children"),
    Input("step-store", "data"),
)


if __name__ == "__main__":
    app.run(debug=True)
