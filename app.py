import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from solver import honest_NR_trace
from roc_data_loader import load_data
from magnet_viz import make_magnet_fig_3d

from magnet_toy_2d import make_magnet_toy_fig, roll_ball


# ==============================
# Data
# ==============================
Vm_range, Va_range, Z_values, Z_list, All_High, All_Low = load_data()
Va_deg = np.rad2deg(Va_range)

# ==============================
# Plot palette (kept here because it goes into Plotly, not CSS)
# ==============================
INK = "#1c1c1c"
INK_SOFT = "#4a4a4a"
INK_MUTED = "#7a7a7a"
GRID_SOFT = "rgba(28, 28, 28, 0.06)"
ACCENT = "#4B0082"
ACCENT_WARM = "#F26419"

CUSTOM_COLORSCALE = [
    [0.00, "#4B0082"],
    [0.20, "#6A4C93"],
    [0.35, "#9F86C0"],
    [0.50, "#E0D4A3"],
    [0.65, "#F6AE2D"],
    [0.80, "#F26419"],
    [1.00, "#B23A00"],
]

# ==============================
# Layout sizing (used by Plotly figures only — page layout is in CSS)
# ==============================
LEFT_COL_W = 300
ROC_W, ROC_H = 1000, 600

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


def make_roc_fig(z_idx, trace_points=None):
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
        margin=dict(l=60, r=90, t=20, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        hoverlabel=dict(
            bgcolor="white", bordercolor=INK_SOFT,
            font=dict(family="JetBrains Mono, monospace",
                      size=12, color=INK),
        ),
        uirevision="keep",
        autosize=False, width=ROC_W, height=ROC_H,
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

    # Bus 1 — slack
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

    # Bus 2 — PQ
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
        x=0.5, y=0.85, xref="paper", yref="paper",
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
        autosize=False, width=LEFT_COL_W, height=280,
        xaxis=dict(visible=False, range=[0, 1], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.5, 0.5], fixedrange=True),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    return fig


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
            height=220, hovermode=False,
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
    fig.add_trace(_trace(log_cond, "log₁₀ cond(J)", "#6A4C93"), row=3, col=1)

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
INTRO_MD = """
### What is this?

This page is an interactive look at how the **Newton–Raphson** algorithm
finds solutions to the power-flow equations of a simple two-bus system.

Instead of just giving a final answer, the tool lets you see **where**
Newton–Raphson converges, **where it fails**, and **which** solution it
finds when more than one exists.

---

#### The two-bus system

- **Bus 1** — slack bus, fixed voltage and angle.
- **Bus 2** — PQ bus, specified$P$ and$Q$.
- One transmission line of impedance$Z = R + jX$.

The unknowns are the voltage magnitude$V_2$ and angle$\\theta_2$
at bus 2. They are linked to$P$ and$Q$ by nonlinear equations.

#### How Newton–Raphson works

1. Start from an initial guess$(V_2^{(0)}, \\theta_2^{(0)})$.
2. Linearize the equations around the guess.
3. Solve a small linear system for the correction.
4. Update and repeat until the mismatch is small.

Whether it succeeds — and *which* solution it finds — depends strongly
on where you start. That's the story of this page.
"""

MAGNET_MD = """
### A physical analogy

Imagine two magnets hidden under a smooth table. Drop a steel ball
anywhere on the surface and it rolls toward whichever magnet pulls
hardest. Every starting position belongs to one **basin of attraction**
or the other.

Newton–Raphson behaves the same way. The **high-voltage** solution acts
like one magnet; the **low-voltage** solution acts like the other.
The Region of Convergence map you'll see next is just this picture,
with bus voltage and angle on the axes instead of$x$ and$y$.
"""

ROA_MD = r"""
### Basins of attraction for power flow

The **region of attraction** is the set of starting guesses for which
Newton–Raphson converges to a particular solution.

In the figure below, each pixel is a starting$(V_a, V_m)$ pair,
colored by which solution NR converges to:

- **Orange** — converges to the **operational** (high-voltage) solution.
- **Purple** — converges to an **alternative** (low-voltage) solution.

This is a real risk in practice: NR can land on a mathematically valid
but operationally undesirable low-voltage solution, just because the
initial guess was on the wrong side of the basin boundary.
"""

HELP_MD = """
1. **Pick** a line impedance with the slider.
2. **Click** anywhere on the map to start Newton–Raphson from that
  $(V_m, V_a)$ guess.
3. The one-line diagram (left) updates to the final operating point.
4. Diagnostic plots below the map show mismatch, step size, and Jacobian
   conditioning at each iteration.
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
            html.H1("Newton–Raphson and the geometry of power-flow solutions"),
            html.P(
                "An interactive look at convergence basins, alternative "
                "solutions, and where the algorithm goes wrong — all on "
                "a two-bus system simple enough to see end-to-end.",
                className="subtitle",
            ),
        ],
        className="header",
    )


def build_intro_section():
    return html.Section(
        [
            html.Div("01 · Setup", className="section-label"),
            md(INTRO_MD),
        ],
        id="section-1",
        className="section",
    )


def build_magnet_section():
    return html.Section(
        [
            html.Div("02 · Intuition", className="section-label"),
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
                        "attraction of each magnet — every starting point "
                        "in the orange region rolls to A, every starting "
                        "point in purple rolls to B.",
                        className="toy-caption",
                    ),

                    # Status line — fills in after each click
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
                                        min=0.2, max=2.0, step=0.05, value=1.0,
                                        marks={
                                            0.2: "0.2",
                                            1.0: "1.0",
                                            2.0: "2.0",
                                        },
                                        tooltip={
                                            "placement": "bottom",
                                            "always_visible": False,
                                        },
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
                                        min=0.2, max=2.0, step=0.05, value=1.0,
                                        marks={
                                            0.2: "0.2",
                                            1.0: "1.0",
                                            2.0: "2.0",
                                        },
                                        tooltip={
                                            "placement": "bottom",
                                            "always_visible": False,
                                        },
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
- Try **clicking near the boundary** between orange and purple. Tiny
  changes in starting position send the ball to completely different
  magnets — exactly what happens to Newton–Raphson near a basin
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
                        "Continue → Region of attraction",
                        id="next-1",
                        className="btn btn--primary",
                    ),
                ],
                className="btn-row",
            ),
        ],
        id="section-2-intro",
        className="section",
    )


def build_roa_section():
    return html.Section(
        [
            html.Div("03 · Theory", className="section-label"),
            md(ROA_MD),
            html.Img(src="/assets/roa_example.png", className="figure-static"),
            html.P(
                "Below, you can explore this for yourself — pick an "
                "impedance, click anywhere on the map, and watch "
                "Newton–Raphson find a solution.",
                className="bridge",
            ),
            html.Div(
                [
                    html.Button(
                        "Continue → Interactive explorer",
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


def build_lab_section():
    return html.Section(
        [
            html.Div("04 · Explore", className="section-label"),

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
                        min=0, max=len(Z_list) - 1, step=1, value=0,
                        marks={
                            0: {"label": "low |Z|"},
                            len(Z_list) - 1: {"label": "high |Z|"},
                        },
                        tooltip={"placement": "bottom",
                                 "always_visible": True},
                    ),
                ],
                className="slider-card",
            ),

            # Interactive lab — two columns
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
                            html.Div(
                                dcc.Graph(
                                    id="roc-graph",
                                    config={
                                        "displaylogo": False,
                                        "responsive": False,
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
                                            "responsive": False},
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
        id="section-3",
        className="section hidden",
    )


# ==============================
# App
# ==============================
app = dash.Dash(__name__)
app.title = "Newton–Raphson Region of Convergence Viewer"

app.layout = html.Div(
    [
        html.Div(
            [
                build_header(),
                build_intro_section(),
                build_magnet_section(),
                build_roa_section(),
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
    Input("z-slider", "value"),
    Input("roc-graph", "clickData"),
    Input("clear-btn", "n_clicks"),
)
def build_roc_and_trace(z_idx, clickData, _clear):
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    if trigger == "clear-btn":
        return make_roc_fig(z_idx, None), "Trace cleared.", None

    info = "No trace yet. Click the map above to run Newton–Raphson."
    trace_points = None
    store = None

    if trigger == "roc-graph" and clickData:
        va_deg_click = clickData["points"][0]["x"]
        vm_click = clickData["points"][0]["y"]
        Va0 = np.deg2rad(va_deg_click)
        Vm0 = float(vm_click)

        Y = 1 / Z_list[z_idx]
        G, B = Y.real, Y.imag

        trace_points, success = honest_NR_trace(Vm0, Va0, G, B)
        store = compute_trace_diagnostics(trace_points, G, B)

        lines = [
            f"Initial guess  →  Vm = {Vm0:.4f},  Va = {wrap_deg(va_deg_click):.2f}°",
            f"Convergence    →  {'SUCCESS' if success else 'FAIL'}",
            f"Iterations     →  {len(trace_points)}",
            "",
            "  step       Vm           Va°",
            "  ────  ───────────  ───────────",
        ]
        for i, (vm, va) in enumerate(trace_points):
            lines.append(f"  {i:>3d}   {vm:>10.6f}   {wrap_deg(np.rad2deg(va)):>10.4f}")
        info = "\n".join(lines)

    return make_roc_fig(z_idx, trace_points), info, store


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
    Output("section-2", "className"),
    Output("section-3", "className"),
    Output("step-store", "data"),
    Input("next-1", "n_clicks"),
    Input("next-2", "n_clicks"),
    State("step-store", "data"),
)
def advance_steps(n1, n2, step):
    if step is None:
        step = 1

    ctx = dash.callback_context
    if ctx.triggered:
        trig = ctx.triggered[0]["prop_id"].split(".")[0]
        if trig == "next-1":
            step = max(step, 2)
        elif trig == "next-2":
            step = max(step, 3)

    cls2 = "section" if step >= 2 else "section hidden"
    cls3 = "section" if step >= 3 else "section hidden"
    return cls2, cls3, step


# Smooth scroll to current section
app.clientside_callback(
    """
    function(step) {
        if (!step) { return ''; }
        var ids = {1: 'section-1', 2: 'section-2', 3: 'section-3'};
        var el = document.getElementById(ids[step]);
        if (el && el.scrollIntoView) {
            setTimeout(function() {
                el.scrollIntoView({behavior: 'smooth', block: 'start'});
            }, 80);
        }
        return '';
    }
    """,
    Output("scroll-dummy", "children"),
    Input("step-store", "data"),
)


if __name__ == "__main__":
    app.run(debug=True)
