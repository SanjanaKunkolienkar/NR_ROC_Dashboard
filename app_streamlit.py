import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Click-capture (optional but recommended)
try:
    from streamlit_plotly_events import plotly_events
    HAS_PLOTLY_EVENTS = True
except Exception:
    HAS_PLOTLY_EVENTS = False

# Your solver + data loader
from solver import honest_NR_trace
from roc_data_loader import load_data, DataLoadResult

# ---------------- Theme ----------------
BG   = "#0b0f19"
FG   = "#e8eaed"
CARD = "#111522"
GRID = "#232a3a"
GRID_SOFT = "rgba(255,255,255,0.10)"

CUSTOM_COLORSCALE = [
    [0.00, "#4B0082"], [0.20, "#6A4C93"], [0.35, "#9F86C0"],
    [0.50, "#E0D4A3"], [0.65, "#F6AE2D"], [0.80, "#F26419"], [1.00, "#B23A00"],
]

LEFT_COL_W = 300
ROC_W, ROC_H = 1000, 600

# --------------- Model constants ---------------
V_SLACK = 1.0
P_SPEC  = -2.0
Q_SPEC  = -1.0

# ----------------- Helpers -----------------
def wrap_deg(a):
    return ((np.asarray(a) + 180.0) % 360.0) - 180.0

def power_mismatch(Vm: float, Va: float, G: float, B: float):
    P = Vm * V_SLACK * (G * np.cos(Va) + B * np.sin(Va)) - Vm**2 * G
    Q = Vm * V_SLACK * (G * np.sin(Va) - B * np.cos(Va)) + Vm**2 * B
    return np.array([P_SPEC - P, Q_SPEC - Q])

def jacobian(Vm: float, Va: float, G: float, B: float):
    dP_dVm = V_SLACK * (G * np.cos(Va) + B * np.sin(Va)) - 2 * Vm * G
    dP_dVa = -Vm * V_SLACK * (G * np.sin(Va) - B * np.cos(Va))
    dQ_dVm = V_SLACK * (G * np.sin(Va) - B * np.cos(Va)) + 2 * Vm * B
    dQ_dVa = Vm * V_SLACK * (G * np.cos(Va) + B * np.sin(Va))
    return np.array([[dP_dVm, dP_dVa],[dQ_dVm, dQ_dVa]])

def compute_trace_diagnostics(trace_points, G: float, B: float):
    n = len(trace_points)
    vm = np.array([v for v, _ in trace_points], dtype=float)
    va = np.array([a for _, a in trace_points], dtype=float)
    misN = np.empty(n); stepN = np.zeros(n); cond = np.empty(n)
    for i in range(n):
        misN[i] = float(np.linalg.norm(power_mismatch(vm[i], va[i], G, B)))
        try:
            cond[i] = float(np.linalg.cond(jacobian(vm[i], va[i], G, B)))
        except Exception:
            cond[i] = np.inf
        if i > 0:
            stepN[i] = float(np.hypot(vm[i]-vm[i-1], va[i]-va[i-1]))
    return {"vm": vm.tolist(), "va": va.tolist(),
            "misN": misN.tolist(), "stepN": stepN.tolist(), "cond": cond.tolist()}

# ------------- Data wiring (with synthetic fallback) -------------
@st.cache_resource(show_spinner=False)
def get_data():
    """Returns a DataLoadResult (see roc_data_loader.py) OR a synthetic fallback."""
    try:
        return load_data()
    except Exception as e:
        return DataLoadResult(error=str(e))

def build_combined_map(data: DataLoadResult, z_idx: int):
    """Positive iterations for High, negative for Low. Returns (z, msg_if_problem)."""
    if data.error:
        return None, f"Data load error: {data.error}"
    try:
        high = np.array(data.All_High[z_idx]).astype(float)
        low  = np.array(data.All_Low[z_idx]).astype(float)
        high = np.ma.filled(high, np.nan)
        low  = np.ma.filled(low,  np.nan)
        out = np.full_like(high, np.nan, dtype=float)
        mh = np.isfinite(high); ml = np.isfinite(low)
        out[mh] = high[mh]
        out[ml] = -low[ml]
        return out, None
    except Exception as e:
        return None, f"Combine-map failure: {e}"

# ------------- Figures -------------
def make_roc_fig(data: DataLoadResult, z_idx: int, trace_points=None) -> go.Figure:
    z, err = build_combined_map(data, z_idx)
    if err:
        fig = go.Figure()
        fig.add_annotation(text=err, x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(color=FG, size=18), align="center")
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        fig.update_layout(plot_bgcolor=CARD, paper_bgcolor=BG,
                          width=ROC_W, height=ROC_H, margin=dict(l=30, r=30, t=20, b=20))
        return fig

    finite = z[np.isfinite(z)] if z is not None else np.array([])
    if finite.size == 0:
        fig = go.Figure()
        fig.add_annotation(text="ROC grid has no finite values (check data).",
                           x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(color=FG, size=18), align="center")
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        fig.update_layout(plot_bgcolor=CARD, paper_bgcolor=BG,
                          width=ROC_W, height=ROC_H, margin=dict(l=30, r=30, t=20, b=20))
        return fig

    Va_deg = np.rad2deg(data.Va_range)
    z_plot = z.T  # Plotly heatmap expects [len(y), len(x)] i.e. rows=y, cols=x

    # sanity check: shape must match
    if z_plot.shape != (len(data.Vm_range), len(Va_deg)):
        fig = go.Figure()
        fig.add_annotation(
            text=(f"Shape mismatch: z.T={z_plot.shape}, "
                  f"expected ({len(data.Vm_range)}, {len(Va_deg)})"),
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            font=dict(color=FG, size=18), align="center"
        )
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        fig.update_layout(plot_bgcolor=CARD, paper_bgcolor=BG,
                          width=ROC_W, height=ROC_H, margin=dict(l=30, r=30, t=20, b=20))
        return fig

    vmax = int(np.ceil(np.nanmax(np.abs(finite)))); vmax = max(vmax, 1)
    zmin, zmax = -vmax, vmax
    abs_iter = np.where(np.isfinite(z_plot), np.abs(z_plot), np.nan)
    basin = np.empty_like(z_plot, dtype=object)
    basin[z_plot >= 0] = "High"; basin[z_plot < 0] = "Low"; basin[~np.isfinite(z_plot)] = ""
    tick_vals = list(range(int(np.floor(zmin/5)*5), int(np.ceil(zmax/5)*5)+1, 5))

    heat = go.Heatmap(
        z=z_plot, x=Va_deg, y=data.Vm_range, text=abs_iter, customdata=basin,
        colorscale=CUSTOM_COLORSCALE, zmin=zmin, zmax=zmax,
        colorbar=dict(
            title=dict(text="Iterations to converge<br>(+ve = HV, -ve = LV)", font=dict(size=16)),
            tickfont=dict(size=14), tickmode="array", tickvals=tick_vals,
            ticktext=[str(v) for v in tick_vals], thickness=30, len=0.90,
            ticks="outside", ticklen=6, x=1.03, xpad=12, outlinewidth=0,
        ),
        hovertemplate=("Va: %{x:.1f}°<br>Vm: %{y:.3f} pu<br>"
                       "Basin: %{customdata}<br>Iterations: %{text:.0f}<extra></extra>"),
    )
    fig = go.Figure([heat])

    if trace_points:
        vm_raw = np.array([p[0] for p in trace_points], dtype=float)
        va_deg_tp = wrap_deg(np.rad2deg([p[1] for p in trace_points]))
        vm_min, vm_max = float(np.min(data.Vm_range)), float(np.max(data.Vm_range))
        va_min, va_max = float(np.min(Va_deg)), float(np.max(Va_deg))
        inside = ((vm_raw >= vm_min) & (vm_raw <= vm_max) &
                  (va_deg_tp >= va_min) & (va_deg_tp <= va_max))
        if np.any(inside):
            vm_vis = vm_raw[inside]; va_vis = va_deg_tp[inside]
            fig.add_trace(go.Scatter(x=va_vis, y=vm_vis, mode="lines+markers",
                                     line=dict(width=3), marker=dict(size=9),
                                     name="NR Trace"))
            if inside[0]:
                fig.add_trace(go.Scatter(x=[va_vis[0]], y=[vm_vis[0]], mode="markers",
                                         marker=dict(size=14, symbol="x"), name="Start"))
            if inside[-1]:
                fig.add_trace(go.Scatter(x=[va_vis[-1]], y=[vm_vis[-1]], mode="markers",
                                         marker=dict(size=14), name="End"))

    fig.update_layout(
        title="Where Newton converges (click to start)",
        xaxis_title="V angle [deg]", yaxis_title="V magnitude [pu]",
        plot_bgcolor=BG, paper_bgcolor=BG, font=dict(color=FG, size=16),
        margin=dict(l=56, r=88, t=56, b=48),
        hoverlabel=dict(bgcolor=CARD, font_color=FG),
        autosize=False, width=ROC_W, height=ROC_H,
        clickmode="event+select", hovermode="closest",
    )
    fig.update_xaxes(range=[float(np.min(Va_deg)), float(np.max(Va_deg))],
                     showgrid=True, gridcolor=GRID_SOFT, zeroline=False, tickfont=dict(size=14))
    fig.update_yaxes(range=[float(np.min(data.Vm_range)), float(np.max(data.Vm_range))],
                     showgrid=True, gridcolor=GRID_SOFT, zeroline=False, tickfont=dict(size=14))
    return fig

def compute_flows(Vm: float, Va: float, G: float, B: float):
    V1 = 1.0 + 0j; V2 = Vm * (np.cos(Va) + 1j * np.sin(Va)); y = G + 1j * B
    I12 = (V1 - V2) * y; S12 = V1 * np.conj(I12)
    I21 = (V2 - V1) * y; S21 = V2 * np.conj(I21)
    return {"P12": float(np.real(S12)), "Q12": float(np.imag(S12)),
            "P21": float(np.real(S21)), "Q21": float(np.imag(S21))}

def make_oneline_figure(Vm: float, Va: float, G: float, B: float) -> go.Figure:
    flows = compute_flows(Vm, Va, G, B); P12 = flows["P12"]
    x1, y1 = 0.1, 0.0; x2, y2 = 0.9, 0.0
    width = 6 + 8 * min(1.0, abs(P12) / 3.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[x1], y=[y1], mode="markers+text",
        marker=dict(size=34, symbol="square", color="#8ab4f8", line=dict(width=1, color=GRID)),
        text=["Bus 1 (Slack 1∠0°)"], textposition="bottom center",
        textfont=dict(size=18, color=FG), hovertemplate="Slack bus<extra></extra>", name="Bus 1"))
    fig.add_trace(go.Scatter(x=[x2], y=[y2], mode="markers+text",
        marker=dict(size=34, symbol="square", color="#f28b82", line=dict(width=1, color=GRID)),
        text=[f"Bus 2 (Vm={Vm:.3f} pu, Va={wrap_deg(np.rad2deg(Va)):.1f}°)"],
        textposition="bottom center", textfont=dict(size=18, color=FG),
        hovertemplate="PQ bus<extra></extra>", name="Bus 2"))
    fig.add_shape(type="line", x0=x1, y0=y1, x1=x2, y1=y2, line=dict(color="#6A4C93", width=width))
    ax, ay, bx, by = (x1+0.2, y1, x2-0.2, y2) if P12 >= 0 else (x2-0.2, y2, x1+0.2, y1)
    fig.add_annotation(x=bx, y=by, ax=ax, ay=ay, showarrow=True, arrowhead=3,
                       arrowsize=1, arrowwidth=max(3, width-3), arrowcolor="#F6AE2D")
    fig.add_annotation(x=0.5, y=0.1, xref="paper", yref="paper",
                       text=f"P12 = {flows['P12']:.3f} pu<br>Q12 = {flows['Q12']:.3f} pu",
                       showarrow=False, align="center", font=dict(color=FG, size=20))
    fig.update_layout(
        title="Two-bus one-line",
        autosize=False, width=LEFT_COL_W, height=300,
        xaxis=dict(visible=False, range=[0, 1], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.4, 0.4], fixedrange=True),
        plot_bgcolor=CARD, paper_bgcolor=BG, margin=dict(l=24, r=24, t=40, b=24),
        font=dict(color=FG, size=18), showlegend=False
    )
    return fig

def make_diag_figure(store):
    if not (store and store.get("misN")):
        fig = go.Figure()
        fig.add_annotation(text="Click the ROC above to run Newton and see diagnostics.",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            font=dict(color=FG, size=18), align="center")
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        fig.update_layout(plot_bgcolor=CARD, paper_bgcolor=BG,
                          margin=dict(l=60, r=20, t=30, b=30), height=220)
        return fig

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.16, row_heights=[0.33, 0.33, 0.34],
                        subplot_titles=("Power mismatch (log scale, smaller is better)",
                                        "Newton step size (change in Vm and Va)",
                                        "Jacobian conditioning (log scale, lower is better)"))
    for a in fig["layout"]["annotations"]:
        a.font = dict(color=FG, size=14); a.x = 0.01; a.xanchor = "left"; a.yshift = 14

    k = np.arange(len(store["misN"]))
    log_mis  = np.log10(np.maximum(np.array(store["misN"], dtype=float), 1e-16))
    stepN    = np.array(store["stepN"], dtype=float)
    log_cond = np.log10(np.maximum(np.array(store["cond"], dtype=float), 1.0))
    style = dict(mode="lines+markers", line=dict(width=3), marker=dict(size=6))
    fig.add_trace(go.Scatter(x=k, y=log_mis,  name="Power mismatch, log10‖ΔP,ΔQ‖₂", **style), row=1, col=1)
    fig.add_trace(go.Scatter(x=k, y=stepN,    name="Step size, ‖ΔVm,ΔVa‖₂",        **style), row=2, col=1)
    fig.add_trace(go.Scatter(x=k, y=log_cond, name="log10 cond(J)",                 **style), row=3, col=1)
    fig.update_yaxes(title_text="log10‖ΔP,ΔQ‖₂", title_font=dict(size=16),
                     title_standoff=10, automargin=True, gridcolor=GRID_SOFT, row=1, col=1)
    fig.update_yaxes(title_text="‖ΔVm,ΔVa‖₂", title_font=dict(size=16),
                     title_standoff=10, automargin=True, gridcolor=GRID_SOFT,
                     zeroline=True, zerolinewidth=1, row=2, col=1)
    fig.update_yaxes(title_text="log10 cond(J)", title_font=dict(size=16),
                     title_standoff=10, automargin=True, gridcolor=GRID_SOFT, row=3, col=1)
    fig.update_xaxes(title_text="NR step", tickfont=dict(size=13),
                     title_standoff=8, automargin=True, gridcolor=GRID_SOFT, row=3, col=1)
    fig.update_layout(plot_bgcolor=CARD, paper_bgcolor=BG, font=dict(color=FG, size=16),
                      height=520, margin=dict(l=70, r=20, t=70, b=90),
                      hovermode="x unified",
                      legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center",
                                  bgcolor="rgba(0,0,0,0)"))
    return fig

# ----------------- UI -----------------
st.set_page_config(page_title="NR ROC Explorer", page_icon="⚡", layout="wide")
st.markdown(
    f"""
    <style>
      .stApp {{ background:{BG}; color:{FG}; }}
      .stButton>button {{ background:#2b3243; color:{FG}; border:1px solid #3b4357; border-radius:8px; }}
      .card {{ background:{CARD}; border:1px solid {GRID}; border-radius:12px; padding:12px 16px; }}
    </style>
    """, unsafe_allow_html=True
)

st.title("Newton–Raphson Region of Convergence Viewer for a 2-Bus System")
st.caption("Interactive basins and NR trajectories for a simple 2-bus power-flow model.")

with st.expander("Help"):
    st.markdown("""
**How to use**
1) Choose **line impedance (Z)**.  
2) **Click the ROC map** to start Newton–Raphson from that (Vm, Va) initial guess.  
3) The one-line updates to the final operating point; diagnostics appear under the map.
""")

# Cache data (or error)
data = get_data()

# Debug sidebar
with st.sidebar:
    st.write("**Debug**")
    if data.error:
        st.error(data.error)
    else:
        st.write(f"Vm_range shape: {data.Vm_range.shape}")
        st.write(f"Va_range shape: {data.Va_range.shape}")
        st.write(f"Z_list len: {len(data.Z_list)}")
        try:
            z0, _ = build_combined_map(data, 0)
            st.write(f"ROC[0] finite count: {int(np.isfinite(z0).sum())}/{int(z0.size)}")
            st.write(f"ROC[0] raw shape: {None if z0 is None else z0.shape}")
            st.write(f"Heatmap expects z.T shape: ({len(data.Vm_range)}, {len(np.rad2deg(data.Va_range))})")
        except Exception as e:
            st.error(f"Precheck failed: {e}")

st.session_state.setdefault("trace_store", None)
st.session_state.setdefault("trace_points", None)

# Controls
if data.error:
    st.warning("Using controls is pointless until the data error is fixed (see sidebar).")
    z_idx = 0
else:
    z_idx = st.slider("Choose line impedance (Z index)",
                      min_value=0, max_value=len(data.Z_list)-1, value=0, step=1)

if st.button("Clear trace"):
    st.session_state["trace_store"] = None
    st.session_state["trace_points"] = None

# Current admittance (only if data is valid)
if data.error:
    Z = 1+0j
    G = B = 0.0
else:
    Z = data.Z_list[z_idx]
    Y = 1 / Z
    G, B = Y.real, Y.imag

# Layout
col1, col2 = st.columns([LEFT_COL_W/(LEFT_COL_W+ROC_W), ROC_W/(LEFT_COL_W+ROC_W)])

with col1:
    if data.error or not (st.session_state["trace_store"] and st.session_state["trace_store"].get("vm")):
        # Default to a quick NR run from (1.0,0) if data valid; else just show template
        if not data.error:
            tr_def, _ = honest_NR_trace(1.0, 0.0, G, B)
            Vm_star, Va_star = tr_def[-1]
        else:
            Vm_star, Va_star = 1.0, 0.0
    else:
        Vm_star = float(st.session_state["trace_store"]["vm"][-1])
        Va_star = float(st.session_state["trace_store"]["va"][-1])

    st.plotly_chart(make_oneline_figure(Vm_star, Va_star, G, B),
                    use_container_width=False, config={"displayModeBar": False})

with col2:
    st.write('<div class="card">Click anywhere on the ROC to compute the Newton–Raphson iteration from that initial (Vm, Va).</div>', unsafe_allow_html=True)

    base_roc = make_roc_fig(data, z_idx, st.session_state["trace_points"])

    clicked = None
    if HAS_PLOTLY_EVENTS and not data.error:
        pts = plotly_events(base_roc, click_event=True, hover_event=False,
                            select_event=False, override_height=ROC_H+40,
                            override_width=ROC_W, key="roc_click")
        if pts:
            # plotly returns {'curveNumber':0,'pointNumber':j,'x':Va_deg,'y':Vm}
            clicked = (float(pts[0]["y"]), float(pts[0]["x"]))
    else:
        if not HAS_PLOTLY_EVENTS:
            st.info("Install `streamlit-plotly-events` to click on the ROC. Using manual inputs.")
        c1, c2 = st.columns(2)
        Vm_manual = c1.number_input("Initial Vm (pu)", value=1.0, format="%.3f")
        Va_manual = c2.number_input("Initial Va (deg)", value=0.0, format="%.1f")
        if st.button("Run Newton from Vm, Va", key="run_manual"):
            clicked = (Vm_manual, Va_manual)

    if clicked is not None and not data.error:
        Vm0, Va0_deg = clicked
        Va0 = np.deg2rad(Va0_deg)

        trace_points, success = honest_NR_trace(Vm0, Va0, G, B)
        st.session_state["trace_points"] = trace_points
        st.session_state["trace_store"]  = compute_trace_diagnostics(trace_points, G, B)

        lines = [
            f"Initial guess -> Vm={Vm0:.4f}, Va={wrap_deg(Va0_deg):.2f}°",
            f"Convergence: {'SUCCESS' if success else 'FAIL'}",
            f"Iterations: {len(trace_points)}", "",
            "Trace (step, Vm, Va°):",
        ]
        for i, (vm, va) in enumerate(trace_points):
            lines.append(f"  {i:>2d}: {vm:.6f}, {wrap_deg(np.rad2deg(va)):.4f}")
        st.code("\n".join(lines), language="text")

        st.plotly_chart(make_roc_fig(data, z_idx, st.session_state["trace_points"]),
                        use_container_width=False, config={"displayModeBar": False})
        st.plotly_chart(make_diag_figure(st.session_state["trace_store"]),
                        use_container_width=False, config={"displayModeBar": False})
    else:
        st.plotly_chart(make_diag_figure(None),
                        use_container_width=False, config={"displayModeBar": False})
