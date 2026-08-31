"""
magnet_toy_2d.py
================

Interactive 2D analogue of the ROC explorer. Two magnets sit on a table;
the student clicks anywhere to drop a ball and watch it roll downhill
(gradient descent on a potential field) to the nearest magnet.

This module exposes:

    BASIN_COLORS              -- (blue, red) palette. Deliberately no longer
                                 matched to the ROC map, which kept its
                                 original purple/orange scale
    MAGNET_A, MAGNET_B        -- locations of the two magnets
    GRID_X, GRID_Y            -- coordinate ranges
    compute_basins(strength_a, strength_b) -> 2D ndarray of {-1, +1}
    roll_ball(x0, y0, strength_a, strength_b) -> (xs, ys, target)
    make_magnet_toy_fig(strength_a, strength_b, trajectory=None) -> go.Figure

The "physics" is a simple potential V(x,y) = -sum(strength_i / |r - r_i|)
and the ball follows -grad(V) with a small step size. This isn't a faithful
magnet simulation -- it's a teaching tool. The point is to give the student
a click-to-drop interaction that mirrors click-to-start on the ROC.
"""

import numpy as np
import plotly.graph_objects as go


# ----- Geometry constants ---------------------------------------------------
MAGNET_A = np.array([-1.2, 0.0])   # left magnet (blue, "operational")
MAGNET_B = np.array([+1.2, 0.0])   # right magnet (red, "alternative")

X_MIN, X_MAX = -3.0, 3.0
Y_MIN, Y_MAX = -2.0, 2.0
GRID_RES = 161                      # heatmap resolution

# ----- Palette - matched to the ROC colorscale -----------------------------
COLOR_A = "#1F77B4"   # blue  (operational basin)
COLOR_A_SOFT = "#D6E6F2"
COLOR_B = "#C62828"   # red   (alternative basin)
COLOR_B_SOFT = "#F7DCDA"

# Two-stop colorscale gives a clean basin boundary, no gradient bleed
BASIN_COLORSCALE = [
    [0.0, COLOR_B_SOFT],
    [0.5, COLOR_B_SOFT],
    [0.5, COLOR_A_SOFT],
    [1.0, COLOR_A_SOFT],
]


# ----- Physics --------------------------------------------------------------
EPS = 0.08    # softening - keeps gradient finite at magnet centers


def potential(x, y, sa, sb):
    """Combined potential of the two magnets at point (x, y)."""
    rA = np.sqrt((x - MAGNET_A[0]) ** 2 + (y - MAGNET_A[1]) ** 2 + EPS ** 2)
    rB = np.sqrt((x - MAGNET_B[0]) ** 2 + (y - MAGNET_B[1]) ** 2 + EPS ** 2)
    return -sa / rA - sb / rB


def grad_potential(x, y, sa, sb):
    """Analytic gradient of `potential`."""
    dxA = x - MAGNET_A[0]
    dyA = y - MAGNET_A[1]
    rA = np.sqrt(dxA ** 2 + dyA ** 2 + EPS ** 2)
    dxB = x - MAGNET_B[0]
    dyB = y - MAGNET_B[1]
    rB = np.sqrt(dxB ** 2 + dyB ** 2 + EPS ** 2)
    gx = sa * dxA / rA ** 3 + sb * dxB / rB ** 3
    gy = sa * dyA / rA ** 3 + sb * dyB / rB ** 3
    return gx, gy


def compute_basins(strength_a=1.0, strength_b=1.0):
    """
    Label each grid cell by which magnet it falls into.
    Returns a 2D array with values +1 (magnet A) or -1 (magnet B).
    Cheap proxy: compare the per-magnet contribution to the potential.
    """
    xs = np.linspace(X_MIN, X_MAX, GRID_RES)
    ys = np.linspace(Y_MIN, Y_MAX, GRID_RES)
    X, Y = np.meshgrid(xs, ys)
    rA = np.sqrt((X - MAGNET_A[0]) ** 2 + (Y - MAGNET_A[1]) ** 2 + EPS ** 2)
    rB = np.sqrt((X - MAGNET_B[0]) ** 2 + (Y - MAGNET_B[1]) ** 2 + EPS ** 2)
    pull_a = strength_a / rA
    pull_b = strength_b / rB
    return xs, ys, np.where(pull_a >= pull_b, 1.0, -1.0)


def roll_ball(x0, y0, strength_a=1.0, strength_b=1.0,
              max_steps=200, step_size=0.04, capture_radius=0.18):
    """
    Roll a ball from (x0, y0) downhill on the potential field.
    Returns (xs, ys, target) where target is "A" or "B".
    """
    xs = [float(x0)]
    ys = [float(y0)]
    target = None

    x, y = float(x0), float(y0)
    for _ in range(max_steps):
        # Capture if close to either magnet
        dA = np.hypot(x - MAGNET_A[0], y - MAGNET_A[1])
        dB = np.hypot(x - MAGNET_B[0], y - MAGNET_B[1])
        if dA < capture_radius:
            target = "A"
            xs.append(MAGNET_A[0])
            ys.append(MAGNET_A[1])
            break
        if dB < capture_radius:
            target = "B"
            xs.append(MAGNET_B[0])
            ys.append(MAGNET_B[1])
            break

        # Gradient-descent step with normalization (smoother trajectories)
        gx, gy = grad_potential(x, y, strength_a, strength_b)
        gnorm = np.hypot(gx, gy)
        if gnorm < 1e-9:
            target = None
            break
        x -= step_size * gx / gnorm
        y -= step_size * gy / gnorm

        # Stay on the table
        x = np.clip(x, X_MIN, X_MAX)
        y = np.clip(y, Y_MIN, Y_MAX)

        xs.append(x)
        ys.append(y)

    if target is None:
        # Didn't reach a magnet; classify by who was nearest
        dA = np.hypot(xs[-1] - MAGNET_A[0], ys[-1] - MAGNET_A[1])
        dB = np.hypot(xs[-1] - MAGNET_B[0], ys[-1] - MAGNET_B[1])
        target = "A" if dA <= dB else "B"

    return np.array(xs), np.array(ys), target


# ----- Figure ---------------------------------------------------------------
def make_magnet_toy_fig(strength_a=1.0, strength_b=1.0,
                        trajectory=None, last_target=None):
    """
    Build the 2D magnet basin figure.

    Parameters
    ----------
    strength_a, strength_b : float
        Magnet strengths in [0.1, 2.0]-ish range.
    trajectory : (xs, ys) tuple of arrays, optional
        Path of the most recently dropped ball.
    last_target : "A" | "B" | None
        Which magnet captured the ball, for trajectory coloring.
    """
    xs, ys, basin = compute_basins(strength_a, strength_b)

    heat = go.Heatmap(
        x=xs, y=ys, z=basin,
        colorscale=BASIN_COLORSCALE,
        showscale=False,
        zmin=-1, zmax=1,
        hovertemplate=(
            "<span style='font-size:11px'>"
            "click here to drop a ball at<br>"
            "(x = %{x:.2f}, y = %{y:.2f})"
            "</span><extra></extra>"
        ),
    )

    fig = go.Figure([heat])

    # Magnet markers
    fig.add_trace(go.Scatter(
        x=[MAGNET_A[0]], y=[MAGNET_A[1]],
        mode="markers+text",
        marker=dict(size=22, color=COLOR_A, symbol="circle",
                    line=dict(width=2, color="white")),
        text=["A"],
        textposition="middle center",
        textfont=dict(size=12, color="white", family="system-ui"),
        hovertemplate=(
            f"Magnet A<br>strength: {strength_a:.2f}"
            "<extra></extra>"
        ),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[MAGNET_B[0]], y=[MAGNET_B[1]],
        mode="markers+text",
        marker=dict(size=22, color=COLOR_B, symbol="circle",
                    line=dict(width=2, color="white")),
        text=["B"],
        textposition="middle center",
        textfont=dict(size=12, color="white", family="system-ui"),
        hovertemplate=(
            f"Magnet B<br>strength: {strength_b:.2f}"
            "<extra></extra>"
        ),
        showlegend=False,
    ))

    # Trajectory (if provided)
    if trajectory is not None:
        tx, ty = trajectory
        if len(tx) > 1:
            line_color = COLOR_A if last_target == "A" else COLOR_B
            fig.add_trace(go.Scatter(
                x=tx, y=ty,
                mode="lines",
                line=dict(width=3, color="#1c1c1c"),
                hoverinfo="skip",
                showlegend=False,
            ))
            # Start marker
            fig.add_trace(go.Scatter(
                x=[tx[0]], y=[ty[0]],
                mode="markers",
                marker=dict(size=12, color="white",
                            line=dict(width=2.5, color="#1c1c1c"),
                            symbol="circle"),
                hovertemplate=(
                    f"start  ({tx[0]:.2f}, {ty[0]:.2f})"
                    "<extra></extra>"
                ),
                showlegend=False,
            ))
            # End marker (uses target color)
            fig.add_trace(go.Scatter(
                x=[tx[-1]], y=[ty[-1]],
                mode="markers",
                marker=dict(size=14, color=line_color,
                            line=dict(width=2, color="white"),
                            symbol="circle"),
                hovertemplate=(
                    f"captured by Magnet {last_target}"
                    "<extra></extra>"
                ),
                showlegend=False,
            ))

    fig.update_layout(
        template="plotly_white",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, system-ui, sans-serif",
                  color="#1c1c1c", size=13),
        margin=dict(l=50, r=20, t=20, b=50),
        height=420,
        xaxis=dict(
            title="x",
            range=[X_MIN, X_MAX],
            showgrid=False, zeroline=False,
            scaleanchor="y", scaleratio=1,
            tickfont=dict(size=11, color="#6b6b6b"),
            title_font=dict(size=12, color="#6b6b6b"),
        ),
        yaxis=dict(
            title="y",
            range=[Y_MIN, Y_MAX],
            showgrid=False, zeroline=False,
            tickfont=dict(size=11, color="#6b6b6b"),
            title_font=dict(size=12, color="#6b6b6b"),
        ),
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#dcdcdc",
            font=dict(family="ui-monospace, monospace",
                      size=11, color="#1c1c1c"),
        ),
        uirevision="magnet-toy",  # preserves zoom on re-render
    )

    return fig
