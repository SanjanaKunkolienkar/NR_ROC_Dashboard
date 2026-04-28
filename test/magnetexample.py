import numpy as np
import plotly.graph_objects as go


def make_magnet_fig_3d() -> go.Figure:
    """
    3D cartoon of the magnet analogy with different strengths.

    Magnet A (HV) and Magnet B (LV) sit at positions m1_xy and m2_xy.
    Their strengths set the depth and size of each basin of attraction.
    """

    # ------------------------------------------------------------
    # Magnet locations and strengths
    # ------------------------------------------------------------
    m1_xy = np.array([-0.5, -0.8])   # Magnet A  HV solution
    m2_xy = np.array([+1.4, +0.6])   # Magnet B  LV solution

    strength_HV = 1.5                # stronger magnet
    strength_LV = 0.7                # weaker magnet

    # Grid for the landscape
    xs = np.linspace(-3.0, 3.0, 80)
    ys = np.linspace(-3.0, 3.0, 80)
    X, Y = np.meshgrid(xs, ys)

    # Helper to interpolate z at arbitrary (x, y)
    def interp_z_from(Z, x, y):
        ix = np.argmin(np.abs(xs - x))
        iy = np.argmin(np.abs(ys - y))
        return float(Z[iy, ix])

    # ------------------------------------------------------------
    # Potential surface Z built from two Gaussian wells
    # Each well centered at its magnet location, scaled by strength
    # ------------------------------------------------------------
    sigma_HV = 0.9
    sigma_LV = 0.9

    dx1 = X - m1_xy[0]
    dy1 = Y - m1_xy[1]
    dx2 = X - m2_xy[0]
    dy2 = Y - m2_xy[1]

    well1 = strength_HV * np.exp(-(dx1 ** 2 + dy1 ** 2) / sigma_HV ** 2)
    well2 = strength_LV * np.exp(-(dx2 ** 2 + dy2 ** 2) / sigma_LV ** 2)

    # deeper wells give more negative potential
    Z = -(well1 + well2)
    Z = Z - Z.max() * 0.1

    def interp_z(x, y):
        return interp_z_from(Z, x, y)

    m1_z = interp_z(*m1_xy)
    m2_z = interp_z(*m2_xy)

    # ------------------------------------------------------------
    # Basin labels: which magnet dominates the potential at each point
    # ------------------------------------------------------------
    basin_numeric = np.where(well1 >= well2, 1, 0)  # 1 -> HV, 0 -> LV
    basin_name = np.where(
        well1 >= well2, "Magnet A (HV, stronger)", "Magnet B (LV, weaker)"
    )

    # ------------------------------------------------------------
    # Main landscape surface
    # ------------------------------------------------------------
    surface = go.Surface(
        x=xs,
        y=ys,
        z=Z,
        colorscale="Viridis",
        showscale=False,
        opacity=0.9,
        hovertemplate=(
            "x: %{x:.2f}<br>"
            "y: %{y:.2f}<br>"
            "Potential: %{z:.3f}<extra></extra>"
        ),
    )

    # ------------------------------------------------------------
    # ROC overlay: colored basins
    # ------------------------------------------------------------
    basin_color_surface = go.Surface(
        x=xs,
        y=ys,
        z=Z + 0.05,
        surfacecolor=basin_numeric,
        customdata=basin_name,
        colorscale=[
            [0.0, "#3455D1"],   # LV basin in blue
            [1.0, "#F28E2C"],   # HV basin in orange
        ],
        showscale=False,
        opacity=0.5,
        hovertemplate=(
            "x: %{x:.2f}<br>"
            "y: %{y:.2f}<br>"
            "Basin of: %{customdata}<extra></extra>"
        ),
    )

    # ------------------------------------------------------------
    # Magnet markers
    # ------------------------------------------------------------
    magnets = go.Scatter3d(
        x=[m1_xy[0], m2_xy[0]],
        y=[m1_xy[1], m2_xy[1]],
        z=[m1_z, m2_z],
        mode="markers+text",
        marker=dict(
            size=16,
            color=["#F58518", "#4C78A8"],
            symbol="circle",
            opacity=1.0,
        ),
        text=[
            f"Magnet A (HV, strength={strength_HV})",
            f"Magnet B (LV, strength={strength_LV})",
        ],
        textposition="top center",
        textfont=dict(size=13),
        name="Magnets",
        hovertemplate=(
            "%{text}<br>"
            "Location: (%{x:.2f}, %{y:.2f}, %{z:.3f})<extra></extra>"
        ),
    )

    # ------------------------------------------------------------
    # Starting points for balls
    # ------------------------------------------------------------
    starts = np.array([
        [-2.5,  2.2],
        [-2.4, -1.8],
        [-0.1,  2.7],
        [ 2.3,  2.0],
        [ 2.7, -2.3],
    ])

    # Gradient descent paths that roll into valleys
    def gradient_descent_path(x0, y0, n_steps=40, step_size=0.12):
        x = x0
        y = y0
        xs_path = [x]
        ys_path = [y]
        zs_path = [interp_z(x, y)]

        for _ in range(n_steps):
            eps = 1e-2
            zx_plus = interp_z(x + eps, y)
            zx_minus = interp_z(x - eps, y)
            zy_plus = interp_z(x, y + eps)
            zy_minus = interp_z(x, y - eps)

            dZdx = (zx_plus - zx_minus) / (2 * eps)
            dZdy = (zy_plus - zy_minus) / (2 * eps)

            x -= step_size * dZdx
            y -= step_size * dZdy

            xs_path.append(x)
            ys_path.append(y)
            zs_path.append(interp_z(x, y))

        return np.array(xs_path), np.array(ys_path), np.array(zs_path)

    path_traces = []
    for x0, y0 in starts:
        xs_path, ys_path, zs_path = gradient_descent_path(x0, y0)

        end_xy = np.array([xs_path[-1], ys_path[-1]])
        d1_end = np.linalg.norm(end_xy - m1_xy)
        d2_end = np.linalg.norm(end_xy - m2_xy)
        target_label = (
            f"Magnet A (HV, strength={strength_HV})"
            if d1_end <= d2_end
            else f"Magnet B (LV, strength={strength_LV})"
        )

        # path line
        path_traces.append(
            go.Scatter3d(
                x=xs_path,
                y=ys_path,
                z=zs_path,
                mode="lines",
                line=dict(width=4, color="rgba(0,0,0,0.55)"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # ball marker at the start
        path_traces.append(
            go.Scatter3d(
                x=[xs_path[0]],
                y=[ys_path[0]],
                z=[zs_path[0] + 0.02],
                mode="markers",
                marker=dict(
                    size=7,
                    color="#FFCC00",
                    symbol="circle",
                    opacity=1.0,
                    line=dict(width=1, color="rgba(0,0,0,0.6)"),
                ),
                showlegend=False,
                hovertemplate=(
                    "Starting point<br>"
                    "x: %{x:.2f}, y: %{y:.2f}<br>"
                    f"Rolls toward: {target_label}<extra></extra>"
                ),
            )
        )

    # ------------------------------------------------------------
    # Assemble figure
    # ------------------------------------------------------------
    fig = go.Figure(data=[surface, basin_color_surface, magnets, *path_traces])

    fig.update_layout(
        title="Magnet analogy with different strengths (basins of attraction)",
        scene=dict(
            xaxis_title="x (starting position)",
            yaxis_title="y (starting position)",
            zaxis_title="Potential (NR 'energy' landscape)",
            xaxis=dict(zeroline=False, gridcolor="rgba(0,0,0,0.1)"),
            yaxis=dict(zeroline=False, gridcolor="rgba(0,0,0,0.1)"),
            zaxis=dict(zeroline=False, gridcolor="rgba(0,0,0,0.1)"),
            aspectmode="manual",
            aspectratio=dict(x=1.2, y=1.2, z=0.7),
            camera=dict(
                eye=dict(x=1.6, y=1.8, z=1.4),
                up=dict(x=0, y=0, z=1),
            ),
        ),
        margin=dict(l=20, r=20, t=60, b=20),
        template="plotly_white",
        font=dict(size=14),
    )

    return fig


if __name__ == "__main__":
    fig = make_magnet_fig_3d()
    fig.show()
