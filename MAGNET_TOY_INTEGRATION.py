"""
=============================================================================
HOW TO ADD THE 2D MAGNET TOY TO app.py
=============================================================================

Three changes to make:

  1. Import the module
  2. Add the toy figure + slider + caption to build_magnet_section()
  3. Wire up two callbacks (slider -> figure, click -> roll ball)

Each change is shown below as a copy-paste block.
"""

# =============================================================================
# CHANGE 1 -- ADD AT TOP OF app.py, NEAR THE OTHER IMPORTS
# =============================================================================

from magnet_toy_2d import make_magnet_toy_fig, roll_ball


# =============================================================================
# CHANGE 2 -- REPLACE YOUR build_magnet_section() WITH THIS VERSION
# =============================================================================
# The new version keeps the 3D plot at the top (visual hook), then adds an
# interactive 2D toy underneath. The two static PNGs are removed -- the 2D
# toy replaces them.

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


# =============================================================================
# CHANGE 3 -- ADD THESE TWO CALLBACKS TO THE CALLBACKS BLOCK
# =============================================================================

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


# =============================================================================
# CHANGE 4 -- ADD CSS TO assets/style.css
# =============================================================================

CSS_TO_ADD = """
/* -- Magnet toy ------------------------------------------------------------ */
.toy-title {
  font-size: 17px;
  font-weight: 600;
  margin: 0 0 var(--s-2) 0;
  color: var(--ink);
}

.toy-caption {
  font-size: 14px;
  color: var(--ink-3);
  line-height: 1.55;
  margin: 0 0 var(--s-4) 0;
  max-width: 64ch;
}

.toy-status {
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--ink-2);
  background: var(--bg-alt);
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  padding: 8px 12px;
  margin-bottom: var(--s-3);
}

.toy-sliders {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--s-5);
  margin-top: var(--s-4);
  padding-top: var(--s-4);
  border-top: 1px solid var(--rule);
}

@media (max-width: 720px) {
  .toy-sliders { grid-template-columns: 1fr; }
}

.toy-slider-label {
  display: block;
  font-size: 12px;
  font-weight: 500;
  color: var(--ink-3);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: var(--s-3);
}

/* Match each slider's accent color to its magnet */
.toy-slider--a .rc-slider-track,
.toy-slider--a .rc-slider-handle {
  background-color: #F26419;
  border-color: #F26419;
}

.toy-slider--b .rc-slider-track,
.toy-slider--b .rc-slider-handle {
  background-color: #6A4C93;
  border-color: #6A4C93;
}
"""
