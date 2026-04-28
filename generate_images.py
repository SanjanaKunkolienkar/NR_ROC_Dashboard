# generate_magnet_views.py
from magnet_viz import make_magnet_fig_3d

# Base figure (start from your existing function)
fig = make_magnet_fig_3d()

# Remove axes titles, legends, and main title before exporting
def clean_figure(fig):
    fig.update_layout(
        title=None,
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        scene=dict(
            xaxis=dict(title="", showticklabels=False, visible=False),
            yaxis=dict(title="", showticklabels=False, visible=False),
            zaxis=dict(title="", showticklabels=False, visible=False),
        ),
    )
    return fig


# ============================================================
# 1. SIDE VIEW (ZOOMED PROFILE)
# ============================================================
fig_side = make_magnet_fig_3d()
fig_side = clean_figure(fig_side)

fig_side.update_layout(
    scene_camera=dict(
        # Lower y, closer in, looking across the valleys
        eye=dict(x=2.0, y=0.3, z=0.9),
        center=dict(x=0, y=0, z=-0.1),
        up=dict(x=0, y=0, z=1),
    ),
    # Crop to central region so view is tight
    scene=dict(
        xaxis=dict(range=[-2.2, 2.2]),
        yaxis=dict(range=[-2.0, 2.0]),
        zaxis=dict(range=[-2.0, 0.5]),
    )
)

fig_side.write_image("assets/magnet_side_view.png", width=1300, height=900)
print("Saved: assets/magnet_side_view.png")


# ============================================================
# 2. TOP VIEW (ZOOMED ORTHOGRAPHIC)
# ============================================================
fig_top = make_magnet_fig_3d()
fig_top = clean_figure(fig_top)

fig_top.update_layout(
    scene_camera=dict(
        eye=dict(x=0.0001, y=0.0001, z=3.0),  # straight overhead
        up=dict(x=0, y=1, z=0),
    ),
    scene=dict(
        xaxis=dict(range=[-2.2, 2.2]),
        yaxis=dict(range=[-2.0, 2.0]),
        zaxis=dict(visible=False),
    )
)

fig_top.write_image("assets/magnet_top_view.png", width=1300, height=900)
print("Saved: assets/magnet_top_view.png")
