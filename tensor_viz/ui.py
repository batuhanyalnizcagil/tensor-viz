import base64
import io
import os

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from pyvista.trame.ui import plotter_ui
from trame.app import TrameApp
from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import html
from trame.widgets import vuetify3 as v3

from tensor_viz.data_io import PROJECT_ROOT, list_timesteps, load_mesh, warp_mesh
from tensor_viz.stress_analysis import (
    compute_2d_slice_trajectories,
    compute_principal_vectors,
    get_stress_stats,
)
from tensor_viz.visualization import compute_streamline_tubes, compute_tensor_glyphs

pv.OFF_SCREEN = True

N_TIMESTEPS = len(list_timesteps())
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


class TensorViewerApp(TrameApp):
    def __init__(self, server=None):
        super().__init__(server, client_type="vue3")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self.plotter = pv.Plotter(off_screen=True)
        self.plotter.set_background("#f5f5f5")
        self._actors = {}
        self._legend_added = False

        self.state.timestep = 0
        self.state.density = 40
        self.state.max_timestep = N_TIMESTEPS - 1
        self.state.sigma1_min = self.state.sigma1_max = "-"
        self.state.sigma3_min = self.state.sigma3_max = "-"
        self.state.show_beam = True
        self.state.beam_opacity = 15
        self.state.warp_factor = 1.0
        self.state.display_mode = "Streamlines"
        self.state.glyph_density = 5
        self.state.export_status = ""
        self.state.exporting = False
        self.state.active_tab = "3d"
        self.state.slice_image_src = ""
        self.state.slice_status = ""
        self.state.slice_generating = False

        self._build_ui()
        self._update_scene()

        for var in ("timestep", "density", "warp_factor", "display_mode", "glyph_density"):
            self.state.change(var)(self._on_scene_input_change)
        self.state.change("show_beam")(self._on_beam_visibility_change)
        self.state.change("beam_opacity")(self._on_beam_visibility_change)

    def _clear_actors(self):
        for actor in self._actors.values():
            self.plotter.remove_actor(actor)
        self._actors = {}

    def _update_scene(self):
        mesh = load_mesh(int(self.state.timestep))
        compute_principal_vectors(mesh)
        mesh = warp_mesh(mesh, factor=float(self.state.warp_factor))

        stats = get_stress_stats(mesh)
        self.state.sigma1_min = f"{stats['sigma1_min']:.3e}"
        self.state.sigma1_max = f"{stats['sigma1_max']:.3e}"
        self.state.sigma3_min = f"{stats['sigma3_min']:.3e}"
        self.state.sigma3_max = f"{stats['sigma3_max']:.3e}"

        mode = self.state.display_mode
        show_streamlines = mode in ("Streamlines", "Both")
        show_glyphs = mode in ("Glyphs", "Both")

        self._clear_actors()
        self._actors["beam"] = self.plotter.add_mesh(
            mesh, color="lightgray", opacity=self.state.beam_opacity / 100,
        )
        self._actors["beam"].visibility = self.state.show_beam
        self._actors["bbox"] = self.plotter.add_bounding_box(color="black", line_width=1)

        if show_streamlines:
            tube_t, tube_c = compute_streamline_tubes(mesh, density=int(self.state.density))
            if tube_t.n_points > 0:
                self._actors["tension"] = self.plotter.add_mesh(
                    tube_t, color="#cc1515", smooth_shading=True, label="Tension (sigma1)",
                )
            if tube_c.n_points > 0:
                self._actors["compression"] = self.plotter.add_mesh(
                    tube_c, color="#1530cc", smooth_shading=True, label="Compression (sigma3)",
                )

        if show_glyphs:
            tolerance = 0.15 - int(self.state.glyph_density) * 0.013
            glyph_t, glyph_c = compute_tensor_glyphs(mesh, tolerance=max(tolerance, 0.005))
            if glyph_t.n_points > 0:
                self._actors["glyph_tension"] = self.plotter.add_mesh(
                    glyph_t, color="#cc1515", line_width=3, label="Tension (sigma1)",
                )
            if glyph_c.n_points > 0:
                self._actors["glyph_compression"] = self.plotter.add_mesh(
                    glyph_c, color="#1530cc", line_width=3, label="Compression (sigma3)",
                )

        if not self._legend_added:
            self.plotter.add_legend(bcolor="white", face="rectangle", size=(0.3, 0.15), loc="upper right")
            self.plotter.add_axes()
            self.plotter.camera_position = "iso"
            self._legend_added = True

        self.plotter.render()
        if self.ctrl.view_update:
            self.ctrl.view_update()

    def _on_scene_input_change(self, **kwargs):
        self._update_scene()

    def _export_animation(self, **kwargs):
        saved_timestep = int(self.state.timestep)

        self.state.exporting = True
        self.state.export_status = "Rendering frame 1/{}...".format(N_TIMESTEPS)
        self.state.flush()

        frames = []
        for i in range(N_TIMESTEPS):
            self.state.timestep = i
            self._update_scene()
            frames.append(self.plotter.screenshot(return_img=True))
            self.state.export_status = f"Rendering frame {i + 1}/{N_TIMESTEPS}..."
            self.state.flush()

        out_path = os.path.join(OUTPUT_DIR, "principal_stress_animation.mp4")
        imageio.mimsave(out_path, frames, fps=4)

        self.state.timestep = saved_timestep
        self._update_scene()
        self.state.export_status = f"Saved: {out_path}"
        self.state.exporting = False

    def _generate_2d_slice(self, **kwargs):
        self.state.slice_generating = True
        self.state.slice_status = "Computing 2D slice trajectories..."
        self.state.flush()

        timestep = int(self.state.timestep)
        mesh = load_mesh(timestep)
        mesh = warp_mesh(mesh, factor=float(self.state.warp_factor))
        data = compute_2d_slice_trajectories(mesh)

        y_min, y_max = data["y_min"], data["y_max"]
        z_min, z_max = data["z_min"], data["z_max"]
        z_fixed = data["z_fixed"]

        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.set_facecolor("#f5f5f5")
        for tz, ty in data["t_lines"]:
            ax.plot(tz, ty, color="#cc1515", lw=0.9, alpha=0.85)
        for cz, cy in data["c_lines"]:
            ax.plot(cz, cy, color="#1530cc", lw=0.9, alpha=0.85)

        ax.fill_betweenx([y_min, y_max], z_fixed, z_fixed + 0.06, color="dimgray", alpha=0.9, zorder=5)
        for yh in np.linspace(y_min, y_max, 14):
            ax.plot([z_fixed + 0.06, z_fixed + 0.20], [yh, yh + 0.07], color="dimgray", lw=0.8, zorder=5)
        ax.text(z_fixed + 0.22, 0, "Fixed\nWall", va="center", fontsize=8, color="dimgray", style="italic")

        ax.plot([z_min, z_max], [y_max, y_max], "k-", lw=1.5)
        ax.plot([z_min, z_max], [y_min, y_min], "k-", lw=1.5)
        ax.plot([z_min, z_min], [y_min, y_max], "k-", lw=1.0)
        ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5, zorder=1)
        ax.text(z_min + 0.1, 0.015, "neutral axis", fontsize=7, color="gray", alpha=0.7)

        ax.set_xlim(z_min - 0.15, z_max + 0.45)
        ax.set_ylim(y_min - 0.35, y_max + 0.45)
        ax.set_xlabel("Z — Beam Length", fontsize=10)
        ax.set_ylabel("Y — Beam Depth", fontsize=10)
        ax.set_title(f"Principal Stress Trajectories (X=0 slice) — timestep {timestep}", fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.legend(handles=[
            mpatches.Patch(color="#cc1515", label="Tension (max principal)"),
            mpatches.Patch(color="#1530cc", label="Compression (min principal)"),
            mpatches.Patch(color="dimgray", label="Fixed wall"),
        ], loc="upper right", fontsize=8, framealpha=0.95)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("ascii")

        self.state.slice_image_src = f"data:image/png;base64,{encoded}"
        self.state.slice_status = f"Generated for timestep {timestep} (warp scale {self.state.warp_factor})"
        self.state.slice_generating = False

    def _on_beam_visibility_change(self, **kwargs):
        beam = self._actors.get("beam")
        if beam is not None:
            beam.visibility = self.state.show_beam
            beam.prop.opacity = self.state.beam_opacity / 100
            self.plotter.render()
            if self.ctrl.view_update:
                self.ctrl.view_update()

    def _build_ui(self):
        with SinglePageWithDrawerLayout(self.server, width=320) as layout:
            layout.title.set_text("Principal Stress Viewer")

            with layout.drawer:
                html.Div("Display mode", classes="text-caption mt-2 mb-1")
                with v3.VBtnToggle(
                    v_model=("display_mode", "Streamlines"),
                    mandatory=True,
                    dense=True,
                    classes="mb-4",
                    style="width: 100%;",
                ):
                    with v3.VBtn(value="Streamlines", style="flex: 1;"):
                        html.Span("Streamlines")
                    with v3.VBtn(value="Glyphs", style="flex: 1;"):
                        html.Span("Glyphs")
                    with v3.VBtn(value="Both", style="flex: 1;"):
                        html.Span("Both")

                v3.VDivider(classes="mb-3")

                html.Div("Time & data", classes="text-caption mb-1")
                v3.VSlider(
                    v_model=("timestep", 0),
                    min=0, max=self.state.max_timestep, step=1,
                    label="Timestep", thumb_label=True, dense=True, hide_details=True,
                    classes="mb-3",
                )
                v3.VSlider(
                    v_model=("warp_factor", 1.0),
                    min=0, max=3, step=0.25,
                    label="Warp scale", thumb_label=True, dense=True, hide_details=True,
                    classes="mb-3",
                )

                v3.VDivider(classes="mb-3")

                html.Div("Streamlines", classes="text-caption mb-1")
                v3.VSlider(
                    v_model=("density", 40),
                    min=5, max=100, step=5,
                    label="Seed density", thumb_label=True, dense=True, hide_details=True,
                    classes="mb-3",
                )

                html.Div("Glyphs", classes="text-caption mb-1")
                v3.VSlider(
                    v_model=("glyph_density", 5),
                    min=1, max=10, step=1,
                    label="Glyph density", thumb_label=True, dense=True, hide_details=True,
                    classes="mb-3",
                )

                v3.VDivider(classes="mb-3")

                html.Div("Beam", classes="text-caption mb-1")
                v3.VSwitch(
                    v_model=("show_beam", True),
                    label="Show beam",
                    dense=True, hide_details=True,
                    classes="mb-2",
                )
                v3.VSlider(
                    v_model=("beam_opacity", 15),
                    min=0, max=100, step=5,
                    label="Beam opacity", thumb_label=True, dense=True, hide_details=True,
                    classes="mb-3",
                )

                v3.VDivider(classes="mb-3")

                html.Div("2D Slice (X=0)", classes="text-caption mb-1")
                v3.VBtn(
                    "Generate 2D slice diagram",
                    click=self._generate_2d_slice,
                    disabled=("slice_generating", False),
                    loading=("slice_generating", False),
                    block=True,
                    classes="mb-2",
                )
                html.Div(
                    "{{ slice_status }}",
                    classes="text-caption",
                    style="opacity:0.7; word-break: break-all;",
                )

                v3.VDivider(classes="mb-3")

                html.Div("Animation", classes="text-caption mb-1")
                v3.VBtn(
                    "Export all timesteps (mp4)",
                    click=self._export_animation,
                    disabled=("exporting", False),
                    loading=("exporting", False),
                    block=True,
                    classes="mb-2",
                )
                html.Div(
                    "{{ export_status }}",
                    classes="text-caption",
                    style="opacity:0.7; word-break: break-all;",
                )

            with layout.content:
                with html.Div(style="display: flex; flex-direction: column; height: 100%;"):
                    with html.Div(style="display: flex; border-bottom: 1px solid rgba(0,0,0,0.12);"):
                        v3.VBtn(
                            "3D View", variant="text",
                            click="active_tab = '3d'",
                            classes=("active_tab === '3d' ? 'text-primary' : ''",),
                        )
                        v3.VBtn(
                            "2D Slice (X=0)", variant="text",
                            click="active_tab = '2d'",
                            classes=("active_tab === '2d' ? 'text-primary' : ''",),
                        )

                    with html.Div(
                        style=("active_tab === '3d' ? 'flex:1 1 auto; min-height:0; position:relative;' : 'display:none;'",),
                    ):
                        with v3.VContainer(fluid=True, classes="pa-0 fill-height", style="position: relative;"):
                            view = plotter_ui(self.plotter)
                            self.ctrl.view_update = view.update

                            with v3.VCard(
                                style="position: absolute; left: 16px; bottom: 16px; z-index: 5; opacity: 0.92;",
                                classes="pa-2",
                            ):
                                with v3.VCardText(classes="pa-1", style="font-size: 13px; line-height: 1.5;"):
                                    with html.Div(classes="d-flex align-center"):
                                        html.Div(style="width:12px;height:12px;background:#cc1515;margin-right:8px;flex-shrink:0;")
                                        html.Div("Tension σ₁: {{ sigma1_min }} .. {{ sigma1_max }}")
                                    with html.Div(classes="d-flex align-center mt-1"):
                                        html.Div(style="width:12px;height:12px;background:#1530cc;margin-right:8px;flex-shrink:0;")
                                        html.Div("Compression σ₃: {{ sigma3_min }} .. {{ sigma3_max }}")
                                    html.Div(
                                        "Tube thickness ∝ |principal stress|",
                                        classes="mt-1",
                                        style="font-style: italic; opacity: 0.7; font-size: 11px;",
                                    )

                    with html.Div(
                        style=("active_tab === '2d' ? 'flex:1 1 auto; min-height:0; overflow:auto;' : 'display:none;'",),
                    ):
                        with v3.VContainer(fluid=True, classes="pa-4"):
                            html.Img(
                                src=("slice_image_src", ""),
                                style="max-width: 100%; border: 1px solid #ddd; background: #fff;",
                            )
                            html.Div(
                                "Uses the current Timestep and Warp scale. Click 'Generate 2D slice diagram' in the side panel to (re)compute.",
                                classes="text-caption mt-2",
                                style="opacity: 0.7;",
                            )
