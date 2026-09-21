import asyncio
import base64
import io
import os
from collections import OrderedDict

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

from tensor_viz.data_io import PROJECT_ROOT, discover_tensor_fields, list_datasets, list_timesteps, load_mesh, warp_mesh
from tensor_viz.tensor_analysis import (
    compute_principal_directions,
    compute_slice_trajectories,
    get_field_stats,
    validate_normal,
)
from tensor_viz.visualization import EIGEN_COMPONENTS, compute_streamline_tubes, compute_tensor_glyphs

pv.OFF_SCREEN = True

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

SECTION_TITLE_STYLE = "font-size: 14px; font-weight: 600; margin-top: 10px; margin-bottom: 4px;"


def section_title(text, first=False):
    style = SECTION_TITLE_STYLE if not first else SECTION_TITLE_STYLE.replace("margin-top: 10px", "margin-top: 4px")
    return html.Div(text, style=style)


class TensorViewerApp(TrameApp):
    def __init__(self, server=None):
        super().__init__(server, client_type="vue3")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self.plotter = pv.Plotter(off_screen=True)
        self.plotter.set_background("#f5f5f5")
        self.plotter.add_axes()
        self._actors = {}
        self._camera_initialized = False
        self._current_mesh_length = 1.0
        self._current_mesh = None
        # Serializes every heavy recompute (dataset switch, apply-changes,
        # export) against self.plotter. The client-side "disabled" bindings
        # on the controls that trigger these are only a convenience - two
        # triggers fired close enough together (e.g. clicking a dataset then
        # immediately Apply, before the first finishes) can otherwise start
        # two overlapping self.plotter.clear/add_mesh/render sequences,
        # leaving actors from one dataset mixed with a camera reset computed
        # for another. An asyncio.Lock makes the second wait for the first
        # instead of interleaving with it.
        #
        # Created lazily (see _get_scene_lock) rather than here: asyncio.Lock
        # binds to whatever event loop is current at construction time, and
        # __init__ runs before self.server.start() puts trame's own loop
        # running - a lock built here would silently bind to the wrong loop
        # and only fail once two triggers actually contended for it.
        self._scene_lock = None
        # Cache raw-loaded and eigen-decomposed meshes so that interactions
        # which don't actually change the dataset/timestep/field (seed
        # plane, density, warp scale, eigenvalue selection, ...) don't
        # re-read the file from disk or re-run the eigendecomposition every
        # time - both cleared on dataset switch (see _refresh_dataset_metadata)
        # and bounded in size so exploring many timesteps of a huge dataset
        # (e.g. the heart) can't grow memory unboundedly.
        self._raw_mesh_cache = OrderedDict()
        self._decomposed_mesh_cache = OrderedDict()
        self._mesh_cache_limit = 4

        self._dataset_options = [{"title": k, "value": k} for k in list_datasets()]
        default_dataset = list_datasets()[0]

        self.state.dataset_key = default_dataset
        self.state.dataset_options = self._dataset_options

        self.state.timestep = 0
        self.state.pending_timestep = 0
        self.state.density = 40
        self.state.pending_density = 40
        self.state.field_display_name = "-"
        self.state.eig_max_min = self.state.eig_max_max = "-"
        self.state.eig_mid_min = self.state.eig_mid_max = "-"
        self.state.eig_min_min = self.state.eig_min_max = "-"
        # Which principal components to trace/glyph. Max+min matches the
        # tool's original stress tension/compression framing; mid is opt-in
        # since a third overlapping set of streamlines/glyphs by default
        # would clutter the view.
        self.state.show_eig_max = True
        self.state.show_eig_mid = False
        self.state.show_eig_min = True
        self.state.show_geometry = True
        self.state.geometry_opacity = 0.15
        self.state.warp_factor = 1.0
        self.state.pending_warp_factor = 1.0
        self.state.display_mode = "Streamlines"
        self.state.glyph_density = 5
        self.state.pending_glyph_density = 5
        self.state.export_status = ""
        self.state.exporting = False
        self.state.active_tab = "3d"
        self.state.slice_image_src = ""
        self.state.slice_status = ""
        self.state.slice_generating = False
        self.state.slice_origin_x = 0.0
        self.state.slice_origin_y = 0.0
        self.state.slice_origin_z = 0.0
        self.state.slice_normal_x = 1.0
        self.state.slice_normal_y = 0.0
        self.state.slice_normal_z = 0.0
        self.state.slice_normal_error = ""
        self.state.slice_status_type = "success"
        self.state.show_slice_plane = True
        self.state.seed_origin_x = 0.0
        self.state.seed_origin_y = 0.0
        self.state.seed_origin_z = 0.0
        self.state.pending_seed_origin_x = 0.0
        self.state.pending_seed_origin_y = 0.0
        self.state.pending_seed_origin_z = 0.0
        self.state.seed_normal_x = 0.0
        self.state.seed_normal_y = 1.0
        self.state.seed_normal_z = 0.0
        self.state.pending_seed_normal_x = 0.0
        self.state.pending_seed_normal_y = 1.0
        self.state.pending_seed_normal_z = 0.0
        self.state.seed_normal_error = ""
        self.state.show_seed_plane = True
        self.state.scene_loading = False

        self._refresh_dataset_metadata()
        self._build_ui()
        self._update_scene()

        # Only display_mode, field_value, and the eigenvalue checkboxes stay
        # immediate: each is a single discrete click that already represents
        # the user's finished intent. Timestep, warp scale, seed density,
        # glyph density, and the seed origin/normal fields are staged
        # ("pending_*", see _build_ui) and only take effect through the
        # "Apply changes" button (_apply_pending_settings) - dragging a
        # slider or typing a multi-digit number into those used to fire one
        # full recompute per intermediate value.
        for var in (
            "display_mode", "field_value",
            "show_eig_max", "show_eig_mid", "show_eig_min",
        ):
            self.state.change(var)(self._on_scene_input_change)
        self.state.change("show_geometry")(self._on_geometry_visibility_change)
        self.state.change("geometry_opacity")(self._on_geometry_visibility_change)
        self.state.change("show_seed_plane")(self._on_seed_plane_visibility_change)
        self.state.change("dataset_key")(self._on_dataset_change)
        for var in (
            "slice_origin_x", "slice_origin_y", "slice_origin_z",
            "slice_normal_x", "slice_normal_y", "slice_normal_z",
            "show_slice_plane",
        ):
            self.state.change(var)(self._on_slice_plane_change)

    def _get_scene_lock(self):
        if self._scene_lock is None:
            self._scene_lock = asyncio.Lock()
        return self._scene_lock

    def _refresh_dataset_metadata(self):
        """(Re)discover timesteps and tensor fields for the currently
        selected dataset. Called on startup and whenever the dataset changes,
        since each dataset has its own timestep count and its own set of
        available point/cell tensor fields."""
        # A mesh cached under the old dataset's key is worthless once the
        # dataset changes, and for a large dataset (e.g. the heart) holding
        # onto it would just waste memory - drop everything rather than
        # trying to selectively invalidate.
        self._raw_mesh_cache.clear()
        self._decomposed_mesh_cache.clear()

        dataset_key = self.state.dataset_key
        n_timesteps = len(list_timesteps(dataset_key))

        # Goes through the cache (now empty for this dataset) rather than
        # load_mesh directly, so it's already warm for whatever renders
        # next - the dataset switch defaults the view back to timestep 0.
        probe_mesh = self._cached_raw_mesh(dataset_key, 0)
        fields = discover_tensor_fields(probe_mesh)
        self._field_options = [
            {"title": f"{f['name']}  ({f['association']}, {f['n_components']}-comp)", "value": f"{f['association']}:{f['name']}"}
            for f in fields
        ]

        # Default the slice plane to pass through the mesh's own center -
        # (0,0,0) only makes sense for geometry centered on the origin (like
        # the cantilever beam); other meshes (e.g. the artery) may not even
        # touch X=0, which would silently produce an empty 2D slice.
        center = probe_mesh.center

        with self.state.suppress_change_listeners(
            "timestep", "field_value",
            "slice_origin_x", "slice_origin_y", "slice_origin_z",
            "seed_origin_x", "seed_origin_y", "seed_origin_z",
        ):
            self.state.max_timestep = n_timesteps - 1
            self.state.timestep = 0
            self.state.pending_timestep = 0
            self.state.field_options = self._field_options
            self.state.field_value = self._field_options[0]["value"] if self._field_options else ""
            self.state.slice_origin_x = round(float(center[0]), 6)
            self.state.slice_origin_y = round(float(center[1]), 6)
            self.state.slice_origin_z = round(float(center[2]), 6)
            self.state.seed_origin_x = round(float(center[0]), 6)
            self.state.seed_origin_y = round(float(center[1]), 6)
            self.state.seed_origin_z = round(float(center[2]), 6)
            self.state.pending_seed_origin_x = round(float(center[0]), 6)
            self.state.pending_seed_origin_y = round(float(center[1]), 6)
            self.state.pending_seed_origin_z = round(float(center[2]), 6)

    async def _on_dataset_change(self, **kwargs):
        # Heavy meshes (e.g. the heart, ~674k points) take a long time to
        # load/process. That work is synchronous CPU-bound code, which would
        # otherwise block the whole asyncio event loop - including the
        # network write needed to show the "loading" overlay - so the data
        # computation runs in a background thread here. Only the final
        # plotter/render step runs back on the main thread: PyVista's
        # trame view push relies on the main thread's asyncio event loop and
        # crashes if touched from a worker thread.
        async with self._get_scene_lock():
            self.state.scene_loading = True
            self.state.flush()
            loop = asyncio.get_event_loop()

            def _work():
                self._refresh_dataset_metadata()
                return self._compute_scene_data()

            data = await loop.run_in_executor(None, _work)
            self._camera_initialized = False
            self._apply_scene_data(data)
            self.state.scene_loading = False
            self.state.flush()

    def _clear_actors(self):
        for actor in self._actors.values():
            self.plotter.remove_actor(actor)
        self._actors = {}

    def _current_field(self):
        assoc, _, name = self.state.field_value.partition(":")
        return name, assoc

    @staticmethod
    def _cache_put(cache, key, value, limit):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)

    def _cached_raw_mesh(self, dataset_key, timestep):
        key = (dataset_key, timestep)
        mesh = self._raw_mesh_cache.get(key)
        if mesh is None:
            mesh = load_mesh(dataset_key, timestep)
            self._cache_put(self._raw_mesh_cache, key, mesh, self._mesh_cache_limit)
        else:
            self._raw_mesh_cache.move_to_end(key)
        return mesh

    def _cached_principal_directions(self, dataset_key, timestep, field_name, association):
        """Eigen-decomposition depends only on (dataset, timestep, field),
        not on warp scale, seed plane, density, or which eigenvalues are
        selected - all of those recompute much cheaper downstream steps, so
        caching this step is what actually avoids reloading and
        re-decomposing the whole mesh on every unrelated slider tweak."""
        key = (dataset_key, timestep, association, field_name)
        mesh = self._decomposed_mesh_cache.get(key)
        if mesh is None:
            # .copy() so this cache entry owns its own point_data - the raw
            # mesh cache entry (and any other field's decomposed copy of the
            # same raw mesh) must stay untouched by the eigenvector arrays
            # compute_principal_directions adds in place.
            raw = self._cached_raw_mesh(dataset_key, timestep).copy(deep=True)
            mesh = compute_principal_directions(raw, field_name, association=association)
            self._cache_put(self._decomposed_mesh_cache, key, mesh, self._mesh_cache_limit)
        else:
            self._decomposed_mesh_cache.move_to_end(key)
        return mesh

    def _compute_scene_data(self):
        """Pure data computation for the current state (mesh load, tensor
        math, streamline/glyph geometry) - safe to run in a background
        thread, since none of it touches self.plotter. PyVista/VTK's
        rendering path (anything that calls self.plotter.render(), directly
        or via add_mesh/remove_actor) needs the asyncio event loop of the
        main thread to push updates to the browser, so it must never run
        off-thread - only _apply_scene_data below may touch self.plotter."""
        field_name, association = self._current_field()
        mesh = self._cached_principal_directions(
            self.state.dataset_key, int(self.state.timestep), field_name, association,
        )
        mesh = warp_mesh(mesh, factor=float(self.state.warp_factor))

        stats = get_field_stats(mesh)

        components = tuple(
            key for key, flag in (
                ("max", self.state.show_eig_max),
                ("mid", self.state.show_eig_mid),
                ("min", self.state.show_eig_min),
            ) if flag
        )

        mode = self.state.display_mode
        tubes, glyphs, seed_points = {}, {}, None
        seed_normal_error = ""
        if mode in ("Streamlines", "Both") and components:
            try:
                seed_origin = (
                    float(self.state.seed_origin_x), float(self.state.seed_origin_y), float(self.state.seed_origin_z),
                )
                seed_normal = (
                    float(self.state.seed_normal_x), float(self.state.seed_normal_y), float(self.state.seed_normal_z),
                )
            except (TypeError, ValueError):
                seed_normal_error = "Enter valid numeric seed plane origin/normal values."
            else:
                try:
                    tubes, seed_points = compute_streamline_tubes(
                        mesh, origin=seed_origin, normal=seed_normal, components=components,
                        density=int(self.state.density),
                    )
                except ValueError as exc:
                    seed_normal_error = str(exc)
        if mode in ("Glyphs", "Both") and components:
            tolerance = max(0.15 - int(self.state.glyph_density) * 0.013, 0.005)
            glyphs = compute_tensor_glyphs(mesh, components=components, tolerance=tolerance)

        return {
            "field_name": field_name, "mesh": mesh, "stats": stats,
            "tubes": tubes, "glyphs": glyphs,
            "seed_points": seed_points, "seed_normal_error": seed_normal_error,
        }

    def _apply_scene_data(self, data, push_view=True):
        """Push precomputed data into the plotter and render. Must run on
        the main thread (see _compute_scene_data).

        push_view=False skips the live image push to the browser (still
        renders the offscreen buffer, e.g. for a screenshot) - used by the
        mp4 export loop, which otherwise fires one image push per frame in
        rapid succession and floods the websocket faster than the browser
        can drain it, eventually resetting the connection mid-export."""
        self.state.field_display_name = data["field_name"]
        stats = data["stats"]
        self.state.eig_max_min = f"{stats['eig_max_min']:.3e}"
        self.state.eig_max_max = f"{stats['eig_max_max']:.3e}"
        self.state.eig_mid_min = f"{stats['eig_mid_min']:.3e}"
        self.state.eig_mid_max = f"{stats['eig_mid_max']:.3e}"
        self.state.eig_min_min = f"{stats['eig_min_min']:.3e}"
        self.state.eig_min_max = f"{stats['eig_min_max']:.3e}"
        self.state.seed_normal_error = data.get("seed_normal_error", "")

        mesh = data["mesh"]
        self._current_mesh_length = mesh.length
        self._current_mesh = mesh
        self._clear_actors()
        try:
            opacity = max(0.0, min(1.0, float(self.state.geometry_opacity)))
        except (TypeError, ValueError):
            opacity = 0.15
        self._actors["geometry"] = self.plotter.add_mesh(mesh, color="lightgray", opacity=opacity)
        self._actors["geometry"].visibility = bool(self.state.show_geometry)
        self._actors["bbox"] = self.plotter.add_bounding_box(color="black", line_width=1)

        for key, tube in data.get("tubes", {}).items():
            if tube is not None and tube.n_points > 0:
                self._actors[f"{key}_streamlines"] = self.plotter.add_mesh(
                    tube, color=EIGEN_COMPONENTS[key]["color"], smooth_shading=True,
                )

        for key, glyph in data.get("glyphs", {}).items():
            if glyph is not None and glyph.n_points > 0:
                self._actors[f"{key}_glyphs"] = self.plotter.add_mesh(
                    glyph, color=EIGEN_COMPONENTS[key]["color"], line_width=3,
                )

        seed_points = data.get("seed_points")
        if seed_points is not None and seed_points.n_points > 0:
            self._actors["seed_points"] = self.plotter.add_mesh(
                seed_points, style="points", point_size=6, color="black",
                render_points_as_spheres=True, opacity=0.6,
            )
            self._actors["seed_points"].visibility = bool(self.state.show_seed_plane)

        # _clear_actors() above wiped the slice-plane preview too - rebuild
        # it here (without its own render pass, since the render below
        # covers it) so it stays visible across every scene recompute.
        self._update_slice_plane_actor(render=False)

        if not self._camera_initialized:
            self.plotter.camera_position = "iso"
            self.plotter.reset_camera()
            self._camera_initialized = True

        self.plotter.render()
        if push_view and self.ctrl.view_update:
            self.ctrl.view_update()

    def _update_scene(self):
        """Synchronous convenience wrapper (compute + apply on the same
        thread) - used at startup and from other synchronous contexts."""
        self._apply_scene_data(self._compute_scene_data())

    async def _on_scene_input_change(self, **kwargs):
        async with self._get_scene_lock():
            self.state.scene_loading = True
            self.state.flush()
            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(None, self._compute_scene_data)
            self._apply_scene_data(data)
            self.state.scene_loading = False
            self.state.flush()

    async def _apply_pending_settings(self, **kwargs):
        """Copy every staged ("pending_*") control into the live state
        variable _compute_scene_data actually reads, then recompute once.
        None of the live variables below have their own change listener
        (see __init__), so these assignments are inert on their own - one
        click applies whatever combination of timestep/warp/seed
        plane/density the user staged, instead of one recompute per
        intermediate slider position or per keystroke."""
        self.state.timestep = self.state.pending_timestep
        self.state.warp_factor = self.state.pending_warp_factor
        self.state.density = self.state.pending_density
        self.state.glyph_density = self.state.pending_glyph_density
        self.state.seed_origin_x = self.state.pending_seed_origin_x
        self.state.seed_origin_y = self.state.pending_seed_origin_y
        self.state.seed_origin_z = self.state.pending_seed_origin_z
        self.state.seed_normal_x = self.state.pending_seed_normal_x
        self.state.seed_normal_y = self.state.pending_seed_normal_y
        self.state.seed_normal_z = self.state.pending_seed_normal_z
        await self._on_scene_input_change()

    async def _export_animation(self, **kwargs):
        async with self._get_scene_lock():
            # scene_loading=True for the whole export (not just `exporting`)
            # disables the other heavy-recompute controls (dataset, field,
            # warp, seed plane, ...) too; the _scene_lock above is the actual
            # (server-side) guarantee against a concurrent recompute racing
            # on the same plotter/actors, since the disabled bindings are
            # only a client-side convenience.
            self.state.exporting = True
            self.state.scene_loading = True
            self.state.export_status = ""
            self.state.flush()
            loop = asyncio.get_event_loop()

            saved_timestep = int(self.state.timestep)
            n_timesteps = len(list_timesteps(self.state.dataset_key))

            try:
                frames = []
                for i in range(n_timesteps):
                    # timestep no longer has a change listener of its own
                    # (see __init__ - it's only applied via pending_timestep
                    # and the Apply button), so writing it directly here is
                    # safe and doesn't need suppress_change_listeners.
                    self.state.timestep = i
                    # Compute (safe off-thread) and apply/screenshot (main
                    # thread only - see _compute_scene_data) for each frame
                    # in turn; the await between frames also gives the
                    # "Rendering frame i/N" status a chance to actually reach
                    # the browser.
                    data = await loop.run_in_executor(None, self._compute_scene_data)
                    # push_view=False: the offscreen render (for the
                    # screenshot below) still happens, but the live 3D view
                    # in the browser isn't pushed for every frame - doing so
                    # floods the websocket faster than the browser can drain
                    # it and resets the connection partway through export.
                    self._apply_scene_data(data, push_view=False)
                    frames.append(self.plotter.screenshot(return_img=True))
                    self.state.export_status = f"Rendering frame {i + 1}/{n_timesteps}..."
                    self.state.flush()

                self.state.timestep = saved_timestep
                self.state.pending_timestep = saved_timestep
                data = await loop.run_in_executor(None, self._compute_scene_data)
                self._apply_scene_data(data)

                out_path = os.path.join(OUTPUT_DIR, "principal_stress_animation.mp4")
                await loop.run_in_executor(None, lambda: imageio.mimsave(out_path, frames, fps=4))

                self.state.export_status = f"Animation saved to: {out_path}"
            except Exception as exc:
                self.state.export_status = f"Export failed: {exc}"
            finally:
                self.state.exporting = False
                self.state.scene_loading = False
                self.state.flush()

    async def _generate_2d_slice(self, **kwargs):
        self.state.slice_generating = True
        self.state.slice_status = ""
        self.state.flush()
        loop = asyncio.get_event_loop()

        def _work():
            field_name, association = self._current_field()
            timestep = int(self.state.timestep)
            mesh = self._cached_raw_mesh(self.state.dataset_key, timestep)
            mesh = warp_mesh(mesh, factor=float(self.state.warp_factor))

            try:
                origin = (float(self.state.slice_origin_x), float(self.state.slice_origin_y), float(self.state.slice_origin_z))
                normal = (float(self.state.slice_normal_x), float(self.state.slice_normal_y), float(self.state.slice_normal_z))
            except (TypeError, ValueError):
                return None, timestep, field_name, "Enter valid numeric origin/normal values."

            try:
                data = compute_slice_trajectories(mesh, field_name, association=association, origin=origin, normal=normal)
            except ValueError as exc:
                return None, timestep, field_name, str(exc)

            u_min, u_max = data["u_min"], data["u_max"]
            v_min, v_max = data["v_min"], data["v_max"]

            fig, ax = plt.subplots(figsize=(10, 3.2))
            ax.set_facecolor("#f5f5f5")
            for lu, lv in data["max_lines"]:
                ax.plot(lu, lv, color="#cc1515", lw=0.9, alpha=0.85)
            for lu, lv in data["min_lines"]:
                ax.plot(lu, lv, color="#1530cc", lw=0.9, alpha=0.85)

            ax.plot([u_min, u_max], [v_max, v_max], "k-", lw=1.5)
            ax.plot([u_min, u_max], [v_min, v_min], "k-", lw=1.5)
            ax.plot([u_min, u_min], [v_min, v_max], "k-", lw=1.0)
            ax.plot([u_max, u_max], [v_min, v_max], "k-", lw=1.0)

            pad = 0.1 * max(u_max - u_min, v_max - v_min, 1e-12)
            ax.set_xlim(u_min - pad, u_max + pad)
            ax.set_ylim(v_min - pad, v_max + pad)
            ax.set_xlabel("u (in-plane axis 1)", fontsize=10)
            ax.set_ylabel("v (in-plane axis 2)", fontsize=10)
            ax.set_title(
                f"Principal trajectories: {field_name}, timestep {timestep}\n"
                f"origin={origin}, normal={normal}",
                fontsize=10, fontweight="bold",
            )
            ax.set_aspect("equal")
            ax.legend(handles=[
                mpatches.Patch(color="#cc1515", label="Max principal"),
                mpatches.Patch(color="#1530cc", label="Min principal"),
            ], loc="upper right", fontsize=8, framealpha=0.95)
            fig.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150)
            plt.close(fig)
            buf.seek(0)
            encoded = base64.b64encode(buf.read()).decode("ascii")
            return encoded, timestep, field_name, None

        encoded, timestep, field_name, error = await loop.run_in_executor(None, _work)
        if error:
            self.state.slice_status = error
            self.state.slice_status_type = "error"
        else:
            self.state.slice_image_src = f"data:image/png;base64,{encoded}"
            self.state.slice_status = f"Generated for timestep {timestep}, field '{field_name}'."
            self.state.slice_status_type = "success"
        self.state.slice_generating = False
        self.state.flush()

    def _on_geometry_visibility_change(self, **kwargs):
        geometry = self._actors.get("geometry")
        if geometry is not None:
            geometry.visibility = bool(self.state.show_geometry)
            try:
                geometry.prop.opacity = max(0.0, min(1.0, float(self.state.geometry_opacity)))
            except (TypeError, ValueError):
                pass
            self.plotter.render()
            if self.ctrl.view_update:
                self.ctrl.view_update()

    def _on_seed_plane_visibility_change(self, **kwargs):
        seed_points = self._actors.get("seed_points")
        if seed_points is not None:
            seed_points.visibility = bool(self.state.show_seed_plane)
            self.plotter.render()
            if self.ctrl.view_update:
                self.ctrl.view_update()

    def _update_slice_plane_actor(self, render=True):
        """(Re)build the translucent preview showing where the 2D slice cut
        currently sits in 3D, so the user doesn't have to guess or generate
        the 2D diagram just to see where it will cut.

        Renders the mesh's actual cross-section at that plane (via
        mesh.slice, the same call the 2D trajectory diagram itself uses),
        rather than a same-size flat square guessed from the mesh's overall
        bounding-box diagonal - a fixed square looks plausible for a compact
        mesh but is a poor stand-in for the real cut shape on an elongated
        or curved geometry, and gives no visual indication when the plane
        misses the geometry entirely. Slicing an already-computed mesh is
        cheap, so this still runs synchronously on the main thread rather
        than through the background-thread pipeline used for the heavy
        tensor/streamline computation."""
        if "slice_plane" in self._actors:
            self.plotter.remove_actor(self._actors["slice_plane"])
            del self._actors["slice_plane"]

        if not self.state.show_slice_plane:
            self.state.slice_normal_error = ""
        else:
            try:
                origin = (float(self.state.slice_origin_x), float(self.state.slice_origin_y), float(self.state.slice_origin_z))
                normal = (float(self.state.slice_normal_x), float(self.state.slice_normal_y), float(self.state.slice_normal_z))
            except (TypeError, ValueError):
                self.state.slice_normal_error = "Enter valid numeric origin/normal values."
            else:
                try:
                    validate_normal(normal)
                except ValueError as exc:
                    self.state.slice_normal_error = str(exc)
                else:
                    sliced = self._current_mesh.slice(normal=normal, origin=origin) if self._current_mesh is not None else None
                    if sliced is None or sliced.n_points == 0:
                        self.state.slice_normal_error = "The slice plane does not intersect the mesh geometry."
                    else:
                        self.state.slice_normal_error = ""
                        self._actors["slice_plane"] = self.plotter.add_mesh(
                            sliced, color="#ffb300", opacity=0.35, show_edges=True, edge_color="#ffb300", line_width=2,
                        )

        if render:
            self.plotter.render()
            if self.ctrl.view_update:
                self.ctrl.view_update()

    def _on_slice_plane_change(self, **kwargs):
        self._update_slice_plane_actor(render=True)

    def _build_ui(self):
        with SinglePageWithDrawerLayout(self.server, width=340) as layout:
            layout.title.set_text("Principal Tensor Viewer")

            with layout.drawer:
                section_title("Dataset", first=True)
                v3.VSelect(
                    v_model=("dataset_key", self.state.dataset_key),
                    items=("dataset_options", self._dataset_options),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    hide_details=True,
                    disabled=("scene_loading", False),
                    classes="mb-3",
                )

                section_title("Tensor field")
                v3.VAutocomplete(
                    v_model=("field_value", self.state.field_value),
                    items=("field_options", self._field_options),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    hide_details=True,
                    disabled=("scene_loading", False),
                    classes="mb-3",
                )

                section_title("Display mode")
                with v3.VBtnToggle(
                    v_model=("display_mode", "Streamlines"),
                    mandatory=True,
                    dense=True,
                    disabled=("scene_loading", False),
                    classes="mb-4",
                    style="width: 100%;",
                ):
                    with v3.VBtn(value="Streamlines", style="flex: 1;"):
                        html.Span("Streamlines")
                    with v3.VBtn(value="Glyphs", style="flex: 1;"):
                        html.Span("Glyphs")
                    with v3.VBtn(value="Both", style="flex: 1;"):
                        html.Span("Both")

                section_title("Principal components")
                with v3.VRow(dense=True, classes="mb-2", no_gutters=True):
                    with v3.VCol(cols=4):
                        v3.VCheckbox(
                            v_model=("show_eig_max", True),
                            label="Max", color="#cc1515",
                            density="compact", hide_details=True,
                            disabled=("scene_loading", False),
                        )
                    with v3.VCol(cols=4):
                        v3.VCheckbox(
                            v_model=("show_eig_mid", False),
                            label="Mid", color="#1f9e4a",
                            density="compact", hide_details=True,
                            disabled=("scene_loading", False),
                        )
                    with v3.VCol(cols=4):
                        v3.VCheckbox(
                            v_model=("show_eig_min", True),
                            label="Min", color="#1530cc",
                            density="compact", hide_details=True,
                            disabled=("scene_loading", False),
                        )
                html.Div(
                    "Each shown independently at its own scale, so a much "
                    "smaller component doesn't vanish next to a larger one.",
                    classes="text-caption mb-2",
                    style="opacity: 0.7;",
                )

                v3.VDivider(classes="mb-3")

                section_title("Time & data")
                v3.VSlider(
                    v_model=("pending_timestep", 0),
                    min=0, max=("max_timestep", self.state.max_timestep), step=1,
                    label="Timestep", thumb_label=True, dense=True, hide_details=True,
                    disabled=("scene_loading", False),
                    classes="mb-3",
                )
                v3.VSlider(
                    v_model=("pending_warp_factor", 1.0),
                    min=0, max=3, step=0.25,
                    label="Warp scale", thumb_label=True, dense=True, hide_details=True,
                    disabled=("scene_loading", False),
                    classes="mb-3",
                )

                v3.VDivider(classes="mb-3")

                with html.Div(style=("display_mode !== 'Glyphs' ? '' : 'display:none;'",)):
                    section_title("Streamlines")
                    v3.VSwitch(
                        v_model=("show_seed_plane", True),
                        label="Show seed plane",
                        dense=True, hide_details=True,
                        classes="mb-2",
                    )
                    html.Div("Seed plane origin", classes="text-caption", style="opacity:0.7;")
                    with v3.VRow(dense=True, classes="mb-1", no_gutters=True):
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_origin_x", 0.0), type="number", label="x", density="compact", hide_details=True, disabled=("scene_loading", False))
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_origin_y", 0.0), type="number", label="y", density="compact", hide_details=True, disabled=("scene_loading", False))
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_origin_z", 0.0), type="number", label="z", density="compact", hide_details=True, disabled=("scene_loading", False))
                    html.Div("Seed plane normal", classes="text-caption mt-2", style="opacity:0.7;")
                    with v3.VRow(dense=True, classes="mb-2", no_gutters=True):
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_normal_x", 0.0), type="number", label="x", density="compact", hide_details=True, disabled=("scene_loading", False))
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_normal_y", 1.0), type="number", label="y", density="compact", hide_details=True, disabled=("scene_loading", False))
                        with v3.VCol():
                            v3.VTextField(v_model=("pending_seed_normal_z", 0.0), type="number", label="z", density="compact", hide_details=True, disabled=("scene_loading", False))
                    v3.VAlert(
                        "{{ seed_normal_error }}",
                        type="error", density="compact", variant="tonal",
                        style=("seed_normal_error ? '' : 'display:none;'",),
                        classes="mb-2",
                    )
                    v3.VSlider(
                        v_model=("pending_density", 40),
                        min=5, max=100, step=5,
                        label="Seed density", thumb_label=True, dense=True, hide_details=True,
                        disabled=("scene_loading", False),
                        classes="mb-3",
                    )

                with html.Div(style=("display_mode !== 'Streamlines' ? '' : 'display:none;'",)):
                    section_title("Glyphs")
                    v3.VSlider(
                        v_model=("pending_glyph_density", 5),
                        min=1, max=10, step=1,
                        label="Glyph density", thumb_label=True, dense=True, hide_details=True,
                        disabled=("scene_loading", False),
                        classes="mb-3",
                    )

                v3.VBtn(
                    "Apply changes",
                    click=self._apply_pending_settings,
                    disabled=("scene_loading", False),
                    loading=("scene_loading", False),
                    color="primary",
                    block=True,
                    classes="mb-1",
                )
                html.Div(
                    "Timestep, warp scale, seed plane, and density above only "
                    "take effect once you click this - so setting several of "
                    "them doesn't re-render the scene after each one.",
                    classes="text-caption mb-3",
                    style="opacity: 0.7;",
                )

                v3.VDivider(classes="mb-3")

                section_title("Geometry")
                v3.VSwitch(
                    v_model=("show_geometry", True),
                    label="Show geometry",
                    dense=True, hide_details=True,
                    classes="mb-2",
                )
                v3.VTextField(
                    v_model=("geometry_opacity", 0.15),
                    type="number",
                    label="Opacity (0.0 - 1.0)",
                    density="compact",
                    hide_details=True,
                    style="max-width: 160px;",
                    raw_attrs=['step="0.05"', 'min="0"', 'max="1"'],
                    classes="mb-3",
                )

                v3.VDivider(classes="mb-3")

                section_title("2D Slice")
                v3.VSwitch(
                    v_model=("show_slice_plane", True),
                    label="Show slice plane in 3D",
                    dense=True, hide_details=True,
                    classes="mb-2",
                )
                html.Div("Origin", classes="text-caption", style="opacity:0.7;")
                with v3.VRow(dense=True, classes="mb-1", no_gutters=True):
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_origin_x", 0.0), type="number", label="x", density="compact", hide_details=True)
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_origin_y", 0.0), type="number", label="y", density="compact", hide_details=True)
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_origin_z", 0.0), type="number", label="z", density="compact", hide_details=True)
                html.Div("Normal", classes="text-caption mt-2", style="opacity:0.7;")
                with v3.VRow(dense=True, classes="mb-2", no_gutters=True):
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_normal_x", 1.0), type="number", label="x", density="compact", hide_details=True)
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_normal_y", 0.0), type="number", label="y", density="compact", hide_details=True)
                    with v3.VCol():
                        v3.VTextField(v_model=("slice_normal_z", 0.0), type="number", label="z", density="compact", hide_details=True)
                v3.VAlert(
                    "{{ slice_normal_error }}",
                    type="error", density="compact", variant="tonal",
                    style=("slice_normal_error ? '' : 'display:none;'",),
                    classes="mb-2",
                )
                v3.VBtn(
                    "Generate 2D slice diagram",
                    click=self._generate_2d_slice,
                    disabled=("slice_generating", False),
                    loading=("slice_generating", False),
                    block=True,
                    classes="mb-2",
                )
                v3.VAlert(
                    "{{ slice_status }}",
                    type=("slice_status_type", "success"), density="compact", variant="tonal",
                    style=("slice_status ? '' : 'display:none;'",),
                    classes="mb-2",
                )

                v3.VDivider(classes="mb-3")

                section_title("Animation")
                v3.VBtn(
                    "Export all timesteps (mp4)",
                    click=self._export_animation,
                    disabled=("exporting", False),
                    loading=("exporting", False),
                    block=True,
                    classes="mb-2",
                )
                v3.VAlert(
                    "{{ export_status }}",
                    type="success", density="compact", variant="tonal",
                    style=("export_status ? '' : 'display:none;'",),
                    classes="mb-2",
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
                            "2D Slice", variant="text",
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
                                # bottom-right, not bottom-left: the axes
                                # orientation widget (self.plotter.add_axes())
                                # sits in the bottom-left corner of this same
                                # view by default, and a left-anchored card
                                # would otherwise cover it.
                                style="position: absolute; right: 16px; bottom: 16px; z-index: 5; opacity: 0.95;",
                                classes="pa-2",
                            ):
                                with v3.VCardText(classes="pa-2", style="font-size: 15px; line-height: 1.6;"):
                                    html.Div("{{ field_display_name }}", style="font-weight: 700; margin-bottom: 4px;")
                                    with html.Div(style=("show_eig_max ? '' : 'display:none;'",)):
                                        with html.Div(classes="d-flex align-center"):
                                            html.Div(style="width:14px;height:14px;background:#cc1515;margin-right:8px;flex-shrink:0;")
                                            html.Div("Max principal: {{ eig_max_min }} .. {{ eig_max_max }}")
                                    with html.Div(style=("show_eig_mid ? '' : 'display:none;'",)):
                                        with html.Div(classes="d-flex align-center mt-1"):
                                            html.Div(style="width:14px;height:14px;background:#1f9e4a;margin-right:8px;flex-shrink:0;")
                                            html.Div("Mid principal: {{ eig_mid_min }} .. {{ eig_mid_max }}")
                                    with html.Div(style=("show_eig_min ? '' : 'display:none;'",)):
                                        with html.Div(classes="d-flex align-center mt-1"):
                                            html.Div(style="width:14px;height:14px;background:#1530cc;margin-right:8px;flex-shrink:0;")
                                            html.Div("Min principal: {{ eig_min_min }} .. {{ eig_min_max }}")
                                    html.Div(
                                        "Tube/glyph thickness ∝ |eigenvalue|",
                                        classes="mt-1",
                                        style="font-style: italic; opacity: 0.7; font-size: 12px;",
                                    )
                                    html.Div(
                                        "Black dots: streamline seed plane. Orange plane: 2D slice cut.",
                                        classes="mt-1",
                                        style="font-style: italic; opacity: 0.7; font-size: 12px;",
                                    )

                            with html.Div(
                                style=(
                                    "scene_loading ? "
                                    "'position:absolute; inset:0; z-index:10; display:flex; "
                                    "flex-direction:column; align-items:center; justify-content:center; "
                                    "background:rgba(245,245,245,0.85);' : 'display:none;'",
                                ),
                            ):
                                v3.VProgressCircular(indeterminate=True, size=64, width=6, color="primary")
                                html.Div(
                                    "Computing... (large meshes can take a while)",
                                    classes="mt-3",
                                    style="font-size: 14px; font-weight: 500; color: #333;",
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
                                "Uses the current Timestep, Warp scale, and Tensor field. Set the slice "
                                "Origin/Normal in the side panel, then click 'Generate 2D slice diagram'.",
                                classes="text-caption mt-2",
                                style="opacity: 0.7;",
                            )

