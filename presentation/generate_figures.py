"""Regenerates the static PNG figures used by build_pdf.py, using the actual
tensor_viz pipeline (data_io / tensor_analysis / visualization) rather than
ad-hoc plotting, so the reproduction guide stays in sync with the app.

The cantilever beam (nodal_cauchy_stresses_xyz, timestep 10) is the running
example for most figures. The artery dataset is rendered separately, with a
slice plane that is deliberately not X=0, to show the generalized pipeline
actually working on a different geometry and a different tensor field rather
than just being described in prose.

Run manually when the pipeline or app styling changes:
    python presentation/generate_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

from tensor_viz.data_io import load_mesh, warp_mesh
from tensor_viz.tensor_analysis import compute_principal_directions, compute_slice_trajectories, get_field_stats
from tensor_viz.visualization import compute_streamline_tubes, compute_tensor_glyphs

pv.OFF_SCREEN = True

HERE = os.path.dirname(os.path.abspath(__file__))
BEAM = dict(dataset="Cantilever beam", field_name="nodal_cauchy_stresses_xyz", association="point", timestep=10)
ARTERY = dict(dataset="Artery", field_name="nodal_GL_strains_xyz", association="point", timestep=0)
WINDOW_SIZE = (900, 700)

_FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
_FONT_BOLD_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
_FONT = ImageFont.truetype(_FONT_PATH, 16)
_FONT_BOLD = ImageFont.truetype(_FONT_BOLD_PATH, 16)
_FONT_SMALL = ImageFont.truetype(_FONT_PATH, 12)


def _base_scene(spec, warp_factor):
    mesh = load_mesh(spec["dataset"], spec["timestep"])
    mesh = compute_principal_directions(mesh, spec["field_name"], association=spec["association"])
    mesh = warp_mesh(mesh, factor=warp_factor)
    return mesh


def _new_plotter():
    p = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    p.set_background("#f5f5f5")
    return p


def _draw_legend(img, field_name, stats, note="Tube/glyph thickness proportional to |eigenvalue|"):
    """Mirror the app's own bottom-left HTML legend (field name, max/min
    principal ranges, thickness note) directly onto the screenshot, matching
    the custom PIL-based legend used in place of PyVista's clipped built-in
    legend widget."""
    draw = ImageDraw.Draw(img, "RGBA")
    pad, box, line_h = 12, 14, 24
    lines = [
        (field_name, _FONT_BOLD, None),
        (f"Max principal: {stats['eig_max_min']:.3e} .. {stats['eig_max_max']:.3e}", _FONT, "#cc1515"),
        (f"Min principal: {stats['eig_min_min']:.3e} .. {stats['eig_min_max']:.3e}", _FONT, "#1530cc"),
    ]
    width = max(draw.textbbox((0, 0), text, font=font)[2] for text, font, _ in lines) + box + 3 * pad
    height = len(lines) * line_h + 2 * pad + 14
    x0, y0 = 16, img.height - height - 16
    draw.rectangle([x0, y0, x0 + width, y0 + height], fill=(255, 255, 255, 235), outline=(200, 200, 200, 255))
    y = y0 + pad
    for text, font, color in lines:
        tx = x0 + pad
        if color:
            draw.rectangle([tx, y + 3, tx + box, y + box + 3], fill=color)
            tx += box + 8
        draw.text((tx, y), text, font=font, fill="#222222")
        y += line_h
    draw.text((x0 + pad, y + 2), note, font=_FONT_SMALL, fill="#555555")
    return img


def render_warp_comparison():
    imgs = []
    for warp_factor, label in ((0.0, "Warp scale = 0 (reference)"), (1.0, "Warp scale = 1 (true deflection)")):
        mesh = _base_scene(BEAM, warp_factor)
        p = _new_plotter()
        p.add_mesh(mesh, color="lightgray", opacity=1.0)
        p.add_bounding_box(color="black", line_width=1)
        p.camera_position = "iso"
        p.reset_camera()
        arr = p.screenshot(return_img=True)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        draw.text((14, 10), label, font=_FONT_BOLD, fill="#222222")
        imgs.append(img)
        p.close()
    combined = Image.new("RGB", (imgs[0].width + imgs[1].width, imgs[0].height), "white")
    combined.paste(imgs[0], (0, 0))
    combined.paste(imgs[1], (imgs[0].width, 0))
    combined.save(os.path.join(HERE, "warp_comparison.png"))
    print("Saved warp_comparison.png")


def render_3d(spec, display_mode, out_name, opacity=0.15, density=40, glyph_tolerance=0.05, warp_factor=1.0):
    mesh = _base_scene(spec, warp_factor)
    stats = get_field_stats(mesh)
    p = _new_plotter()
    p.add_mesh(mesh, color="lightgray", opacity=opacity)
    p.add_bounding_box(color="black", line_width=1)

    if display_mode in ("Streamlines", "Both"):
        tube_max, tube_min = compute_streamline_tubes(mesh, density=density)
        if tube_max.n_points > 0:
            p.add_mesh(tube_max, color="#cc1515", smooth_shading=True)
        if tube_min.n_points > 0:
            p.add_mesh(tube_min, color="#1530cc", smooth_shading=True)
    if display_mode in ("Glyphs", "Both"):
        glyph_max, glyph_min = compute_tensor_glyphs(mesh, tolerance=glyph_tolerance)
        if glyph_max.n_points > 0:
            p.add_mesh(glyph_max, color="#cc1515", line_width=3)
        if glyph_min.n_points > 0:
            p.add_mesh(glyph_min, color="#1530cc", line_width=3)

    p.camera_position = "iso"
    p.reset_camera()
    arr = p.screenshot(return_img=True)
    p.close()

    img = Image.fromarray(arr)
    img = _draw_legend(img, spec["field_name"], stats)
    img.save(os.path.join(HERE, out_name))
    print(f"Saved {out_name}")


def render_2d_slice(spec, origin, normal, out_name, figsize=(10, 3.2)):
    mesh = load_mesh(spec["dataset"], spec["timestep"])
    mesh = warp_mesh(mesh, factor=1.0)
    data = compute_slice_trajectories(mesh, spec["field_name"], association=spec["association"], origin=origin, normal=normal)

    u_min, u_max = data["u_min"], data["u_max"]
    v_min, v_max = data["v_min"], data["v_max"]

    fig, ax = plt.subplots(figsize=figsize)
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
        f"Principal trajectories: {spec['field_name']}, timestep {spec['timestep']}\n"
        f"origin={origin}, normal={normal}",
        fontsize=10, fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.legend(handles=[
        mpatches.Patch(color="#cc1515", label="Max principal"),
        mpatches.Patch(color="#1530cc", label="Min principal"),
    ], loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, out_name), dpi=150)
    plt.close(fig)
    print(f"Saved {out_name}")


if __name__ == "__main__":
    render_warp_comparison()
    render_3d(BEAM, "Streamlines", "3d_streamlines.png")
    render_3d(BEAM, "Glyphs", "3d_glyphs.png")
    render_3d(BEAM, "Both", "3d_both.png")
    render_2d_slice(BEAM, origin=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), out_name="2d_slice.png")

    # A second dataset with a non-axis-aligned slice plane, to actually
    # demonstrate the generalized pipeline on different geometry and a
    # different field rather than only describing it.
    render_3d(ARTERY, "Streamlines", "artery_streamlines.png", opacity=0.2, density=30)
    render_2d_slice(
        ARTERY, origin=(0.05705, 0.05705, 0.0), normal=(0.3, 0.3, 1.0),
        out_name="artery_slice.png", figsize=(6, 5),
    )
