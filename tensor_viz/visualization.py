import numpy as np
import pyvista as pv

from tensor_viz.tensor_analysis import orthonormal_basis

# The three principal components a user can selectively show. Kept as a
# shared table (rather than duplicating branches per component in each
# function below) since streamlines, glyphs, and the UI legend all need the
# same vector/magnitude field names, color, and label per component.
EIGEN_COMPONENTS = {
    "max": {"vector": "MaxEigen_Vector", "abs": "eig_max_abs", "color": "#cc1515", "label": "Max principal"},
    "mid": {"vector": "MidEigen_Vector", "abs": "eig_mid_abs", "color": "#1f9e4a", "label": "Mid principal"},
    "min": {"vector": "MinEigen_Vector", "abs": "eig_min_abs", "color": "#1530cc", "label": "Min principal"},
}


def _seed_points_within_slice(mesh, origin, normal, e1, e2, resolution, edge_padding):
    """Seed points laid out on a regular (u, v) grid across the plane, kept
    only where the plane actually intersects the mesh.

    The previous approach projected the mesh's overall bounding-box corners
    onto the plane to size a seed rectangle. That is only a good proxy for
    the mesh's actual cross-section when the geometry roughly fills its own
    bounding box; for a shape that curves away from its own bounding box
    (e.g. the artery), the projected rectangle can be mostly or entirely
    empty space, silently producing seed points that sit outside the
    geometry and therefore no visible streamlines at all.

    Slicing the mesh with the same (origin, normal) plane gives the actual
    cross-section, and each candidate grid point is then tested directly
    against that cross-section's own cells (mesh.find_containing_cell,
    the same "is this point actually inside a real cell" query VTK uses
    internally) rather than against a convex hull of the cut's boundary
    points. That distinction matters for a hollow cross-section such as
    the artery's vessel wall: slicing it produces a ring (an annulus), and
    a convex-hull test has no notion of the hole in the middle, so it
    would happily place seeds in the empty lumen along with the actual
    tissue.

    Returns an (M, 3) array of seed points; empty if the plane does not
    intersect the mesh at all."""
    origin = np.asarray(origin, dtype=np.float64)
    sliced = mesh.slice(normal=normal, origin=origin)
    if sliced.n_points == 0:
        return np.empty((0, 3))

    rel = sliced.points - origin
    u = rel @ e1
    v = rel @ e2
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    pad_u = max((u_max - u_min) * edge_padding, 1e-9)
    pad_v = max((v_max - v_min) * edge_padding, 1e-9)
    u_vals = np.linspace(u_min - pad_u, u_max + pad_u, resolution + 1)
    v_vals = np.linspace(v_min - pad_v, v_max + pad_v, resolution + 1)
    uu, vv = np.meshgrid(u_vals, v_vals)
    candidates_uv = np.column_stack([uu.ravel(), vv.ravel()])
    candidates_3d = origin + candidates_uv[:, 0:1] * e1 + candidates_uv[:, 1:2] * e2

    cell_ids = np.atleast_1d(sliced.find_containing_cell(candidates_3d))
    return candidates_3d[cell_ids >= 0]


def compute_streamline_tubes(
    mesh, origin, normal, components=("max", "min"), density=40,
    max_length=None, base_radius=None, radius_factor=3.0, edge_padding=0.05,
):
    """Seed streamlines from a user-defined plane (origin, normal) and trace
    3D streamlines along whichever principal-eigenvector fields are selected
    in `components` (any subset of "max", "mid", "min").

    The seed plane's extent is fit to the mesh's own cross-section at that
    plane (see _seed_points_within_slice), plus a small edge_padding margin -
    sizing it from the overall bounding box, or even from the mesh's
    footprint projected onto the plane, can place seeds outside the geometry
    entirely for a shape that curves away from its own bounding box (e.g.
    the artery) or is much longer in one direction than another (e.g. the
    beam).

    `density` is interpreted as a target total seed count, matching the
    slider's old line-seeding semantics: the plane's per-axis grid
    resolution is its square root, so seed count stays roughly proportional
    to the slider instead of growing quadratically with it.

    Tube radius varies with the local eigenvalue magnitude of that
    component, interpolated onto the streamline by the tracer. VTK's tube
    filter scales radius from each scalar array's own min/max, so this
    already looks comparable across components even when e.g. the min
    principal values are orders of magnitude smaller than the max ones -
    no extra normalization needed here.

    max_length and base_radius default to fractions of the mesh's own
    bounding-box diagonal (mesh.length) rather than fixed absolute values,
    so the same defaults look reasonable whether the mesh spans millimeters
    (a battery cell) or meters (a beam).

    Returns (tubes, seed_points): tubes is a dict {component_key: tube_mesh}
    for each requested component; seed_points is the raw seed grid,
    returned so the caller can render it and show the user exactly where
    the streamlines start."""
    e1, e2 = orthonormal_basis(normal)

    bbox_diag = mesh.length
    if max_length is None:
        max_length = 3.0 * bbox_diag
    if base_radius is None:
        base_radius = 0.001 * bbox_diag

    resolution = max(int(round(float(density) ** 0.5)), 1)
    seed_points = _seed_points_within_slice(mesh, origin, normal, e1, e2, resolution, edge_padding)
    if len(seed_points) == 0:
        raise ValueError(
            "The seed plane does not intersect the mesh geometry. Move the "
            "origin so the plane actually cuts through the mesh."
        )
    seed_plane = pv.PolyData(seed_points)

    tubes = {}
    for key in components:
        comp = EIGEN_COMPONENTS[key]
        stream = mesh.streamlines_from_source(
            seed_plane, vectors=comp["vector"], max_length=max_length,
            integration_direction="both",
        )
        tubes[key] = (
            stream.tube(radius=base_radius, scalars=comp["abs"], radius_factor=radius_factor)
            if stream.n_points > 0 else stream
        )
    return tubes, seed_plane


def compute_tensor_glyphs(mesh, components=("max", "min"), tolerance=0.05, target_length=None):
    """Principal-direction cross glyphs: at a spatially thinned set of nodes,
    draw a line segment along each selected principal direction, scaled by
    its local eigenvalue magnitude.

    Each component gets its own scale factor derived from its own max
    magnitude, rather than one factor shared across components - sharing a
    factor (e.g. picking the larger of max/min magnitudes) would make
    whichever component has the smaller magnitude effectively invisible
    whenever the two differ by orders of magnitude, which is common for
    max vs. min principal values.

    tolerance is the vtkGlyph3D point-merging distance as a fraction of the
    bounding box diagonal (smaller = more glyphs). target_length is the
    world-space length of each component's largest glyph; by default it's a
    fraction of the mesh's own bounding-box diagonal (mesh.length) so glyphs
    scale correctly regardless of the mesh's physical units.

    Returns a dict {component_key: glyph_mesh} for each requested
    component."""
    bbox_diag = mesh.length
    if target_length is None:
        target_length = 0.08 * bbox_diag

    line = pv.Line(pointa=(-0.5, 0.0, 0.0), pointb=(0.5, 0.0, 0.0))
    glyphs = {}
    for key in components:
        comp = EIGEN_COMPONENTS[key]
        max_mag = float(mesh.point_data[comp["abs"]].max())
        if max_mag < 1e-12:
            glyphs[key] = pv.PolyData()
            continue
        factor = target_length / max_mag
        glyphs[key] = mesh.glyph(
            orient=comp["vector"], scale=comp["abs"], factor=factor,
            geom=line, tolerance=tolerance,
        )
    return glyphs
