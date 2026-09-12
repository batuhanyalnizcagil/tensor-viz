import numpy as np
import pyvista as pv

from tensor_viz.tensor_analysis import orthonormal_basis


def _mesh_footprint_on_plane(mesh, origin, e1, e2):
    """Extent of the mesh's bounding box when projected onto the plane
    spanned by (e1, e2) through `origin`. Used to size the seed plane to
    the mesh's actual silhouette from that viewing direction, rather than a
    single fixed size - a mesh that's long in one direction and narrow in
    another (e.g. a beam) would otherwise get seeds scattered far outside
    its own geometry along the narrow axis."""
    b = mesh.bounds
    corners = np.array([
        [x, y, z]
        for x in (b[0], b[1]) for y in (b[2], b[3]) for z in (b[4], b[5])
    ])
    rel = corners - np.asarray(origin, dtype=np.float64)
    u = rel @ e1
    v = rel @ e2
    return u.min(), u.max(), v.min(), v.max()


def compute_streamline_tubes(
    mesh, origin, normal, density=40, max_length=None, base_radius=None,
    radius_factor=3.0, edge_padding=0.05,
):
    """Seed streamlines from a user-defined plane (origin, normal) and trace
    3D streamlines along the max/min principal-eigenvector fields.

    The seed plane's extent is fit to the mesh's own footprint when
    projected onto that plane (see _mesh_footprint_on_plane), plus a small
    edge_padding margin - sizing it as a single fraction of the overall
    bounding-box diagonal would scatter most seeds outside the geometry
    whenever the mesh is much longer in one direction than another (e.g. a
    beam), since the diagonal reflects the long axis even for a plane whose
    in-plane axes are the short ones.

    `density` is interpreted as a target total seed count, matching the
    slider's old line-seeding semantics: the plane's per-axis grid
    resolution is its square root, so seed count stays roughly proportional
    to the slider instead of growing quadratically with it.

    Tube radius varies with the local eigenvalue magnitude (eig_max_abs /
    eig_min_abs), interpolated onto the streamline by the tracer, so larger
    eigenvalues render as visibly thicker tubes.

    max_length and base_radius default to fractions of the mesh's own
    bounding-box diagonal (mesh.length) rather than fixed absolute values,
    so the same defaults look reasonable whether the mesh spans millimeters
    (a battery cell) or meters (a beam).

    Returns (tube_max, tube_min, seed_points): seed_points is the raw seed
    grid, returned so the caller can render it and show the user exactly
    where the streamlines start."""
    e1, e2 = orthonormal_basis(normal)

    bbox_diag = mesh.length
    if max_length is None:
        max_length = 3.0 * bbox_diag
    if base_radius is None:
        base_radius = 0.001 * bbox_diag

    origin = np.asarray(origin, dtype=np.float64)
    u_min, u_max, v_min, v_max = _mesh_footprint_on_plane(mesh, origin, e1, e2)
    pad_u = max((u_max - u_min) * edge_padding, 1e-9 * bbox_diag)
    pad_v = max((v_max - v_min) * edge_padding, 1e-9 * bbox_diag)

    resolution = max(int(round(float(density) ** 0.5)), 1)
    u_vals = np.linspace(u_min - pad_u, u_max + pad_u, resolution + 1)
    v_vals = np.linspace(v_min - pad_v, v_max + pad_v, resolution + 1)
    uu, vv = np.meshgrid(u_vals, v_vals)
    seed_points = origin + uu.ravel()[:, None] * e1 + vv.ravel()[:, None] * e2
    seed_plane = pv.PolyData(seed_points)

    stream_max = mesh.streamlines_from_source(
        seed_plane, vectors="MaxEigen_Vector", max_length=max_length,
        integration_direction="both",
    )
    stream_min = mesh.streamlines_from_source(
        seed_plane, vectors="MinEigen_Vector", max_length=max_length,
        integration_direction="both",
    )

    tube_max = (
        stream_max.tube(radius=base_radius, scalars="eig_max_abs", radius_factor=radius_factor)
        if stream_max.n_points > 0 else stream_max
    )
    tube_min = (
        stream_min.tube(radius=base_radius, scalars="eig_min_abs", radius_factor=radius_factor)
        if stream_min.n_points > 0 else stream_min
    )
    return tube_max, tube_min, seed_plane


def compute_tensor_glyphs(mesh, tolerance=0.05, target_length=None):
    """Principal-direction cross glyphs: at a spatially thinned set of nodes,
    draw a line segment along the max-eigenvector direction and one along the
    min-eigenvector direction, each scaled by its local eigenvalue magnitude.

    tolerance is the vtkGlyph3D point-merging distance as a fraction of the
    bounding box diagonal (smaller = more glyphs). target_length is the
    world-space length of the largest glyph; by default it's a fraction of
    the mesh's own bounding-box diagonal (mesh.length) so glyphs scale
    correctly regardless of the mesh's physical units."""
    bbox_diag = mesh.length
    if target_length is None:
        target_length = 0.08 * bbox_diag

    max_mag = max(
        float(mesh.point_data["eig_max_abs"].max()),
        float(mesh.point_data["eig_min_abs"].max()),
    )
    if max_mag < 1e-12:
        empty = pv.PolyData()
        return empty, empty

    factor = target_length / max_mag
    line = pv.Line(pointa=(-0.5, 0.0, 0.0), pointb=(0.5, 0.0, 0.0))

    glyph_max = mesh.glyph(
        orient="MaxEigen_Vector", scale="eig_max_abs", factor=factor,
        geom=line, tolerance=tolerance,
    )
    glyph_min = mesh.glyph(
        orient="MinEigen_Vector", scale="eig_min_abs", factor=factor,
        geom=line, tolerance=tolerance,
    )
    return glyph_max, glyph_min
