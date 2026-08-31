import pyvista as pv


def compute_streamline_tubes(mesh, density=40, max_length=None, base_radius=None, radius_factor=3.0):
    """Seed a line through the mesh's mid-depth axis and trace 3D streamlines
    along the max/min principal-eigenvector fields.

    Tube radius varies with the local eigenvalue magnitude (eig_max_abs /
    eig_min_abs), interpolated onto the streamline by the tracer, so larger
    eigenvalues render as visibly thicker tubes.

    max_length and base_radius default to fractions of the mesh's own
    bounding-box diagonal (mesh.length) rather than fixed absolute values, so
    the same defaults look reasonable whether the mesh spans millimeters
    (a battery cell) or meters (a beam)."""
    bbox_diag = mesh.length
    if max_length is None:
        max_length = 3.0 * bbox_diag
    if base_radius is None:
        base_radius = 0.001 * bbox_diag

    bounds = mesh.bounds
    y_min, y_max = bounds[2], bounds[3]
    inset = 0.02 * (y_max - y_min)
    # Seed through the mesh's own center in X/Z, not the global origin - a
    # mesh that isn't centered on (0, *, 0) (e.g. an anatomical geometry like
    # a heart) would otherwise have its seed line miss the solid geometry
    # entirely and produce zero streamlines.
    cx, cz = mesh.center[0], mesh.center[2]

    seed_line = pv.Line(
        pointa=(cx, y_min + inset, cz),
        pointb=(cx, y_max - inset, cz),
        resolution=max(int(density), 2),
    )

    stream_max = mesh.streamlines_from_source(
        seed_line, vectors="MaxEigen_Vector", max_length=max_length,
        integration_direction="both",
    )
    stream_min = mesh.streamlines_from_source(
        seed_line, vectors="MinEigen_Vector", max_length=max_length,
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
    return tube_max, tube_min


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
