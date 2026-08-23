import pyvista as pv


def compute_streamline_tubes(mesh, density=40, max_length=15.0, base_radius=0.005, radius_factor=3.0):
    """Seed a line through the beam depth (Y-axis) at mid-length and trace
    3D streamlines along the tension/compression principal directions.

    Tube radius varies with the local principal stress magnitude (sigma1_abs /
    sigma3_abs), interpolated onto the streamline by the tracer, so larger
    eigenvalues render as visibly thicker tubes."""
    bounds = mesh.bounds
    y_min, y_max = bounds[2], bounds[3]

    seed_line = pv.Line(
        pointa=(0.0, y_min + 0.05, 0.0),
        pointb=(0.0, y_max - 0.05, 0.0),
        resolution=max(int(density), 2),
    )

    stream_t = mesh.streamlines_from_source(
        seed_line, vectors="Tension_Vector", max_length=max_length,
        integration_direction="both",
    )
    stream_c = mesh.streamlines_from_source(
        seed_line, vectors="Compression_Vector", max_length=max_length,
        integration_direction="both",
    )

    tube_t = (
        stream_t.tube(radius=base_radius, scalars="sigma1_abs", radius_factor=radius_factor)
        if stream_t.n_points > 0 else stream_t
    )
    tube_c = (
        stream_c.tube(radius=base_radius, scalars="sigma3_abs", radius_factor=radius_factor)
        if stream_c.n_points > 0 else stream_c
    )
    return tube_t, tube_c


def compute_tensor_glyphs(mesh, tolerance=0.05, target_length=0.4):
    """Principal-stress cross glyphs: at a spatially thinned set of nodes,
    draw a line segment along the tension eigenvector and one along the
    compression eigenvector, each scaled by its local eigenvalue magnitude.
    Two perpendicular double-sided segments at a point form the classic
    'stress cross' used in structural visualization.

    tolerance is the vtkGlyph3D point-merging distance as a fraction of the
    bounding box diagonal (smaller = more glyphs). target_length is the
    world-space length (in mesh units) of the largest glyph, used to derive
    an auto scale factor from the current stress range."""
    max_mag = max(
        float(mesh.point_data["sigma1_abs"].max()),
        float(mesh.point_data["sigma3_abs"].max()),
    )
    if max_mag < 1e-12:
        empty = pv.PolyData()
        return empty, empty

    factor = target_length / max_mag
    line = pv.Line(pointa=(-0.5, 0.0, 0.0), pointb=(0.5, 0.0, 0.0))

    glyph_t = mesh.glyph(
        orient="Tension_Vector", scale="sigma1_abs", factor=factor,
        geom=line, tolerance=tolerance,
    )
    glyph_c = mesh.glyph(
        orient="Compression_Vector", scale="sigma3_abs", factor=factor,
        geom=line, tolerance=tolerance,
    )
    return glyph_t, glyph_c
