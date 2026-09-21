import numpy as np
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial import Delaunay


def _as_point_field(mesh, field_name, association):
    """Return (mesh, raw_array) with the requested field available as point
    data. Cell data is converted (interpolated to points) so the rest of the
    pipeline - streamlines, glyphs, slicing - can stay point-based regardless
    of where the field originally lived."""
    if association == "cell":
        mesh = mesh.cell_data_to_point_data()
    raw = mesh.point_data[field_name].astype(np.float64)
    return mesh, raw


def assemble_tensor(raw):
    """Build an (N, 3, 3) symmetric tensor array from a 6- or 9-component
    field. 6 components are read as Voigt order XX, YY, ZZ, XY, YZ, XZ
    (the common convention for stress/strain tensors); 9 components are read
    as a full row-major 3x3 and symmetrized (eigh only uses one triangle
    anyway, but this keeps the array itself meaningful for other uses)."""
    n, n_components = raw.shape
    if n_components == 6:
        t = np.zeros((n, 3, 3))
        t[:, 0, 0] = raw[:, 0]
        t[:, 1, 1] = raw[:, 1]
        t[:, 2, 2] = raw[:, 2]
        t[:, 0, 1] = t[:, 1, 0] = raw[:, 3]
        t[:, 1, 2] = t[:, 2, 1] = raw[:, 4]
        t[:, 0, 2] = t[:, 2, 0] = raw[:, 5]
        return t
    if n_components == 9:
        t = raw.reshape(n, 3, 3)
        return 0.5 * (t + np.transpose(t, (0, 2, 1)))
    raise ValueError(f"Unsupported tensor field with {n_components} components (expected 6 or 9)")


def _consistent_sign(vec):
    """Flip each row of `vec` (N, 3) so its own largest-magnitude component
    is positive. An eigenvector's sign is mathematically arbitrary, and
    adjacent mesh points can land on opposite signs of the same direction;
    left alone this breaks streamline integration, which needs a locally
    consistent vector field to follow.

    Picking the sign from each vector's own dominant axis, rather than a
    fixed global axis such as z, keeps this well-defined for any mesh
    orientation: a fixed axis flips essentially at random (on floating-point
    noise) for any geometry or field whose principal directions happen to
    lie mostly in the plane perpendicular to that axis, which a hardcoded
    axis has no way to detect ahead of time."""
    dominant = np.argmax(np.abs(vec), axis=1)
    sign = np.sign(vec[np.arange(len(vec)), dominant])
    sign[sign == 0] = 1.0
    return vec * sign[:, None]


def compute_principal_directions(mesh, field_name, association="point"):
    """Eigen-decompose the chosen tensor field at every point and store all
    three principal directions and eigenvalues (max, mid, min) as new point
    data. Works for any 6- or 9-component nodal or cell field (stress,
    strain, or otherwise) - nothing here is specific to stress."""
    mesh, raw = _as_point_field(mesh, field_name, association)
    tensors = assemble_tensor(raw)

    eigvals, eigvecs = np.linalg.eigh(tensors)

    vec_max = _consistent_sign(eigvecs[:, :, 2].copy())
    vec_mid = _consistent_sign(eigvecs[:, :, 1].copy())
    vec_min = _consistent_sign(eigvecs[:, :, 0].copy())

    mesh.point_data["MaxEigen_Vector"] = vec_max
    mesh.point_data["MidEigen_Vector"] = vec_mid
    mesh.point_data["MinEigen_Vector"] = vec_min
    mesh.point_data["eig_max"] = eigvals[:, 2]
    mesh.point_data["eig_mid"] = eigvals[:, 1]
    mesh.point_data["eig_min"] = eigvals[:, 0]
    # Magnitude fields used to scale streamline/glyph thickness.
    mesh.point_data["eig_max_abs"] = np.abs(eigvals[:, 2])
    mesh.point_data["eig_mid_abs"] = np.abs(eigvals[:, 1])
    mesh.point_data["eig_min_abs"] = np.abs(eigvals[:, 0])
    return mesh


def get_field_stats(mesh):
    """Min/max of each of the three principal eigenvalues over the whole
    field."""
    stats = {}
    for key, arr_name in (("max", "eig_max"), ("mid", "eig_mid"), ("min", "eig_min")):
        arr = mesh.point_data[arr_name]
        stats[f"eig_{key}_min"] = float(arr.min())
        stats[f"eig_{key}_max"] = float(arr.max())
    return stats


def validate_normal(normal, tol=1e-9):
    """Raise ValueError with a clear message if `normal` is zero-length (or
    contains non-finite values), rather than letting a silent divide-by-zero
    produce NaNs or an empty result further down the pipeline. Shared by the
    2D slice and the streamline seed plane, since both take a user-entered
    normal vector."""
    n = np.asarray(normal, dtype=np.float64)
    if n.shape != (3,) or not np.all(np.isfinite(n)) or np.linalg.norm(n) < tol:
        raise ValueError("Normal vector cannot be zero-length. Enter a non-zero direction.")
    return n


def orthonormal_basis(normal):
    """Two unit vectors spanning the plane perpendicular to `normal`. Public
    (not just used internally for the 2D slice) since the streamline seed
    plane also needs to project the mesh onto a plane's local axes to size
    itself correctly."""
    n = validate_normal(normal)
    n = n / np.linalg.norm(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def compute_slice_trajectories(
    mesh, field_name, association="point", origin=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0),
    n_seed_u=18, n_seed_v=9, nu=300, nv=80, dt=None, n_steps=500,
):
    """Cut the mesh with an arbitrary plane (origin, normal), project the
    chosen tensor field onto that plane's local 2D basis, and trace
    max/min-principal trajectories in-plane with a custom RK4 integrator.
    Generalizes the old X=0-only slice to any geometry/orientation.

    The RK4 step size (dt) and the seed-grid inset from the slice's edges
    are derived from the slice's own in-plane extent when not given
    explicitly, rather than fixed absolute values - a slice through a small
    mesh (millimeters) needs a proportionally small step, or the tracer
    overshoots the whole domain in a single step and every seed produces an
    empty trajectory."""
    mesh, _ = _as_point_field(mesh, field_name, association)
    e1, e2 = orthonormal_basis(normal)

    sl = mesh.slice(normal=normal, origin=origin)
    raw_sl = sl.point_data[field_name].astype(np.float64)
    tensors_sl = assemble_tensor(raw_sl)

    basis = np.stack([e1, e2])  # (2, 3)
    t2 = np.einsum("ai,nij,bj->nab", basis, tensors_sl, basis)  # (N, 2, 2)

    rel = sl.points - np.asarray(origin)
    u_pts = rel @ e1
    v_pts = rel @ e2

    evals2, evecs2 = np.linalg.eigh(t2)

    vmax_u = evecs2[:, 0, 1].copy()
    vmax_v = evecs2[:, 1, 1].copy()
    vmin_u = evecs2[:, 0, 0].copy()
    vmin_v = evecs2[:, 1, 0].copy()

    flip_max = vmax_v < 0
    vmax_u[flip_max] *= -1
    vmax_v[flip_max] *= -1
    flip_min = vmin_u < 0
    vmin_u[flip_min] *= -1
    vmin_v[flip_min] *= -1

    u_min, u_max = u_pts.min(), u_pts.max()
    v_min, v_max = v_pts.min(), v_pts.max()
    plane_scale = max(u_max - u_min, v_max - v_min)
    if dt is None:
        dt = 0.01 * plane_scale
    u_grid = np.linspace(u_min, u_max, nu)
    v_grid = np.linspace(v_min, v_max, nv)
    uu, vv = np.meshgrid(u_grid, v_grid)
    pts2d = np.column_stack([v_pts, u_pts])

    def interp(v):
        return griddata(pts2d, v, (vv, uu), method="linear")

    vmu, vmv = interp(vmax_u), interp(vmax_v)
    vnu, vnv = interp(vmin_u), interp(vmin_v)

    hull = Delaunay(pts2d)
    flat = np.column_stack([vv.ravel(), uu.ravel()])
    inside = (hull.find_simplex(flat) >= 0).reshape(vv.shape)
    for arr in (vmu, vmv, vnu, vnv):
        arr[~inside] = np.nan

    def make_interps(comp_u, comp_v):
        iu = RegularGridInterpolator((v_grid, u_grid), np.nan_to_num(comp_u), bounds_error=False, fill_value=0.0)
        iv = RegularGridInterpolator((v_grid, u_grid), np.nan_to_num(comp_v), bounds_error=False, fill_value=0.0)
        return iu, iv

    def _step(iu, iv, u, v, prev):
        pt = np.array([[v, u]])
        cu = iu(pt)[0]
        cv = iv(pt)[0]
        mag = np.hypot(cu, cv)
        if mag < 1e-10:
            return None, None
        cu /= mag
        cv /= mag
        if prev is not None and prev[0] * cu + prev[1] * cv < 0:
            cu, cv = -cu, -cv
        return cu, cv

    def trace_direction(iu, iv, seed_u, seed_v, direction):
        pu, pv = [seed_u], [seed_v]
        u, v = seed_u, seed_v
        prev = None
        for _ in range(n_steps):
            if hull.find_simplex([[v, u]]) < 0:
                break
            cu, cv = _step(iu, iv, u, v, prev)
            if cu is None:
                break
            k1u, k1v = cu, cv
            k2u, k2v = _step(iu, iv, u + 0.5 * dt * direction * k1u, v + 0.5 * dt * direction * k1v, (k1u, k1v))
            if k2u is None:
                k2u, k2v = k1u, k1v
            k3u, k3v = _step(iu, iv, u + 0.5 * dt * direction * k2u, v + 0.5 * dt * direction * k2v, (k2u, k2v))
            if k3u is None:
                k3u, k3v = k2u, k2v
            k4u, k4v = _step(iu, iv, u + dt * direction * k3u, v + dt * direction * k3v, (k3u, k3v))
            if k4u is None:
                k4u, k4v = k3u, k3v
            du = direction * dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
            dv = direction * dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            u += du
            v += dv
            prev = (k1u, k1v)
            pu.append(u)
            pv.append(v)
        return np.array(pu), np.array(pv)

    def trace_full(iu, iv, su, sv):
        fu, fv = trace_direction(iu, iv, su, sv, +1)
        bu, bv = trace_direction(iu, iv, su, sv, -1)
        return np.concatenate([bu[::-1], fu[1:]]), np.concatenate([bv[::-1], fv[1:]])

    iu_max, iv_max = make_interps(vmu, vmv)
    iu_min, iv_min = make_interps(vnu, vnv)

    u_inset = 0.1 * (u_max - u_min)
    v_inset = 0.05 * (v_max - v_min)
    seed_us = np.linspace(u_min + u_inset, u_max - u_inset, n_seed_u)
    seed_vs = np.linspace(v_min + v_inset, v_max - v_inset, n_seed_v)

    max_lines, min_lines = [], []
    for su in seed_us:
        for sv in seed_vs:
            if hull.find_simplex([[sv, su]]) < 0:
                continue
            lu, lv = trace_full(iu_max, iv_max, su, sv)
            if len(lu) > 8:
                max_lines.append((lu, lv))
            lu, lv = trace_full(iu_min, iv_min, su, sv)
            if len(lu) > 8:
                min_lines.append((lu, lv))

    return {
        "max_lines": max_lines,
        "min_lines": min_lines,
        "u_min": u_min, "u_max": u_max,
        "v_min": v_min, "v_max": v_max,
    }
