import numpy as np
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial import Delaunay


def compute_principal_vectors(mesh):
    """Reconstruct the 3x3 Cauchy stress tensor at each node and compute
    the max (tension) and min (compression) principal directions.
    Voigt order confirmed as XX, YY, ZZ, XY, YZ, XZ."""
    raw = mesh.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
    n = raw.shape[0]

    tensors = np.zeros((n, 3, 3))
    tensors[:, 0, 0] = raw[:, 0]
    tensors[:, 1, 1] = raw[:, 1]
    tensors[:, 2, 2] = raw[:, 2]
    tensors[:, 0, 1] = tensors[:, 1, 0] = raw[:, 3]
    tensors[:, 1, 2] = tensors[:, 2, 1] = raw[:, 4]
    tensors[:, 0, 2] = tensors[:, 2, 0] = raw[:, 5]

    eigvals, eigvecs = np.linalg.eigh(tensors)

    vec_tension = eigvecs[:, :, 2].copy()
    vec_comp = eigvecs[:, :, 0].copy()

    # Eigenvectors have no inherent sign; force a consistent orientation
    # so streamline integration doesn't break at sign flips.
    vec_tension[vec_tension[:, 2] < 0] *= -1
    vec_comp[vec_comp[:, 2] < 0] *= -1

    mesh.point_data["Tension_Vector"] = vec_tension
    mesh.point_data["Compression_Vector"] = vec_comp
    mesh.point_data["sigma1"] = eigvals[:, 2]
    mesh.point_data["sigma3"] = eigvals[:, 0]
    # Magnitude fields used to scale streamline thickness (tube filter needs
    # a non-negative scalar to vary radius by).
    mesh.point_data["sigma1_abs"] = np.abs(eigvals[:, 2])
    mesh.point_data["sigma3_abs"] = np.abs(eigvals[:, 0])
    return mesh


def get_stress_stats(mesh):
    """Min/max principal stress values over the whole field, for legend display."""
    s1 = mesh.point_data["sigma1"]
    s3 = mesh.point_data["sigma3"]
    return {
        "sigma1_min": float(s1.min()),
        "sigma1_max": float(s1.max()),
        "sigma3_min": float(s3.min()),
        "sigma3_max": float(s3.max()),
    }


def compute_2d_slice_trajectories(mesh, n_seed_z=18, n_seed_y=9, nz=300, ny=80, dt=0.04, n_steps=500):
    """Port of the 2D principal-stress-trajectory script: slice the beam at
    X=0 (the bending plane), build the local 2x2 in-plane stress tensor from
    YY/ZZ/YZ, and trace trajectories with a custom RK4 integrator on a
    griddata-interpolated vector field. Returns line segments in the
    (Z, Y) = (length, depth) plane plus geometry needed to draw the beam
    outline and fixed wall."""
    disp = mesh.point_data["displacement"].astype(np.float64)
    disp_mag = np.linalg.norm(disp, axis=1)
    pts_3d = mesh.points
    max_disp = disp_mag.max()
    fixed_mask = disp_mag < 0.01 * max_disp if max_disp > 0 else np.ones(len(disp_mag), dtype=bool)
    z_fixed = pts_3d[fixed_mask, 2].mean() if fixed_mask.any() else pts_3d[:, 2].max()

    sl = mesh.slice(normal="x", origin=(0, 0, 0))
    sl_pts = sl.points
    y_pts = sl_pts[:, 1]
    z_pts = sl_pts[:, 2]
    raw_sl = sl.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
    syy_s, szz_s, syz_s = raw_sl[:, 1], raw_sl[:, 2], raw_sl[:, 4]

    m = len(syy_s)
    t2 = np.zeros((m, 2, 2))
    t2[:, 0, 0] = syy_s
    t2[:, 0, 1] = syz_s
    t2[:, 1, 0] = syz_s
    t2[:, 1, 1] = szz_s
    evals2, evecs2 = np.linalg.eigh(t2)

    vt_y = evecs2[:, 0, 1].copy()
    vt_z = evecs2[:, 1, 1].copy()
    vc_y = evecs2[:, 0, 0].copy()
    vc_z = evecs2[:, 1, 0].copy()

    flip_t = vt_z < 0
    vt_y[flip_t] *= -1
    vt_z[flip_t] *= -1
    flip_c = vc_y < 0
    vc_y[flip_c] *= -1
    vc_z[flip_c] *= -1

    z_min, z_max = z_pts.min(), z_pts.max()
    y_min, y_max = y_pts.min(), y_pts.max()
    z_grid = np.linspace(z_min, z_max, nz)
    y_grid = np.linspace(y_min, y_max, ny)
    zz, yy = np.meshgrid(z_grid, y_grid)
    pts2d = np.column_stack([y_pts, z_pts])

    def interp(v):
        return griddata(pts2d, v, (yy, zz), method="linear")

    vtz, vty = interp(vt_z), interp(vt_y)
    vcz, vcy = interp(vc_z), interp(vc_y)

    hull = Delaunay(pts2d)
    flat = np.column_stack([yy.ravel(), zz.ravel()])
    inside = (hull.find_simplex(flat) >= 0).reshape(yy.shape)
    for arr in (vtz, vty, vcz, vcy):
        arr[~inside] = np.nan

    def make_interps(vz, vy):
        iz = RegularGridInterpolator((y_grid, z_grid), np.nan_to_num(vz), bounds_error=False, fill_value=0.0)
        iy = RegularGridInterpolator((y_grid, z_grid), np.nan_to_num(vy), bounds_error=False, fill_value=0.0)
        return iz, iy

    def _step(iz, iy, z, y, prev):
        pt = np.array([[y, z]])
        vz = iz(pt)[0]
        vy = iy(pt)[0]
        mag = np.hypot(vz, vy)
        if mag < 1e-10:
            return None, None
        vz /= mag
        vy /= mag
        if prev is not None and prev[0] * vz + prev[1] * vy < 0:
            vz, vy = -vz, -vy
        return vz, vy

    def trace_direction(iz, iy, seed_z, seed_y, direction):
        pz, py = [seed_z], [seed_y]
        z, y = seed_z, seed_y
        prev = None
        for _ in range(n_steps):
            if hull.find_simplex([[y, z]]) < 0:
                break
            vz, vy = _step(iz, iy, z, y, prev)
            if vz is None:
                break
            k1z, k1y = vz, vy
            v2z, v2y = _step(iz, iy, z + 0.5 * dt * direction * k1z, y + 0.5 * dt * direction * k1y, (k1z, k1y))
            if v2z is None:
                v2z, v2y = k1z, k1y
            v3z, v3y = _step(iz, iy, z + 0.5 * dt * direction * v2z, y + 0.5 * dt * direction * v2y, (v2z, v2y))
            if v3z is None:
                v3z, v3y = v2z, v2y
            v4z, v4y = _step(iz, iy, z + dt * direction * v3z, y + dt * direction * v3y, (v3z, v3y))
            if v4z is None:
                v4z, v4y = v3z, v3y
            dz = direction * dt / 6 * (k1z + 2 * v2z + 2 * v3z + v4z)
            dy = direction * dt / 6 * (k1y + 2 * v2y + 2 * v3y + v4y)
            z += dz
            y += dy
            prev = (k1z, k1y)
            pz.append(z)
            py.append(y)
        return np.array(pz), np.array(py)

    def trace_full(iz, iy, sz, sy):
        fz, fy = trace_direction(iz, iy, sz, sy, +1)
        bz, by = trace_direction(iz, iy, sz, sy, -1)
        return np.concatenate([bz[::-1], fz[1:]]), np.concatenate([by[::-1], fy[1:]])

    iz_t, iy_t = make_interps(vtz, vty)
    iz_c, iy_c = make_interps(vcz, vcy)

    seed_zs = np.linspace(z_min + 0.3, z_max - 0.3, n_seed_z)
    seed_ys = np.linspace(y_min + 0.05, y_max - 0.05, n_seed_y)

    t_lines, c_lines = [], []
    for sz in seed_zs:
        for sy in seed_ys:
            if hull.find_simplex([[sy, sz]]) < 0:
                continue
            tz, ty = trace_full(iz_t, iy_t, sz, sy)
            if len(tz) > 8:
                t_lines.append((tz, ty))
            cz, cy = trace_full(iz_c, iy_c, sz, sy)
            if len(cz) > 8:
                c_lines.append((cz, cy))

    return {
        "t_lines": t_lines,
        "c_lines": c_lines,
        "z_min": z_min, "z_max": z_max,
        "y_min": y_min, "y_max": y_max,
        "z_fixed": z_fixed,
    }
