import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.spatial import Delaunay

# ── 1. Load ───────────────────────────────────────────────────────────────────
mesh = pv.read(r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00010.pvtu")

# ── 2. Detect fixed end and load from displacement ────────────────────────────
disp     = mesh.point_data['displacement'].astype(np.float64)
disp_mag = np.linalg.norm(disp, axis=1)
pts_3d   = mesh.points

fixed_mask = disp_mag < 0.01 * disp_mag.max()
z_fixed    = pts_3d[fixed_mask, 2].mean() if fixed_mask.any() else pts_3d[:, 2].max()
load_idx   = disp_mag.argmax()
z_load     = pts_3d[load_idx, 2]
load_vec   = disp[load_idx] 
load_axis  = int(np.argmax(np.abs(load_vec))) # 0=X, 1=Y, 2=Z

# ── 3. Slice at X = 0 (Neutral axis for vertical, but bending plane for Y-load!)
sl      = mesh.slice(normal="x", origin=(0, 0, 0))
sl_pts  = sl.points

# We are now plotting the Y-Z plane!
y_pts   = sl_pts[:, 1]
z_pts   = sl_pts[:, 2]

raw_sl  = sl.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)

# Your debug output proved Voigt is: XX, YY, ZZ, XY, YZ, XZ
# For the Y-Z plane, we need YY (idx 1), ZZ (idx 2), and YZ shear (idx 4)
syy_s, szz_s, syz_s = raw_sl[:, 1], raw_sl[:, 2], raw_sl[:, 4]

M    = len(syy_s)
T2   = np.zeros((M, 2, 2))
T2[:, 0, 0] = syy_s;  T2[:, 0, 1] = syz_s
T2[:, 1, 0] = syz_s;  T2[:, 1, 1] = szz_s

evals2, evecs2 = np.linalg.eigh(T2)

# Max eigenvector (tension family)
vt_y = evecs2[:, 0, 1].copy()
vt_z = evecs2[:, 1, 1].copy()
# Min eigenvector (compression family)
vc_y = evecs2[:, 0, 0].copy()
vc_z = evecs2[:, 1, 0].copy()

# ── 4. SIGN CONSISTENCY FIX ───────────────────────────────────────────────────
flip_t = vt_z < 0
vt_y[flip_t] *= -1;  vt_z[flip_t] *= -1

flip_c = vc_y < 0
vc_y[flip_c] *= -1;  vc_z[flip_c] *= -1

# ── 5. Interpolate onto regular grid ─────────────────────────────────────────
nz, ny  = 300, 80
z_grid  = np.linspace(z_pts.min(), z_pts.max(), nz)
y_grid  = np.linspace(y_pts.min(), y_pts.max(), ny)
ZZ, YY  = np.meshgrid(z_grid, y_grid)
pts2d   = np.column_stack([y_pts, z_pts])

def interp(v):
    return griddata(pts2d, v, (YY, ZZ), method="linear")

VTz = interp(vt_z);  VTy = interp(vt_y)
VCz = interp(vc_z);  VCy = interp(vc_y)

hull   = Delaunay(pts2d)
flat   = np.column_stack([YY.ravel(), ZZ.ravel()])
inside = (hull.find_simplex(flat) >= 0).reshape(YY.shape)
for arr in [VTz, VTy, VCz, VCy]:
    arr[~inside] = np.nan

# ── 6. Custom RK4 tracer ──────────────────────────────────────────────────────
def make_interps(Vz, Vy):
    iz = RegularGridInterpolator((y_grid, z_grid), np.nan_to_num(Vz), bounds_error=False, fill_value=0.0)
    iy = RegularGridInterpolator((y_grid, z_grid), np.nan_to_num(Vy), bounds_error=False, fill_value=0.0)
    return iz, iy

def _step(iz, iy, z, y, prev):
    pt  = np.array([[y, z]])
    vz  = iz(pt)[0];  vy = iy(pt)[0]
    mag = np.hypot(vz, vy)
    if mag < 1e-10: return None, None
    vz /= mag;  vy /= mag
    if prev is not None and prev[0]*vz + prev[1]*vy < 0:
        vz, vy = -vz, -vy
    return vz, vy

def trace_direction(iz, iy, seed_z, seed_y, direction, dt=0.04, n=500):
    pz, py = [seed_z], [seed_y]
    z, y   = seed_z, seed_y
    prev   = None
    for _ in range(n):
        if hull.find_simplex([[y, z]]) < 0: break
        vz, vy = _step(iz, iy, z, y, prev)
        if vz is None: break
        k1z, k1y = vz, vy
        v2z, v2y = _step(iz, iy, z+.5*dt*direction*k1z, y+.5*dt*direction*k1y, (k1z,k1y))
        if v2z is None: v2z, v2y = k1z, k1y
        v3z, v3y = _step(iz, iy, z+.5*dt*direction*v2z, y+.5*dt*direction*v2y, (v2z,v2y))
        if v3z is None: v3z, v3y = v2z, v2y
        v4z, v4y = _step(iz, iy, z+dt*direction*v3z,    y+dt*direction*v3y,    (v3z,v3y))
        if v4z is None: v4z, v4y = v3z, v3y

        dz = direction*dt/6*(k1z+2*v2z+2*v3z+v4z)
        dy = direction*dt/6*(k1y+2*v2y+2*v3y+v4y)
        z += dz;  y += dy
        prev = (k1z, k1y)
        pz.append(z);  py.append(y)
    return np.array(pz), np.array(py)

def trace_full(iz, iy, sz, sy, dt=0.04, n=500):
    fz, fy = trace_direction(iz, iy, sz, sy, +1, dt, n)
    bz, by = trace_direction(iz, iy, sz, sy, -1, dt, n)
    return (np.concatenate([bz[::-1], fz[1:]]), np.concatenate([by[::-1], fy[1:]]))

iz_t, iy_t = make_interps(VTz, VTy)
iz_c, iy_c = make_interps(VCz, VCy)

# ── 7. Seed grid and trace ────────────────────────────────────────────────────
z_min, z_max = z_pts.min(), z_pts.max()
y_min, y_max = y_pts.min(), y_pts.max()

seed_zs = np.linspace(z_min + 0.3, z_max - 0.3, 18)
seed_ys = np.linspace(y_min + 0.05, y_max - 0.05, 9)

t_lines, c_lines = [], []
for sz in seed_zs:
    for sy in seed_ys:
        if hull.find_simplex([[sy, sz]]) < 0: continue
        tz, ty = trace_full(iz_t, iy_t, sz, sy)
        if len(tz) > 8: t_lines.append((tz, ty))
        cz, cy = trace_full(iz_c, iy_c, sz, sy)
        if len(cz) > 8: c_lines.append((cz, cy))

# ── 8. Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
ax.set_facecolor("#f5f5f5")

for tz, ty in t_lines:
    ax.plot(tz, ty, color="#cc1515", lw=0.9, alpha=0.85)
for cz, cy in c_lines:
    ax.plot(cz, cy, color="#1530cc", lw=0.9, alpha=0.85)

# Fixed wall
ax.fill_betweenx([y_min, y_max], z_fixed, z_fixed + 0.06, color="dimgray", alpha=0.9, zorder=5)
for yh in np.linspace(y_min, y_max, 14):
    ax.plot([z_fixed + 0.06, z_fixed + 0.20], [yh, yh + 0.07], color="dimgray", lw=0.8, zorder=5)
ax.text(z_fixed + 0.22, 0, "Fixed\nWall", va="center", fontsize=8, color="dimgray", style="italic")

# Beam outline
ax.plot([z_min, z_max], [y_max, y_max], 'k-', lw=1.5)
ax.plot([z_min, z_max], [y_min, y_min], 'k-', lw=1.5)
ax.plot([z_min, z_min], [y_min, y_max], 'k-', lw=1.0)

# Neutral axis
ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5, zorder=1)
ax.text(z_min + 0.1, 0.015, "neutral axis", fontsize=7, color="gray", alpha=0.7)

ax.set_xlim(z_min - 0.15, z_max + 0.45)
ax.set_ylim(y_min - 0.35, y_max + 0.45)
ax.set_xlabel("Z — Beam Length", fontsize=12)
ax.set_ylabel("Y — Beam Depth", fontsize=12)
ax.set_title("Principal Stress Trajectories  (X=0 slice, Bending in Y-plane)", fontsize=13, fontweight="bold")
ax.set_aspect("equal")
ax.legend(handles=[
    mpatches.Patch(color="#cc1515", label="Tension  (max principal σ₁)"),
    mpatches.Patch(color="#1530cc", label="Compression  (min principal σ₂)"),
    mpatches.Patch(color="dimgray", label="Fixed wall"),
], loc="upper right", fontsize=10, framealpha=0.95)

plt.tight_layout()
plt.savefig("principal_stress_2D_final.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: principal_stress_2D_final.png")