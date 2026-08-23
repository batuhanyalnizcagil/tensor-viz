import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.spatial import Delaunay

# ── 1. Load ───────────────────────────────────────────────────────────────────
mesh = pv.read(r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00010.pvtu")
print(f"Points: {mesh.n_points} | Arrays: {list(mesh.point_data.keys())}")

# ── 2. Detect fixed end and load from displacement ────────────────────────────
disp     = mesh.point_data['displacement'].astype(np.float64)
disp_mag = np.linalg.norm(disp, axis=1)
pts_3d   = mesh.points

fixed_mask = disp_mag < 0.01 * disp_mag.max()
z_fixed    = pts_3d[fixed_mask, 2].mean() if fixed_mask.any() else pts_3d[:, 2].max()
load_idx   = disp_mag.argmax()
z_load     = pts_3d[load_idx, 2]
x_load     = pts_3d[load_idx, 0]
load_vec   = disp[load_idx]                          # direction of max displacement
load_axis  = int(np.argmax(np.abs(load_vec)))        # 0=X, 1=Y, 2=Z

print(f"Fixed wall at    Z = {z_fixed:.3f}")
print(f"Max disp point   Z = {z_load:.3f}, X = {x_load:.3f}")
print(f"Displacement direction: axis={load_axis}, vector={load_vec.round(4)}")

# ── 3. Slice at Y = 0 and build 2D stress tensor ─────────────────────────────
sl      = mesh.slice(normal="y", origin=(0, 0, 0))
sl_pts  = sl.points
x_pts   = sl_pts[:, 0]
z_pts   = sl_pts[:, 2]

raw_sl  = sl.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
#sxx_s, szz_s, sxz_s = raw_sl[:, 0], raw_sl[:, 2], raw_sl[:, 5]

sxx_s, szz_s, sxz_s = raw_sl[:, 0], raw_sl[:, 2], raw_sl[:, 4]

print("--- DATA DEBUG ---")
for i in range(6):
    print(f"Index {i} max abs value: {np.max(np.abs(raw_sl[:, i])):.2e}")
print("------------------")



M    = len(sxx_s)
T2   = np.zeros((M, 2, 2))
T2[:, 0, 0] = sxx_s;  T2[:, 0, 1] = sxz_s
T2[:, 1, 0] = sxz_s;  T2[:, 1, 1] = szz_s

evals2, evecs2 = np.linalg.eigh(T2)

# Max eigenvector (tension family)
vt_x = evecs2[:, 0, 1].copy()
vt_z = evecs2[:, 1, 1].copy()
# Min eigenvector (compression family)
vc_x = evecs2[:, 0, 0].copy()
vc_z = evecs2[:, 1, 0].copy()

# ── 4. SIGN CONSISTENCY FIX ───────────────────────────────────────────────────
# Without this, neighboring points have opposite signs → streamplot sees chaos
# Tension: ensure Z-component ≥ 0 (flow consistently toward +Z)
flip_t = vt_z < 0
vt_x[flip_t] *= -1;  vt_z[flip_t] *= -1
# Compression: ensure X-component ≥ 0
flip_c = vc_x < 0
vc_x[flip_c] *= -1;  vc_z[flip_c] *= -1

print(f"Sign-flipped {flip_t.sum()} tension pts, {flip_c.sum()} compression pts")

# ── 5. Interpolate onto regular grid ─────────────────────────────────────────
nz, nx  = 300, 80
z_grid  = np.linspace(z_pts.min(), z_pts.max(), nz)
x_grid  = np.linspace(x_pts.min(), x_pts.max(), nx)
ZZ, XX  = np.meshgrid(z_grid, x_grid)
pts2d   = np.column_stack([x_pts, z_pts])

def interp(v):
    return griddata(pts2d, v, (XX, ZZ), method="linear")

VTz = interp(vt_z);  VTx = interp(vt_x)
VCz = interp(vc_z);  VCx = interp(vc_x)

hull   = Delaunay(pts2d)
flat   = np.column_stack([XX.ravel(), ZZ.ravel()])
inside = (hull.find_simplex(flat) >= 0).reshape(XX.shape)
for arr in [VTz, VTx, VCz, VCx]:
    arr[~inside] = np.nan

# ── 6. Custom RK4 tracer (maintains sign continuity along each line) ──────────
def make_interps(Vz, Vx):
    iz = RegularGridInterpolator((x_grid, z_grid), np.nan_to_num(Vz),
                                  bounds_error=False, fill_value=0.0)
    ix = RegularGridInterpolator((x_grid, z_grid), np.nan_to_num(Vx),
                                  bounds_error=False, fill_value=0.0)
    return iz, ix

def _step(iz, ix, z, x, prev):
    """Normalised vector at (z,x), flipped to match prev direction."""
    pt  = np.array([[x, z]])
    vz  = iz(pt)[0];  vx = ix(pt)[0]
    mag = np.hypot(vz, vx)
    if mag < 1e-10:
        return None, None
    vz /= mag;  vx /= mag
    if prev is not None and prev[0]*vz + prev[1]*vx < 0:
        vz, vx = -vz, -vx
    return vz, vx

def trace_direction(iz, ix, seed_z, seed_x, direction, dt=0.04, n=500):
    pz, px = [seed_z], [seed_x]
    z, x   = seed_z, seed_x
    prev   = None
    for _ in range(n):
        if hull.find_simplex([[x, z]]) < 0:
            break
        vz, vx = _step(iz, ix, z, x, prev)
        if vz is None:
            break
        # RK4
        k1z, k1x = vz, vx
        v2z, v2x = _step(iz, ix, z+.5*dt*direction*k1z, x+.5*dt*direction*k1x, (k1z,k1x))
        if v2z is None: v2z, v2x = k1z, k1x
        v3z, v3x = _step(iz, ix, z+.5*dt*direction*v2z, x+.5*dt*direction*v2x, (v2z,v2x))
        if v3z is None: v3z, v3x = v2z, v2x
        v4z, v4x = _step(iz, ix, z+dt*direction*v3z,    x+dt*direction*v3x,    (v3z,v3x))
        if v4z is None: v4z, v4x = v3z, v3x

        dz = direction*dt/6*(k1z+2*v2z+2*v3z+v4z)
        dx = direction*dt/6*(k1x+2*v2x+2*v3x+v4x)
        z += dz;  x += dx
        prev = (k1z, k1x)
        pz.append(z);  px.append(x)
    return np.array(pz), np.array(px)

def trace_full(iz, ix, sz, sx, dt=0.04, n=500):
    fz, fx = trace_direction(iz, ix, sz, sx, +1, dt, n)
    bz, bx = trace_direction(iz, ix, sz, sx, -1, dt, n)
    return (np.concatenate([bz[::-1], fz[1:]]),
            np.concatenate([bx[::-1], fx[1:]]))

iz_t, ix_t = make_interps(VTz, VTx)
iz_c, ix_c = make_interps(VCz, VCx)

# ── 7. Seed grid and trace ────────────────────────────────────────────────────
z_min, z_max = z_pts.min(), z_pts.max()
x_min, x_max = x_pts.min(), x_pts.max()

seed_zs = np.linspace(z_min + 0.3, z_max - 0.3, 18)
seed_xs = np.linspace(x_min + 0.05, x_max - 0.05, 9)

t_lines, c_lines = [], []
for sz in seed_zs:
    for sx in seed_xs:
        if hull.find_simplex([[sx, sz]]) < 0:
            continue
        tz, tx = trace_full(iz_t, ix_t, sz, sx)
        if len(tz) > 8:
            t_lines.append((tz, tx))
        cz, cx = trace_full(iz_c, ix_c, sz, sx)
        if len(cz) > 8:
            c_lines.append((cz, cx))

print(f"Traced {len(t_lines)} tension lines, {len(c_lines)} compression lines")

# ── 8. Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
ax.set_facecolor("#f5f5f5")

for tz, tx in t_lines:
    ax.plot(tz, tx, color="#cc1515", lw=0.9, alpha=0.85)
for cz, cx in c_lines:
    ax.plot(cz, cx, color="#1530cc", lw=0.9, alpha=0.85)

# Fixed wall
ax.fill_betweenx([x_min, x_max], z_fixed, z_fixed + 0.06,
                  color="dimgray", alpha=0.9, zorder=5)
for xh in np.linspace(x_min, x_max, 14):
    ax.plot([z_fixed + 0.06, z_fixed + 0.20], [xh, xh + 0.07],
            color="dimgray", lw=0.8, zorder=5)
ax.text(z_fixed + 0.22, 0, "Fixed\nWall", va="center",
        fontsize=8, color="dimgray", style="italic")

# Load arrows (auto-detected direction)
if load_axis == 0:   # vertical (X) load — most common for cantilever bending
    arrow_sign = -np.sign(load_vec[0])   # arrow opposite to displacement
    for zi in np.linspace(z_load - 0.15, z_load + 0.15, 4):
        ax.annotate("", xy=(zi, x_max + 0.01),
                    xytext=(zi, x_max + 0.22),
                    arrowprops=dict(arrowstyle="-|>", color="#e07000",
                                   lw=2.0, mutation_scale=12))
    ax.text(z_load, x_max + 0.30, "F (applied load)",
            ha="center", fontsize=10, color="#e07000", fontweight="bold")
elif load_axis == 2:  # axial (Z) load
    ax.annotate("", xy=(z_load, 0),
                xytext=(z_load - 0.4*np.sign(load_vec[2]), 0),
                arrowprops=dict(arrowstyle="-|>", color="#e07000",
                               lw=2.5, mutation_scale=15))
    ax.text(z_load, 0.1, "F", ha="center", fontsize=12,
            color="#e07000", fontweight="bold")

# Beam outline
ax.plot([z_min, z_max], [x_max, x_max], 'k-', lw=1.5)
ax.plot([z_min, z_max], [x_min, x_min], 'k-', lw=1.5)
ax.plot([z_min, z_min], [x_min, x_max], 'k-', lw=1.0)

# Neutral axis
ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5, zorder=1)
ax.text(z_min + 0.1, 0.015, "neutral axis", fontsize=7,
        color="gray", alpha=0.7)

ax.set_xlim(z_min - 0.15, z_max + 0.45)
ax.set_ylim(x_min - 0.35, x_max + 0.45)
ax.set_xlabel("Z — Beam Length", fontsize=12)
ax.set_ylabel("X — Beam Height", fontsize=12)
ax.set_title("Principal Stress Trajectories  (Y=0 slice, instance 10)",
             fontsize=13, fontweight="bold")
ax.set_aspect("equal")
ax.legend(handles=[
    mpatches.Patch(color="#cc1515", label="Tension  (max principal σ₁)"),
    mpatches.Patch(color="#1530cc", label="Compression  (min principal σ₂)"),
    mpatches.Patch(color="#e07000", label="Applied load F"),
    mpatches.Patch(color="dimgray", label="Fixed wall"),
], loc="upper right", fontsize=10, framealpha=0.95)

plt.tight_layout()
plt.savefig("principal_stress_2D_v3.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: principal_stress_2D_v3.png")