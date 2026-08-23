import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import griddata
from scipy.spatial import Delaunay

# ── 1. Load last time step directly ──────────────────────────────────────────
mesh = pv.read(r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00010.pvtu")

print(f"Points: {mesh.n_points} | Arrays: {list(mesh.point_data.keys())}")

# ── 2. Auto-detect fixed end and load point from displacement ─────────────────
disp     = mesh.point_data['displacement'].astype(np.float64)
disp_mag = np.linalg.norm(disp, axis=1)
pts_3d   = mesh.points

# Fixed end = where displacement is near zero
threshold    = 0.01 * disp_mag.max()
fixed_mask   = disp_mag < threshold
z_fixed      = pts_3d[fixed_mask, 2].mean() if fixed_mask.sum() > 0 else pts_3d[:, 2].min()

# Load point = where displacement magnitude is maximum
load_idx     = disp_mag.argmax()
z_load       = pts_3d[load_idx, 2]
x_load       = pts_3d[load_idx, 0]
disp_dir     = disp[load_idx]                        # direction of max displacement
load_axis    = np.argmax(np.abs(disp_dir))           # 0=X,1=Y,2=Z
load_sign    = -np.sign(disp_dir[load_axis])         # arrow points opposite to displacement

print(f"Fixed wall at Z = {z_fixed:.3f}")
print(f"Max displacement at Z = {z_load:.3f}, X = {x_load:.3f}")
print(f"Load direction: {'↑↓' if load_axis==0 else '←→' if load_axis==2 else 'in/out'}")
print(f"Max displacement magnitude: {disp_mag.max():.4f}")

# ── 3. Build stress tensor from Voigt 6-components ───────────────────────────
raw = mesh.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
N   = raw.shape[0]
sxx, syy, szz = raw[:,0], raw[:,1], raw[:,2]
sxy, syz, sxz = raw[:,3], raw[:,4], raw[:,5]

T = np.zeros((N,3,3))
T[:,0,0]=sxx; T[:,0,1]=sxy; T[:,0,2]=sxz
T[:,1,0]=sxy; T[:,1,1]=syy; T[:,1,2]=syz
T[:,2,0]=sxz; T[:,2,1]=syz; T[:,2,2]=szz

eigenvalues, eigvecs = np.linalg.eigh(T)
mesh.point_data["Tension_Vector"]     = np.ascontiguousarray(eigvecs[:,:,2])
mesh.point_data["Compression_Vector"] = np.ascontiguousarray(eigvecs[:,:,0])

# ── 4. Slice at Y=0 for 2D plot ───────────────────────────────────────────────
sl      = mesh.slice(normal="y", origin=(0,0,0))
pts2    = sl.points
x_pts   = pts2[:,0]     # height
z_pts   = pts2[:,2]     # length

# 2D XZ stress tensor on the slice
raw_sl  = sl.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
sxx_s   = raw_sl[:,0]
szz_s   = raw_sl[:,2]
sxz_s   = raw_sl[:,5]

M       = sxx_s.shape[0]
T2      = np.zeros((M,2,2))
T2[:,0,0]=sxx_s; T2[:,0,1]=sxz_s
T2[:,1,0]=sxz_s; T2[:,1,1]=szz_s

evals2, evecs2 = np.linalg.eigh(T2)
vt_x = evecs2[:,0,1];  vt_z = evecs2[:,1,1]   # tension eigenvector (x,z)
vc_x = evecs2[:,0,0];  vc_z = evecs2[:,1,0]   # compression eigenvector (x,z)

# ── 5. Interpolate onto regular grid ─────────────────────────────────────────
nz, nx  = 300, 80
z_grid  = np.linspace(z_pts.min(), z_pts.max(), nz)
x_grid  = np.linspace(x_pts.min(), x_pts.max(), nx)
ZZ, XX  = np.meshgrid(z_grid, x_grid)
pts2d   = np.column_stack([x_pts, z_pts])

def interp(v):
    return griddata(pts2d, v, (XX, ZZ), method="linear")

VTx=interp(vt_x); VTz=interp(vt_z)
VCx=interp(vc_x); VCz=interp(vc_z)

# ── 6. Mask outside beam ──────────────────────────────────────────────────────
hull   = Delaunay(pts2d)
inside = hull.find_simplex(np.column_stack([XX.ravel(), ZZ.ravel()])) >= 0
inside = inside.reshape(XX.shape)
VTx[~inside]=np.nan; VTz[~inside]=np.nan
VCx[~inside]=np.nan; VCz[~inside]=np.nan

# ── 7. Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
ax.set_facecolor("#f0f0f0")

# Streamlines — lower density so curves are visible
ax.streamplot(z_grid, x_grid, VTz, VTx,
              color="#cc1515", linewidth=1.2, density=1.2,
              arrowsize=0, minlength=0.05)

ax.streamplot(z_grid, x_grid, VCz, VCx,
              color="#1530cc", linewidth=1.2, density=1.2,
              arrowsize=0, minlength=0.05)

# ── 8. Annotate fixed wall ────────────────────────────────────────────────────
x_min = x_pts.min();  x_max = x_pts.max()
z_min = z_pts.min();  z_max = z_pts.max()

# Fixed wall — thick bar + hatch
wall_z  = z_fixed
ax.axvline(wall_z, color="black", lw=3, zorder=5)
ax.fill_betweenx([x_min, x_max],
                 wall_z - 0.08, wall_z,
                 color="dimgray", alpha=0.85, zorder=5)
# Hatching on the wall
for xh in np.linspace(x_min, x_max, 10):
    ax.plot([wall_z-0.08, wall_z-0.20], [xh, xh+0.12],
            color="dimgray", lw=0.8, zorder=5)

ax.text(wall_z - 0.15, x_max + 0.04, "Fixed Wall",
        ha="center", fontsize=9, color="dimgray", style="italic")

# ── 9. Annotate load point ────────────────────────────────────────────────────
# Determine arrow direction (in X = beam height direction)
arrow_dx = 0.0
arrow_dz = 0.0
beam_mid_x = (x_max + x_min) / 2.0

if load_axis == 0:       # load in X (vertical bending)
    arrow_dx = 0.25 * load_sign
    arrow_start_x = x_max + 0.15 if load_sign < 0 else x_min - 0.15
    # Draw arrows along the top/bottom edge at the load Z
    for xi in np.linspace(x_min + 0.05, x_max - 0.05, 5):
        ax.annotate("", xy=(z_load, xi),
                    xytext=(z_load, xi + 0.30 * (-load_sign)),
                    arrowprops=dict(arrowstyle="-|>", color="#e07000",
                                   lw=1.8, mutation_scale=12),
                    zorder=6)
    ax.text(z_load, x_max + 0.08, "Applied Load F",
            ha="center", fontsize=9, color="#e07000",
            fontweight="bold", zorder=6)

elif load_axis == 2:     # load along Z (axial)
    ax.annotate("", xy=(z_load, beam_mid_x),
                xytext=(z_load + 0.4 * (-load_sign), beam_mid_x),
                arrowprops=dict(arrowstyle="-|>", color="#e07000",
                                lw=2.5, mutation_scale=15),
                zorder=6)
    ax.text(z_load, beam_mid_x + 0.07, "Applied Load F",
            ha="center", fontsize=9, color="#e07000",
            fontweight="bold", zorder=6)

# ── 10. Beam outline ──────────────────────────────────────────────────────────
ax.plot([z_min, z_max], [x_max, x_max], 'k-', lw=1.5)   # top
ax.plot([z_min, z_max], [x_min, x_min], 'k-', lw=1.5)   # bottom
ax.plot([z_max, z_max], [x_min, x_max], 'k-', lw=1.0)   # free end

# Neutral axis (dashed)
ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6, zorder=2)
ax.text(z_min + 0.05, 0.02, "Neutral axis", fontsize=7,
        color="gray", alpha=0.8)

# ── 11. Labels, legend, save ──────────────────────────────────────────────────
ax.set_xlim(z_min - 0.3, z_max + 0.1)
ax.set_ylim(x_min - 0.25, x_max + 0.25)
ax.set_xlabel("Z — Beam Length", fontsize=12)
ax.set_ylabel("X — Beam Height", fontsize=12)
ax.set_title("Principal Stress Trajectories  (Y = 0 slice, instance 10)",
             fontsize=13, fontweight="bold")
ax.set_aspect("equal")

legend = [
    mpatches.Patch(color="#cc1515", label="Tension  (max principal σ₁)"),
    mpatches.Patch(color="#1530cc", label="Compression  (min principal σ₂)"),
    mpatches.Patch(color="#e07000", label="Applied load"),
    mpatches.Patch(color="dimgray", label="Fixed wall"),
]
ax.legend(handles=legend, loc="upper right", fontsize=10,
          framealpha=0.95, edgecolor="gray")

plt.tight_layout()
plt.savefig("principal_stress_2D_annotated.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: principal_stress_2D_annotated.png")