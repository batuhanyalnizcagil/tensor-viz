import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.interpolate import griddata

# ── 1. Load mesh ──────────────────────────────────────────────────────────────
#multiblock = pv.read(r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-structure.pvd")
#mesh = multiblock.combine()
#print(f"Mesh: {mesh.n_points} pts, bounds: {mesh.bounds}") 

# Direct load — no MultiBlock confusion
mesh = pv.read(r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00010.pvtu")

print(f"Loaded: {mesh.n_points} points")
print(f"Arrays: {list(mesh.point_data.keys())}")


# ── 2. Reconstruct full 3x3 stress tensor from Voigt (6-component) ───────────
raw = mesh.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
N = raw.shape[0]
sxx, syy, szz = raw[:, 0], raw[:, 1], raw[:, 2]
sxy, syz, sxz = raw[:, 3], raw[:, 4], raw[:, 5]

T = np.zeros((N, 3, 3), dtype=np.float64)
T[:, 0, 0] = sxx;  T[:, 0, 1] = sxy;  T[:, 0, 2] = sxz
T[:, 1, 0] = sxy;  T[:, 1, 1] = syy;  T[:, 1, 2] = syz
T[:, 2, 0] = sxz;  T[:, 2, 1] = syz;  T[:, 2, 2] = szz

eigenvalues, eigvecs = np.linalg.eigh(T)

mesh.point_data["Tension_Vector"]     = np.ascontiguousarray(eigvecs[:, :, 2])
mesh.point_data["Compression_Vector"] = np.ascontiguousarray(eigvecs[:, :, 0])

# ════════════════════════════════════════════════════════════════════════════════
# PART A — Fixed 3D visualisation
# Problem was the single diagonal seed. Replace with a PLANE of seeds
# covering the full XY cross-section at multiple Z positions.
# ════════════════════════════════════════════════════════════════════════════════

# Seed plane: span X and Y at Z=0 (mid-span)
seed_plane = pv.Plane(
    center=(0.0, 0.0, 0.0),
    direction=(0.0, 0.0, 1.0),   # plane normal = Z  →  seeds in XY
    i_size=0.9, j_size=0.9,
    i_resolution=10, j_resolution=10
)

def make_stream_tube_3d(vector_name, color, name):
    st = mesh.streamlines_from_source(
        seed_plane,
        vectors=vector_name,
        integration_direction="both",
        max_time=12.0,
        initial_step_length=0.03,
        max_steps=10000,
        terminal_speed=1e-12,
    )
    print(f"{name}: {st.n_points} pts")
    return st.tube(radius=0.012)

tube_t = make_stream_tube_3d("Tension_Vector",     "#e03030", "Tension")
tube_c = make_stream_tube_3d("Compression_Vector", "#3060e0", "Compression")

p3d = pv.Plotter(window_size=[1400, 800], title="3D Principal Stress Trajectories")
p3d.set_background("white")
p3d.add_mesh(mesh,   opacity=0.10, color="lightgrey", show_edges=False, label="Beam")
p3d.add_mesh(tube_t, color="#e03030", smooth_shading=True, label="Tension")
p3d.add_mesh(tube_c, color="#3060e0", smooth_shading=True, label="Compression")
p3d.add_axes()
p3d.add_legend(bcolor="white", border=True)
p3d.add_text("Principal Stress Trajectories — 3D", font_size=12, color="black")
p3d.camera_position = "iso"
p3d.show()

# ════════════════════════════════════════════════════════════════════════════════
# PART B — 2D matplotlib streamplot (like Image 3)
# Slice at Y=0, project stress to XZ plane, streamplot tension + compression
# ════════════════════════════════════════════════════════════════════════════════

# ── B1. Slice the mesh at Y = 0 ───────────────────────────────────────────────
slice_mesh = mesh.slice(normal="y", origin=(0, 0, 0))
pts = slice_mesh.points                   # (M, 3)
x_pts = pts[:, 0]                         # beam height  (X: -0.5 → 0.5)
z_pts = pts[:, 2]                         # beam length  (Z: -2.5 → 2.5)

# ── B2. Compute 2D principal stress vectors on the slice ─────────────────────
#    Use the XZ sub-tensor (2×2) for a true 2D in-plane analysis
raw_slice = slice_mesh.point_data["nodal_cauchy_stresses_xyz"].astype(np.float64)
sxx_s = raw_slice[:, 0]
szz_s = raw_slice[:, 2]
sxz_s = raw_slice[:, 5]

M = sxx_s.shape[0]
T2 = np.zeros((M, 2, 2), dtype=np.float64)
T2[:, 0, 0] = sxx_s
T2[:, 0, 1] = sxz_s
T2[:, 1, 0] = sxz_s
T2[:, 1, 1] = szz_s

evals2, evecs2 = np.linalg.eigh(T2)
# evecs2[:, :, 1] = max eigenvector (tension) in [x, z] components
# evecs2[:, :, 0] = min eigenvector (compression) in [x, z] components
vt_x = evecs2[:, 0, 1];  vt_z = evecs2[:, 1, 1]   # tension  (x, z)
vc_x = evecs2[:, 0, 0];  vc_z = evecs2[:, 1, 0]   # compression (x, z)

# ── B3. Interpolate onto a regular grid ──────────────────────────────────────
nz, nx = 200, 60
z_grid = np.linspace(z_pts.min(), z_pts.max(), nz)
x_grid = np.linspace(x_pts.min(), x_pts.max(), nx)
ZZ, XX = np.meshgrid(z_grid, x_grid)               # shapes (nx, nz)

pts2d = np.column_stack([x_pts, z_pts])

def interp(v):
    return griddata(pts2d, v, (XX, ZZ), method="linear")

VTx = interp(vt_x);  VTz = interp(vt_z)
VCx = interp(vc_x);  VCz = interp(vc_z)

# ── B4. Mask points outside the beam boundary ─────────────────────────────────
from scipy.spatial import ConvexHull, Delaunay
hull = Delaunay(pts2d)
inside = hull.find_simplex(np.column_stack([XX.ravel(), ZZ.ravel()])) >= 0
inside = inside.reshape(XX.shape)

VTx[~inside] = np.nan;  VTz[~inside] = np.nan
VCx[~inside] = np.nan;  VCz[~inside] = np.nan

# ── B5. Plot ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.set_facecolor("#f7f7f7")

# Tension — red streamlines (flow in Z direction = beam axis)
ax.streamplot(z_grid, x_grid, VTz, VTx,
              color="#cc2020", linewidth=1.0, density=2.5,
              arrowsize=0.8, arrowstyle="-")

# Compression — blue streamlines
ax.streamplot(z_grid, x_grid, VCz, VCx,
              color="#2040cc", linewidth=1.0, density=2.5,
              arrowsize=0.8, arrowstyle="-")

# Beam outline
ax.axhline( 0.5, color="black", lw=1.5)
ax.axhline(-0.5, color="black", lw=1.5)
ax.axvline(-2.5, color="black", lw=3.0)   # fixed wall (left)
ax.axvline( 2.5, color="black", lw=1.0)   # free end  (right)

# Fixed-wall hatch
ax.fill_betweenx([-0.5, 0.5], -2.55, -2.5, color="black", alpha=0.6)

ax.set_xlabel("Z — Beam Length", fontsize=12)
ax.set_ylabel("X — Beam Height", fontsize=12)
ax.set_title("Principal Stress Trajectories (Y=0 slice)", fontsize=14)
ax.set_aspect("equal")

from matplotlib.lines import Line2D
legend = [Line2D([0],[0], color="#cc2020", lw=2, label="Tension (max principal)"),
          Line2D([0],[0], color="#2040cc", lw=2, label="Compression (min principal)")]
ax.legend(handles=legend, loc="upper right", fontsize=11)

plt.tight_layout()
plt.savefig("principal_stress_trajectories_2D.png", dpi=150)
plt.show()
print("Saved: principal_stress_trajectories_2D.png")