import numpy as np
import pyvista as pv

print("1. Loading mesh...")
file_path = r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00010.pvtu"
mesh = pv.read(file_path)

if isinstance(mesh, pv.MultiBlock):
    mesh = mesh.combine()

print("2. Extracting 6-component stresses...")
raw = mesh.point_data['nodal_cauchy_stresses_xyz'].astype(np.float64)
N = raw.shape[0]

print("3. Building full 3x3 symmetric tensors...")
# Based on your debug data, the Voigt order is: XX, YY, ZZ, XY, YZ, XZ
tensors = np.zeros((N, 3, 3))
tensors[:, 0, 0] = raw[:, 0] # XX
tensors[:, 1, 1] = raw[:, 1] # YY
tensors[:, 2, 2] = raw[:, 2] # ZZ
tensors[:, 0, 1] = tensors[:, 1, 0] = raw[:, 3] # XY
tensors[:, 1, 2] = tensors[:, 2, 1] = raw[:, 4] # YZ
tensors[:, 0, 2] = tensors[:, 2, 0] = raw[:, 5] # XZ

print("4. Calculating 3D principal stresses...")
w, v = np.linalg.eigh(tensors)

# Max eigenvalue (Tension) is index 2, Min (Compression) is index 0
vec_tension = v[:, :, 2].copy()
vec_comp = v[:, :, 0].copy()

# Force all vectors to point generally towards +Z so streamlines don't break
vec_tension[vec_tension[:, 2] < 0] *= -1
vec_comp[vec_comp[:, 2] < 0] *= -1

mesh.point_data['Tension_Vector'] = vec_tension
mesh.point_data['Compression_Vector'] = vec_comp

print("5. Generating 3D trajectories...")
# Get bounding box to find the Y dimensions
bounds = mesh.bounds # (xmin, xmax, ymin, ymax, zmin, zmax)
y_min, y_max = bounds[2], bounds[3]

# Seed line cutting through the Y-axis (depth) at the center of the beam length (Z=0)
seed_line = pv.Line(pointa=(0.0, y_min + 0.05, 0.0), 
                    pointb=(0.0, y_max - 0.05, 0.0), 
                    resolution=40)

# Generate tension (red) lines
stream_t = mesh.streamlines_from_source(
    seed_line, 
    vectors='Tension_Vector', 
    max_length=15.0, 
    integration_direction='both'
)
tube_t = stream_t.tube(radius=0.01)

# Generate compression (blue) lines
stream_c = mesh.streamlines_from_source(
    seed_line, 
    vectors='Compression_Vector', 
    max_length=15.0, 
    integration_direction='both'
)
tube_c = stream_c.tube(radius=0.01)

print("6. Launching interactive 3D viewer...")
# Set the background to a clean white/light gray so the legend pops
plotter = pv.Plotter()
plotter.set_background("#f5f5f5")

# Add a transparent outer shell of the beam (no label needed for the legend)
plotter.add_mesh(mesh, color='lightgray', opacity=0.15)
plotter.add_bounding_box(color='black', line_width=1)

# Add the 3D stress tubes WITH labels for the legend
if tube_t.n_points > 0:
    plotter.add_mesh(tube_t, color='#cc1515', render_lines_as_tubes=True, smooth_shading=True, label='Tension (σ₁)')
if tube_c.n_points > 0:
    plotter.add_mesh(tube_c, color='#1530cc', render_lines_as_tubes=True, smooth_shading=True, label='Compression (σ₂)')

# --- ADDING THE LABELS & LEGEND ---
# Drop a clean title at the top of the window
plotter.add_text("3D Principal Stress Trajectories\n(Bending in Y-plane)", 
                 position='upper_edge', 
                 font_size=14, 
                 color='black')

# Generate the legend box based on the labels we added above
plotter.add_legend(bcolor='white', face='rectangle', size=(0.3, 0.15), loc='upper right')




# Visual polish
plotter.add_axes()
plotter.camera_position = 'iso' # Start with an isometric 3D view
plotter.show()