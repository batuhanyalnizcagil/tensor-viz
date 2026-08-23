import pyvista as pv
import numpy as np

print("1. Loading mesh...")
file_path = r"C:\Users\Batuhan Yalnızcağil\Desktop\TUM 3rd semester\visualization lab\Tensor Visualization\cantilever-beam\cantilever_beam_ts10_eas-vtk-files\structure-00000.pvtu"
mesh = pv.read(file_path)

if isinstance(mesh, pv.MultiBlock):
    mesh = mesh.combine()

print("2. Extracting 6-component stresses...")
stresses = mesh.point_data['nodal_cauchy_stresses_xyz']
N = stresses.shape[0]

print("3. Building 3x3 tensors for math...")
tensors = np.zeros((N, 3, 3))
tensors[:, 0, 0] = stresses[:, 0] # XX
tensors[:, 1, 1] = stresses[:, 1] # YY
tensors[:, 2, 2] = stresses[:, 2] # ZZ
tensors[:, 0, 1] = tensors[:, 1, 0] = stresses[:, 3] # XY
tensors[:, 0, 2] = tensors[:, 2, 0] = stresses[:, 4] # XZ
tensors[:, 1, 2] = tensors[:, 2, 1] = stresses[:, 5] # YZ

print("4. Calculating principal stresses...")
w, v = np.linalg.eigh(tensors)

# Max eigenvalue (Tension) is index 2, Min (Compression) is index 0
vec_tension = v[:, :, 2].copy()
vec_comp = v[:, :, 0].copy()

# Prevent vector flipping (keeps streamlines from breaking mid-curve)
vec_tension[vec_tension[:, 2] < 0] *= -1
vec_comp[vec_comp[:, 2] < 0] *= -1

mesh.point_data['Tension_Vector'] = vec_tension
mesh.point_data['Compression_Vector'] = vec_comp

print("5. Generating trajectories...")
# Seed line cutting vertically through the beam height (X-axis) at Z=0
seed_line = pv.Line(pointa=(-0.49, 0.0, 0.0), pointb=(0.49, 0.0, 0.0), resolution=35)

# Generate tension (red) lines
# CHANGED: max_time is now max_length
stream_t = mesh.streamlines_from_source(
    seed_line, 
    vectors='Tension_Vector', 
    max_length=15.0, 
    integration_direction='both'
)
tube_t = stream_t.tube(radius=0.015)

# Generate compression (blue) lines
# CHANGED: max_time is now max_length
stream_c = mesh.streamlines_from_source(
    seed_line, 
    vectors='Compression_Vector', 
    max_length=15.0, 
    integration_direction='both'
)
tube_c = stream_c.tube(radius=0.015)

print("6. Launching interactive viewer...")
plotter = pv.Plotter()
plotter.add_mesh(mesh, color='lightgray', opacity=0.2) # Transparent beam

if tube_t.n_points > 0:
    plotter.add_mesh(tube_t, color='red', render_lines_as_tubes=True)
if tube_c.n_points > 0:
    plotter.add_mesh(tube_c, color='blue', render_lines_as_tubes=True)

# Added a bounding box so the edges of the transparent beam are crisp
plotter.add_bounding_box(color='black', line_width=1)
plotter.show_axes()
plotter.show()