# Tensor Viz — Principal Stress Visualization

Interactive browser-based tool for visualizing principal stress tensors of a
cantilever beam FE result (3D streamlines, 3D tensor glyphs, and a 2D
in-plane trajectory diagram), built with [trame](https://kitware.github.io/trame/)
and [PyVista](https://pyvista.org/).

## Requirements

- Python 3.9+
- The FE result data in `cantilever-beam/` (included in this repo)

## Installation

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -e .
```

This installs `pyvista`, `trame`, `trame-vtk`, `trame-vuetify`, `numpy`,
`scipy`, `matplotlib`, `imageio`, and `imageio-ffmpeg`.

## Running

```bash
python -m tensor_viz.main
```

or, after installation, simply:

```bash
tensor-viz
```

Then open the URL printed in the terminal (default: `http://localhost:8080`)
in a browser.

## Features

- **3D View**: tension/compression principal-stress streamlines and/or
  tensor glyphs, switchable via the "Display mode" control.
  - Timestep slider (plays through the 11 available load steps)
  - Warp scale slider (deforms the mesh by the `displacement` field;
    0 = undeformed reference configuration, 1 = true scale)
  - Seed density / glyph density controls
  - Beam visibility and opacity controls
  - Legend showing live min/max principal stress values; streamline/glyph
    thickness is scaled by local stress magnitude
  - "Export all timesteps (mp4)" renders every timestep with the current
    view settings into `outputs/principal_stress_animation.mp4`
- **2D Slice (X=0) view**: the classic principal-stress-trajectory diagram
  on the beam's mid-width cross-section, computed with a custom RK4
  integrator. Uses the current Timestep and Warp scale.

## Project structure

```
tensor_viz/            Application package
  data_io.py           Mesh loading, timestep listing, warp-by-displacement
  stress_analysis.py   Tensor reconstruction, eigen-decomposition, 2D slice math
  visualization.py     Streamline tubes and tensor glyphs (PyVista/VTK)
  ui.py                Trame UI (TensorViewerApp)
  main.py              Entry point

cantilever-beam/        FE result data (.pvtu/.vtu time series, 11 steps)
legacy_scripts/          Earlier standalone iterations, kept for reference
outputs/                 Generated images/animations (regenerable)
```

## Notes

- The `.pvtu` files store the beam's *undeformed reference* geometry —
  every timestep has identical node coordinates. The `displacement` field
  is separate, which is why the 3D view needs to warp the mesh explicitly
  to show the beam's current (deformed) shape.
- Voigt stress order in `nodal_cauchy_stresses_xyz` is `XX, YY, ZZ, XY, YZ, XZ`.
