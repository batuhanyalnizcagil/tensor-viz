# Tensor Viz — Generic Tensor Field Visualization

Interactive browser-based tool for visualizing symmetric tensor fields (stress,
strain, or any other 6-component Voigt / 9-component full tensor) on 4C
structural-mechanics FE results: principal-direction 3D streamlines, 3D tensor
glyphs, and an arbitrary-plane 2D in-plane trajectory diagram. Built with
[trame](https://kitware.github.io/trame/) and [PyVista](https://pyvista.org/).

The tool is dataset- and field-agnostic: any new 4C result folder can be added
to the registry in `tensor_viz/data_io.py` with a couple of lines, and every
6- or 9-component point/cell field on it is picked up automatically and
offered in the "Tensor field" dropdown — nothing else needs to change.

## Requirements

- Python 3.9+
- FE result data:
  - `cantilever-beam/` (included in this repo, used by the legacy single-file
    scripts in `legacy_scripts/`)
  - `VIP-Lab-Tensors/` — the 5 datasets used by the app (see **Data** below).
    Not included in the repository (multiple GB); place it at the project
    root as received.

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

## Data

The **Dataset** dropdown switches between five 4C structural-mechanics
results, registered in `tensor_viz/data_io.py`:

| Dataset | Field(s) exposed |
|---|---|
| Cantilever beam | nodal/element Cauchy stress, GL strain (6-comp) |
| Lithium metal | nodal/element Cauchy stress (6-comp) |
| Simple battery | nodal/element Cauchy stress (6-comp) |
| Artery | nodal/element GL strain, Cauchy stress (6-comp) |
| Heart | nodal/element GL strain, Cauchy stress (6-comp) |

Each is a per-timestep `structure-XXXXX.pvtu` series. On switching datasets,
the app re-discovers timesteps, re-discovers every 6-/9-component tensor
field available (`tensor_analysis.discover_tensor_fields`), resets the
**Tensor field** dropdown to the first one found, and re-centers the default
2D slice plane on the new geometry's bounding-box center (since not every
mesh is centered on the origin like the beam is).

**Heart** in particular is a large mesh (~674k points); its 3D streamline/
glyph computation can take from under a minute up to several minutes. A
loading overlay with a spinner is shown and all controls are disabled while
any dataset/field/timestep/mode change is being computed, so the UI never
looks frozen during this.

## Features

- **Dataset** and **Tensor field** selectors — any 6-component (Voigt:
  XX,YY,ZZ,XY,YZ,XZ) or 9-component (full 3×3, symmetrized) point or cell
  field is offered, not just stress.
- **3D View**: principal-direction streamlines and/or tensor glyphs,
  switchable via the "Display mode" control.
  - Timestep slider (range adapts per dataset)
  - Warp scale slider (deforms the mesh by the `displacement` field;
    0 = undeformed reference configuration, 1 = true scale)
  - Seed density / glyph density controls
  - **Geometry** visibility switch and a numeric opacity field (0.0–1.0)
  - Custom bottom-left legend showing the live min/max of the max/min
    principal values for the selected field; streamline/glyph thickness is
    scaled by local eigenvalue magnitude
  - "Export all timesteps (mp4)" renders every timestep with the current
    view settings into `outputs/principal_stress_animation.mp4`
- **2D Slice view**: cuts the mesh with an arbitrary plane (numeric Origin
  x/y/z and Normal x/y/z fields — not fixed to X=0), projects the selected
  tensor field onto that plane's local 2D basis, and traces principal
  trajectories with a custom 4th-order Runge-Kutta integrator. Uses the
  current Timestep, Warp scale, and Tensor field.
- All internal geometric constants (tube/glyph size, RK4 step size, seed
  insets, plot padding) are derived as fractions of the mesh's own extent
  rather than fixed values, so the same defaults work whether the mesh spans
  millimeters (battery) or the beam's larger scale.

## Project structure

```
tensor_viz/              Application package
  data_io.py             Dataset registry, mesh loading, timestep listing,
                          warp-by-displacement, generic tensor field discovery
  tensor_analysis.py     Generic tensor reconstruction (6- or 9-comp),
                          eigen-decomposition, arbitrary-plane 2D slice math
  visualization.py       Streamline tubes and tensor glyphs (PyVista/VTK),
                          scaled to each mesh's own bounding-box size
  ui.py                  Trame UI (TensorViewerApp)
  main.py                Entry point

cantilever-beam/          Original single-dataset FE result data (11 steps),
                          used only by legacy_scripts/
VIP-Lab-Tensors/          5-dataset collection used by the app (not included
                          in the repo — see Data above); gitignored
legacy_scripts/           Earlier standalone iterations, kept for reference
outputs/                  mp4 export written by the app's own "Export all
                          timesteps" button (regenerable, gitignored)
visualization_result/     Deliverable figures, animation, and short
                          description for the course submission
Report.pdf                Project report (source and figure-generation
                          scripts are in a separate presentation/ folder,
                          kept outside this repo)
```

## Notes

- The `.pvtu` files store each mesh's *undeformed reference* geometry — node
  coordinates are identical across timesteps. The `displacement` field is
  separate, which is why the 3D view needs to warp the mesh explicitly to
  show the current (deformed) shape.
- Voigt order for a 6-component field is `XX, YY, ZZ, XY, YZ, XZ`; a
  9-component field is read as a full row-major 3×3 and symmetrized before
  eigen-decomposition.
- Cell-associated fields are converted to point data
  (`mesh.cell_data_to_point_data()`) before eigen-decomposition, so
  streamlines/glyphs/slicing work identically regardless of where the field
  originally lived.
