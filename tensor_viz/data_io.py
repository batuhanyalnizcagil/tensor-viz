import glob
import os
import re

import pyvista as pv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "cantilever-beam",
    "cantilever_beam_ts10_eas-vtk-files",
)


def list_timesteps():
    files = glob.glob(os.path.join(DATA_DIR, "structure-*.pvtu"))

    def _index(path):
        return int(re.search(r"structure-(\d+)\.pvtu$", path).group(1))

    return sorted(files, key=_index)


def load_mesh(timestep_index):
    files = list_timesteps()
    mesh = pv.read(files[timestep_index])
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    return mesh


def warp_mesh(mesh, factor=1.0):
    """Return a copy of the mesh with points displaced by the 'displacement'
    field. The raw .pvtu geometry is the undeformed reference configuration
    (identical across timesteps) with displacement stored separately, so this
    is required to see the beam's current/deformed shape. factor=1.0 is true
    scale; >1 exaggerates the deflection for visibility; 0 gives the
    reference configuration back."""
    return mesh.warp_by_vector("displacement", factor=factor)
