import glob
import os
import re

import pyvista as pv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VIP = os.path.join(PROJECT_ROOT, "VIP-Lab-Tensors")

# Registry of example datasets. Each is a 4C structural-mechanics result:
# a "*-vtk-files" folder of per-timestep structure-XXXXX.pvtu files. Adding a
# new dataset is just adding an entry here - nothing else in the pipeline is
# dataset-specific.
DATASETS = {
    "Cantilever beam": {
        "vtk_dir": os.path.join(_VIP, "cantilever-beam", "tutorial_prec_solid_cantilever.4C.yaml-vtk-files"),
        "prefix": "structure",
    },
    "Lithium metal": {
        "vtk_dir": os.path.join(_VIP, "lithium-metal", "lepage-2emin2-HEX27-sym-neglinert-3-vtk-files"),
        "prefix": "structure",
    },
    "Simple battery": {
        "vtk_dir": os.path.join(_VIP, "simple-battery", "NMC622_01C_ct_30MPa_no_mech-vtk-files"),
        "prefix": "structure",
    },
    "Artery": {
        "vtk_dir": os.path.join(_VIP, "artery", "artery-vtk-files"),
        "prefix": "structure",
    },
    "Heart": {
        "vtk_dir": os.path.join(_VIP, "heart", "heart-vtk-files"),
        "prefix": "structure",
    },
}


def list_datasets():
    return list(DATASETS.keys())


def list_timesteps(dataset_key):
    cfg = DATASETS[dataset_key]
    prefix = cfg["prefix"]
    files = glob.glob(os.path.join(cfg["vtk_dir"], f"{prefix}-*.pvtu"))

    def _index(path):
        return int(re.search(rf"{re.escape(prefix)}-(\d+)\.pvtu$", path).group(1))

    return sorted(files, key=_index)


def load_mesh(dataset_key, timestep_index):
    files = list_timesteps(dataset_key)
    mesh = pv.read(files[timestep_index])
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    return mesh


def warp_mesh(mesh, factor=1.0):
    """Return a copy of the mesh with points displaced by the 'displacement'
    field, if present. The raw .pvtu geometry is the undeformed reference
    configuration (identical across timesteps) with displacement stored
    separately, so this is required to see the current/deformed shape.
    factor=1.0 is true scale; >1 exaggerates the deflection for visibility;
    0 (or a mesh with no 'displacement' field) gives the reference
    configuration back."""
    if "displacement" not in mesh.point_data:
        return mesh
    return mesh.warp_by_vector("displacement", factor=factor)


def discover_tensor_fields(mesh):
    """Scan a mesh's point and cell data for arrays that look like tensors
    (6 components = symmetric Voigt, 9 components = full 3x3), so the UI can
    offer any such field (stress, strain, or anything else) rather than a
    hardcoded name. Returns a list of dicts: name, association, n_components."""
    fields = []
    for association, data in (("point", mesh.point_data), ("cell", mesh.cell_data)):
        for name in data.keys():
            arr = data[name]
            n_components = 1 if arr.ndim == 1 else arr.shape[1]
            if n_components in (6, 9):
                fields.append({"name": name, "association": association, "n_components": n_components})
    return fields
