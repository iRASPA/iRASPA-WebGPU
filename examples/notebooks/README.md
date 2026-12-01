# VS Code notebook examples

Open these `.ipynb` files in **VS Code** (or Cursor) with the Jupyter extension.

## Setup

1. Activate the project venv and install `pyiraspa`:

```bash
cd /path/to/iRASPA-WebGPU
source .venv/bin/activate
python -m pip install -e python/pyiraspa
```

2. In VS Code: **Select Kernel** → choose the `.venv` interpreter.
3. Use a **WebGPU** browser engine for the notebook UI (Chrome/Edge 113+, Safari 18+).

## Notebooks

| File | Topic |
|------|--------|
| [`01_getting_started.ipynb`](01_getting_started.ipynb) | Load CIF / POSCAR / XYZ; ball-and-stick; unit cell |
| [`02_styles_and_replicas.ipynb`](02_styles_and_replicas.ipynb) | Fancy / licorice, AO, display replicas, supercell |
| [`03_trajectory.ipynb`](03_trajectory.ipynb) | Multi-frame XYZ/PDB, playback, collage |
| [`04_isosurface.ipynb`](04_isosurface.ipynb) | CUBE / CHGCAR volume isosurfaces |
| [`05_crystal_builder.ipynb`](05_crystal_builder.ipynb) | Asymmetric unit + space group (SymmetryKit) |

Rotate with the left mouse button, pan with right/middle, zoom with the wheel. Click an atom for element / coordinates.
