# pyiraspa

Jupyter frontend for **iRASPA-WebGPU**, a WebGPU crystallographic viewer
inspired by [iRASPA](https://github.com/iRASPA/iRASPA-QT), with a
py3Dmol-style Python API. Reads CIF/mmCIF (with space-group expansion), XYZ,
POSCAR/CONTCAR, PDB, Gaussian cube and CHGCAR.

## Install

```bash
pip install pyiraspa
```

The JavaScript viewer is bundled in the package; no Node toolchain is needed.
Requires a browser with **WebGPU** support (Chrome/Edge 113+, Safari 18+).

## Usage

```python
import pyiraspa
v = pyiraspa.view(width=640, height=480)
v.addModel(open("structure.cif").read(), "cif")
v.setStyle({"sphere": {"scale": 0.25}, "stick": {"radius": 0.12}})
v.addUnitCell()
v.zoomTo()
v
```

## Crystal builder (SymmetryKit)

Build an asymmetric unit; the viewer expands the space group:

```python
from pyiraspa import Crystal, view

s = Crystal(
    cell=(11.8671, 11.8671, 11.8671),
    spacegroup=221,  # or "Pm-3m"
    sites=[
        ("Si", 0.3683, 0.1847, 0.0),
        ("O", 0.5, 0.2179, 0.0),
        ("O", 0.2939, 0.2939, 0.0),
        ("O", 0.3429, 0.1098, 0.1098),
    ],
)

v = view(width=900, height=500)
v.addCrystal(s)  # or v.addModel(s) — native JS SymmetryKit expand
v.setStyle({"sphere": {"scale": 1.0}, "stick": {}})
v.replicateUnitCell(1, 1, 1)
v.addUnitCell()
v.zoomTo()
v
```

Expand atoms in Python (same SymmetryKit DB as the viewer):

```python
frac = s.expand()   # fractional after symmetry
cart = s.atoms()    # Cartesian Å
```

## Development install

From a checkout of the repository, rebuild the JS bundle and install in
editable mode:

```bash
cd packages/iraspa-webgpu && npm install && npm run build
cd ../../python/pyiraspa && pip install -e .
```
