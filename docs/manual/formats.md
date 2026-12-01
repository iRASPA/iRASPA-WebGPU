# File formats
\page formats File formats

| Format | `addModel` / parser key | Notes |
|--------|-------------------------|--------|
| CIF / mmCIF | `cif`, `mmcif` | Space-group expansion via Hall / H-M / IT number |
| XYZ | `xyz` | Multi-frame XYZ → trajectory frames |
| PDB | `pdb` | `MODEL`/`ENDMDL` → trajectory frames |
| POSCAR / CONTCAR | `poscar`, `contcar`, `vasp` | VASP lattice + basis |
| Gaussian CUBE | `cube` | Scalar grid → isosurface |
| CHGCAR / LOCPOT / ELFCAR | `chgcar`, `locpot`, `elfcar` | VASP volume grids |

Bundled samples (Python): `demo_cif()`, `demo_poscar()`, `demo_xyz()`, `demo_traj_xyz()`, `demo_pdb()`, `demo_traj_pdb()`, or `data_path("demo.cif")`.

Data files also live under `examples/data/`.
