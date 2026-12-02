# iRASPA-WebGPU

WebGPU crystallographic viewer inspired by [iRASPA-QT](https://github.com/iRASPA/iRASPA-QT), with a **py3Dmol-style** Python package for Jupyter notebooks.

Supports crystals/MOFs: **CIF/mmCIF** (with space-group expansion from Hall / H-M / IT number), **XYZ**, **POSCAR/CONTCAR**, **PDB**, balls-and-sticks, unit cell, supercells, PBC bonds, atom picking, and trackball orbit controls.

## Requirements

- **WebGPU** browser (Chrome/Edge 113+, Safari 18+)
- Node 18+ (to build the JS library)
- Python 3.9+ (for Jupyter)

This is a **TypeScript reimplementation** of iRASPA’s instanced atom/bond rendering ideas—not an Emscripten port of the Qt app.

## Quick start (web)

```bash
./scripts/run-web-demo.sh
# → http://localhost:5173/web/iife.html
```

Or manually:

```bash
cd packages/iraspa-webgpu && npm install && npm run build
npx --yes serve examples -p 5173
```

## Jupyter

VS Code / Cursor notebook examples: [`examples/notebooks/`](examples/notebooks/).

```bash
./scripts/run-jupyter-demo.sh
```

```python
import pyiraspa

# Collage: Scene → Movie → frames (iRASPA-QT-like)
v = pyiraspa.view(width=720, height=420)
v.addModel(pyiraspa.demo_cif(), "cif", "MOF")
v.addModel(pyiraspa.demo_poscar(), "poscar", "Si")
v.arrangeCollage(gap=4)   # sets each Movie.origin side-by-side
v.setMovieLabels(True)     # floating names above each movie
v.setStyle({"sphere": {"scale": 0.25}, "stick": {"radius": 0.12}})
v.addUnitCell()
v.zoomTo()
v
```

Hierarchy: `addModel` = new Movie; `addFrame` = animation frame on a Movie; `addScene` = new collage row; `setFrame(i)` syncs frames; `setMovieOrigin(i,x,y,z)` for manual placement (like iRASPA Cell origin).

Playback: `setPlaybackControls(True)` shows **⟨ Play/Stop ⟩**, **Loop**, and a timeline.
`addOscillatingMovie(data, format, frames=24)` builds a moving demo trajectory.
Multi-frame XYZ: `addModel` / `addTrajectory` load concatenated XYZ blocks as frames (`demo_traj_xyz()`).
Multi-model PDB: same for `MODEL`/`ENDMDL` (`demo_traj_pdb()`).
Keys (focus the viewer): Space play/stop, ←/→ step frames.

### Notebook size

Viewer outputs are stored in the notebook, so two things keep them small:

- **The library is embedded once.** Only the first viewer of a kernel session carries the JavaScript library
  (gzip-compressed, about 70 kB); later viewers reuse it. Set `pyiraspa.embed_library = "always"` for
  self-contained outputs, or `"never"` to load it from `pyiraspa.CDN_URL`; `view(embed=...)` overrides this
  per viewer, and `pyiraspa.load_library()` displays the library on its own (e.g. in the first cell).
  If the output that carries the library is cleared and the notebook is reopened, the other viewers try
  the CDN and otherwise ask to re-run a viewer cell.
- **Trajectories can be stored as numbers instead of text.** `addPositions(positions, elements, cell=...)`
  takes an array of shape (frames, atoms, 3) and stores 6 bytes per atom per frame (`precision="i16"`,
  resolution = extent / 65535) or 12 bytes (`"f32"`), about ten times smaller than PDB text.
  `addTrajectory(pdb_text, "pdb", compact=True)` does the same for a multi-model PDB file.

```python
v = pyiraspa.view()
v.addPositions(positions, "Ar", cell=(6.0, 6.0, 6.0), bonds=False, max_frames=200)   # numpy array or lists
# or: v.addTrajectory(open("movie.pdb").read(), "pdb", compact=True, elements="Ar", bonds=False)
v.setStyle({"vdw": {"scale": 0.266}})
v.addUnitCell()
v.setPlaybackControls(True)
v.zoomTo()
v
```

A cell that changes during the trajectory (NPT) is given per frame: `cell` of shape (frames, 3) or (frames, 6).
`read_pdb_trajectory(text)` returns such a list when the CRYST1 records of the models differ, and
`addTrajectory(..., compact=True)` passes it on. Bonds are then generated for every frame.

JavaScript: `viewer.addTrajectoryBinary({ elements, positions: base64, encoding: "f32" | "i16", origin, scale, cell, bonds })`.

### Atom colours, radii and selections

`setAtomStyle` overrides the colour, the sphere radius (in Å) or the visibility of atoms. Without a selection it
applies to all atoms; with one, all given criteria must match:

```python
v.addModel(open("peptide.pdb").read(), "pdb")
v.setAtomStyle(color="pink", radius=0.5)                    # all atoms
v.setAtomStyle(elements="H", hidden=True)                   # by element
v.setAtomStyle(resnames="ALA", elements="C", color="orange")  # by residue name (PDB) and element
v.setAtomStyle(names=["CA"], radius=0.45)                   # by atom name
v.setAtomStyle(indices=[0, 1, 2], color=(0.2, 0.4, 0.9))    # by atom index (0-based)
```

Colours are `"#rrggbb"`, a basic colour name, or `(r, g, b)` in 0..1. A call applies to the movies added so far
(`movieIndex=` for one movie, negative from the last), in all frames; later calls override earlier ones.
`addPositions` and `addTrajectory` take `color=` and `radius=` for the whole movie, e.g. Lennard-Jones particles:
`v.addTrajectory(pdb, "pdb", compact=True, bonds=False, color="pink", radius=0.5)`.

JavaScript: `viewer.setAtomStyle({ indices, elements, resnames, names }, { color, radius, hidden }, movieIndex)`.

Supercell example (bakes a larger cell):

```python
v.addModel(open("POSCAR").read(), "poscar")
v.replicate(2, 2, 2)
v.addUnitCell()
v.zoomTo()
```

Display replicas (iRASPA-QT style — view copies, keeps the primitive cell):

```python
v.addModel(open("structure.cif").read(), "cif")
v.setReplicas(2, 2, 2)          # 0..1 along each axis
# or centered: v.setReplicaRange((-1,-1,-1), (1,1,1))
v.addUnitCell()
v.zoomTo()
```

Formats for `addModel(..., format)`: `cif`, `mmcif`, `xyz`, `pdb`, `poscar` / `contcar` / `vasp`.
You can also pass a `Crystal` (asymmetric unit + space group); see below.

Bundled samples: `pyiraspa.demo_cif()`, `demo_poscar()`, `demo_xyz()`, `demo_traj_xyz()`, `demo_pdb()`, `demo_traj_pdb()`, or `pyiraspa.data_path("demo.cif")`.

### Crystal builder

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
v.addCrystal(s)  # native JS SymmetryKit expand (also: v.addModel(s))
v.setStyle({"sphere": {"scale": 1.0}, "stick": {}})
v.replicateUnitCell(1, 1, 1)
v.addUnitCell()
v.zoomTo()
v
```

Fractional asymmetric-unit coords go to ``viewer.addCrystal``; expansion uses SymmetryKit in JS.
In Python you can also expand locally: `Crystal.expand()` / `Crystal.atoms()`.

The embed is **static** (one-way Python → JS): after the cell renders, you can rotate/zoom without a live kernel.

## API (JavaScript)

```js
import { Viewer } from "iraspa-webgpu";

const viewer = await Viewer.create("#host", { width: 640, height: 480 });
viewer.addModel(cifText, "cif");
viewer.setStyle({ sphere: { scale: 0.25 }, stick: { radius: 0.12 } });
viewer.replicate(2, 1, 1);
viewer.addUnitCell();
viewer.setOrthographic(false);
viewer.setHideHydrogens(false);
viewer.setMeasureMode(false);
viewer.setAxes(true);
viewer.setCellAxes(true);  // RGB a/b/c at cell origin
viewer.setAmbientOcclusion(true, "medium"); // iRASPA object-space AO
viewer.setHDR(true, { exposure: 1.5 }); // iRASPA tone map (off in Fancy)
viewer.setMultisampling(); // anti-aliasing: highest sample count, or setMultisampling(4); off by default
viewer.setIsosurface({ opacity: 0.4, color: "#88ccee" }); // CUBE/CHGCAR mesh
viewer.setToolbar(true);   // Measure / AO / PNG / XYZ / CIF
viewer.zoomTo();
const xyz = viewer.toXYZ();
const cif = viewer.toCIF(0);
const png = await viewer.pngURI();
```

`setStyle` is py3Dmol-style, only the representations that are named are drawn: `{stick: {}}` gives sticks with atoms and bonds the same radius (licorice, default 0.25 Å), `{sphere: {}}` van der Waals spheres without bonds, and both together balls-and-sticks (`sphere.scale` multiplies the van der Waals radius). `setRepresentationStyle` applies the iRASPA presets: `default` (covalent radius × 0.7, bonds 0.15 Å), `fancy` (van der Waals + AO), `licorice` (0.25 Å).

Formats: `cif` / `mmcif`, `xyz`, `pdb`, `poscar` / `contcar` / `vasp`, **`cube`**, **`chgcar`** (also `locpot` / `elfcar`).

Ambient occlusion matches iRASPA-QT: multi-direction orthographic shadow maps are baked into a per-atom octahedral atlas (`low` / `medium` / `high`). Toggle via toolbar **AO** or `setAmbientOcclusion`. For a trajectory every frame gets its own atlas: frames are baked in the background after loading and kept as 8-bit textures, so playback and scrubbing reuse them. The cache has two tiers: by default as many frames stay on the GPU as fit in 256 MB (64 frames for 1024–65535 atoms, 256 for 256–1023), and the frames that no longer fit there are kept in main memory (up to 512 MB) and uploaded again when shown. Set the numbers with `setAmbientOcclusionCache(frames, memoryFrames)`. Frames outside both tiers are baked when shown.

HDR matches iRASPA-QT: per-fragment `1 - exp2(-color * exposure)` after lighting/AO and before HSV. **Default** and **licorice** enable it at exposure `1.5`; **Fancy** turns it off.

Atoms use **impostor spheres** (iRASPA billboards): orthographic disk formula or perspective ray–sphere, with corrected fragment depth. Bonds remain tessellated cylinders.

Volumes / isosurfaces: CUBE or CHGCAR load a scalar grid. Meshing uses **WebGPU histo-pyramid marching cubes** (iRASPA-QT OpenCL algorithm) with CPU classic MC as the immediate/fallback path. Opacity `1` draws opaque; lower opacity uses QT-style dual face-cull + premultiplied alpha. See `examples/web/isosurface-demo.html`.

Also: `removeAllModels()` / `clear()`, `setBackground(color)`, click atom for HUD (cartesian + fractional when cell present), measure mode for distances, `downloadPNG` / `downloadXYZ` / `downloadCIF`.

## Layout

```
packages/iraspa-webgpu/   TypeScript WebGPU library
python/pyiraspa/         Jupyter frontend (vendors IIFE bundle)
examples/web/            HTML smoke test
examples/data/           demo.cif / demo.xyz / demo.poscar / demo.pdb / demo.cube / demo.chgcar
scripts/                 run-*.sh helpers + parser tests
```

## Relation to iRASPA-QT

| Desktop (iRASPA-QT) | This project |
|---------------------|--------------|
| OpenGL 3.3 instanced spheres/cylinders | WebGPU + WGSL; impostor atom spheres + mesh cylinders |
| CIF/XYZ/POSCAR/PDB via symmetrykit | TS parsers; CIF expands Hall / H-M / IT number via ported symmetrykit Seitz DB |
| Volumes / isosurfaces | CUBE + CHGCAR → WebGPU histo-pyramid MC (OpenCL port) + CPU fallback; opaque / dual-cull transparent |
| Full GUI | Deferred |

## License

MIT
