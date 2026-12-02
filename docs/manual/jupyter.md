# Jupyter / pyiraspa
\page jupyter Jupyter / pyiraspa

`pyiraspa` embeds the iRASPA-WebGPU IIFE in a Jupyter cell (VS Code / Cursor notebooks work well).

## Basic view

```python
import pyiraspa

v = pyiraspa.view(width=720, height=420)
v.addModel(pyiraspa.demo_cif(), "cif", "MOF")
v.setStyle({"sphere": {"scale": 0.25}, "stick": {"radius": 0.12}})
v.addUnitCell()
v.zoomTo()
v
```

The embed is **static** (one-way Python → JS): after the cell renders you can rotate/zoom in the browser without a live kernel round-trip.

## Hierarchy

| Call | Meaning |
|------|---------|
| `addModel` | New movie (structure) |
| `addFrame` | Animation frame on a movie |
| `addScene` | New collage row |
| `setFrame(i)` | Sync frame index |
| `setMovieOrigin(i, x, y, z)` | Manual placement (like iRASPA cell origin) |

Collage helpers: `arrangeCollage`, `setMovieLabels`, `setPlaybackControls`.

## Styles and replicas

```python
v.setStyle({"sphere": {"scale": 0.25}, "stick": {"radius": 0.12}})
v.replicate(2, 2, 2)                 # bake a larger cell
v.setReplicas(2, 2, 2)               # display copies, keep primitive
v.setReplicaRange((-1, -1, -1), (1, 1, 1))
```

Styles: `sphere` + `stick`, `vdw`, `licorice`.

## Axes and display

```python
v.setAxes(True)          # global XYZ widget (off by default)
v.setCellAxes(True)      # RGB a/b/c at cell origin
v.setAmbientOcclusion(True, "medium")
v.setHDR(True)           # or exposure via options
v.setMultisampling()     # anti-aliasing with the highest sample count; setMultisampling(4), off by default
v.setOrthographic(False)
v.setHideHydrogens(False)
```

## Trajectories

- Multi-frame XYZ / multi-model PDB via `addModel` / `addTrajectory`
- `addOscillatingMovie(data, format, frames=24)` for a simple moving demo
- Keys (focus the viewer): Space play/stop, ←/→ step frames

See notebooks under `examples/notebooks/`.
