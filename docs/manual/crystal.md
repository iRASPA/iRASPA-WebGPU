# Crystal builder
\page crystal Crystal builder

Build a structure from an asymmetric unit and space group, then expand with SymmetryKit.

## Python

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

# Expand in Python (local SymmetryKit port)
atoms = s.expand()          # list of (element, x, y, z) fractional
cif = s.to_cif(expand=True)

# Or hand off to the viewer (JS SymmetryKit expand)
v = view(width=900, height=500)
v.addCrystal(s)             # also: v.addModel(s)
v.setStyle({"sphere": {"scale": 1.0}, "stick": {}})
v.replicateUnitCell(1, 1, 1)
v.addUnitCell()
v.zoomTo()
v
```

Useful methods: `atoms()`, `to_cif(expand=...)`, `to_spec()`, `setting()`.

## JavaScript

```js
viewer.addCrystal({
  cell: [11.8671, 11.8671, 11.8671],
  spacegroup: 221,
  sites: [
    { element: "Si", x: 0.3683, y: 0.1847, z: 0.0 },
    // ...
  ],
});
```

Fractional coordinates are for the asymmetric unit; expansion uses the ported Seitz / Hall database.
