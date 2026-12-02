"""pyiraspa — Jupyter notebook interface for iRASPA-WebGPU."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
import uuid
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Sequence, Union

from .crystal import Crystal, crystal
from .symmetry.space_group import (
    expand_asymmetric_unit,
    expand_fractional_sites,
    resolve_space_group,
    resolve_space_group_like,
)

__version__ = "0.1.1"

__all__ = [
    "Crystal",
    "crystal",
    "expand_asymmetric_unit",
    "expand_fractional_sites",
    "resolve_space_group",
    "resolve_space_group_like",
    "data_path",
    "demo_cif",
    "demo_poscar",
    "demo_xyz",
    "demo_traj_xyz",
    "demo_pdb",
    "demo_traj_pdb",
    "demo_irmof1",
    "demo_cubtc",
    "view",
    "load_library",
    "read_pdb_trajectory",
    "PDBTrajectory",
    "embed_library",
    "CDN_URL",
    "__version__",
]

_PKG = Path(__file__).resolve().parent
_STATIC = _PKG / "static" / "iraspa-webgpu.js"
_DATA = _PKG / "data"

#: Where a viewer looks for the library when it is not in the notebook (see ``embed_library``).
#: Derived from ``__version__``: the npm package ``iraspa-webgpu`` must be published with the same version.
CDN_URL = f"https://cdn.jsdelivr.net/npm/iraspa-webgpu@{__version__}/dist/iraspa-webgpu.iife.js"

#: How the JavaScript library is stored in the notebook outputs:
#:
#: - ``"once"`` (default): only the first viewer of a kernel session carries the library (gzip-compressed,
#:   about 70 kB); all later viewers reuse it. If the output of that first viewer is cleared and the notebook
#:   is reopened, the other viewers load the library from ``CDN_URL``, or ask to re-run a viewer cell.
#: - ``"always"``: every viewer output carries the library (self-contained outputs, larger notebooks).
#: - ``"never"``: no viewer carries it; the library is loaded from ``CDN_URL`` (needs a network connection).
embed_library = "once"

_embed_state: dict = {"done": False, "cell": None}


def _current_cell_id() -> Optional[str]:
    """Identifier of the notebook cell that is being executed, if the front end sends one."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        parent = shell.get_parent() if shell is not None else {}
        metadata = parent.get("metadata", {}) if isinstance(parent, dict) else {}
        cell_id = metadata.get("cellId") or metadata.get("cell_id")
        return str(cell_id) if cell_id else None
    except Exception:
        return None


def _library_html() -> str:
    """A script that defines ``window.iRASPA`` from the bundled library (stored gzip-compressed)."""
    if not _STATIC.is_file():
        return ""
    code = _STATIC.read_bytes()
    payload = base64.b64encode(gzip.compress(code, 9, mtime=0)).decode("ascii")
    # The page of a notebook outlives the kernel: without the build check it would keep the library it
    # loaded first, also after pyiraspa has been upgraded and the kernel restarted.
    build = hashlib.sha1(code).hexdigest()[:16]
    return f"""<script>
(function() {{
  if (window.__iraspaBuild === "{build}" && (window.iRASPA || window.__iraspaLoad)) return;
  window.__iraspaBuild = "{build}";
  window.__iraspaLoad = (async function() {{
    var b = atob("{payload}");
    var u = new Uint8Array(b.length);
    for (var i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    var stream = new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"));
    var code = await new Response(stream).text();
    var s = document.createElement("script");
    s.textContent = code;
    document.head.appendChild(s);
    if (!window.iRASPA) throw new Error("iRASPA library did not load");
  }})();
  window.__iraspaLoad.catch(function() {{}});
}})();
</script>
"""


def load_library():
    """Display the JavaScript library on its own (optional, e.g. in the first cell of a notebook).

    The viewers of all other cells then reuse it, and none of their outputs has to carry it.
    """
    from IPython.display import HTML, display

    _embed_state["done"] = True
    _embed_state["cell"] = _current_cell_id()
    display(HTML(_library_html()))


def _flatten(values: Any) -> list:
    """Nested sequences (or a numpy array) -> (flat list of floats, shape)."""
    try:
        import numpy as np

        array = np.asarray(values, dtype=float)
        return array.ravel().tolist(), tuple(array.shape)
    except ImportError:
        pass
    shape = []
    level = values
    while isinstance(level, (list, tuple)):
        shape.append(len(level))
        level = level[0] if level else None
    flat = [values]
    for _ in shape:
        flat = [x for sub in flat for x in sub]
    return [float(x) for x in flat], tuple(shape)


class PDBTrajectory(NamedTuple):
    """The result of :func:`read_pdb_trajectory`."""

    elements: list
    positions: list  # frames x atoms x [x, y, z]
    cell: Any  # (a, b, c, alpha, beta, gamma), a list of these (one per frame) if the cell changes, or None
    labels: list  # atom names
    resnames: list  # residue names


def read_pdb_trajectory(text: str) -> PDBTrajectory:
    """Parse a (multi-model) PDB file into ``(elements, positions, cell, labels, resnames)``.

    ``positions`` is a list of frames, each a list of ``[x, y, z]``. ``cell`` is ``(a, b, c, alpha, beta, gamma)``
    from the CRYST1 records: one tuple if all models have the same cell, a list with one tuple per model if the
    cell changes (e.g. an NPT simulation), or None without CRYST1 records. The element is taken from columns
    77-78, or else from the atom name. All models must have the same number of atoms.
    """
    frames: list = []
    cells: list = []
    current: list = []
    elements: list = []
    labels: list = []
    resnames: list = []
    cell = None

    def flush():
        nonlocal current
        if current:
            frames.append(current)
            cells.append(cell)
        current = []

    for raw in text.splitlines():
        if raw.startswith("CRYST1") and len(raw) >= 54:
            try:
                cell = tuple(float(raw[a:b]) for a, b in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54)))
            except ValueError:
                pass
        elif raw.startswith("MODEL") or raw.startswith("ENDMDL"):
            flush()
        elif (raw.startswith("ATOM") or raw.startswith("HETATM")) and len(raw) >= 54:
            current.append([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])])
            if not frames:  # first frame: elements, atom names and residue names
                name = raw[12:16].strip()
                element = raw[76:78].strip() if len(raw) >= 78 else ""
                if not element:
                    letters = "".join(ch for ch in name if ch.isalpha())
                    element = letters[:1].upper() if letters else "X"
                elements.append(element[:1].upper() + element[1:].lower())
                labels.append(name)
                resnames.append(raw[17:20].strip())
    flush()
    if not frames:
        raise ValueError("No ATOM/HETATM records in the PDB data")
    if any(len(frame) != len(elements) for frame in frames):
        raise ValueError("The models of the PDB data do not all have the same number of atoms")
    if any(c is None for c in cells):
        result_cell = None
    elif all(c == cells[0] for c in cells):
        result_cell = cells[0]
    else:
        result_cell = cells
    return PDBTrajectory(elements, frames, result_cell, labels, resnames)



def data_path(name: str) -> Path:
    """Path to a bundled example file (e.g. ``demo.cif``)."""
    path = _DATA / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Bundled data file not found: {name} (looked in {_DATA})"
        )
    return path


def demo_cif() -> str:
    """Return the bundled MOF-fragment CIF text."""
    return data_path("demo.cif").read_text(encoding="utf-8")


def demo_poscar() -> str:
    return data_path("demo.poscar").read_text(encoding="utf-8")


def demo_xyz() -> str:
    return data_path("demo.xyz").read_text(encoding="utf-8")


def demo_traj_xyz() -> str:
    """Bundled multi-frame XYZ trajectory (water bend)."""
    return data_path("demo_traj.xyz").read_text(encoding="utf-8")


def demo_pdb() -> str:
    return data_path("demo.pdb").read_text(encoding="utf-8")


def demo_traj_pdb() -> str:
    """Bundled multi-model PDB trajectory (water bend)."""
    return data_path("demo_traj.pdb").read_text(encoding="utf-8")


def demo_irmof1() -> str:
    """Bundled IRMOF-1 CIF (Fm-3m, full crystal)."""
    return data_path("IRMOF-1.cif").read_text(encoding="utf-8")


def demo_cubtc() -> str:
    """Bundled Cu-BTC (HKUST-1) CIF."""
    return data_path("Cu-BTC.cif").read_text(encoding="utf-8")


def _js_literal(value: Any) -> str:
    return json.dumps(value)


class view:
    """Accumulate viewer commands and embed a static WebGPU viewer in Jupyter.

    Communication is one-way (Python → JS), like py3Dmol: after the cell
    renders, interaction works without a live kernel.

    Click an atom to show element / label / coordinates in the viewer HUD.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        background: str = "white",
        js: Optional[str] = None,
        embed: Optional[str] = None,
    ) -> None:
        if embed not in (None, "once", "always", "never"):
            raise ValueError('embed must be "once", "always" or "never"')
        self._embed = embed  # None: use pyiraspa.embed_library
        self.width = width
        self.height = height
        self._id = "iraspa_" + uuid.uuid4().hex
        self._commands: list[str] = []
        self._js_url = js
        self._background = background

    def addModel(
        self,
        data: Union[str, Crystal],
        format: str = "cif",
        name: Optional[str] = None,
    ) -> "view":
        """Add a new Movie. For XYZ, multi-frame files become a trajectory.

        Pass a :class:`Crystal` to use native ``addCrystal`` (SymmetryKit in JS).
        """
        if isinstance(data, Crystal):
            return self.addCrystal(data, name=name)
        payload = data
        fmt = format
        label = name
        if label is None:
            self._commands.append(
                f"viewer.addModel({_js_literal(payload)}, {_js_literal(fmt)});"
            )
        else:
            self._commands.append(
                f"viewer.addModel({_js_literal(payload)}, {_js_literal(fmt)}, {_js_literal(label)});"
            )
        return self

    def addCrystal(
        self,
        data: Union[Crystal, Mapping[str, Any]],
        name: Optional[str] = None,
    ) -> "view":
        """Add a crystal via native JS ``addCrystal`` (no CIF round-trip)."""
        if isinstance(data, Crystal):
            spec = data.to_spec()
            label = name if name is not None else data.name
        else:
            spec = dict(data)
            label = name if name is not None else spec.get("name")
        if label is None:
            self._commands.append(f"viewer.addCrystal({_js_literal(spec)});")
        else:
            self._commands.append(
                f"viewer.addCrystal({_js_literal(spec)}, {_js_literal(label)});"
            )
        return self

    def addPositions(
        self,
        positions: Any,
        elements: Union[str, Sequence[str]],
        cell: Optional[Sequence[float]] = None,
        name: Optional[str] = None,
        precision: str = "i16",
        bonds: bool = True,
        labels: Optional[Sequence[str]] = None,
        max_frames: Optional[int] = None,
        resnames: Optional[Sequence[str]] = None,
        color: Any = None,
        radius: Optional[float] = None,
    ) -> "view":
        """Add a Movie from an array of positions (compact: a few bytes per atom per frame).

        ``positions`` has shape (frames, atoms, 3) or (atoms, 3), in Å (a numpy array or nested lists).
        ``elements`` is one symbol per atom, or a single symbol for all atoms. ``cell`` is (a, b, c) or
        (a, b, c, alpha, beta, gamma), or one such cell per frame (shape (frames, 3) or (frames, 6), e.g. for an
        NPT simulation). ``color`` and ``radius`` (in Å) set the colour and the sphere radius of all atoms of this
        movie (see :meth:`setAtomStyle` for selections); ``resnames`` are optional residue names. ``precision`` is "i16" (16-bit, resolution = extent / 65535, default)
        or "f32" (32-bit floats). With ``bonds=False`` no bonds are generated (e.g. for Lennard-Jones particles).
        ``max_frames`` keeps at most that number of frames, evenly spaced.
        """
        if precision not in ("i16", "f32"):
            raise ValueError('precision must be "i16" or "f32"')
        flat, shape = _flatten(positions)
        if len(shape) == 2:
            shape = (1,) + shape
        if len(shape) != 3 or shape[2] != 3 or shape[0] == 0 or shape[1] == 0:
            raise ValueError("positions must have shape (frames, atoms, 3) or (atoms, 3)")
        n_frames, n_atoms = shape[0], shape[1]
        if any(x != x or x in (float("inf"), float("-inf")) for x in flat):
            raise ValueError("positions contains NaN or infinite values")
        symbols = [elements] * n_atoms if isinstance(elements, str) else [str(e) for e in elements]
        if len(symbols) != n_atoms:
            raise ValueError(f"elements has {len(symbols)} entries, but there are {n_atoms} atoms")
        if labels is not None and len(labels) != n_atoms:
            raise ValueError(f"labels has {len(labels)} entries, but there are {n_atoms} atoms")
        if resnames is not None and len(resnames) != n_atoms:
            raise ValueError(f"resnames has {len(resnames)} entries, but there are {n_atoms} atoms")

        def one_cell(values: Any) -> list:
            out = [float(x) for x in values]
            if len(out) == 3:
                out += [90.0, 90.0, 90.0]
            if len(out) != 6:
                raise ValueError("cell must be (a, b, c) or (a, b, c, alpha, beta, gamma), or one of these per frame")
            return out

        cells: Any = None
        if cell is not None:
            cell_flat, cell_shape = _flatten(cell)
            if len(cell_shape) == 1:
                cells = one_cell(cell_flat)
            elif len(cell_shape) == 2 and cell_shape[0] == n_frames:
                width = cell_shape[1]
                cells = [one_cell(cell_flat[f * width : (f + 1) * width]) for f in range(n_frames)]
            else:
                raise ValueError(f"cell must be one cell, or one cell for each of the {n_frames} frames")

        per_frame = n_atoms * 3
        if max_frames is not None and n_frames > max_frames:
            if max_frames < 1:
                raise ValueError("max_frames must be at least 1")
            if max_frames == 1:
                keep = [0]
            else:
                keep = sorted({round(k * (n_frames - 1) / (max_frames - 1)) for k in range(max_frames)})
            flat = [x for f in keep for x in flat[f * per_frame : (f + 1) * per_frame]]
            if cells is not None and isinstance(cells[0], list):
                cells = [cells[f] for f in keep]
            n_frames = len(keep)

        spec: dict = {"elements": symbols, "frames": n_frames, "encoding": precision, "bonds": bool(bonds)}
        if precision == "f32":
            raw = struct.pack(f"<{len(flat)}f", *flat)
        else:
            origin = [min(flat[d::3]) for d in range(3)]
            extent = [max(flat[d::3]) - origin[d] for d in range(3)]
            scale = [e / 65535.0 if e > 0.0 else 1.0 for e in extent]
            quantized = [min(65535, max(0, round((x - origin[i % 3]) / scale[i % 3]))) for i, x in enumerate(flat)]
            raw = struct.pack(f"<{len(quantized)}H", *quantized)
            spec["origin"] = origin
            spec["scale"] = scale
        spec["positions"] = base64.b64encode(raw).decode("ascii")
        if cells is not None:
            spec["cell"] = cells
        if labels is not None:
            spec["labels"] = [str(x) for x in labels]
        if resnames is not None:
            spec["resnames"] = [str(x) for x in resnames]
        if name is None:
            self._commands.append(f"viewer.addTrajectoryBinary({_js_literal(spec)});")
        else:
            self._commands.append(f"viewer.addTrajectoryBinary({_js_literal(spec)}, {_js_literal(name)});")
        if color is not None or radius is not None:
            self.setAtomStyle(color=color, radius=radius, movieIndex=-1)
        return self

    def setAtomStyle(
        self,
        *,
        indices: Optional[Sequence[int]] = None,
        elements: Union[None, str, Sequence[str]] = None,
        resnames: Union[None, str, Sequence[str]] = None,
        names: Union[None, str, Sequence[str]] = None,
        color: Any = None,
        radius: Optional[float] = None,
        hidden: Optional[bool] = None,
        movieIndex: Optional[int] = None,
    ) -> "view":
        """Override the colour, radius or visibility of atoms.

        Selection (all given criteria must match; without any, all atoms are selected): ``indices`` (0-based atom
        indices), ``elements`` ("O" or ["C", "N"]), ``resnames`` (PDB residue names) and ``names`` (atom names).
        Style: ``color`` ("#rrggbb", a colour name such as "pink", or (r, g, b) in 0..1), ``radius`` (sphere radius
        in Å, instead of the element radius times the style scale) and ``hidden``. The call applies to the movies
        added so far: to all of them, or to ``movieIndex`` (negative counts from the last one). Later calls
        override earlier ones, so a general style can be followed by a more specific one.

        Example: ``v.setAtomStyle(elements="H", hidden=True)``; ``v.setAtomStyle(resnames="ALA", color="orange")``.
        """
        selection: dict = {}
        if indices is not None:
            selection["indices"] = [int(i) for i in indices]
        for key, value in (("elements", elements), ("resnames", resnames), ("names", names)):
            if value is not None:
                selection[key] = [value] if isinstance(value, str) else [str(x) for x in value]
        style: dict = {}
        if color is not None:
            if isinstance(color, str):
                style["color"] = color
            else:
                rgb = [float(x) for x in color]
                if len(rgb) != 3 or not all(0.0 <= x <= 1.0 for x in rgb):
                    raise ValueError("color must be a string or (r, g, b) with values between 0 and 1")
                style["color"] = rgb
        if radius is not None:
            if not float(radius) > 0.0:
                raise ValueError("radius must be positive")
            style["radius"] = float(radius)
        if hidden is not None:
            style["hidden"] = bool(hidden)
        if not style:
            raise ValueError("setAtomStyle: give at least one of color, radius and hidden")
        args = f"{_js_literal(selection)}, {_js_literal(style)}"
        if movieIndex is not None:
            args += f", {int(movieIndex)}"
        self._commands.append(f"viewer.setAtomStyle({args});")
        return self

    def addTrajectory(
        self,
        data: str,
        format: str = "xyz",
        name: Optional[str] = None,
        compact: bool = False,
        elements: Union[None, str, Sequence[str]] = None,
        bonds: bool = True,
        precision: str = "i16",
        max_frames: Optional[int] = None,
        color: Any = None,
        radius: Optional[float] = None,
    ) -> "view":
        """Add a Movie from multi-frame XYZ/PDB (or a single-frame other format).

        With ``compact=True`` (PDB only) the file is read in Python and stored as a compact array of positions
        (see :meth:`addPositions`): about ten times smaller in the notebook than the PDB text. ``elements``
        then optionally overrides the elements of the file (one symbol for all atoms, or one per atom), and
        ``bonds``, ``precision`` and ``max_frames`` are passed on. A cell that changes from model to model
        (CRYST1 records, e.g. NPT) is kept per frame. ``color`` and ``radius`` (Å) set the colour and sphere
        radius of all atoms of this movie (also without ``compact``).
        """
        if compact:
            if format.lower() != "pdb":
                raise ValueError("compact=True is only available for the pdb format")
            pdb = read_pdb_trajectory(data)
            return self.addPositions(
                pdb.positions,
                pdb.elements if elements is None else elements,
                cell=pdb.cell,
                name=name,
                precision=precision,
                bonds=bonds,
                labels=pdb.labels,
                max_frames=max_frames,
                resnames=pdb.resnames,
                color=color,
                radius=radius,
            )
        if name is None:
            self._commands.append(
                f"viewer.addTrajectory({_js_literal(data)}, {_js_literal(format)});"
            )
        else:
            self._commands.append(
                f"viewer.addTrajectory({_js_literal(data)}, {_js_literal(format)}, {_js_literal(name)});"
            )
        if color is not None or radius is not None:
            self.setAtomStyle(color=color, radius=radius, movieIndex=-1)
        return self

    def addFrame(self, data: str, format: str = "cif", movieIndex: Optional[int] = None) -> "view":
        """Append a frame to the last movie (or movieIndex)."""
        if movieIndex is None:
            self._commands.append(
                f"viewer.addFrame({_js_literal(data)}, {_js_literal(format)});"
            )
        else:
            self._commands.append(
                f"viewer.addFrame({_js_literal(data)}, {_js_literal(format)}, {int(movieIndex)});"
            )
        return self

    def addScene(self, name: Optional[str] = None) -> "view":
        """Start a new Scene (collage row)."""
        if name is None:
            self._commands.append("viewer.addScene();")
        else:
            self._commands.append(f"viewer.addScene({_js_literal(name)});")
        return self

    def arrangeCollage(self, gap: float = 3.0) -> "view":
        """Place movies side-by-side (scenes as rows) by setting origins."""
        self._commands.append(f"viewer.arrangeCollage({float(gap)});")
        return self

    def setFrame(self, index: int) -> "view":
        """Sync selected frame index across all movies."""
        self._commands.append(f"viewer.setFrame({int(index)});")
        return self

    def setPlaybackControls(self, on: bool = True) -> "view":
        """Show Play/Stop, step buttons, loop, and frame timeline slider."""
        self._commands.append(
            f"viewer.setPlaybackControls({'true' if on else 'false'});"
        )
        return self

    def setFPS(self, fps: float) -> "view":
        self._commands.append(f"viewer.setFPS({float(fps)});")
        return self

    def setLoop(self, on: bool = True) -> "view":
        self._commands.append(f"viewer.setLoop({'true' if on else 'false'});")
        return self

    def stepFrame(self, delta: int = 1) -> "view":
        self._commands.append(f"viewer.stepFrame({int(delta)});")
        return self

    def play(self) -> "view":
        self._commands.append("viewer.play();")
        return self

    def stop(self) -> "view":
        self._commands.append("viewer.stop();")
        return self

    def addOscillatingMovie(
        self,
        data: str,
        format: str = "cif",
        frames: int = 24,
        amplitude: float = 0.4,
        name: Optional[str] = None,
    ) -> "view":
        """Add a Movie with a sine-displaced trajectory (visible motion for demos)."""
        opts: dict[str, Any] = {"frames": int(frames), "amplitude": float(amplitude)}
        if name is not None:
            opts["name"] = name
        self._commands.append(
            f"viewer.addOscillatingMovie({_js_literal(data)}, {_js_literal(format)}, {_js_literal(opts)});"
        )
        return self

    def setMovieOrigin(self, movieIndex: int, x: float, y: float, z: float) -> "view":
        self._commands.append(
            f"viewer.setMovieOrigin({int(movieIndex)}, {float(x)}, {float(y)}, {float(z)});"
        )
        return self

    def setStyle(self, *args: Mapping[str, Any] | None) -> "view":
        """py3Dmol-style: ``setStyle(style)`` or ``setStyle(selection, style)``.

        Only the representations that are named are drawn:

        - ``{"stick": {}}``: sticks, atoms and bonds the same radius (licorice);
          ``radius`` in Å, default 0.25.
        - ``{"sphere": {}}``: van der Waals spheres, no bonds; ``scale`` multiplies
          the van der Waals radius (default 1), ``radius`` sets it in Å.
        - ``{"sphere": {"scale": 0.3}, "stick": {"radius": 0.15}}``: balls-and-sticks.

        The style applies to all atoms: the selection must be empty (``{}``). Use
        :meth:`setAtomStyle` for the colour, radius and visibility of single atoms.
        """
        if len(args) == 1:
            style = args[0]
        elif len(args) == 2:
            selection, style = args
            if selection:
                raise ValueError("setStyle: atom selections are not supported, use setAtomStyle")
        else:
            raise TypeError("setStyle takes a style, or a selection and a style")
        self._commands.append(f"viewer.setStyle({_js_literal(dict(style or {}))});")
        return self

    def setRepresentationStyle(self, style: str = "fancy") -> "view":
        """iRASPA preset: ``default`` | ``fancy`` (VDW+AO) | ``licorice``."""
        self._commands.append(f"viewer.setRepresentationStyle({_js_literal(style)});")
        return self

    def addUnitCell(self) -> "view":
        self._commands.append("viewer.addUnitCell();")
        return self

    def setUnitCell(self, on: bool = True) -> "view":
        self._commands.append(f"viewer.setUnitCell({'true' if on else 'false'});")
        return self

    def setUnitCellScale(self, scale: float = 1.0) -> "view":
        """iRASPA unitCellScaleFactor — thickness of the cell frame."""
        self._commands.append(f"viewer.setUnitCellScale({float(scale)});")
        return self

    def setReplicas(
        self,
        nx: int,
        ny: int,
        nz: int,
        allModels: bool = False,
    ) -> "view":
        """iRASPA-QT display replicas (n×m×p view copies; does not bake a supercell)."""
        self._commands.append(
            f"viewer.setReplicas({int(nx)}, {int(ny)}, {int(nz)}, "
            f"{'true' if allModels else 'false'});"
        )
        return self

    def replicateUnitCell(
        self,
        nx: int = 1,
        ny: int = 1,
        nz: int = 1,
        allModels: bool = False,
    ) -> "view":
        """Alias for :meth:`setReplicas` (py3Dmol-style name)."""
        return self.setReplicas(nx, ny, nz, allModels=allModels)

    def setReplicaRange(
        self,
        min_ijk: tuple[int, int, int],
        max_ijk: tuple[int, int, int],
        allModels: bool = False,
    ) -> "view":
        """Inclusive replica range per axis (negative indices allowed)."""
        mn = ",".join(str(int(x)) for x in min_ijk)
        mx = ",".join(str(int(x)) for x in max_ijk)
        self._commands.append(
            f"viewer.setReplicaRange([{mn}], [{mx}], "
            f"{'true' if allModels else 'false'});"
        )
        return self

    def replicate(
        self,
        nx: int,
        ny: int,
        nz: int,
        allModels: bool = False,
    ) -> "view":
        """Bake an n×m×p supercell (expands lattice; resets display replicas)."""
        self._commands.append(
            f"viewer.replicate({int(nx)}, {int(ny)}, {int(nz)}, "
            f"{'true' if allModels else 'false'});"
        )
        return self

    def setBackground(self, color: str) -> "view":
        self._background = color
        self._commands.append(f"viewer.setBackground({_js_literal(color)});")
        return self

    def setOrthographic(self, on: bool = True) -> "view":
        self._commands.append(f"viewer.setOrthographic({'true' if on else 'false'});")
        return self

    def setHideHydrogens(self, on: bool = True) -> "view":
        self._commands.append(f"viewer.setHideHydrogens({'true' if on else 'false'});")
        return self

    def setAxes(self, on: bool = True) -> "view":
        """Show/hide the global XYZ orientation widget (off by default)."""
        self._commands.append(f"viewer.setAxes({'true' if on else 'false'});")
        return self

    def setCellAxes(self, on: bool = True) -> "view":
        """Draw RGB a/b/c axes from each structure cell origin."""
        self._commands.append(f"viewer.setCellAxes({'true' if on else 'false'});")
        return self

    def setToolbar(self, on: bool = True) -> "view":
        """Show Measure / AO / PNG / XYZ / CIF toolbar."""
        self._commands.append(f"viewer.setToolbar({'true' if on else 'false'});")
        return self

    def setAmbientOcclusion(
        self, on: bool = True, quality: str = "medium"
    ) -> "view":
        """Enable iRASPA-style object-space ambient occlusion (low|medium|high)."""
        self._commands.append(
            f"viewer.setAmbientOcclusion({'true' if on else 'false'}, {_js_literal(quality)});"
        )
        return self

    def setAmbientOcclusionCache(self, frames: int | None = None, memory_frames: int | None = None) -> "view":
        """Number of trajectory frames whose baked AO is kept: ``frames`` on the GPU, and
        ``memory_frames`` more in main memory (loaded to the GPU again when they are shown).

        None (default) keeps as many as fit in 256 MB on the GPU and in 512 MB of main memory;
        ``memory_frames=0`` switches the main-memory tier off.
        """
        arg = "null" if frames is None else str(int(frames))
        memory = "null" if memory_frames is None else str(int(memory_frames))
        self._commands.append(f"viewer.setAmbientOcclusionCache({arg}, {memory});")
        return self

    def setMultisampling(self, samples: int | bool | None = None) -> "view":
        """Multisample anti-aliasing of the edges of atoms, bonds and isosurfaces (default off).

        Without an argument (or ``True``) the highest sample count available is used; a number asks
        for that many samples per pixel, and ``False``, 0 or 1 switch it off. WebGPU has one
        multisampled count, 4: any other number above 1 becomes 4.
        """
        if samples is None or samples is True:
            arg = "true"
        elif samples is False:
            arg = "false"
        else:
            if int(samples) < 0:
                raise ValueError("setMultisampling: the number of samples cannot be negative")
            arg = str(int(samples))
        self._commands.append(f"viewer.setMultisampling({arg});")
        return self

    def setHDR(
        self,
        on: bool = True,
        exposure: float | None = None,
        bonds: bool | None = None,
    ) -> "view":
        """iRASPA HDR tone map (default/licorice on @ 1.5; Fancy off)."""
        opts: list[str] = []
        if exposure is not None:
            opts.append(f"exposure: {float(exposure)}")
        if bonds is not None:
            opts.append(f"bonds: {'true' if bonds else 'false'}")
        opt_js = ("{ " + ", ".join(opts) + " }") if opts else "undefined"
        self._commands.append(
            f"viewer.setHDR({'true' if on else 'false'}, {opt_js});"
        )
        return self

    def setIsosurface(
        self,
        isolevel: float | None = None,
        opacity: float | None = None,
        color: str | None = None,
        color_back: str | None = None,
        visible: bool | None = None,
        all_frames: bool = False,
    ) -> "view":
        """Configure CUBE/CHGCAR isosurface (opacity&lt;1 → transparent dual-cull)."""
        opts: list[str] = []
        if isolevel is not None:
            opts.append(f"isolevel: {float(isolevel)}")
        if opacity is not None:
            opts.append(f"opacity: {float(opacity)}")
        if color is not None:
            opts.append(f"color: {_js_literal(color)}")
        if color_back is not None:
            opts.append(f"colorBack: {_js_literal(color_back)}")
        if visible is not None:
            opts.append(f"visible: {'true' if visible else 'false'}")
        if all_frames:
            opts.append("all: true")
        opt_js = "{ " + ", ".join(opts) + " }" if opts else "{}"
        self._commands.append(f"viewer.setIsosurface({opt_js});")
        return self

    def setMovieLabels(self, on: bool = True) -> "view":
        """Show floating name labels above each movie (collage)."""
        self._commands.append(f"viewer.setMovieLabels({'true' if on else 'false'});")
        return self

    def setMeasureMode(self, on: bool = True) -> "view":
        """Enable click-two-atoms distance measurement (Å)."""
        self._commands.append(f"viewer.setMeasureMode({'true' if on else 'false'});")
        return self

    def zoomTo(self) -> "view":
        self._commands.append("viewer.zoomTo();")
        return self

    def clear(self) -> "view":
        self._commands.append("viewer.clear();")
        return self

    def removeAllModels(self) -> "view":
        self._commands.append("viewer.removeAllModels();")
        return self

    def _library_script(self) -> str:
        """The library for this output: a custom URL, the embedded bundle, or nothing (reuse / CDN)."""
        if self._js_url:
            return f'<script src="{self._js_url}"></script>'
        mode = self._embed or embed_library
        if mode not in ("once", "always", "never"):
            raise ValueError('pyiraspa.embed_library must be "once", "always" or "never"')
        if mode == "never":
            return ""
        if mode == "once":
            cell = _current_cell_id()
            # Embed in the first viewer of the session, and again when the cell that carries the library is re-run
            if _embed_state["done"] and not (cell is not None and cell == _embed_state["cell"]):
                return ""
            _embed_state["done"] = True
            _embed_state["cell"] = cell
        return _library_html()

    def _repr_html_(self) -> str:
        uid = self._id
        cmds = "\n    ".join(self._commands)
        lib = self._library_script()
        options = (
            f"{{ width: {self.width}, height: {self.height}, background: {_js_literal(self._background)} }}"
        )
        return f"""
<div id="{uid}" style="width:{self.width}px;height:{self.height}px;position:relative;"></div>
{lib}
<script>
(function() {{
  var el = document.getElementById("{uid}");
  function fail(msg) {{
    el.innerHTML = "<pre style='color:#a00;padding:8px;white-space:pre-wrap'></pre>";
    el.firstChild.textContent = msg;
  }}
  if (!navigator.gpu) {{
    fail("WebGPU is required (Chrome/Edge 113+ or Safari 18+).");
    return;
  }}
  function start() {{
    var api = window.iRASPA;
    var viewer = api.createViewer ? api.createViewer("{uid}", {options}) : new api.Viewer("{uid}", {options});
    viewer.ready().then(function() {{
    {cmds}
    }}).catch(function(err) {{ fail(String(err)); }});
  }}
  function missing() {{
    fail("The iRASPA viewer library is not in this notebook any more, and could not be downloaded. "
      + "Re-run this cell (or any cell that shows a viewer).");
  }}
  function fromCDN() {{
    if (window.iRASPA) return start();
    if (!window.__iraspaCDN) {{
      window.__iraspaCDN = new Promise(function(resolve, reject) {{
        var s = document.createElement("script");
        s.src = {_js_literal(CDN_URL)};
        s.onload = function() {{ window.iRASPA ? resolve() : reject(); }};
        s.onerror = reject;
        document.head.appendChild(s);
      }});
    }}
    window.__iraspaCDN.then(start, missing);
  }}
  var t0 = Date.now();
  (function wait() {{
    // A load in progress comes first: it may be replacing an older library that is still on the page
    if (window.__iraspaLoad) {{
      window.__iraspaLoad.then(function() {{ window.iRASPA ? start() : fromCDN(); }}, fromCDN);
      return;
    }}
    if (window.iRASPA && (window.iRASPA.createViewer || window.iRASPA.Viewer)) return start();
    // Another output of this notebook may still be loading the library: wait briefly before downloading it
    if (Date.now() - t0 < 2000) return setTimeout(wait, 50);
    fromCDN();
  }})();
}})();
</script>
"""

    def show(self) -> "view":
        try:
            from IPython.display import display

            display(self)
        except Exception:
            pass
        return self

    def __repr__(self) -> str:
        return f"<pyiraspa.view id={self._id} commands={len(self._commands)}>"
