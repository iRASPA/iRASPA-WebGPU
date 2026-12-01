"""Crystal builder: asymmetric unit + SymmetryKit expansion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence, Union

from .symmetry.space_group import (
    SpaceGroupLike,
    cell_vectors,
    expand_asymmetric_unit,
    fractional_to_cartesian,
    resolve_space_group_like,
)

CellLike = Union[Sequence[float], tuple[float, ...]]
Site = tuple[str, float, float, float]
CoordLike = Sequence[float]
Atom = tuple[str, float, float, float]  # element, x, y, z (Å or frac)


def _normalize_cell(cell: CellLike) -> tuple[float, float, float, float, float, float]:
    vals = [float(x) for x in cell]
    if len(vals) == 3:
        a, b, c = vals
        return (a, b, c, 90.0, 90.0, 90.0)
    if len(vals) == 6:
        a, b, c, alpha, beta, gamma = vals
        return (a, b, c, alpha, beta, gamma)
    raise ValueError(
        f"cell must have 3 lengths or 6 cell parameters (a,b,c,α,β,γ); got {len(vals)}"
    )


def _sanitize_data_name(name: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", name.strip())
    return cleaned or "structure"


def _quote_hm(hm: str) -> str:
    """Quote H-M symbol for CIF (spaces are common)."""
    text = hm.strip()
    if " " in text or any(c in text for c in "'\""):
        escaped = text.replace("'", "\\'")
        return f"'{escaped}'"
    return text


def _cif_from_sites(
    *,
    cell: tuple[float, float, float, float, float, float],
    spacegroup: SpaceGroupLike,
    sites: Sequence[Site],
    name: str,
    write_spacegroup: bool,
) -> str:
    a, b, c, alpha, beta, gamma = cell
    data_name = _sanitize_data_name(name)
    lines = [
        f"data_{data_name}",
        f"_cell_length_a    {a:.6g}",
        f"_cell_length_b    {b:.6g}",
        f"_cell_length_c    {c:.6g}",
        f"_cell_angle_alpha {alpha:.6g}",
        f"_cell_angle_beta  {beta:.6g}",
        f"_cell_angle_gamma {gamma:.6g}",
    ]
    if write_spacegroup:
        if isinstance(spacegroup, int):
            lines.append(f"_space_group_IT_number {int(spacegroup)}")
        else:
            sg = str(spacegroup).strip()
            if not sg:
                raise ValueError("spacegroup string must be non-empty")
            if sg.isdigit():
                lines.append(f"_space_group_IT_number {int(sg)}")
            else:
                lines.append(f"_symmetry_space_group_name_H-M {_quote_hm(sg)}")
    else:
        # Expanded P1
        lines.append("_space_group_IT_number 1")
        lines.extend(["", "loop_", "_symmetry_equiv_pos_as_xyz", "'x, y, z'"])

    lines.extend(
        [
            "",
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        ]
    )
    counts: dict[str, int] = {}
    for element, x, y, z in sites:
        el = element.strip() or "X"
        n = counts.get(el, 0) + 1
        counts[el] = n
        label = f"{el}{n}"
        lines.append(f"{label:6s} {el:2s} {x:.8f} {y:.8f} {z:.8f}")
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class Crystal:
    """Asymmetric-unit crystal description.

    Coordinates are **fractional**. Use :meth:`expand` for SymmetryKit
    expansion in Python, or pass to ``view.addModel`` (CIF → JS expand).
    """

    cell: tuple[float, float, float, float, float, float]
    spacegroup: SpaceGroupLike
    sites: tuple[Site, ...]
    name: str = "crystal"

    def __post_init__(self) -> None:
        object.__setattr__(self, "cell", _normalize_cell(self.cell))
        sites = tuple(
            (str(el), float(x), float(y), float(z)) for el, x, y, z in self.sites
        )
        if not sites:
            raise ValueError("Crystal requires at least one site")
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "name", str(self.name) if self.name else "crystal")

    @property
    def a(self) -> float:
        return self.cell[0]

    @property
    def b(self) -> float:
        return self.cell[1]

    @property
    def c(self) -> float:
        return self.cell[2]

    @property
    def alpha(self) -> float:
        return self.cell[3]

    @property
    def beta(self) -> float:
        return self.cell[4]

    @property
    def gamma(self) -> float:
        return self.cell[5]

    def setting(self) -> dict:
        """Resolved SymmetryKit space-group setting (Hall / H-M / ops encoding)."""
        return resolve_space_group_like(self.spacegroup)

    def expand(self) -> list[Site]:
        """Expand asymmetric unit to all symmetry-equivalent fractional sites."""
        return expand_asymmetric_unit(self.sites, self.spacegroup)

    def atoms(self, *, cartesian: bool = True) -> list[Atom]:
        """Return expanded atoms.

        Parameters
        ----------
        cartesian:
            If True (default), positions are Cartesian Å; otherwise fractional.
        """
        frac_sites = self.expand()
        if not cartesian:
            return list(frac_sites)
        vecs = cell_vectors(*self.cell)
        return [
            (el, *fractional_to_cartesian(vecs, (x, y, z)))
            for el, x, y, z in frac_sites
        ]

    def to_spec(self) -> dict:
        """JSON-serializable dict for ``viewer.addCrystal(spec)``."""
        return {
            "cell": list(self.cell),
            "spacegroup": self.spacegroup,
            "sites": [[el, x, y, z] for el, x, y, z in self.sites],
            "name": self.name,
        }

    def to_cif(self, *, expand: bool = False) -> str:
        """Emit CIF.

        Parameters
        ----------
        expand:
            If False (default), write the asymmetric unit + space-group tag
            (viewer expands). If True, write all sites as P1.
        """
        if expand:
            return _cif_from_sites(
                cell=self.cell,
                spacegroup=1,
                sites=self.expand(),
                name=self.name,
                write_spacegroup=False,
            )
        return _cif_from_sites(
            cell=self.cell,
            spacegroup=self.spacegroup,
            sites=self.sites,
            name=self.name,
            write_spacegroup=True,
        )

    def __str__(self) -> str:
        return self.to_cif()


def crystal(
    species: Sequence[str],
    coords: Sequence[CoordLike],
    *,
    spacegroup: SpaceGroupLike,
    cell: CellLike,
    name: str = "crystal",
) -> Crystal:
    """Build a :class:`Crystal` from parallel species / fractional-coord lists.

    Example::

        s = crystal(
            ["Si", "O", "O", "O"],
            [[0.3683, 0.1847, 0], [0.5, 0.2179, 0],
             [0.2939, 0.2939, 0], [0.3429, 0.1098, 0.1098]],
            spacegroup=221,
            cell=[11.8671, 11.8671, 11.8671, 90, 90, 90],
        )
        atoms = s.atoms()  # expanded Cartesian Å
    """
    if len(species) != len(coords):
        raise ValueError(
            f"species ({len(species)}) and coords ({len(coords)}) length mismatch"
        )
    sites: list[Site] = []
    for el, xyz in zip(species, coords):
        if len(xyz) != 3:
            raise ValueError(f"each coord must be length 3; got {len(xyz)}")
        sites.append((str(el), float(xyz[0]), float(xyz[1]), float(xyz[2])))
    return Crystal(
        cell=_normalize_cell(cell),
        spacegroup=spacegroup,
        sites=tuple(sites),
        name=name,
    )
