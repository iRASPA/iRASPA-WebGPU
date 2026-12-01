"""Space-group expansion ported from iRASPA-QT / TypeScript SymmetryKit."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

Vec3 = tuple[float, float, float]
SymOp = Callable[[Vec3], Vec3]
SpaceGroupLike = Union[int, str]

_DATA_PATH = Path(__file__).resolve().parent / "space_group_data.json"

# SKSeitzIntegerMatrix::SeitzData — index = ord(ch) - ord('0')
_SEITZ_THIRDS: list[tuple[tuple[int, int, int], int]] = [
    ((1, 0, 0), 0),  # 0  x
    ((0, 1, 0), 0),  # 1  y
    ((0, 0, 1), 0),  # 2  z
    ((-1, 0, 0), 0),  # 3 -x
    ((0, -1, 0), 0),  # 4 -y
    ((0, 0, -1), 0),  # 5 -z
    ((1, -1, 0), 0),  # 6  x-y
    ((-1, 1, 0), 0),  # 7 -x+y
    ((1, 0, 0), 12),  # 8  x+1/2
    ((1, 0, 0), 8),  # 9  x+1/3
    ((1, 0, 0), 6),  # :  x+1/4
    ((1, 0, 0), 16),  # ;  x+2/3
    ((1, 0, 0), 18),  # <  x+3/4
    ((0, 1, 0), 12),  # =  y+1/2
    ((0, 1, 0), 8),  # >  y+1/3
    ((0, 1, 0), 6),  # ?  y+1/4
    ((0, 1, 0), 16),  # @  y+2/3
    ((0, 1, 0), 18),  # A  y+3/4
    ((0, 0, 1), 12),  # B  z+1/2
    ((0, 0, 1), 8),  # C  z+1/3
    ((0, 0, 1), 6),  # D  z+1/4
    ((0, 0, 1), 4),  # E  z+1/6
    ((0, 0, 1), 16),  # F  z+2/3
    ((0, 0, 1), 18),  # G  z+3/4
    ((0, 0, 1), 20),  # H  z+5/6
    ((-1, 0, 0), 12),  # I -x+1/2
    ((-1, 0, 0), 8),  # J -x+1/3
    ((-1, 0, 0), 6),  # K -x+1/4
    ((-1, 0, 0), 16),  # L -x+2/3
    ((-1, 0, 0), 18),  # M -x+3/4
    ((0, -1, 0), 12),  # N -y+1/2
    ((0, -1, 0), 8),  # O -y+1/3
    ((0, -1, 0), 6),  # P -y+1/4
    ((0, -1, 0), 16),  # Q -y+2/3
    ((0, -1, 0), 18),  # R -y+3/4
    ((0, 0, -1), 12),  # S -z+1/2
    ((0, 0, -1), 8),  # T -z+1/3
    ((0, 0, -1), 6),  # U -z+1/4
    ((0, 0, -1), 4),  # V -z+1/6
    ((0, 0, -1), 16),  # W -z+2/3
    ((0, 0, -1), 18),  # X -z+3/4
    ((0, 0, -1), 20),  # Y -z+5/6
    ((1, -1, 0), 8),  # Z  x-y+1/3
    ((1, -1, 0), 16),  # [  x-y+2/3
    ((-1, 1, 0), 8),  # \ -x+y+1/3
    ((-1, 1, 0), 16),  # ] -x+y+2/3
]


@lru_cache(maxsize=1)
def _load_db() -> tuple[list[bool], list[dict[str, Any]]]:
    raw = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    return list(raw["centrosymmetric"]), list(raw["settings"])


def _third_index(ch: str) -> int:
    idx = ord(ch) - ord("0")
    if idx < 0 or idx >= len(_SEITZ_THIRDS):
        raise ValueError(f"Invalid Seitz encoding char {ch!r}")
    return idx


def decode_seitz_triplet(x: str, y: str, z: str) -> dict[str, Any]:
    dx_r, dx_t = _SEITZ_THIRDS[_third_index(x)]
    dy_r, dy_t = _SEITZ_THIRDS[_third_index(y)]
    dz_r, dz_t = _SEITZ_THIRDS[_third_index(z)]
    return {
        "R": (
            dx_r[0],
            dx_r[1],
            dx_r[2],
            dy_r[0],
            dy_r[1],
            dy_r[2],
            dz_r[0],
            dz_r[1],
            dz_r[2],
        ),
        "t": (dx_t, dy_t, dz_t),
    }


def _rot_mul_vec(R: Sequence[int], v: Sequence[float]) -> Vec3:
    return (
        R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
        R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
        R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
    )


def _negate_rot(R: Sequence[int]) -> tuple[int, ...]:
    return tuple(-x for x in R)


def full_seitz_matrices(setting: Mapping[str, Any]) -> list[dict[str, Any]]:
    enc = setting.get("e") or ""
    if not enc or len(enc) % 3 != 0:
        return [decode_seitz_triplet("0", "1", "2")]
    m = len(enc) // 3
    centro_table, _ = _load_db()
    centro = bool(centro_table[int(setting["pg"])]) if int(setting["pg"]) < len(centro_table) else False
    base: list[dict[str, Any]] = []
    for i in range(m):
        base.append(decode_seitz_triplet(enc[3 * i], enc[3 * i + 1], enc[3 * i + 2]))
    if centro:
        ic = tuple(setting["ic"])
        for i in range(m):
            s = base[i]
            ric = _rot_mul_vec(s["R"], ic)
            base.append(
                {
                    "R": _negate_rot(s["R"]),
                    "t": (s["t"][0] + ric[0], s["t"][1] + ric[1], s["t"][2] + ric[2]),
                }
            )
    size = len(base)
    lattices = setting.get("L") or [[0, 0, 0]]
    out: list[dict[str, Any]] = []
    for k, L in enumerate(lattices):
        for i in range(size):
            s = base[i]
            if k == 0:
                out.append(s)
            else:
                out.append(
                    {
                        "R": s["R"],
                        "t": (s["t"][0] + L[0], s["t"][1] + L[1], s["t"][2] + L[2]),
                    }
                )
    return out


def wrap01(v: float) -> float:
    x = v % 1.0
    if x < 0:
        x += 1.0
    return x


def seitz_to_symop(m: Mapping[str, Any]) -> SymOp:
    R = m["R"]
    t = m["t"]

    def op(f: Vec3) -> Vec3:
        v = _rot_mul_vec(R, f)
        return (
            wrap01(v[0] + t[0] / 24.0),
            wrap01(v[1] + t[1] / 24.0),
            wrap01(v[2] + t[2] / 24.0),
        )

    return op


def sym_ops_from_setting(setting: Mapping[str, Any]) -> list[SymOp]:
    return [seitz_to_symop(m) for m in full_seitz_matrices(setting)]


def _norm_symbol(s: str) -> str:
    return " ".join(s.strip().lower().replace("_", " ").split())


def _compact_symbol(s: str) -> str:
    return _norm_symbol(s).replace(" ", "")


def find_setting_by_hall(hall: str) -> Optional[dict[str, Any]]:
    n = _norm_symbol(hall)
    c = _compact_symbol(hall)
    _, settings = _load_db()
    for s in settings:
        if int(s["n"]) <= 0:
            continue
        hn = _norm_symbol(s["h"])
        if hn == n or _compact_symbol(s["h"]) == c:
            return s
    return None


def find_setting_by_hm(hm: str) -> Optional[dict[str, Any]]:
    n = _norm_symbol(hm)
    c = _compact_symbol(hm)
    _, settings = _load_db()
    fallback: Optional[dict[str, Any]] = None
    for s in settings:
        if int(s["sg"]) <= 0:
            continue
        hn = _norm_symbol(s["hm"])
        if hn == n or _compact_symbol(s["hm"]) == c:
            if s.get("std"):
                return s
            if fallback is None:
                fallback = s
    return fallback


def find_setting_by_number(it_number: int) -> Optional[dict[str, Any]]:
    if it_number < 1 or it_number > 230:
        return None
    _, settings = _load_db()
    fallback: Optional[dict[str, Any]] = None
    for s in settings:
        if int(s["sg"]) != it_number:
            continue
        if s.get("std"):
            return s
        if fallback is None:
            fallback = s
    return fallback


def resolve_space_group(
    *,
    hall: Optional[str] = None,
    hm: Optional[str] = None,
    number: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """Resolve setting; preference Hall → H-M → IT number."""
    if hall:
        s = find_setting_by_hall(hall)
        if s:
            return s
    if hm:
        s = find_setting_by_hm(hm)
        if s:
            return s
    if number is not None:
        return find_setting_by_number(int(number))
    return None


def resolve_space_group_like(spacegroup: SpaceGroupLike) -> dict[str, Any]:
    if isinstance(spacegroup, int):
        s = find_setting_by_number(spacegroup)
    else:
        text = str(spacegroup).strip()
        if not text:
            raise ValueError("spacegroup string must be non-empty")
        if text.isdigit():
            s = find_setting_by_number(int(text))
        else:
            s = find_setting_by_hm(text)
            if s is None:
                s = find_setting_by_hall(text)
    if s is None:
        raise ValueError(f"Unknown space group: {spacegroup!r}")
    return s


def expand_fractional_sites(
    sites: Sequence[tuple[str, float, float, float]],
    ops: Sequence[SymOp],
) -> list[tuple[str, float, float, float]]:
    """Expand asymmetric fractional sites; dedupe to 1e-5."""
    seen: set[str] = set()
    out: list[tuple[str, float, float, float]] = []
    for element, x, y, z in sites:
        el = element.strip() or "X"
        for op in ops:
            fx, fy, fz = op((float(x), float(y), float(z)))
            key = f"{el}:{wrap01(fx):.5f},{wrap01(fy):.5f},{wrap01(fz):.5f}"
            if key in seen:
                continue
            seen.add(key)
            out.append((el, wrap01(fx), wrap01(fy), wrap01(fz)))
    return out


def expand_asymmetric_unit(
    sites: Sequence[tuple[str, float, float, float]],
    spacegroup: SpaceGroupLike,
) -> list[tuple[str, float, float, float]]:
    """Expand sites with SymmetryKit operators for ``spacegroup``."""
    setting = resolve_space_group_like(spacegroup)
    ops = sym_ops_from_setting(setting)
    return expand_fractional_sites(sites, ops)


def cell_vectors(
    a: float,
    b: float,
    c: float,
    alpha_deg: float,
    beta_deg: float,
    gamma_deg: float,
) -> tuple[Vec3, Vec3, Vec3]:
    """Lattice vectors (Å) from cell lengths/angles (same convention as TS)."""
    import math

    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sin_g = math.sin(gamma)
    v_a: Vec3 = (a, 0.0, 0.0)
    v_b: Vec3 = (b * cos_g, b * sin_g, 0.0)
    cx = c * cos_b
    cy = (c * (cos_a - cos_b * cos_g)) / sin_g
    cz = math.sqrt(max(0.0, c * c - cx * cx - cy * cy))
    v_c: Vec3 = (cx, cy, cz)
    return v_a, v_b, v_c


def fractional_to_cartesian(
    cell: tuple[Vec3, Vec3, Vec3],
    f: Vec3,
) -> Vec3:
    a, b, c = cell
    return (
        a[0] * f[0] + b[0] * f[1] + c[0] * f[2],
        a[1] * f[0] + b[1] * f[1] + c[1] * f[2],
        a[2] * f[0] + b[2] * f[1] + c[2] * f[2],
    )
