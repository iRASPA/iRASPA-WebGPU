#!/usr/bin/env python3
"""Generate space-group-data.ts from raspa3 src/symmetrykit/skspacegroupdatabase.cpp.

The source is the reference implementation's database (the sibling checkout ../raspa3 by default, or the
path given as the first argument). Its 'encoding' field holds every operation of a setting (inversion and
centring translations included), so the TypeScript side only decodes it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RASPA3_DB = ROOT.parent / "raspa3/src/symmetrykit/skspacegroupdatabase.cpp"
OUT = ROOT / "packages/iraspa-webgpu/src/symmetry/space-group-data.ts"


def split_cpp_strings_and_rest(body: str) -> list[str] | None:
    """Parse leading fields of SKSpaceGroupSetting{...} body."""
    # Manual tokenizer for: n, n, n, ext, "qual", "HM", "Hall", bool, {a,b,c}, ...
    s = body.strip()
    fields: list[str] = []
    i = 0

    def skip_ws() -> None:
        nonlocal i
        while i < len(s) and s[i] in " \t\n\r":
            i += 1

    def read_until_comma_top() -> str:
        nonlocal i
        start = i
        depth = 0
        while i < len(s):
            c = s[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "," and depth == 0:
                break
            i += 1
        return s[start:i].strip()

    def read_string() -> str:
        nonlocal i
        skip_ws()
        if i >= len(s) or s[i] != '"':
            raise ValueError(f"expected string at {i}: {s[i:i+20]!r}")
        i += 1
        out = []
        while i < len(s):
            c = s[i]
            if c == "\\" and i + 1 < len(s):
                out.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                i += 1
                return "".join(out)
            out.append(c)
            i += 1
        raise ValueError("unterminated string")

    try:
        # hallNumber, sgNumber, order, ext
        for _ in range(4):
            skip_ws()
            fields.append(read_until_comma_top())
            skip_ws()
            if i < len(s) and s[i] == ",":
                i += 1
        # qualifier, HM, Hall
        for _ in range(3):
            fields.append(read_string())
            skip_ws()
            if i < len(s) and s[i] == ",":
                i += 1
        # inversionAtOrigin
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # inversionCenter {x,y,z}
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # Symmorphicity::...
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # standard bool
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # Centring::...
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # lattice translations {{...},...}
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # pointGroupNumber
        skip_ws()
        fields.append(read_until_comma_top())
        skip_ws()
        if i < len(s) and s[i] == ",":
            i += 1
        # schoenflies, generators, encoding
        for _ in range(3):
            fields.append(read_string())
            skip_ws()
            if i < len(s) and s[i] == ",":
                i += 1
        return fields
    except ValueError as e:
        print("parse error:", e, file=sys.stderr)
        return None


def parse_ext(raw: str) -> str:
    """The 'ext' char of a setting: the number 1 or 2 (origin choice), 'H' or 'R' (axes), or 0 for none."""
    raw = raw.strip()
    if raw.startswith("'"):
        return raw.strip("'")
    return "" if int(raw) == 0 else str(int(raw))


def parse_lattices(raw: str) -> list[list[int]]:
    return [[int(x) for x in trip.split(",")] for trip in re.findall(r"\{([^{}]+)\}", raw)]


def main() -> None:
    src = RASPA3_DB
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    if not src.is_file():
        raise SystemExit(f"missing raspa3 space-group database: {src}")

    text = src.read_text()
    bodies: list[str] = []
    i = 0
    while True:
        j = text.find("SKSpaceGroupSetting{", i)
        if j < 0:
            break
        start = text.find("{", j + len("SKSpaceGroupSetting"))
        depth = 0
        p = start
        while p < len(text):
            if text[p] == "{":
                depth += 1
            elif text[p] == "}":
                depth -= 1
                if depth == 0:
                    bodies.append(text[start + 1 : p])
                    i = p + 1
                    break
            p += 1
        else:
            break

    settings = []
    fails = 0
    for body in bodies:
        fields = split_cpp_strings_and_rest(body)
        if not fields or len(fields) < 16:
            fails += 1
            continue
        (
            hall,
            sg,
            order,
            ext,
            qual,
            hm,
            hallstr,
            inv,
            invc,
            _sym,
            standard,
            _cent,
            latts,
            pg,
            _sch,
            _gens,
            enc,
        ) = fields[:17]
        invc_nums = [int(x) for x in invc.strip("{}").split(",")]
        settings.append(
            {
                "n": int(hall),
                "sg": int(sg),
                "o": int(order),
                "x": parse_ext(ext),
                "q": qual,
                "hm": hm,
                "h": hallstr,
                "inv": inv == "true",
                "ic": invc_nums,
                "std": standard == "true",
                "pg": int(pg),
                "e": enc,
                "L": parse_lattices(latts),
            }
        )

    print(f"settings={len(settings)} fails={fails}")
    if fails or len(settings) != 531:
        raise SystemExit("expected 531 settings and no parse failures")
    for index, setting in enumerate(settings):
        if setting["n"] != index:
            raise SystemExit(f"setting {index} carries Hall number {setting['n']}")
        if index > 0 and len(setting["e"]) != 3 * setting["o"]:
            raise SystemExit(f"Hall number {index}: encoding does not hold {setting['o']} operations")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "// Auto-generated from raspa3 src/symmetrykit/skspacegroupdatabase.cpp",
        "// Regenerate: python3 scripts/gen-spacegroup-data.py [path-to-skspacegroupdatabase.cpp]",
        "export type SpaceGroupSettingData = {",
        "  n: number; // Hall number",
        "  sg: number; // International Tables number 1–230",
        "  o: number; // order",
        '  x: string; // ext: origin choice "1" or "2", axes "H" or "R", or "" for none',
        '  q: string; // setting qualifier, e.g. "abc", "-cba", "b1", "H"',
        "  hm: string;",
        "  h: string; // Hall symbol",
        "  inv: boolean;",
        "  ic: [number, number, number];",
        "  std: boolean;",
        "  pg: number;",
        "  e: string; // encoded Seitz, 3 chars / matrix: all operations of the setting",
        "  L: number[][]; // lattice translations (denominator 24)",
        "};",
        "",
        "export const SPACE_GROUP_SETTINGS: SpaceGroupSettingData[] = "
        + json.dumps(settings, separators=(",", ":"))
        + ";",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
