import type { Atom, Structure, UnitCell } from "../structure/structure";
import {
  fractionalToCartesian,
  generateBonds,
} from "../structure/structure";
import { elementFromAtomicNumber, elementFromLabel } from "../structure/elements";
import type { Vec3 } from "../math/vec3";

/**
 * VASP POSCAR / CONTCAR reader, following symmetrykit's SKPOSCARParser.
 * The header (everything up to and including the atom positions) is shared
 * with the CHGCAR reader.
 */

/**
 * A number of a POSCAR, the whole token: digits with an optional sign, point
 * and exponent, the exponent also with the 'D' that Fortran writes. (Read with
 * parseFloat, "0.5D-01" was 0.5 — the rest of the token was dropped, a factor
 * of ten — and "1.0abc" was 1.) "nan" and "inf" are no numbers.
 */
function parseNumber(token: string, context: string, kind: string): number {
  const text = token.replace(/[dD]/g, "e");
  let value = NaN;
  if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(text)) {
    value = Number(text);
  }
  if (!Number.isFinite(value)) {
    throw new Error(`${kind} parse error: '${token}' is not a number in ${context}`);
  }
  return value;
}

/**
 * Carriage returns as line ends: a file with "\r\n" or with "\r" alone has the
 * lines of one with "\n".
 */
function withUnixLineEnds(content: string): string {
  return content.replace(/\r\n?/g, "\n");
}

function splitTokens(line: string): string[] {
  return line.split(/\s+/).filter(Boolean);
}

/** '#' and '!' both start a comment (VASP input uses either). */
function stripInlineComment(line: string): string {
  const position = line.search(/[#!]/);
  return position >= 0 ? line.slice(0, position) : line;
}

function isIntegerToken(token: string): boolean {
  return /^[+-]?\d+$/.test(token);
}

/** Line cursor over the content of a POSCAR-like file. */
export class POSCARLineReader {
  readonly lines: string[];
  /** Index of the next line to be read. */
  position = 0;
  private readonly kind: string;

  constructor(content: string, kind = "POSCAR") {
    this.lines = withUnixLineEnds(content).split("\n");
    this.kind = kind;
  }

  /**
   * The next line with content, or "" at the end of the file; blank lines and
   * lines holding only a comment are skipped.
   */
  readLine(): string {
    while (this.position < this.lines.length) {
      const line = stripInlineComment(this.lines[this.position++]).trim();
      if (line) return line;
    }
    return "";
  }

  readRequiredLine(context: string): string {
    const line = this.readLine();
    if (!line) throw new Error(`${this.kind} parse error: ${context}`);
    return line;
  }
}

function parseSpeciesCounts(tokens: string[], context: string, kind: string): number[] {
  if (tokens.length === 0) throw new Error(`${kind} parse error: ${context}`);
  return tokens.map((token) => {
    if (!isIntegerToken(token)) {
      throw new Error(`${kind} parse error: expected species count in ${context}`);
    }
    const count = parseInt(token, 10);
    if (count < 0) {
      throw new Error(`${kind} parse error: negative species count ${count} in ${context}`);
    }
    return count;
  });
}

/**
 * The selective-dynamics flags of an atom line: 'T' lets the atom move along
 * that lattice vector, 'F' holds it (a Fortran logical, also written .TRUE.
 * and .FALSE.).
 */
function parseFixedFlags(tokens: string[], kind: string): [boolean, boolean, boolean] {
  const fixed: [boolean, boolean, boolean] = [false, false, false];
  for (let i = 0; i < 3; i++) {
    const flag = tokens[3 + i];
    const first = flag[0].toUpperCase();
    const letter = first === "." && flag.length > 1 ? flag[1].toUpperCase() : first;
    if (letter !== "T" && letter !== "F") {
      throw new Error(
        `${kind} parse error: expected a selective dynamics flag T or F, got '${flag}'`,
      );
    }
    fixed[i] = letter === "F";
  }
  return fixed;
}

function determinant(a: Vec3, b: Vec3, c: Vec3): number {
  return (
    a[0] * (b[1] * c[2] - b[2] * c[1]) -
    a[1] * (b[0] * c[2] - b[2] * c[0]) +
    a[2] * (b[0] * c[1] - b[1] * c[0])
  );
}

/**
 * Reads the POSCAR header from the reader: comment, scaling factor, lattice
 * vectors, species, coordinate mode and the atom positions. The reader is left
 * after the last atom line.
 */
export function readPOSCARHeader(
  reader: POSCARLineReader,
  kind = "POSCAR",
): { cell: UnitCell; atoms: Atom[] } {
  // the first line is the comment, which may be empty (skipping blank lines
  // for it would take the scaling factor for the comment)
  reader.position = Math.min(1, reader.lines.length);

  const scaleTokens = splitTokens(
    reader.readRequiredLine("missing universal scaling factor"),
  );
  const scaleFactor = parseNumber(scaleTokens[0], "the universal scaling factor", kind);

  const raw: Vec3[] = [];
  for (let vectorIndex = 0; vectorIndex < 3; vectorIndex++) {
    const tokens = splitTokens(
      reader.readRequiredLine(`missing lattice vector ${vectorIndex + 1}`),
    );
    if (tokens.length < 3) {
      throw new Error(`${kind} parse error: incomplete lattice vector ${vectorIndex + 1}`);
    }
    const context = `lattice vector ${vectorIndex + 1}`;
    raw.push([
      parseNumber(tokens[0], context, kind),
      parseNumber(tokens[1], context, kind),
      parseNumber(tokens[2], context, kind),
    ]);
  }

  // a zero scaling factor or a cell without volume gives infinite or NaN coordinates
  if (scaleFactor === 0) {
    throw new Error(`${kind} parse error: the universal scaling factor is zero`);
  }
  const rawVolume = Math.abs(determinant(raw[0], raw[1], raw[2]));
  if (!(rawVolume > 0)) {
    throw new Error(
      `${kind} parse error: the lattice vectors do not span a cell (zero volume)`,
    );
  }
  // a negative scaling factor is the volume of the cell: the lattice vectors are scaled to it
  const scale = scaleFactor < 0 ? Math.cbrt(-scaleFactor / rawVolume) : scaleFactor;
  const scaled = (v: Vec3): Vec3 => [scale * v[0], scale * v[1], scale * v[2]];
  const cell: UnitCell = { a: scaled(raw[0]), b: scaled(raw[1]), c: scaled(raw[2]) };

  // element symbols and species counts; without symbols (VASP 4) the counts alone
  const firstTokens = splitTokens(
    reader.readRequiredLine("missing element symbols or species counts"),
  );
  let elementLabels: string[] = [];
  let counts: number[];
  if (firstTokens.every(isIntegerToken)) {
    counts = parseSpeciesCounts(firstTokens, "species counts line", kind);
  } else {
    const countTokens = splitTokens(
      reader.readRequiredLine("missing species counts after element symbols"),
    );
    counts = parseSpeciesCounts(countTokens, "species counts line", kind);
    if (firstTokens.length !== counts.length) {
      throw new Error(
        `${kind} parse error: number of element symbols (${firstTokens.length}) does not match number of species counts (${counts.length})`,
      );
    }
    elementLabels = firstTokens;
  }

  let line = reader.readRequiredLine("missing coordinate mode or selective dynamics flag");
  let hasSelectiveDynamics = false;
  if (line.toLowerCase().startsWith("selective")) {
    hasSelectiveDynamics = true;
    line = reader.readRequiredLine("missing coordinate mode after selective dynamics flag");
  }
  // VASP reads the first character of the line alone: 'C', 'c', 'K' or 'k' is
  // Cartesian, 'D' or 'd' direct
  const mode = splitTokens(line)[0];
  const first = mode[0].toLowerCase();
  let cartesian: boolean;
  if (first === "d") {
    cartesian = false;
  } else if (first === "c" || first === "k") {
    cartesian = true;
  } else {
    throw new Error(
      `${kind} parse error: expected Direct or Cartesian coordinate mode, got '${mode}'`,
    );
  }

  const atoms: Atom[] = [];
  for (let speciesIndex = 0; speciesIndex < counts.length; speciesIndex++) {
    // a VASP species label carries its POTCAR variant ('Fe_pv', 'O_s',
    // 'Fe_pv/5ae3c0'): the element is the part before it. An unnamed species
    // takes its number in the file for an element.
    const el =
      speciesIndex < elementLabels.length
        ? elementFromLabel(elementLabels[speciesIndex].split(/[_/]/)[0]).symbol
        : elementFromAtomicNumber(speciesIndex + 1).symbol;
    for (let k = 0; k < counts[speciesIndex]; k++) {
      const tokens = splitTokens(
        reader.readRequiredLine("unexpected end of file while reading atom positions"),
      );
      if (tokens.length < (hasSelectiveDynamics ? 6 : 3)) {
        throw new Error(`${kind} parse error: incomplete atom coordinate line`);
      }
      const context = "an atom coordinate line";
      const coords: Vec3 = [
        parseNumber(tokens[0], context, kind),
        parseNumber(tokens[1], context, kind),
        parseNumber(tokens[2], context, kind),
      ];
      // Cartesian positions are scaled by the scaling factor like the lattice vectors
      const position = cartesian ? scaled(coords) : fractionalToCartesian(cell, coords);
      const atom: Atom = { element: el, position, label: `${el}${k + 1}` };
      if (hasSelectiveDynamics) atom.fixed = parseFixedFlags(tokens, kind);
      atoms.push(atom);
    }
  }

  return { cell, atoms };
}

/**
 * VASP POSCAR / CONTCAR (with or without the line of element symbols).
 * The scaling factor is applied to the lattice vectors and to Cartesian
 * positions; a negative one is the cell volume.
 */
export function parsePOSCAR(text: string): Structure {
  const { cell, atoms } = readPOSCARHeader(new POSCARLineReader(text));
  const structure: Structure = { atoms, bonds: [], cell };
  structure.bonds = generateBonds(structure);
  return structure;
}
