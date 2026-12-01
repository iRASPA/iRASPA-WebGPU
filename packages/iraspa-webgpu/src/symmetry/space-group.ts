/**
 * Space-group expansion ported from symmetrykit (raspa3 / iRASPA-QT):
 * SKSeitzIntegerMatrix, SKSpaceGroupSetting::fullSeitzMatrices and the
 * SKSpaceGroup symbol lookups.
 */

import {
  SPACE_GROUP_SETTINGS,
  type SpaceGroupSettingData,
} from "./space-group-data";
import type { Vec3 } from "../math/vec3";

/** One third of a Seitz encoding (SKOneThirdSeitzMatrix). */
type SeitzThird = {
  /** Rotation row coefficients for this output axis: x,y,z */
  r: [number, number, number];
  /** Translation numerator (denominator 24) */
  t: number;
};

/**
 * SKSeitzIntegerMatrix::SeitzData — index = charCode - '0'.
 * Characters: 0-9 : ; < = > ? @ A-Z [ \
 */
const SEITZ_THIRDS: SeitzThird[] = [
  { r: [1, 0, 0], t: 0 }, // 0  x
  { r: [0, 1, 0], t: 0 }, // 1  y
  { r: [0, 0, 1], t: 0 }, // 2  z
  { r: [-1, 0, 0], t: 0 }, // 3 -x
  { r: [0, -1, 0], t: 0 }, // 4 -y
  { r: [0, 0, -1], t: 0 }, // 5 -z
  { r: [1, -1, 0], t: 0 }, // 6  x-y
  { r: [-1, 1, 0], t: 0 }, // 7 -x+y
  { r: [1, 0, 0], t: 12 }, // 8  x+1/2
  { r: [1, 0, 0], t: 8 }, // 9  x+1/3
  { r: [1, 0, 0], t: 6 }, // :  x+1/4
  { r: [1, 0, 0], t: 16 }, // ;  x+2/3
  { r: [1, 0, 0], t: 18 }, // <  x+3/4
  { r: [0, 1, 0], t: 12 }, // =  y+1/2
  { r: [0, 1, 0], t: 8 }, // >  y+1/3
  { r: [0, 1, 0], t: 6 }, // ?  y+1/4
  { r: [0, 1, 0], t: 16 }, // @  y+2/3
  { r: [0, 1, 0], t: 18 }, // A  y+3/4
  { r: [0, 0, 1], t: 12 }, // B  z+1/2
  { r: [0, 0, 1], t: 8 }, // C  z+1/3
  { r: [0, 0, 1], t: 6 }, // D  z+1/4
  { r: [0, 0, 1], t: 4 }, // E  z+1/6
  { r: [0, 0, 1], t: 16 }, // F  z+2/3
  { r: [0, 0, 1], t: 18 }, // G  z+3/4
  { r: [0, 0, 1], t: 20 }, // H  z+5/6
  { r: [-1, 0, 0], t: 12 }, // I -x+1/2
  { r: [-1, 0, 0], t: 8 }, // J -x+1/3
  { r: [-1, 0, 0], t: 6 }, // K -x+1/4
  { r: [-1, 0, 0], t: 16 }, // L -x+2/3
  { r: [-1, 0, 0], t: 18 }, // M -x+3/4
  { r: [0, -1, 0], t: 12 }, // N -y+1/2
  { r: [0, -1, 0], t: 8 }, // O -y+1/3
  { r: [0, -1, 0], t: 6 }, // P -y+1/4
  { r: [0, -1, 0], t: 16 }, // Q -y+2/3
  { r: [0, -1, 0], t: 18 }, // R -y+3/4
  { r: [0, 0, -1], t: 12 }, // S -z+1/2
  { r: [0, 0, -1], t: 8 }, // T -z+1/3
  { r: [0, 0, -1], t: 6 }, // U -z+1/4
  { r: [0, 0, -1], t: 4 }, // V -z+1/6
  { r: [0, 0, -1], t: 16 }, // W -z+2/3
  { r: [0, 0, -1], t: 18 }, // X -z+3/4
  { r: [0, 0, -1], t: 20 }, // Y -z+5/6
  { r: [1, -1, 0], t: 8 }, // Z  x-y+1/3
  { r: [1, -1, 0], t: 16 }, // [  x-y+2/3
  { r: [-1, 1, 0], t: 8 }, // \ -x+y+1/3
  { r: [-1, 1, 0], t: 16 }, // ] -x+y+2/3
];

export type SeitzMatrix = {
  /** Row-major 3×3 rotation (integer) */
  R: [number, number, number, number, number, number, number, number, number];
  /** Translation numerators, denominator 24 */
  t: [number, number, number];
};

export type SymOpXYZ = (f: Vec3) => Vec3;

function thirdIndex(ch: string): number {
  const idx = ch.charCodeAt(0) - 48; // '0'
  if (idx < 0 || idx >= SEITZ_THIRDS.length) {
    throw new Error(`Invalid Seitz encoding char '${ch}'`);
  }
  return idx;
}

/** Decode 3 encoding chars → Seitz matrix (SKSeitzIntegerMatrix(x,y,z)). */
export function decodeSeitzTriplet(x: string, y: string, z: string): SeitzMatrix {
  const Dx = SEITZ_THIRDS[thirdIndex(x)];
  const Dy = SEITZ_THIRDS[thirdIndex(y)];
  const Dz = SEITZ_THIRDS[thirdIndex(z)];
  // SKRotationMatrix(r1,r2,r3) stores columns; first row = (Dx.r*, …) from axis thirds
  return {
    R: [
      Dx.r[0],
      Dx.r[1],
      Dx.r[2],
      Dy.r[0],
      Dy.r[1],
      Dy.r[2],
      Dz.r[0],
      Dz.r[1],
      Dz.r[2],
    ],
    t: [Dx.t, Dy.t, Dz.t],
  };
}

function rotMulVec(
  R: SeitzMatrix["R"],
  v: [number, number, number],
): [number, number, number] {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}

/**
 * SKSpaceGroupSetting::fullSeitzMatrices — the operations of a setting.
 * The encoding of the database holds all of them (inversion and centring
 * translations included), as SKSeitzIntegerMatrix::SeitzMatrices decodes it.
 * (This used to rebuild the centrosymmetric half from the inversion centre as
 * t + R·c, which is not the translation 2c of an inversion at c: 23
 * origin-choice-1 settings, P n n n :1 and F d -3 m :1 among them, came out
 * with wrong operations.)
 */
export function fullSeitzMatrices(setting: SpaceGroupSettingData): SeitzMatrix[] {
  const enc = setting.e;
  if (!enc || enc.length % 3 !== 0) {
    return [decodeSeitzTriplet("0", "1", "2")];
  }
  const m = enc.length / 3;
  const out: SeitzMatrix[] = [];
  for (let i = 0; i < m; i++) {
    out.push(decodeSeitzTriplet(enc[3 * i], enc[3 * i + 1], enc[3 * i + 2]));
  }
  return out;
}

function wrap01(v: number): number {
  let x = v % 1;
  if (x < 0) x += 1;
  return x;
}

export function seitzToSymOp(m: SeitzMatrix): SymOpXYZ {
  return (f: Vec3): Vec3 => {
    const v = rotMulVec(m.R, f);
    return [
      wrap01(v[0] + m.t[0] / 24),
      wrap01(v[1] + m.t[1] / 24),
      wrap01(v[2] + m.t[2] / 24),
    ];
  };
}

export function symOpsFromSetting(setting: SpaceGroupSettingData): SymOpXYZ[] {
  return fullSeitzMatrices(setting).map(seitzToSymOp);
}

/** A symmetry operation with a real translation (SKSeitzMatrix), as a CIF lists it. */
export type CifSymmetryOperation = {
  /** Row-major 3×3 rotation (integer) */
  R: SeitzMatrix["R"];
  /** Translation in fractions of the cell */
  t: [number, number, number];
};

/**
 * A number in a CIF symmetry operation: an integer, a fraction "1/2", or a
 * decimal "0.5" or ".5". Returns the value and the position after it.
 */
function parseCifRational(
  expression: string,
  start: number,
): [number, number] | null {
  let position = start;
  const isDigit = (i: number) =>
    i < expression.length && expression[i] >= "0" && expression[i] <= "9";
  while (isDigit(position)) position++;
  if (position < expression.length && expression[position] === ".") {
    position++;
    const fractionStart = position;
    while (isDigit(position)) position++;
    if (position === start + 1 && position === fractionStart) {
      return null; // a lone '.'
    }
    const value = Number(expression.slice(start, position));
    return Number.isFinite(value) ? [value, position] : null;
  }
  if (position === start) return null;

  const numerator = Number(expression.slice(start, position));
  if (!Number.isSafeInteger(numerator)) return null;
  if (position < expression.length && expression[position] === "/") {
    position++;
    const denominatorStart = position;
    while (isDigit(position)) position++;
    if (position === denominatorStart) return null;
    const denominator = Number(expression.slice(denominatorStart, position));
    if (!Number.isSafeInteger(denominator) || denominator === 0) return null;
    return [numerator / denominator, position];
  }
  return [numerator, position];
}

/** One coordinate of an operation, as "-x+y+1/3": [x, y, z coefficients, translation]. */
function parseCifCoordinateExpression(
  text: string,
): [number, number, number, number] | null {
  const expression = text.replace(/\s+/g, "");
  if (!expression) return null;

  const result: [number, number, number, number] = [0, 0, 0, 0];
  let position = 0;
  while (position < expression.length) {
    let sign = 1;
    if (expression[position] === "+") {
      position++;
    } else if (expression[position] === "-") {
      sign = -1;
      position++;
    } else if (position > 0) {
      // terms are joined by a sign: "xx" is not 2x and "x1/2" is not x+1/2
      return null;
    }
    if (position >= expression.length) return null;

    const character = expression[position];
    if ((character >= "0" && character <= "9") || character === ".") {
      const value = parseCifRational(expression, position);
      if (!value) return null;
      result[3] += sign * value[0];
      position = value[1];
      continue;
    }

    const variable = character.toLowerCase();
    if (variable !== "x" && variable !== "y" && variable !== "z") return null;
    position++;
    result[variable === "x" ? 0 : variable === "y" ? 1 : 2] += sign;
  }
  return result;
}

/**
 * SKSpaceGroup::parseCifSymmetryOperation — an operation as "x,y,z" or
 * "-y+1/2, x-y, z+0.3333" (quotes and blanks allowed). Returns null for
 * anything that is not three well-formed coordinates or whose rotation does
 * not map the lattice onto itself (determinant other than ±1).
 */
export function parseCifSymmetryOperation(
  text: string,
): CifSymmetryOperation | null {
  let expression = text.replace(/\s+/g, "");
  if (
    expression.length >= 2 &&
    ((expression.startsWith("'") && expression.endsWith("'")) ||
      (expression.startsWith('"') && expression.endsWith('"')))
  ) {
    expression = expression.slice(1, -1);
  }
  // the last field also when it is empty: "x,y,z," has four fields
  const coordinates = expression.split(",");
  if (coordinates.length !== 3) return null;

  const rows: [number, number, number, number][] = [];
  for (const coordinate of coordinates) {
    const row = parseCifCoordinateExpression(coordinate);
    if (!row) return null;
    rows.push(row);
  }
  const R: SeitzMatrix["R"] = [
    rows[0][0], rows[0][1], rows[0][2],
    rows[1][0], rows[1][1], rows[1][2],
    rows[2][0], rows[2][1], rows[2][2],
  ];
  const determinant =
    R[0] * (R[4] * R[8] - R[5] * R[7]) -
    R[1] * (R[3] * R[8] - R[5] * R[6]) +
    R[2] * (R[3] * R[7] - R[4] * R[6]);
  // a symmetry operation maps the lattice onto itself: "x,x,x" and "2x,y,z" are none
  if (Math.abs(determinant) !== 1) return null;
  return { R, t: [rows[0][3], rows[1][3], rows[2][3]] };
}

/** The operation as a function on fractional coordinates, wrapped into [0,1). */
export function cifOperationToSymOp(operation: CifSymmetryOperation): SymOpXYZ {
  return (f: Vec3): Vec3 => {
    const v = rotMulVec(operation.R, f);
    return [
      wrap01(v[0] + operation.t[0]),
      wrap01(v[1] + operation.t[1]),
      wrap01(v[2] + operation.t[2]),
    ];
  };
}

/** Lower case, trimmed, surrounding quotes removed, runs of blanks and underscores as one space. */
function normSymbol(s: string): string {
  let t = s.trim();
  if (
    t.length >= 2 &&
    ((t.startsWith("'") && t.endsWith("'")) ||
      (t.startsWith('"') && t.endsWith('"')))
  ) {
    t = t.slice(1, -1);
  }
  return t
    .toLowerCase()
    .replace(/[_\s]+/g, " ")
    .trim();
}

/**
 * Splits a trailing ":qualifier" off a normalized symbol, as in
 * "F d -3 m :2", "R -3 m :R" or "C 2 2 -1ac :ba-c".
 */
function splitQualifier(symbol: string): [string, string] {
  const colon = symbol.lastIndexOf(":");
  if (colon < 0) return [symbol, ""];
  return [symbol.slice(0, colon).trim(), symbol.slice(colon + 1).trim()];
}

/**
 * Whether `qualifier` (lower case, as "ba-c", "2" or "r") names this setting:
 * its axis qualifier, or its origin choice ("1" or "2") or axes.
 */
function settingHasQualifier(
  setting: SpaceGroupSettingData,
  qualifier: string,
): boolean {
  if (setting.q.toLowerCase() === qualifier) return true;
  if (!setting.x) return false;
  return setting.x.toLowerCase() === qualifier;
}

/**
 * SKSpaceGroup::HallNumber — match a Hall symbol.
 *
 * Every symbol is compared as written before any is compared with its spaces
 * removed: the stripped forms collide (" P 3 2" of P 3 1 2 and " P 32" of
 * P 3_2 both become "p32"), so a stripped match of an earlier setting must not
 * pre-empt an exact match of a later one. Three pairs of origin-choice-1
 * settings of group 68 share a Hall symbol; the bare symbol gives the first of
 * a pair and a qualifier after a colon ("C 2 2 -1ac :ba-c") selects the other.
 */
export function findSettingByHall(hall: string): SpaceGroupSettingData | null {
  const [search, qualifier] = splitQualifier(normSymbol(hall));
  const strippedSearch = search.replace(/ /g, "");
  for (const stripped of [false, true]) {
    for (const s of SPACE_GROUP_SETTINGS) {
      // entry 0 is the placeholder "unknown", which has no operations
      if (s.n <= 0) continue;
      if (qualifier && !settingHasQualifier(s, qualifier)) continue;
      let stored = normSymbol(s.h);
      if (stripped) stored = stored.replace(/ /g, "");
      if (stored === (stripped ? strippedSearch : search)) return s;
    }
  }
  return null;
}

/**
 * SKSpaceGroup::HallNumberFromHMString — match a Hermann-Mauguin symbol.
 *
 * The symbol may carry a setting qualifier after a colon ("F d -3 m :2",
 * "R -3 m :R"); several settings share a bare symbol (the two origin choices,
 * the hexagonal and rhombohedral axes, the axis permutations), so the
 * qualifier selects among them and, without one, the standard setting is
 * preferred. Two passes as in findSettingByHall: the symbols as written first,
 * and only when none matches with the spaces removed ("P 3 1 2" and "P 31 1 2"
 * both become "p312"). An H-prefixed symbol ("H -3 m") is the hexagonal-axes
 * setting of the R group.
 */
export function findSettingByHM(hm: string): SpaceGroupSettingData | null {
  const [search, qualifier] = splitQualifier(normSymbol(hm));
  const strippedSearch = search.replace(/ /g, "");
  for (const stripped of [false, true]) {
    let firstMatch: SpaceGroupSettingData | null = null;
    for (const s of SPACE_GROUP_SETTINGS) {
      if (s.n <= 0) continue;
      let stored = normSymbol(s.hm);
      if (stripped) stored = stored.replace(/ /g, "");
      const wanted = stripped ? strippedSearch : search;
      let matches = stored === wanted;
      if (!matches && s.q === "H") {
        matches = "h" + stored.slice(1) === wanted;
      }
      if (!matches) continue;

      if (qualifier) {
        if (settingHasQualifier(s, qualifier)) return s;
        continue;
      }
      if (s.std) return s;
      if (!firstMatch) firstMatch = s;
    }
    if (firstMatch) return firstMatch;
  }
  return null;
}

/**
 * SKSpaceGroup::HallNumberFromSpaceGroupNumber — the first Hall number listed
 * for the group, which is its standard setting.
 */
export function findSettingByNumber(
  itNumber: number,
): SpaceGroupSettingData | null {
  if (!Number.isInteger(itNumber) || itNumber < 1 || itNumber > 230) return null;
  let fallback: SpaceGroupSettingData | null = null;
  for (const s of SPACE_GROUP_SETTINGS) {
    if (s.sg !== itNumber) continue;
    if (s.std) return s;
    if (!fallback) fallback = s;
  }
  return fallback;
}

/**
 * Resolve a space-group setting from CIF-style identifiers.
 * Preference: Hall → H-M → International Tables number.
 */
export function resolveSpaceGroup(options: {
  hall?: string | null;
  hm?: string | null;
  number?: number | null;
}): SpaceGroupSettingData | null {
  if (options.hall) {
    const s = findSettingByHall(options.hall);
    if (s) return s;
  }
  if (options.hm) {
    const s = findSettingByHM(options.hm);
    if (s) return s;
  }
  if (options.number != null && Number.isFinite(options.number)) {
    return findSettingByNumber(options.number);
  }
  return null;
}

/** Expand asymmetric fractional sites with space-group symmetry (deduped). */
export function expandFractionalSites(
  sites: { element: string; label?: string; frac: Vec3 }[],
  ops: SymOpXYZ[],
): { element: string; label?: string; frac: Vec3 }[] {
  const seen = new Set<string>();
  const out: { element: string; label?: string; frac: Vec3 }[] = [];
  const keyOf = (el: string, f: Vec3) =>
    `${el}:${wrap01(f[0]).toFixed(5)},${wrap01(f[1]).toFixed(5)},${wrap01(f[2]).toFixed(5)}`;
  for (const site of sites) {
    for (const op of ops) {
      const f = op(site.frac);
      const key = keyOf(site.element, f);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({ element: site.element, label: site.label, frac: f });
    }
  }
  return out;
}
