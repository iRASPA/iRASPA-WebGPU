import type { Structure, UnitCell } from "../structure/structure";
import {
  cellFromLengthsAngles,
  fractionalToCartesian,
  generateBonds,
} from "../structure/structure";
import { elementFromLabel } from "../structure/elements";
import type { Vec3 } from "../math/vec3";
import {
  cifOperationToSymOp,
  parseCifSymmetryOperation,
  resolveSpaceGroup,
  symOpsFromSetting,
  type SymOpXYZ,
} from "../symmetry/space-group";

type SymOp = SymOpXYZ;

/** Normalize mmCIF dotted tags to classic underscore form for matching. */
function normTag(tag: string): string {
  return tag.toLowerCase().replace(/\./g, "_");
}

function parseFloatToken(s: string): number {
  return parseFloat(s.replace(/[()]/g, ""));
}

/**
 * One listed symmetry operation, or null when it is malformed (it is then
 * left out, as SKSpaceGroup::parseCifSymmetryOperation refuses it). The
 * coordinates are parsed, not evaluated as code.
 */
function parseSymOp(expr: string): SymOp | null {
  const operation = parseCifSymmetryOperation(expr);
  return operation ? cifOperationToSymOp(operation) : null;
}

function wrap01(v: number): number {
  let x = v % 1;
  if (x < 0) x += 1;
  return x;
}

function fracKey(f: Vec3, decimals = 5): string {
  const s = (v: number) => wrap01(v).toFixed(decimals);
  return `${s(f[0])},${s(f[1])},${s(f[2])}`;
}

function unquoteCIF(s: string): string {
  const t = s.trim();
  if (
    (t.startsWith("'") && t.endsWith("'")) ||
    (t.startsWith('"') && t.endsWith('"'))
  ) {
    return t.slice(1, -1).trim();
  }
  return t;
}

type AtomRow = {
  label: string;
  element: string;
  frac?: Vec3;
  cart?: Vec3;
};

/**
 * CIF and mmCIF (subset): cell, symmetry ops or space-group expansion
 * (iRASPA-QT symmetrykit Hall / H-M / IT number), atom_site frac/Cartn.
 */
export function parseCIF(text: string): Structure {
  // carriage returns as line ends: CR LF and CR alone
  const lines = text.replace(/\r\n?/g, "\n").split("\n");

  let a = 10,
    b = 10,
    c = 10,
    alpha = 90,
    beta = 90,
    gamma = 90;
  const symOps: SymOp[] = [];
  const atomRows: AtomRow[] = [];
  let hallName: string | null = null;
  let hmName: string | null = null;
  let itNumber: number | null = null;

  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    const lower = normTag(line);

    if (lower.startsWith("_cell_length_a")) {
      a = parseFloatToken(line.split(/\s+/).pop() ?? "10");
    } else if (lower.startsWith("_cell_length_b")) {
      b = parseFloatToken(line.split(/\s+/).pop() ?? "10");
    } else if (lower.startsWith("_cell_length_c")) {
      c = parseFloatToken(line.split(/\s+/).pop() ?? "10");
    } else if (lower.startsWith("_cell_angle_alpha")) {
      alpha = parseFloatToken(line.split(/\s+/).pop() ?? "90");
    } else if (lower.startsWith("_cell_angle_beta")) {
      beta = parseFloatToken(line.split(/\s+/).pop() ?? "90");
    } else if (lower.startsWith("_cell_angle_gamma")) {
      gamma = parseFloatToken(line.split(/\s+/).pop() ?? "90");
    } else if (
      lower.startsWith("_symmetry_space_group_name_hall") ||
      lower.startsWith("_space_group_name_hall")
    ) {
      hallName = unquoteCIF(line.replace(/^[^\s]+\s+/, ""));
    } else if (
      lower.startsWith("_symmetry_space_group_name_h-m") ||
      lower.startsWith("_symmetry_space_group_name_h_m") ||
      lower.startsWith("_space_group_name_h-m_alt") ||
      lower.startsWith("_space_group_name_h_m_alt") ||
      lower.startsWith("_space_group_name_h-m_full")
    ) {
      hmName = unquoteCIF(line.replace(/^[^\s]+\s+/, ""));
    } else if (
      lower.startsWith("_symmetry_int_tables_number") ||
      lower.startsWith("_space_group_it_number")
    ) {
      itNumber = parseInt(line.split(/\s+/).pop() ?? "", 10);
      if (!Number.isFinite(itNumber)) itNumber = null;
    } else if (
      lower.startsWith("loop_") &&
      (peekHas(lines, i + 1, "_symmetry_equiv_pos_as_xyz") ||
        peekHas(lines, i + 1, "_space_group_symop_operation_xyz") ||
        peekHas(lines, i + 1, "_symmetry_equiv_pos_as_xyz".replace(/_/g, ".")))
    ) {
      i += 1;
      while (i < lines.length && lines[i].trim().startsWith("_")) i++;
      while (i < lines.length) {
        const t = lines[i].trim();
        if (
          !t ||
          t.startsWith("_") ||
          t.toLowerCase().startsWith("loop_") ||
          t.startsWith("data_")
        ) {
          break;
        }
        // the loop may carry an id before the operation: 1 x,y,z or 1 'x, y, z'
        const xyz = t.includes(",") ? t.replace(/^\d+\s+/, "") : t;
        const op = parseSymOp(xyz);
        if (op) symOps.push(op);
        i++;
      }
      continue;
    } else if (
      lower.startsWith("loop_") &&
      (peekHas(lines, i + 1, "_atom_site_") ||
        peekHas(lines, i + 1, "_atom_site."))
    ) {
      i += 1;
      const tags: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("_")) {
        tags.push(normTag(lines[i].trim()));
        i++;
      }
      const idxLabel = tags.findIndex((t) => t === "_atom_site_label");
      const idxType = tags.findIndex(
        (t) => t === "_atom_site_type_symbol" || t === "_atom_site_symbol",
      );
      const idxX = tags.findIndex((t) => t === "_atom_site_fract_x");
      const idxY = tags.findIndex((t) => t === "_atom_site_fract_y");
      const idxZ = tags.findIndex((t) => t === "_atom_site_fract_z");
      const idxCX = tags.findIndex((t) => t === "_atom_site_cartn_x");
      const idxCY = tags.findIndex((t) => t === "_atom_site_cartn_y");
      const idxCZ = tags.findIndex((t) => t === "_atom_site_cartn_z");
      const hasFrac = idxX >= 0 && idxY >= 0 && idxZ >= 0;
      const hasCart = idxCX >= 0 && idxCY >= 0 && idxCZ >= 0;
      if (!hasFrac && !hasCart) {
        continue;
      }
      while (i < lines.length) {
        const t = lines[i].trim();
        if (
          !t ||
          t.startsWith("_") ||
          t.toLowerCase().startsWith("loop_") ||
          t.startsWith("data_")
        ) {
          break;
        }
        const parts = splitCIFTokens(t);
        if (parts.length < tags.length) {
          i++;
          continue;
        }
        const label = idxLabel >= 0 ? parts[idxLabel] : `A${atomRows.length}`;
        const typeSym =
          idxType >= 0 ? parts[idxType] : elementFromLabel(label).symbol;
        const row: AtomRow = {
          label,
          element: elementFromLabel(typeSym).symbol,
        };
        if (hasFrac) {
          row.frac = [
            parseFloatToken(parts[idxX]),
            parseFloatToken(parts[idxY]),
            parseFloatToken(parts[idxZ]),
          ];
        }
        if (hasCart) {
          row.cart = [
            parseFloatToken(parts[idxCX]),
            parseFloatToken(parts[idxCY]),
            parseFloatToken(parts[idxCZ]),
          ];
        }
        atomRows.push(row);
        i++;
      }
      continue;
    }
    i++;
  }

  // Prefer explicit CIF operators; otherwise expand via symmetrykit database.
  let ops = symOps;
  if (ops.length === 0) {
    const setting = resolveSpaceGroup({
      hall: hallName,
      hm: hmName,
      number: itNumber,
    });
    if (setting) {
      ops = symOpsFromSetting(setting);
    } else {
      ops = [(f) => f];
    }
  }

  const cell: UnitCell = cellFromLengthsAngles(a, b, c, alpha, beta, gamma);
  const seen = new Set<string>();
  const atoms = [];

  for (const site of atomRows) {
    if (site.cart && !site.frac) {
      const key = `${site.element}:${site.cart.map((v) => v.toFixed(4)).join(",")}`;
      if (seen.has(key)) continue;
      seen.add(key);
      atoms.push({
        element: site.element,
        position: site.cart,
        label: site.label,
      });
      continue;
    }
    if (!site.frac) continue;
    for (const op of ops) {
      const f = op(site.frac).map(wrap01) as Vec3;
      const key = `${site.element}:${fracKey(f)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      atoms.push({
        element: site.element,
        position: fractionalToCartesian(cell, f),
        label: site.label,
      });
    }
  }

  const structure: Structure = { atoms, bonds: [], cell };
  structure.bonds = generateBonds(structure);
  return structure;
}

/** Alias for notebooks / APIs that say mmcif. */
export function parseMMCIF(text: string): Structure {
  return parseCIF(text);
}

function peekHas(lines: string[], start: number, prefix: string): boolean {
  const p = prefix.toLowerCase();
  for (let j = start; j < Math.min(lines.length, start + 40); j++) {
    const t = lines[j].trim().toLowerCase();
    if (!t) continue;
    if (t.startsWith("loop_")) return false;
    if (normTag(t).startsWith(normTag(p)) || t.startsWith(p)) return true;
    if (!t.startsWith("_")) return false;
  }
  return false;
}

function splitCIFTokens(line: string): string[] {
  const tokens: string[] = [];
  let i = 0;
  while (i < line.length) {
    while (i < line.length && /\s/.test(line[i])) i++;
    if (i >= line.length) break;
    if (line[i] === "'" || line[i] === '"') {
      const q = line[i++];
      let s = "";
      while (i < line.length && line[i] !== q) s += line[i++];
      i++;
      tokens.push(s);
    } else {
      let s = "";
      while (i < line.length && !/\s/.test(line[i])) s += line[i++];
      tokens.push(s);
    }
  }
  return tokens;
}
