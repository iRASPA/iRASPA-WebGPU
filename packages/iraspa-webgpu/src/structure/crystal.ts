/**
 * Build a Structure from an asymmetric unit + space group (SymmetryKit),
 * without going through CIF text.
 */

import type { Vec3 } from "../math/vec3";
import {
  expandFractionalSites,
  resolveSpaceGroup,
  symOpsFromSetting,
} from "../symmetry/space-group";
import { elementFromLabel } from "./elements";
import {
  cellFromLengthsAngles,
  fractionalToCartesian,
  generateBonds,
  type Structure,
} from "./structure";

/** One asymmetric-unit site (fractional coordinates). */
export type CrystalSiteInput =
  | { element: string; frac: Vec3; label?: string }
  | [string, number, number, number];

/**
 * Native crystal description for {@link Viewer.addCrystal}.
 * `cell` is 3 lengths (angles 90°) or 6 parameters a,b,c,α,β,γ.
 * `spacegroup` is an IT number, H-M symbol, or Hall symbol.
 */
export type CrystalSpec = {
  cell: number[] | Float32Array;
  spacegroup: number | string;
  sites: CrystalSiteInput[];
  name?: string;
};

function normalizeCell(
  cell: number[] | Float32Array,
): [number, number, number, number, number, number] {
  const v = Array.from(cell).map(Number);
  if (v.length === 3) {
    return [v[0], v[1], v[2], 90, 90, 90];
  }
  if (v.length === 6) {
    return [v[0], v[1], v[2], v[3], v[4], v[5]];
  }
  throw new Error(
    `cell must have 3 lengths or 6 parameters (a,b,c,α,β,γ); got ${v.length}`,
  );
}

function normalizeSite(
  site: CrystalSiteInput,
): { element: string; label?: string; frac: Vec3 } {
  if (Array.isArray(site)) {
    const [el, x, y, z] = site;
    return {
      element: elementFromLabel(String(el)).symbol,
      label: String(el),
      frac: [Number(x), Number(y), Number(z)],
    };
  }
  return {
    element: elementFromLabel(site.element).symbol,
    label: site.label ?? site.element,
    frac: [site.frac[0], site.frac[1], site.frac[2]],
  };
}

function resolveSetting(spacegroup: number | string) {
  if (typeof spacegroup === "number") {
    return resolveSpaceGroup({ number: spacegroup });
  }
  const text = String(spacegroup).trim();
  if (!text) throw new Error("spacegroup must be non-empty");
  if (/^\d+$/.test(text)) {
    return resolveSpaceGroup({ number: parseInt(text, 10) });
  }
  return (
    resolveSpaceGroup({ hm: text }) ?? resolveSpaceGroup({ hall: text })
  );
}

/** Expand asymmetric unit → Structure (Cartesian Å + bonds + cell). */
export function buildCrystalStructure(spec: CrystalSpec): Structure {
  const [a, b, c, alpha, beta, gamma] = normalizeCell(spec.cell);
  const setting = resolveSetting(spec.spacegroup);
  if (!setting) {
    throw new Error(`Unknown space group: ${String(spec.spacegroup)}`);
  }
  const ops = symOpsFromSetting(setting);
  const asym = spec.sites.map(normalizeSite);
  if (asym.length === 0) {
    throw new Error("CrystalSpec.sites must be non-empty");
  }
  const expanded = expandFractionalSites(asym, ops);
  const cell = cellFromLengthsAngles(a, b, c, alpha, beta, gamma);
  const atoms = expanded.map((s) => ({
    element: s.element,
    label: s.label,
    position: fractionalToCartesian(cell, s.frac),
  }));
  const structure: Structure = { atoms, bonds: [], cell };
  structure.bonds = generateBonds(structure);
  return structure;
}
