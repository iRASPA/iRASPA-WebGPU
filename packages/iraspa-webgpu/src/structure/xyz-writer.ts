import type { Atom, Structure } from "../structure/structure";

/** Serialize atoms to XYZ text (Å). */
export function structureToXYZ(structure: Structure, comment = "iRASPA-WebGPU"): string {
  const lines = [
    String(structure.atoms.length),
    comment.replace(/\n/g, " "),
  ];
  for (const a of structure.atoms) {
    const [x, y, z] = a.position;
    lines.push(
      `${a.element.padEnd(2)} ${fmt(x)} ${fmt(y)} ${fmt(z)}`,
    );
  }
  return lines.join("\n") + "\n";
}

/** Flatten multiple structures into one XYZ block (collage export). */
export function structuresToXYZ(structures: Structure[], comment = "iRASPA-WebGPU"): string {
  const atoms: Atom[] = structures.flatMap((s) => s.atoms);
  return structureToXYZ({ atoms, bonds: [] }, comment);
}

/** Concatenated multi-frame XYZ (MD trajectory). */
export function structuresToXYZTrajectory(
  frames: Structure[],
  commentPrefix = "iRASPA-WebGPU",
): string {
  return frames
    .map((f, i) => structureToXYZ(f, `${commentPrefix} frame ${i}`))
    .join("");
}

function fmt(n: number): string {
  return n.toFixed(6).padStart(12);
}
