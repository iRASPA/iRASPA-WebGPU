export { Viewer, createViewer, Movie, Scene, SceneList, arrangeCollage } from "./viewer";
export type {
  StyleSpec,
  ViewerOptions,
  PickedAtom,
  RepresentationStyle,
  AtomStyle,
} from "./viewer";
export { applyAtomStyle } from "./structure/atom-style";
export type { AtomSelection, ResolvedAtomStyle } from "./structure/atom-style";
export type { AOQuality } from "./render/renderer";
export { parseCIF, parseMMCIF } from "./parsers/cif";
export { parseXYZ, parseXYZTrajectory } from "./parsers/xyz";
export { parsePOSCAR } from "./parsers/poscar";
export { parsePDB, parsePDBTrajectory } from "./parsers/pdb";
export { parseCUBE } from "./parsers/cube";
export { parseCHGCAR } from "./parsers/chgcar";
export { computeIsosurface } from "./geometry/marching-cubes";
export type { IsosurfaceMesh } from "./geometry/marching-cubes";
export {
  GpuIsosurfaceBaker,
  computeIsosurfaceAsync,
  encompassingPowerOfTwo,
  padVolumeToPow2,
} from "./geometry/histopyramid-mc";
export { getElement, elementFromLabel, elementFromAtomicNumber } from "./structure/elements";
export type {
  Structure,
  Atom,
  Bond,
  UnitCell,
  ReplicaRange,
  VolumeGrid,
  IsosurfaceSpec,
} from "./structure/structure";
export {
  generateBonds,
  cellFromLengthsAngles,
  fractionalToCartesian,
  cartesianToFractional,
  cellLengthsAngles,
  cellVolume,
  defaultIsosurface,
  makeSupercell,
  unitCellFrameRadius,
  UNIT_CELL_EDGES,
  unitCellCorners,
  normalizeReplicaRange,
  replicaCounts,
  iterReplicaIndices,
  latticeTranslation,
  unitCellReplicaFrame,
} from "./structure/structure";
export { structureToXYZ, structuresToXYZ, structuresToXYZTrajectory } from "./structure/xyz-writer";
export { structureToCIF } from "./structure/cif-writer";
export { makeOscillatingTrajectory, shareBondsFromFirstFrame } from "./structure/trajectory";
export type { TrajectoryOptions } from "./structure/trajectory";
export { decodeBinaryTrajectory } from "./structure/binary-trajectory";
export type { BinaryTrajectorySpec } from "./structure/binary-trajectory";
export {
  resolveSpaceGroup,
  findSettingByHall,
  findSettingByHM,
  findSettingByNumber,
  symOpsFromSetting,
  fullSeitzMatrices,
  expandFractionalSites,
  parseCifSymmetryOperation,
} from "./symmetry/space-group";
export type { CifSymmetryOperation, SeitzMatrix } from "./symmetry/space-group";
export { buildCrystalStructure } from "./structure/crystal";
export type { CrystalSpec, CrystalSiteInput } from "./structure/crystal";

import { Viewer, createViewer } from "./viewer";

declare global {
  interface Window {
    iRASPA: {
      Viewer: typeof Viewer;
      createViewer: typeof createViewer;
    };
  }
}

if (typeof window !== "undefined") {
  window.iRASPA = { Viewer, createViewer };
}
