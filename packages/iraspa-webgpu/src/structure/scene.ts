import type { Vec3 } from "../math/vec3";
import { add } from "../math/vec3";
import type { Structure } from "./structure";
import { unitCellCorners } from "./structure";

/**
 * iRASPA-QT inspired hierarchy:
 *   SceneList → Scene[] → Movie[] → frames: Structure[]
 *
 * A Movie is one animated (or single-frame) structure.
 * Collage placement uses each Movie.origin (like Object::_origin).
 */

export class Movie {
  name: string;
  frames: Structure[] = [];
  /** Selected frame index */
  frameIndex = 0;
  /** World-space translation (iRASPA-QT Object::_origin) */
  origin: Vec3 = [0, 0, 0];
  visible = true;

  constructor(name = "Movie") {
    this.name = name;
  }

  addFrame(structure: Structure): this {
    this.frames.push(structure);
    return this;
  }

  currentFrame(): Structure | null {
    if (this.frames.length === 0) return null;
    const i = Math.max(0, Math.min(this.frameIndex, this.frames.length - 1));
    return this.frames[i];
  }

  setFrameIndex(index: number): this {
    if (this.frames.length === 0) {
      this.frameIndex = 0;
      return this;
    }
    this.frameIndex =
      ((index % this.frames.length) + this.frames.length) % this.frames.length;
    return this;
  }
}

export class Scene {
  name: string;
  movies: Movie[] = [];

  constructor(name = "Scene") {
    this.name = name;
  }

  addMovie(movie: Movie): this {
    this.movies.push(movie);
    return this;
  }
}

export class SceneList {
  scenes: Scene[] = [];

  ensureDefaultScene(): Scene {
    if (this.scenes.length === 0) {
      this.scenes.push(new Scene("Scene 1"));
    }
    return this.scenes[0];
  }

  addScene(scene: Scene): this {
    this.scenes.push(scene);
    return this;
  }

  allMovies(): Movie[] {
    return this.scenes.flatMap((s) => s.movies);
  }

  /**
   * Selected render set: scenes × current frames
   * (iRASPA-QT vector&lt;vector&lt;RKRenderObject&gt;&gt;).
   */
  selectedRenderStructures(
    frameIndex?: number,
  ): { movie: Movie; structure: Structure }[][] {
    return this.scenes.map((scene) => {
      const row: { movie: Movie; structure: Structure }[] = [];
      for (const movie of scene.movies) {
        if (!movie.visible) continue;
        // frameIndex: what the render set would be at that frame (wraps per
        // movie, like setSelectedFrameIndex) without selecting it.
        const n = movie.frames.length;
        const structure =
          frameIndex === undefined
            ? movie.currentFrame()
            : n > 0
              ? movie.frames[((frameIndex % n) + n) % n]
              : null;
        if (structure) row.push({ movie, structure });
      }
      return row;
    });
  }

  /** Sync frame index across all movies (iRASPA-QT SceneList). */
  setSelectedFrameIndex(index: number): void {
    for (const m of this.allMovies()) m.setFrameIndex(index);
  }

  clear(): void {
    this.scenes = [];
  }
}

export interface StructureBounds {
  min: Vec3;
  max: Vec3;
}

export function structureLocalBounds(structure: Structure): StructureBounds {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  const expand = (p: Vec3) => {
    min[0] = Math.min(min[0], p[0]);
    min[1] = Math.min(min[1], p[1]);
    min[2] = Math.min(min[2], p[2]);
    max[0] = Math.max(max[0], p[0]);
    max[1] = Math.max(max[1], p[1]);
    max[2] = Math.max(max[2], p[2]);
  };
  for (const a of structure.atoms) expand(a.position);
  const cell = structure.cell ?? structure.volume?.cell;
  if (cell) {
    for (const c of unitCellCorners(cell)) expand(c);
  }
  if (structure.volume) {
    const o = structure.volume.origin;
    expand(o);
    for (const c of unitCellCorners(structure.volume.cell)) {
      expand([c[0] + o[0], c[1] + o[1], c[2] + o[2]]);
    }
  }
  if (!Number.isFinite(min[0])) {
    return { min: [0, 0, 0], max: [0, 0, 0] };
  }
  return { min, max };
}

/**
 * Place movies side-by-side along +X (one row per scene) with a gap,
 * updating each movie.origin.
 */
export function arrangeCollage(
  sceneList: SceneList,
  gap = 3,
  options: { perSceneRows?: boolean } = {},
): void {
  const perSceneRows = options.perSceneRows ?? true;
  if (!perSceneRows) {
    let cursorX = 0;
    for (const movie of sceneList.allMovies()) {
      const frame = movie.currentFrame();
      if (!frame) continue;
      const b = structureLocalBounds(frame);
      const width = Math.max(1, b.max[0] - b.min[0]);
      movie.origin = [cursorX - b.min[0], -b.min[1], -b.min[2]];
      cursorX += width + gap;
    }
    return;
  }

  let rowY = 0;
  for (const scene of sceneList.scenes) {
    let cursorX = 0;
    let rowHeight = 0;
    const placements: { movie: Movie; origin: Vec3; height: number }[] = [];
    for (const movie of scene.movies) {
      const frame = movie.currentFrame();
      if (!frame) continue;
      const b = structureLocalBounds(frame);
      const width = Math.max(1, b.max[0] - b.min[0]);
      const height = Math.max(1, b.max[1] - b.min[1]);
      rowHeight = Math.max(rowHeight, height);
      placements.push({
        movie,
        origin: [cursorX - b.min[0], -b.min[1], -b.min[2]],
        height,
      });
      cursorX += width + gap;
    }
    for (const p of placements) {
      p.movie.origin = [p.origin[0], rowY + p.origin[1], p.origin[2]];
    }
    rowY += rowHeight + gap;
  }
}

export function unitCellCornersAt(structure: Structure, origin: Vec3): Vec3[] {
  if (!structure.cell) return [];
  return unitCellCorners(structure.cell).map((c) => add(c, origin));
}

export function worldPosition(local: Vec3, origin: Vec3): Vec3 {
  return add(local, origin);
}
