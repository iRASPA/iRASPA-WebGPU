import {
  boxCenter,
  Camera,
  emptyBox,
  expandBox,
  type BoundingBox,
} from "./math/camera";
import { parseCIF } from "./parsers/cif";
import { buildCrystalStructure, type CrystalSpec } from "./structure/crystal";
import { parseCHGCAR } from "./parsers/chgcar";
import { parseCUBE } from "./parsers/cube";
import { parsePDB, parsePDBTrajectory } from "./parsers/pdb";
import { parsePOSCAR } from "./parsers/poscar";
import { parseXYZ, parseXYZTrajectory } from "./parsers/xyz";
import { computeIsosurface } from "./geometry/marching-cubes";
import type { IsosurfaceMesh } from "./geometry/marching-cubes";
import { isosurfaceMeshHasExtent } from "./geometry/histopyramid-mc";

import { getElement } from "./structure/elements";
import {
  elementColor,
  type ColorSchemeName,
} from "./structure/color-schemes";
import {
  bondEndpointJ,
  cartesianToFractional,
  fractionalToCartesian,
  iterReplicaIndices,
  latticeTranslation,
  makeSupercell,
  normalizeReplicaRange,
  unitCellFrameRadius,
  unitCellReplicaFrame,
  type IsosurfaceSpec,
  type Structure,
} from "./structure/structure";
import {
  arrangeCollage,
  Movie,
  Scene,
  SceneList,
  structureLocalBounds,
  worldPosition,
} from "./structure/scene";
import { makeOscillatingTrajectory } from "./structure/trajectory";
import { decodeBinaryTrajectory, type BinaryTrajectorySpec } from "./structure/binary-trajectory";
import { applyAtomStyle, type AtomSelection } from "./structure/atom-style";
import { structureToCIF } from "./structure/cif-writer";
import { structuresToXYZ, structuresToXYZTrajectory } from "./structure/xyz-writer";
import type { Vec3 } from "./math/vec3";
import { add, distance, dot, normalize, sub } from "./math/vec3";
import {
  type AtomInstanceCPU,
  type BondInstanceCPU,
  type IsoSurfaceCPU,
  WebGPURenderer,
  JOINT_SPHERE_SCALE,
  type AOBakeAtoms,
  type AOQuality,
} from "./render/renderer";
/**
 * py3Dmol-style style spec: only the representations that are named are drawn.
 * - `{ stick: {} }`: sticks, atoms and bonds the same radius (iRASPA licorice)
 * - `{ sphere: {} }`: van der Waals spheres, no bonds (spacefill)
 * - `{ sphere: { scale: 0.3 }, stick: { radius: 0.15 } }`: balls-and-sticks
 */
export type StyleSpec = {
  /**
   * Atom spheres: `radius` in Å for all atoms, or else the element radius
   * times `scale` (default 1). The element radius is the van der Waals radius
   * as in 3Dmol; `radii: "covalent"` selects the covalent radius (iRASPA).
   */
  sphere?: { scale?: number; radius?: number; radii?: "vdw" | "covalent" } | boolean;
  /** Bond cylinders of `radius` Å (default 0.25, as in 3Dmol). */
  stick?: { radius?: number } | boolean;
  /** Not in 3Dmol: same as `{ sphere: { scale } }`. */
  vdw?: boolean | { scale?: number };
  /** Not in 3Dmol: same as `{ stick: { radius } }`. */
  licorice?: boolean | { radius?: number };
};

/** Display overrides for the selected atoms; null removes an override. */
export interface AtomStyle {
  /** "#rrggbb", a colour name, or [r, g, b] in 0..1 */
  color?: string | [number, number, number] | null;
  /** Sphere radius in Å (instead of the element radius times the style scale) */
  radius?: number | null;
  hidden?: boolean;
}

/** iRASPA-QT RepresentationStyle presets. */
export type RepresentationStyle = "default" | "fancy" | "licorice";

export interface ViewerOptions {
  width?: number;
  height?: number;
  background?: string;
  id?: string;
  /** Multisample anti-aliasing, see Viewer.setMultisampling (default off). */
  multisampling?: boolean | number;
}

export interface PickedAtom {
  element: string;
  label?: string;
  position: Vec3;
  movieIndex: number;
  structureIndex: number;
  atomIndex: number;
}

interface DrawStyle {
  sphereScale: number;
  /** Radius for all atoms (Å) instead of element radius × sphereScale. */
  sphereRadius: number | null;
  /** Element radius is the covalent one (iRASPA) rather than van der Waals (3Dmol). */
  covalent: boolean;
  drawSpheres: boolean;
  bondRadius: number;
  drawBonds: boolean;
  /** Sticks without spheres: atoms are drawn at the bond radius. */
  licorice: boolean;
}

interface PickableAtom {
  position: Vec3;
  radius: number;
  element: string;
  label?: string;
  movieIndex: number;
  structureIndex: number;
  atomIndex: number;
}

function parseColor(input: string): [number, number, number, number] {
  const named: Record<string, string> = {
    white: "#ffffff",
    black: "#000000",
    lightgray: "#d3d3d3",
    gray: "#808080",
    red: "#ff0000",
    green: "#008000",
    blue: "#0000ff",
    yellow: "#ffff00",
    orange: "#ffa500",
    pink: "#ffc0cb",
    purple: "#800080",
    cyan: "#00ffff",
    magenta: "#ff00ff",
    brown: "#a52a2a",
    lime: "#00ff00",
    navy: "#000080",
    teal: "#008080",
    gold: "#ffd700",
    silver: "#c0c0c0",
  };
  let hex = named[input.toLowerCase()] ?? input;
  if (hex.startsWith("#")) {
    hex = hex.slice(1);
    if (hex.length === 3) {
      hex = hex
        .split("")
        .map((c) => c + c)
        .join("");
    }
    const n = parseInt(hex, 16);
    return [
      ((n >> 16) & 255) / 255,
      ((n >> 8) & 255) / 255,
      (n & 255) / 255,
      1,
    ];
  }
  return [1, 1, 1, 1];
}

/** Whether parseColor understands the string (it returns white for anything else). */
function isKnownColor(input: string): boolean {
  if (/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(input)) return true;
  const probe = parseColor(input);
  return input.toLowerCase() === "white" || !(probe[0] === 1 && probe[1] === 1 && probe[2] === 1);
}

function parseStructure(data: string, format: string): Structure {
  const fmt = format.toLowerCase();
  if (fmt === "xyz") return parseXYZ(data);
  if (fmt === "cif" || fmt === "mmcif") return parseCIF(data);
  if (fmt === "pdb") return parsePDB(data);
  if (fmt === "poscar" || fmt === "contcar" || fmt === "vasp") {
    return parsePOSCAR(data);
  }
  if (fmt === "cube") return parseCUBE(data);
  if (fmt === "chgcar" || fmt === "locpot" || fmt === "elfcar") {
    return parseCHGCAR(data);
  }
  throw new Error(`Unsupported format: ${format}`);
}

function rgbFromColorInput(
  input: string | [number, number, number] | undefined,
  fallback: [number, number, number],
): [number, number, number] {
  if (!input) return fallback;
  if (Array.isArray(input)) return input;
  const c = parseColor(input);
  return [c[0], c[1], c[2]];
}

function cellMatrixWithOrigin(
  cell: { a: Vec3; b: Vec3; c: Vec3 },
  origin: Vec3,
): Float32Array {
  // Column-major: columns = a, b, c, translation
  const m = new Float32Array(16);
  m[0] = cell.a[0];
  m[1] = cell.a[1];
  m[2] = cell.a[2];
  m[3] = 0;
  m[4] = cell.b[0];
  m[5] = cell.b[1];
  m[6] = cell.b[2];
  m[7] = 0;
  m[8] = cell.c[0];
  m[9] = cell.c[1];
  m[10] = cell.c[2];
  m[11] = 0;
  m[12] = origin[0];
  m[13] = origin[1];
  m[14] = origin[2];
  m[15] = 1;
  return m;
}

function raySphereHit(
  origin: Vec3,
  dir: Vec3,
  center: Vec3,
  radius: number,
): number | null {
  const oc = sub(origin, center);
  const b = dot(oc, dir);
  const c = dot(oc, oc) - radius * radius;
  const disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  return t > 0 ? t : null;
}

export class Viewer {
  readonly canvas: HTMLCanvasElement;
  readonly sceneList = new SceneList();
  private host: HTMLElement | null = null;
  private hud: HTMLDivElement | null = null;
  private axesEl: HTMLDivElement | null = null;
  private labelsEl: HTMLDivElement | null = null;
  private renderer: WebGPURenderer;
  private camera = new Camera();
  // iRASPA default (balls-and-sticks): covalent radius × 0.7, bond radius 0.15.
  private style: StyleSpec = {
    sphere: { scale: 0.7, radii: "covalent" },
    stick: { radius: 0.15 },
  };
  private colorScheme: ColorSchemeName = "jmol";
  private showUnitCell = false;
  /** iRASPA unitCellScaleFactor — multiplies 0.0025×max(AABB) frame radius */
  private unitCellScaleFactor = 1;
  private showCellAxes = false;
  private showAxes = false;
  private showMovieLabels = true;
  private showToolbar = true;
  private ambientOcclusion = false;
  private aoQuality: AOQuality = "medium";
  private aoPrebakeRunning = false;
  private aoPrebakeAgain = false;
  private destroyed = false;
  /** CPU/GPU isosurface mesh cache keyed by volume+isolevel. */
  private isoMeshCache = new Map<string, IsosurfaceMesh>();
  private isoRemeshToken = 0;
  private hideHydrogens = false;
  private measureMode = false;
  private measureAnchor: PickedAtom | null = null;
  private measurePair: [PickedAtom, PickedAtom] | null = null;
  private lastPicked: PickedAtom | null = null;
  private initPromise: Promise<void>;
  private initialized = false;
  private raf = 0;
  private needsRender = true;
  private pickables: PickableAtom[] = [];
  private pointerDown: { x: number; y: number } | null = null;
  private playbackBar: HTMLDivElement | null = null;
  private toolbarEl: HTMLDivElement | null = null;
  private measureBtn: HTMLButtonElement | null = null;
  private aoBtn: HTMLButtonElement | null = null;
  private playBtn: HTMLButtonElement | null = null;
  private slider: HTMLInputElement | null = null;
  private frameLabel: HTMLSpanElement | null = null;
  private showPlayback = false;
  private playing = false;
  private loopPlayback = true;
  private fps = 8;
  private playRaf: number | null = null;
  private playGeneration = 0;
  private syncingSlider = false;
  private lastFrameTime = 0;
  private loopBtn: HTMLButtonElement | null = null;
  onAtomPicked: ((atom: PickedAtom | null) => void) | null = null;

  constructor(elementOrCanvas?: HTMLElement | HTMLCanvasElement | string, options: ViewerOptions = {}) {
    const width = options.width ?? 640;
    const height = options.height ?? 480;

    let canvas: HTMLCanvasElement;
    if (typeof elementOrCanvas === "string") {
      const el = document.getElementById(elementOrCanvas);
      if (!el) throw new Error(`Element #${elementOrCanvas} not found`);
      this.host = el;
      el.style.position = el.style.position || "relative";
      canvas = document.createElement("canvas");
      el.appendChild(canvas);
    } else if (elementOrCanvas instanceof HTMLCanvasElement) {
      canvas = elementOrCanvas;
      this.host = canvas.parentElement;
    } else if (elementOrCanvas) {
      this.host = elementOrCanvas;
      elementOrCanvas.style.position = elementOrCanvas.style.position || "relative";
      canvas = document.createElement("canvas");
      elementOrCanvas.appendChild(canvas);
    } else {
      canvas = document.createElement("canvas");
      document.body.appendChild(canvas);
      this.host = document.body;
    }

    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    canvas.style.display = "block";
    canvas.style.touchAction = "none";
    this.canvas = canvas;
    this.camera.setViewport(width, height);
    this.renderer = new WebGPURenderer(canvas);
    if (options.background) {
      this.renderer.background = parseColor(options.background);
    }
    if (options.multisampling !== undefined) {
      this.setMultisampling(options.multisampling);
    }
    this.ensureHud();
    this.ensureAxes();
    this.ensureMovieLabels();
    this.ensureToolbar();
    this.ensurePlaybackBar();

    this.initPromise = this.renderer.init().then(() => {
      this.initialized = true;
      this.bindInput();
      this.rebuildGpu();
      this.scheduleAOPrebake();
      this.refreshPlaybackUi();
      this.loop();
    });
  }

  static async create(
    element?: HTMLElement | HTMLCanvasElement | string,
    options?: ViewerOptions,
  ): Promise<Viewer> {
    const v = new Viewer(element, options);
    await v.ready();
    return v;
  }

  ready(): Promise<void> {
    return this.initPromise;
  }

  /**
   * Add a Movie from a multi-frame file or single structure.
   * format: "xyz" | "pdb" use trajectory parsers; others → one frame.
   */
  addTrajectory(data: string, format: string, name?: string): this {
    const fmt = format.toLowerCase();
    let frames: Structure[];
    if (fmt === "xyz") frames = parseXYZTrajectory(data);
    else if (fmt === "pdb") frames = parsePDBTrajectory(data);
    else frames = [parseStructure(data, format)];
    const movie = new Movie(name ?? `Movie ${this.sceneList.allMovies().length + 1}`);
    for (const f of frames) movie.addFrame(f);
    this.sceneList.ensureDefaultScene().addMovie(movie);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /**
   * Add a Movie from a compact trajectory: elements (and cell) once, and the
   * positions of all frames as one base64 array (see BinaryTrajectorySpec).
   * Much smaller than the same trajectory as XYZ or PDB text.
   */
  addTrajectoryBinary(spec: BinaryTrajectorySpec, name?: string): this {
    const frames = decodeBinaryTrajectory(spec);
    const movie = new Movie(name ?? `Movie ${this.sceneList.allMovies().length + 1}`);
    for (const f of frames) movie.addFrame(f);
    this.sceneList.ensureDefaultScene().addMovie(movie);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /**
   * Add a new Movie to the current scene.
   * For XYZ/PDB, multi-frame files become a trajectory automatically.
   */
  addModel(data: string, format: string, name?: string): this {
    const fmt = format.toLowerCase();
    if (fmt === "xyz" || fmt === "pdb") {
      return this.addTrajectory(data, format, name);
    }
    const structure = parseStructure(data, format);
    const movie = new Movie(name ?? `Movie ${this.sceneList.allMovies().length + 1}`);
    movie.addFrame(structure);
    this.sceneList.ensureDefaultScene().addMovie(movie);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /**
   * Add a crystal from an asymmetric unit + space group (SymmetryKit).
   * Expands in JS without CIF — same operators as parseCIF.
   */
  addCrystal(spec: CrystalSpec, name?: string): this {
    const structure = buildCrystalStructure(spec);
    const movie = new Movie(
      name ?? spec.name ?? `Movie ${this.sceneList.allMovies().length + 1}`,
    );
    movie.addFrame(structure);
    this.sceneList.ensureDefaultScene().addMovie(movie);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /** Append a frame to the last movie (or movie at index). */
  addFrame(data: string, format: string, movieIndex?: number): this {
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) {
      return this.addModel(data, format);
    }
    const idx = movieIndex ?? movies.length - 1;
    const movie = movies[idx];
    if (!movie) throw new Error(`Movie index ${idx} out of range`);
    movie.addFrame(parseStructure(data, format));
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /** Start a new Scene (row in the collage). Next addModel goes there. */
  addScene(name?: string): this {
    this.sceneList.addScene(new Scene(name ?? `Scene ${this.sceneList.scenes.length + 1}`));
    return this;
  }

  /**
   * Auto-place movies side-by-side (and scenes as rows), like a collage.
   * Sets each Movie.origin from bounding boxes + gap.
   */
  arrangeCollage(gap = 3): this {
    arrangeCollage(this.sceneList, gap, { perSceneRows: true });
    this.scheduleRebuild();
    return this;
  }

  /** Sync frame index across all movies (animation scrub). Does not change the camera. */
  setFrame(index: number): this {
    const n = this.frameCount();
    if (n <= 0) return this;
    let i = index;
    if (this.loopPlayback) {
      i = ((i % n) + n) % n;
    } else {
      i = Math.max(0, Math.min(i, n - 1));
    }
    this.sceneList.setSelectedFrameIndex(i);
    // AO is object-space: each frame has its own atlas, cached by frame index
    // (prebaked in the background, or baked at the next render on a miss).
    this.renderer.setAmbientOcclusionFrame(i);
    if (this.initialized) {
      this.rebuildGpu();
      this.scheduleAOPrebake();
      this.needsRender = true;
    } else {
      this.scheduleRebuild();
    }
    this.syncPlaybackWidgets();
    return this;
  }

  /** Step forward/back by delta frames (default +1). */
  stepFrame(delta = 1): this {
    if (this.playing) this.stop();
    return this.setFrame(this.currentFrameIndex() + delta);
  }

  setLoop(on: boolean): this {
    this.loopPlayback = on;
    if (this.loopBtn) {
      this.loopBtn.style.fontWeight = on ? "700" : "400";
      this.loopBtn.title = on ? "Loop: on" : "Loop: off";
      this.loopBtn.setAttribute("aria-pressed", on ? "true" : "false");
    }
    return this;
  }

  /**
   * Parse a structure and add a Movie with an oscillating multi-frame trajectory.
   */
  addOscillatingMovie(
    data: string,
    format: string,
    options: {
      frames?: number;
      amplitude?: number;
      name?: string;
    } = {},
  ): this {
    const base = parseStructure(data, format);
    const frames = makeOscillatingTrajectory(base, {
      frames: options.frames ?? 24,
      amplitude: options.amplitude ?? 0.4,
    });
    const movie = new Movie(
      options.name ?? `Movie ${this.sceneList.allMovies().length + 1}`,
    );
    for (const f of frames) movie.addFrame(f);
    this.sceneList.ensureDefaultScene().addMovie(movie);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  /** Max frame count across movies (timeline length). */
  frameCount(): number {
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) return 1;
    return Math.max(1, ...movies.map((m) => m.frames.length));
  }

  currentFrameIndex(): number {
    const movies = this.sceneList.allMovies();
    return movies[0]?.frameIndex ?? 0;
  }

  /** Show play/stop + timeline slider under the canvas. */
  setPlaybackControls(on: boolean): this {
    this.showPlayback = on;
    if (this.playbackBar) {
      this.playbackBar.style.display = on ? "flex" : "none";
    }
    if (!on) this.stop();
    this.refreshPlaybackUi();
    return this;
  }

  setFPS(fps: number): this {
    this.fps = Math.max(0.5, Math.min(60, fps));
    if (this.playing) {
      this.stop();
      this.play();
    }
    return this;
  }

  play(): this {
    if (this.frameCount() <= 1) return this;
    this.stop(); // ensure no prior loop
    this.playing = true;
    this.playGeneration += 1;
    const generation = this.playGeneration;
    this.lastFrameTime = performance.now();
    if (this.playBtn) this.playBtn.textContent = "Stop";

    const tick = (now: number) => {
      if (!this.playing || generation !== this.playGeneration) {
        this.playRaf = null;
        return;
      }
      const interval = 1000 / this.fps;
      if (now - this.lastFrameTime >= interval) {
        this.lastFrameTime = now;
        const n = this.frameCount();
        const cur = this.currentFrameIndex();
        if (!this.loopPlayback && cur >= n - 1) {
          this.stop();
          return;
        }
        const next = this.loopPlayback ? (cur + 1) % n : Math.min(cur + 1, n - 1);
        this.setFrame(next);
      }
      this.playRaf = requestAnimationFrame(tick);
    };
    this.playRaf = requestAnimationFrame(tick);
    return this;
  }

  stop(): this {
    this.playing = false;
    this.playGeneration += 1; // invalidate any in-flight rAF
    if (this.playRaf != null) {
      cancelAnimationFrame(this.playRaf);
      this.playRaf = null;
    }
    if (this.playBtn) this.playBtn.textContent = "Play";
    return this;
  }

  togglePlay(): this {
    if (this.playing) return this.stop();
    return this.play();
  }

  setMovieOrigin(movieIndex: number, x: number, y: number, z: number): this {
    const movies = this.sceneList.allMovies();
    const movie = movies[movieIndex];
    if (!movie) throw new Error(`Movie index ${movieIndex} out of range`);
    movie.origin = [x, y, z];
    this.scheduleRebuild();
    return this;
  }

  removeAllModels(): this {
    return this.clear();
  }

  /**
   * py3Dmol-style: `setStyle(style)` or `setStyle(selection, style)`. The style
   * applies to all atoms; only an empty selection (`{}`) is accepted. Use
   * setAtomStyle for per-atom colour, radius and visibility.
   */
  setStyle(style: StyleSpec): this;
  setStyle(selection: Record<string, never> | null, style: StyleSpec): this;
  setStyle(a: StyleSpec | Record<string, never> | null, b?: StyleSpec): this {
    let style = a as StyleSpec;
    if (b !== undefined) {
      if (a && Object.keys(a).length > 0) {
        throw new Error("setStyle: atom selections are not supported, use setAtomStyle");
      }
      style = b;
    }
    this.style = style ?? {};
    this.scheduleRebuild();
    return this;
  }

  /**
   * Override the colour, radius or visibility of selected atoms, in all frames
   * of one movie (movieIndex; negative counts from the last movie) or of all
   * movies (movieIndex omitted). Applies to the movies that exist at the time
   * of the call; later calls override earlier ones.
   */
  setAtomStyle(selection: AtomSelection | null, style: AtomStyle, movieIndex?: number): this {
    const movies = this.sceneList.allMovies();
    let targets = movies;
    if (movieIndex !== undefined && movieIndex !== null) {
      const index = movieIndex < 0 ? movies.length + movieIndex : movieIndex;
      if (!Number.isInteger(index) || index < 0 || index >= movies.length) {
        throw new Error(`setAtomStyle: there is no movie ${movieIndex}`);
      }
      targets = [movies[index]];
    }
    let color: [number, number, number] | null | undefined;
    if (style.color === null) color = null;
    else if (style.color !== undefined) {
      if (typeof style.color === "string" && !isKnownColor(style.color)) {
        throw new Error(`setAtomStyle: unknown colour ${style.color}`);
      }
      color = rgbFromColorInput(style.color, [1, 1, 1]);
    }
    for (const movie of targets) {
      applyAtomStyle(movie.frames, selection, {
        color,
        radius: style.radius,
        hidden: style.hidden,
      });
    }
    this.scheduleRebuild();
    return this;
  }

  /**
   * Apply an iRASPA representation style preset (sizes as in iRASPA).
   * - default: balls-and-sticks, atoms = covalent radius × 0.7, bonds 0.15 Å
   * - fancy: VDW + ambient occlusion + soft ambient lighting (desaturated)
   * - licorice: atoms and bonds the same radius (0.25 Å)
   */
  setRepresentationStyle(style: RepresentationStyle): this {
    const name = style.toLowerCase() as RepresentationStyle;
    if (name === "fancy") {
      // iRASPA Structure::setRepresentationStyle(fancy):
      // Rasmol colors, HSV sat 0.5, VDW, AO, ambient=1 / diffuse=0 / specular=0.2
      // atomHDR off (Fancy relies on AO + soft ambient)
      this.colorScheme = "rasmol";
      this.style = { vdw: { scale: 1.0 } };
      this.renderer.setLighting({
        ambient: 1.0,
        diffuse: 0.0,
        specular: 0.2,
        hue: 1.0,
        saturation: 0.5,
        value: 1.0,
        hdr: false,
        bondHDR: false,
      });
      // iRASPA interactive AO ≈ 360 dirs; "high" matches that count
      this.setAmbientOcclusion(true, "high");
      this.scheduleRebuild();
      return this;
    }
    if (name === "licorice") {
      this.colorScheme = "jmol";
      this.style = { licorice: { radius: 0.25 } };
      this.renderer.setLighting({
        ambient: 0.25,
        diffuse: 0.85,
        specular: 0.25,
        hue: 1.0,
        saturation: 1.0,
        value: 1.0,
        hdr: true,
        hdrExposure: 1.5,
        bondHDR: true,
        bondHDRExposure: 1.5,
      });
      this.setAmbientOcclusion(false);
      this.scheduleRebuild();
      return this;
    }
    // defaultStyle — Jmol, balls-and-sticks, HDR on @ 1.5
    this.colorScheme = "jmol";
    this.style = { sphere: { scale: 0.7, radii: "covalent" }, stick: { radius: 0.15 } };
    this.renderer.setLighting({
      ambient: 0.2,
      diffuse: 1.0,
      specular: 1.0,
      hue: 1.0,
      saturation: 1.0,
      value: 1.0,
      hdr: true,
      hdrExposure: 1.5,
      bondHDR: true,
      bondHDRExposure: 1.5,
    });
    this.setAmbientOcclusion(false);
    this.scheduleRebuild();
    return this;
  }

  /** Draw crystallographic unit cell as white cylinders + corner spheres (iRASPA-QT). */
  addUnitCell(): this {
    return this.setUnitCell(true);
  }

  setUnitCell(on: boolean): this {
    this.showUnitCell = on;
    this.scheduleRebuild();
    return this;
  }

  /** Thickness multiplier (iRASPA unitCellScaleFactor, default 1). */
  setUnitCellScale(scale: number): this {
    this.unitCellScaleFactor = Math.max(1e-6, scale);
    this.scheduleRebuild();
    return this;
  }

  /** Draw RGB a/b/c axes from each structure's cell origin. */
  setCellAxes(on: boolean): this {
    this.showCellAxes = on;
    this.scheduleRebuild();
    return this;
  }

  setAxes(on: boolean): this {
    this.showAxes = on;
    if (this.axesEl) this.axesEl.style.display = on ? "block" : "none";
    return this;
  }

  /** Show Measure / PNG / XYZ / CIF toolbar. */
  setToolbar(on: boolean): this {
    this.showToolbar = on;
    if (this.toolbarEl) this.toolbarEl.style.display = on ? "flex" : "none";
    return this;
  }

  /**
   * Enable iRASPA-QT style object-space ambient occlusion.
   * Bakes a per-atom octahedral AO atlas from multi-direction shadow maps.
   * quality: "low" | "medium" | "high" (directions / shadow map size).
   */
  setAmbientOcclusion(on: boolean, quality?: AOQuality): this {
    this.ambientOcclusion = on;
    if (quality) this.aoQuality = quality;
    this.renderer.setAmbientOcclusion(on, this.aoQuality);
    this.scheduleAOPrebake();
    this.needsRender = true;
    this.syncToolbar();
    return this;
  }

  setAmbientOcclusionQuality(quality: AOQuality): this {
    this.aoQuality = quality;
    this.renderer.setAmbientOcclusionQuality(quality);
    this.scheduleAOPrebake();
    this.needsRender = true;
    return this;
  }

  /**
   * Number of movie frames whose baked ambient occlusion is kept, so that
   * playback and scrubbing do not rebake. There are two tiers: `frames` are
   * kept as textures on the GPU (showing one costs nothing), and the frames
   * that no longer fit there are kept in main memory, `memoryFrames` of them
   * (showing one uploads it, far cheaper than baking). Frames are baked in
   * the background after loading; beyond both limits the least recently used
   * ones are dropped and rebaked on demand. null (default) = as many as fit
   * in 256 MB on the GPU and 512 MB in main memory (one frame takes 0.25 MB
   * below 256 atoms, 1 MB below 1024, 4 MB below 65536, 16 MB above);
   * memoryFrames 0 switches the main-memory tier off, and leaving it out
   * keeps its setting.
   */
  setAmbientOcclusionCache(frames: number | null, memoryFrames?: number | null): this {
    this.renderer.setAmbientOcclusionCacheSize(frames, memoryFrames);
    this.scheduleAOPrebake();
    return this;
  }

  /**
   * Multisample anti-aliasing of the edges of atoms, bonds and isosurfaces.
   * - no argument or `true`: on, with the highest sample count available
   * - a number: that many samples per pixel
   * - `false`, 0 or 1: off (the default)
   * WebGPU has one multisampled count, 4: any other number above 1 becomes 4.
   * See multisampling() for the count in use.
   */
  setMultisampling(samples: boolean | number = true): this {
    const requested =
      samples === true ? this.renderer.maxSampleCount() : samples === false ? 1 : samples;
    if (!Number.isFinite(requested) || requested < 0) {
      throw new Error(`setMultisampling: invalid number of samples ${samples}`);
    }
    this.renderer.setSampleCount(Math.floor(requested));
    this.needsRender = true;
    return this;
  }

  /** Samples per pixel in use (1 = no multisampling). */
  multisampling(): number {
    return this.renderer.getSampleCount();
  }

  /**
   * iRASPA atom/bond HDR tone map: `color = 1 - exp2(-color * exposure)`.
   * Default/licorice: on @ 1.5; Fancy: off.
   */
  setHDR(
    on: boolean,
    options?: { exposure?: number; bonds?: boolean },
  ): this {
    this.renderer.setHDR(on, options);
    this.needsRender = true;
    return this;
  }

  /**
   * Attach a scalar volume to the last movie frame (requires a unit cell).
   * If `values` is omitted, builds a sum-of-Gaussians density from atom sites
   * (useful for demo isosurfaces on CIF structures).
   */
  setVolume(
    options: {
      resolution?: number;
      sigma?: number;
      values?: Float32Array;
      dimensions?: [number, number, number];
      all?: boolean;
    } = {},
  ): this {
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) return this;
    const targets = options.all ? movies : [movies[movies.length - 1]];
    const res = Math.max(8, Math.min(96, options.resolution ?? 40));
    const sigma = options.sigma ?? 1.2;

    for (const movie of targets) {
      for (let fi = 0; fi < movie.frames.length; fi++) {
        const frame = movie.frames[fi];
        if (!frame.cell) continue;
        const cell = frame.cell;
        const dims =
          options.dimensions ??
          ([res, res, res] as [number, number, number]);
        const [nx, ny, nz] = dims;
        let values = options.values;
        if (!values || values.length !== nx * ny * nz) {
          values = new Float32Array(nx * ny * nz);
          const inv2s2 = 1 / (2 * sigma * sigma);
          for (let z = 0; z < nz; z++) {
            for (let y = 0; y < ny; y++) {
              for (let x = 0; x < nx; x++) {
                const f: Vec3 = [
                  (x + 0.5) / nx,
                  (y + 0.5) / ny,
                  (z + 0.5) / nz,
                ];
                const p = fractionalToCartesian(cell, f);
                let dens = 0;
                for (const a of frame.atoms) {
                  const dx = p[0] - a.position[0];
                  const dy = p[1] - a.position[1];
                  const dz = p[2] - a.position[2];
                  dens += Math.exp(-(dx * dx + dy * dy + dz * dz) * inv2s2);
                }
                values[x + nx * y + nx * ny * z] = dens;
              }
            }
          }
        }
        let min = Infinity;
        let max = -Infinity;
        let sum = 0;
        for (let i = 0; i < values.length; i++) {
          const v = values[i];
          if (v < min) min = v;
          if (v > max) max = v;
          sum += v;
        }
        const volume = {
          dimensions: dims,
          values,
          cell,
          origin: [0, 0, 0] as Vec3,
          min,
          max,
          average: sum / values.length,
        };
        movie.frames[fi] = {
          ...frame,
          volume,
          isosurface: frame.isosurface ?? {
            visible: true,
            isolevel: volume.average,
            opacity: 1,
            colorFront: [1, 1, 1],
            colorBack: [1, 1, 1],
          },
        };
      }
    }
    this.isoMeshCache.clear();
    this.isoRemeshToken++;
    this.scheduleRebuild();
    return this;
  }

  /**
   * Configure isosurface for the last (or all) volume-bearing frames.
   * Default isolevel = grid average; opacity 1 = opaque, &lt;1 = dual-cull transparent.
   */
  setIsosurface(
    options: {
      isolevel?: number;
      opacity?: number;
      color?: string | [number, number, number];
      colorBack?: string | [number, number, number];
      visible?: boolean;
      all?: boolean;
    } = {},
  ): this {
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) return this;
    const targets = options.all ? movies : [movies[movies.length - 1]];
    for (const movie of targets) {
      for (let fi = 0; fi < movie.frames.length; fi++) {
        const frame = movie.frames[fi];
        if (!frame.volume) continue;
        const prev = frame.isosurface;
        const colorFront = rgbFromColorInput(
          options.color,
          prev?.colorFront ?? [1, 1, 1],
        );
        const colorBack = rgbFromColorInput(
          options.colorBack ?? options.color,
          prev?.colorBack ?? colorFront,
        );
        const next: IsosurfaceSpec = {
          visible: options.visible ?? prev?.visible ?? true,
          isolevel: options.isolevel ?? prev?.isolevel ?? frame.volume.average,
          opacity: options.opacity ?? prev?.opacity ?? 1,
          colorFront,
          colorBack,
        };
        movie.frames[fi] = { ...frame, isosurface: next };
      }
    }
    this.scheduleRebuild();
    return this;
  }

  /** Show floating name labels above each movie (useful for collage). */
  setMovieLabels(on: boolean): this {
    this.showMovieLabels = on;
    if (this.labelsEl) this.labelsEl.style.display = on ? "block" : "none";
    this.needsRender = true;
    return this;
  }

  setOrthographic(on: boolean): this {
    this.camera.setOrthographic(on);
    this.needsRender = true;
    return this;
  }

  setHideHydrogens(on: boolean): this {
    this.hideHydrogens = on;
    this.scheduleRebuild();
    return this;
  }

  setMeasureMode(on: boolean): this {
    this.measureMode = on;
    if (!on) {
      this.measureAnchor = null;
      this.measurePair = null;
      this.scheduleRebuild();
      this.setHud(null);
    } else {
      this.setHud("Measure: click first atom");
    }
    this.syncToolbar();
    return this;
  }

  /**
   * iRASPA-QT display replicas: show an n×m×p grid of the unit cell
   * without baking a supercell (min=0, max=n−1). Requires a cell.
   */
  setReplicas(
    nx: number,
    ny: number,
    nz: number,
    allModels = false,
  ): this {
    const ix = Math.max(1, Math.trunc(nx));
    const iy = Math.max(1, Math.trunc(ny));
    const iz = Math.max(1, Math.trunc(nz));
    return this.setReplicaRange(
      [0, 0, 0],
      [ix - 1, iy - 1, iz - 1],
      allModels,
    );
  }

  /**
   * Inclusive replica range per axis (iRASPA SKCell min/max replicas).
   * Negative indices allowed (e.g. min=−1, max=1 → 3×3×3 centered).
   */
  setReplicaRange(
    min: [number, number, number],
    max: [number, number, number],
    allModels = false,
  ): this {
    const range = normalizeReplicaRange({ min, max });
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) return this;
    const targets = allModels ? movies : [movies[movies.length - 1]];
    for (const movie of targets) {
      for (let fi = 0; fi < movie.frames.length; fi++) {
        const frame = movie.frames[fi];
        if (!frame.cell) continue;
        movie.frames[fi] = { ...frame, replicas: range };
      }
    }
    this.scheduleRebuild();
    return this;
  }

  /** Build an n×m×p supercell (bakes atoms into a larger cell; resets replicas). */
  replicate(nx: number, ny: number, nz: number, allModels = false): this {
    const movies = this.sceneList.allMovies();
    if (movies.length === 0) return this;
    const targets = allModels ? movies : [movies[movies.length - 1]];
    for (const movie of targets) {
      const frame = movie.currentFrame();
      if (!frame?.cell) continue;
      movie.frames[movie.frameIndex] = {
        ...makeSupercell(frame, nx, ny, nz),
        replicas: undefined,
      };
    }
    this.scheduleRebuild();
    return this;
  }

  setBackground(color: string): this {
    this.renderer.background = parseColor(color);
    this.needsRender = true;
    return this;
  }

  zoomTo(): this {
    // Fit every frame of every movie so playback does not appear to zoom.
    const box = this.computeBounds({ allFrames: true });
    this.camera.zoomTo(box);
    this.needsRender = true;
    return this;
  }

  clear(): this {
    this.stop();
    this.sceneList.clear();
    this.showUnitCell = false;
    this.measureAnchor = null;
    this.measurePair = null;
    this.lastPicked = null;
    this.isoMeshCache.clear();
    this.isoRemeshToken++;
    this.setHud(null);
    this.scheduleRebuild();
    this.refreshPlaybackUi();
    return this;
  }

  toXYZ(comment = "iRASPA-WebGPU"): string {
    const structs: Structure[] = [];
    for (const row of this.sceneList.selectedRenderStructures()) {
      for (const { movie, structure } of row) {
        structs.push({
          atoms: structure.atoms.map((a) => ({
            ...a,
            position: worldPosition(a.position, movie.origin),
          })),
          bonds: [],
        });
      }
    }
    return structuresToXYZ(structs, comment);
  }

  /** Export a movie's frames as concatenated multi-frame XYZ. */
  toXYZTrajectory(movieIndex = 0, commentPrefix = "iRASPA-WebGPU"): string {
    const movies = this.sceneList.allMovies();
    const movie = movies[movieIndex];
    if (!movie) throw new Error(`Movie index ${movieIndex} out of range`);
    return structuresToXYZTrajectory(movie.frames, commentPrefix);
  }

  /** Export a movie's current frame as CIF (requires unit cell). */
  toCIF(movieIndex = 0, dataName?: string): string {
    const movies = this.sceneList.allMovies();
    const movie = movies[movieIndex];
    if (!movie) throw new Error(`Movie index ${movieIndex} out of range`);
    const frame = movie.currentFrame();
    if (!frame) throw new Error("Movie has no frames");
    return structureToCIF(frame, dataName ?? movie.name);
  }

  async pngURI(): Promise<string> {
    await this.ready();
    this.rebuildGpu();
    const { mvp, view, projection } = this.camera.viewProjectionMatrix();
    this.renderer.render(
      mvp,
      view,
      projection,
      this.camera.orthographic,
      this.camera.eyePosition(),
    );
    await new Promise<void>((r) => requestAnimationFrame(() => r()));
    return this.canvas.toDataURL("image/png");
  }

  downloadPNG(filename = "iraspa.png"): this {
    void this.pngURI().then((uri) => triggerDownload(uri, filename));
    return this;
  }

  downloadXYZ(filename = "structure.xyz"): this {
    triggerDownload(
      URL.createObjectURL(new Blob([this.toXYZ()], { type: "text/plain" })),
      filename,
    );
    return this;
  }

  downloadCIF(filename = "structure.cif", movieIndex = 0): this {
    try {
      const text = this.toCIF(movieIndex);
      triggerDownload(
        URL.createObjectURL(new Blob([text], { type: "text/plain" })),
        filename,
      );
    } catch (err) {
      this.setHud(String(err));
    }
    return this;
  }

  private ensureHud(): void {
    if (!this.host || this.hud) return;
    const hud = document.createElement("div");
    hud.style.cssText =
      "position:absolute;left:72px;bottom:8px;padding:4px 8px;font:12px/1.3 ui-monospace,Menlo,monospace;" +
      "background:rgba(0,0,0,0.65);color:#fff;border-radius:4px;pointer-events:none;display:none;z-index:2;";
    this.host.appendChild(hud);
    this.hud = hud;
  }

  private ensureToolbar(): void {
    if (!this.host || this.toolbarEl) return;
    const bar = document.createElement("div");
    bar.style.cssText =
      "position:absolute;left:8px;top:8px;display:flex;gap:4px;z-index:3;flex-wrap:wrap;";
    const btnStyle =
      "padding:3px 8px;font:11px system-ui,sans-serif;cursor:pointer;" +
      "border:1px solid #888;border-radius:3px;background:rgba(255,255,255,0.92);";

    const makeBtn = (label: string, title: string, onClick: () => void) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.title = title;
      b.style.cssText = btnStyle;
      b.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
      });
      b.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        onClick();
      });
      return b;
    };

    const measureBtn = makeBtn("Measure", "Toggle distance measure", () => {
      this.setMeasureMode(!this.measureMode);
    });
    const aoBtn = makeBtn("AO", "Toggle ambient occlusion (iRASPA-style)", () => {
      this.setAmbientOcclusion(!this.ambientOcclusion);
    });
    bar.appendChild(measureBtn);
    bar.appendChild(aoBtn);
    bar.appendChild(makeBtn("PNG", "Download PNG", () => this.downloadPNG()));
    bar.appendChild(makeBtn("XYZ", "Download XYZ", () => this.downloadXYZ()));
    bar.appendChild(
      makeBtn("CIF", "Download CIF (first movie with cell)", () => this.downloadCIF()),
    );
    bar.appendChild(
      makeBtn("Unit cell", "Toggle crystallographic unit cell frame", () => {
        this.setUnitCell(!this.showUnitCell);
      }),
    );
    bar.appendChild(
      makeBtn("Cell axes", "Toggle RGB a/b/c cell axes", () => {
        this.setCellAxes(!this.showCellAxes);
      }),
    );

    this.host.appendChild(bar);
    this.toolbarEl = bar;
    this.measureBtn = measureBtn;
    this.aoBtn = aoBtn;
    this.syncToolbar();
  }

  private syncToolbar(): void {
    if (!this.toolbarEl) return;
    this.toolbarEl.style.display = this.showToolbar ? "flex" : "none";
    if (this.measureBtn) {
      this.measureBtn.style.fontWeight = this.measureMode ? "700" : "400";
      this.measureBtn.setAttribute("aria-pressed", this.measureMode ? "true" : "false");
    }
    if (this.aoBtn) {
      this.aoBtn.style.fontWeight = this.ambientOcclusion ? "700" : "400";
      this.aoBtn.setAttribute("aria-pressed", this.ambientOcclusion ? "true" : "false");
    }
  }

  private ensureAxes(): void {
    if (!this.host || this.axesEl) return;
    const el = document.createElement("div");
    el.style.cssText =
      "position:absolute;left:8px;bottom:8px;width:56px;height:56px;pointer-events:none;z-index:2;display:none;";
    el.innerHTML = `
      <svg width="56" height="56" viewBox="-28 -28 56 56">
        <line id="ax" x1="0" y1="0" x2="18" y2="0" stroke="#e74c3c" stroke-width="2.5"/>
        <line id="ay" x1="0" y1="0" x2="0" y2="-18" stroke="#27ae60" stroke-width="2.5"/>
        <line id="az" x1="0" y1="0" x2="0" y2="0" stroke="#3498db" stroke-width="2.5"/>
        <text id="tx" x="20" y="4" font-size="9" fill="#e74c3c" font-family="sans-serif">x</text>
        <text id="ty" x="2" y="-20" font-size="9" fill="#27ae60" font-family="sans-serif">y</text>
        <text id="tz" x="2" y="2" font-size="9" fill="#3498db" font-family="sans-serif">z</text>
      </svg>`;
    this.host.appendChild(el);
    this.axesEl = el;
  }

  private ensureMovieLabels(): void {
    if (!this.host || this.labelsEl) return;
    const el = document.createElement("div");
    el.style.cssText =
      "position:absolute;inset:0;overflow:hidden;pointer-events:none;z-index:2;";
    this.host.appendChild(el);
    this.labelsEl = el;
  }

  private updateMovieLabels(): void {
    if (!this.labelsEl) return;
    if (!this.showMovieLabels) {
      this.labelsEl.style.display = "none";
      return;
    }
    this.labelsEl.style.display = "block";
    const movies = this.sceneList.allMovies().filter((m) => m.visible);
    while (this.labelsEl.childElementCount > movies.length) {
      this.labelsEl.lastElementChild?.remove();
    }
    while (this.labelsEl.childElementCount < movies.length) {
      const span = document.createElement("span");
      span.style.cssText =
        "position:absolute;transform:translate(-50%,-100%);padding:2px 6px;" +
        "font:11px/1.2 system-ui,sans-serif;color:#222;background:rgba(255,255,255,0.85);" +
        "border:1px solid rgba(0,0,0,0.15);border-radius:3px;white-space:nowrap;" +
        "box-shadow:0 1px 2px rgba(0,0,0,0.08);";
      this.labelsEl.appendChild(span);
    }
    const children = this.labelsEl.children;
    movies.forEach((movie, i) => {
      const el = children[i] as HTMLSpanElement;
      const frame = movie.currentFrame();
      if (!frame) {
        el.style.display = "none";
        return;
      }
      const b = structureLocalBounds(frame);
      const local: Vec3 = [
        0.5 * (b.min[0] + b.max[0]),
        b.max[1] + 0.6,
        0.5 * (b.min[2] + b.max[2]),
      ];
      const world = worldPosition(local, movie.origin);
      const p = this.camera.projectToPixel(world);
      if (!p.visible) {
        el.style.display = "none";
        return;
      }
      el.style.display = "block";
      el.style.left = `${p.x}px`;
      el.style.top = `${p.y}px`;
      const n = movie.frames.length;
      el.textContent = n > 1 ? `${movie.name} (${n})` : movie.name;
    });
  }

  private ensurePlaybackBar(): void {
    if (!this.host || this.playbackBar) return;
    const bar = document.createElement("div");
    bar.style.cssText =
      "display:none;position:absolute;left:8px;right:8px;bottom:8px;align-items:center;gap:6px;" +
      "padding:6px 10px;background:rgba(255,255,255,0.92);border:1px solid #bbb;border-radius:6px;" +
      "font:12px system-ui,sans-serif;box-sizing:border-box;user-select:none;z-index:3;" +
      "box-shadow:0 1px 4px rgba(0,0,0,0.12);";

    const btnStyle =
      "padding:4px 8px;cursor:pointer;border:1px solid #888;border-radius:3px;background:#fff;line-height:1;";

    const makeBtn = (label: string, title: string, onUp: () => void) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.title = title;
      b.style.cssText = btnStyle;
      b.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        try {
          b.setPointerCapture(ev.pointerId);
        } catch {
          /* ignore */
        }
      });
      b.addEventListener("pointerup", (ev) => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        ev.stopPropagation();
        try {
          b.releasePointerCapture(ev.pointerId);
        } catch {
          /* ignore */
        }
        onUp();
      });
      return b;
    };

    const prevBtn = makeBtn("⟨", "Previous frame", () => this.stepFrame(-1));
    const playBtn = makeBtn("Play", "Play / Stop (Space)", () => {
      if (this.playing) this.stop();
      else this.play();
    });
    playBtn.style.minWidth = "52px";
    const nextBtn = makeBtn("⟩", "Next frame", () => this.stepFrame(1));
    const loopBtn = makeBtn("Loop", "Toggle loop", () => {
      this.setLoop(!this.loopPlayback);
    });
    loopBtn.style.fontWeight = "700";
    loopBtn.setAttribute("aria-pressed", "true");

    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = "0";
    slider.max = "0";
    slider.value = "0";
    slider.step = "1";
    slider.style.cssText = "flex:1;min-width:80px;cursor:pointer;";
    slider.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    slider.addEventListener("input", () => {
      if (this.syncingSlider) return;
      const idx = parseInt(slider.value, 10) || 0;
      if (this.playing) this.stop();
      this.setFrame(idx);
    });

    const label = document.createElement("span");
    label.textContent = "0 / 0";
    label.style.cssText =
      "min-width:4.5em;text-align:right;font-variant-numeric:tabular-nums;color:#333;";

    bar.appendChild(prevBtn);
    bar.appendChild(playBtn);
    bar.appendChild(nextBtn);
    bar.appendChild(loopBtn);
    bar.appendChild(slider);
    bar.appendChild(label);
    bar.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    bar.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
      },
      { passive: false },
    );
    this.host.appendChild(bar);

    this.playbackBar = bar;
    this.playBtn = playBtn;
    this.loopBtn = loopBtn;
    this.slider = slider;
    this.frameLabel = label;

    // Space toggles play when pointer is over the viewer
    this.host.tabIndex = 0;
    this.host.addEventListener("keydown", (ev) => {
      if (!this.showPlayback) return;
      if (ev.code === "Space" || ev.key === " ") {
        ev.preventDefault();
        this.togglePlay();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        this.stepFrame(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        this.stepFrame(1);
      }
    });
  }

  private refreshPlaybackUi(): void {
    if (!this.playbackBar || !this.slider || !this.frameLabel || !this.playBtn) return;
    this.playbackBar.style.display = this.showPlayback ? "flex" : "none";
    const n = this.frameCount();
    const max = Math.max(0, n - 1);
    this.slider.max = String(max);
    this.playBtn.disabled = n <= 1;
    this.slider.disabled = n <= 1;
    this.syncPlaybackWidgets();
  }

  /** Update slider/label without rebuilding (safe during play). */
  private syncPlaybackWidgets(): void {
    if (!this.slider || !this.frameLabel || !this.playBtn) return;
    const n = this.frameCount();
    const max = Math.max(0, n - 1);
    const cur = Math.min(this.currentFrameIndex(), max);
    if (this.slider.max !== String(max)) this.slider.max = String(max);
    this.syncingSlider = true;
    try {
      if (this.slider.value !== String(cur)) this.slider.value = String(cur);
    } finally {
      this.syncingSlider = false;
    }
    this.frameLabel.textContent = `${cur + 1} / ${n}`;
    this.playBtn.textContent = this.playing ? "Stop" : "Play";
  }

  private updateAxesOverlay(): void {
    if (!this.axesEl || !this.showAxes) return;
    const { right, up } = this.camera.rotationBasis();
    const project = (vx: number, vy: number, vz: number): [number, number] => {
      const sx = vx * right[0] + vy * right[1] + vz * right[2];
      const sy = vx * up[0] + vy * up[1] + vz * up[2];
      return [sx * 18, -sy * 18];
    };
    const setLine = (id: string, v: Vec3) => {
      const line = this.axesEl!.querySelector(`#${id}`) as SVGLineElement | null;
      const [x2, y2] = project(v[0], v[1], v[2]);
      if (line) {
        line.setAttribute("x2", String(x2));
        line.setAttribute("y2", String(y2));
      }
    };
    const setText = (id: string, v: Vec3) => {
      const t = this.axesEl!.querySelector(`#${id}`) as SVGTextElement | null;
      const [x, y] = project(v[0], v[1], v[2]);
      if (t) {
        t.setAttribute("x", String(x * 1.15));
        t.setAttribute("y", String(y * 1.15 + 3));
      }
    };
    setLine("ax", [1, 0, 0]);
    setLine("ay", [0, 1, 0]);
    setLine("az", [0, 0, 1]);
    setText("tx", [1, 0, 0]);
    setText("ty", [0, 1, 0]);
    setText("tz", [0, 0, 1]);
  }

  private setHud(text: string | null): void {
    if (!this.hud) return;
    if (!text) {
      this.hud.style.display = "none";
      this.hud.textContent = "";
      return;
    }
    this.hud.style.display = "block";
    this.hud.textContent = text;
  }

  private scheduleRebuild(): void {
    if (!this.initialized) {
      void this.initPromise.then(() => {
        this.rebuildGpu();
        this.renderer.invalidateAmbientOcclusion();
        this.scheduleAOPrebake();
        this.needsRender = true;
      });
      return;
    }
    this.rebuildGpu();
    this.renderer.invalidateAmbientOcclusion();
    this.scheduleAOPrebake();
    this.needsRender = true;
  }

  /**
   * Bake the AO of the frames following the current one in the background,
   * one frame at a time, as far as the cache reaches. Safe to call often: a
   * running pass restarts from the then-current frame.
   */
  private scheduleAOPrebake(): void {
    if (!this.initialized || !this.ambientOcclusion) return;
    if (this.aoPrebakeRunning) {
      this.aoPrebakeAgain = true;
      return;
    }
    this.aoPrebakeRunning = true;
    void this.runAOPrebake().finally(() => {
      this.aoPrebakeRunning = false;
    });
  }

  private async runAOPrebake(): Promise<void> {
    do {
      this.aoPrebakeAgain = false;
      // Let the frame on screen render (and bake) first.
      await new Promise<void>((r) => requestAnimationFrame(() => r()));
      if (this.destroyed || !this.ambientOcclusion) return;
      const n = this.frameCount();
      if (n <= 1) continue;
      const count = Math.min(n, this.renderer.ambientOcclusionCacheCapacity());
      const start = this.currentFrameIndex();
      // The frames from the current one on go to the GPU ...
      let k = 0;
      for (; k < count && !this.aoPrebakeAgain; k++) {
        const frame = (start + k) % n;
        if (this.renderer.touchAmbientOcclusionFrame(frame)) continue;
        // Atoms are collected and baked in one go, so the atlas always
        // matches the scene state the cache currently stands for.
        if (!this.renderer.prebakeAmbientOcclusion(frame, () => this.aoAtomsForFrame(frame))) {
          break;
        }
        await this.renderer.gpuIdle();
        if (this.destroyed || !this.ambientOcclusion) return;
      }
      // ... and the ones after those, as far as they fit, to main memory.
      if (k < count) continue;
      const total = Math.min(n, count + this.renderer.ambientOcclusionMemoryCapacity());
      for (; k < total && !this.aoPrebakeAgain; k++) {
        const frame = (start + k) % n;
        if (this.renderer.ambientOcclusionFrameTier(frame) !== null) continue;
        if (!this.renderer.prebakeAmbientOcclusionToMemory(frame, () => this.aoAtomsForFrame(frame))) {
          break;
        }
        await this.renderer.gpuIdle();
        if (this.destroyed || !this.ambientOcclusion) return;
      }
    } while (this.aoPrebakeAgain);
  }

  /**
   * The spheres that receive AO at a given frame, in the order rebuildGpu
   * emits them (the atlas is indexed by that order).
   */
  private aoAtomsForFrame(frameIndex: number): AOBakeAtoms[] {
    const out: AOBakeAtoms[] = [];
    const draw = this.resolveDrawStyle();
    const highlighted = this.highlightedAtomKeys();
    let index = 0; // movieIndex and structureIndex advance together
    for (const row of this.sceneList.selectedRenderStructures(frameIndex)) {
      for (const { movie, structure: s } of row) {
        const replicaList = s.cell
          ? [...iterReplicaIndices(s.replicas)]
          : ([[0, 0, 0]] as [number, number, number][]);
        for (const [ri, rj, rk] of replicaList) {
          const lat = s.cell
            ? latticeTranslation(s.cell, ri, rj, rk)
            : ([0, 0, 0] as Vec3);
          s.atoms.forEach((a, atomIndex) => {
            if (this.isAtomHidden(a)) return;
            const radius = this.atomSphereRadius(
              a,
              highlighted.has(`${index}:${index}:${atomIndex}`),
              draw,
            );
            if (radius <= 0) return;
            out.push({
              position: worldPosition(add(a.position, lat), movie.origin),
              radius,
            });
          });
        }
        index++;
      }
    }
    return out;
  }

  private isAtomHidden(a: Structure["atoms"][number]): boolean {
    return !!a.hidden || (this.hideHydrogens && a.element === "H");
  }

  /** Sphere/stick sizes implied by the current style (py3Dmol semantics). */
  private resolveDrawStyle(): DrawStyle {
    const { sphere, stick, vdw, licorice } = this.style;
    const draw: DrawStyle = {
      sphereScale: 1,
      sphereRadius: null,
      covalent: false,
      drawSpheres: false,
      bondRadius: 0.25,
      drawBonds: false,
      licorice: false,
    };
    if (vdw) {
      draw.drawSpheres = true;
      if (typeof vdw === "object" && vdw.scale != null) draw.sphereScale = vdw.scale;
    } else if (licorice) {
      draw.drawBonds = true;
      if (typeof licorice === "object" && licorice.radius != null) {
        draw.bondRadius = licorice.radius;
      }
    } else {
      if (sphere) {
        draw.drawSpheres = true;
        if (typeof sphere === "object") {
          if (sphere.scale != null) draw.sphereScale = sphere.scale;
          if (sphere.radius != null) draw.sphereRadius = sphere.radius;
          draw.covalent = sphere.radii === "covalent";
        }
      }
      if (stick) {
        draw.drawBonds = true;
        if (typeof stick === "object" && stick.radius != null) draw.bondRadius = stick.radius;
      }
    }
    draw.licorice = draw.drawBonds && !draw.drawSpheres;
    return draw;
  }

  /** Radius of the sphere drawn for an atom; 0 if the style draws none. */
  private atomSphereRadius(
    a: Structure["atoms"][number],
    highlighted: boolean,
    draw: DrawStyle,
  ): number {
    const grow = highlighted ? 1.35 : 1;
    // Sticks only: the sphere just rounds off the joints and ends of the bonds.
    if (draw.licorice) return draw.bondRadius * JOINT_SPHERE_SCALE * grow;
    if (!draw.drawSpheres) return 0;
    if (a.radius != null) return Math.max(a.radius, 0.05) * grow;
    const el = getElement(a.element);
    const radius =
      draw.sphereRadius ?? (draw.covalent ? el.covalent : el.vdw) * draw.sphereScale;
    // A ball must not be thinner than its sticks, or the flat cylinder ends
    // stick out past it.
    const min = draw.drawBonds ? draw.bondRadius * JOINT_SPHERE_SCALE : 0.05;
    return Math.max(radius, min) * grow;
  }

  /** Keys (movie:structure:atom) of the atoms drawn highlighted. */
  private highlightedAtomKeys(): Set<string> {
    const picks = this.measurePair
      ? this.measurePair
      : this.measureAnchor
        ? [this.measureAnchor]
        : this.lastPicked
          ? [this.lastPicked]
          : [];
    return new Set(
      picks.map((p) => `${p.movieIndex}:${p.structureIndex}:${p.atomIndex}`),
    );
  }

  private computeBounds(options: { allFrames?: boolean } = {}): BoundingBox {
    const allFrames = options.allFrames ?? false;
    const box = emptyBox();

    if (allFrames) {
      for (const movie of this.sceneList.allMovies()) {
        if (!movie.visible) continue;
        const o = movie.origin;
        for (const structure of movie.frames) {
          this.expandBoundsForStructure(box, structure, o);
        }
      }
    } else {
      for (const row of this.sceneList.selectedRenderStructures()) {
        for (const { movie, structure } of row) {
          this.expandBoundsForStructure(box, structure, movie.origin);
        }
      }
    }

    if (!Number.isFinite(box.min[0])) {
      expandBox(box, [0, 0, 0], 5);
    }
    return box;
  }

  private expandBoundsForStructure(
    box: BoundingBox,
    structure: Structure,
    origin: Vec3,
  ): void {
    const replicas = structure.cell
      ? [...iterReplicaIndices(structure.replicas)]
      : ([[0, 0, 0]] as [number, number, number][]);
    for (const [ri, rj, rk] of replicas) {
      const lat = structure.cell
        ? latticeTranslation(structure.cell, ri, rj, rk)
        : ([0, 0, 0] as Vec3);
      for (const a of structure.atoms) {
        if (a.hidden || (this.hideHydrogens && a.element === "H")) continue;
        const el = getElement(a.element);
        expandBox(
          box,
          worldPosition(add(a.position, lat), origin),
          a.radius ?? el.vdw * 0.3,
        );
      }
    }
    if (structure.cell) {
      const { corners } = unitCellReplicaFrame(
        structure.cell,
        structure.replicas,
      );
      for (const c of corners) {
        expandBox(box, worldPosition(c, origin), 0);
      }
    }
  }

  private rebuildGpu(): void {
    const atoms: AtomInstanceCPU[] = [];
    const bonds: BondInstanceCPU[] = [];
    const isosurfaces: IsoSurfaceCPU[] = [];
    this.pickables = [];

    // Sphere sizes come from the helpers aoAtomsForFrame also uses: the AO
    // atlas of a frame must be baked from exactly the spheres drawn here.
    const draw = this.resolveDrawStyle();
    const { bondRadius, drawBonds, licorice } = draw;

    let movieIndex = 0;
    let structureIndex = 0;

    const highlightKey = (m: number, s: number, a: number) => `${m}:${s}:${a}`;
    const highlighted = this.highlightedAtomKeys();

    for (const row of this.sceneList.selectedRenderStructures()) {
      for (const { movie, structure: s } of row) {
        const o = movie.origin;
        const hidden = new Set<number>();
        for (let atomIndex = 0; atomIndex < s.atoms.length; atomIndex++) {
          if (this.isAtomHidden(s.atoms[atomIndex])) hidden.add(atomIndex);
        }
        const replicaList = s.cell
          ? [...iterReplicaIndices(s.replicas)]
          : ([[0, 0, 0]] as [number, number, number][]);

        for (const [ri, rj, rk] of replicaList) {
          const lat = s.cell
            ? latticeTranslation(s.cell, ri, rj, rk)
            : ([0, 0, 0] as Vec3);

          s.atoms.forEach((a, atomIndex) => {
            if (hidden.has(atomIndex)) return;
            const pos = worldPosition(add(a.position, lat), o);
            const isHi = highlighted.has(
              highlightKey(movieIndex, structureIndex, atomIndex),
            );
            const radius = this.atomSphereRadius(a, isHi, draw);
            if (radius > 0) {
              atoms.push({
                position: pos,
                color: isHi
                  ? [1, 0.85, 0.15]
                  : (a.color ?? elementColor(a.element, this.colorScheme)),
                radius,
              });
            }
            // All replicas are pickable (same atomIndex; world position differs)
            if (radius > 0) {
              this.pickables.push({
                position: pos,
                radius,
                element: a.element,
                label: a.label,
                movieIndex,
                structureIndex,
                atomIndex,
              });
            }
          });

          if (drawBonds || licorice) {
            for (const b of s.bonds) {
              if (hidden.has(b.i) || hidden.has(b.j)) continue;
              const ai = s.atoms[b.i];
              const ajLocal = bondEndpointJ(s, b);
              const p1 = worldPosition(add(ai.position, lat), o);
              const p2 = worldPosition(add(ajLocal, lat), o);
              const aj = s.atoms[b.j];
              const c1 = ai.color ?? elementColor(ai.element, this.colorScheme);
              const c2 = aj.color ?? elementColor(aj.element, this.colorScheme);
              const mid: Vec3 = [
                0.5 * (p1[0] + p2[0]),
                0.5 * (p1[1] + p2[1]),
                0.5 * (p1[2] + p2[2]),
              ];
              bonds.push({
                p1,
                p2: mid,
                c1,
                c2: c1,
                radius: bondRadius,
              });
              bonds.push({
                p1: mid,
                p2,
                c1: c2,
                c2,
                radius: bondRadius,
              });
            }
          }
        }

        if (this.showUnitCell && s.cell) {
          // iRASPA Crystal::renderUnitCell* over replica range
          const { corners, edges } = unitCellReplicaFrame(
            s.cell,
            s.replicas,
          );
          const cellColor: [number, number, number] = [1, 1, 1];
          const r = unitCellFrameRadius(s.cell, this.unitCellScaleFactor);
          for (const [p1, p2] of edges) {
            bonds.push({
              p1: worldPosition(p1, o),
              p2: worldPosition(p2, o),
              c1: cellColor,
              c2: cellColor,
              radius: r,
              receiveAO: false,
            });
          }
          for (const c of corners) {
            atoms.push({
              position: worldPosition(c, o),
              color: cellColor,
              radius: r * JOINT_SPHERE_SCALE,
              receiveAO: false,
            });
          }
        }

        if (this.showCellAxes && s.cell) {
          const origin = worldPosition([0, 0, 0], o);
          const axes: { v: Vec3; color: [number, number, number] }[] = [
            { v: s.cell.a, color: [0.9, 0.2, 0.15] },
            { v: s.cell.b, color: [0.2, 0.75, 0.25] },
            { v: s.cell.c, color: [0.2, 0.45, 0.95] },
          ];
          const shaftR = 0.07;
          // Same radius as the shafts: the spheres only round off the ends.
          const tipR = shaftR * JOINT_SPHERE_SCALE;
          for (const ax of axes) {
            const tip = worldPosition(ax.v, o);
            bonds.push({
              p1: origin,
              p2: tip,
              c1: ax.color,
              c2: ax.color,
              radius: shaftR,
              receiveAO: false,
            });
            atoms.push({
              position: tip,
              color: ax.color,
              radius: tipR,
              receiveAO: false,
            });
          }
          atoms.push({
            position: origin,
            color: [0.15, 0.15, 0.15],
            radius: tipR,
            receiveAO: false,
          });
        }

        if (s.volume && s.isosurface?.visible !== false) {
          const iso = s.isosurface ?? {
            visible: true,
            isolevel: s.volume.average,
            opacity: 1,
            colorFront: [1, 1, 1] as [number, number, number],
            colorBack: [1, 1, 1] as [number, number, number],
          };
          const cacheKey = this.isoMeshKey(s, iso.isolevel);
          let mesh = this.isoMeshCache.get(cacheKey);
          if (!mesh) {
            // Immediate CPU mesh; GPU histo-pyramid upgrades asynchronously
            mesh = computeIsosurface(
              s.volume.dimensions,
              s.volume.values,
              iso.isolevel,
            );
            this.isoMeshCache.set(cacheKey, mesh);
            void this.upgradeIsoMeshGpu(
              cacheKey,
              s.volume.dimensions,
              s.volume.values,
              iso.isolevel,
            );
          }
          if (mesh.vertexCount > 0) {
            const cell = s.volume.cell;
            isosurfaces.push({
              interleaved: mesh.interleaved,
              vertexCount: mesh.vertexCount,
              instances: replicaList,
              cellMatrix: cellMatrixWithOrigin(cell, o),
              opacity: iso.opacity,
              colorFront: iso.colorFront,
              colorBack: iso.colorBack,
              hdr: true,
              hdrExposure: 2.0,
            });
          }
        }

        movieIndex++;
        structureIndex++;
      }
    }

    if (this.measurePair) {
      const [a, b] = this.measurePair;
      const yellow: [number, number, number] = [1, 0.85, 0.1];
      bonds.push({
        p1: a.position,
        p2: b.position,
        c1: yellow,
        c2: yellow,
        radius: 0.08,
      });
    }

    this.renderer.setAtoms(atoms);
    this.renderer.setBonds(bonds);
    this.camera.setSceneBounds(this.computeBounds());
    this.renderer.setIsosurfaces(isosurfaces);
  }

  private isoMeshKey(
    s: Structure,
    isolevel: number,
  ): string {
    const v = s.volume!;
    return `${v.dimensions.join("x")}:${isolevel.toPrecision(8)}:${v.values.length}:${v.min}:${v.max}`;
  }

  private async upgradeIsoMeshGpu(
    cacheKey: string,
    dims: [number, number, number],
    values: Float32Array,
    isolevel: number,
  ): Promise<void> {
    const baker = this.renderer.getIsosurfaceBaker();
    if (!baker) return;
    const token = ++this.isoRemeshToken;
    try {
      const mesh = await baker.compute(dims, values, isolevel);
      if (token !== this.isoRemeshToken) return;
      if (!this.isoMeshCache.has(cacheKey)) return;
      // GPU histo-pyramid can still report a triangle count while writing an
      // all-zero vertex buffer; never replace a good CPU mesh with that.
      if (!isosurfaceMeshHasExtent(mesh)) return;
      this.isoMeshCache.set(cacheKey, mesh);
      this.scheduleRebuild();
    } catch {
      /* CPU mesh already cached */
    }
  }

  private pickAt(x: number, y: number): PickedAtom | null {
    const { origin, direction } = this.camera.rayFromPixel(x, y);
    const dir = normalize(direction);
    let bestT = Infinity;
    let best: PickableAtom | null = null;
    for (const a of this.pickables) {
      const t = raySphereHit(origin, dir, a.position, a.radius);
      if (t != null && t < bestT) {
        bestT = t;
        best = a;
      }
    }
    if (!best) return null;
    return {
      element: best.element,
      label: best.label,
      position: best.position,
      movieIndex: best.movieIndex,
      structureIndex: best.structureIndex,
      atomIndex: best.atomIndex,
    };
  }

  private handlePick(picked: PickedAtom | null): void {
    if (this.measureMode) {
      if (!picked) return;
      if (!this.measureAnchor) {
        this.measureAnchor = picked;
        this.measurePair = null;
        this.setHud(`Measure: ${picked.element} selected — click second atom`);
        this.scheduleRebuild();
        return;
      }
      const d = distance(this.measureAnchor.position, picked.position);
      this.measurePair = [this.measureAnchor, picked];
      this.setHud(
        `Distance ${this.measureAnchor.element}–${picked.element}: ${d.toFixed(3)} Å`,
      );
      this.measureAnchor = null;
      this.scheduleRebuild();
      return;
    }

    if (picked) {
      const xyz = picked.position.map((v) => v.toFixed(3)).join(", ");
      let frac = "";
      const movies = this.sceneList.allMovies();
      const movie = movies[picked.movieIndex];
      const frame = movie?.currentFrame();
      if (frame?.cell && movie) {
        const local = sub(picked.position, movie.origin);
        const f = cartesianToFractional(frame.cell, local);
        frac = `  frac [${f.map((v) => v.toFixed(4)).join(", ")}]`;
      }
      this.setHud(
        `${picked.element}${picked.label ? " (" + picked.label + ")" : ""}  movie ${picked.movieIndex}  [${xyz}] Å${frac}`,
      );
    } else {
      this.setHud(null);
    }
    this.lastPicked = picked;
    this.scheduleRebuild();
    this.onAtomPicked?.(picked);
  }

  private bindInput(): void {
    const canvas = this.canvas;
    canvas.addEventListener("pointerdown", (ev) => {
      canvas.setPointerCapture(ev.pointerId);
      this.pointerDown = { x: ev.offsetX, y: ev.offsetY };
      if (ev.button === 1 || ev.button === 2 || ev.shiftKey) {
        this.camera.beginPan(ev.offsetX, ev.offsetY);
      } else {
        this.camera.beginRotate(ev.offsetX, ev.offsetY);
      }
      this.needsRender = true;
    });
    canvas.addEventListener("pointermove", (ev) => {
      this.camera.drag(ev.offsetX, ev.offsetY);
      this.needsRender = true;
    });
    canvas.addEventListener("pointerup", (ev) => {
      const down = this.pointerDown;
      this.pointerDown = null;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch {
        /* ignore */
      }
      this.camera.endDrag();
      this.needsRender = true;
      if (!down) return;
      const dx = ev.offsetX - down.x;
      const dy = ev.offsetY - down.y;
      if (dx * dx + dy * dy > 25) return;
      this.handlePick(this.pickAt(ev.offsetX, ev.offsetY));
    });
    canvas.addEventListener("pointercancel", (ev) => {
      this.pointerDown = null;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch {
        /* ignore */
      }
      this.camera.endDrag();
    });
    canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        this.camera.zoom(ev.deltaY);
        this.needsRender = true;
      },
      { passive: false },
    );
    canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

    window.addEventListener("resize", () => {
      this.camera.setViewport(canvas.clientWidth, canvas.clientHeight);
      this.needsRender = true;
    });
  }

  private loop = (): void => {
    this.raf = requestAnimationFrame(this.loop);
    if (!this.needsRender) return;
    this.needsRender = false;
    const { mvp, view, projection } = this.camera.viewProjectionMatrix();
    this.renderer.render(
      mvp,
      view,
      projection,
      this.camera.orthographic,
      this.camera.eyePosition(),
    );
    this.updateAxesOverlay();
    this.updateMovieLabels();
  };

  destroy(): void {
    this.destroyed = true;
    this.stop();
    cancelAnimationFrame(this.raf);
    this.hud?.remove();
    this.axesEl?.remove();
    this.labelsEl?.remove();
    this.toolbarEl?.remove();
    this.playbackBar?.remove();
  }
}

function triggerDownload(href: string, filename: string): void {
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  if (href.startsWith("blob:")) {
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  }
}

export function createViewer(
  element?: HTMLElement | string,
  options?: ViewerOptions,
): Viewer {
  return new Viewer(element, options);
}

export type { BoundingBox };
export { boxCenter, structureLocalBounds };
// re-export hierarchy
export { Movie, Scene, SceneList, arrangeCollage };
