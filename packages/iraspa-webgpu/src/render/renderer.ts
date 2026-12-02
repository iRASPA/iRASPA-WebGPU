import { createCappedCylinderMesh, type MeshData } from "../geometry/meshes";
import type { Mat4 } from "../math/mat4";
import { GpuIsosurfaceBaker } from "../geometry/histopyramid-mc";
import {
  AmbientOcclusionBaker,
  type AOQuality,
  type AOAtlasData,
  type AOBakeAtoms,
  type AOResources,
  aoAtlasBytes,
} from "./ambient-occlusion";
import { ISO_SHADER_WGSL } from "./iso-shaders";
import { ATOM_SHADER_WGSL, BOND_SHADER_WGSL } from "./shaders";

const FRAME_SIZE = 256; // bytes: mvp+view+lights+bondHDR+projection
const AO_PARAMS_SIZE = 256;
/** Sides of the bond cylinder mesh. */
const BOND_CYLINDER_SLICES = 32;
/**
 * Radius factor for a sphere that joins cylinders of the same nominal radius
 * (licorice atoms, unit-cell corners). The cylinder is a polygon inscribed in
 * that radius, so an exact sphere would stick out through its flat sides and
 * show as a bead; scaled by this factor it just touches them from inside.
 */
export const JOINT_SPHERE_SCALE = Math.cos(Math.PI / BOND_CYLINDER_SLICES);
/** Default GPU memory budget for cached per-frame AO atlases. */
const AO_CACHE_BUDGET_BYTES = 256 * 1024 * 1024;
/** Default main-memory budget for the atlases that left the GPU cache. */
const AO_MEMORY_BUDGET_BYTES = 512 * 1024 * 1024;
const ISO_UNIFORM_SIZE = 256;
/**
 * Sample counts a WebGPU render pipeline can have: the specification allows
 * 1 (off) and 4 only, whatever the hardware could do.
 */
const SAMPLE_COUNTS = [1, 4] as const;

interface PipelineSet {
  atom: GPURenderPipeline;
  bond: GPURenderPipeline;
  isoOpaque: GPURenderPipeline;
  isoTransparentFront: GPURenderPipeline;
  isoTransparentBack: GPURenderPipeline;
}
const ATOM_STRIDE = 48; // 3 * vec4f
const BOND_STRIDE = 80; // 5 * vec4f
const ISO_INSTANCE_STRIDE = 16; // vec4f

export interface AtomInstanceCPU {
  position: [number, number, number];
  color: [number, number, number];
  radius: number;
  /**
   * When false, skip AO atlas sample and use QT unit-cell Lambert shading.
   * Decorative overlays (unit cell, axes) must be appended after real atoms.
   */
  receiveAO?: boolean;
}

export interface BondInstanceCPU {
  p1: [number, number, number];
  p2: [number, number, number];
  c1: [number, number, number];
  c2: [number, number, number];
  radius: number;
  /** When false, use QT unit-cell Lambert (no ambient/specular frame lighting). */
  receiveAO?: boolean;
}

/** One isosurface mesh + replica instances (fractional translations). */
export interface IsoSurfaceCPU {
  /** Interleaved pos.xyz + normal.xyz */
  interleaved: Float32Array;
  vertexCount: number;
  /** Fractional replica offsets [ri,rj,rk] */
  instances: [number, number, number][];
  /** Column-major 4×4: columns a,b,c; translation = movie/volume origin */
  cellMatrix: Float32Array;
  opacity: number;
  colorFront: [number, number, number];
  colorBack: [number, number, number];
  hdr?: boolean;
  hdrExposure?: number;
}

interface MeshGPU {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

interface IsoGPU {
  vertexBuffer: GPUBuffer;
  vertexCount: number;
  instanceBuffer: GPUBuffer;
  instanceCount: number;
  uniformBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
  opacity: number;
}

function createMeshBuffers(device: GPUDevice, mesh: MeshData): MeshGPU {
  const vertexCount = mesh.positions.length / 3;
  const interleaved = new Float32Array(vertexCount * 6);
  for (let i = 0; i < vertexCount; i++) {
    interleaved[i * 6 + 0] = mesh.positions[i * 3 + 0];
    interleaved[i * 6 + 1] = mesh.positions[i * 3 + 1];
    interleaved[i * 6 + 2] = mesh.positions[i * 3 + 2];
    interleaved[i * 6 + 3] = mesh.normals[i * 3 + 0];
    interleaved[i * 6 + 4] = mesh.normals[i * 3 + 1];
    interleaved[i * 6 + 5] = mesh.normals[i * 3 + 2];
  }

  const vertexBuffer = device.createBuffer({
    size: interleaved.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertexBuffer, 0, interleaved);

  const indexBuffer = device.createBuffer({
    size: mesh.indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(indexBuffer, 0, mesh.indices);

  return { vertexBuffer, indexBuffer, indexCount: mesh.indices.length };
}

export class WebGPURenderer {
  readonly canvas: HTMLCanvasElement;
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private format!: GPUTextureFormat;
  private depthTexture!: GPUTexture;
  private frameBuffer!: GPUBuffer;
  private aoParamsBuffer!: GPUBuffer;
  private atomStorage!: GPUBuffer;
  private bondStorage!: GPUBuffer;
  private atomBindGroup!: GPUBindGroup;
  private bondBindGroup!: GPUBindGroup;
  /** The pipelines for each sample count (a pipeline is tied to one). */
  private pipelines = new Map<number, PipelineSet>();
  /** Samples per pixel: 1 = no multisampling. */
  private sampleCount = 1;
  /** Multisampled colour target, resolved into the canvas (null when off). */
  private msaaTexture: GPUTexture | null = null;
  /** Sample count the depth and colour targets were created with. */
  private targetSampleCount = 0;
  private isoBindGroupLayout!: GPUBindGroupLayout;
  private cylinder!: MeshGPU;
  /** Unit quad [-1,1]² for impostor spheres (iRASPA). */
  private impostorQuad!: GPUBuffer;
  private isoSurfaces: IsoGPU[] = [];
  private atomCount = 0;
  private bondCount = 0;
  private atomCapacity = 0;
  private bondCapacity = 0;
  background: [number, number, number, number] = [1, 1, 1, 1];
  private lightAmbient = 0.25;
  private lightDiffuse = 0.85;
  private lightSpecular = 0.25;
  private atomHue = 1;
  private atomSaturation = 1;
  private atomValue = 1;
  /** iRASPA atomHDR / atomHDRExposure (default style on @ 1.5) */
  private atomHDR = true;
  private atomHDRExposure = 1.5;
  private bondHDR = true;
  private bondHDRExposure = 1.5;
  private ready = false;

  private aoBaker: AmbientOcclusionBaker | null = null;
  private aoResources: AOResources | null = null;
  private isoBaker: GpuIsosurfaceBaker | null = null;
  private aoEnabled = false;
  private aoQuality: AOQuality = "medium";
  private lastAtoms: AtomInstanceCPU[] = [];
  private aoDirty = true;
  /**
   * AO atlases are cached in two tiers, both keyed by frame and both in
   * least → most recently used order:
   * - aoCache: textures on the GPU, the frames around the one on screen.
   *   Showing one of them only binds another texture.
   * - aoMemory: copies in main memory of frames that left the GPU cache.
   *   Showing one of them uploads it, which is much cheaper than baking.
   */
  private aoCache = new Map<number, AOResources>();
  private aoMemory = new Map<number, AOAtlasData>();
  /** Atlases being copied to main memory; their textures are still alive. */
  private aoReading = new Map<number, AOResources>();
  /** Raised on every invalidation, so that a copy that finishes late is dropped. */
  private aoGeneration = 0;
  /** Max frames on the GPU; null = derive from AO_CACHE_BUDGET_BYTES. */
  private aoCacheLimit: number | null = null;
  /** Max frames in main memory; null = derive from AO_MEMORY_BUDGET_BYTES. */
  private aoMemoryLimit: number | null = null;
  private aoFrameKey = 0;

  /**
   * Drop every baked AO atlas. Call when anything other than the frame index
   * changes the atoms (structure, style, replicas, visibility, quality).
   */
  invalidateAmbientOcclusion(): void {
    this.aoDirty = true;
    this.aoGeneration++;
    this.aoMemory.clear();
    // A texture can be in both maps (taken back while it was being copied).
    const textures = new Set<GPUTexture>();
    for (const res of this.aoCache.values()) textures.add(res.texture);
    for (const res of this.aoReading.values()) textures.add(res.texture);
    this.aoCache.clear();
    this.aoReading.clear();
    if (textures.size === 0) return;
    for (const texture of textures) texture.destroy();
    // An atlas implies init() has run, so the pipelines exist.
    this.aoResources = this.aoBaker!.disabledResources();
    this.writeAOParams();
    this.rebuildBindGroups();
  }

  /** Select which cached atlas belongs to the atoms being drawn (the movie frame index). */
  setAmbientOcclusionFrame(key: number): void {
    if (key === this.aoFrameKey) return;
    this.aoFrameKey = key;
    this.aoDirty = true;
  }

  /**
   * Limit the AO cache to a number of frames on the GPU and, optionally, in
   * main memory; null = automatic (memory budget), undefined = unchanged.
   */
  setAmbientOcclusionCacheSize(frames: number | null, memoryFrames?: number | null): void {
    this.aoCacheLimit = frames == null ? null : Math.max(1, Math.floor(frames));
    if (memoryFrames !== undefined) {
      this.aoMemoryLimit = memoryFrames == null ? null : Math.max(0, Math.floor(memoryFrames));
    }
    this.evictAmbientOcclusion(this.ambientOcclusionCacheCapacity(), this.aoResources);
    this.trimAmbientOcclusionMemory();
  }

  /** How many frames the GPU tier of the AO cache holds for the current atom count. */
  ambientOcclusionCacheCapacity(): number {
    if (this.aoCacheLimit != null) return this.aoCacheLimit;
    return Math.max(
      1,
      Math.floor(AO_CACHE_BUDGET_BYTES / aoAtlasBytes(this.lastAtoms.length)),
    );
  }

  /** How many frames the main-memory tier of the AO cache holds. */
  ambientOcclusionMemoryCapacity(): number {
    if (this.aoMemoryLimit != null) return this.aoMemoryLimit;
    return Math.floor(AO_MEMORY_BUDGET_BYTES / aoAtlasBytes(this.lastAtoms.length));
  }

  /** Where the atlas of a frame is: on the GPU, in main memory, or nowhere (null). */
  ambientOcclusionFrameTier(key: number): "gpu" | "memory" | null {
    if (this.aoCache.has(key)) return "gpu";
    if (this.aoMemory.has(key) || this.aoReading.has(key)) return "memory";
    return null;
  }

  /** True if the frame is on the GPU; also marks it as recently used. */
  touchAmbientOcclusionFrame(key: number): boolean {
    const res = this.aoCache.get(key);
    if (!res) return false;
    this.aoCache.delete(key);
    this.aoCache.set(key, res);
    return true;
  }

  /**
   * Get a frame that is not on screen ready on the GPU: from main memory if
   * it is there, otherwise by baking it. The least recently used frames move
   * to main memory to make room. Returns false if the frame is not there.
   */
  prebakeAmbientOcclusion(key: number, atoms: () => AOBakeAtoms[]): boolean {
    if (!this.ready || !this.aoBaker || !this.aoEnabled) return false;
    if (this.touchAmbientOcclusionFrame(key)) return true;
    return this.loadIntoCache(key, atoms, this.aoResources).enabled;
  }

  /**
   * Bake a frame that is not on screen straight into main memory, leaving the
   * GPU tier as it is (for frames beyond what the GPU tier holds). Returns
   * false if nothing was baked.
   */
  prebakeAmbientOcclusionToMemory(key: number, atoms: () => AOBakeAtoms[]): boolean {
    if (!this.ready || !this.aoBaker || !this.aoEnabled) return false;
    if (this.ambientOcclusionFrameTier(key) !== null) return false;
    if (this.ambientOcclusionMemoryCapacity() < 1) return false;
    const res = this.bake(atoms());
    if (!res.enabled) return false;
    this.moveToMemory(key, res);
    return true;
  }

  /** Resolves once the GPU has finished the work submitted so far. */
  gpuIdle(): Promise<void> {
    return this.device.queue.onSubmittedWorkDone();
  }

  /**
   * Take least recently used atlases off the GPU until at most `keep` remain.
   * They are kept in main memory.
   */
  private evictAmbientOcclusion(keep: number, protect: AOResources | null): void {
    for (const [key, res] of this.aoCache) {
      if (this.aoCache.size <= keep) break;
      if (res === protect) continue;
      this.aoCache.delete(key);
      this.moveToMemory(key, res);
    }
  }

  /** Free the texture of an atlas that is no longer in the GPU tier, keeping a copy in main memory. */
  private moveToMemory(key: number, res: AOResources): void {
    const capacity = this.ambientOcclusionMemoryCapacity();
    if (capacity < 1 || this.aoMemory.has(key)) {
      res.texture.destroy();
      return;
    }
    if (this.aoReading.has(key)) return; // being copied already, by an earlier eviction
    const generation = this.aoGeneration;
    this.aoReading.set(key, res);
    void this.aoBaker!
      .read(res)
      .then((atlas) => {
        if (generation !== this.aoGeneration) return; // invalidated: the texture is gone
        this.aoReading.delete(key);
        this.aoMemory.set(key, atlas);
        this.trimAmbientOcclusionMemory();
        // Unless the frame was needed again meanwhile and taken back.
        if (this.aoCache.get(key) !== res) res.texture.destroy();
      })
      .catch((err) => {
        if (generation !== this.aoGeneration) return;
        console.warn("AO atlas could not be kept in main memory", err);
        this.aoReading.delete(key);
        if (this.aoCache.get(key) !== res) res.texture.destroy();
      });
  }

  private trimAmbientOcclusionMemory(): void {
    const capacity = this.ambientOcclusionMemoryCapacity();
    for (const key of this.aoMemory.keys()) {
      if (this.aoMemory.size <= capacity) break;
      this.aoMemory.delete(key);
    }
  }

  private bake(atoms: AOBakeAtoms[]): AOResources {
    try {
      return this.aoBaker!.bake(atoms, this.aoQuality);
    } catch (err) {
      console.error("AO bake failed", err);
      return this.aoBaker!.disabledResources();
    }
  }

  /**
   * Put the atlas of a frame that is not on the GPU there: the texture that
   * is still being copied to main memory, the copy in main memory, or a new
   * bake, in that order.
   */
  private loadIntoCache(
    key: number,
    atoms: () => AOBakeAtoms[],
    protect: AOResources | null,
  ): AOResources {
    let res = this.aoReading.get(key);
    if (!res) {
      const atlas = this.aoMemory.get(key);
      if (atlas) {
        // Stays in main memory too: leaving the GPU again then costs nothing.
        this.aoMemory.delete(key);
        this.aoMemory.set(key, atlas);
        res = this.aoBaker!.upload(atlas);
      } else {
        res = this.bake(atoms());
      }
    }
    if (res.enabled) {
      this.evictAmbientOcclusion(this.ambientOcclusionCacheCapacity() - 1, protect);
      this.aoCache.set(key, res);
    }
    return res;
  }

  /** iRASPA-QT OpenCL histo-pyramid MC on WebGPU (null if init failed). */
  getIsosurfaceBaker(): GpuIsosurfaceBaker | null {
    return this.isoBaker;
  }

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error(
        "WebGPU is not available in this browser. Use Chrome/Edge 113+ or Safari 18+ with WebGPU enabled.",
      );
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("Failed to acquire a WebGPU adapter.");
    this.device = await adapter.requestDevice();
    const context = this.canvas.getContext("webgpu");
    if (!context) throw new Error("Failed to get WebGPU canvas context.");
    this.context = context;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "premultiplied",
    });

    this.frameBuffer = this.device.createBuffer({
      size: FRAME_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.aoParamsBuffer = this.device.createBuffer({
      size: AO_PARAMS_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.atomCapacity = 64;
    this.bondCapacity = 64;
    this.atomStorage = this.createStorage(this.atomCapacity * ATOM_STRIDE);
    this.bondStorage = this.createStorage(this.bondCapacity * BOND_STRIDE);

    this.cylinder = createMeshBuffers(this.device, createCappedCylinderMesh(1, BOND_CYLINDER_SLICES));

    // Unit quad for impostor spheres (two triangles), matching AO / iRASPA QuadGeometry
    const quadData = new Float32Array([
      -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1,
    ]);
    this.impostorQuad = this.device.createBuffer({
      size: quadData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.impostorQuad, 0, quadData);

    this.aoBaker = new AmbientOcclusionBaker(this.device);
    this.aoResources = this.aoBaker.disabledResources();
    this.isoBaker = new GpuIsosurfaceBaker(this.device);
    void this.isoBaker.init().catch((err) => {
      console.warn("GPU isosurface baker init failed", err);
      this.isoBaker = null;
    });

    const atomModule = this.device.createShaderModule({ code: ATOM_SHADER_WGSL });
    const bondModule = this.device.createShaderModule({ code: BOND_SHADER_WGSL });
    const isoModule = this.device.createShaderModule({ code: ISO_SHADER_WGSL });

    const atomBgl = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
      ],
    });
    const bondBgl = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: "read-only-storage" },
        },
      ],
    });
    this.isoBindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: "read-only-storage" },
        },
      ],
    });

    const isoVertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: 24,
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
          { shaderLocation: 1, offset: 12, format: "float32x3" },
        ],
      },
    ];
    const isoLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.isoBindGroupLayout],
    });
    const buildPipelines = (sampleCount: number): PipelineSet => {
    const multisample: GPUMultisampleState = { count: sampleCount };
    const makeIsoPipeline = (
      label: string,
      cullMode: GPUCullMode,
      depthWrite: boolean,
      blend: boolean,
    ): GPURenderPipeline =>
      this.device.createRenderPipeline({
        label,
        layout: isoLayout,
        vertex: {
          module: isoModule,
          entryPoint: "vs_main",
          buffers: isoVertexBuffers,
        },
        fragment: {
          module: isoModule,
          entryPoint: "fs_main",
          targets: [
            blend
              ? {
                  format: this.format,
                  blend: {
                    // Premultiplied alpha (QT: GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
                    color: {
                      srcFactor: "one",
                      dstFactor: "one-minus-src-alpha",
                      operation: "add",
                    },
                    alpha: {
                      srcFactor: "one",
                      dstFactor: "one-minus-src-alpha",
                      operation: "add",
                    },
                  },
                }
              : { format: this.format },
          ],
        },
        primitive: {
          topology: "triangle-list",
          cullMode,
          frontFace: "ccw",
        },
        depthStencil: {
          format: "depth24plus",
          depthWriteEnabled: depthWrite,
          depthCompare: "less",
        },
        multisample,
      });

    const isoOpaque = makeIsoPipeline("iso-opaque", "none", true, false);
    // QT transparent: cull FRONT then BACK (back faces first)
    const isoTransparentFront = makeIsoPipeline(
      "iso-transparent-cull-front",
      "front",
      false,
      true,
    );
    const isoTransparentBack = makeIsoPipeline(
      "iso-transparent-cull-back",
      "back",
      false,
      true,
    );

    const atom = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [atomBgl] }),
      vertex: {
        module: atomModule,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 8,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x2" },
            ],
          },
        ],
      },
      fragment: {
        module: atomModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample,
    });

    const bond = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bondBgl] }),
      vertex: {
        module: bondModule,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 24,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
            ],
          },
        ],
      },
      fragment: {
        module: bondModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample,
    });

    return { atom, bond, isoOpaque, isoTransparentFront, isoTransparentBack };
    };
    for (const count of SAMPLE_COUNTS) this.pipelines.set(count, buildPipelines(count));

    this.writeAOParams();
    this.rebuildBindGroups();
    this.resize();
    this.ready = true;
  }

  private get pipelineSet(): PipelineSet {
    return this.pipelines.get(this.sampleCount)!;
  }

  /** Highest sample count for multisampling. */
  maxSampleCount(): number {
    return SAMPLE_COUNTS[SAMPLE_COUNTS.length - 1];
  }

  /**
   * Samples per pixel (1 = off). A count WebGPU does not have is replaced by
   * the highest one below it, or by the lowest multisampled one. Returns the
   * count in use.
   */
  setSampleCount(requested: number): number {
    let count = 1;
    if (requested > 1) {
      const multi = SAMPLE_COUNTS.filter((c) => c > 1);
      count = multi.filter((c) => c <= requested).pop() ?? multi[0];
    }
    this.sampleCount = count; // the render targets follow at the next resize()
    return count;
  }

  getSampleCount(): number {
    return this.sampleCount;
  }

  private createStorage(size: number): GPUBuffer {
    return this.device.createBuffer({
      size: Math.max(size, 256),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private writeAOParams(): void {
    if (!this.aoResources) return;
    const data = new ArrayBuffer(AO_PARAMS_SIZE);
    const u32 = new Uint32Array(data);
    const f32 = new Float32Array(data);
    const res = this.aoResources;
    u32[0] = this.aoEnabled && res.enabled ? 1 : 0;
    u32[1] = res.patchNumber;
    f32[2] = res.patchSize;
    f32[3] = 1 / Math.max(1, res.textureSize);
    f32[4] = this.atomHue;
    f32[5] = this.atomSaturation;
    f32[6] = this.atomValue;
    f32[7] = this.atomHDRExposure;
    u32[8] = this.atomHDR ? 1 : 0;
    this.device.queue.writeBuffer(this.aoParamsBuffer, 0, data);
  }

  private rebuildBindGroups(): void {
    const res = this.aoResources!;
    this.atomBindGroup = this.device.createBindGroup({
      layout: this.pipelineSet.atom.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameBuffer } },
        { binding: 1, resource: { buffer: this.atomStorage } },
        { binding: 2, resource: { buffer: this.aoParamsBuffer } },
        { binding: 3, resource: res.view },
        { binding: 4, resource: res.sampler },
      ],
    });
    this.bondBindGroup = this.device.createBindGroup({
      layout: this.pipelineSet.bond.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameBuffer } },
        { binding: 1, resource: { buffer: this.bondStorage } },
      ],
    });
  }

  setLighting(options: {
    ambient?: number;
    diffuse?: number;
    specular?: number;
    hue?: number;
    saturation?: number;
    value?: number;
    hdr?: boolean;
    hdrExposure?: number;
    bondHDR?: boolean;
    bondHDRExposure?: number;
  }): void {
    if (options.ambient != null) this.lightAmbient = options.ambient;
    if (options.diffuse != null) this.lightDiffuse = options.diffuse;
    if (options.specular != null) this.lightSpecular = options.specular;
    if (options.hue != null) this.atomHue = options.hue;
    if (options.saturation != null) this.atomSaturation = options.saturation;
    if (options.value != null) this.atomValue = options.value;
    if (options.hdr != null) this.atomHDR = options.hdr;
    if (options.hdrExposure != null) this.atomHDRExposure = options.hdrExposure;
    if (options.bondHDR != null) this.bondHDR = options.bondHDR;
    if (options.bondHDRExposure != null) {
      this.bondHDRExposure = options.bondHDRExposure;
    }
    this.writeAOParams();
  }

  /** iRASPA atom/bond HDR tone map (`1 - exp2(-c * exposure)`). */
  setHDR(
    on: boolean,
    options?: { exposure?: number; bonds?: boolean },
  ): void {
    this.atomHDR = on;
    if (options?.exposure != null) {
      this.atomHDRExposure = options.exposure;
      this.bondHDRExposure = options.exposure;
    }
    this.bondHDR = options?.bonds ?? on;
    this.writeAOParams();
  }

  /** Enable/disable iRASPA-style object-space ambient occlusion. */
  setAmbientOcclusion(on: boolean, quality?: AOQuality): void {
    this.aoEnabled = on;
    if (quality) this.aoQuality = quality;
    // Atlases depend on the quality, and are not kept while AO is off.
    this.invalidateAmbientOcclusion();
    this.aoDirty = on;
    if (!on && this.ready) {
      this.aoResources = this.aoBaker!.disabledResources();
      this.writeAOParams();
      this.rebuildBindGroups();
    }
  }

  setAmbientOcclusionQuality(quality: AOQuality): void {
    this.aoQuality = quality;
    this.invalidateAmbientOcclusion();
  }

  /**
   * Bind the AO atlas of the current frame: from the GPU cache, else uploaded
   * from main memory, else baked now (object-space — independent of camera).
   */
  bakeAmbientOcclusion(): void {
    if (!this.ready || !this.aoBaker || !this.aoEnabled) return;
    if (this.touchAmbientOcclusionFrame(this.aoFrameKey)) {
      this.aoResources = this.aoCache.get(this.aoFrameKey)!;
    } else {
      // The atlas on screen is replaced below, so it may be evicted here.
      this.aoResources = this.loadIntoCache(
        this.aoFrameKey,
        () => this.lastAtoms.map((a) => ({ position: a.position, radius: a.radius })),
        null,
      );
    }
    this.writeAOParams();
    this.rebuildBindGroups();
    this.aoDirty = false;
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (
      this.canvas.width === w &&
      this.canvas.height === h &&
      this.depthTexture &&
      this.targetSampleCount === this.sampleCount
    ) {
      return;
    }
    // Assigning the size clears the canvas, so only when it changes.
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      sampleCount: this.sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.msaaTexture?.destroy();
    this.msaaTexture =
      this.sampleCount > 1
        ? this.device.createTexture({
            size: [w, h],
            format: this.format,
            sampleCount: this.sampleCount,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null;
    this.targetSampleCount = this.sampleCount;
  }

  setAtoms(atoms: AtomInstanceCPU[]): void {
    this.atomCount = atoms.length;
    // AO atlas is indexed by instance id — only prefix atoms with receiveAO
    this.lastAtoms = atoms.filter((a) => a.receiveAO !== false);
    if (atoms.length > this.atomCapacity) {
      this.atomCapacity = Math.max(atoms.length, this.atomCapacity * 2);
      this.atomStorage.destroy();
      this.atomStorage = this.createStorage(this.atomCapacity * ATOM_STRIDE);
      this.rebuildBindGroups();
    }
    const data = new Float32Array(atoms.length * 12);
    for (let i = 0; i < atoms.length; i++) {
      const o = i * 12;
      const a = atoms[i];
      data[o + 0] = a.position[0];
      data[o + 1] = a.position[1];
      data[o + 2] = a.position[2];
      data[o + 3] = 1;
      data[o + 4] = a.color[0];
      data[o + 5] = a.color[1];
      data[o + 6] = a.color[2];
      data[o + 7] = 1;
      data[o + 8] = a.radius;
      data[o + 9] = a.radius;
      data[o + 10] = a.radius;
      // scale.w: 1 = sample AO / normal lighting; 0 = unit-cell Lambert
      data[o + 11] = a.receiveAO === false ? 0 : 1;
    }
    if (atoms.length > 0) {
      this.device.queue.writeBuffer(this.atomStorage, 0, data);
    }
  }

  setBonds(bonds: BondInstanceCPU[]): void {
    this.bondCount = bonds.length;
    if (bonds.length > this.bondCapacity) {
      this.bondCapacity = Math.max(bonds.length, this.bondCapacity * 2);
      this.bondStorage.destroy();
      this.bondStorage = this.createStorage(this.bondCapacity * BOND_STRIDE);
      this.rebuildBindGroups();
    }
    const data = new Float32Array(bonds.length * 20);
    for (let i = 0; i < bonds.length; i++) {
      const o = i * 20;
      const b = bonds[i];
      data[o + 0] = b.p1[0];
      data[o + 1] = b.p1[1];
      data[o + 2] = b.p1[2];
      data[o + 3] = 1;
      data[o + 4] = b.p2[0];
      data[o + 5] = b.p2[1];
      data[o + 6] = b.p2[2];
      data[o + 7] = 1;
      data[o + 8] = b.c1[0];
      data[o + 9] = b.c1[1];
      data[o + 10] = b.c1[2];
      data[o + 11] = 1;
      data[o + 12] = b.c2[0];
      data[o + 13] = b.c2[1];
      data[o + 14] = b.c2[2];
      data[o + 15] = 1;
      data[o + 16] = b.radius;
      data[o + 17] = b.radius;
      data[o + 18] = b.radius;
      data[o + 19] = b.receiveAO === false ? 0 : 1;
    }
    if (bonds.length > 0) {
      this.device.queue.writeBuffer(this.bondStorage, 0, data);
    }
  }

  setIsosurfaces(surfaces: IsoSurfaceCPU[]): void {
    for (const s of this.isoSurfaces) {
      s.vertexBuffer.destroy();
      s.instanceBuffer.destroy();
      s.uniformBuffer.destroy();
    }
    this.isoSurfaces = [];
    if (!this.ready) return;

    for (const src of surfaces) {
      if (src.vertexCount <= 0 || src.instances.length === 0) continue;

      const vertexBuffer = this.device.createBuffer({
        size: Math.max(src.interleaved.byteLength, 4),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      if (src.interleaved.byteLength > 0) {
        this.device.queue.writeBuffer(vertexBuffer, 0, src.interleaved);
      }

      const instanceData = new Float32Array(src.instances.length * 4);
      for (let i = 0; i < src.instances.length; i++) {
        const t = src.instances[i];
        instanceData[i * 4 + 0] = t[0];
        instanceData[i * 4 + 1] = t[1];
        instanceData[i * 4 + 2] = t[2];
        instanceData[i * 4 + 3] = 0;
      }
      const instanceBuffer = this.device.createBuffer({
        size: Math.max(instanceData.byteLength, ISO_INSTANCE_STRIDE),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(instanceBuffer, 0, instanceData);

      const uniformBuffer = this.device.createBuffer({
        size: ISO_UNIFORM_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const u = new Float32Array(ISO_UNIFORM_SIZE / 4);
      u.set(src.cellMatrix.subarray(0, 16), 0);
      const opacity = src.opacity;
      const cf = src.colorFront;
      const cb = src.colorBack;
      // ambientFront (black like QT intensity 0), diffuse, specular ~0.9 * color * 0.5 intensity
      u[16] = 0;
      u[17] = 0;
      u[18] = 0;
      u[19] = opacity;
      u[20] = cf[0];
      u[21] = cf[1];
      u[22] = cf[2];
      u[23] = opacity;
      u[24] = 0.9 * cf[0];
      u[25] = 0.9 * cf[1];
      u[26] = 0.9 * cf[2];
      u[27] = opacity;
      u[28] = 0;
      u[29] = 0;
      u[30] = 0;
      u[31] = opacity;
      u[32] = cb[0];
      u[33] = cb[1];
      u[34] = cb[2];
      u[35] = opacity;
      u[36] = 0.9 * cb[0];
      u[37] = 0.9 * cb[1];
      u[38] = 0.9 * cb[2];
      u[39] = opacity;
      u[40] = 4; // shininess front
      u[41] = 4;
      u[42] = src.hdr === false ? 0 : 1;
      u[43] = src.hdrExposure ?? 2.0;
      u[44] = 1; // hue
      u[45] = 1;
      u[46] = 1;
      u[47] = opacity;
      this.device.queue.writeBuffer(uniformBuffer, 0, u);

      const bindGroup = this.device.createBindGroup({
        layout: this.isoBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.frameBuffer } },
          { binding: 1, resource: { buffer: uniformBuffer } },
          { binding: 2, resource: { buffer: instanceBuffer } },
        ],
      });

      this.isoSurfaces.push({
        vertexBuffer,
        vertexCount: src.vertexCount,
        instanceBuffer,
        instanceCount: src.instances.length,
        uniformBuffer,
        bindGroup,
        opacity,
      });
    }
  }

  render(
    mvp: Mat4,
    modelView: Mat4,
    projection?: Mat4,
    orthographic = false,
    eye?: [number, number, number],
  ): void {
    if (!this.ready) return;
    if (this.aoEnabled && this.aoDirty) {
      this.bakeAmbientOcclusion();
    }
    this.resize();

    const frame = new Float32Array(FRAME_SIZE / 4);
    frame.set(mvp, 0);
    frame.set(modelView, 16);
    // Eye-space headlight (upper-right, toward camera +Z)
    frame[32] = 0.35;
    frame[33] = 0.55;
    frame[34] = 0.75;
    frame[35] = this.lightDiffuse;
    frame[36] = this.lightAmbient;
    frame[37] = this.lightAmbient;
    frame[38] = this.lightAmbient;
    frame[39] = 1;
    frame[40] = eye?.[0] ?? 0;
    frame[41] = eye?.[1] ?? 0;
    frame[42] = eye?.[2] ?? 50;
    frame[43] = this.lightSpecular;
    frame[44] = this.bondHDR ? 1 : 0;
    frame[45] = this.bondHDRExposure;
    frame[46] = orthographic ? 1 : 0;
    frame[47] = 0;
    if (projection) {
      frame.set(projection, 48);
    }
    this.device.queue.writeBuffer(this.frameBuffer, 0, frame);

    const encoder = this.device.createCommandEncoder();
    const canvasView = this.context.getCurrentTexture().createView();
    const pipelines = this.pipelineSet;
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          // Multisampled: draw into the sample buffer and resolve to the canvas.
          view: this.msaaTexture ? this.msaaTexture.createView() : canvasView,
          resolveTarget: this.msaaTexture ? canvasView : undefined,
          clearValue: {
            r: this.background[0],
            g: this.background[1],
            b: this.background[2],
            a: this.background[3],
          },
          loadOp: "clear",
          storeOp: this.msaaTexture ? "discard" : "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    if (this.atomCount > 0) {
      pass.setPipeline(pipelines.atom);
      pass.setBindGroup(0, this.atomBindGroup);
      pass.setVertexBuffer(0, this.impostorQuad);
      pass.draw(6, this.atomCount);
    }

    if (this.bondCount > 0) {
      pass.setPipeline(pipelines.bond);
      pass.setBindGroup(0, this.bondBindGroup);
      pass.setVertexBuffer(0, this.cylinder.vertexBuffer);
      pass.setIndexBuffer(this.cylinder.indexBuffer, "uint16");
      pass.drawIndexed(this.cylinder.indexCount, this.bondCount);
    }

    const opaqueIso = this.isoSurfaces.filter((s) => s.opacity > 0.99999);
    const transparentIso = this.isoSurfaces.filter((s) => s.opacity <= 0.99999);

    for (const s of opaqueIso) {
      pass.setPipeline(pipelines.isoOpaque);
      pass.setBindGroup(0, s.bindGroup);
      pass.setVertexBuffer(0, s.vertexBuffer);
      pass.draw(s.vertexCount, s.instanceCount);
    }

    for (const s of transparentIso) {
      // QT: cull FRONT (draw back faces) then cull BACK (draw front faces)
      pass.setPipeline(pipelines.isoTransparentFront);
      pass.setBindGroup(0, s.bindGroup);
      pass.setVertexBuffer(0, s.vertexBuffer);
      pass.draw(s.vertexCount, s.instanceCount);
      pass.setPipeline(pipelines.isoTransparentBack);
      pass.setBindGroup(0, s.bindGroup);
      pass.setVertexBuffer(0, s.vertexBuffer);
      pass.draw(s.vertexCount, s.instanceCount);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}

export type { AOBakeAtoms, AOQuality };
