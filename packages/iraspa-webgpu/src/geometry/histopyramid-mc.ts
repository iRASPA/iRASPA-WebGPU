import type { IsosurfaceMesh } from "./marching-cubes";
import { computeIsosurface as computeIsosurfaceCPU } from "./marching-cubes";
import {
  CUBE_OFFSETS,
  NUMBER_OF_TRIANGLES,
  OFFSETS3,
  TRI_TABLE,
} from "./mc-tables";
import {
  HP_CLASSIFY_WGSL,
  HP_CONSTRUCT_WGSL,
  HP_TRAVERSE_WGSL,
} from "./histopyramid-mc-shaders";

void CUBE_OFFSETS; // used in WGSL only; keep import for parity docs

const PARAMS_SIZE = 32; // 8 × u32/f32

export function encompassingPowerOfTwo(dims: [number, number, number]): number {
  const largest = Math.max(dims[0], dims[1], dims[2]);
  let p = 4; // min 16
  while (1 << p < largest && p < 9) p += 1; // max 512
  return 1 << p;
}

/** Pad logical grid into S³ with layout x + S*y + S*S*z (iRASPA). */
export function padVolumeToPow2(
  dims: [number, number, number],
  values: Float32Array,
  S: number,
): Float32Array {
  const [nx, ny, nz] = dims;
  const out = new Float32Array(S * S * S);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        out[x + S * y + S * S * z] = values[x + nx * y + nx * ny * z];
      }
    }
  }
  return out;
}

function pyramidByteLayout(S: number): {
  levelOffset: Uint32Array;
  totalU32: number;
  numLevels: number;
} {
  const numLevels = Math.log2(S);
  const levelOffset = new Uint32Array(numLevels);
  let total = 0;
  // level 0 is separate (hp0); pyramid stores 1..numLevels-1
  levelOffset[0] = 0;
  for (let L = 1; L < numLevels; L++) {
    levelOffset[L] = total;
    const ext = S >> L;
    total += ext * ext * ext;
  }
  return { levelOffset, totalU32: total, numLevels };
}

/**
 * iRASPA-QT OpenCL histo-pyramid MC on WebGPU compute.
 * Falls back to CPU classic MC on failure / unsupported size.
 */
export class GpuIsosurfaceBaker {
  private device: GPUDevice;
  private classifyPipeline!: GPUComputePipeline;
  private constructPipeline!: GPUComputePipeline;
  private traversePipeline!: GPUComputePipeline;
  private tableTris!: GPUBuffer;
  private tableTri!: GPUBuffer;
  private tableOff!: GPUBuffer;
  private ready = false;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  async init(): Promise<void> {
    if (this.ready) return;

    const trisU32 = new Uint32Array(256);
    for (let i = 0; i < 256; i++) trisU32[i] = NUMBER_OF_TRIANGLES[i];
    this.tableTris = this.upload(trisU32);

    const triI32 = new Int32Array(TRI_TABLE.length);
    for (let i = 0; i < TRI_TABLE.length; i++) triI32[i] = TRI_TABLE[i];
    this.tableTri = this.upload(triI32);

    const offI32 = new Int32Array(OFFSETS3.length);
    for (let i = 0; i < OFFSETS3.length; i++) offI32[i] = OFFSETS3[i];
    this.tableOff = this.upload(offI32);

    this.classifyPipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: this.device.createShaderModule({ code: HP_CLASSIFY_WGSL }),
        entryPoint: "main",
      },
    });
    this.constructPipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: this.device.createShaderModule({ code: HP_CONSTRUCT_WGSL }),
        entryPoint: "main",
      },
    });
    this.traversePipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: this.device.createShaderModule({ code: HP_TRAVERSE_WGSL }),
        entryPoint: "main",
      },
    });
    this.ready = true;
  }

  private upload(data: ArrayBufferView): GPUBuffer {
    const buf = this.device.createBuffer({
      size: Math.max(data.byteLength, 4),
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    this.device.queue.writeBuffer(
      buf,
      0,
      data.buffer,
      data.byteOffset,
      data.byteLength,
    );
    return buf;
  }

  private writeParams(
    buf: GPUBuffer,
    fields: {
      dim: [number, number, number];
      S: number;
      isolevel: number;
      numLevels: number;
      triangleCount: number;
      srcExtent: number;
      unpackHp0: boolean;
    },
  ): void {
    const u32 = new Uint32Array(8);
    const f32 = new Float32Array(u32.buffer);
    u32[0] = fields.dim[0];
    u32[1] = fields.dim[1];
    u32[2] = fields.dim[2];
    u32[3] = fields.S;
    f32[4] = fields.isolevel;
    // construct uses numLevels as unpack flag (1 = hp0)
    u32[5] = fields.unpackHp0 ? 1 : fields.numLevels;
    u32[6] = fields.triangleCount;
    u32[7] = fields.srcExtent;
    this.device.queue.writeBuffer(buf, 0, u32);
  }

  /**
   * Extract isosurface via histo-pyramid. Returns CPU mesh compatible with renderer.
   */
  async compute(
    dimensions: [number, number, number],
    values: Float32Array,
    isolevel: number,
  ): Promise<IsosurfaceMesh> {
    try {
      await this.init();
      return await this.computeGPU(dimensions, values, isolevel);
    } catch (err) {
      console.warn("GPU histo-pyramid MC failed; using CPU", err);
      return computeIsosurfaceCPU(dimensions, values, isolevel);
    }
  }

  private async computeGPU(
    dimensions: [number, number, number],
    values: Float32Array,
    isolevel: number,
  ): Promise<IsosurfaceMesh> {
    const [nx, ny, nz] = dimensions;
    if (nx < 2 || ny < 2 || nz < 2) {
      return { interleaved: new Float32Array(0), vertexCount: 0 };
    }

    const S = encompassingPowerOfTwo(dimensions);
    if (S > 512) {
      throw new Error(`Grid too large for histo-pyramid (S=${S})`);
    }
    const padded = padVolumeToPow2(dimensions, values, S);
    const { levelOffset, totalU32, numLevels } = pyramidByteLayout(S);

    const rawBuf = this.upload(padded);
    const hp0 = this.device.createBuffer({
      size: S * S * S * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    const pyramid =
      totalU32 > 0
        ? this.device.createBuffer({
            size: totalU32 * 4,
            usage:
              GPUBufferUsage.STORAGE |
              GPUBufferUsage.COPY_SRC |
              GPUBufferUsage.COPY_DST,
          })
        : null;

    const paramsBuf = this.device.createBuffer({
      size: PARAMS_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Level buffers for construct: we need views into consecutive sizes.
    // Simpler approach: allocate each level as its own buffer.
    const levelBufs: GPUBuffer[] = new Array(numLevels);
    levelBufs[0] = hp0;
    for (let L = 1; L < numLevels; L++) {
      const ext = S >> L;
      const n = ext * ext * ext;
      levelBufs[L] = this.device.createBuffer({
        size: n * 4,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });
    }

    // --- classify ---
    this.writeParams(paramsBuf, {
      dim: dimensions,
      S,
      isolevel,
      numLevels,
      triangleCount: 0,
      srcExtent: S,
      unpackHp0: false,
    });
    // Fix: classify needs real numLevels in params.numLevels
    {
      const u32 = new Uint32Array(8);
      const f32 = new Float32Array(u32.buffer);
      u32[0] = nx;
      u32[1] = ny;
      u32[2] = nz;
      u32[3] = S;
      f32[4] = isolevel;
      u32[5] = numLevels;
      u32[6] = 0;
      u32[7] = S;
      this.device.queue.writeBuffer(paramsBuf, 0, u32);
    }

    {
      const bg = this.device.createBindGroup({
        layout: this.classifyPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: rawBuf } },
          { binding: 2, resource: { buffer: hp0 } },
          { binding: 3, resource: { buffer: this.tableTris } },
        ],
      });
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.classifyPipeline);
      pass.setBindGroup(0, bg);
      const g = Math.ceil(S / 4);
      pass.dispatchWorkgroups(g, g, g);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    // --- construct levels ---
    for (let L = 0; L < numLevels - 1; L++) {
      const srcExtent = S >> L;
      const dstExtent = srcExtent >> 1;
      const u32 = new Uint32Array(8);
      const f32 = new Float32Array(u32.buffer);
      u32[0] = nx;
      u32[1] = ny;
      u32[2] = nz;
      u32[3] = S;
      f32[4] = isolevel;
      u32[5] = L === 0 ? 1 : 0; // unpack hp0 on first construct
      u32[6] = 0;
      u32[7] = srcExtent;
      this.device.queue.writeBuffer(paramsBuf, 0, u32);

      const bg = this.device.createBindGroup({
        layout: this.constructPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: levelBufs[L] } },
          { binding: 2, resource: { buffer: levelBufs[L + 1] } },
        ],
      });
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.constructPipeline);
      pass.setBindGroup(0, bg);
      const g = Math.max(1, Math.ceil(dstExtent / 4));
      pass.dispatchWorkgroups(g, g, g);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    // --- read top 2³ ---
    const top = levelBufs[numLevels - 1];
    const topCounts = await this.readU32(top, 8);
    let triangleCount = 0;
    for (let i = 0; i < 8; i++) triangleCount += topCounts[i];

    if (triangleCount === 0) {
      this.destroyTemps([rawBuf, paramsBuf, ...levelBufs, pyramid]);
      return { interleaved: new Float32Array(0), vertexCount: 0 };
    }

    // Flatten levels 1.. into pyramid buffer for traverse (or bind levelBufs)
    // Copy each level into pyramid at levelOffset
    if (pyramid) {
      const enc = this.device.createCommandEncoder();
      for (let L = 1; L < numLevels; L++) {
        const ext = S >> L;
        const bytes = ext * ext * ext * 4;
        enc.copyBufferToBuffer(
          levelBufs[L],
          0,
          pyramid,
          levelOffset[L] * 4,
          bytes,
        );
      }
      this.device.queue.submit([enc.finish()]);
    }

    const levelOffBuf = this.upload(levelOffset);
    const vertexCount = triangleCount * 3;
    const vertBuf = this.device.createBuffer({
      size: vertexCount * 6 * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

    {
      const u32 = new Uint32Array(8);
      const f32 = new Float32Array(u32.buffer);
      u32[0] = nx;
      u32[1] = ny;
      u32[2] = nz;
      u32[3] = S;
      f32[4] = isolevel;
      u32[5] = numLevels;
      u32[6] = triangleCount;
      u32[7] = S;
      this.device.queue.writeBuffer(paramsBuf, 0, u32);

      const bg = this.device.createBindGroup({
        layout: this.traversePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: rawBuf } },
          { binding: 2, resource: { buffer: hp0 } },
          {
            binding: 3,
            resource: { buffer: pyramid ?? levelBufs[numLevels - 1] },
          },
          { binding: 4, resource: { buffer: levelOffBuf } },
          { binding: 5, resource: { buffer: this.tableTri } },
          { binding: 6, resource: { buffer: this.tableOff } },
          { binding: 7, resource: { buffer: vertBuf } },
        ],
      });
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.traversePipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(triangleCount / 64));
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    const floats = await this.readF32(vertBuf, vertexCount * 6);
    this.destroyTemps([
      rawBuf,
      paramsBuf,
      ...levelBufs,
      pyramid,
      levelOffBuf,
      vertBuf,
    ]);

    const mesh = { interleaved: floats, vertexCount };
    if (!isosurfaceMeshHasExtent(mesh)) {
      throw new Error("GPU isosurface mesh has no spatial extent");
    }
    return mesh;
  }

  private destroyTemps(bufs: (GPUBuffer | null)[]): void {
    for (const b of bufs) b?.destroy();
  }

  private async readU32(buf: GPUBuffer, count: number): Promise<Uint32Array> {
    const bytes = count * 4;
    const staging = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return data;
  }

  private async readF32(buf: GPUBuffer, count: number): Promise<Float32Array> {
    const bytes = count * 4;
    const staging = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return data;
  }
}

/** True if mesh positions are not collapsed to the origin. */
export function isosurfaceMeshHasExtent(mesh: IsosurfaceMesh): boolean {
  if (mesh.vertexCount <= 0 || mesh.interleaved.length < 6) return false;
  const d = mesh.interleaved;
  let maxAbs = 0;
  for (let i = 0; i < mesh.vertexCount; i++) {
    const o = i * 6;
    maxAbs = Math.max(
      maxAbs,
      Math.abs(d[o]),
      Math.abs(d[o + 1]),
      Math.abs(d[o + 2]),
    );
    if (maxAbs > 1e-5) return true;
  }
  return false;
}

/** Prefer GPU histo-pyramid when baker is available; else CPU. */
export async function computeIsosurfaceAsync(
  dimensions: [number, number, number],
  values: Float32Array,
  isolevel: number,
  baker: GpuIsosurfaceBaker | null | undefined,
): Promise<IsosurfaceMesh> {
  if (baker) return baker.compute(dimensions, values, isolevel);
  return computeIsosurfaceCPU(dimensions, values, isolevel);
}
