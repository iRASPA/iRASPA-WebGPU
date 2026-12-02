import { fibonacciSphereDirections } from "../math/fibonacci-sphere";
import {
  mat4LookAt,
  mat4Multiply,
  type Mat4,
} from "../math/mat4";
import type { Vec3 } from "../math/vec3";
import { AO_ACCUMULATE_WGSL, AO_SHADOW_DEPTH_WGSL, AO_STORE_WGSL } from "./ao-shaders";

export type AOQuality = "low" | "medium" | "high";

/** Direction counts approach iRASPA (360 interactive / 1992 picture). */
const QUALITY: Record<
  AOQuality,
  { directions: number; shadowSize: number }
> = {
  low: { directions: 64, shadowSize: 512 },
  medium: { directions: 256, shadowSize: 1024 },
  high: { directions: 360, shadowSize: 2048 },
};

const SHADOW_UNIFORM_SIZE = 256;
const ATLAS_UNIFORM_SIZE = 256;

export interface AOBakeAtoms {
  position: [number, number, number];
  radius: number;
}

export interface AOResources {
  texture: GPUTexture;
  view: GPUTextureView;
  sampler: GPUSampler;
  patchNumber: number;
  patchSize: number;
  textureSize: number;
  enabled: boolean;
}

/**
 * A baked atlas held in main memory: one byte per texel, row by row, with
 * what is needed to make a texture of it again.
 */
export interface AOAtlasData {
  data: Uint8Array;
  patchNumber: number;
  patchSize: number;
  textureSize: number;
}

/**
 * Format the occlusion is accumulated in while baking (the sum over the
 * directions exceeds 1 and needs float blending).
 */
const ACCUMULATE_FORMAT: GPUTextureFormat = "r16float";
/** Format of the atlas that is kept: the occlusion clamped to [0,1], 8 bits. */
const ATLAS_FORMAT: GPUTextureFormat = "r8unorm";

/** Memory of one baked atlas, on the GPU or in main memory (1 byte per texel). */
export function aoAtlasBytes(atomCount: number): number {
  const size = atlasTextureSize(atomCount);
  return size * size;
}

function atlasTextureSize(atomCount: number): number {
  if (atomCount < 64) return 256;
  if (atomCount < 256) return 512;
  if (atomCount < 1024) return 1024;
  if (atomCount < 65536) return 2048;
  return 4096;
}

/** OpenGL-style orthographic (NDC z ∈ [-1, 1]), matching iRASPA RKCamera. */
function mat4OrthographicNO(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near: number,
  far: number,
): Mat4 {
  const out = new Float32Array(16);
  out[0] = 2 / (right - left);
  out[5] = 2 / (top - bottom);
  out[10] = -2 / (far - near);
  out[12] = -(right + left) / (right - left);
  out[13] = -(top + bottom) / (top - bottom);
  out[14] = -(far + near) / (far - near);
  out[15] = 1;
  return out;
}

/**
 * iRASPA ViewToOpenGLDepthTextureMatrix: map NDC xy/z [-1,1] → [0,1].
 * Includes the +0.5 on Z that pairs with gl_FragDepth = 0.5*(z/w)+0.5.
 * Y flipped for WebGPU texture V (top = 0).
 */
function openGLShadowBiasWebGPU(): Mat4 {
  return new Float32Array([
    0.5, 0, 0, 0, 0, -0.5, 0, 0, 0, 0, 0.5, 0, 0.5, 0.5, 0.5, 1,
  ]);
}

function normalMatrixFromView(view: Mat4): Mat4 {
  const m00 = view[0];
  const m01 = view[1];
  const m02 = view[2];
  const m10 = view[4];
  const m11 = view[5];
  const m12 = view[6];
  const m20 = view[8];
  const m21 = view[9];
  const m22 = view[10];
  const det =
    m00 * (m11 * m22 - m12 * m21) -
    m01 * (m10 * m22 - m12 * m20) +
    m02 * (m10 * m21 - m11 * m20);
  const invDet = Math.abs(det) < 1e-12 ? 1 : 1 / det;
  const i00 = (m11 * m22 - m12 * m21) * invDet;
  const i01 = (m02 * m21 - m01 * m22) * invDet;
  const i02 = (m01 * m12 - m02 * m11) * invDet;
  const i10 = (m12 * m20 - m10 * m22) * invDet;
  const i11 = (m00 * m22 - m02 * m20) * invDet;
  const i12 = (m02 * m10 - m00 * m12) * invDet;
  const i20 = (m10 * m21 - m11 * m20) * invDet;
  const i21 = (m01 * m20 - m00 * m21) * invDet;
  const i22 = (m00 * m11 - m01 * m10) * invDet;
  const out = new Float32Array(16);
  out[0] = i00;
  out[1] = i10;
  out[2] = i20;
  out[4] = i01;
  out[5] = i11;
  out[6] = i21;
  out[8] = i02;
  out[9] = i12;
  out[10] = i22;
  out[15] = 1;
  return out;
}

/**
 * Object-space ambient occlusion baker (iRASPA-QT algorithm).
 */
export class AmbientOcclusionBaker {
  private device: GPUDevice;
  private shadowPipeline!: GPURenderPipeline;
  private accumulatePipeline!: GPURenderPipeline;
  private storePipeline!: GPURenderPipeline;
  /** Float target the directions are summed in, reused across bakes. */
  private accumulateTexture: GPUTexture | null = null;
  private accumulateSize = 0;
  private shadowUniformBuffer!: GPUBuffer;
  private atlasUniformBuffer!: GPUBuffer;
  private atomStorage!: GPUBuffer;
  private atomCapacity = 0;
  private quadVertexBuffer!: GPUBuffer;
  private whiteTexture!: GPUTexture;
  private whiteView!: GPUTextureView;
  private aoSampler!: GPUSampler;
  private shadowCompareSampler!: GPUSampler;
  /** Reused across bakes so we never destroy a shadow map the GPU may still read. */
  private shadowDepth: GPUTexture | null = null;
  private shadowDepthSize = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.init();
  }

  private init(): void {
    // Unit quad in [-1,1]^2 (two triangles) — impostor disk + atlas patch
    const quad = new Float32Array([
      -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1,
    ]);
    this.quadVertexBuffer = this.device.createBuffer({
      size: quad.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.quadVertexBuffer, 0, quad);

    this.shadowUniformBuffer = this.device.createBuffer({
      size: SHADOW_UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.atlasUniformBuffer = this.device.createBuffer({
      size: ATLAS_UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.atomCapacity = 64;
    this.atomStorage = this.device.createBuffer({
      size: Math.max(this.atomCapacity * 48, 256),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.whiteTexture = this.device.createTexture({
      size: [1, 1],
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.whiteTexture },
      new Float32Array([1, 1, 1, 1]),
      { bytesPerRow: 8 },
      [1, 1],
    );
    this.whiteView = this.whiteTexture.createView();

    // Nearest avoids bleeding cleared-black texels into patch edges (dark blotches).
    this.aoSampler = this.device.createSampler({
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    // iRASPA: GL_COMPARE_REF_TO_TEXTURE + GL_LEQUAL
    this.shadowCompareSampler = this.device.createSampler({
      compare: "less-equal",
      magFilter: "nearest",
      minFilter: "nearest",
    });

    const shadowModule = this.device.createShaderModule({
      code: AO_SHADOW_DEPTH_WGSL,
    });
    const accumModule = this.device.createShaderModule({
      code: AO_ACCUMULATE_WGSL,
    });
    const storeModule = this.device.createShaderModule({ code: AO_STORE_WGSL });

    const quadBufferLayout: GPUVertexBufferLayout = {
      arrayStride: 8,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }],
    };

    this.shadowPipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: shadowModule,
        entryPoint: "vs_main",
        buffers: [quadBufferLayout],
      },
      fragment: {
        module: shadowModule,
        entryPoint: "fs_main",
        targets: [],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth32float",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });

    this.accumulatePipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: accumModule,
        entryPoint: "vs_main",
        buffers: [quadBufferLayout],
      },
      fragment: {
        module: accumModule,
        entryPoint: "fs_main",
        targets: [
          {
            format: ACCUMULATE_FORMAT,
            blend: {
              color: {
                operation: "add",
                srcFactor: "one",
                dstFactor: "one",
              },
              alpha: {
                operation: "add",
                srcFactor: "one",
                dstFactor: "one",
              },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });

    this.storePipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: storeModule,
        entryPoint: "vs_main",
        buffers: [quadBufferLayout],
      },
      fragment: {
        module: storeModule,
        entryPoint: "fs_main",
        targets: [{ format: ATLAS_FORMAT }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
  }

  private createAtlasTexture(textureSize: number): GPUTexture {
    return this.device.createTexture({
      size: [textureSize, textureSize],
      format: ATLAS_FORMAT,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });
  }

  /**
   * Copy a baked atlas to main memory. The texture may be destroyed right
   * after this call: the copy is already queued on the GPU.
   */
  async read(res: AOResources): Promise<AOAtlasData> {
    const size = res.textureSize;
    // One byte per texel, and every atlas size is a multiple of the 256
    // bytes a row must be aligned to.
    const buffer = this.device.createBuffer({
      size: size * size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer(
      { texture: res.texture },
      { buffer, bytesPerRow: size, rowsPerImage: size },
      [size, size],
    );
    this.device.queue.submit([enc.finish()]);
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      const data = new Uint8Array(buffer.getMappedRange()).slice();
      buffer.unmap();
      return {
        data,
        patchNumber: res.patchNumber,
        patchSize: res.patchSize,
        textureSize: size,
      };
    } finally {
      buffer.destroy();
    }
  }

  /** Make a texture again of an atlas that was kept in main memory. */
  upload(atlas: AOAtlasData): AOResources {
    const size = atlas.textureSize;
    const texture = this.createAtlasTexture(size);
    this.device.queue.writeTexture(
      { texture },
      atlas.data,
      { bytesPerRow: size, rowsPerImage: size },
      [size, size],
    );
    return {
      texture,
      view: texture.createView(),
      sampler: this.aoSampler,
      patchNumber: atlas.patchNumber,
      patchSize: atlas.patchSize,
      textureSize: size,
      enabled: true,
    };
  }

  disabledResources(): AOResources {
    return {
      texture: this.whiteTexture,
      view: this.whiteView,
      sampler: this.aoSampler,
      patchNumber: 1,
      patchSize: 1,
      textureSize: 1,
      enabled: false,
    };
  }

  bake(atoms: AOBakeAtoms[], quality: AOQuality = "medium"): AOResources {
    if (atoms.length === 0) return this.disabledResources();

    const q = QUALITY[quality];
    const textureSize = atlasTextureSize(atoms.length);
    const patchNumber = Math.ceil(Math.sqrt(atoms.length));
    const patchSize = Math.max(2, Math.floor(textureSize / patchNumber));

    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity;
    let maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;
    for (const a of atoms) {
      const r = a.radius;
      minX = Math.min(minX, a.position[0] - r);
      minY = Math.min(minY, a.position[1] - r);
      minZ = Math.min(minZ, a.position[2] - r);
      maxX = Math.max(maxX, a.position[0] + r);
      maxY = Math.max(maxY, a.position[1] + r);
      maxZ = Math.max(maxZ, a.position[2] + r);
    }
    const center: Vec3 = [
      0.5 * (minX + maxX),
      0.5 * (minY + maxY),
      0.5 * (minZ + maxZ),
    ];
    // iRASPA: boundingSphereRadius
    const extent =
      0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) + 1.0;

    const left = -extent;
    const right = extent;
    const top = extent;
    const bottom = -extent;
    // Match iRASPA near/far (OpenGL NDC z); tiny near epsilon for stability
    const near = 0.001;
    const far = 2 * extent;
    const projection = mat4OrthographicNO(left, right, bottom, top, near, far);
    const bias = openGLShadowBiasWebGPU();

    if (atoms.length > this.atomCapacity) {
      this.atomCapacity = Math.max(atoms.length, this.atomCapacity * 2);
      this.atomStorage.destroy();
      this.atomStorage = this.device.createBuffer({
        size: Math.max(this.atomCapacity * 48, 256),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    const atomData = new Float32Array(atoms.length * 12);
    for (let i = 0; i < atoms.length; i++) {
      const o = i * 12;
      const a = atoms[i];
      atomData[o] = a.position[0];
      atomData[o + 1] = a.position[1];
      atomData[o + 2] = a.position[2];
      atomData[o + 3] = 1;
      atomData[o + 4] = 1;
      atomData[o + 5] = 1;
      atomData[o + 6] = 1;
      atomData[o + 7] = 1;
      atomData[o + 8] = a.radius;
      atomData[o + 9] = a.radius;
      atomData[o + 10] = a.radius;
      atomData[o + 11] = 1;
    }
    this.device.queue.writeBuffer(this.atomStorage, 0, atomData);

    // The directions are summed in a float texture that is reused; what is
    // kept is the 8-bit copy made of it at the end.
    if (!this.accumulateTexture || this.accumulateSize !== textureSize) {
      this.accumulateTexture?.destroy();
      this.accumulateTexture = this.device.createTexture({
        size: [textureSize, textureSize],
        format: ACCUMULATE_FORMAT,
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.accumulateSize = textureSize;
    }
    const aoView = this.accumulateTexture.createView();

    if (!this.shadowDepth || this.shadowDepthSize !== q.shadowSize) {
      this.shadowDepth?.destroy();
      this.shadowDepth = this.device.createTexture({
        size: [q.shadowSize, q.shadowSize],
        format: "depth32float",
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.shadowDepthSize = q.shadowSize;
    }
    const shadowView = this.shadowDepth.createView();

    // iRASPA uses no depth bias: shadow stores sphere *center* depth, so
    // front-face surface points are naturally closer (pass LEQUAL). Only a
    // tiny epsilon for float compare noise.
    const depthBias = 1e-4;

    const directions = fibonacciSphereDirections(q.directions);
    // iRASPA: weight = 4 * w_k / maxk with Σw≈1 → 4/N for equal weights
    const weight = 4.0 / q.directions;

    {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: aoView,
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    for (let k = 0; k < directions.length; k++) {
      const dir = directions[k];
      // Equivalent to iRASPA: fixed eye on +Z, rotate model by quaternion
      // → look from center+dir*extent toward center
      const eye: Vec3 = [
        center[0] + dir[0] * extent,
        center[1] + dir[1] * extent,
        center[2] + dir[2] * extent,
      ];
      const up: Vec3 = Math.abs(dir[1]) > 0.9 ? [0, 0, 1] : [0, 1, 0];
      const view = mat4LookAt(eye, center, up);
      const mvp = mat4Multiply(projection, view);
      const shadowMatrix = mat4Multiply(bias, mvp);
      const nMat = normalMatrixFromView(view);

      const shadowData = new Float32Array(SHADOW_UNIFORM_SIZE / 4);
      shadowData.set(projection, 0);
      shadowData.set(view, 16);
      shadowData.set(shadowMatrix, 32);
      shadowData.set(nMat, 48);
      this.device.queue.writeBuffer(this.shadowUniformBuffer, 0, shadowData);

      const atlasData = new Float32Array(ATLAS_UNIFORM_SIZE / 4);
      atlasData[0] = patchNumber;
      atlasData[1] = patchSize;
      atlasData[2] = 1 / textureSize;
      atlasData[3] = weight;
      atlasData[4] = depthBias;
      atlasData[5] = q.shadowSize;
      this.device.queue.writeBuffer(this.atlasUniformBuffer, 0, atlasData);

      const shadowBindGroup = this.device.createBindGroup({
        layout: this.shadowPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.shadowUniformBuffer } },
          { binding: 1, resource: { buffer: this.atomStorage } },
        ],
      });

      const accumBindGroup = this.device.createBindGroup({
        layout: this.accumulatePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.shadowUniformBuffer } },
          { binding: 1, resource: { buffer: this.atlasUniformBuffer } },
          { binding: 2, resource: { buffer: this.atomStorage } },
          { binding: 3, resource: shadowView },
          { binding: 4, resource: this.shadowCompareSampler },
        ],
      });

      const enc = this.device.createCommandEncoder();

      {
        const pass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: {
            view: shadowView,
            depthClearValue: 1,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        pass.setPipeline(this.shadowPipeline);
        pass.setBindGroup(0, shadowBindGroup);
        pass.setVertexBuffer(0, this.quadVertexBuffer);
        pass.draw(6, atoms.length);
        pass.end();
      }

      {
        const pass = enc.beginRenderPass({
          colorAttachments: [
            {
              view: aoView,
              loadOp: "load",
              storeOp: "store",
            },
          ],
        });
        pass.setPipeline(this.accumulatePipeline);
        pass.setBindGroup(0, accumBindGroup);
        pass.setVertexBuffer(0, this.quadVertexBuffer);
        pass.draw(6, atoms.length);
        pass.end();
      }

      this.device.queue.submit([enc.finish()]);
    }

    const atlasTexture = this.createAtlasTexture(textureSize);
    const atlasView = atlasTexture.createView();
    {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: atlasView,
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(this.storePipeline);
      pass.setBindGroup(
        0,
        this.device.createBindGroup({
          layout: this.storePipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: aoView }],
        }),
      );
      pass.setVertexBuffer(0, this.quadVertexBuffer);
      pass.draw(6);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    return {
      texture: atlasTexture,
      view: atlasView,
      sampler: this.aoSampler,
      patchNumber,
      patchSize,
      textureSize,
      enabled: true,
    };
  }

  destroy(): void {
    this.quadVertexBuffer.destroy();
    this.shadowUniformBuffer.destroy();
    this.atlasUniformBuffer.destroy();
    this.atomStorage.destroy();
    this.whiteTexture.destroy();
    this.shadowDepth?.destroy();
    this.shadowDepth = null;
    this.accumulateTexture?.destroy();
    this.accumulateTexture = null;
  }
}
