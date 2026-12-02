import type { Quat } from "./quat";
import { quatIdentity, quatMultiply } from "./quat";
import { TrackBall } from "./trackball";
import type { Vec3 } from "./vec3";
import { add, distance, normalize, scale, sub } from "./vec3";
import {
  mat4FromQuat,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Orthographic,
  mat4Perspective,
  type Mat4,
} from "./mat4";

export interface BoundingBox {
  min: Vec3;
  max: Vec3;
}

export function emptyBox(): BoundingBox {
  return {
    min: [Infinity, Infinity, Infinity],
    max: [-Infinity, -Infinity, -Infinity],
  };
}

export function expandBox(box: BoundingBox, p: Vec3, pad = 0): void {
  box.min[0] = Math.min(box.min[0], p[0] - pad);
  box.min[1] = Math.min(box.min[1], p[1] - pad);
  box.min[2] = Math.min(box.min[2], p[2] - pad);
  box.max[0] = Math.max(box.max[0], p[0] + pad);
  box.max[1] = Math.max(box.max[1], p[1] + pad);
  box.max[2] = Math.max(box.max[2], p[2] + pad);
}

export function boxCenter(box: BoundingBox): Vec3 {
  return [
    0.5 * (box.min[0] + box.max[0]),
    0.5 * (box.min[1] + box.max[1]),
    0.5 * (box.min[2] + box.max[2]),
  ];
}

export function boxRadius(box: BoundingBox): number {
  return 0.5 * distance(box.min, box.max);
}

export class Camera {
  width = 1;
  height = 1;
  private center: Vec3 = [0, 0, 0];
  private distance = 40;
  private pan: Vec3 = [0, 0, 0];
  private rotation: Quat = quatIdentity();
  private trackRotation: Quat = quatIdentity();
  private readonly trackball = new TrackBall();
  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private panning = false;
  fov = 45;
  /** Clip planes used only while no scene bounds are known (see setSceneBounds). */
  near = 0.1;
  far = 5000;
  private sceneCenter: Vec3 | null = null;
  private sceneRadius = 0;
  orthographic = false;

  setViewport(width: number, height: number): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
  }

  setOrthographic(on: boolean): void {
    this.orthographic = on;
  }

  /**
   * Bounds of everything drawn. The clip planes are fitted around them each
   * frame: a tight depth range is what lets the depth buffer separate
   * surfaces that nearly coincide (a licorice atom inside its bonds).
   */
  setSceneBounds(box: BoundingBox): void {
    if (!Number.isFinite(box.min[0])) {
      this.sceneCenter = null;
      return;
    }
    this.sceneCenter = boxCenter(box);
    this.sceneRadius = boxRadius(box);
  }

  private clipPlanes(eye: Vec3): { near: number; far: number } {
    if (!this.sceneCenter) return { near: this.near, far: this.far };
    // Margin: the bounds use nominal atom radii, drawn spheres can be larger.
    const reach = this.sceneRadius * 1.05 + 4;
    const toCenter = distance(eye, this.sceneCenter);
    const far = toCenter + reach;
    // Inside the scene the near plane cannot follow the bounds.
    const near = Math.max(toCenter - reach, far * 0.002);
    return { near, far };
  }

  zoomTo(box: BoundingBox, fraction = 0.85): void {
    if (!Number.isFinite(box.min[0])) return;
    this.center = boxCenter(box);
    const radius = Math.max(boxRadius(box), 1);
    const aspect = this.width / this.height;
    const vFov = (this.fov * Math.PI) / 180;
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * aspect);
    const distV = radius / Math.sin(vFov / 2);
    const distH = radius / Math.sin(hFov / 2);
    this.distance = Math.max(distV, distH) / fraction;
    this.pan = [0, 0, 0];
    this.near = Math.max(0.01, this.distance * 0.001);
    this.far = this.distance * 100;
  }

  beginRotate(x: number, y: number): void {
    this.dragging = true;
    this.panning = false;
    this.trackball.startDrag(x, y, 0, 0, this.width, this.height);
    this.trackRotation = quatIdentity();
  }

  beginPan(x: number, y: number): void {
    this.dragging = true;
    this.panning = true;
    this.lastX = x;
    this.lastY = y;
  }

  drag(x: number, y: number): void {
    if (!this.dragging) return;
    if (this.panning) {
      const scalePan = this.distance * 0.002;
      this.pan[0] += (x - this.lastX) * scalePan;
      this.pan[1] -= (y - this.lastY) * scalePan;
      this.lastX = x;
      this.lastY = y;
      return;
    }
    this.trackRotation = this.trackball.rollTo(x, y);
  }

  endDrag(): void {
    if (!this.dragging) return;
    if (!this.panning) {
      this.rotation = this.currentRotation();
      this.trackRotation = quatIdentity();
    }
    this.dragging = false;
    this.panning = false;
  }

  /**
   * Camera orientation including the drag in progress. The trackball turns
   * about the screen axes, so its rotation is applied in the camera's own
   * frame (on the right); on the left it would turn about the world axes,
   * which only agrees with the screen until the first rotation.
   */
  private currentRotation(): Quat {
    return quatMultiply(this.rotation, this.trackRotation);
  }

  zoom(delta: number): void {
    const factor = Math.exp(delta * 0.0015);
    this.distance = Math.min(1e5, Math.max(0.1, this.distance * factor));
  }

  viewProjectionMatrix(): { view: Mat4; projection: Mat4; mvp: Mat4 } {
    const rot = this.currentRotation();
    const rotMat = mat4FromQuat(rot);
    const right: Vec3 = [rotMat[0], rotMat[1], rotMat[2]];
    const upV: Vec3 = [rotMat[4], rotMat[5], rotMat[6]];
    const forward: Vec3 = [rotMat[8], rotMat[9], rotMat[10]];
    const target = add(
      this.center,
      add(scale(right, this.pan[0]), scale(upV, this.pan[1])),
    );
    const eye = add(target, scale(forward, this.distance));
    const view = mat4LookAt(eye, target, upV);
    const aspect = this.width / this.height;
    const { near, far } = this.clipPlanes(eye);
    let projection: Mat4;
    if (this.orthographic) {
      const halfH = this.distance * Math.tan((this.fov * Math.PI) / 360);
      const halfW = halfH * aspect;
      projection = mat4Orthographic(-halfW, halfW, -halfH, halfH, near, far);
    } else {
      projection = mat4Perspective(this.fov, aspect, near, far);
    }
    const mvp = mat4Multiply(projection, view);
    return { view, projection, mvp };
  }

  /** 3x3 world rotation of camera basis (right, up, forward as columns). */
  rotationBasis(): { right: Vec3; up: Vec3; forward: Vec3 } {
    const rot = this.currentRotation();
    const rotMat = mat4FromQuat(rot);
    return {
      right: [rotMat[0], rotMat[1], rotMat[2]],
      up: [rotMat[4], rotMat[5], rotMat[6]],
      forward: [rotMat[8], rotMat[9], rotMat[10]],
    };
  }

  /** Eye position in world space (for picking rays). */
  eyePosition(): Vec3 {
    const rot = this.currentRotation();
    const rotMat = mat4FromQuat(rot);
    const right: Vec3 = [rotMat[0], rotMat[1], rotMat[2]];
    const upV: Vec3 = [rotMat[4], rotMat[5], rotMat[6]];
    const forward: Vec3 = [rotMat[8], rotMat[9], rotMat[10]];
    const target = add(
      this.center,
      add(scale(right, this.pan[0]), scale(upV, this.pan[1])),
    );
    return add(target, scale(forward, this.distance));
  }

  /** Project a world-space point to CSS pixel coordinates (canvas client space). */
  projectToPixel(world: Vec3): { x: number; y: number; visible: boolean } {
    const { mvp } = this.viewProjectionMatrix();
    const x =
      mvp[0] * world[0] +
      mvp[4] * world[1] +
      mvp[8] * world[2] +
      mvp[12];
    const y =
      mvp[1] * world[0] +
      mvp[5] * world[1] +
      mvp[9] * world[2] +
      mvp[13];
    const z =
      mvp[2] * world[0] +
      mvp[6] * world[1] +
      mvp[10] * world[2] +
      mvp[14];
    const w =
      mvp[3] * world[0] +
      mvp[7] * world[1] +
      mvp[11] * world[2] +
      mvp[15];
    if (Math.abs(w) < 1e-12) return { x: 0, y: 0, visible: false };
    const ndcX = x / w;
    const ndcY = y / w;
    const ndcZ = z / w;
    return {
      x: (ndcX * 0.5 + 0.5) * this.width,
      y: (1 - (ndcY * 0.5 + 0.5)) * this.height,
      visible: ndcZ >= 0 && ndcZ <= 1 && ndcX >= -1.2 && ndcX <= 1.2,
    };
  }

  /**
   * Build a world-space ray from canvas pixel coordinates (CSS pixels).
   * Returns origin + normalized direction.
   */
  rayFromPixel(x: number, y: number): { origin: Vec3; direction: Vec3 } {
    const { mvp } = this.viewProjectionMatrix();
    const inv = mat4Invert(mvp);
    const origin = this.eyePosition();
    if (!inv) {
      return { origin, direction: [0, 0, -1] };
    }
    const ndcX = (x / this.width) * 2 - 1;
    const ndcY = 1 - (y / this.height) * 2;
    // WebGPU NDC z ∈ [0, 1]
    const near = transformPoint(inv, [ndcX, ndcY, 0]);
    const far = transformPoint(inv, [ndcX, ndcY, 1]);
    const direction = normalize(sub(far, near));
    return { origin: near, direction };
  }
}

function transformPoint(m: Mat4, p: Vec3): Vec3 {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  if (Math.abs(w) < 1e-12) return [x, y, z];
  return [x / w, y / w, z / w];
}
