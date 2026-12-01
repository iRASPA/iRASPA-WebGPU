import type { Vec3 } from "./vec3";
import { quatFromAxisAngle, quatIdentity, type Quat } from "./quat";

/**
 * Virtual trackball (ported from iRASPA-QT trackball.cpp).
 */
export class TrackBall {
  private radius = 0;
  private centerX = 0;
  private centerY = 0;
  private start: Vec3 = [0, 0, 0];
  private readonly tol = 0.001;

  startDrag(
    x: number,
    y: number,
    originX: number,
    originY: number,
    width: number,
    height: number,
  ): void {
    this.radius = Math.min(width, height) * 0.5;
    this.centerX = originX + width * 0.5;
    this.centerY = originY + height * 0.5;

    const sx = x - this.centerX;
    const sy = this.centerY - y;
    const xxyy = sx * sx + sy * sy;
    const r2 = this.radius * this.radius;
    this.start = [sx, sy, xxyy > r2 ? 0 : Math.sqrt(r2 - xxyy)];
  }

  rollTo(x: number, y: number): Quat {
    const ex = x - this.centerX;
    const ey = this.centerY - y;
    if (
      Math.abs(ex - this.start[0]) < this.tol &&
      Math.abs(ey - this.start[1]) < this.tol
    ) {
      return quatIdentity();
    }

    const xxyy = ex * ex + ey * ey;
    const r2 = this.radius * this.radius;
    const end: Vec3 = [ex, ey, xxyy > r2 ? 0 : Math.sqrt(r2 - xxyy)];

    const axis: Vec3 = [
      this.start[1] * end[2] - this.start[2] * end[1],
      this.start[2] * end[0] - this.start[0] * end[2],
      this.start[0] * end[1] - this.start[1] * end[0],
    ];
    const axisLen = Math.hypot(axis[0], axis[1], axis[2]);
    if (axisLen < 1e-12) return quatIdentity();

    const ls = Math.hypot(this.start[0], this.start[1], this.start[2]);
    const le = Math.hypot(end[0], end[1], end[2]);
    const cosAng = Math.min(
      1,
      Math.max(
        -1,
        (this.start[0] * end[0] + this.start[1] * end[1] + this.start[2] * end[2]) /
          (ls * le),
      ),
    );
    const sinAng = axisLen / (ls * le);
    // Negate so drag feels like grabbing the model (not the camera).
    const angle = -Math.atan2(sinAng, cosAng);
    return quatFromAxisAngle(
      [axis[0] / axisLen, axis[1] / axisLen, axis[2] / axisLen],
      angle,
    );
  }
}
