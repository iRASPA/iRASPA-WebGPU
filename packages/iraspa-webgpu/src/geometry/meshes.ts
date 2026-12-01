export interface MeshData {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint16Array;
}

/** UV sphere matching iRASPA SphereGeometry algorithm. */
export function createSphereMesh(radius = 1, slices = 16): MeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];

  for (let stack = 0; stack <= slices; stack++) {
    for (let slice = 0; slice < slices; slice++) {
      const theta = (stack * Math.PI) / slices;
      const phi = (slice * 2 * Math.PI) / slices;
      const sinTheta = Math.sin(theta);
      const cosTheta = Math.cos(theta);
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);
      const nx = cosPhi * sinTheta;
      const ny = sinPhi * sinTheta;
      const nz = cosTheta;
      normals.push(nx, ny, nz);
      positions.push(radius * nx, radius * ny, radius * nz);
    }
  }

  for (let stack = 0; stack < slices; stack++) {
    for (let slice = 0; slice < slices; slice++) {
      const next = (slice + 1) % slices;
      const a = stack * slices + slice;
      const b = stack * slices + next;
      const c = (stack + 1) * slices + slice;
      const d = (stack + 1) * slices + next;
      indices.push(a, c, b, b, c, d);
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}

/**
 * Unit capped cylinder along Y from 0..1 (iRASPA CappedCylinderSingleBondGeometry).
 * Vertex shader scales/orients using bond endpoints.
 */
export function createCappedCylinderMesh(radius = 1, slices = 16): MeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const delta = (2 * Math.PI) / slices;

  for (let i = 0; i < slices; i++) {
    const cosT = Math.cos(delta * i);
    const sinT = Math.sin(delta * i);
    positions.push(radius * cosT, 0, radius * sinT);
    normals.push(cosT, 0, sinT);
    positions.push(radius * cosT, 1, radius * sinT);
    normals.push(cosT, 0, sinT);
  }

  const bottomCenter = positions.length / 3;
  positions.push(0, 0, 0);
  normals.push(0, -1, 0);
  for (let i = 0; i < slices; i++) {
    const cosT = Math.cos(delta * i);
    const sinT = Math.sin(delta * i);
    positions.push(radius * cosT, 0, radius * sinT);
    normals.push(0, -1, 0);
  }

  const topCenter = positions.length / 3;
  positions.push(0, 1, 0);
  normals.push(0, 1, 0);
  for (let i = 0; i < slices; i++) {
    const cosT = Math.cos(delta * i);
    const sinT = Math.sin(delta * i);
    positions.push(radius * cosT, 1, radius * sinT);
    normals.push(0, 1, 0);
  }

  for (let i = 0; i < slices; i++) {
    const i0 = 2 * i;
    const i1 = 2 * ((i + 1) % slices);
    indices.push(i0, i0 + 1, i1, i1, i0 + 1, i1 + 1);
  }

  for (let i = 0; i < slices; i++) {
    const a = bottomCenter + 1 + i;
    const b = bottomCenter + 1 + ((i + 1) % slices);
    indices.push(bottomCenter, b, a);
  }

  for (let i = 0; i < slices; i++) {
    const a = topCenter + 1 + i;
    const b = topCenter + 1 + ((i + 1) % slices);
    indices.push(topCenter, a, b);
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}
