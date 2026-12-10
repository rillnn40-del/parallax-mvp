import { Vector3, type Camera, type Object3D } from "three";

const scratch = new Vector3();

/**
 * Screen-space picking for particle clouds.
 *
 * Raycasting `THREE.Points` needs a world-space threshold that drifts with
 * distance, so we project the candidate nodes instead and take the nearest one
 * within a pixel radius — stable at any zoom level and cheap for <= 300 nodes.
 */
export function pickNearestIndex(
  object: Object3D,
  positions: Float32Array,
  count: number,
  camera: Camera,
  width: number,
  height: number,
  ndcX: number,
  ndcY: number,
  maxDistancePx: number,
): number {
  const pointerX = (ndcX * 0.5 + 0.5) * width;
  const pointerY = (1 - (ndcY * 0.5 + 0.5)) * height;
  let bestIndex = -1;
  let bestDistance = maxDistancePx * maxDistancePx;

  for (let i = 0; i < count; i += 1) {
    const offset = i * 3;
    scratch
      .set(
        positions[offset] ?? 0,
        positions[offset + 1] ?? 0,
        positions[offset + 2] ?? 0,
      )
      .applyMatrix4(object.matrixWorld)
      .project(camera);

    if (scratch.z < -1 || scratch.z > 1) {
      continue;
    }

    const screenX = (scratch.x * 0.5 + 0.5) * width;
    const screenY = (1 - (scratch.y * 0.5 + 0.5)) * height;
    const dx = screenX - pointerX;
    const dy = screenY - pointerY;
    const distance = dx * dx + dy * dy;
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = i;
    }
  }

  return bestIndex;
}
