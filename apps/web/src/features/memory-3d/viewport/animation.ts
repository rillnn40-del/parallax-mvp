/** Frame-rate independent damping helpers for camera and attribute animation. */

/** Hermite ramp between two edges, clamped to `[0, 1]`. */
export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** Exponential approach factor for a given rate and frame delta. */
export function dampFactor(rate: number, deltaSeconds: number): number {
  return 1 - Math.exp(-rate * Math.min(deltaSeconds, 0.1));
}

/** Moves `current` towards `target` by one damped step. */
export function dampScalar(
  current: number,
  target: number,
  rate: number,
  deltaSeconds: number,
): number {
  return current + (target - current) * dampFactor(rate, deltaSeconds);
}

export interface ApproachResult {
  readonly changed: boolean;
  readonly moving: boolean;
}

/**
 * Moves every element of `current` towards `target` in place.
 * Passing a non-finite `rate` snaps immediately (for `prefers-reduced-motion`).
 */
export function approachArray(
  current: Float32Array,
  target: Float32Array,
  rate: number,
  deltaSeconds: number,
): ApproachResult {
  if (!Number.isFinite(rate)) {
    let changed = false;
    for (let i = 0; i < current.length; i += 1) {
      const to = target[i] ?? 0;
      if (current[i] !== to) {
        current[i] = to;
        changed = true;
      }
    }
    return { changed, moving: false };
  }

  const factor = dampFactor(rate, deltaSeconds);
  let changed = false;
  let moving = false;
  for (let i = 0; i < current.length; i += 1) {
    const from = current[i] ?? 0;
    const to = target[i] ?? 0;
    if (Math.abs(to - from) <= 0.0001) {
      continue;
    }
    const next = from + (to - from) * factor;
    if (Math.abs(to - next) <= 0.002) {
      current[i] = to;
      changed = true;
    } else {
      current[i] = next;
      changed = true;
      moving = true;
    }
  }
  return { changed, moving };
}
