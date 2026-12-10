import type {
  MemoryCategory,
  MemoryProjectionMode,
  Position3d,
} from "@parallax/shared";

export interface ProjectableMemoryItem {
  readonly id: string;
  readonly category: MemoryCategory;
  readonly salience: number;
  readonly embedding: Float32Array | null;
}

export interface MemoryProjectionResult {
  readonly projectionMode: MemoryProjectionMode;
  readonly positions: Map<string, Position3d>;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const MAX_AXIS_EXTENT = 0.92;
const EIGENVALUE_EPSILON = 1e-9;
const NORM_EPSILON = 1e-12;
const POWER_ITER_MAX = 80;
const POWER_ITER_TOL = 1e-11;

const INV_SQRT3 = 1 / Math.sqrt(3);

const CATEGORY_ANCHORS: Readonly<Record<MemoryCategory, readonly [number, number, number]>> = {
  episodic: [INV_SQRT3, INV_SQRT3, INV_SQRT3],
  fact: [-INV_SQRT3, INV_SQRT3, -INV_SQRT3],
  relationship: [-INV_SQRT3, -INV_SQRT3, INV_SQRT3],
  world_state: [INV_SQRT3, -INV_SQRT3, -INV_SQRT3],
};

const CATEGORY_PHASE_RAD: Readonly<Record<MemoryCategory, number>> = {
  episodic: 0.25,
  fact: 1.82,
  relationship: 3.39,
  world_state: 4.96,
};

function sanitizeCoord(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value < -1) {
    return -1;
  }
  if (value > 1) {
    return 1;
  }
  return value === 0 ? 0 : value;
}

function clampExtent(value: number, limit: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value < -limit) {
    return -limit;
  }
  if (value > limit) {
    return limit;
  }
  return value === 0 ? 0 : value;
}

function toPosition3d(x: number, y: number, z: number): Position3d {
  return [sanitizeCoord(x), sanitizeCoord(y), sanitizeCoord(z)];
}

function sanitizeSalience(salience: number): number {
  if (!Number.isFinite(salience)) {
    return 0.5;
  }
  if (salience < 0) {
    return 0;
  }
  if (salience > 1) {
    return 1;
  }
  return salience;
}

function hashString32(input: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  // Murmur3 fmix32 avalanche finalizer eliminates trailing-char linear correlation
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  return hash >>> 0;
}

function isValidEmbedding(vec: Float32Array | null): vec is Float32Array {
  if (vec === null || vec.length < 3) {
    return false;
  }
  let normSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const val = vec[i] ?? Number.NaN;
    if (!Number.isFinite(val)) {
      return false;
    }
    normSq += val * val;
  }
  return Number.isFinite(normSq) && normSq > NORM_EPSILON;
}

function computeTopology3dPositions(
  items: ReadonlyArray<ProjectableMemoryItem>,
): Map<string, Position3d> {
  const positions = new Map<string, Position3d>();
  if (items.length === 0) {
    return positions;
  }

  const byCategory = new Map<MemoryCategory, ProjectableMemoryItem[]>();
  for (const item of items) {
    const bucket = byCategory.get(item.category);
    if (bucket) {
      bucket.push(item);
    } else {
      byCategory.set(item.category, [item]);
    }
  }

  for (const [category, bucket] of byCategory) {
    bucket.sort((a, b) => a.id.localeCompare(b.id));
    const anchor = CATEGORY_ANCHORS[category];
    const phase = CATEGORY_PHASE_RAD[category];
    const count = bucket.length;

    for (let i = 0; i < count; i += 1) {
      const item = bucket[i]!;
      const salience = sanitizeSalience(item.salience);

      if (count === 1) {
        const radialScale = 0.44 + (1 - salience) * 0.18;
        positions.set(
          item.id,
          toPosition3d(
            clampExtent(anchor[0] * radialScale, MAX_AXIS_EXTENT),
            clampExtent(anchor[1] * radialScale, MAX_AXIS_EXTENT),
            clampExtent(anchor[2] * radialScale, MAX_AXIS_EXTENT),
          ),
        );
        continue;
      }

      const t = (i + 0.5) / count;
      const yLocal = 1 - 2 * t;
      const ring = Math.sqrt(Math.max(0, 1 - yLocal * yLocal));
      const theta = GOLDEN_ANGLE * i + phase;
      const xLocal = Math.cos(theta) * ring;
      const zLocal = Math.sin(theta) * ring;

      const anchorOffset = 0.46;
      const orbitalRadius = 0.14 + (1 - salience) * 0.24;

      const x = anchor[0] * anchorOffset + xLocal * orbitalRadius;
      const y = anchor[1] * anchorOffset + yLocal * orbitalRadius;
      const z = anchor[2] * anchorOffset + zLocal * orbitalRadius;

      positions.set(
        item.id,
        toPosition3d(
          clampExtent(x, MAX_AXIS_EXTENT),
          clampExtent(y, MAX_AXIS_EXTENT),
          clampExtent(z, MAX_AXIS_EXTENT),
        ),
      );
    }
  }

  return positions;
}

function assignResidualSphericalPositions(
  residualItems: ReadonlyArray<ProjectableMemoryItem>,
  positions: Map<string, Position3d>,
): void {
  if (residualItems.length === 0) {
    return;
  }
  const sorted = [...residualItems].sort((a, b) => a.id.localeCompare(b.id));
  const count = sorted.length;

  for (let i = 0; i < count; i += 1) {
    const item = sorted[i]!;
    const salience = sanitizeSalience(item.salience);
    const t = (i + 0.5) / count;
    const y = 1 - 2 * t;
    const ring = Math.sqrt(Math.max(0, 1 - y * y));
    const seedPhase = (hashString32(item.id) % 360) * (Math.PI / 180);
    const theta = GOLDEN_ANGLE * i + seedPhase;
    const radius = 0.72 + (1 - salience) * 0.16;

    positions.set(
      item.id,
      toPosition3d(
        clampExtent(Math.cos(theta) * ring * radius, MAX_AXIS_EXTENT),
        clampExtent(y * radius, MAX_AXIS_EXTENT),
        clampExtent(Math.sin(theta) * ring * radius, MAX_AXIS_EXTENT),
      ),
    );
  }
}

function dotVec(a: Float64Array, b: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += (a[i] ?? 0) * (b[i] ?? 0);
  }
  return sum;
}

function matVecMul(
  matrix: Float64Array,
  size: number,
  vec: Float64Array,
  out: Float64Array,
): void {
  for (let i = 0; i < size; i += 1) {
    let sum = 0;
    const rowOffset = i * size;
    for (let j = 0; j < size; j += 1) {
      sum += (matrix[rowOffset + j] ?? 0) * (vec[j] ?? 0);
    }
    out[i] = sum;
  }
}

function orthogonalizeInPlace(
  vec: Float64Array,
  basis: ReadonlyArray<Float64Array>,
): void {
  // Two passes of Modified Gram-Schmidt prevent floating-point drift
  for (let pass = 0; pass < 2; pass += 1) {
    for (const b of basis) {
      const proj = dotVec(vec, b);
      for (let i = 0; i < vec.length; i += 1) {
        vec[i] = (vec[i] ?? 0) - proj * (b[i] ?? 0);
      }
    }
  }
}

function normalizeInPlace(vec: Float64Array): number {
  const normSq = dotVec(vec, vec);
  if (!Number.isFinite(normSq) || normSq <= NORM_EPSILON) {
    return 0;
  }
  const norm = Math.sqrt(normSq);
  for (let i = 0; i < vec.length; i += 1) {
    vec[i] = (vec[i] ?? 0) / norm;
  }
  return norm;
}

function createInitialVector(
  deflated: Float64Array,
  embeddedItems: ReadonlyArray<ProjectableMemoryItem>,
  componentIndex: number,
  basis: ReadonlyArray<Float64Array>,
): Float64Array | null {
  const size = embeddedItems.length;
  const candidate = new Float64Array(size);
  const probe = new Float64Array(size);

  for (let i = 0; i < size; i += 1) {
    const h = hashString32(
      `pc${String(componentIndex)}:${String(i)}:${embeddedItems[i]!.id}`,
    );
    candidate[i] = (h % 20001) / 10000 - 1;
  }
  orthogonalizeInPlace(candidate, basis);
  if (normalizeInPlace(candidate) > 1e-6) {
    matVecMul(deflated, size, candidate, probe);
    orthogonalizeInPlace(probe, basis);
    if (normalizeInPlace(probe) > NORM_EPSILON) {
      return probe;
    }
  }

  // Exact fallback over standard basis: guarantees finding any non-null eigenspace
  for (let e = 0; e < size; e += 1) {
    candidate.fill(0);
    candidate[e] = 1;
    orthogonalizeInPlace(candidate, basis);
    if (normalizeInPlace(candidate) <= 1e-6) {
      continue;
    }
    matVecMul(deflated, size, candidate, probe);
    orthogonalizeInPlace(probe, basis);
    if (normalizeInPlace(probe) > NORM_EPSILON) {
      return new Float64Array(probe);
    }
  }

  return null;
}

function canonicalizeSign(vec: Float64Array): void {
  let pivotIndex = 0;
  let pivotAbs = -1;
  for (let i = 0; i < vec.length; i += 1) {
    const absVal = Math.abs(vec[i] ?? 0);
    if (absVal > pivotAbs) {
      pivotAbs = absVal;
      pivotIndex = i;
    }
  }
  if ((vec[pivotIndex] ?? 0) < 0) {
    for (let i = 0; i < vec.length; i += 1) {
      vec[i] = -(vec[i] ?? 0);
    }
  }
}

function tryProjectSemanticPca3d(
  items: ReadonlyArray<ProjectableMemoryItem>,
): Map<string, Position3d> | null {
  if (items.length < 4) {
    return null;
  }

  const dimCounts = new Map<number, number>();
  for (const item of items) {
    if (isValidEmbedding(item.embedding)) {
      const dim = item.embedding.length;
      dimCounts.set(dim, (dimCounts.get(dim) ?? 0) + 1);
    }
  }

  let dominantDim = 0;
  let dominantCount = 0;
  for (const [dim, count] of dimCounts) {
    if (count > dominantCount || (count === dominantCount && dim > dominantDim)) {
      dominantDim = dim;
      dominantCount = count;
    }
  }

  if (dominantDim < 3 || dominantCount < 4) {
    return null;
  }

  const embeddedItems: ProjectableMemoryItem[] = [];
  const residualItems: ProjectableMemoryItem[] = [];
  for (const item of items) {
    if (
      isValidEmbedding(item.embedding) &&
      item.embedding.length === dominantDim
    ) {
      embeddedItems.push(item);
    } else {
      residualItems.push(item);
    }
  }

  embeddedItems.sort((a, b) => a.id.localeCompare(b.id));
  const m = embeddedItems.length;
  const d = dominantDim;

  // Mean-center embeddings
  const mean = new Float64Array(d);
  for (let i = 0; i < m; i += 1) {
    const emb = embeddedItems[i]!.embedding!;
    for (let col = 0; col < d; col += 1) {
      mean[col] = (mean[col] ?? 0) + (emb[col] ?? 0);
    }
  }
  for (let col = 0; col < d; col += 1) {
    mean[col] = (mean[col] ?? 0) / m;
  }

  const centered = new Float64Array(m * d);
  for (let i = 0; i < m; i += 1) {
    const emb = embeddedItems[i]!.embedding!;
    const rowOffset = i * d;
    for (let col = 0; col < d; col += 1) {
      centered[rowOffset + col] = (emb[col] ?? 0) - (mean[col] ?? 0);
    }
  }

  // Symmetric M x M centered Gram matrix G = X_c X_c^T (O(M^2 * D), fast for M <= 300)
  const gram = new Float64Array(m * m);
  for (let i = 0; i < m; i += 1) {
    const rowI = i * d;
    for (let j = i; j < m; j += 1) {
      const rowJ = j * d;
      let sum = 0;
      for (let col = 0; col < d; col += 1) {
        sum += (centered[rowI + col] ?? 0) * (centered[rowJ + col] ?? 0);
      }
      gram[i * m + j] = sum;
      gram[j * m + i] = sum;
    }
  }

  const deflated = new Float64Array(gram);
  const basis: Float64Array[] = [];
  const eigenvalues: number[] = [0, 0, 0];
  const scratch = new Float64Array(m);

  for (let comp = 0; comp < 3; comp += 1) {
    const vec = createInitialVector(deflated, embeddedItems, comp, basis);
    if (!vec) {
      break;
    }

    let convergedNorm = 0;
    for (let iter = 0; iter < POWER_ITER_MAX; iter += 1) {
      matVecMul(deflated, m, vec, scratch);
      orthogonalizeInPlace(scratch, basis);
      convergedNorm = normalizeInPlace(scratch);
      if (convergedNorm <= NORM_EPSILON) {
        break;
      }
      const alignment = Math.abs(dotVec(vec, scratch));
      vec.set(scratch);
      if (alignment > 1 - POWER_ITER_TOL) {
        break;
      }
    }

    if (convergedNorm <= NORM_EPSILON) {
      break;
    }

    canonicalizeSign(vec);
    matVecMul(gram, m, vec, scratch);
    const eigenvalue = dotVec(vec, scratch);

    if (!Number.isFinite(eigenvalue) || eigenvalue <= EIGENVALUE_EPSILON) {
      break;
    }

    eigenvalues[comp] = eigenvalue;
    basis.push(vec);

    // Hotelling deflation on working copy
    for (let i = 0; i < m; i += 1) {
      const ui = vec[i] ?? 0;
      const rowOffset = i * m;
      for (let j = 0; j < m; j += 1) {
        deflated[rowOffset + j] =
          (deflated[rowOffset + j] ?? 0) - eigenvalue * ui * (vec[j] ?? 0);
      }
    }
  }

  // Degenerate covariance guard: require at least 2 non-degenerate principal axes
  if (
    (eigenvalues[0] ?? 0) <= EIGENVALUE_EPSILON ||
    (eigenvalues[1] ?? 0) <= EIGENVALUE_EPSILON
  ) {
    return null;
  }

  // Project scores: for G u = lambda u, scores = X_c v = sqrt(lambda) * u
  const axisCoords: [Float64Array, Float64Array, Float64Array] = [
    new Float64Array(m),
    new Float64Array(m),
    new Float64Array(m),
  ];

  for (let comp = 0; comp < 3; comp += 1) {
    const lambda = eigenvalues[comp] ?? 0;
    const eigenVec = basis[comp];
    const targetAxis = axisCoords[comp]!;

    if (lambda > EIGENVALUE_EPSILON && eigenVec) {
      const scale = Math.sqrt(lambda);
      let maxAbs = 0;
      for (let i = 0; i < m; i += 1) {
        const score = scale * (eigenVec[i] ?? 0);
        targetAxis[i] = score;
        const absScore = Math.abs(score);
        if (absScore > maxAbs) {
          maxAbs = absScore;
        }
      }
      if (maxAbs > NORM_EPSILON) {
        for (let i = 0; i < m; i += 1) {
          targetAxis[i] = clampExtent(
            ((targetAxis[i] ?? 0) / maxAbs) * MAX_AXIS_EXTENT,
            MAX_AXIS_EXTENT,
          );
        }
      } else {
        targetAxis.fill(0);
      }
    } else {
      // Strictly coplanar 2D embedding set: preserve clean finite Z spread from salience
      for (let i = 0; i < m; i += 1) {
        const salience = sanitizeSalience(embeddedItems[i]!.salience);
        targetAxis[i] = clampExtent((salience - 0.5) * 0.3, MAX_AXIS_EXTENT);
      }
    }
  }

  const positions = new Map<string, Position3d>();
  for (let i = 0; i < m; i += 1) {
    positions.set(
      embeddedItems[i]!.id,
      toPosition3d(
        axisCoords[0][i] ?? 0,
        axisCoords[1][i] ?? 0,
        axisCoords[2][i] ?? 0,
      ),
    );
  }

  assignResidualSphericalPositions(residualItems, positions);
  return positions;
}

/**
 * Deterministically projects memory items to finite normalized 3D coordinates in [-1, 1]^3.
 * Uses Top-3 PCA over centered Gram matrix when >= 4 non-degenerate matching embeddings exist;
 * otherwise falls back seamlessly to deterministic category-clustered Fibonacci topology.
 */
export function projectMemoriesTo3d(
  items: ReadonlyArray<ProjectableMemoryItem>,
): MemoryProjectionResult {
  if (items.length === 0) {
    return {
      projectionMode: "topology-3d",
      positions: new Map<string, Position3d>(),
    };
  }

  const pcaPositions = tryProjectSemanticPca3d(items);
  if (pcaPositions !== null) {
    return {
      projectionMode: "semantic-pca-3d",
      positions: pcaPositions,
    };
  }

  return {
    projectionMode: "topology-3d",
    positions: computeTopology3dPositions(items),
  };
}
