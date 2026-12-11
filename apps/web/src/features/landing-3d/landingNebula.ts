import {
  createKeplerField,
  generateKeplerBufferData,
  type KeplerBufferData,
  type KeplerField,
  type KeplerLayer,
  type KeplerTint,
} from "../memory-3d/viewport/keplerField.ts";

/**
 * Layer recipe of the landing spectacle: a hot nucleus, seven interleaved
 * worldline rings at different tilts, a spiral accretion disk with Cassini
 * divisions, an isotropic halo and a deep-space dust veil.
 */

const NUCLEUS: readonly KeplerTint[] = [
  [1.0, 0.91, 0.76],
  [0.92, 0.91, 0.95],
  [0.94, 0.74, 0.52],
];

// Diffuse layers stay strictly in the gold / silver-blue family: violet is
// reserved for one accent ring and the backdrop haze so it reads as an accent.
const DISK: readonly KeplerTint[] = [
  [1.0, 0.86, 0.66],
  [0.92, 0.66, 0.42],
  [0.4, 0.6, 0.94],
  [0.74, 0.8, 0.92],
];

const HALO: readonly KeplerTint[] = [
  [0.4, 0.56, 0.9],
  [0.74, 0.78, 0.9],
  [0.88, 0.7, 0.5],
];

const DUST: readonly KeplerTint[] = [
  [0.42, 0.56, 0.86],
  [0.76, 0.8, 0.9],
  [0.86, 0.7, 0.52],
];

const RING_SPECS: readonly {
  readonly radius: number;
  readonly width: number;
  readonly inclination: number;
  readonly node: number;
  readonly brightness: number;
  readonly size: number;
  readonly palette: readonly KeplerTint[];
}[] = [
  // Hero A — luminous ice-sapphire inner ring (clears the full-scale singularity disk)
  {
    radius: 2.55,
    width: 0.11,
    inclination: 0.3,
    node: 0.2,
    brightness: 0.5,
    size: 0.049,
    palette: [
      [0.36, 0.72, 1.0],
      [0.7, 0.89, 1.0],
    ],
  },
  // The single violet accent — twilight indigo-violet arc
  {
    radius: 3.12,
    width: 0.14,
    inclination: -0.44,
    node: 1.4,
    brightness: 0.34,
    size: 0.044,
    palette: [
      [0.48, 0.38, 0.96],
      [0.74, 0.6, 0.98],
    ],
  },
  // Hero B — burnished stellar gold primary worldline ring
  {
    radius: 3.8,
    width: 0.13,
    inclination: 0.66,
    node: 2.6,
    brightness: 0.56,
    size: 0.052,
    palette: [
      [1.0, 0.72, 0.34],
      [1.0, 0.88, 0.62],
    ],
  },
  // Warm secondary — copper with a faint rose blush
  {
    radius: 4.42,
    width: 0.15,
    inclination: -0.2,
    node: 3.9,
    brightness: 0.38,
    size: 0.047,
    palette: [
      [0.9, 0.5, 0.44],
      [0.98, 0.74, 0.56],
    ],
  },
  // Grand sweeping arc — deep ultramarine sapphire
  {
    radius: 5.42,
    width: 0.13,
    inclination: 0.86,
    node: 5.1,
    brightness: 0.44,
    size: 0.047,
    palette: [
      [0.3, 0.54, 0.98],
      [0.62, 0.8, 1.0],
    ],
  },
  // Outer astrolabe rim — glacial aquamarine-blue
  {
    radius: 6.24,
    width: 0.16,
    inclination: -0.6,
    node: 0.9,
    brightness: 0.3,
    size: 0.044,
    palette: [
      [0.36, 0.72, 0.88],
      [0.7, 0.88, 0.96],
    ],
  },
  // Outer veil — steel blue fading into burnished bronze
  {
    radius: 7.25,
    width: 0.2,
    inclination: 0.36,
    node: 2.2,
    brightness: 0.34,
    size: 0.046,
    palette: [
      [0.56, 0.66, 0.9],
      [0.96, 0.7, 0.46],
    ],
  },
];

const NUCLEUS_LAYER: KeplerLayer = {
  count: 12_000,
  radiusMin: 0.06,
  radiusMax: 1.5,
  radialBias: 2.35,
  inclination: 0,
  inclinationSpread: Math.PI / 2,
  nodeAngle: 0,
  nodeSpread: Math.PI,
  eccentricity: 0.16,
  thickness: 0.92,
  size: 0.072,
  sizeJitter: 0.5,
  brightness: 0.2,
  brightnessJitter: 0.38,
  spin: 1,
  arms: 0,
  waveStrength: 0,
  flareRate: 0.032,
  gaps: [],
  palette: NUCLEUS,
  // The nucleus star cluster hands the stage over to the raymarched singularity
  // as the camera pushes in: it dissolves completely by `uClose = 1` so no pale
  // cotton ball is ever left behind at the centre.
  closeRetention: 0.0,
  drift: 0,
};

const DISK_LAYER: KeplerLayer = {
  count: 32_000,
  radiusMin: 2.18,
  radiusMax: 6.9,
  radialBias: 0.85,
  inclination: 0.06,
  inclinationSpread: 0.03,
  nodeAngle: 0,
  nodeSpread: 0.05,
  eccentricity: 0.05,
  thickness: 0.022,
  size: 0.046,
  sizeJitter: 0.5,
  brightness: 0.46,
  brightnessJitter: 0.4,
  spin: 1,
  arms: 2,
  waveStrength: 0.6,
  flareRate: 0.026,
  gaps: [
    [3.08, 3.34],
    [4.76, 5.02],
  ],
  palette: DISK,
  closeRetention: 0.55,
  drift: 0,
};

const HALO_LAYER: KeplerLayer = {
  count: 7_000,
  radiusMin: 2.2,
  radiusMax: 7.6,
  radialBias: 1,
  inclination: 0,
  inclinationSpread: Math.PI / 2,
  nodeAngle: 0,
  nodeSpread: Math.PI,
  eccentricity: 0.1,
  thickness: 0.8,
  size: 0.04,
  sizeJitter: 0.5,
  brightness: 0.23,
  brightnessJitter: 0.45,
  spin: 0.8,
  arms: 0,
  waveStrength: 0,
  flareRate: 0.012,
  gaps: [],
  palette: HALO,
  closeRetention: 0.2,
  drift: 0.05,
};

const DUST_LAYER: KeplerLayer = {
  count: 16_000,
  radiusMin: 8,
  radiusMax: 27,
  radialBias: 0.8,
  inclination: 0,
  inclinationSpread: Math.PI / 2,
  nodeAngle: 0,
  nodeSpread: Math.PI,
  eccentricity: 0.08,
  thickness: 0.75,
  size: 0.06,
  sizeJitter: 0.55,
  brightness: 0.31,
  brightnessJitter: 0.5,
  spin: 0.6,
  arms: 0,
  waveStrength: 0,
  flareRate: 0.022,
  gaps: [],
  palette: DUST,
  closeRetention: 0.2,
  drift: 0.08,
};

function ringLayers(): KeplerLayer[] {
  return RING_SPECS.map((ring, index) => ({
    count: 5_200,
    radiusMin: ring.radius - ring.width,
    radiusMax: ring.radius + ring.width,
    radialBias: 1,
    inclination: ring.inclination,
    inclinationSpread: 0.014,
    nodeAngle: ring.node,
    nodeSpread: 0.022,
    eccentricity: 0.07 + (index % 3) * 0.03,
    thickness: 0.012,
    size: ring.size,
    sizeJitter: 0.45,
    brightness: ring.brightness,
    brightnessJitter: 0.38,
    spin: 1,
    arms: 2,
    waveStrength: 0.32,
    flareRate: 0.026,
    gaps: [],
    palette: ring.palette,
    closeRetention: 0.68,
    drift: 0,
  }));
}

/** Total particle budget of the landing spectacle. */
export const LANDING_PARTICLE_COUNT =
  NUCLEUS_LAYER.count +
  DISK_LAYER.count +
  HALO_LAYER.count +
  DUST_LAYER.count +
  RING_SPECS.length * 5_200;

const LANDING_SEED = 0x51f15e;
const LANDING_LAYERS: readonly KeplerLayer[] = [
  NUCLEUS_LAYER,
  DISK_LAYER,
  ...ringLayers(),
  HALO_LAYER,
  DUST_LAYER,
];

let cachedLandingBufferData: KeplerBufferData | null = null;

function getLandingBufferData(): KeplerBufferData {
  if (!cachedLandingBufferData) {
    cachedLandingBufferData = generateKeplerBufferData(
      LANDING_LAYERS,
      LANDING_SEED,
    );
  }
  return cachedLandingBufferData;
}

export function createLandingNebula(): KeplerField {
  return createKeplerField({
    layers: LANDING_LAYERS,
    seed: LANDING_SEED,
    cachedData: getLandingBufferData(),
    kepler: 0.9,
    softening: 0.5,
    patternSpeed: 0.09,
    nearFadeStart: 1.2,
    nearFadeEnd: 2.9,
    heatRadius: 1.6,
    near: 1.5,
    far: 30,
    brightness: 1,
    saturationMin: 0.74,
    saturationMax: 1.14,
    heatTint: [1.0, 0.93, 0.82],
    // The black hole's event-horizon mask writes depth, so rings passing in
    // front of it stay visible while everything behind it is culled.
    depthTest: true,
  });
}
