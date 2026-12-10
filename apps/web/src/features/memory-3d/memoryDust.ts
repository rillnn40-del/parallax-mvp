import {
  createKeplerField,
  type KeplerField,
  type KeplerLayer,
  type KeplerTint,
} from "./viewport/keplerField.ts";

/**
 * Background veil of the memory cosmos: a faint Keplerian band that frames the
 * graph plus an isotropic deep-space shell. It stays dim by design so the
 * memory cores remain the brightest objects on screen.
 */

const BAND_PALETTE: readonly KeplerTint[] = [
  [0.42, 0.5, 1.0],
  [0.58, 0.42, 0.95],
  [0.3, 0.62, 0.86],
];

const SHELL_PALETTE: readonly KeplerTint[] = [
  [0.3, 0.36, 0.8],
  [0.5, 0.32, 0.72],
  [0.24, 0.5, 0.62],
];

const BAND_LAYER: KeplerLayer = {
  count: 5_000,
  radiusMin: 2.7,
  radiusMax: 5.6,
  radialBias: 0.9,
  inclination: 0.14,
  inclinationSpread: 0.08,
  nodeAngle: 0.4,
  nodeSpread: 0.2,
  eccentricity: 0.06,
  thickness: 0.05,
  size: 0.03,
  sizeJitter: 0.5,
  brightness: 0.36,
  brightnessJitter: 0.4,
  spin: 1,
  arms: 2,
  waveStrength: 0.4,
  flareRate: 0.012,
  gaps: [[3.62, 3.86]],
  palette: BAND_PALETTE,
  closeRetention: 1,
  drift: 0,
};

const SHELL_LAYER: KeplerLayer = {
  count: 9_000,
  radiusMin: 5.6,
  radiusMax: 16,
  radialBias: 0.85,
  inclination: 0,
  inclinationSpread: Math.PI / 2,
  nodeAngle: 0,
  nodeSpread: Math.PI,
  eccentricity: 0.08,
  thickness: 0.72,
  size: 0.045,
  sizeJitter: 0.55,
  brightness: 0.26,
  brightnessJitter: 0.5,
  spin: 0.6,
  arms: 0,
  waveStrength: 0,
  flareRate: 0.015,
  gaps: [],
  palette: SHELL_PALETTE,
  closeRetention: 1,
  drift: 0.06,
};

/** Total background particle budget of the memory cosmos. */
export const MEMORY_DUST_COUNT = BAND_LAYER.count + SHELL_LAYER.count;

export function createMemoryDust(brightness = 1): KeplerField {
  return createKeplerField({
    layers: [BAND_LAYER, SHELL_LAYER],
    seed: 0x2f6e2b,
    kepler: 0.55,
    softening: 0.8,
    patternSpeed: 0.06,
    nearFadeStart: 0.6,
    nearFadeEnd: 1.8,
    heatRadius: 0.4,
    near: 1.5,
    far: 22,
    brightness,
  });
}
