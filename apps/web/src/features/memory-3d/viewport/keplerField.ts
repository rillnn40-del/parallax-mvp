import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Points,
  ShaderMaterial,
  Vector4,
} from "three";
import { GLSL_CURL_FLOW } from "./glsl.ts";

/**
 * Pure-GPU Keplerian particle field.
 *
 * Every particle carries static orbital elements as vertex attributes; all
 * motion (differential rotation, density waves, ripples, the faint breathing
 * of the outer veil) is evaluated in the vertex shader, so the CPU never loops
 * over particles per frame.
 *
 * Close-range behaviour is cinematic rather than chaotic: the camera may fly
 * into the rings, but nothing is scattered, teleported or shaken. Particles
 * that would cross the lens are collapsed away by a near-plane proximity fade,
 * and the remaining ones thin out per layer and defocus into soft bokeh.
 */

export type KeplerTint = readonly [number, number, number];

export interface KeplerLayer {
  readonly count: number;
  readonly radiusMin: number;
  readonly radiusMax: number;
  /** Radial distribution exponent: `1` uniform, `>1` inner-heavy, `<1` outer-heavy. */
  readonly radialBias: number;
  readonly inclination: number;
  readonly inclinationSpread: number;
  readonly nodeAngle: number;
  readonly nodeSpread: number;
  readonly eccentricity: number;
  /** Vertical half-thickness as a fraction of the orbital radius. */
  readonly thickness: number;
  readonly size: number;
  readonly sizeJitter: number;
  readonly brightness: number;
  readonly brightnessJitter: number;
  readonly spin: number;
  /** Number of spiral arms; `0` disables the density wave. */
  readonly arms: number;
  readonly waveStrength: number;
  /** Share of particles that render with diffraction spikes. */
  readonly flareRate: number;
  /** Radial gaps (Cassini-like divisions) particles are rejected from. */
  readonly gaps: readonly (readonly [number, number])[];
  readonly palette: readonly KeplerTint[];
  /**
   * Share of particles that survive a full close-up (`0..1`). Particles fade
   * out in a staggered order keyed on their seed, so the thinning reads as a
   * smooth dissolve instead of a hard cut.
   */
  readonly closeRetention: number;
  /**
   * Amplitude of the coherent slow drift in world units; `0` keeps the layer
   * on a strictly Keplerian orbit (mandatory for the rings and the disk).
   */
  readonly drift: number;
}

export interface KeplerFieldOptions {
  readonly layers: readonly KeplerLayer[];
  readonly seed: number;
  /** Base angular speed constant; per-particle speed is `kepler * (r + softening)^-1.5`. */
  readonly kepler: number;
  /** Plummer-style softening that keeps the innermost orbits from strobing. */
  readonly softening: number;
  readonly patternSpeed: number;
  /** View-space depth where the near-plane proximity collapse begins. */
  readonly nearFadeStart: number;
  /** View-space depth beyond which particles are completely unaffected. */
  readonly nearFadeEnd: number;
  readonly heatRadius: number;
  readonly near: number;
  readonly far: number;
  readonly brightness: number;
  /**
   * Enables hardware depth testing so particles behind a solid occluder (the
   * landing black hole's event-horizon mask) are culled. Defaults to `false`,
   * which keeps every particle visible regardless of draw order.
   */
  readonly depthTest?: boolean;
  /** Lower bound of the far-field saturation curve (defaults to `0.5`). */
  readonly saturationMin?: number;
  /** Upper bound of the close-up saturation curve (defaults to `1.32`). */
  readonly saturationMax?: number;
  /** Warmth tint blended into near-core particles (defaults to cool starlight). */
  readonly heatTint?: KeplerTint;
  /**
   * Optional pre-generated immutable CPU attribute buffers so recreating a
   * field (e.g. after WebGL context recovery or StrictMode remount) skips
   * recomputing tens of thousands of orbital elements on the main thread.
   */
  readonly cachedData?: KeplerBufferData;
}

export interface KeplerBufferData {
  readonly count: number;
  readonly positions: Float32Array;
  readonly orbits: Float32Array;
  readonly shapes: Float32Array;
  readonly extras: Float32Array;
  readonly seeds: Float32Array;
  readonly tints: Float32Array;
  readonly layerTraits: Float32Array;
}

export interface KeplerUniforms {
  readonly uTime: { value: number };
  readonly uScale: { value: number };
  readonly uKepler: { value: number };
  readonly uSoftening: { value: number };
  readonly uPatternSpeed: { value: number };
  readonly uZoom: { value: number };
  readonly uClose: { value: number };
  readonly uCharge: { value: number };
  readonly uBrightness: { value: number };
  readonly uSizeMul: { value: number };
  readonly uNear: { value: number };
  readonly uFar: { value: number };
  readonly uNearFadeStart: { value: number };
  readonly uNearFadeEnd: { value: number };
  readonly uHeat: { value: number };
  readonly uHeatRadius: { value: number };
  readonly uHeatTint: { value: readonly [number, number, number] };
  readonly uSaturationMin: { value: number };
  readonly uSaturationMax: { value: number };
  readonly uRipples: { value: Vector4[] };
  readonly uRippleSpeed: { value: number };
  readonly uRippleWidth: { value: number };
  readonly uRippleAmplitude: { value: number };
  /**
   * View-space depth of the focal plane. `0` disables focus-plane depth of
   * field entirely and falls back to the pure size-driven bokeh.
   */
  readonly uFocusDepth: { value: number };
  /** Half-width of the in-focus slab around `uFocusDepth`. */
  readonly uFocusSpan: { value: number };
}

export interface KeplerField {
  readonly points: Points;
  readonly uniforms: KeplerUniforms;
  readonly count: number;
  dispose(): void;
}

export const RIPPLE_SLOTS = 3;

const VERTEX_SHADER = /* glsl */ `
attribute vec4 aOrbit;
attribute vec4 aShape;
attribute vec4 aExtra;
attribute vec4 aSeed;
attribute vec3 aTint;
attribute vec2 aLayer;

uniform float uTime;
uniform float uScale;
uniform float uKepler;
uniform float uSoftening;
uniform float uPatternSpeed;
uniform float uZoom;
uniform float uClose;
uniform float uCharge;
uniform float uBrightness;
uniform float uSizeMul;
uniform float uNear;
uniform float uFar;
uniform float uNearFadeStart;
uniform float uNearFadeEnd;
uniform float uHeat;
uniform float uHeatRadius;
uniform vec3 uHeatTint;
uniform float uSaturationMin;
uniform float uSaturationMax;
uniform vec4 uRipples[${String(RIPPLE_SLOTS)}];
uniform float uRippleSpeed;
uniform float uRippleWidth;
uniform float uRippleAmplitude;
uniform float uFocusDepth;
uniform float uFocusSpan;

varying vec3 vColor;
varying float vAlpha;
varying float vFlare;
varying float vBokeh;

${GLSL_CURL_FLOW}

void main() {
  float r = aOrbit.x;
  float ecc = aShape.x;

  // Keplerian differential rotation: inner particles sweep faster (w ~ r^-1.5).
  float omega = uKepler * pow(r + uSoftening, -1.5);
  float theta = aOrbit.y + omega * uTime * aShape.w;

  // Elliptical orbit with the focus at the origin.
  float rr = r * (1.0 - ecc * cos(theta));

  // Logarithmic spiral density wave co-rotating at a fixed pattern speed.
  float pattern = theta - uTime * uPatternSpeed;
  float arm = sin(aExtra.y * pattern + 3.6 * log(max(r, 0.05)));
  float wave = 1.0 + aExtra.z * arm;
  rr *= 1.0 - 0.05 * aExtra.z * arm;

  vec3 p = vec3(cos(theta) * rr, (aSeed.x - 0.5) * 2.0 * aExtra.x * r, sin(theta) * rr);

  // Tilt the orbital plane, then swing it around the vertical axis.
  float ci = cos(aOrbit.z);
  float si = sin(aOrbit.z);
  p = vec3(p.x, p.y * ci - p.z * si, p.y * si + p.z * ci);
  float cn = cos(aOrbit.w);
  float sn = sin(aOrbit.w);
  p = vec3(p.x * cn + p.z * sn, p.y, -p.x * sn + p.z * cn);

  // Click ripples: expanding spherical shock fronts.
  float boost = 0.0;
  for (int i = 0; i < ${String(RIPPLE_SLOTS)}; i += 1) {
    float age = uRipples[i].w;
    if (age >= 0.0) {
      vec3 delta = p - uRipples[i].xyz;
      float dist = length(delta);
      float gap = (dist - age * uRippleSpeed) / uRippleWidth;
      float shell = exp(-gap * gap) * exp(-age * 1.4);
      p += (delta / max(dist, 0.001)) * shell * uRippleAmplitude;
      boost += shell;
    }
  }

  // Coherent slow breathing of the outer veil only. Rings and the accretion
  // disk carry a zero drift amplitude and stay on pure Keplerian orbits.
  if (aLayer.y > 0.0) {
    p += curlFlow(p * 0.55, uTime * 0.55) * aLayer.y;
  }

  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;

  float depth = max(-mv.z, 0.02);
  float closeness = 1.0 - smoothstep(uNear, uFar, depth);

  // Near-plane proximity collapse: nothing may fly across the lens.
  float nearFade = smoothstep(uNearFadeStart, uNearFadeEnd, depth);

  float px = aShape.y * uSizeMul * uScale / depth;
  px *= mix(0.25, 1.0, nearFade);
  // Energy conservation: a sprite that grows on screen spreads the same light
  // over more pixels, so it must dim instead of blowing out the frame.
  float sizeAtten = pow(clamp(14.0 / max(px, 0.001), 0.0, 1.0), 1.15);
  gl_PointSize = nearFade < 0.01 ? 0.0 : clamp(px, 1.0, 20.0);

  // Staggered close-up thinning: the share kept per layer is aLayer.x, and each
  // particle picks its own fade window from its seed so nothing pops.
  float over = max(aSeed.w - aLayer.x, 0.0) / max(1.0 - aLayer.x, 0.0001);
  float fadeStart = over > 0.0 ? over * 0.7 : 2.0;
  float closeKeep = 1.0 - smoothstep(fadeStart, fadeStart + 0.3, uClose);

  float twinkleAmp = mix(0.22, 0.11, uClose);
  float twinkle = 1.0 + twinkleAmp * sin(uTime * (1.5 + aSeed.y * 4.0) + aSeed.z * 40.0);
  float zoomLum = mix(0.62, 1.18, pow(uZoom, 1.15));
  float depthLum = mix(0.6, 1.15, pow(closeness, 1.3));
  // Sub-pixel sprites would otherwise fade into nothing when the camera is far.
  float subPixel = clamp(2.2 / max(px, 0.6), 1.0, 2.4);

  vAlpha = aShape.z * wave * twinkle * zoomLum * depthLum * sizeAtten * subPixel
    * nearFade * closeKeep
    * smoothstep(0.1, 1.4, depth) * uBrightness
    * (1.0 + 0.55 * uCharge) * (1.0 + 1.6 * boost);

  // Sprites that grow large on screen defocus into soft bokeh discs. Gated by
  // the close-up factor so the far field stays crisp at any pixel ratio.
  // Once a focal plane is locked (uFocusDepth > 0) the blur becomes a true
  // circle of confusion: particles on the focal slab stay needle-sharp while
  // foreground dust and far background rings melt into bokeh.
  if (uFocusDepth > 0.0) {
    float coc = smoothstep(
      uFocusSpan * 0.45,
      uFocusSpan * 1.9,
      abs(depth - uFocusDepth)
    );
    vBokeh = coc * smoothstep(4.5, 16.0, px) * uClose;
  } else {
    vBokeh = smoothstep(6.0, 18.0, px) * uClose;
  }

  float heat = (1.0 - smoothstep(0.25, uHeatRadius, r)) * uHeat;
  vec3 tint = mix(aTint, uHeatTint, heat * 0.55);
  float luma = dot(tint, vec3(0.299, 0.587, 0.114));
  float satT = clamp(closeness * 0.55 + uZoom * 0.65, 0.0, 1.0);
  float saturation = mix(uSaturationMin, uSaturationMax, satT);
  vColor = max(mix(vec3(luma), tint, saturation), 0.0);
  vColor = mix(vColor, vec3(1.0, 0.94, 0.84), clamp(boost * 0.55 + uCharge * 0.16, 0.0, 0.78));
  // Diffraction spikes are a far-field accent. They now follow the circle of
  // confusion instead of the close-up factor, so in-focus rings keep their
  // sparkle and cross flares while only out-of-focus bokeh loses them.
  vFlare = smoothstep(1.0 - aExtra.w, 1.0 - aExtra.w + 0.06, aSeed.w)
    * (0.5 + 0.5 * closeness) * (1.0 - vBokeh * 0.9);
}
`;

const FRAGMENT_SHADER = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vFlare;
varying float vBokeh;

void main() {
  vec2 uv = gl_PointCoord * 2.0 - 1.0;
  float d2 = dot(uv, uv);
  if (d2 > 1.0) {
    discard;
  }

  // Sharp star point in the far field, soft bokeh disc up close. The bokeh
  // disc is far wider, so Gaussian area conservation dims it accordingly.
  float core = mix(exp(-d2 * 24.0), exp(-d2 * 4.5), vBokeh);
  float halo = exp(-d2 * 3.4) * 0.22;
  float glow = (core + halo) * mix(1.0, 0.28, vBokeh);

  if (vFlare > 0.01) {
    float spikeX = exp(-abs(uv.y) * 22.0) * exp(-abs(uv.x) * 2.4);
    float spikeY = exp(-abs(uv.x) * 22.0) * exp(-abs(uv.y) * 2.4);
    glow += (spikeX + spikeY) * vFlare * 0.6 * (1.0 - d2);
  }

  float alpha = glow * vAlpha;
  if (alpha < 0.003) {
    discard;
  }
  gl_FragColor = vec4(vColor * (0.55 + 0.9 * core), alpha);
}
`;

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let result = state;
    result = Math.imul(result ^ (result >>> 15), result | 1);
    result ^= result + Math.imul(result ^ (result >>> 7), result | 61);
    return ((result ^ (result >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleRadius(layer: KeplerLayer, random: () => number): number {
  const span = layer.radiusMax - layer.radiusMin;
  for (let attempt = 0; attempt < 12; attempt += 1) {
    const radius = layer.radiusMin + span * Math.pow(random(), layer.radialBias);
    const inGap = layer.gaps.some(
      ([low, high]) => radius > low && radius < high,
    );
    if (!inGap) {
      return radius;
    }
  }
  return layer.radiusMin + span * 0.5;
}

function sampleTint(
  layer: KeplerLayer,
  radialT: number,
  random: () => number,
): KeplerTint {
  const palette = layer.palette;
  const last = palette.length - 1;
  const cursor =
    Math.min(1, Math.max(0, radialT * 0.78 + random() * 0.34)) * last;
  const index = Math.min(last, Math.floor(cursor));
  const next = Math.min(last, index + 1);
  const mix = cursor - index;
  const from = palette[index] ?? palette[0] ?? ([1, 1, 1] as const);
  const to = palette[next] ?? from;
  return [
    from[0] + (to[0] - from[0]) * mix,
    from[1] + (to[1] - from[1]) * mix,
    from[2] + (to[2] - from[2]) * mix,
  ];
}

/** Mirrors the shader's orbital transform so CPU-side buffers stay honest. */
function orbitPosition(
  radius: number,
  theta: number,
  eccentricity: number,
  vertical: number,
  inclination: number,
  node: number,
): readonly [number, number, number] {
  const rr = radius * (1 - eccentricity * Math.cos(theta));
  const x = Math.cos(theta) * rr;
  const y = vertical;
  const z = Math.sin(theta) * rr;
  const ci = Math.cos(inclination);
  const si = Math.sin(inclination);
  const ty = y * ci - z * si;
  const tz = y * si + z * ci;
  const cn = Math.cos(node);
  const sn = Math.sin(node);
  return [x * cn + tz * sn, ty, -x * sn + tz * cn];
}

export function generateKeplerBufferData(
  layers: readonly KeplerLayer[],
  seed: number,
): KeplerBufferData {
  const random = mulberry32(seed);
  const total = layers.reduce((sum, layer) => sum + layer.count, 0);

  const positions = new Float32Array(total * 3);
  const orbits = new Float32Array(total * 4);
  const shapes = new Float32Array(total * 4);
  const extras = new Float32Array(total * 4);
  const seeds = new Float32Array(total * 4);
  const tints = new Float32Array(total * 3);
  const layerTraits = new Float32Array(total * 2);

  let cursor = 0;
  for (const layer of layers) {
    const span = Math.max(1e-6, layer.radiusMax - layer.radiusMin);
    for (let i = 0; i < layer.count; i += 1) {
      const radius = sampleRadius(layer, random);
      const theta = random() * Math.PI * 2;
      const inclination =
        layer.inclination + (random() * 2 - 1) * layer.inclinationSpread;
      const node = layer.nodeAngle + (random() * 2 - 1) * layer.nodeSpread;
      const eccentricity = layer.eccentricity * (0.4 + random() * 0.6);
      const verticalSeed = random();
      const vertical = (verticalSeed - 0.5) * 2 * layer.thickness * radius;

      const p3 = cursor * 3;
      const p4 = cursor * 4;
      const start = orbitPosition(
        radius,
        theta,
        eccentricity,
        vertical,
        inclination,
        node,
      );
      positions[p3] = start[0];
      positions[p3 + 1] = start[1];
      positions[p3 + 2] = start[2];

      orbits[p4] = radius;
      orbits[p4 + 1] = theta;
      orbits[p4 + 2] = inclination;
      orbits[p4 + 3] = node;

      shapes[p4] = eccentricity;
      shapes[p4 + 1] = layer.size * (1 + (random() * 2 - 1) * layer.sizeJitter);
      shapes[p4 + 2] =
        layer.brightness * (1 + (random() * 2 - 1) * layer.brightnessJitter);
      shapes[p4 + 3] = layer.spin;

      extras[p4] = layer.thickness;
      extras[p4 + 1] = layer.arms;
      extras[p4 + 2] = layer.waveStrength;
      extras[p4 + 3] = layer.flareRate;

      seeds[p4] = verticalSeed;
      seeds[p4 + 1] = random();
      seeds[p4 + 2] = random();
      seeds[p4 + 3] = random();

      const tint = sampleTint(layer, (radius - layer.radiusMin) / span, random);
      tints[p3] = tint[0];
      tints[p3 + 1] = tint[1];
      tints[p3 + 2] = tint[2];

      const p2 = cursor * 2;
      layerTraits[p2] = Math.min(1, Math.max(0, layer.closeRetention));
      layerTraits[p2 + 1] = Math.max(0, layer.drift);

      cursor += 1;
    }
  }

  return {
    count: total,
    positions,
    orbits,
    shapes,
    extras,
    seeds,
    tints,
    layerTraits,
  };
}

export function createKeplerField(options: KeplerFieldOptions): KeplerField {
  const data =
    options.cachedData ?? generateKeplerBufferData(options.layers, options.seed);

  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(data.positions, 3));
  geometry.setAttribute("aOrbit", new BufferAttribute(data.orbits, 4));
  geometry.setAttribute("aShape", new BufferAttribute(data.shapes, 4));
  geometry.setAttribute("aExtra", new BufferAttribute(data.extras, 4));
  geometry.setAttribute("aSeed", new BufferAttribute(data.seeds, 4));
  geometry.setAttribute("aTint", new BufferAttribute(data.tints, 3));
  geometry.setAttribute("aLayer", new BufferAttribute(data.layerTraits, 2));

  const uniforms: KeplerUniforms = {
    uTime: { value: 0 },
    uScale: { value: 800 },
    uKepler: { value: options.kepler },
    uSoftening: { value: options.softening },
    uPatternSpeed: { value: options.patternSpeed },
    uZoom: { value: 0.5 },
    uClose: { value: 0 },
    uCharge: { value: 0 },
    uBrightness: { value: options.brightness },
    uSizeMul: { value: 1 },
    uNear: { value: options.near },
    uFar: { value: options.far },
    uNearFadeStart: { value: options.nearFadeStart },
    uNearFadeEnd: { value: options.nearFadeEnd },
    uHeat: { value: 1 },
    uHeatRadius: { value: options.heatRadius },
    uHeatTint: { value: options.heatTint ?? [0.94, 0.97, 1.0] },
    uSaturationMin: { value: options.saturationMin ?? 0.5 },
    uSaturationMax: { value: options.saturationMax ?? 1.32 },
    uRipples: {
      value: Array.from({ length: RIPPLE_SLOTS }, () => new Vector4(0, 0, 0, -1)),
    },
    uRippleSpeed: { value: 5.5 },
    uRippleWidth: { value: 0.55 },
    uRippleAmplitude: { value: 0.35 },
    uFocusDepth: { value: 0 },
    uFocusSpan: { value: 2.4 },
  };

  const material = new ShaderMaterial({
    uniforms: { ...uniforms },
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: options.depthTest ?? false,
    blending: AdditiveBlending,
    toneMapped: false,
  });

  const points = new Points(geometry, material);
  points.frustumCulled = false;

  return {
    points,
    uniforms,
    count: data.count,
    dispose: () => {
      geometry.dispose();
      material.dispose();
    },
  };
}
