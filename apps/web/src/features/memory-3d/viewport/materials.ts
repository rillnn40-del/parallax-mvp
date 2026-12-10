import {
  AdditiveBlending,
  Color,
  ShaderMaterial,
} from "three";

/**
 * Nebula-grade materials for the memory cosmos.
 *
 * Star cores are additive glow sprites with optional double halos, and
 * filaments are energy threads carrying a travelling pulse. Colours are
 * written straight to the framebuffer (no tone mapping, no colour-space
 * conversion) so the authored palette stays exact.
 */

const PARTICLE_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aSize;
attribute float aAlpha;
attribute float aFocus;
attribute float aRing;

uniform float uScale;
uniform float uNear;
uniform float uFar;
uniform float uOpacity;
uniform float uTime;
uniform vec3 uFocusColor;

varying vec3 vColor;
varying float vAlpha;
varying float vRing;
varying float vFocus;

void main() {
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPosition;

  float depth = max(-mvPosition.z, 0.0001);
  float depthFade = 1.0 - smoothstep(uNear, uFar, depth);
  float size = aSize * (1.0 + 0.5 * aFocus + 0.7 * aRing);
  float breathe = 1.0 + 0.08 * sin(uTime * 1.6 + position.x * 9.0 + position.z * 7.0);

  gl_PointSize = clamp(size * uScale / depth, 2.0, 96.0);
  vColor = mix(aColor, uFocusColor, aFocus * 0.6);
  vAlpha = aAlpha * depthFade * uOpacity * breathe * (1.0 + 0.75 * aFocus);
  vRing = aRing;
  vFocus = aFocus;
}
`;

const PARTICLE_FRAGMENT_SHADER = /* glsl */ `
uniform vec3 uRingColor;

varying vec3 vColor;
varying float vAlpha;
varying float vRing;
varying float vFocus;

void main() {
  vec2 centered = gl_PointCoord * 2.0 - 1.0;
  float dist = length(centered);
  if (dist > 1.0) {
    discard;
  }

  float core = exp(-dist * dist * 26.0);
  float halo = exp(-dist * 4.2) * 0.42;
  float glow = core + halo;

  float innerRing = 1.0 - smoothstep(0.0, 0.035, abs(dist - 0.6));
  float outerRing = 1.0 - smoothstep(0.0, 0.03, abs(dist - 0.84));
  float rings = vRing * (innerRing * 0.6 + outerRing * 0.38);
  glow += rings;

  if (vFocus > 0.01) {
    float spikeX = exp(-abs(centered.y) * 30.0) * exp(-abs(centered.x) * 2.6);
    float spikeY = exp(-abs(centered.x) * 30.0) * exp(-abs(centered.y) * 2.6);
    glow += (spikeX + spikeY) * vFocus * 0.7 * (1.0 - dist);
  }

  float alpha = clamp(glow, 0.0, 2.0) * vAlpha;
  if (alpha < 0.004) {
    discard;
  }

  vec3 color = mix(vColor, uRingColor, clamp(rings, 0.0, 1.0) * 0.8);
  gl_FragColor = vec4(color * (0.6 + 1.1 * core), alpha);
}
`;

const FILAMENT_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aAlpha;
attribute float aFocus;
attribute float aFlow;

uniform float uNear;
uniform float uFar;
uniform float uOpacity;
uniform vec3 uFocusColor;

varying vec3 vColor;
varying float vAlpha;
varying float vFlow;
varying float vFocus;

void main() {
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPosition;

  float depth = max(-mvPosition.z, 0.0001);
  float depthFade = 1.0 - smoothstep(uNear, uFar, depth);

  vColor = mix(aColor, uFocusColor, aFocus * 0.7);
  vAlpha = aAlpha * depthFade * uOpacity;
  vFlow = aFlow;
  vFocus = aFocus;
}
`;

const FILAMENT_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform float uFlowSpeed;

varying vec3 vColor;
varying float vAlpha;
varying float vFlow;
varying float vFocus;

void main() {
  if (vAlpha < 0.004) {
    discard;
  }
  float phase = fract(vFlow - uTime * uFlowSpeed);
  float pulse = pow(1.0 - abs(phase * 2.0 - 1.0), 6.0);
  float gain = 0.7 + 1.9 * pulse + 0.8 * vFocus;
  gl_FragColor = vec4(vColor * gain, vAlpha * (0.7 + 1.5 * pulse));
}
`;

export interface ParticleUniforms {
  readonly uScale: { value: number };
  readonly uNear: { value: number };
  readonly uFar: { value: number };
  readonly uOpacity: { value: number };
  readonly uTime: { value: number };
  readonly uFocusColor: { value: Color };
  readonly uRingColor: { value: Color };
}

export interface FilamentUniforms {
  readonly uNear: { value: number };
  readonly uFar: { value: number };
  readonly uOpacity: { value: number };
  readonly uTime: { value: number };
  readonly uFlowSpeed: { value: number };
  readonly uFocusColor: { value: Color };
}

export interface ParticleMaterialHandle {
  readonly material: ShaderMaterial;
  readonly uniforms: ParticleUniforms;
}

export interface FilamentMaterialHandle {
  readonly material: ShaderMaterial;
  readonly uniforms: FilamentUniforms;
}

/**
 * Builds a colour from raw sRGB channel values without colour management, so
 * shader output matches the authored hex value on screen.
 */
export function rawColor(hex: number): Color {
  const r = ((hex >> 16) & 0xff) / 255;
  const g = ((hex >> 8) & 0xff) / 255;
  const b = (hex & 0xff) / 255;
  return new Color().setRGB(r, g, b);
}

/** Raw sRGB triple as floats, for per-vertex colour attributes. */
export function rawRgb(hex: number): readonly [number, number, number] {
  return [
    ((hex >> 16) & 0xff) / 255,
    ((hex >> 8) & 0xff) / 255,
    (hex & 0xff) / 255,
  ];
}

export function createParticleMaterial(): ParticleMaterialHandle {
  const uniforms: ParticleUniforms = {
    uScale: { value: 600 },
    uNear: { value: 4 },
    uFar: { value: 24 },
    uOpacity: { value: 1 },
    uTime: { value: 0 },
    uFocusColor: { value: rawColor(0xfff1dc) },
    uRingColor: { value: rawColor(0xc4b5fd) },
  };

  const material = new ShaderMaterial({
    uniforms: { ...uniforms },
    vertexShader: PARTICLE_VERTEX_SHADER,
    fragmentShader: PARTICLE_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: AdditiveBlending,
    toneMapped: false,
  });

  return { material, uniforms };
}

export function createFilamentMaterial(): FilamentMaterialHandle {
  const uniforms: FilamentUniforms = {
    uNear: { value: 4 },
    uFar: { value: 24 },
    uOpacity: { value: 1 },
    uTime: { value: 0 },
    uFlowSpeed: { value: 0.42 },
    uFocusColor: { value: rawColor(0xfef3c7) },
  };

  const material = new ShaderMaterial({
    uniforms: { ...uniforms },
    vertexShader: FILAMENT_VERTEX_SHADER,
    fragmentShader: FILAMENT_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: AdditiveBlending,
    toneMapped: false,
  });

  return { material, uniforms };
}
