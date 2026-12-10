/**
 * Shared GLSL building blocks for the two procedural 3D zones.
 *
 * Everything here is pure math — no textures, no external assets. The flow
 * field is the analytic curl of a trigonometric vector potential, which is
 * divergence-free by construction and cheap enough to run for 100k+ vertices.
 *
 * The drift is deliberately **very low frequency and purely spatial**: adjacent
 * particles share the same phase, so the veil breathes as one coherent body
 * instead of dissolving into per-particle static.
 */

/** Divergence-free turbulence: analytic curl of a sinusoidal vector potential. */
export const GLSL_CURL_FLOW = /* glsl */ `
vec3 curlTrig(vec3 p, float t) {
  float a = 1.0;
  float b = 1.3;
  float c = 0.9;
  float d = 1.7;
  float e = 1.1;
  float f = 1.5;
  float sa = sin(a * p.y + t);
  float ca = cos(a * p.y + t);
  float sb = sin(b * p.z);
  float cb = cos(b * p.z);
  float sc = sin(c * p.z + t);
  float cc = cos(c * p.z + t);
  float sd = sin(d * p.x);
  float cd = cos(d * p.x);
  float se = sin(e * p.x + t);
  float ce = cos(e * p.x + t);
  float sf = sin(f * p.y);
  float cf = cos(f * p.y);
  return vec3(
    -f * se * sf - c * cc * cd,
    -b * sa * sb - e * ce * cf,
    -d * sc * sd - a * ca * cb
  );
}

vec3 curlFlow(vec3 p, float t) {
  vec3 acc = curlTrig(p * 0.8, t * 0.6);
  acc += curlTrig(p * 1.9 + 4.7, t * 1.3) * 0.55;
  return acc * 0.4;
}
`;

/** Scalar value noise + fbm for the deep-space backdrop. */
export const GLSL_FBM = /* glsl */ `
float hash31(vec3 p) {
  return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453);
}

float valueNoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float a = mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), u.x);
  float b = mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), u.x);
  float c = mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), u.x);
  float d = mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), u.x);
  return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

float fbm(vec3 p) {
  float sum = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i += 1) {
    sum += amp * valueNoise(p);
    p = p * 2.03 + 11.7;
    amp *= 0.5;
  }
  return sum;
}
`;
