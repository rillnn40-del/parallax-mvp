import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, type RefObject } from "react";
import {
  BackSide,
  Mesh,
  MeshBasicMaterial,
  ShaderMaterial,
  SphereGeometry,
} from "three";
import { GLSL_FBM } from "../memory-3d/viewport/glsl.ts";

/**
 * Real-time raymarched Gargantua-style singularity.
 *
 * The black hole lives inside a small bounding sphere and is marched entirely
 * in the fragment shader: the ray is analytically advanced to the sphere's
 * entry point, so every one of the 48 adaptive steps is spent inside the
 * gravitational field. Light is bent with a pseudo-relativistic Schwarzschild
 * acceleration, the event horizon swallows captured rays, and the equatorial
 * accretion disk is sampled exactly where the bent ray pierces the plane —
 * which is what produces the Einstein-lensed arcs above and below the shadow.
 *
 * No fullscreen quad, no multi-pass FBO, no textures, no external assets.
 */

/** Bounding sphere radius that contains the whole gravitational field. */
const BOUND_RADIUS = 3.3;
/** Schwarzschild radius; the visual shadow is ~2.6 * RS. */
const SCHWARZSCHILD = 0.24;
/** Radius of the depth-only mask hugging the shadow. */
const HORIZON_MASK_RADIUS = 0.58;

const SINGULARITY_VERTEX = /* glsl */ `
varying vec3 vWorldPos;

void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorldPos = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

const SINGULARITY_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uReveal;

varying vec3 vWorldPos;

${GLSL_FBM}

const float BOUND = ${BOUND_RADIUS.toFixed(2)};
const float RS = ${SCHWARZSCHILD.toFixed(3)};
const float DISK_IN = 0.66;
const float DISK_OUT = 2.22;
const float TILT_X = 0.06;
const float TILT_Z = 0.06;

// Rotates a vector into the accretion disk's frame. The bend is small enough
// to match the particle disk layer, yet it keeps the disk from looking like a
// perfectly axis-aligned decal.
vec3 toDiskFrame(vec3 v) {
  float cx = cos(TILT_X);
  float sx = sin(TILT_X);
  float cz = cos(TILT_Z);
  float sz = sin(TILT_Z);
  vec3 a = vec3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
  return vec3(a.x * cz - a.y * sz, a.x * sz + a.y * cz, a.z);
}

void main() {
  vec3 ro = toDiskFrame(cameraPosition);
  vec3 rd = toDiskFrame(normalize(vWorldPos - cameraPosition));

  // Analytic ray/sphere entry: the march starts right at the boundary, so all
  // 48 steps are spent bending light inside the field instead of flying
  // through empty space.
  float b = dot(ro, rd);
  float disc = b * b - (dot(ro, ro) - BOUND * BOUND);
  if (disc <= 0.0) {
    discard;
  }
  float sq = sqrt(disc);
  if (-b + sq <= 0.0) {
    discard;
  }
  float tEnter = max(0.0, -b - sq);

  // Impact parameter drives a soft rim, so the bounding sphere never shows a
  // hard silhouette against the nebula.
  float impact = sqrt(max(dot(ro, ro) - b * b, 0.0));
  float rim = 1.0 - smoothstep(BOUND * 0.74, BOUND * 0.98, impact);
  if (rim <= 0.001) {
    discard;
  }

  vec3 p = ro + rd * tEnter;
  vec3 dir = rd;
  float minR = 1.0e3;
  float photonBeam = 0.0;
  bool captured = false;
  vec3 col = vec3(0.0);
  float alpha = 0.0;
  float glow = 0.0;

  for (int i = 0; i < 60; i += 1) {
    float r = length(p);
    if (r < minR) {
      minR = r;
      vec2 horiz = vec2(-p.z, p.x);
      float horizLen = length(horiz);
      if (horizLen > 1.0e-4) {
        vec3 pTangent = vec3(horiz.x / horizLen, 0.0, horiz.y / horizLen);
        photonBeam = clamp(dot(pTangent, -dir), -1.0, 1.0);
      }
    }
    if (r < RS * 1.02) {
      captured = true;
      break;
    }
    if (r > BOUND * 1.02 && dot(p, dir) > 0.0) {
      break;
    }

    // Pseudo-relativistic Schwarzschild deflection with an adaptive step that
    // shrinks towards the photon sphere.
    float dt = clamp((r - RS) * 0.20, 0.032, 0.24);
    vec3 hv = cross(p, dir);
    float h2 = dot(hv, hv);
    vec3 acc = -1.5 * RS * h2 * normalize(p) / pow(r, 4.0);
    vec3 prev = p;
    dir = normalize(dir + acc * dt);
    p = prev + dir * dt;

    glow += dt * exp(-r * 2.4);

    // Exact equatorial crossing: interpolate the plane hit instead of slicing
    // the disk with a thickness test, which would alias badly.
    if (prev.y * p.y <= 0.0) {
      float span = prev.y - p.y;
      if (abs(span) > 1.0e-6) {
        vec3 hitPos = mix(prev, p, prev.y / span);
        float hitR = length(hitPos.xz);
        if (hitR > DISK_IN && hitR < DISK_OUT) {
          // Polar Keplerian shear: inner gas laps the outer gas, winding the
          // noise into trailing spiral filaments.
          float omega = 1.25 * pow(hitR, -1.5);
          float phase = atan(hitPos.z, hitPos.x) - uTime * omega + 2.6 * log(hitR);
          vec3 q = vec3(cos(phase), sin(phase), 0.0) * 1.7 + vec3(0.0, 0.0, hitR * 2.4);
          float n = fbm(q) * 0.65 + fbm(q * 2.6 + 4.3) * 0.35;
          float radial = smoothstep(DISK_IN, DISK_IN + 0.26, hitR)
            * (1.0 - smoothstep(DISK_OUT - 0.48, DISK_OUT, hitR));
          float dens = radial * (0.25 + 1.1 * smoothstep(0.3, 0.78, n));

          // Relativistic Doppler beaming: the side spinning towards the lens
          // is blueshifted and blazing, the far side redshifts into dim gold.
          vec3 tangent = normalize(vec3(-hitPos.z, 0.0, hitPos.x));
          float beam = clamp(dot(tangent, -dir) * 0.9, -1.0, 1.0);
          float boost = pow(1.0 + 0.55 * beam, 3.0);
          vec3 warm = mix(vec3(0.30, 0.04, 0.20), vec3(0.66, 0.36, 0.10), smoothstep(-0.95, -0.05, beam));
          vec3 hot = mix(vec3(1.0, 0.70, 0.32), vec3(0.74, 0.92, 1.0), smoothstep(0.0, 0.85, beam));
          vec3 tint = mix(warm, hot, smoothstep(-0.2, 0.3, beam));

          float cover = clamp(dens * 0.85, 0.0, 1.0);
          col += (1.0 - alpha) * tint * boost * dens;
          alpha += (1.0 - alpha) * cover;
        }
      }
    }
  }

  vec3 haloTint = mix(vec3(0.26, 0.20, 0.62), vec3(0.46, 0.66, 1.0), clamp(glow, 0.0, 1.0));
  float scatterWeight = captured ? 0.08 : 0.50;
  vec3 color = col + haloTint * glow * scatterWeight;
  float a = alpha;

  if (captured) {
    // Nothing escapes the horizon: deep shadow behind whatever foreground disk
    // emission was already collected in front of it.
    color += (1.0 - alpha) * vec3(0.012, 0.013, 0.022);
    a = 1.0;
  } else {
    // Asymmetric, radially feathered photon ring in place of a uniform hard edge.
    float beamBias = smoothstep(-0.85, 0.85, photonBeam);
    float radialDist = max(minR - 1.50 * RS, 0.0);
    float dCore = (minR - 1.515 * RS) / 0.056;
    float ringCore = exp(-dCore * dCore) * mix(0.42, 1.05, beamBias);
    float ringFeather = exp(-radialDist / 0.145) * mix(0.18, 0.42, beamBias);
    float outerMist = exp(-radialDist / 0.36) * 0.10;
    vec3 ringTint = mix(vec3(1.0, 0.90, 0.74), vec3(0.74, 0.92, 1.0), beamBias * 0.72);
    color += ringTint * (ringCore + ringFeather) + haloTint * outerMist;
    a = max(a, clamp(ringCore * 0.92 + ringFeather + outerMist, 0.0, 1.0));
  }

  color = vec3(1.0) - exp(-color * 1.25);
  gl_FragColor = vec4(color * uReveal, a * rim * uReveal);
}
`;

interface SingularityUniforms {
  readonly uTime: { value: number };
  readonly uReveal: { value: number };
}

export interface SingularityCoreProps {
  readonly phase: RefObject<number>;
  readonly reveal: RefObject<number>;
}

export function SingularityCore({ phase, reveal }: SingularityCoreProps) {
  const handle = useMemo(() => {
    const geometry = new SphereGeometry(BOUND_RADIUS, 36, 24);
    const uniforms: SingularityUniforms = {
      uTime: { value: 0 },
      uReveal: { value: 0 },
    };
    const material = new ShaderMaterial({
      uniforms: { ...uniforms },
      vertexShader: SINGULARITY_VERTEX,
      fragmentShader: SINGULARITY_FRAGMENT,
      side: BackSide,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    });
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = -4;
    return { geometry, material, mesh, uniforms };
  }, []);

  useEffect(
    () => () => {
      handle.geometry.dispose();
      handle.material.dispose();
    },
    [handle],
  );

  useFrame(() => {
    handle.uniforms.uTime.value = phase.current;
    handle.uniforms.uReveal.value = reveal.current;
  });

  return <primitive object={handle.mesh} />;
}

export interface EventHorizonDepthMaskProps {
  readonly reveal: RefObject<number>;
}

/**
 * Depth-only sphere hugging the shadow. It never writes colour, but it does
 * write depth, so the hardware depth test culls every particle and ring that
 * passes behind the black hole while anything in front of it still draws —
 * the real 3D occlusion that makes the singularity sit *inside* the rings.
 */
export function EventHorizonDepthMask({ reveal }: EventHorizonDepthMaskProps) {
  const handle = useMemo(() => {
    const geometry = new SphereGeometry(HORIZON_MASK_RADIUS, 32, 24);
    const material = new MeshBasicMaterial({
      colorWrite: false,
      depthWrite: true,
      depthTest: true,
    });
    const mesh = new Mesh(geometry, material);
    mesh.renderOrder = -5;
    mesh.scale.setScalar(0.001);
    return { geometry, material, mesh };
  }, []);

  useEffect(
    () => () => {
      handle.geometry.dispose();
      handle.material.dispose();
    },
    [handle],
  );

  useFrame(() => {
    handle.mesh.scale.setScalar(Math.max(0.001, reveal.current));
  });

  return <primitive object={handle.mesh} />;
}
