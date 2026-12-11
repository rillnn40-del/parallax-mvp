import { useFrame, useThree } from "@react-three/fiber";
import {
  useEffect,
  useMemo,
  useRef,
  type RefObject,
} from "react";
import {
  AdditiveBlending,
  BackSide,
  Mesh,
  PerspectiveCamera,
  Plane,
  PlaneGeometry,
  Raycaster,
  ShaderMaterial,
  SphereGeometry,
  Vector2,
  Vector3,
} from "three";
import { dampScalar, smoothstep } from "../memory-3d/viewport/animation.ts";
import { GLSL_FBM } from "../memory-3d/viewport/glsl.ts";
import {
  RIPPLE_SLOTS,
  type KeplerField,
} from "../memory-3d/viewport/keplerField.ts";
import { ViewportCanvas } from "../memory-3d/viewport/ViewportCanvas.tsx";
import { createLandingNebula } from "./landingNebula.ts";
import {
  EventHorizonDepthMask,
  SingularityCore,
} from "./SingularityCore.tsx";

export interface PointerOffset {
  readonly x: number;
  readonly y: number;
}

export interface LandingSceneProps {
  readonly reducedMotion: boolean;
  readonly paused?: boolean;
  readonly pointer: RefObject<PointerOffset>;
  readonly charging: boolean;
  readonly hudDistance: RefObject<HTMLSpanElement | null>;
  readonly hudEnergy: RefObject<HTMLSpanElement | null>;
  readonly onContextLost: () => void;
  readonly onContextRestored?: () => void;
  readonly onFirstFrame?: () => void;
}

const CAMERA = {
  fov: 36,
  near: 0.1,
  far: 400,
  position: [0, 4.2, 15.2],
} as const;

const DISTANCE_START = 15.8;
const DISTANCE_MIN = 3.8;
const DISTANCE_MAX = 36;
const DISTANCE_NEAR = 5;
const DISTANCE_FAR = 34;
const CLOSE_START = 3.9;
const CLOSE_END = 12;
const GLOW_FADE_NEAR = 5.2;
const GLOW_FADE_FAR = 13.5;
const REVEAL_FAR = 14.5;
const REVEAL_NEAR = 5.8;
const POLAR_MIN = 0.28;
const POLAR_MAX = 2.62;
const WHEEL_GAIN = 0.00085;
const DRAG_GAIN = 0.0048;
const CLICK_TOLERANCE_PX = 5;
const RIPPLE_LIFETIME = 3.4;
const IDLE_SPIN = 0.028;

const scratchNdc = new Vector2();
const scratchForward = new Vector3();
const scratchHit = new Vector3();
const scratchOrigin = new Vector3(0, 0, 0);
const raycaster = new Raycaster();
const ripplePlane = new Plane();

interface BackdropUniforms {
  readonly uTime: { value: number };
  readonly uZoom: { value: number };
}

interface GlowUniforms {
  readonly uTime: { value: number };
  readonly uZoom: { value: number };
  readonly uCharge: { value: number };
  readonly uFade: { value: number };
}

const BACKDROP_VERTEX = /* glsl */ `
varying vec3 vDir;

void main() {
  vDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const BACKDROP_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uZoom;

varying vec3 vDir;

${GLSL_FBM}

void main() {
  vec3 dir = normalize(vDir);
  float drift = uTime * 0.012;
  float clouds = fbm(dir * 2.1 + vec3(0.0, drift, 0.0));
  float wisps = fbm(dir * 4.6 + vec3(5.2, 1.3, -drift));
  float bandOffset = (dir.y - 0.04) * 2.3;
  float band = exp(-bandOffset * bandOffset);

  vec3 color = vec3(0.015, 0.014, 0.024);
  color += vec3(0.092, 0.094, 0.225) * smoothstep(0.30, 0.85, clouds) * (0.34 + 0.66 * band);
  color += vec3(0.042, 0.130, 0.200) * smoothstep(0.42, 0.88, wisps) * band * 0.70;
  color += vec3(0.225, 0.090, 0.125) * smoothstep(0.48, 0.92, clouds * wisps * 2.0) * 0.62;

  gl_FragColor = vec4(color * mix(0.62, 1.0, uZoom), 1.0);
}
`;

const GLOW_VERTEX = /* glsl */ `
varying vec2 vUv;

void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const GLOW_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uZoom;
uniform float uCharge;
uniform float uFade;

varying vec2 vUv;

void main() {
  vec2 c = vUv * 2.0 - 1.0;
  float d = length(c);
  float edge = 1.0 - smoothstep(0.82, 1.0, d);

  float core = exp(-d * d * 170.0);
  float crown = exp(-d * 10.5) * 0.42;
  float halo = exp(-d * 5.2) * 0.24;
  float veil = exp(-d * 2.2) * 0.12;
  float streak = exp(-abs(c.y) * 54.0) * exp(-abs(c.x) * 2.8) * 0.46
    * (1.0 - smoothstep(0.6, 1.0, abs(c.x)));
  float breathe = 1.0 + 0.05 * sin(uTime * 1.7);

  float energy = (core * 0.78 + crown + halo + veil + streak * (0.55 + 0.75 * uCharge))
    * breathe * edge;
  vec3 outerTint = vec3(0.48, 0.64, 0.92);
  vec3 warmCrown = vec3(0.96, 0.80, 0.56);
  vec3 hotCore = vec3(1.0, 0.95, 0.88);
  vec3 tint = mix(outerTint, warmCrown, smoothstep(0.05, 0.45, core + crown));
  tint = mix(tint, hotCore, smoothstep(0.35, 0.9, core));

  gl_FragColor = vec4(
    tint,
    energy * mix(0.34, 0.86, uZoom) * (1.0 + 0.55 * uCharge) * uFade
  );
}
`;

function DeepSpaceBackdrop({ phase }: { readonly phase: RefObject<number> }) {
  const handle = useMemo(() => {
    const geometry = new SphereGeometry(160, 32, 24);
    const uniforms: BackdropUniforms = {
      uTime: { value: 0 },
      uZoom: { value: 0.5 },
    };
    const material = new ShaderMaterial({
      uniforms: { ...uniforms },
      vertexShader: BACKDROP_VERTEX,
      fragmentShader: BACKDROP_FRAGMENT,
      side: BackSide,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    });
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = -10;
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
  });

  return <primitive object={handle.mesh} />;
}

function NucleusGlow({
  phase,
  energy,
}: {
  readonly phase: RefObject<number>;
  readonly energy: RefObject<{ zoom: number; charge: number; fade: number }>;
}) {
  const handle = useMemo(() => {
    const geometry = new PlaneGeometry(1, 1);
    const uniforms: GlowUniforms = {
      uTime: { value: 0 },
      uZoom: { value: 0.5 },
      uCharge: { value: 0 },
      uFade: { value: 1 },
    };
    const material = new ShaderMaterial({
      uniforms: { ...uniforms },
      vertexShader: GLOW_VERTEX,
      fragmentShader: GLOW_FRAGMENT,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: AdditiveBlending,
      toneMapped: false,
    });
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = -6;
    mesh.scale.setScalar(9);
    return { geometry, material, mesh, uniforms };
  }, []);

  useEffect(
    () => () => {
      handle.geometry.dispose();
      handle.material.dispose();
    },
    [handle],
  );

  useFrame((state) => {
    handle.mesh.quaternion.copy(state.camera.quaternion);
    handle.uniforms.uTime.value = phase.current;
    handle.uniforms.uZoom.value = energy.current.zoom;
    handle.uniforms.uCharge.value = energy.current.charge;
    handle.uniforms.uFade.value = energy.current.fade;
  });

  return <primitive object={handle.mesh} />;
}

interface NebulaRigProps {
  readonly reducedMotion: boolean;
  readonly pointer: RefObject<PointerOffset>;
  readonly charging: boolean;
  readonly hudDistance: RefObject<HTMLSpanElement | null>;
  readonly hudEnergy: RefObject<HTMLSpanElement | null>;
}

function NebulaRig({
  reducedMotion,
  pointer,
  charging,
  hudDistance,
  hudEnergy,
}: NebulaRigProps) {
  const gl = useThree((state) => state.gl);
  const camera = useThree((state) => state.camera);
  const invalidate = useThree((state) => state.invalidate);

  const field: KeplerField = useMemo(() => createLandingNebula(), []);
  const phase = useRef(0);
  const energy = useRef({ zoom: 0.5, charge: 0, fade: 1 });
  const reveal = useRef(0);
  const rig = useRef({
    distance: DISTANCE_START,
    distanceTarget: DISTANCE_START,
    azimuth: 0.55,
    azimuthTarget: 0.55,
    polar: 1.24,
    polarTarget: 1.24,
    charge: 0,
    dragging: false,
    rippleCursor: 0,
    frame: 0,
  });

  useEffect(() => () => field.dispose(), [field]);

  useEffect(() => {
    const element = gl.domElement;
    let downX = 0;
    let downY = 0;
    let tracking = false;

    const handleWheel = (event: WheelEvent) => {
      event.preventDefault();
      const next = rig.current.distanceTarget * Math.exp(event.deltaY * WHEEL_GAIN);
      rig.current.distanceTarget = Math.min(
        DISTANCE_MAX,
        Math.max(DISTANCE_MIN, next),
      );
      invalidate();
    };

    const handleDown = (event: PointerEvent) => {
      if (event.button !== 0) {
        return;
      }
      downX = event.clientX;
      downY = event.clientY;
      tracking = true;
      rig.current.dragging = true;
      element.setPointerCapture(event.pointerId);
    };

    const handleMove = (event: PointerEvent) => {
      if (!tracking) {
        return;
      }
      rig.current.azimuthTarget -= event.movementX * DRAG_GAIN;
      rig.current.polarTarget = Math.min(
        POLAR_MAX,
        Math.max(POLAR_MIN, rig.current.polarTarget - event.movementY * DRAG_GAIN),
      );
      invalidate();
    };

    const release = (event: PointerEvent) => {
      if (!tracking) {
        return;
      }
      tracking = false;
      rig.current.dragging = false;
      if (element.hasPointerCapture(event.pointerId)) {
        element.releasePointerCapture(event.pointerId);
      }
      if (
        Math.hypot(event.clientX - downX, event.clientY - downY) >
        CLICK_TOLERANCE_PX
      ) {
        return;
      }

      const rect = element.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) {
        return;
      }
      scratchNdc.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -(((event.clientY - rect.top) / rect.height) * 2 - 1),
      );
      raycaster.setFromCamera(scratchNdc, camera);
      camera.getWorldDirection(scratchForward);
      ripplePlane.setFromNormalAndCoplanarPoint(scratchForward, scratchOrigin);
      const hit = raycaster.ray.intersectPlane(ripplePlane, scratchHit);
      if (!hit) {
        return;
      }
      const slot = rig.current.rippleCursor % RIPPLE_SLOTS;
      rig.current.rippleCursor += 1;
      field.uniforms.uRipples.value[slot]?.set(hit.x, hit.y, hit.z, 0);
      invalidate();
    };

    element.addEventListener("wheel", handleWheel, { passive: false });
    element.addEventListener("pointerdown", handleDown);
    element.addEventListener("pointermove", handleMove);
    element.addEventListener("pointerup", release);
    element.addEventListener("pointercancel", release);
    return () => {
      element.removeEventListener("wheel", handleWheel);
      element.removeEventListener("pointerdown", handleDown);
      element.removeEventListener("pointermove", handleMove);
      element.removeEventListener("pointerup", release);
      element.removeEventListener("pointercancel", release);
    };
  }, [gl, camera, field, invalidate]);

  useFrame((state, delta) => {
    const activeCamera = state.camera;
    if (!(activeCamera instanceof PerspectiveCamera)) {
      return;
    }
    const state0 = rig.current;
    const clampedDelta = Math.min(delta, 0.1);

    // Gravitational time dilation: pushing in slows the cosmos down to an
    // elegant 55% drift rather than a frozen crawl. The rate is integrated into
    // `phase` on the CPU — never multiplied onto `uTime` inside the shader,
    // which would rewind the galaxy whenever the wheel moves.
    const closeFactor = 1 - smoothstep(CLOSE_START, CLOSE_END, state0.distance);
    const timeRate = 1 - 0.45 * closeFactor;

    state0.charge = reducedMotion
      ? charging
        ? 1
        : 0
      : dampScalar(state0.charge, charging ? 1 : 0, 3.6, clampedDelta);

    if (!reducedMotion) {
      phase.current += clampedDelta * timeRate * (1 + 1.4 * state0.charge);
      if (!state0.dragging) {
        state0.azimuthTarget += clampedDelta * IDLE_SPIN * timeRate;
      }
    }

    // Pointer parallax fades out with the close-up so the sky stays still.
    const parallaxX = reducedMotion ? 0 : pointer.current.x;
    const parallaxY = reducedMotion ? 0 : pointer.current.y;
    const azimuthGoal =
      state0.azimuthTarget + parallaxX * (0.16 - 0.13 * closeFactor);
    const polarGoal = Math.min(
      POLAR_MAX,
      Math.max(
        POLAR_MIN,
        state0.polarTarget - parallaxY * (0.1 - 0.08 * closeFactor),
      ),
    );

    if (reducedMotion) {
      state0.distance = state0.distanceTarget;
      state0.azimuth = azimuthGoal;
      state0.polar = polarGoal;
    } else {
      state0.distance = dampScalar(
        state0.distance,
        state0.distanceTarget,
        3.4,
        clampedDelta,
      );
      state0.azimuth = dampScalar(
        state0.azimuth,
        azimuthGoal,
        3.4,
        clampedDelta,
      );
      state0.polar = dampScalar(state0.polar, polarGoal, 3.4, clampedDelta);
    }

    const sinPolar = Math.sin(state0.polar);
    activeCamera.position.set(
      state0.distance * sinPolar * Math.sin(state0.azimuth),
      state0.distance * Math.cos(state0.polar),
      state0.distance * sinPolar * Math.cos(state0.azimuth),
    );
    activeCamera.lookAt(0, 0, 0);

    const zoom = 1 - smoothstep(DISTANCE_NEAR, DISTANCE_FAR, state0.distance);
    energy.current.zoom = zoom;
    energy.current.charge = state0.charge;
    energy.current.fade = smoothstep(GLOW_FADE_NEAR, GLOW_FADE_FAR, state0.distance);
    // The singularity stays hidden inside the nuclear glow at the default far
    // view and only emerges as the camera pushes in.
    reveal.current = smoothstep(REVEAL_FAR, REVEAL_NEAR, state0.distance);

    const fovRadians = (activeCamera.fov * Math.PI) / 180;
    const uniforms = field.uniforms;
    uniforms.uScale.value =
      (state.size.height * state.viewport.dpr) /
      (2 * Math.tan(fovRadians / 2));
    uniforms.uTime.value = phase.current;
    uniforms.uZoom.value = zoom;
    uniforms.uClose.value = closeFactor;
    uniforms.uCharge.value = state0.charge;
    // Lock the focal plane onto the slab that carries the black hole and the
    // innermost worldline ring, so those stay needle-sharp while the rest of
    // the galaxy melts into bokeh.
    uniforms.uFocusDepth.value = state0.distance;

    let ripplesAlive = false;
    for (const ripple of uniforms.uRipples.value) {
      if (ripple.w < 0) {
        continue;
      }
      ripple.w += clampedDelta;
      if (ripple.w > RIPPLE_LIFETIME) {
        ripple.w = -1;
      } else {
        ripplesAlive = true;
      }
    }
    if (reducedMotion && ripplesAlive) {
      invalidate();
    }

    state0.frame += 1;
    if (state0.frame % 6 === 1) {
      const distanceLabel = hudDistance.current;
      if (distanceLabel) {
        distanceLabel.textContent = `视距 ${state0.distance.toFixed(1)}`;
      }
      const energyLabel = hudEnergy.current;
      if (energyLabel) {
        energyLabel.textContent = `亮度 ${String(Math.round(zoom * 100))}% · 视界深度 ${String(Math.round(reveal.current * 100))}%`;
      }
    }
  });

  return (
    <>
      <DeepSpaceBackdrop phase={phase} />
      <NucleusGlow phase={phase} energy={energy} />
      <EventHorizonDepthMask reveal={reveal} />
      <SingularityCore phase={phase} reveal={reveal} />
      <primitive object={field.points} />
    </>
  );
}

export function LandingScene({
  reducedMotion,
  paused = false,
  pointer,
  charging,
  hudDistance,
  hudEnergy,
  onContextLost,
  onContextRestored,
  onFirstFrame,
}: LandingSceneProps) {
  return (
    <ViewportCanvas
      camera={CAMERA}
      continuous={!reducedMotion}
      paused={paused}
      onContextLost={onContextLost}
      onContextRestored={onContextRestored}
      onFirstFrame={onFirstFrame}
      decorative
    >
      <NebulaRig
        reducedMotion={reducedMotion}
        pointer={pointer}
        charging={charging}
        hudDistance={hudDistance}
        hudEnergy={hudEnergy}
      />
    </ViewportCanvas>
  );
}
