import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import { BufferAttribute, BufferGeometry, LineSegments } from "three";
import { dampScalar } from "./animation.ts";
import { createFilamentMaterial, rawRgb } from "./materials.ts";

export interface ReticleProps {
  /** World-space anchor, or `null` to fade the reticle out. */
  readonly position: readonly [number, number, number] | null;
  readonly radius?: number;
  readonly reducedMotion?: boolean;
}

const SEGMENTS = 72;
const RETICLE_COLOR = rawRgb(0xa5b4fc);

/**
 * Precision vector reticle: a hairline ring with four cardinal ticks that
 * always faces the camera, used to mark the hovered or selected node.
 */
export function Reticle({
  position,
  radius = 0.24,
  reducedMotion = false,
}: ReticleProps) {
  const handle = useMemo(() => {
    const positions: number[] = [];
    const colors: number[] = [];
    const alphas: number[] = [];

    const push = (x1: number, y1: number, x2: number, y2: number) => {
      positions.push(x1, y1, 0, x2, y2, 0);
      colors.push(
        RETICLE_COLOR[0],
        RETICLE_COLOR[1],
        RETICLE_COLOR[2],
        RETICLE_COLOR[0],
        RETICLE_COLOR[1],
        RETICLE_COLOR[2],
      );
      alphas.push(1, 1);
    };

    for (let i = 0; i < SEGMENTS; i += 1) {
      const a0 = (i / SEGMENTS) * Math.PI * 2;
      const a1 = ((i + 1) / SEGMENTS) * Math.PI * 2;
      push(Math.cos(a0), Math.sin(a0), Math.cos(a1), Math.sin(a1));
    }

    for (let i = 0; i < 4; i += 1) {
      const angle = (i / 4) * Math.PI * 2;
      push(Math.cos(angle) * 1.22, Math.sin(angle) * 1.22, Math.cos(angle) * 1.62, Math.sin(angle) * 1.62);
    }

    const geometry = new BufferGeometry();
    geometry.setAttribute(
      "position",
      new BufferAttribute(new Float32Array(positions), 3),
    );
    geometry.setAttribute(
      "aColor",
      new BufferAttribute(new Float32Array(colors), 3),
    );
    geometry.setAttribute(
      "aAlpha",
      new BufferAttribute(new Float32Array(alphas), 1),
    );
    geometry.setAttribute(
      "aFocus",
      new BufferAttribute(new Float32Array(alphas.length), 1),
    );
    geometry.setAttribute(
      "aFlow",
      new BufferAttribute(new Float32Array(alphas.length), 1),
    );

    const { material, uniforms } = createFilamentMaterial();
    uniforms.uOpacity.value = 0;
    uniforms.uNear.value = 40;
    uniforms.uFar.value = 60;
    uniforms.uFlowSpeed.value = 0;

    const object = new LineSegments(geometry, material);
    object.visible = false;
    return { geometry, material, object, uniforms };
  }, []);

  useEffect(
    () => () => {
      handle.geometry.dispose();
      handle.material.dispose();
    },
    [handle],
  );

  const opacityRef = useRef(0);

  useFrame((state, delta) => {
    const target = position ? 0.85 : 0;
    opacityRef.current = reducedMotion
      ? target
      : dampScalar(opacityRef.current, target, 9, delta);

    handle.uniforms.uOpacity.value = opacityRef.current;
    handle.object.visible = opacityRef.current > 0.01;

    if (position) {
      handle.object.position.set(position[0], position[1], position[2]);
    }
    handle.object.quaternion.copy(state.camera.quaternion);
    handle.object.scale.setScalar(radius);
  });

  return <primitive object={handle.object} />;
}
