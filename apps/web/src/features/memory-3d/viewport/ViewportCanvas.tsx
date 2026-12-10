import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useRef, type ReactNode } from "react";

export interface ViewportCanvasProps {
  readonly children: ReactNode;
  readonly camera: {
    readonly fov: number;
    readonly near: number;
    readonly far: number;
    readonly position: readonly [number, number, number];
  };
  /** `false` renders on demand only, which is what reduced motion needs. */
  readonly continuous: boolean;
  readonly onContextLost: () => void;
  /** Decorative viewports are hidden from assistive tech. */
  readonly decorative?: boolean;
  readonly ariaLabel?: string;
}

const RENDERER_PROPS = {
  antialias: true,
  alpha: true,
  powerPreference: "high-performance",
} as const;

const DPR_RANGE: [number, number] = [1, 1.75];

function ContextLossGuard({ onLost }: { readonly onLost: () => void }) {
  const gl = useThree((state) => state.gl);
  const callbackRef = useRef(onLost);

  useEffect(() => {
    callbackRef.current = onLost;
  }, [onLost]);

  useEffect(() => {
    const element = gl.domElement;
    const handleLost = (event: Event) => {
      event.preventDefault();
      callbackRef.current();
    };
    element.addEventListener("webglcontextlost", handleLost);
    return () => {
      element.removeEventListener("webglcontextlost", handleLost);
    };
  }, [gl]);

  return null;
}

/**
 * Shared WebGL host for both 3D zones: capped device pixel ratio, demand
 * rendering when motion is reduced, and an immediate bail-out when the GPU
 * context is lost.
 */
export function ViewportCanvas({
  children,
  camera,
  continuous,
  onContextLost,
  decorative = false,
  ariaLabel,
}: ViewportCanvasProps) {
  return (
    <Canvas
      className="h-full w-full"
      dpr={DPR_RANGE}
      frameloop={continuous ? "always" : "demand"}
      camera={{
        fov: camera.fov,
        near: camera.near,
        far: camera.far,
        position: [camera.position[0], camera.position[1], camera.position[2]],
      }}
      gl={RENDERER_PROPS}
      aria-hidden={decorative ? true : undefined}
      role={decorative ? undefined : "img"}
      aria-label={decorative ? undefined : ariaLabel}
    >
      <ContextLossGuard onLost={onContextLost} />
      {children}
    </Canvas>
  );
}
