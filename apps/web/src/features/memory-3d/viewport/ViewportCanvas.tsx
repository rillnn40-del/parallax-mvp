import { Canvas, useFrame, useThree } from "@react-three/fiber";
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
  /** When `true`, suspends the R3F render loop (`frameloop="never"`) for zero off-screen GPU/CPU work. */
  readonly paused?: boolean;
  readonly onContextLost: () => void;
  readonly onContextRestored?: () => void;
  /** Fires once after the first WebGL frame has been submitted, enabling fade-in over a quiet static backdrop. */
  readonly onFirstFrame?: () => void;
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

function ContextLossGuard({
  onLost,
  onRestored,
}: {
  readonly onLost: () => void;
  readonly onRestored?: () => void;
}) {
  const gl = useThree((state) => state.gl);
  const lostRef = useRef(onLost);
  const restoredRef = useRef(onRestored);

  useEffect(() => {
    lostRef.current = onLost;
  }, [onLost]);

  useEffect(() => {
    restoredRef.current = onRestored;
  }, [onRestored]);

  useEffect(() => {
    const element = gl.domElement;
    const handleLost = (event: Event) => {
      event.preventDefault();
      lostRef.current();
    };
    const handleRestored = () => {
      restoredRef.current?.();
    };
    element.addEventListener("webglcontextlost", handleLost);
    element.addEventListener("webglcontextrestored", handleRestored);
    return () => {
      element.removeEventListener("webglcontextlost", handleLost);
      element.removeEventListener("webglcontextrestored", handleRestored);
    };
  }, [gl]);

  return null;
}

function FirstFrameSignal({
  onFirstFrame,
}: {
  readonly onFirstFrame?: () => void;
}) {
  const notifiedRef = useRef(false);
  const callbackRef = useRef(onFirstFrame);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    callbackRef.current = onFirstFrame;
  }, [onFirstFrame]);

  useEffect(
    () => () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    },
    [],
  );

  useFrame(() => {
    if (notifiedRef.current) {
      return;
    }
    notifiedRef.current = true;
    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = null;
      callbackRef.current?.();
    });
  });

  return null;
}

function ResumeInvalidator({
  paused,
  continuous,
}: {
  readonly paused: boolean;
  readonly continuous: boolean;
}) {
  const invalidate = useThree((state) => state.invalidate);
  const wasPausedRef = useRef(paused);

  useEffect(() => {
    if (wasPausedRef.current && !paused && !continuous) {
      invalidate();
    }
    wasPausedRef.current = paused;
  }, [continuous, invalidate, paused]);

  return null;
}

/**
 * Shared WebGL host for both 3D zones: capped device pixel ratio, demand
 * rendering when motion is reduced, optional off-screen pause (`frameloop="never"`),
 * first-frame readiness signal, and WebGL context loss/restore guards.
 */
export function ViewportCanvas({
  children,
  camera,
  continuous,
  paused = false,
  onContextLost,
  onContextRestored,
  onFirstFrame,
  decorative = false,
  ariaLabel,
}: ViewportCanvasProps) {
  const frameloop = paused ? "never" : continuous ? "always" : "demand";

  return (
    <Canvas
      className="h-full w-full"
      dpr={DPR_RANGE}
      frameloop={frameloop}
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
      <ContextLossGuard
        onLost={onContextLost}
        onRestored={onContextRestored}
      />
      <FirstFrameSignal onFirstFrame={onFirstFrame} />
      <ResumeInvalidator paused={paused} continuous={continuous} />
      {children}
    </Canvas>
  );
}
