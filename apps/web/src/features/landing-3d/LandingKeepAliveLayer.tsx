import { Suspense, lazy, useState } from "react";

export function preloadLandingShowcase(): Promise<void> {
  return import("./LandingShowcase.tsx").then(() => undefined);
}

const LazyLandingShowcase = lazy(() =>
  import("./LandingShowcase.tsx").then((mod) => ({
    default: mod.LandingShowcase,
  })),
);

export interface LandingKeepAliveLayerProps {
  readonly active: boolean;
}

/**
 * Mounts the 3D landing showcase on demand after the first visit to `/` and
 * keeps it alive as an inert, GPU-paused (`frameloop="never"`) sibling layer
 * behind `/app` so returning to `/` skips WebGL/shader/particle rebuilds.
 */
export function LandingKeepAliveLayer({
  active,
}: LandingKeepAliveLayerProps) {
  const [hasVisited, setHasVisited] = useState(active);

  if (active && !hasVisited) {
    setHasVisited(true);
  }

  if (!hasVisited) {
    return null;
  }

  return (
    <div
      data-testid="landing-keepalive-layer"
      aria-hidden={!active || undefined}
      inert={!active || undefined}
      className={
        active
          ? "fixed inset-0 z-0"
          : "pointer-events-none invisible fixed inset-0 -z-10 opacity-0"
      }
    >
      <Suspense
        fallback={
          <div
            aria-hidden="true"
            className="h-dvh w-full bg-[#0e0f16]"
          />
        }
      >
        <LazyLandingShowcase active={active} />
      </Suspense>
    </div>
  );
}
