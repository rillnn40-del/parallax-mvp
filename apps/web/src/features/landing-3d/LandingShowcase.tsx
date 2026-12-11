import { Link, useNavigate } from "@tanstack/react-router";
import { ArrowRight, Eye, EyeOff, Maximize2, Minimize2 } from "lucide-react";
import {
  type MouseEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { SpatialErrorBoundary } from "../memory-3d/viewport/SpatialErrorBoundary.tsx";
import { usePrefersReducedMotion } from "../memory-3d/viewport/usePrefersReducedMotion.ts";
import { LandingScene, type PointerOffset } from "./LandingScene.tsx";

export interface LandingShowcaseProps {
  /** `false` when kept alive behind `/app` to pause GPU rendering and global listeners. */
  readonly active?: boolean;
}

const FOREGROUND_VISIBLE = "parallax-fade-enter opacity-100 translate-y-0";
const FOREGROUND_HIDDEN =
  "parallax-fade-enter pointer-events-none opacity-0 translate-y-1";

function OrbitalSeal({ className = "size-[22px]" }: { readonly className?: string }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <ellipse
        cx="10"
        cy="10"
        rx="8.2"
        ry="3.1"
        transform="rotate(-26 10 10)"
        stroke="currentColor"
        strokeWidth="1.25"
      />
      <ellipse
        cx="10"
        cy="10"
        rx="6.6"
        ry="2.2"
        transform="rotate(22 10 10)"
        stroke="currentColor"
        strokeOpacity="0.38"
        strokeWidth="0.9"
      />
      <circle
        cx="10"
        cy="10"
        r="2.7"
        fill="var(--oa-canvas)"
        stroke="currentColor"
        strokeWidth="1.25"
      />
      <circle cx="10" cy="10" r="0.95" fill="currentColor" />
    </svg>
  );
}

export function LandingShowcase({ active = true }: LandingShowcaseProps) {
  const navigate = useNavigate();
  const reducedMotion = usePrefersReducedMotion();
  const rootRef = useRef<HTMLElement | null>(null);
  const pointer = useRef<PointerOffset>({ x: 0, y: 0 });
  const hudDistance = useRef<HTMLSpanElement | null>(null);
  const hudEnergy = useRef<HTMLSpanElement | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [fatalError, setFatalError] = useState(false);
  const [firstFrameReady, setFirstFrameReady] = useState(false);
  const [sceneRecoveryKey, setSceneRecoveryKey] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const [charging, setCharging] = useState(false);
  const [pureView, setPureView] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);

  // Sync keep-alive active transitions: release transient hover/fullscreen state on
  // hide and auto-recover from any background WebGL context loss on return.
  useEffect(() => {
    if (!active) {
      setCharging(false);
      setLeaving(false);
      if (
        rootRef.current &&
        document.fullscreenElement === rootRef.current
      ) {
        void document.exitFullscreen().catch(() => undefined);
      }
      return;
    }
    setLeaving(false);
    if (contextLost && !fatalError) {
      setContextLost(false);
      setFirstFrameReady(false);
      setSceneRecoveryKey((prev) => prev + 1);
    }
  }, [active, contextLost, fatalError]);

  // Safety valve: if navigation is cancelled after clicking Enter, resume rendering.
  useEffect(() => {
    if (!leaving || !active) {
      return;
    }
    const timer = window.setTimeout(() => {
      setLeaving(false);
    }, 1500);
    return () => {
      window.clearTimeout(timer);
    };
  }, [active, leaving]);

  useEffect(() => {
    if (!active || reducedMotion) {
      pointer.current = { x: 0, y: 0 };
      return;
    }
    const handleMove = (event: PointerEvent) => {
      pointer.current = {
        x: (event.clientX / Math.max(1, window.innerWidth)) * 2 - 1,
        y: -((event.clientY / Math.max(1, window.innerHeight)) * 2 - 1),
      };
    };
    window.addEventListener("pointermove", handleMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", handleMove);
    };
  }, [active, reducedMotion]);

  useEffect(() => {
    const handleChange = () => {
      setFullscreen(document.fullscreenElement !== null);
    };
    document.addEventListener("fullscreenchange", handleChange);
    return () => {
      document.removeEventListener("fullscreenchange", handleChange);
    };
  }, []);

  useEffect(() => {
    if (!active || pureView) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== "Enter" ||
        event.repeat ||
        event.defaultPrevented ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.shiftKey
      ) {
        return;
      }
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        target.closest("button, a, input, textarea, select")
      ) {
        return;
      }
      event.preventDefault();
      setLeaving(true);
      void navigate({ to: "/app" });
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [active, navigate, pureView]);

  const handleEnterClick = useCallback((event: MouseEvent<HTMLAnchorElement>) => {
    if (
      event.defaultPrevented ||
      event.button !== 0 ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    ) {
      return;
    }
    setLeaving(true);
  }, []);

  const handleFirstFrame = useCallback(() => {
    setFirstFrameReady(true);
  }, []);

  const handleContextLost = useCallback(() => {
    setContextLost(true);
    setFirstFrameReady(false);
  }, []);

  const handleContextRestored = useCallback(() => {
    if (!fatalError) {
      setContextLost(false);
    }
  }, [fatalError]);

  const handleSceneError = useCallback(() => {
    setFatalError(true);
    setContextLost(true);
    setFirstFrameReady(false);
  }, []);

  const togglePureView = useCallback(() => {
    setPureView((prev) => {
      const next = !prev;
      if (next) {
        setCharging(false);
      }
      return next;
    });
  }, []);

  const toggleFullscreen = useCallback(() => {
    const element = rootRef.current;
    if (!element) {
      return;
    }
    if (document.fullscreenElement) {
      void document.exitFullscreen();
      return;
    }
    void element.requestFullscreen().catch(() => {
      setFullscreen(false);
    });
  }, []);

  const foregroundClass = pureView ? FOREGROUND_HIDDEN : FOREGROUND_VISIBLE;
  const scenePaused = !active || leaving;

  return (
    <main
      ref={rootRef}
      data-testid="landing-showcase"
      data-scene-paused={scenePaused ? "true" : "false"}
      className="relative flex h-dvh w-full flex-col justify-between overflow-hidden bg-[#0e0f16] text-[var(--oa-ink-1)] select-none"
    >
      {/* Full-bleed interactive 3D particle canvas — fades in once frame 1 is ready */}
      <div
        data-testid="landing-canvas-layer"
        data-ready={firstFrameReady ? "true" : "false"}
        className={`absolute inset-0 transition-opacity duration-[220ms] ease-[var(--motion-ease-main)] ${
          firstFrameReady ? "opacity-100" : "opacity-0"
        }`}
      >
        {contextLost ? null : (
          <SpatialErrorBoundary
            key={sceneRecoveryKey}
            fallback={null}
            onError={handleSceneError}
          >
            <LandingScene
              reducedMotion={reducedMotion}
              paused={scenePaused}
              pointer={pointer}
              charging={charging}
              hudDistance={hudDistance}
              hudEnergy={hudEnergy}
              onContextLost={handleContextLost}
              onContextRestored={handleContextRestored}
              onFirstFrame={handleFirstFrame}
            />
          </SpatialErrorBoundary>
        )}
      </div>

      {/* Whisper-quiet outer vignette & lower edge floor; zero center blotch over core */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_50%_48%,transparent_58%,rgba(15,15,16,0.56)_100%)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-28 bg-[linear-gradient(to_top,rgba(15,15,16,0.38)_0%,transparent_100%)]"
      />

      {/* Top corners: unified brand seal + wordmark + brief tagline (left) & unboxed controls (right) */}
      <header
        className="pointer-events-none relative z-[var(--oa-z-base)] flex w-full items-start justify-between px-6 sm:px-9"
        style={{
          paddingTop: "max(20px, env(safe-area-inset-top))",
        }}
      >
        <div
          aria-hidden={pureView}
          className={`flex flex-col gap-0.5 ${foregroundClass}`}
        >
          <div className="flex items-center gap-2.5">
            <OrbitalSeal className="size-5 shrink-0 text-[var(--oa-gold)]" />
            <h1 className="text-oa-brand font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
              Parallax
            </h1>
          </div>
          <p className="pl-[30px] text-oa-micro tracking-[0.06em] text-[var(--oa-ink-3)]">
            长线叙事与记忆观测台
          </p>
        </div>

        <nav
          aria-label="观览控制"
          className={`pointer-events-auto flex items-center gap-1 transition-opacity duration-[180ms] ease-[var(--motion-ease-default)] ${
            pureView ? "opacity-55 hover:opacity-100 focus-within:opacity-100" : "opacity-100"
          }`}
        >
          <button
            type="button"
            aria-pressed={pureView}
            onClick={togglePureView}
            className="inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,color] duration-[150ms] ease-[var(--motion-ease-default)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
          >
            {pureView ? (
              <Eye className="size-3.5" aria-hidden="true" />
            ) : (
              <EyeOff className="size-3.5" aria-hidden="true" />
            )}
            <span>{pureView ? "显示" : "纯净"}</span>
          </button>

          <span
            aria-hidden="true"
            className="h-3 w-px bg-[var(--oa-line)]"
          />

          <button
            type="button"
            aria-pressed={fullscreen}
            onClick={toggleFullscreen}
            className="inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,color] duration-[150ms] ease-[var(--motion-ease-default)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
          >
            {fullscreen ? (
              <Minimize2 className="size-3.5" aria-hidden="true" />
            ) : (
              <Maximize2 className="size-3.5" aria-hidden="true" />
            )}
            <span>{fullscreen ? "退出全屏" : "全屏"}</span>
          </button>
        </nav>
      </header>

      {/* Bottom corners: whisper-quiet live telemetry (left) & sole CTA (right) */}
      <footer
        aria-hidden={pureView}
        className={`pointer-events-none relative z-[var(--oa-z-base)] flex w-full items-end justify-between gap-4 px-6 sm:px-9 ${foregroundClass}`}
        style={{
          paddingBottom: "max(24px, env(safe-area-inset-bottom))",
        }}
      >
        <div className="oa-tnum flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 pb-1 font-mono text-oa-micro text-[var(--oa-ink-3)]">
          <span ref={hudDistance}>视距 15.8</span>
          <span aria-hidden="true" className="text-[var(--oa-ink-4)]">
            ·
          </span>
          <span ref={hudEnergy}>亮度 50% · 视界深度 0%</span>
          <span aria-hidden="true" className="hidden text-[var(--oa-ink-4)] sm:inline">
            ·
          </span>
          <span className="hidden font-sans text-[var(--oa-ink-3)] sm:inline">
            滚轮推近视界
          </span>
        </div>

        <Link
          to="/app"
          data-testid="enter-workspace-cta"
          aria-keyshortcuts="Enter"
          tabIndex={pureView || !active ? -1 : undefined}
          onClick={handleEnterClick}
          onPointerEnter={() => setCharging(true)}
          onPointerLeave={() => setCharging(false)}
          onFocus={() => setCharging(true)}
          onBlur={() => setCharging(false)}
          className={`group inline-flex h-11 shrink-0 items-center gap-2.5 rounded-full border border-[rgba(232,232,234,0.28)] bg-[rgba(15,15,16,0.58)] px-6 text-oa-ctl font-medium text-[var(--oa-ink-1)] shadow-[0_0_24px_rgba(214,184,138,0.08)] backdrop-blur-[6px] transition-[border-color,background-color,color,box-shadow,transform] duration-[180ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-gold)] hover:bg-[rgba(214,184,138,0.12)] hover:text-[var(--oa-gold)] hover:shadow-[0_0_30px_rgba(214,184,138,0.22)] focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[var(--oa-gold)] active:scale-[0.98] ${
            pureView ? "pointer-events-none" : "pointer-events-auto"
          }`}
        >
          <span>进入</span>
          <ArrowRight
            className="size-4 transition-transform duration-[180ms] ease-[var(--motion-ease-default)] group-hover:translate-x-0.5"
            aria-hidden="true"
          />
        </Link>
      </footer>
    </main>
  );
}
