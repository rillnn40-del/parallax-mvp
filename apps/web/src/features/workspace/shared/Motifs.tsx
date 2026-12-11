import type { EpistemicType, MemoryHolder } from "@parallax/shared";
import {
  MEMORY_EPISTEMIC_LABELS,
  MEMORY_PRIVATE_FACT_LABEL,
} from "./copy.ts";

export type EclipsePhase = "fact" | "belief" | "lie" | "loop";

/** M4 · Tilted Keplerian brand mark (18–22px). */
export function KeplerMark({
  className = "size-5",
}: {
  readonly className?: string;
}) {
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

/** M4 · Empty-state Cassini division arcs (strictly unmounted once data exists). */
export function CassiniArcs({
  className = "pointer-events-none size-[340px] max-w-full",
}: {
  readonly className?: string;
}) {
  return (
    <svg
      viewBox="0 0 360 360"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M180 28V68M180 292V332M28 180H68M292 180H332"
        stroke="rgba(255,255,255,0.06)"
        strokeWidth="1"
        strokeLinecap="round"
      />
      <circle
        cx="180"
        cy="180"
        r="128"
        stroke="rgba(255,255,255,0.055)"
        strokeWidth="1"
        strokeDasharray="190 22 120 28"
      />
      <circle
        cx="180"
        cy="180"
        r="102"
        stroke="rgba(214,184,138,0.12)"
        strokeWidth="1"
        strokeDasharray="140 34 200 40"
      />
      <circle
        cx="180"
        cy="180"
        r="74"
        stroke="rgba(255,255,255,0.045)"
        strokeWidth="1"
        strokeDasharray="96 18 140 24"
      />
      <ellipse
        cx="180"
        cy="180"
        rx="148"
        ry="52"
        transform="rotate(-24 180 180)"
        stroke="rgba(214,184,138,0.11)"
        strokeWidth="1"
        strokeDasharray="180 26 110 30"
      />
      <circle cx="180" cy="180" r="4" fill="rgba(214,184,138,0.22)" />
    </svg>
  );
}

/** M1 · Active worldline cardinal reticle node (18x18). */
export function MeridianReticle({
  className = "size-[18px]",
}: {
  readonly className?: string;
}) {
  return (
    <svg
      viewBox="0 0 18 18"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <circle cx="9" cy="9" r="4.6" stroke="currentColor" strokeWidth="1.15" />
      <circle cx="9" cy="9" r="1.8" fill="currentColor" />
      <path
        d="M9 1.5V3.4M9 14.6V16.5M1.5 9H3.4M14.6 9H16.5"
        stroke="currentColor"
        strokeWidth="1.1"
        strokeLinecap="round"
      />
    </svg>
  );
}

export type MeridianWaypointKind =
  | "active"
  | "starred"
  | "marked"
  | "streaming"
  | "plain";

/**
 * Astronomical waypoint glyphs sharing `MeridianReticle`'s hairline craft
 * (1.1–1.2px strokes over a clean canvas cutout so the vertical meridian breaks cleanly).
 */
export function MeridianWaypoint({
  kind,
  emphasized = false,
  className = "size-[16px]",
}: {
  readonly kind: MeridianWaypointKind;
  readonly emphasized?: boolean;
  readonly className?: string;
}) {
  if (kind === "active") {
    return <MeridianReticle className={className} />;
  }
  if (kind === "starred") {
    return (
      <svg
        viewBox="0 0 16 16"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <path
          d="M8 1.6L9.8 6.2L14.4 8L9.8 9.8L8 14.4L6.2 9.8L1.6 8L6.2 6.2Z"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeLinejoin="round"
          fill="var(--oa-canvas)"
        />
        <circle cx="8" cy="8" r={emphasized ? 1.8 : 1.4} fill="currentColor" />
      </svg>
    );
  }
  if (kind === "streaming") {
    return (
      <svg
        viewBox="0 0 16 16"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <circle
          cx="8"
          cy="8"
          r="5.4"
          stroke="currentColor"
          strokeWidth="1.1"
          strokeDasharray="2.6 2.2"
          strokeLinecap="round"
          fill="var(--oa-canvas)"
        />
        <circle
          cx="8"
          cy="8"
          r="2.2"
          fill="currentColor"
          className="oa-pulse-dot"
        />
      </svg>
    );
  }
  if (kind === "marked") {
    return (
      <svg
        viewBox="0 0 16 16"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <circle
          cx="8"
          cy="8"
          r="5"
          stroke="currentColor"
          strokeWidth="1.1"
          fill="var(--oa-canvas)"
        />
        <circle cx="8" cy="8" r={emphasized ? 2.1 : 1.7} fill="currentColor" />
      </svg>
    );
  }
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <circle
        cx="8"
        cy="8"
        r="4.2"
        stroke="currentColor"
        strokeWidth="1.15"
        fill="var(--oa-canvas)"
      />
      <circle
        cx="8"
        cy="8"
        r={emphasized ? 1.7 : 1.1}
        fill="currentColor"
        opacity={emphasized ? 1 : 0.45}
      />
    </svg>
  );
}

export interface OrbitalGaugeProps {
  /** Normalized scalar in [0, 1], or null for inactive / classic mode. */
  readonly value: number | null;
  readonly variant?: "compact" | "micro" | "dial";
  readonly tone?: "gold" | "cyan" | "muted";
  readonly className?: string;
}

const DIAL_TICKS = Array.from({ length: 12 }, (_, idx) => {
  const angle = (idx * 30 * Math.PI) / 180;
  const isCardinal = idx % 3 === 0;
  const outer = 36;
  const inner = isCardinal ? 31.5 : 33.5;
  return {
    key: idx,
    x1: 38 + Math.cos(angle) * inner,
    y1: 38 + Math.sin(angle) * inner,
    x2: 38 + Math.cos(angle) * outer,
    y2: 38 + Math.sin(angle) * outer,
    strong: isCardinal,
  };
});

/** M2 · Cardinal-tick orbital gauge (4-tick compact/micro or 12-tick dial). */
export function OrbitalGauge({
  value,
  variant = "compact",
  tone = "cyan",
  className,
}: OrbitalGaugeProps) {
  const clamped =
    value === null || !Number.isFinite(value)
      ? 0
      : Math.min(1, Math.max(0, value));
  const strokeColorClass =
    value === null || tone === "muted"
      ? "text-[rgba(255,255,255,0.28)]"
      : tone === "cyan"
        ? "text-[var(--oa-cyan)]"
        : "text-[var(--oa-gold)]";

  if (variant === "dial") {
    const r = 26;
    const circumference = 2 * Math.PI * r;
    const offset = circumference * (1 - clamped);
    return (
      <svg
        viewBox="0 0 76 76"
        width="76"
        height="76"
        fill="none"
        className={`shrink-0 ${strokeColorClass} ${className ?? ""}`}
        aria-hidden="true"
      >
        {DIAL_TICKS.map((tick) => (
          <line
            key={tick.key}
            x1={tick.x1}
            y1={tick.y1}
            x2={tick.x2}
            y2={tick.y2}
            stroke={
              tick.strong
                ? "rgba(255,255,255,0.28)"
                : "rgba(255,255,255,0.14)"
            }
            strokeWidth={tick.strong ? "1.2" : "1"}
            strokeLinecap="round"
          />
        ))}
        <circle
          cx="38"
          cy="38"
          r={r}
          stroke="rgba(255,255,255,0.10)"
          strokeWidth="2.4"
        />
        {value !== null ? (
          <circle
            cx="38"
            cy="38"
            r={r}
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            transform="rotate(-90 38 38)"
            className="oa-gauge-arc"
          />
        ) : null}
      </svg>
    );
  }

  const size = variant === "micro" ? 20 : 24;
  const r = 9.5;
  const circumference = 2 * Math.PI * r;
  const offset = circumference * (1 - clamped);

  return (
    <svg
      viewBox="0 0 28 28"
      width={size}
      height={size}
      fill="none"
      className={`shrink-0 ${strokeColorClass} ${className ?? ""}`}
      aria-hidden="true"
    >
      <path
        d="M14 1.5V3.2M14 24.8V26.5M1.5 14H3.2M24.8 14H26.5"
        stroke="rgba(255,255,255,0.22)"
        strokeWidth="1"
        strokeLinecap="round"
      />
      <circle
        cx="14"
        cy="14"
        r={r}
        stroke="rgba(255,255,255,0.10)"
        strokeWidth="1.8"
      />
      {value !== null ? (
        <circle
          cx="14"
          cy="14"
          r={r}
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 14 14)"
          className="oa-gauge-arc"
        />
      ) : null}
    </svg>
  );
}

/** M3 · Horizon eclipse phase glyph (always pair with a visible text label). */
export function EclipseGlyph({
  phase,
  className = "size-3.5 shrink-0",
}: {
  readonly phase: EclipsePhase;
  readonly className?: string;
}) {
  if (phase === "loop") {
    return (
      <svg viewBox="0 0 14 14" fill="none" className={className} aria-hidden="true">
        <path
          d="M2.6 6.2A4.6 4.6 0 0 1 11.2 4.8"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeLinecap="round"
        />
        <path
          d="M11.4 7.8A4.6 4.6 0 0 1 2.8 9.2"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeLinecap="round"
        />
        <circle cx="11.2" cy="4.8" r="1.15" fill="currentColor" />
        <circle cx="2.8" cy="9.2" r="1.15" fill="currentColor" />
      </svg>
    );
  }
  if (phase === "belief") {
    return (
      <svg viewBox="0 0 14 14" fill="none" className={className} aria-hidden="true">
        <circle cx="7" cy="7" r="4.8" stroke="currentColor" strokeWidth="1.15" />
        <path d="M7 2.2A4.8 4.8 0 0 1 7 11.8Z" fill="currentColor" />
      </svg>
    );
  }
  if (phase === "lie") {
    return (
      <svg viewBox="0 0 14 14" fill="none" className={className} aria-hidden="true">
        <circle
          cx="7"
          cy="7"
          r="4.8"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeDasharray="2.1 2.1"
          strokeLinecap="round"
        />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 14 14" fill="none" className={className} aria-hidden="true">
      <circle cx="7" cy="7" r="4.8" stroke="currentColor" strokeWidth="1.15" />
      <circle cx="7" cy="7" r="2.2" fill="currentColor" />
    </svg>
  );
}

export function getMemoryPhaseMeta(memory: {
  readonly epistemicType?: EpistemicType;
  readonly holders?: readonly MemoryHolder[];
  readonly isLoopCarryover?: boolean;
}): {
  readonly phase: EclipsePhase;
  readonly label: string;
  readonly holderLabel: string;
  readonly isGoldAccent: boolean;
} {
  const holders = memory.holders ?? ["*"];
  const onlyUser = holders.length === 1 && holders[0] === "user";
  const onlyChar = holders.length === 1 && holders[0] === "char";
  const holderLabel = holders.includes("*")
    ? "双方知晓"
    : onlyUser
      ? "仅你知晓"
      : onlyChar
        ? "仅角色知晓"
        : "部分知晓";

  if (memory.isLoopCarryover) {
    return {
      phase: "loop",
      label: "跨轮回携入",
      holderLabel,
      isGoldAccent: true,
    };
  }
  if (memory.epistemicType === "lie") {
    return {
      phase: "lie",
      label: MEMORY_EPISTEMIC_LABELS.lie,
      holderLabel,
      isGoldAccent: true,
    };
  }
  if (memory.epistemicType === "belief") {
    return {
      phase: "belief",
      label: MEMORY_EPISTEMIC_LABELS.belief,
      holderLabel,
      isGoldAccent: true,
    };
  }
  if (onlyUser) {
    return {
      phase: "lie",
      label: MEMORY_PRIVATE_FACT_LABEL,
      holderLabel,
      isGoldAccent: false,
    };
  }
  return {
    phase: "fact",
    label: MEMORY_EPISTEMIC_LABELS.fact,
    holderLabel,
    isGoldAccent: false,
  };
}
