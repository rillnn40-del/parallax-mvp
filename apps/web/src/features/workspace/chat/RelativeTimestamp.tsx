import { useSyncExternalStore } from "react";
import { formatCalibratedRelativeTime } from "../../../lib/api.ts";

const COARSE_CLOCK_INTERVAL_MS = 30_000;

const listeners = new Set<() => void>();
let currentTickMs = Date.now();
let timerId: number | null = null;

function subscribeCoarseClock(listener: () => void): () => void {
  if (listeners.size === 0 && typeof window !== "undefined") {
    currentTickMs = Date.now();
    timerId = window.setInterval(() => {
      currentTickMs = Date.now();
      for (const notify of listeners) {
        notify();
      }
    }, COARSE_CLOCK_INTERVAL_MS);
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0 && timerId !== null) {
      window.clearInterval(timerId);
      timerId = null;
    }
  };
}

function subscribeNoop(): () => void {
  return () => undefined;
}

function getCoarseClockSnapshot(): number {
  return currentTickMs;
}

export interface RelativeTimestampProps {
  readonly targetMs: number;
  readonly serverOffsetMs: number;
  /** Optional fixed timestamp override; skips the shared 30s clock when provided. */
  readonly nowMs?: number;
}

/**
 * Isolates the shared 30s calibrated relative-time tick to a leaf text node so
 * `ChatStage` and `React.memo(TurnRow)` do not re-render on clock intervals.
 */
export function RelativeTimestamp({
  targetMs,
  serverOffsetMs,
  nowMs,
}: RelativeTimestampProps) {
  const tickMs = useSyncExternalStore(
    nowMs === undefined ? subscribeCoarseClock : subscribeNoop,
    () => nowMs ?? getCoarseClockSnapshot(),
    () => nowMs ?? getCoarseClockSnapshot(),
  );
  return <>{formatCalibratedRelativeTime(targetMs, tickMs, serverOffsetMs)}</>;
}
