import { useEffect, useRef, useState } from "react";

export const DEFAULT_POLL_INTERVAL_MS = 2_000;

export interface UseSessionPollingOptions {
  readonly sessionId: string | null;
  readonly pendingExtractionCount: number;
  readonly sleepPending: boolean;
  readonly paused?: boolean;
  readonly intervalMs?: number;
  readonly onPollMemories: () => void | Promise<unknown>;
  readonly onPollSession: () => void | Promise<unknown>;
}

function readDocumentVisible(): boolean {
  if (typeof document === "undefined") {
    return true;
  }
  return document.visibilityState === "visible";
}

/**
 * Conditional silent 2s background polling.
 * Active strictly when the tab is visible AND either memory extraction
 * (`pendingExtractionCount > 0`) or live-world prewarm (`sleepPending`) is running.
 * Never triggers skeletons (paired with `keepPreviousData`) and never touches form drafts.
 */
export function useSessionPolling({
  sessionId,
  pendingExtractionCount,
  sleepPending,
  paused = false,
  intervalMs = DEFAULT_POLL_INTERVAL_MS,
  onPollMemories,
  onPollSession,
}: UseSessionPollingOptions): { readonly isPolling: boolean } {
  const [visible, setVisible] = useState<boolean>(readDocumentVisible);

  const pollMemoriesRef = useRef(onPollMemories);
  const pollSessionRef = useRef(onPollSession);
  pollMemoriesRef.current = onPollMemories;
  pollSessionRef.current = onPollSession;

  useEffect(() => {
    if (typeof document === "undefined") {
      return;
    }
    const handleVisibility = () => {
      setVisible(document.visibilityState === "visible");
    };
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, []);

  const shouldPollMemories =
    !paused && Boolean(sessionId) && visible && pendingExtractionCount > 0;
  const shouldPollSession =
    !paused && Boolean(sessionId) && visible && sleepPending;
  const isPolling = shouldPollMemories || shouldPollSession;

  useEffect(() => {
    if (!isPolling || intervalMs <= 0) {
      return;
    }
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "visible") {
        return;
      }
      if (shouldPollMemories) {
        void pollMemoriesRef.current();
      }
      if (shouldPollSession) {
        void pollSessionRef.current();
      }
    }, intervalMs);

    return () => {
      window.clearInterval(timer);
    };
  }, [intervalMs, isPolling, shouldPollMemories, shouldPollSession]);

  return { isPolling };
}
