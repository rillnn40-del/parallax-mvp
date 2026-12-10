import { type RefObject, type UIEvent, useCallback, useLayoutEffect, useRef } from "react";

const RESTORE_TIMEOUT_MS = 500;
const SCROLL_KEYS = new Set([
  "ArrowUp",
  "ArrowDown",
  "PageUp",
  "PageDown",
  "Home",
  "End",
  " ",
]);

export interface UseRestoreScrollOptions {
  /** Changes reset/re-arm restoration (e.g. active lorebook ID, tab, or session ID). */
  readonly scrollKey: string;
  readonly initialScrollTop: number;
  /** Wait until scrollable content is mounted so skeleton height never clamps or skips restore. */
  readonly isReady?: boolean;
  /** Disable automatic restoration (e.g. when jumping to a highlighted anchor node). */
  readonly enabled?: boolean;
  /** Reuse an externally created ref when the caller also drives scroll imperatively. */
  readonly containerRef?: RefObject<HTMLDivElement | null>;
  readonly onScrollTopChange?: (scrollTop: number) => void;
  readonly onRestored?: (appliedTop: number) => void;
}

/**
 * Restores an overflow container's `scrollTop` synchronously before paint without
 * dropping restoration under React 19 StrictMode double-effects or slow content growth.
 * Suppresses transient clamped `scroll` callbacks until restoration settles or the user interacts.
 */
export function useRestoreScroll({
  scrollKey,
  initialScrollTop,
  isReady = true,
  enabled = true,
  containerRef,
  onScrollTopChange,
  onRestored,
}: UseRestoreScrollOptions) {
  const internalRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = containerRef ?? internalRef;

  const onScrollTopChangeRef = useRef(onScrollTopChange);
  onScrollTopChangeRef.current = onScrollTopChange;
  const onRestoredRef = useRef(onRestored);
  onRestoredRef.current = onRestored;

  const activeKeyRef = useRef<string | null>(null);
  const completedKeyRef = useRef<string | null>(null);
  const pendingTargetRef = useRef<number | null>(null);
  const userInteractedRef = useRef(false);

  useLayoutEffect(() => {
    const keyChanged = activeKeyRef.current !== scrollKey;
    if (keyChanged) {
      activeKeyRef.current = scrollKey;
      completedKeyRef.current = null;
      userInteractedRef.current = false;
      pendingTargetRef.current =
        enabled && initialScrollTop > 0 ? initialScrollTop : null;
    }

    if (!enabled) {
      pendingTargetRef.current = null;
      completedKeyRef.current = scrollKey;
      return;
    }

    const el = scrollRef.current;
    if (!el || !isReady) {
      return;
    }

    if (completedKeyRef.current === scrollKey) {
      return () => {
        if (
          pendingTargetRef.current === null &&
          el.isConnected &&
          el.scrollHeight > el.clientHeight
        ) {
          onScrollTopChangeRef.current?.(el.scrollTop);
        }
      };
    }

    const target = pendingTargetRef.current ?? (initialScrollTop > 0 ? initialScrollTop : 0);
    if (target <= 0) {
      pendingTargetRef.current = null;
      completedKeyRef.current = scrollKey;
      if (keyChanged && el.scrollTop !== 0) {
        el.scrollTop = 0;
        onRestoredRef.current?.(0);
      }
      return () => {
        if (
          pendingTargetRef.current === null &&
          el.isConnected &&
          el.scrollHeight > el.clientHeight
        ) {
          onScrollTopChangeRef.current?.(el.scrollTop);
        }
      };
    }

    pendingTargetRef.current = target;
    let disposed = false;
    let rafId: number | null = null;
    let timeoutId: number | null = null;
    let observer: ResizeObserver | null = null;

    const detachListeners = () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (timeoutId !== null) {
        window.clearTimeout(timeoutId);
        timeoutId = null;
      }
      if (observer) {
        observer.disconnect();
        observer = null;
      }
      el.removeEventListener("wheel", cancelForUserInput);
      el.removeEventListener("touchstart", cancelForUserInput);
      el.removeEventListener("pointerdown", cancelForUserInput);
      el.removeEventListener("keydown", handleKeyCancel);
    };

    const finish = (markCompleted: boolean) => {
      pendingTargetRef.current = null;
      if (markCompleted) {
        completedKeyRef.current = scrollKey;
      }
      detachListeners();
    };

    const cancelForUserInput = () => {
      userInteractedRef.current = true;
      finish(true);
    };

    const handleKeyCancel = (event: KeyboardEvent) => {
      if (SCROLL_KEYS.has(event.key)) {
        cancelForUserInput();
      }
    };

    const tryApply = (): boolean => {
      if (disposed || userInteractedRef.current) {
        return true;
      }
      const hasLayout = el.scrollHeight > 0 || el.clientHeight > 0;
      el.scrollTop = target;
      const appliedTop = el.scrollTop;
      if (!hasLayout) {
        finish(true);
        onRestoredRef.current?.(appliedTop);
        return true;
      }
      const maxScroll = Math.max(0, el.scrollHeight - el.clientHeight);
      if (maxScroll >= target - 1) {
        finish(true);
        onRestoredRef.current?.(appliedTop);
        return true;
      }
      onRestoredRef.current?.(appliedTop);
      return false;
    };

    if (!tryApply()) {
      el.addEventListener("wheel", cancelForUserInput, { passive: true });
      el.addEventListener("touchstart", cancelForUserInput, { passive: true });
      el.addEventListener("pointerdown", cancelForUserInput, { passive: true });
      el.addEventListener("keydown", handleKeyCancel);

      let frameAttempts = 0;
      const tick = () => {
        rafId = null;
        if (tryApply()) {
          return;
        }
        frameAttempts += 1;
        if (frameAttempts < 3) {
          rafId = window.requestAnimationFrame(tick);
        }
      };
      rafId = window.requestAnimationFrame(tick);

      if (typeof ResizeObserver === "function") {
        observer = new ResizeObserver(() => {
          tryApply();
        });
        observer.observe(el);
        if (el.firstElementChild) {
          observer.observe(el.firstElementChild);
        }
      }

      timeoutId = window.setTimeout(() => {
        if (!disposed) {
          tryApply();
          finish(true);
        }
      }, RESTORE_TIMEOUT_MS);
    }

    return () => {
      disposed = true;
      detachListeners();
      if (
        pendingTargetRef.current === null &&
        completedKeyRef.current === scrollKey &&
        el.isConnected &&
        el.scrollHeight > el.clientHeight
      ) {
        onScrollTopChangeRef.current?.(el.scrollTop);
      }
    };
  }, [enabled, initialScrollTop, isReady, scrollKey, scrollRef]);

  const handleScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    if (pendingTargetRef.current !== null && !userInteractedRef.current) {
      return;
    }
    onScrollTopChangeRef.current?.(event.currentTarget.scrollTop);
  }, []);

  return {
    scrollRef,
    handleScroll,
  } as const;
}
