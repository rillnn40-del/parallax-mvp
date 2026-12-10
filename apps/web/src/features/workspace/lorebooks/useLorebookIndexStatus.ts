import type { LorebookIndexJobStatus } from "@parallax/shared";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiClient } from "../../../lib/api.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { formatIndexingSidebarSummary } from "./LorebookIndexProgressBar.tsx";

const DEFAULT_REVEAL_DELAY_MS = 380;
const DEFAULT_POLL_INTERVAL_MS = 850;
const MANUAL_TOAST_SUPPRESS_WINDOW_MS = 15_000;

export function isActiveLorebookIndexJob(job: LorebookIndexJobStatus): boolean {
  return (
    job.phase === "queued" ||
    job.phase === "enriching" ||
    job.phase === "embedding"
  );
}

function isLorebookIndexJob(value: unknown): value is LorebookIndexJobStatus {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return false;
  }
  const record = value as Record<string, unknown>;
  return (
    typeof record["jobId"] === "number" &&
    typeof record["lorebookId"] === "string" &&
    typeof record["bookName"] === "string" &&
    typeof record["phase"] === "string" &&
    typeof record["kind"] === "string" &&
    typeof record["trigger"] === "string"
  );
}

function phasePriority(phase: LorebookIndexJobStatus["phase"]): number {
  if (phase === "enriching" || phase === "embedding") {
    return 2;
  }
  if (phase === "queued") {
    return 1;
  }
  return 0;
}

export interface UseLorebookIndexStatusOptions {
  readonly serverOffsetMs?: number;
  readonly suppressedManualBookIds: ReadonlySet<string>;
  readonly revealDelayMs?: number;
  readonly pollIntervalMs?: number;
}

/**
 * On-demand poller for `GET /api/lorebooks/index-status`.
 * Stays completely idle (0 background polling) when no lorebook indexing jobs
 * are active, delays inline reveal slightly to suppress sub-second flicker,
 * and emits deduplicated terminal Toasts according to job trigger severity.
 */
export function useLorebookIndexStatus({
  serverOffsetMs = 0,
  suppressedManualBookIds,
  revealDelayMs = DEFAULT_REVEAL_DELAY_MS,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
}: UseLorebookIndexStatusOptions) {
  const toast = useAppToast();
  const [jobs, setJobs] = useState<readonly LorebookIndexJobStatus[]>([]);
  const [clockTick, setClockTick] = useState(0);

  const serverOffsetRef = useRef(serverOffsetMs);
  const hasOwnOffsetRef = useRef(false);
  if (!hasOwnOffsetRef.current) {
    serverOffsetRef.current = serverOffsetMs;
  }
  const suppressedManualIdsRef = useRef(suppressedManualBookIds);
  suppressedManualIdsRef.current = suppressedManualBookIds;

  const localManualHandledAtRef = useRef<Map<string, number>>(new Map());
  const seenFinishedIdsRef = useRef<Set<number>>(new Set());
  const initializedRef = useRef(false);
  const inFlightRef = useRef(false);
  const rerunRequestedRef = useRef(false);
  const mountedRef = useRef(true);

  const emitTerminalToasts = useCallback(
    (incoming: readonly LorebookIndexJobStatus[]) => {
      const now = Date.now();
      for (const [bookId, markedAt] of localManualHandledAtRef.current.entries()) {
        if (now - markedAt > MANUAL_TOAST_SUPPRESS_WINDOW_MS) {
          localManualHandledAtRef.current.delete(bookId);
        }
      }

      if (!initializedRef.current) {
        initializedRef.current = true;
        for (const job of incoming) {
          if (!isActiveLorebookIndexJob(job)) {
            seenFinishedIdsRef.current.add(job.jobId);
          }
        }
        return;
      }

      for (const job of incoming) {
        if (isActiveLorebookIndexJob(job) || seenFinishedIdsRef.current.has(job.jobId)) {
          continue;
        }
        seenFinishedIdsRef.current.add(job.jobId);

        if (job.trigger === "manual" && job.kind === "enrich") {
          const handledLocally =
            suppressedManualIdsRef.current.has(job.lorebookId) ||
            localManualHandledAtRef.current.has(job.lorebookId);
          if (handledLocally) {
            continue;
          }
          if (job.phase === "failed") {
            toast.error(`「${job.bookName}」重建索引失败，请稍后重试`);
            continue;
          }
          if (!job.hasEmbeddingModel) {
            const msg = `「${job.bookName}」目录摘要已更新（新生成 ${String(job.enriched)} 条，复用 ${String(job.reused)} 条；尚未配置向量模型）`;
            if (job.failed > 0) {
              toast.error(`${msg.slice(0, -1)}，失败 ${String(job.failed)} 条）`);
            } else {
              toast.success(msg);
            }
            continue;
          }
          const embedNote =
            job.embedded > 0 ? `，更新向量 ${String(job.embedded)} 条` : "";
          if (job.failed > 0) {
            toast.error(
              `「${job.bookName}」索引已更新（新生成 ${String(job.enriched)}、复用 ${String(job.reused)}、失败 ${String(job.failed)}${embedNote}）`,
            );
          } else {
            toast.success(
              `「${job.bookName}」索引已同步（新生成 ${String(job.enriched)} 条，复用 ${String(job.reused)} 条${embedNote}）`,
            );
          }
          continue;
        }

        if (job.trigger === "import" || job.trigger === "manual") {
          if (job.phase === "failed") {
            toast.error(`「${job.bookName}」向量索引更新失败，请稍后重试`);
          } else if (job.hasEmbeddingModel && job.failed > 0) {
            toast.error(
              `「${job.bookName}」向量索引部分失败（成功 ${String(job.embedded)} 条，失败 ${String(job.failed)} 条）`,
            );
          } else if (job.hasEmbeddingModel && job.embedded > 0) {
            toast.success(
              `「${job.bookName}」向量索引已完成（更新 ${String(job.embedded)} 条）`,
            );
          }
          continue;
        }

        // Background incremental warm stays silent on success and only alerts on failures.
        if (job.phase === "failed") {
          toast.error(`「${job.bookName}」后台索引更新失败，请稍后重试`);
        } else if (job.hasEmbeddingModel && job.failed > 0) {
          toast.error(
            `「${job.bookName}」后台索引更新部分失败（失败 ${String(job.failed)} 条）`,
          );
        }
      }
    },
    [toast],
  );

  const refresh = useCallback(async () => {
    if (inFlightRef.current) {
      rerunRequestedRef.current = true;
      return;
    }
    inFlightRef.current = true;
    try {
      const res = await apiClient.api.lorebooks["index-status"].$get();
      if (!res.ok) {
        return;
      }
      const raw: unknown = await res.json();
      if (
        !raw ||
        typeof raw !== "object" ||
        !Array.isArray((raw as { readonly jobs?: unknown }).jobs)
      ) {
        return;
      }
      const rawObj = raw as {
        readonly jobs: unknown[];
        readonly serverNowMs?: unknown;
      };
      if (
        typeof rawObj.serverNowMs === "number" &&
        Number.isFinite(rawObj.serverNowMs)
      ) {
        serverOffsetRef.current = rawObj.serverNowMs - Date.now();
        hasOwnOffsetRef.current = true;
      }
      const parsed = rawObj.jobs.filter(isLorebookIndexJob);
      if (!mountedRef.current) {
        return;
      }
      emitTerminalToasts(parsed);
      setJobs(parsed);
    } catch {
      // Transient local-read failure will retry on the next user-triggered check.
    } finally {
      inFlightRef.current = false;
      if (rerunRequestedRef.current && mountedRef.current) {
        rerunRequestedRef.current = false;
        void refresh();
      }
    }
  }, [emitTerminalToasts]);

  useEffect(() => {
    mountedRef.current = true;
    void refresh();
    return () => {
      mountedRef.current = false;
    };
  }, [refresh]);

  const activeJobs = useMemo(
    () => jobs.filter((job) => isActiveLorebookIndexJob(job)),
    [jobs],
  );

  const hasActiveJobs =
    activeJobs.length > 0 || suppressedManualBookIds.size > 0;

  useEffect(() => {
    if (!hasActiveJobs) {
      return;
    }
    const timer = window.setInterval(() => {
      void refresh();
    }, pollIntervalMs);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasActiveJobs, pollIntervalMs, refresh]);

  const activeJobsByBookId = useMemo(() => {
    const map = new Map<string, LorebookIndexJobStatus>();
    for (const job of activeJobs) {
      const prev = map.get(job.lorebookId);
      if (!prev || phasePriority(job.phase) > phasePriority(prev.phase)) {
        map.set(job.lorebookId, job);
      }
    }
    return map;
  }, [activeJobs]);

  const enrichingBookIds = useMemo<ReadonlySet<string>>(
    () =>
      new Set(
        activeJobs
          .filter((job) => job.kind === "enrich")
          .map((job) => job.lorebookId),
      ),
    [activeJobs],
  );

  const visibleJobsByBookId = useMemo<
    ReadonlyMap<string, LorebookIndexJobStatus>
  >(() => {
    void clockTick;
    if (activeJobsByBookId.size === 0) {
      return new Map();
    }
    if (revealDelayMs <= 0) {
      return activeJobsByBookId;
    }
    const nowCalibrated = Date.now() + serverOffsetRef.current;
    const visible = new Map<string, LorebookIndexJobStatus>();
    for (const [bookId, job] of activeJobsByBookId.entries()) {
      if (Math.max(0, nowCalibrated - job.startedAtMs) >= revealDelayMs) {
        visible.set(bookId, job);
      }
    }
    return visible;
  }, [activeJobsByBookId, clockTick, revealDelayMs]);

  useEffect(() => {
    if (revealDelayMs <= 0 || activeJobsByBookId.size === 0) {
      return;
    }
    const nowCalibrated = Date.now() + serverOffsetRef.current;
    let minRemaining = Number.POSITIVE_INFINITY;
    for (const job of activeJobsByBookId.values()) {
      const elapsed = Math.max(0, nowCalibrated - job.startedAtMs);
      const remaining = revealDelayMs - elapsed;
      if (remaining > 0 && remaining < minRemaining) {
        minRemaining = remaining;
      }
    }
    if (!Number.isFinite(minRemaining)) {
      return;
    }
    const timer = window.setTimeout(() => {
      setClockTick((n) => n + 1);
    }, minRemaining + 12);
    return () => {
      window.clearTimeout(timer);
    };
  }, [activeJobsByBookId, clockTick, revealDelayMs]);

  const sidebarSummary = useMemo(
    () => formatIndexingSidebarSummary(Array.from(visibleJobsByBookId.values())),
    [visibleJobsByBookId],
  );

  const notifyActivity = useCallback(
    (
      lorebookId?: string,
      kind: "import" | "manual-enrich" | "background" = "background",
    ) => {
      if (kind === "manual-enrich" && lorebookId) {
        localManualHandledAtRef.current.set(lorebookId, Date.now());
      }
      initializedRef.current = true;
      void refresh();
    },
    [refresh],
  );

  const clearBook = useCallback((lorebookId: string) => {
    localManualHandledAtRef.current.delete(lorebookId);
    setJobs((prev) => prev.filter((job) => job.lorebookId !== lorebookId));
  }, []);

  return {
    enrichingBookIds,
    visibleJobsByBookId,
    sidebarSummary,
    notifyActivity,
    refresh,
    clearBook,
  } as const;
}
