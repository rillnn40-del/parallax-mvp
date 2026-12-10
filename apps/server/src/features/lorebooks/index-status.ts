import type {
  LorebookIndexJobKind,
  LorebookIndexJobPhase,
  LorebookIndexJobStatus,
  LorebookIndexJobTrigger,
} from "@parallax/shared";

const RECENT_TERMINAL_TTL_MS = 60_000;
const MAX_TERMINAL_JOBS = 32;
const MAX_TITLE_CHARS = 80;

export interface BeginLorebookIndexJobInput {
  readonly lorebookId: string;
  readonly bookName: string;
  readonly kind: LorebookIndexJobKind;
  readonly trigger: LorebookIndexJobTrigger;
  readonly phase: "queued" | "enriching" | "embedding";
  readonly nowMs?: number;
}

export interface UpdateLorebookIndexJobPatch {
  readonly bookName?: string;
  readonly phase?: "queued" | "enriching" | "embedding";
  readonly done?: number;
  readonly total?: number;
  readonly currentTitle?: string | null;
  readonly enriched?: number;
  readonly embedded?: number;
  readonly reused?: number;
  readonly failed?: number;
  readonly hasEmbeddingModel?: boolean;
  readonly nowMs?: number;
}

export interface CompleteLorebookIndexJobInput {
  readonly total: number;
  readonly enriched?: number;
  readonly embedded?: number;
  readonly reused?: number;
  readonly failed?: number;
  readonly hasEmbeddingModel: boolean;
  readonly nowMs?: number;
}

export interface LorebookIndexTracker {
  readonly begin: (input: BeginLorebookIndexJobInput) => number;
  readonly update: (jobId: number, patch: UpdateLorebookIndexJobPatch) => void;
  readonly complete: (
    jobId: number,
    summary: CompleteLorebookIndexJobInput,
  ) => void;
  readonly fail: (jobId: number, errorCode: string, nowMs?: number) => void;
  readonly discard: (jobId: number) => void;
  readonly clearLorebook: (lorebookId: string) => void;
  readonly snapshot: (nowMs?: number) => LorebookIndexJobStatus[];
}

function clampCount(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return Math.floor(value);
}

function sanitizeTitle(raw: string | null | undefined): string | null {
  if (typeof raw !== "string") {
    return null;
  }
  const singleLine = raw.replace(/\s+/g, " ").trim();
  if (singleLine.length === 0) {
    return null;
  }
  return singleLine.length > MAX_TITLE_CHARS
    ? `${singleLine.slice(0, MAX_TITLE_CHARS)}…`
    : singleLine;
}

function sanitizeErrorCode(raw: string): string {
  const cleaned = raw.replace(/[^A-Za-z0-9_.-]/g, "").slice(0, 64);
  return cleaned.length > 0 ? cleaned : "INDEX_FAILED";
}

function isActivePhase(phase: LorebookIndexJobPhase): boolean {
  return phase === "queued" || phase === "enriching" || phase === "embedding";
}

export function upgradeLorebookIndexTrigger(
  current: LorebookIndexJobTrigger | undefined,
  incoming: LorebookIndexJobTrigger,
): LorebookIndexJobTrigger {
  if (current === "manual" || incoming === "manual") {
    return "manual";
  }
  if (current === "import" || incoming === "import") {
    return "import";
  }
  return "background";
}

/**
 * Bounded in-memory tracker exposing active and recently settled lorebook index
 * jobs with sanitized metadata (never retaining upstream URLs or credentials).
 */
export function createLorebookIndexTracker(): LorebookIndexTracker {
  let nextJobId = 1;
  const jobs = new Map<number, LorebookIndexJobStatus>();

  const prune = (now: number): void => {
    const terminal: LorebookIndexJobStatus[] = [];
    for (const [id, job] of jobs.entries()) {
      if (isActivePhase(job.phase)) {
        continue;
      }
      const finishedAt = job.finishedAtMs ?? job.updatedAtMs;
      if (now - finishedAt > RECENT_TERMINAL_TTL_MS) {
        jobs.delete(id);
      } else {
        terminal.push(job);
      }
    }
    if (terminal.length > MAX_TERMINAL_JOBS) {
      terminal.sort(
        (a, b) =>
          (b.finishedAtMs ?? b.updatedAtMs) - (a.finishedAtMs ?? a.updatedAtMs),
      );
      for (const stale of terminal.slice(MAX_TERMINAL_JOBS)) {
        jobs.delete(stale.jobId);
      }
    }
  };

  return {
    begin(input) {
      const now = input.nowMs ?? Date.now();
      prune(now);
      const jobId = nextJobId;
      nextJobId += 1;
      jobs.set(jobId, {
        jobId,
        lorebookId: input.lorebookId,
        bookName: sanitizeTitle(input.bookName) ?? "未命名世界书",
        kind: input.kind,
        trigger: input.trigger,
        phase: input.phase,
        done: 0,
        total: 0,
        currentTitle: null,
        enriched: 0,
        embedded: 0,
        reused: 0,
        failed: 0,
        hasEmbeddingModel: true,
        errorCode: null,
        startedAtMs: now,
        updatedAtMs: now,
        finishedAtMs: null,
      });
      return jobId;
    },

    update(jobId, patch) {
      const existing = jobs.get(jobId);
      if (!existing || !isActivePhase(existing.phase)) {
        return;
      }
      const now = patch.nowMs ?? Date.now();
      const nextTotal =
        patch.total !== undefined ? clampCount(patch.total) : existing.total;
      const rawDone =
        patch.done !== undefined ? clampCount(patch.done) : existing.done;
      const nextDone = nextTotal > 0 ? Math.min(rawDone, nextTotal) : rawDone;
      jobs.set(jobId, {
        ...existing,
        bookName:
          patch.bookName !== undefined
            ? (sanitizeTitle(patch.bookName) ?? existing.bookName)
            : existing.bookName,
        phase: patch.phase ?? existing.phase,
        done: nextDone,
        total: nextTotal,
        currentTitle:
          patch.currentTitle !== undefined
            ? sanitizeTitle(patch.currentTitle)
            : existing.currentTitle,
        enriched:
          patch.enriched !== undefined
            ? clampCount(patch.enriched)
            : existing.enriched,
        embedded:
          patch.embedded !== undefined
            ? clampCount(patch.embedded)
            : existing.embedded,
        reused:
          patch.reused !== undefined
            ? clampCount(patch.reused)
            : existing.reused,
        failed:
          patch.failed !== undefined
            ? clampCount(patch.failed)
            : existing.failed,
        hasEmbeddingModel:
          patch.hasEmbeddingModel ?? existing.hasEmbeddingModel,
        updatedAtMs: now,
      });
    },

    complete(jobId, summary) {
      const existing = jobs.get(jobId);
      if (!existing) {
        return;
      }
      const now = summary.nowMs ?? Date.now();
      const total = clampCount(summary.total);
      jobs.set(jobId, {
        ...existing,
        phase: "completed",
        done: total,
        total,
        currentTitle: null,
        enriched: clampCount(summary.enriched ?? existing.enriched),
        embedded: clampCount(summary.embedded ?? existing.embedded),
        reused: clampCount(summary.reused ?? existing.reused),
        failed: clampCount(summary.failed ?? existing.failed),
        hasEmbeddingModel: summary.hasEmbeddingModel,
        errorCode: null,
        updatedAtMs: now,
        finishedAtMs: now,
      });
      prune(now);
    },

    fail(jobId, errorCode, nowMs) {
      const existing = jobs.get(jobId);
      if (!existing) {
        return;
      }
      const now = nowMs ?? Date.now();
      jobs.set(jobId, {
        ...existing,
        phase: "failed",
        currentTitle: null,
        errorCode: sanitizeErrorCode(errorCode),
        updatedAtMs: now,
        finishedAtMs: now,
      });
      prune(now);
    },

    discard(jobId) {
      jobs.delete(jobId);
    },

    clearLorebook(lorebookId) {
      for (const [id, job] of jobs.entries()) {
        if (job.lorebookId === lorebookId) {
          jobs.delete(id);
        }
      }
    },

    snapshot(nowMs) {
      const now = nowMs ?? Date.now();
      prune(now);
      return Array.from(jobs.values()).sort((a, b) => {
        const aActive = isActivePhase(a.phase) ? 0 : 1;
        const bActive = isActivePhase(b.phase) ? 0 : 1;
        if (aActive !== bActive) {
          return aActive - bActive;
        }
        return aActive === 0
          ? a.startedAtMs - b.startedAtMs
          : (b.finishedAtMs ?? b.updatedAtMs) - (a.finishedAtMs ?? a.updatedAtMs);
      });
    },
  };
}
