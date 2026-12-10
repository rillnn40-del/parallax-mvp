export interface DrainResult {
  readonly drained: boolean;
  readonly remaining: number;
}

/**
 * Tracks detached background tasks (memory extraction, episode summaries, stream cleanup)
 * so graceful shutdown can drain in-flight SQLite writes before wal_checkpoint(TRUNCATE).
 */
export class TaskTracker {
  private readonly active = new Set<Promise<unknown>>();

  track<T>(label: string, task: Promise<T>): Promise<T> {
    let tracked!: Promise<void>;
    tracked = task
      .then(() => undefined)
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        process.stderr.write(`[task-tracker] task "${label}" failed: ${msg}\n`);
      })
      .finally(() => {
        this.active.delete(tracked);
      });
    this.active.add(tracked);
    return task;
  }

  inFlightCount(): number {
    return this.active.size;
  }

  async drain(timeoutMs: number): Promise<DrainResult> {
    const deadlineMs = Date.now() + Math.max(1, timeoutMs);

    while (this.active.size > 0) {
      const remainingMs = deadlineMs - Date.now();
      if (remainingMs <= 0) {
        break;
      }

      const snapshot = Array.from(this.active);
      const waitBatch = Promise.allSettled(snapshot).then(() => true);
      let timer: ReturnType<typeof setTimeout> | undefined;
      const timeout = new Promise<boolean>((resolve) => {
        timer = setTimeout(() => resolve(false), remainingMs);
      });

      const finished = await Promise.race([waitBatch, timeout]);
      if (timer !== undefined) {
        clearTimeout(timer);
      }

      if (!finished) {
        break;
      }
    }

    return {
      drained: this.active.size === 0,
      remaining: this.active.size,
    };
  }
}
