import type { LorebookIndexJobStatus } from "@parallax/shared";

export interface LorebookIndexProgressBarProps {
  readonly job: LorebookIndexJobStatus;
  readonly variant: "banner" | "row";
  readonly testId?: string;
}

export function formatLorebookIndexJobText(job: LorebookIndexJobStatus): {
  readonly label: string;
  readonly counter: string | null;
  readonly ratio: number | null;
} {
  const ratio =
    job.phase === "queued" || job.total <= 0
      ? null
      : Math.max(0, Math.min(1, job.done / job.total));
  const counter =
    job.phase === "queued" || job.total <= 0
      ? null
      : `${String(job.done)} / ${String(job.total)}`;

  if (job.phase === "queued") {
    return { label: "排队等待更新索引…", counter: null, ratio: null };
  }
  if (job.phase === "enriching") {
    if (job.total <= 0) {
      return { label: "正在准备目录摘要…", counter: null, ratio: null };
    }
    const suffix = job.currentTitle ? ` · ${job.currentTitle}` : "";
    return {
      label: `正在更新目录摘要${suffix}`,
      counter,
      ratio,
    };
  }
  if (job.kind === "enrich") {
    return {
      label: job.total > 0 ? "正在写入语义向量" : "正在准备语义向量…",
      counter,
      ratio,
    };
  }
  return {
    label: job.total > 0 ? "正在生成向量索引" : "正在准备向量索引…",
    counter,
    ratio,
  };
}

export function formatIndexingSidebarSummary(
  jobs: readonly LorebookIndexJobStatus[],
): string | null {
  if (jobs.length === 0) {
    return null;
  }
  if (jobs.length === 1) {
    const job = jobs[0]!;
    if (job.phase === "queued") {
      return `世界书索引排队中：${job.bookName}`;
    }
    if (job.total > 0) {
      return `世界书索引更新中：${job.bookName}（${String(job.done)} / ${String(job.total)}）`;
    }
    return `世界书索引更新中：${job.bookName}`;
  }
  return `${String(jobs.length)} 本世界书正在更新索引`;
}

/**
 * Quiet inline indexing progress hairline using `transform: scaleX()` for zero
 * layout reflow, anchored inside either the lorebook detail stage or a list row.
 */
export function LorebookIndexProgressBar({
  job,
  variant,
  testId,
}: LorebookIndexProgressBarProps) {
  const { label, counter, ratio } = formatLorebookIndexJobText(job);
  const progressValue = ratio === null ? undefined : Math.round(ratio * 100);
  const scale = ratio === null ? 0.28 : Math.max(0.04, ratio);

  return (
    <div
      data-testid={testId}
      role="status"
      aria-live="polite"
      className={variant === "banner" ? "mb-4 space-y-1.5" : "mt-2 space-y-1"}
    >
      <div className="flex items-center justify-between gap-3 text-oa-micro text-[var(--oa-ink-3)]">
        <span className="inline-flex min-w-0 items-center gap-1.5">
          <span
            aria-hidden="true"
            className="oa-pulse-dot size-[5px] shrink-0 rounded-full bg-[var(--oa-cyan)]"
          />
          <span className="truncate">{label}</span>
        </span>
        {counter ? (
          <span className="oa-tnum shrink-0 font-mono text-[var(--oa-ink-2)]">
            {counter}
          </span>
        ) : null}
      </div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progressValue}
        className="h-[2px] w-full overflow-hidden rounded-full bg-[var(--oa-fill)]"
      >
        <div
          className={`h-full w-full origin-left rounded-full bg-[var(--oa-cyan)] transition-transform duration-[180ms] ease-[var(--motion-ease-default)] motion-reduce:transition-none ${
            ratio === null ? "opacity-55" : "opacity-85"
          }`}
          style={{ transform: `scaleX(${String(scale)})` }}
        />
      </div>
    </div>
  );
}
