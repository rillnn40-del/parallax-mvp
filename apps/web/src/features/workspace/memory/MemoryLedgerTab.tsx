import type { MemoryItemDto } from "@parallax/shared";
import { ArrowUpRight, Plus, Search, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { formatCalibratedRelativeTime } from "../../../lib/api.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import {
  CassiniArcs,
  EclipseGlyph,
  OrbitalGauge,
  getMemoryPhaseMeta,
} from "../shared/Motifs.tsx";
import { DelayedSkeleton, OaButton } from "../shared/Primitives.tsx";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import {
  MEMORY_CATEGORY_LABELS,
  type MemoryPhaseFilter,
  PHASE_FILTER_OPTIONS,
  countMemoriesByPhase,
  matchesMemoryPhaseFilter,
} from "./useMemoryStage.ts";

export interface MemoryLedgerTabProps {
  readonly memories: readonly MemoryItemDto[];
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly pendingExtractionCount: number;
  readonly serverOffsetMs: number;
  readonly phaseFilter: MemoryPhaseFilter;
  readonly onPhaseFilterChange: (next: MemoryPhaseFilter) => void;
  readonly initialShowSuperseded?: boolean;
  readonly onShowSupersededChange?: (next: boolean) => void;
  readonly initialQuery: string;
  readonly onQueryChange: (next: string) => void;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onCreateMemory: () => void;
  readonly onEditMemory: (memoryId: string) => void;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly animateEnter?: boolean;
}

export function MemoryLedgerTab({
  memories,
  isInitialLoading,
  isError,
  errorMessage,
  pendingExtractionCount,
  serverOffsetMs,
  phaseFilter,
  onPhaseFilterChange,
  initialShowSuperseded = false,
  onShowSupersededChange,
  initialQuery,
  onQueryChange,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onCreateMemory,
  onEditMemory,
  onJumpToSourceNode,
  animateEnter = true,
}: MemoryLedgerTabProps) {
  const search = useImeDebouncedSearch(initialQuery, 120);
  const [showSuperseded, setShowSuperseded] = useState(initialShowSuperseded);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: "memory:ledger",
    initialScrollTop,
    isReady: !isInitialLoading || memories.length > 0,
    onScrollTopChange,
  });

  useEffect(() => {
    onShowSupersededChange?.(showSuperseded);
  }, [onShowSupersededChange, showSuperseded]);

  // Persist committed search query outside view without touching active IME composition.
  useEffect(() => {
    onQueryChange(search.debouncedValue);
  }, [onQueryChange, search.debouncedValue]);

  // Coarse 30s clock for calibrated relative timestamps.
  useEffect(() => {
    const timer = window.setInterval(() => {
      setNowMs(Date.now());
    }, 30_000);
    return () => {
      window.clearInterval(timer);
    };
  }, []);

  const { activeMemories, supersededMemories } = useMemo(() => {
    const active: MemoryItemDto[] = [];
    const superseded: MemoryItemDto[] = [];
    for (const mem of memories) {
      if (mem.isSuperseded) {
        superseded.push(mem);
      } else {
        active.push(mem);
      }
    }
    return { activeMemories: active, supersededMemories: superseded };
  }, [memories]);

  const counts = useMemo(
    () => countMemoriesByPhase(activeMemories),
    [activeMemories],
  );

  const normalizedQuery = search.debouncedValue.trim().toLowerCase();

  const filtered = useMemo(() => {
    const pool = showSuperseded
      ? [...activeMemories, ...supersededMemories]
      : activeMemories;
    return pool
      .filter((mem) => {
        if (!matchesMemoryPhaseFilter(mem, phaseFilter)) {
          return false;
        }
        if (normalizedQuery.length === 0) {
          return true;
        }
        const meta = getMemoryPhaseMeta(mem);
        const cat = MEMORY_CATEGORY_LABELS[mem.category];
        return (
          mem.content.toLowerCase().includes(normalizedQuery) ||
          meta.label.toLowerCase().includes(normalizedQuery) ||
          meta.holderLabel.toLowerCase().includes(normalizedQuery) ||
          cat.toLowerCase().includes(normalizedQuery)
        );
      })
      .sort((a, b) => b.updatedAtMs - a.updatedAtMs);
  }, [
    activeMemories,
    normalizedQuery,
    phaseFilter,
    showSuperseded,
    supersededMemories,
  ]);

  const hasFilters = phaseFilter !== "all" || normalizedQuery.length > 0;

  return (
    <div
      ref={scrollRef}
      data-testid="memory-ledger-tab"
      onScroll={handleScroll}
      className={`${animateEnter ? "oa-stage-enter " : ""}min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-14 sm:px-8`}
    >
      <div className="oa-optical-col oa-col">
        {/* Search dock + eclipse phase filter pills */}
        <div className="mb-5 space-y-3">
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex min-w-[220px] flex-1 items-center gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <Search
                className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                data-testid="memory-ledger-search"
                value={search.inputValue}
                aria-label="搜索记忆账本"
                placeholder="检索记忆正文、认知状态或分类…"
                onChange={(e) => search.setInputValue(e.target.value)}
                {...search.ime.compositionProps}
                onKeyDown={(e) => {
                  if (search.ime.isConfirmBlocked(e)) {
                    if (e.key === "Escape" || e.key === "Enter") {
                      e.stopPropagation();
                    }
                    return;
                  }
                  if (e.key === "Escape" && search.inputValue.length > 0) {
                    e.preventDefault();
                    e.stopPropagation();
                    search.setImmediate("");
                  }
                }}
                className="min-w-0 flex-1 bg-transparent text-oa-body text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none"
              />
              {search.inputValue.length > 0 ? (
                <button
                  type="button"
                  aria-label="清空搜索"
                  onClick={() => search.setImmediate("")}
                  className="inline-flex size-5 items-center justify-center rounded-full text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
                >
                  <X className="size-3.5" aria-hidden="true" />
                </button>
              ) : null}
            </label>

            {pendingExtractionCount > 0 ? (
              <span
                data-testid="ledger-extraction-status"
                className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-cyan-line)] bg-[var(--oa-cyan-soft)] px-3 py-1 text-oa-meta text-[var(--oa-cyan)]"
              >
                <span
                  aria-hidden="true"
                  className="oa-pulse-dot size-1.5 rounded-full bg-[var(--oa-cyan)]"
                />
                <span className="oa-tnum">
                  后台沉淀中（{String(pendingExtractionCount)}）
                </span>
              </span>
            ) : null}
          </div>

          <div
            role="group"
            aria-label="按视界蚀相筛选"
            className="flex flex-wrap items-center gap-1.5"
          >
            {PHASE_FILTER_OPTIONS.map((opt) => {
              const selected = phaseFilter === opt.value;
              const count = counts[opt.value];
              return (
                <button
                  key={opt.value}
                  type="button"
                  data-testid={`ledger-filter-${opt.value}`}
                  aria-pressed={selected}
                  onClick={() => onPhaseFilterChange(opt.value)}
                  className={`inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-oa-meta transition-[background-color,border-color,color] duration-[140ms] ${
                    selected
                      ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                      : "border-[var(--oa-line)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
                  }`}
                >
                  {opt.glyph ? (
                    <EclipseGlyph phase={opt.glyph} className="size-3.5" />
                  ) : null}
                  <span>{opt.label}</span>
                  <span className="oa-tnum text-oa-micro opacity-75">
                    {String(count)}
                  </span>
                </button>
              );
            })}

            {supersededMemories.length > 0 ? (
              <button
                type="button"
                aria-pressed={showSuperseded}
                onClick={() => setShowSuperseded((prev) => !prev)}
                className={`ml-auto inline-flex h-7 items-center gap-1 rounded-full px-2.5 text-oa-micro transition-colors duration-[140ms] ${
                  showSuperseded
                    ? "bg-[var(--oa-fill)] text-[var(--oa-ink-1)]"
                    : "text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-2)]"
                }`}
              >
                <span className="oa-tnum">
                  {showSuperseded
                    ? `隐藏旧记录 (${String(supersededMemories.length)})`
                    : `含已替代 (${String(supersededMemories.length)})`}
                </span>
              </button>
            ) : null}
          </div>
        </div>

        {/* Four-state rendering */}
        {isInitialLoading && memories.length === 0 ? (
          <div className="space-y-4 py-4" aria-label="正在加载记忆账本">
            <DelayedSkeleton className="h-14 w-full" />
            <DelayedSkeleton className="h-14 w-full" />
            <DelayedSkeleton className="h-14 w-5/6" />
          </div>
        ) : isError && memories.length === 0 ? (
          <div className="py-16 text-center">
            <p className="text-oa-ctl text-[var(--oa-ink-1)]">
              加载记忆账本失败
            </p>
            {errorMessage ? (
              <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                {errorMessage}
              </p>
            ) : null}
            <div className="mt-4">
              <OaButton variant="secondary" size="sm" onClick={onRetry}>
                重试
              </OaButton>
            </div>
          </div>
        ) : activeMemories.length === 0 && !showSuperseded ? (
          <div
            data-testid="memory-ledger-empty"
            className="relative flex flex-col items-center justify-center py-20 text-center"
          >
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <CassiniArcs />
            </div>
            <div className="relative z-[var(--oa-z-base)] max-w-sm">
              <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                当前时间线尚无沉淀记忆
              </p>
              <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                推进对话或星标关键回复后，系统会自动整理人物关系与认知事实；你也可以手动录入。
              </p>
              <div className="mt-6">
                <OaButton variant="primary" onClick={onCreateMemory}>
                  <Plus className="size-3.5" aria-hidden="true" />
                  <span>新增记忆</span>
                </OaButton>
              </div>
            </div>
          </div>
        ) : filtered.length === 0 ? (
          <div className="py-16 text-center">
            <p className="text-oa-ctl text-[var(--oa-ink-2)]">
              没有符合当前筛选条件的记忆
            </p>
            {hasFilters ? (
              <div className="mt-4">
                <OaButton
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    onPhaseFilterChange("all");
                    search.setImmediate("");
                  }}
                >
                  清空筛选
                </OaButton>
              </div>
            ) : null}
          </div>
        ) : (
          <ul aria-label="记忆列表" className="divide-y divide-[var(--oa-rule)]">
            {filtered.map((mem) => {
              const meta = getMemoryPhaseMeta(mem);
              const relTime = formatCalibratedRelativeTime(
                mem.updatedAtMs,
                nowMs,
                serverOffsetMs,
              );
              return (
                <li
                  key={mem.id}
                  data-testid={`memory-row-${mem.id}`}
                  className={`group -mx-3.5 flex items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)] ${
                    mem.isSuperseded ? "opacity-55" : ""
                  }`}
                >
                  <button
                    type="button"
                    data-testid={`memory-row-edit-${mem.id}`}
                    onClick={() => onEditMemory(mem.id)}
                    className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                  >
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-oa-meta">
                      <span
                        className={`inline-flex items-center gap-1 font-medium ${
                          meta.isGoldAccent
                            ? "text-[var(--oa-gold)]"
                            : "text-[var(--oa-ink-2)]"
                        }`}
                      >
                        <EclipseGlyph phase={meta.phase} />
                        <span>{meta.label}</span>
                      </span>
                      <span className="text-[var(--oa-ink-3)]">
                        · {meta.holderLabel}
                      </span>
                      <span className="text-[var(--oa-ink-3)]">
                        · {MEMORY_CATEGORY_LABELS[mem.category]}
                      </span>
                      {mem.isGlobal ? (
                        <span className="rounded-full bg-[var(--oa-fill)] px-2 py-0.5 text-oa-micro text-[var(--oa-ink-2)]">
                          全局设定
                        </span>
                      ) : null}
                      {mem.isSuperseded ? (
                        <span className="text-oa-micro text-[var(--oa-ink-3)]">
                          · 已替代
                        </span>
                      ) : null}
                      <span className="oa-tnum text-[var(--oa-ink-3)]">
                        · {relTime}
                      </span>
                    </div>
                    <p
                      className={`mt-1.5 line-clamp-2 text-oa-body leading-[1.8] text-[var(--oa-ink-1)] ${
                        mem.isSuperseded ? "line-through" : ""
                      }`}
                    >
                      {mem.content}
                    </p>
                  </button>

                  {/* Right salience micro-ring + jump-to-source button (sibling, never nested) */}
                  <div className="flex shrink-0 items-center gap-2.5">
                    <div
                      title={`显著度 ${mem.salience.toFixed(2)}`}
                      className="hidden items-center gap-1.5 sm:inline-flex"
                    >
                      <OrbitalGauge
                        value={mem.salience}
                        variant="micro"
                        tone={meta.isGoldAccent ? "gold" : "muted"}
                      />
                      <span className="oa-tnum w-8 text-right font-mono text-oa-micro text-[var(--oa-ink-3)]">
                        {mem.salience.toFixed(2)}
                      </span>
                    </div>

                    {mem.sourceNodeId ? (
                      <ActionTooltip
                        tooltip="跳至来源对话并高亮"
                        aria-label={`跳至来源对话：${mem.content.slice(0, 16)}`}
                        data-testid={`memory-jump-${mem.id}`}
                        onClick={() => {
                          if (mem.sourceNodeId) {
                            onJumpToSourceNode(mem.sourceNodeId);
                          }
                        }}
                        className="oa-touch-target inline-flex h-8 items-center gap-1 rounded-full border border-[var(--oa-line-soft)] px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,border-color,color] duration-[140ms] hover:border-[var(--oa-gold-line)] hover:bg-[var(--oa-gold-soft)] hover:text-[var(--oa-gold)]"
                      >
                        <span className="hidden md:inline">跳至来源对话</span>
                        <ArrowUpRight
                          className="size-3.5 shrink-0"
                          aria-hidden="true"
                        />
                      </ActionTooltip>
                    ) : null}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
