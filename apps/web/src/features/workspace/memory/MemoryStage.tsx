import type { MemoryItemDto } from "@parallax/shared";
import { Plus, RefreshCw } from "lucide-react";
import {
  Component,
  type ErrorInfo,
  type ReactNode,
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useState,
} from "react";
import type { MemorySubTab } from "../navigation.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { EclipseGlyph } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  SegmentedControl,
  StageHeader,
} from "../shared/Primitives.tsx";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";
import { MemoryLedgerTab } from "./MemoryLedgerTab.tsx";
import {
  type MemoryPhaseFilter,
  PHASE_FILTER_OPTIONS,
  filterMemoryGraphPayload,
  useMemoryStage,
} from "./useMemoryStage.ts";

const LazyMemoryCosmos = lazy(
  () => import("../../memory-3d/MemoryCosmosLazy.tsx"),
);

interface CosmosLoadErrorBoundaryProps {
  readonly onRetry: () => void;
  readonly children: ReactNode;
}

interface CosmosLoadErrorBoundaryState {
  readonly hasError: boolean;
}

/** Catches dynamic chunk load or runtime crashes so star-map failures never blank `/app`. */
class CosmosLoadErrorBoundary extends Component<
  CosmosLoadErrorBoundaryProps,
  CosmosLoadErrorBoundaryState
> {
  override state: CosmosLoadErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): CosmosLoadErrorBoundaryState {
    return { hasError: true };
  }

  override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Handled gracefully by the pane-local retry fallback.
  }

  override render() {
    if (this.state.hasError) {
      return (
        <div
          data-testid="cosmos-load-error"
          className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center"
        >
          <p className="text-oa-ctl text-[var(--oa-ink-1)]">
            三维记忆星图模块加载失败
          </p>
          <p className="max-w-sm text-oa-meta text-[var(--oa-ink-3)]">
            可能是开发服务刚完成重启或模块缓存更新，重试加载或先切至「账本」浏览。
          </p>
          <OaButton
            variant="secondary"
            size="sm"
            data-testid="cosmos-load-retry-btn"
            onClick={() => {
              this.setState({ hasError: false });
              this.props.onRetry();
            }}
          >
            重试加载
          </OaButton>
        </div>
      );
    }
    return this.props.children;
  }
}

const SUB_TAB_OPTIONS = [
  { value: "cosmos" as const, label: "星图", testId: "memory-tab-cosmos" },
  { value: "ledger" as const, label: "账本", testId: "memory-tab-ledger" },
] as const;

export interface MemoryStageProps {
  readonly sessionId: string | null;
  readonly activeTab: MemorySubTab;
  readonly onTabChange: (tab: MemorySubTab) => void;
  readonly memories: readonly MemoryItemDto[];
  readonly isMemoriesInitialLoading: boolean;
  readonly isMemoriesError: boolean;
  readonly memoriesErrorMessage?: string;
  readonly pendingExtractionCount: number;
  readonly serverOffsetMs: number;
  readonly initialPhaseFilter?: MemoryPhaseFilter;
  readonly onPhaseFilterChange?: (next: MemoryPhaseFilter) => void;
  readonly initialShowSuperseded?: boolean;
  readonly onShowSupersededChange?: (next: boolean) => void;
  readonly initialLedgerQuery: string;
  readonly onLedgerQueryChange: (q: string) => void;
  readonly initialLedgerScrollTop: number;
  readonly onLedgerScrollTopChange: (scrollTop: number) => void;
  readonly onRetryMemories: () => void;
  readonly onCreateMemory: () => void;
  readonly onEditMemory: (memoryId: string) => void;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly onBackToChat: () => void;
}

export function MemoryStage({
  sessionId,
  activeTab,
  onTabChange,
  memories,
  isMemoriesInitialLoading,
  isMemoriesError,
  memoriesErrorMessage,
  pendingExtractionCount,
  serverOffsetMs,
  initialPhaseFilter = "all",
  onPhaseFilterChange,
  initialShowSuperseded = false,
  onShowSupersededChange,
  initialLedgerQuery,
  onLedgerQueryChange,
  initialLedgerScrollTop,
  onLedgerScrollTopChange,
  onRetryMemories,
  onCreateMemory,
  onEditMemory,
  onJumpToSourceNode,
  onBackToChat,
}: MemoryStageProps) {
  const [phaseFilter, setPhaseFilter] =
    useState<MemoryPhaseFilter>(initialPhaseFilter);
  const [selectedMemoryId, setSelectedMemoryId] = useState<string | null>(null);
  const [cosmosRetryKey, setCosmosRetryKey] = useState(0);
  const hasTabSwitched = useHasTabSwitched(activeTab);

  useEffect(() => {
    onPhaseFilterChange?.(phaseFilter);
  }, [onPhaseFilterChange, phaseFilter]);

  const stage = useMemoryStage({
    sessionId,
    loadGraph: activeTab === "cosmos",
  });

  const supersededMemoryIds = useMemo(() => {
    const ids = new Set<string>();
    for (const mem of memories) {
      if (mem.isSuperseded) {
        ids.add(mem.id);
      }
    }
    return ids;
  }, [memories]);

  const activeCount = useMemo(
    () => memories.length - supersededMemoryIds.size,
    [memories.length, supersededMemoryIds.size],
  );

  const filteredPayload = useMemo(
    () =>
      filterMemoryGraphPayload(stage.graphPayload, memories, phaseFilter),
    [memories, phaseFilter, stage.graphPayload],
  );

  const hasRawGraphNodes = (stage.graphPayload?.nodes.length ?? 0) > 0;
  const effectiveSelectedId = useMemo(() => {
    if (!selectedMemoryId || !filteredPayload) {
      return null;
    }
    return filteredPayload.nodes.some((n) => n.id === selectedMemoryId)
      ? selectedMemoryId
      : null;
  }, [filteredPayload, selectedMemoryId]);

  if (!sessionId) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
        <p className="text-oa-body text-[var(--oa-ink-1)]">
          请先选择或新建一个对话以查看记忆与星图
        </p>
        <OaButton variant="secondary" size="sm" onClick={onBackToChat}>
          回到对话
        </OaButton>
      </div>
    );
  }

  return (
    <div
      data-testid="memory-stage"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      {/* Three-slot fixed grid header — consistent column width + visibility: hidden right slot for 0px shift */}
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-oa-title leading-[1.3] font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
              记忆与星图
            </h1>
            <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
              {String(activeCount)}
            </span>
          </div>
        }
        center={
          <SegmentedControl
            value={activeTab}
            options={SUB_TAB_OPTIONS}
            onChange={onTabChange}
            ariaLabel="记忆子视图切换"
            compact
          />
        }
        hideRight={activeTab !== "ledger"}
        right={
          <div
            data-testid="memory-header-actions"
            className="flex shrink-0 items-center gap-2"
          >
            <ActionTooltip
              tooltip="重新计算所有记忆的语义索引"
              disabled={stage.isReindexing || activeCount === 0}
              disabledReason={
                stage.isReindexing ? "正在重建索引…" : "当前暂无可重建的记忆"
              }
              data-testid="memory-reindex-btn"
              onClick={() => {
                void stage.reindexMemories();
              }}
              className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-line)] px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,border-color,color] duration-[140ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              <RefreshCw
                aria-hidden="true"
                className={`size-3.5 ${stage.isReindexing ? "animate-spin" : ""}`}
              />
              <span className="hidden sm:inline">
                {stage.isReindexing ? "重建中…" : "重建索引"}
              </span>
            </ActionTooltip>

            <OaButton
              variant="primary"
              size="sm"
              data-testid="memory-create-btn"
              onClick={onCreateMemory}
            >
              <Plus className="size-3.5" aria-hidden="true" />
              <span>新增记忆</span>
            </OaButton>
          </div>
        }
      />

      {/* Sub-view 1: Immersive full-height 3D star map (zero vertical page scroll / zero scroll hijacking) */}
      {activeTab === "cosmos" ? (
        <div
          key="memory-cosmos-pane"
          data-testid="memory-cosmos-pane"
          className={`${hasTabSwitched ? "oa-stage-enter " : ""}flex min-h-0 flex-1 flex-col overflow-hidden`}
        >
          {/* Compact non-overlapping eclipse phase filter bar */}
          <div className="shrink-0 px-5 pb-2.5 sm:px-8">
            <div className="oa-optical-col oa-col flex flex-wrap items-center gap-1.5">
              {PHASE_FILTER_OPTIONS.map((opt) => {
                const selected = phaseFilter === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`cosmos-filter-${opt.value}`}
                    aria-pressed={selected}
                    onClick={() => setPhaseFilter(opt.value)}
                    className={`inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-oa-meta transition-[background-color,border-color,color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                        : "border-[var(--oa-line-soft)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)]"
                    }`}
                  >
                    {opt.glyph ? (
                      <EclipseGlyph phase={opt.glyph} className="size-3.5" />
                    ) : null}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
              {hasRawGraphNodes ? (
                <span className="oa-tnum ml-auto font-mono text-oa-micro text-[var(--oa-ink-3)]">
                  {phaseFilter !== "all"
                    ? `显示 ${String(filteredPayload?.nodes.length ?? 0)} / ${String(stage.graphPayload?.nodes.length ?? 0)}`
                    : `${String(activeCount)} 活跃 · ${String(stage.graphPayload?.edges.length ?? 0)} 关联`}
                </span>
              ) : null}
            </div>
          </div>

          <div className="relative min-h-0 flex-1 overflow-hidden">
            {stage.graphQuery.isError && !stage.graphPayload ? (
              <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
                <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                  加载三维记忆星图失败
                </p>
                <OaButton
                  variant="secondary"
                  size="sm"
                  onClick={() => void stage.graphQuery.refetch()}
                >
                  重试
                </OaButton>
              </div>
            ) : stage.graphQuery.isPending && !stage.graphPayload ? (
              <div
                className="flex h-full items-center justify-center p-8"
                aria-label="正在加载星图数据"
              >
                <DelayedSkeleton className="h-48 w-full max-w-md rounded-[var(--oa-r-panel)]" />
              </div>
            ) : hasRawGraphNodes &&
              phaseFilter !== "all" &&
              (filteredPayload?.nodes.length ?? 0) === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
                <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                  当前蚀相筛选下暂无匹配的星图节点
                </p>
                <OaButton
                  variant="secondary"
                  size="sm"
                  onClick={() => setPhaseFilter("all")}
                >
                  显示全部节点
                </OaButton>
              </div>
            ) : (
              <CosmosLoadErrorBoundary
                onRetry={() => {
                  setCosmosRetryKey((k) => k + 1);
                  void stage.graphQuery.refetch();
                }}
              >
                <Suspense
                  fallback={
                    <div
                      className="flex h-full items-center justify-center p-8"
                      aria-label="正在准备三维星图"
                    >
                      <DelayedSkeleton className="h-48 w-full max-w-md rounded-[var(--oa-r-panel)]" />
                    </div>
                  }
                >
                  <LazyMemoryCosmos
                    key={cosmosRetryKey}
                    fillHeight
                    payload={filteredPayload}
                    supersededMemoryIds={supersededMemoryIds}
                    selectedMemoryId={effectiveSelectedId}
                    onSelectMemory={setSelectedMemoryId}
                    onJumpToSourceNode={onJumpToSourceNode}
                    onEditMemory={onEditMemory}
                  />
                </Suspense>
              </CosmosLoadErrorBoundary>
            )}
          </div>
        </div>
      ) : (
        <MemoryLedgerTab
          key="memory-ledger-pane"
          animateEnter={hasTabSwitched}
          memories={memories}
          isInitialLoading={isMemoriesInitialLoading}
          isError={isMemoriesError}
          errorMessage={memoriesErrorMessage}
          pendingExtractionCount={pendingExtractionCount}
          serverOffsetMs={serverOffsetMs}
          phaseFilter={phaseFilter}
          onPhaseFilterChange={setPhaseFilter}
          initialShowSuperseded={initialShowSuperseded}
          onShowSupersededChange={onShowSupersededChange}
          initialQuery={initialLedgerQuery}
          onQueryChange={onLedgerQueryChange}
          initialScrollTop={initialLedgerScrollTop}
          onScrollTopChange={onLedgerScrollTopChange}
          onRetry={onRetryMemories}
          onCreateMemory={onCreateMemory}
          onEditMemory={onEditMemory}
          onJumpToSourceNode={onJumpToSourceNode}
        />
      )}
    </div>
  );
}
