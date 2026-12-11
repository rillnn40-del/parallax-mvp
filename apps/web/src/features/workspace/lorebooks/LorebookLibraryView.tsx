import type {
  CharacterDto,
  LorebookDto,
  LorebookIndexJobStatus,
} from "@parallax/shared";
import {
  AlertCircle,
  Download,
  Plus,
  Upload,
  X,
} from "lucide-react";
import {
  type DragEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import {
  type ActiveFilterChip,
  ActiveFilterStrip,
  FilterPopover,
  FilterPopoverGroup,
} from "../shared/FilterPopover.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  OaSwitch,
  StageHeader,
} from "../shared/Primitives.tsx";
import {
  ScopedSearchInput,
  type SearchScope,
  formatScopedEmptySearchText,
} from "../shared/ScopedSearchInput.tsx";
import { formatTokenCount } from "../shared/format.ts";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import { LorebookIndexProgressBar } from "./LorebookIndexProgressBar.tsx";
import {
  LORE_ENABLED_FILTER_OPTIONS,
  LORE_SOURCE_LABELS,
  type LoreEnabledFilter,
  type LorebookMutationResult,
  type LorebookScopeFilter,
  matchesEnabledFilter,
  searchLorebookMatches,
} from "./useLorebooks.ts";

export interface LorebookLibraryViewProps {
  readonly lorebooks: readonly LorebookDto[];
  readonly characters: readonly CharacterDto[];
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly isImporting: boolean;
  readonly initialQuery: string;
  readonly onQueryChange: (query: string) => void;
  readonly initialSearchScope?: SearchScope;
  readonly onSearchScopeChange?: (scope: SearchScope) => void;
  readonly initialScopeFilter?: LorebookScopeFilter;
  readonly onScopeFilterChange?: (filter: LorebookScopeFilter) => void;
  readonly initialEnabledFilter?: LoreEnabledFilter;
  readonly onEnabledFilterChange?: (filter: LoreEnabledFilter) => void;
  readonly indexingJobsByBookId?: ReadonlyMap<string, LorebookIndexJobStatus>;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onOpenLorebook: (
    lorebookId: string,
    searchQuery?: string,
    searchScope?: SearchScope,
  ) => void;
  readonly onCreateLorebook: () => void;
  readonly onToggleEnabled: (
    book: LorebookDto,
    nextEnabled: boolean,
  ) => Promise<boolean>;
  readonly onImportFile: (file: File) => Promise<LorebookMutationResult>;
  readonly onExportLorebook: (id: string, name: string) => Promise<boolean>;
}

const LOREBOOK_SEARCH_PLACEHOLDERS: Readonly<Record<SearchScope, string>> = {
  all: "跨书搜索书名、绑定角色、词条标题、关键词或正文…",
  title: "仅搜索书名、绑定角色或词条标题…",
  content: "仅搜索简介、词条关键词或正文…",
};

const SCOPE_OPTIONS: ReadonlyArray<{
  readonly value: LorebookScopeFilter;
  readonly label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "global", label: "全局生效" },
  { value: "character", label: "角色绑定" },
];

export function LorebookLibraryView({
  lorebooks,
  characters,
  isInitialLoading,
  isError,
  errorMessage,
  isImporting,
  initialQuery,
  onQueryChange,
  initialSearchScope = "all",
  onSearchScopeChange,
  initialScopeFilter = "all",
  onScopeFilterChange,
  initialEnabledFilter = "all",
  onEnabledFilterChange,
  indexingJobsByBookId,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onOpenLorebook,
  onCreateLorebook,
  onToggleEnabled,
  onImportFile,
  onExportLorebook,
}: LorebookLibraryViewProps) {
  const [searchScope, setSearchScope] =
    useState<SearchScope>(initialSearchScope);
  const [scopeFilter, setScopeFilter] =
    useState<LorebookScopeFilter>(initialScopeFilter);
  const [enabledFilter, setEnabledFilter] =
    useState<LoreEnabledFilter>(initialEnabledFilter);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);

  const dragDepthRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const search = useImeDebouncedSearch(initialQuery, 140);

  useEffect(() => {
    onQueryChange(search.debouncedValue);
  }, [onQueryChange, search.debouncedValue]);

  useEffect(() => {
    onSearchScopeChange?.(searchScope);
  }, [onSearchScopeChange, searchScope]);

  useEffect(() => {
    onScopeFilterChange?.(scopeFilter);
  }, [onScopeFilterChange, scopeFilter]);

  useEffect(() => {
    onEnabledFilterChange?.(enabledFilter);
  }, [enabledFilter, onEnabledFilterChange]);

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: "lorebooks",
    initialScrollTop,
    isReady: !isInitialLoading || lorebooks.length > 0,
    onScrollTopChange,
  });

  const charNameById = useMemo(() => {
    const map = new Map<string, string>();
    for (const ch of characters) {
      map.set(ch.id, ch.name);
    }
    return map;
  }, [characters]);

  const counts = useMemo(() => {
    let globalCount = 0;
    let charCount = 0;
    for (const lb of lorebooks) {
      if (lb.characterId) {
        charCount += 1;
      } else {
        globalCount += 1;
      }
    }
    return {
      all: lorebooks.length,
      global: globalCount,
      character: charCount,
    };
  }, [lorebooks]);

  const scopedBooks = useMemo(
    () =>
      lorebooks.filter((lb) => {
        if (scopeFilter === "global") {
          return lb.characterId === null;
        }
        if (scopeFilter === "character") {
          return lb.characterId !== null;
        }
        return true;
      }),
    [lorebooks, scopeFilter],
  );

  const enabledCounts = useMemo(() => {
    let enabled = 0;
    let disabled = 0;
    for (const lb of scopedBooks) {
      if (lb.enabled) {
        enabled += 1;
      } else {
        disabled += 1;
      }
    }
    return {
      all: scopedBooks.length,
      enabled,
      disabled,
    };
  }, [scopedBooks]);

  const trimmedQuery = search.debouncedValue.trim();
  const normalizedQuery = trimmedQuery.toLowerCase();

  const matchedBooks = useMemo(() => {
    const out = scopedBooks
      .filter((lb) => matchesEnabledFilter(lb.enabled, enabledFilter))
      .map((lb) =>
        searchLorebookMatches(
          lb,
          lb.characterId ? (charNameById.get(lb.characterId) ?? null) : null,
          normalizedQuery,
          searchScope,
        ),
      )
      .filter((item) => item.bookMatched || item.matchedEntryCount > 0);

    out.sort((a, b) => {
      if (normalizedQuery && a.matchedEntryCount !== b.matchedEntryCount) {
        return b.matchedEntryCount - a.matchedEntryCount;
      }
      return b.lorebook.updatedAtMs - a.lorebook.updatedAtMs;
    });
    return out;
  }, [charNameById, enabledFilter, normalizedQuery, scopedBooks, searchScope]);

  const runFileImport = async (file: File) => {
    setImportError(null);
    const res = await onImportFile(file);
    if (!res.ok) {
      setImportError(res.message);
    }
  };

  const handleDragEnter = (event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes("Files")) {
      return;
    }
    event.preventDefault();
    dragDepthRef.current += 1;
    setIsDraggingFile(true);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes("Files")) {
      return;
    }
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes("Files")) {
      return;
    }
    event.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDraggingFile(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepthRef.current = 0;
    setIsDraggingFile(false);
    const file = event.dataTransfer.files[0];
    if (!file || isImporting) {
      return;
    }
    void runFileImport(file);
  };

  const activeFilterChips = useMemo<ActiveFilterChip[]>(() => {
    const chips: ActiveFilterChip[] = [];
    if (scopeFilter !== "all") {
      const label =
        SCOPE_OPTIONS.find((o) => o.value === scopeFilter)?.label ?? scopeFilter;
      chips.push({
        key: "scope",
        label,
        testId: "lorebook-chip-scope",
        onRemove: () => setScopeFilter("all"),
      });
    }
    if (enabledFilter !== "all") {
      const label =
        LORE_ENABLED_FILTER_OPTIONS.find((o) => o.value === enabledFilter)
          ?.label ?? enabledFilter;
      chips.push({
        key: "enabled",
        label,
        testId: "lorebook-chip-enabled",
        onRemove: () => setEnabledFilter("all"),
      });
    }
    return chips;
  }, [enabledFilter, scopeFilter]);

  const resetAttributeFilters = useCallback(() => {
    setScopeFilter("all");
    setEnabledFilter("all");
  }, []);

  const hasFilters =
    scopeFilter !== "all" ||
    enabledFilter !== "all" ||
    normalizedQuery.length > 0;

  return (
    <div
      data-testid="lorebook-library-view"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="oa-stage-enter relative flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <input
        ref={fileInputRef}
        type="file"
        data-testid="lorebook-import-input"
        accept=".json,application/json"
        className="sr-only"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) {
            void runFileImport(file);
          }
        }}
      />

      {isDraggingFile ? (
        <div
          data-testid="lorebook-drop-overlay"
          aria-live="polite"
          className="pointer-events-none absolute inset-4 z-[var(--oa-z-float)] flex flex-col items-center justify-center gap-2 rounded-[var(--oa-r-panel)] border border-dashed border-[var(--oa-gold-line)] bg-[var(--oa-canvas)]/90 text-center"
        >
          <Upload
            className="size-6 text-[var(--oa-gold)]"
            aria-hidden="true"
          />
          <p className="text-oa-lead font-medium text-[var(--oa-gold)]">
            松开导入世界书 JSON
          </p>
          <p className="text-oa-meta text-[var(--oa-ink-3)]">
            支持对象或数组词条结构，单文件不超过 5 MiB
          </p>
        </div>
      ) : null}

      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-oa-title leading-[1.3] font-semibold tracking-[-0.01em] text-[var(--oa-ink-1)]">
              世界书
            </h1>
            <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
              {String(lorebooks.length)}
            </span>
          </div>
        }
        right={
          <div className="flex shrink-0 items-center gap-2">
            <OaButton
              variant="secondary"
              size="sm"
              disabled={isImporting}
              data-testid="lorebook-import-btn"
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload className="size-3.5" aria-hidden="true" />
              <span>{isImporting ? "导入中…" : "导入 JSON"}</span>
            </OaButton>
            <OaButton
              variant="primary"
              size="sm"
              data-testid="lorebook-create-btn"
              onClick={onCreateLorebook}
            >
              <Plus className="size-3.5" aria-hidden="true" />
              <span>新建世界书</span>
            </OaButton>
          </div>
        }
      />

      <div
        ref={scrollRef}
        data-testid="lorebook-library-scroll"
        onScroll={handleScroll}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col">
          {/* Unified single-row cross-book search & anchored filter popover */}
          <div className="mb-5 space-y-2.5">
            <div className="flex flex-wrap items-stretch gap-2 sm:flex-nowrap">
              <ScopedSearchInput
                value={search.inputValue}
                onValueChange={search.setInputValue}
                onClear={() => search.setImmediate("")}
                scope={searchScope}
                onScopeChange={setSearchScope}
                ime={search.ime}
                ariaLabel="跨书搜索世界书与词条"
                scopeAriaLabel="世界书搜索范围"
                placeholder={LOREBOOK_SEARCH_PLACEHOLDERS[searchScope]}
                inputTestId="lorebook-library-search"
                scopeTestIdPrefix="lorebook-library-search-scope"
              />
              <FilterPopover
                activeCount={activeFilterChips.length}
                onReset={resetAttributeFilters}
                ariaLabel="筛选世界书"
                triggerTestId="lorebook-filter-btn"
                popupTestId="lorebook-filter-popover"
                resetTestId="lorebook-filter-reset"
              >
                <FilterPopoverGroup
                  label="作用范围"
                  value={scopeFilter}
                  defaultValue="all"
                  onChange={setScopeFilter}
                  options={SCOPE_OPTIONS.map((opt) => ({
                    value: opt.value,
                    label: opt.label,
                    count: counts[opt.value],
                    testId: `lorebook-scope-${opt.value}`,
                  }))}
                />
                <FilterPopoverGroup
                  label="启用状态"
                  value={enabledFilter}
                  defaultValue="all"
                  onChange={setEnabledFilter}
                  options={LORE_ENABLED_FILTER_OPTIONS.map((opt) => ({
                    value: opt.value,
                    label: opt.label,
                    count: enabledCounts[opt.value],
                    testId: `lorebook-enabled-${opt.value}`,
                  }))}
                />
              </FilterPopover>
            </div>

            <ActiveFilterStrip
              chips={activeFilterChips}
              summary={`匹配 ${String(matchedBooks.length)} / ${String(lorebooks.length)} 本`}
              onClear={resetAttributeFilters}
              clearTestId="lorebook-filter-clear"
            />
          </div>

          {importError ? (
            <div
              role="alert"
              data-testid="lorebook-import-error"
              className="mb-5 flex items-center justify-between gap-3 rounded-[var(--oa-r-card)] border border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] px-4 py-2.5 text-oa-meta text-[var(--oa-danger)]"
            >
              <span className="inline-flex items-center gap-2">
                <AlertCircle className="size-4 shrink-0" aria-hidden="true" />
                <span>{importError}</span>
              </span>
              <button
                type="button"
                aria-label="关闭导入错误提示"
                onClick={() => setImportError(null)}
                className="inline-flex size-6 shrink-0 items-center justify-center rounded-full hover:bg-[var(--oa-fill)]"
              >
                <X className="size-3.5" aria-hidden="true" />
              </button>
            </div>
          ) : null}

          {isInitialLoading && lorebooks.length === 0 ? (
            <div className="space-y-3 py-4" aria-label="正在加载世界书">
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-5/6" />
            </div>
          ) : isError && lorebooks.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载世界书失败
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
          ) : lorebooks.length === 0 ? (
            <div
              data-testid="lorebook-library-empty"
              className="relative flex flex-col items-center justify-center py-20 text-center"
            >
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <CassiniArcs />
              </div>
              <div className="relative z-[var(--oa-z-base)] max-w-md">
                <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                  尚未创建或导入世界书
                </p>
                <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                  世界书会在对话命中关键词时按需注入设定词条；可将 JSON 文件直接拖入此页（≤ 5 MiB）。
                </p>
                <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                  <OaButton
                    variant="secondary"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload className="size-3.5" aria-hidden="true" />
                    <span>导入 JSON</span>
                  </OaButton>
                  <OaButton variant="primary" onClick={onCreateLorebook}>
                    <Plus className="size-3.5" aria-hidden="true" />
                    <span>新建世界书</span>
                  </OaButton>
                </div>
              </div>
            </div>
          ) : matchedBooks.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                {formatScopedEmptySearchText(
                  "世界书或词条",
                  trimmedQuery,
                  searchScope,
                )}
              </p>
              {hasFilters ? (
                <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                  {trimmedQuery.length > 0 && searchScope !== "all" ? (
                    <OaButton
                      variant="secondary"
                      size="sm"
                      onClick={() => setSearchScope("all")}
                    >
                      改搜全部
                    </OaButton>
                  ) : null}
                  <OaButton
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setScopeFilter("all");
                      setEnabledFilter("all");
                      search.setImmediate("");
                    }}
                  >
                    清空筛选
                  </OaButton>
                </div>
              ) : null}
            </div>
          ) : (
            <ul aria-label="世界书列表" className="divide-y divide-[var(--oa-rule)]">
              {matchedBooks.map(({ lorebook, matchedEntryCount }) => {
                const boundCharName = lorebook.characterId
                  ? (charNameById.get(lorebook.characterId) ?? "未知角色")
                  : null;
                const enabledEntries = lorebook.entries.filter(
                  (e) => e.enabled,
                ).length;
                const activeIndexJob = indexingJobsByBookId?.get(lorebook.id);
                return (
                  <li
                    key={lorebook.id}
                    data-testid={`lorebook-row-${lorebook.id}`}
                    className="group -mx-3.5 flex items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3.5 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)]"
                  >
                    <button
                      type="button"
                      data-testid={`lorebook-open-${lorebook.id}`}
                      onClick={() =>
                        onOpenLorebook(
                          lorebook.id,
                          matchedEntryCount > 0 ? trimmedQuery : undefined,
                          matchedEntryCount > 0 ? searchScope : "all",
                        )
                      }
                      className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`truncate text-oa-body font-medium transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)] ${
                            lorebook.enabled
                              ? "text-[var(--oa-ink-1)]"
                              : "text-[var(--oa-ink-3)]"
                          }`}
                        >
                          {lorebook.name}
                        </span>
                        {!lorebook.enabled ? (
                          <span className="shrink-0 rounded-[var(--oa-r-in)] bg-[var(--oa-fill-soft)] px-1.5 py-0.5 text-oa-micro text-[var(--oa-ink-3)]">
                            已停用
                          </span>
                        ) : null}
                        <span
                          className={`shrink-0 rounded-[var(--oa-r-in)] px-1.5 py-0.5 text-oa-micro ${
                            boundCharName
                              ? "bg-[var(--oa-fill-soft)] text-[var(--oa-ink-3)]"
                              : "bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                          }`}
                        >
                          {boundCharName ? `绑定 · ${boundCharName}` : "全局生效"}
                        </span>
                        {normalizedQuery.length > 0 && matchedEntryCount > 0 ? (
                          <span
                            data-testid={`lorebook-hit-count-${lorebook.id}`}
                            className="oa-tnum inline-flex items-center rounded-full border border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] px-2.5 py-0.5 text-oa-micro font-medium text-[var(--oa-gold)]"
                          >
                            命中 {String(matchedEntryCount)} 条词条
                          </span>
                        ) : null}
                      </div>

                      <div className="oa-tnum mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                        <span>
                          {String(enabledEntries)} / {String(lorebook.entries.length)}{" "}
                          条启用
                        </span>
                        <span>· {LORE_SOURCE_LABELS[lorebook.sourceKind]}</span>
                        <span>· 预算 {formatTokenCount(lorebook.tokenBudget)}</span>
                      </div>

                      {lorebook.description.trim().length > 0 ? (
                        <p className="mt-1 line-clamp-1 text-oa-meta text-[var(--oa-ink-3)]">
                          {lorebook.description.trim()}
                        </p>
                      ) : null}

                      {activeIndexJob ? (
                        <LorebookIndexProgressBar
                          job={activeIndexJob}
                          variant="row"
                          testId={`lorebook-row-progress-${lorebook.id}`}
                        />
                      ) : null}
                    </button>

                    {/* Sibling export + enable switch (never nested inside row button) */}
                    <div className="flex shrink-0 items-center gap-2.5">
                      <ActionTooltip
                        tooltip="导出 JSON"
                        aria-label={`导出世界书「${lorebook.name}」`}
                        onClick={() => {
                          void onExportLorebook(lorebook.id, lorebook.name);
                        }}
                        className="oa-touch-target inline-flex size-8 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)]"
                      >
                        <Download className="size-3.5" aria-hidden="true" />
                      </ActionTooltip>
                      <OaSwitch
                        testId={`lorebook-toggle-${lorebook.id}`}
                        ariaLabel={`启停世界书「${lorebook.name}」`}
                        checked={lorebook.enabled}
                        onCheckedChange={(checked) => {
                          void onToggleEnabled(lorebook, checked);
                        }}
                      />
                    </div>
                  </li>
                );
              })}
            </ul>
          )}

          {lorebooks.length > 0 ? (
            <p className="mt-8 text-center text-oa-micro text-[var(--oa-ink-3)]">
              支持直接将世界书 JSON 文件拖入此页面导入（上限 5 MiB）
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
