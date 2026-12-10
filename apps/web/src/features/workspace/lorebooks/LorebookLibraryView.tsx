import type { CharacterDto, LorebookDto } from "@parallax/shared";
import {
  AlertCircle,
  Download,
  Plus,
  Search,
  Upload,
  X,
} from "lucide-react";
import {
  type DragEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  OaSwitch,
  StageHeader,
} from "../shared/Primitives.tsx";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import {
  LORE_SOURCE_LABELS,
  type LorebookMutationResult,
  type LorebookScopeFilter,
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
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onOpenLorebook: (lorebookId: string, searchQuery?: string) => void;
  readonly onCreateLorebook: () => void;
  readonly onToggleEnabled: (
    book: LorebookDto,
    nextEnabled: boolean,
  ) => Promise<boolean>;
  readonly onImportFile: (file: File) => Promise<LorebookMutationResult>;
  readonly onExportLorebook: (id: string, name: string) => Promise<boolean>;
}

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
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onOpenLorebook,
  onCreateLorebook,
  onToggleEnabled,
  onImportFile,
  onExportLorebook,
}: LorebookLibraryViewProps) {
  const [scopeFilter, setScopeFilter] = useState<LorebookScopeFilter>("all");
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);

  const dragDepthRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const restoredScrollRef = useRef(false);

  const search = useImeDebouncedSearch(initialQuery, 140);

  useEffect(() => {
    onQueryChange(search.debouncedValue);
  }, [onQueryChange, search.debouncedValue]);

  useEffect(() => {
    if (restoredScrollRef.current) {
      return;
    }
    const el = scrollRef.current;
    if (el && initialScrollTop > 0) {
      el.scrollTop = initialScrollTop;
    }
    restoredScrollRef.current = true;
  }, [initialScrollTop]);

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

  const trimmedQuery = search.debouncedValue.trim();
  const normalizedQuery = trimmedQuery.toLowerCase();

  const matchedBooks = useMemo(() => {
    const scoped = lorebooks.filter((lb) => {
      if (scopeFilter === "global") {
        return lb.characterId === null;
      }
      if (scopeFilter === "character") {
        return lb.characterId !== null;
      }
      return true;
    });

    const out = scoped
      .map((lb) =>
        searchLorebookMatches(
          lb,
          lb.characterId ? (charNameById.get(lb.characterId) ?? null) : null,
          normalizedQuery,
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
  }, [charNameById, lorebooks, normalizedQuery, scopeFilter]);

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

  const hasFilters = scopeFilter !== "all" || normalizedQuery.length > 0;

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
            <h1 className="truncate text-oa-title leading-[1.3] font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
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
        onScroll={(e) => onScrollTopChange(e.currentTarget.scrollTop)}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col">
          {/* Cross-book IME search & scope pills */}
          <div className="mb-5 space-y-3">
            <label className="flex items-center gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <Search
                className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                data-testid="lorebook-library-search"
                value={search.inputValue}
                aria-label="跨书搜索世界书与词条"
                placeholder="跨书搜索书名、绑定角色、词条标题、关键词或正文…"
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

            <div
              role="group"
              aria-label="按作用范围筛选"
              className="flex flex-wrap items-center gap-1.5"
            >
              {SCOPE_OPTIONS.map((opt) => {
                const selected = scopeFilter === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`lorebook-scope-${opt.value}`}
                    aria-pressed={selected}
                    onClick={() => setScopeFilter(opt.value)}
                    className={`inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-oa-meta transition-[background-color,border-color,color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                        : "border-[var(--oa-line)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
                    }`}
                  >
                    <span>{opt.label}</span>
                    <span className="oa-tnum text-oa-micro opacity-75">
                      {String(counts[opt.value])}
                    </span>
                  </button>
                );
              })}
            </div>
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
                没有符合当前筛选条件的世界书或词条
              </p>
              {hasFilters ? (
                <div className="mt-4">
                  <OaButton
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setScopeFilter("all");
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
                return (
                  <li
                    key={lorebook.id}
                    data-testid={`lorebook-row-${lorebook.id}`}
                    className={`group -mx-3.5 flex items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3.5 transition-[background-color,opacity] duration-[140ms] hover:bg-[var(--oa-fill)] ${
                      lorebook.enabled ? "" : "opacity-60"
                    }`}
                  >
                    <button
                      type="button"
                      data-testid={`lorebook-open-${lorebook.id}`}
                      onClick={() =>
                        onOpenLorebook(
                          lorebook.id,
                          matchedEntryCount > 0 ? trimmedQuery : undefined,
                        )
                      }
                      className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                          {lorebook.name}
                        </span>
                        <OaBadge tone={boundCharName ? "neutral" : "gold"}>
                          {boundCharName ? `绑定 · ${boundCharName}` : "全局生效"}
                        </OaBadge>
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
                        <span>· 预算 {String(lorebook.tokenBudget)} Token</span>
                      </div>

                      {lorebook.description.trim().length > 0 ? (
                        <p className="mt-1 line-clamp-1 text-oa-meta text-[var(--oa-ink-3)]">
                          {lorebook.description.trim()}
                        </p>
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
            <p className="mt-8 text-center text-oa-micro text-[var(--oa-ink-4)]">
              支持直接将世界书 JSON 文件拖入此页面导入（上限 5 MiB）
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
