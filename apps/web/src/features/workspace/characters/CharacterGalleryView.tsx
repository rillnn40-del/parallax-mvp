import type { CharacterDto, SessionSummaryDto } from "@parallax/shared";
import {
  AlertCircle,
  ChevronRight,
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
import {
  type ActiveFilterChip,
  ActiveFilterStrip,
  FilterPopover,
  FilterPopoverGroup,
} from "../shared/FilterPopover.tsx";
import { CassiniArcs, KeplerMark } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  OaSwitch,
  SegmentedControl,
  StageHeader,
} from "../shared/Primitives.tsx";
import {
  ScopedSearchInput,
  type SearchScope,
  formatScopedEmptySearchText,
  matchesCharacterQuery,
} from "../shared/ScopedSearchInput.tsx";
import {
  type CharacterLayoutMode,
  workspaceStorage,
} from "../shared/storage.ts";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import type { CharacterStatusFilter } from "../shared/viewMemory.ts";
import type { CharacterMutationResult } from "./useCharacters.ts";

export interface CharacterGalleryViewProps {
  readonly characters: readonly CharacterDto[];
  readonly sessions: readonly SessionSummaryDto[];
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly isImporting: boolean;
  readonly initialQuery: string;
  readonly onQueryChange: (query: string) => void;
  readonly initialSearchScope?: SearchScope;
  readonly onSearchScopeChange?: (scope: SearchScope) => void;
  readonly initialStatusFilter?: CharacterStatusFilter;
  readonly onStatusFilterChange?: (filter: CharacterStatusFilter) => void;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onOpenCharacter: (characterId: string) => void;
  readonly onCreateCharacter: () => void;
  readonly onImportFile: (file: File) => Promise<CharacterMutationResult>;
}

const LAYOUT_OPTIONS = [
  {
    value: "grid" as const,
    label: "竖卡网格",
    testId: "char-layout-grid",
  },
  {
    value: "row" as const,
    label: "横向排列",
    testId: "char-layout-row",
  },
] as const;

const CHAR_SEARCH_PLACEHOLDERS: Readonly<Record<SearchScope, string>> = {
  all: "搜索角色、设定或标签…",
  title: "仅搜索角色名称…",
  content: "仅搜索设定、开场白或标签…",
};

const CHAR_STATUS_OPTIONS: ReadonlyArray<{
  readonly value: CharacterStatusFilter;
  readonly label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "started", label: "已开聊" },
  { value: "unstarted", label: "未开聊" },
];

function CharacterPortrait({
  character,
  variant,
}: {
  readonly character: CharacterDto;
  readonly variant: "card" | "thumb";
}) {
  const [imgFailed, setImgFailed] = useState(false);
  const showImage = Boolean(character.hasAvatar && character.avatarUrl && !imgFailed);

  if (showImage && character.avatarUrl) {
    return (
      <img
        src={character.avatarUrl}
        alt={character.name}
        loading="lazy"
        onError={() => setImgFailed(true)}
        className={
          variant === "card"
            ? "size-full object-cover transition-transform duration-300 ease-[var(--motion-ease-main)] group-hover:scale-[1.02]"
            : "size-full object-cover"
        }
      />
    );
  }

  const initial = character.name.trim().slice(0, 1) || "角";
  if (variant === "thumb") {
    return (
      <span
        aria-hidden="true"
        className="flex size-full items-center justify-center bg-[var(--oa-gold-soft)] text-oa-body font-medium text-[var(--oa-gold)]"
      >
        {initial}
      </span>
    );
  }

  return (
    <div
      aria-hidden="true"
      className="relative flex size-full flex-col items-center justify-center gap-3 bg-[var(--oa-field)] text-[var(--oa-ink-3)]"
    >
      <KeplerMark className="size-10 text-[var(--oa-gold-dim)] opacity-45 transition-opacity duration-[180ms] group-hover:opacity-75" />
      <span className="font-serif text-[32px] leading-none font-normal text-[var(--oa-ink-2)]">
        {initial}
      </span>
    </div>
  );
}

export function CharacterGalleryView({
  characters,
  sessions,
  isInitialLoading,
  isError,
  errorMessage,
  isImporting,
  initialQuery,
  onQueryChange,
  initialSearchScope = "all",
  onSearchScopeChange,
  initialStatusFilter = "all",
  onStatusFilterChange,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onOpenCharacter,
  onCreateCharacter,
  onImportFile,
}: CharacterGalleryViewProps) {
  const [layout, setLayout] = useState<CharacterLayoutMode>(() =>
    workspaceStorage.readCharLayout(),
  );
  const [showBlurb, setShowBlurb] = useState<boolean>(() =>
    workspaceStorage.readCharShowBlurb(),
  );
  const [searchScope, setSearchScope] =
    useState<SearchScope>(initialSearchScope);
  const [statusFilter, setStatusFilter] =
    useState<CharacterStatusFilter>(initialStatusFilter);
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
    onStatusFilterChange?.(statusFilter);
  }, [onStatusFilterChange, statusFilter]);

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: "characters",
    initialScrollTop,
    isReady: !isInitialLoading || characters.length > 0,
    onScrollTopChange,
  });

  const sessionCountByChar = useMemo(() => {
    const counts = new Map<string, number>();
    for (const sess of sessions) {
      counts.set(sess.characterId, (counts.get(sess.characterId) ?? 0) + 1);
    }
    return counts;
  }, [sessions]);

  const statusCounts = useMemo(() => {
    let started = 0;
    let unstarted = 0;
    for (const ch of characters) {
      if ((sessionCountByChar.get(ch.id) ?? 0) > 0) {
        started += 1;
      } else {
        unstarted += 1;
      }
    }
    return { all: characters.length, started, unstarted };
  }, [characters, sessionCountByChar]);

  const activeFilterChips = useMemo<ActiveFilterChip[]>(() => {
    const chips: ActiveFilterChip[] = [];
    if (statusFilter !== "all") {
      const label =
        CHAR_STATUS_OPTIONS.find((o) => o.value === statusFilter)?.label ??
        statusFilter;
      chips.push({
        key: "status",
        label,
        testId: "char-chip-status",
        onRemove: () => setStatusFilter("all"),
      });
    }
    return chips;
  }, [statusFilter]);

  const resetFilters = useCallback(() => {
    setStatusFilter("all");
  }, []);

  const trimmedQuery = search.debouncedValue.trim();
  const normalizedQuery = trimmedQuery.toLowerCase();

  const filtered = useMemo(() => {
    const sorted = [...characters].sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    const byStatus =
      statusFilter === "all"
        ? sorted
        : sorted.filter((ch) => {
            const hasSession = (sessionCountByChar.get(ch.id) ?? 0) > 0;
            return statusFilter === "started" ? hasSession : !hasSession;
          });
    if (!normalizedQuery) {
      return byStatus;
    }
    return byStatus.filter((ch) =>
      matchesCharacterQuery(ch, normalizedQuery, searchScope),
    );
  }, [characters, normalizedQuery, searchScope, sessionCountByChar, statusFilter]);

  const handleLayoutChange = (next: CharacterLayoutMode) => {
    setLayout(next);
    workspaceStorage.writeCharLayout(next);
  };

  const handleToggleBlurb = () => {
    setShowBlurb((prev) => {
      const next = !prev;
      workspaceStorage.writeCharShowBlurb(next);
      return next;
    });
  };

  const runFileImport = async (file: File) => {
    setImportError(null);
    const result = await onImportFile(file);
    if (!result.ok) {
      setImportError(result.message);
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

  return (
    <div
      data-testid="character-gallery-view"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="oa-stage-enter relative flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <input
        ref={fileInputRef}
        type="file"
        data-testid="char-import-input"
        accept=".png,.json,image/png,application/json"
        className="sr-only"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) {
            void runFileImport(file);
          }
        }}
      />

      {/* Quiet whole-stage dashed gold drag-and-drop overlay */}
      {isDraggingFile ? (
        <div
          data-testid="char-drop-overlay"
          aria-live="polite"
          className="pointer-events-none absolute inset-4 z-[var(--oa-z-float)] flex flex-col items-center justify-center gap-2 rounded-[var(--oa-r-panel)] border border-dashed border-[var(--oa-gold-line)] bg-[var(--oa-canvas)]/90 text-center"
        >
          <Upload
            className="size-6 text-[var(--oa-gold)]"
            aria-hidden="true"
          />
          <p className="text-oa-lead font-medium text-[var(--oa-gold)]">
            松开导入角色卡
          </p>
          <p className="text-oa-meta text-[var(--oa-ink-3)]">
            支持 SillyTavern PNG / JSON 格式，单文件不超过 20 MB
          </p>
        </div>
      ) : null}

      <StageHeader
        wide
        left={
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-oa-title leading-[1.3] font-semibold tracking-[-0.01em] text-[var(--oa-ink-1)]">
              角色卡
            </h1>
            <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
              {String(characters.length)}
            </span>
          </div>
        }
        right={
          <div className="flex shrink-0 items-center gap-2">
            <OaButton
              variant="secondary"
              size="sm"
              disabled={isImporting}
              data-testid="char-import-btn"
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload className="size-3.5" aria-hidden="true" />
              <span>{isImporting ? "导入中…" : "导入"}</span>
            </OaButton>
            <OaButton
              variant="primary"
              size="sm"
              data-testid="char-create-btn"
              onClick={onCreateCharacter}
            >
              <Plus className="size-3.5" aria-hidden="true" />
              <span>新建角色</span>
            </OaButton>
          </div>
        }
      />

      <div
        ref={scrollRef}
        data-testid="char-gallery-scroll"
        onScroll={handleScroll}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col-wide">
          {/* Unified single-row search, anchored filter popover, and layout switcher */}
          <div className="mb-6 space-y-2.5">
            <div className="flex flex-wrap items-stretch gap-2 sm:flex-nowrap">
              <ScopedSearchInput
                value={search.inputValue}
                onValueChange={search.setInputValue}
                onClear={() => search.setImmediate("")}
                scope={searchScope}
                onScopeChange={setSearchScope}
                ime={search.ime}
                ariaLabel="搜索角色卡"
                scopeAriaLabel="角色卡搜索范围"
                placeholder={CHAR_SEARCH_PLACEHOLDERS[searchScope]}
                inputTestId="char-gallery-search"
                scopeTestIdPrefix="char-search-scope"
              />
              <FilterPopover
                activeCount={activeFilterChips.length}
                onReset={resetFilters}
                ariaLabel="筛选角色卡"
                triggerTestId="char-filter-btn"
                popupTestId="char-filter-popover"
                resetTestId="char-filter-reset"
                footer={
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-oa-meta text-[var(--oa-ink-2)]">
                      显示卡片简述
                    </span>
                    <OaSwitch
                      testId="char-blurb-toggle"
                      ariaLabel="显示卡片简述"
                      checked={showBlurb}
                      onCheckedChange={() => handleToggleBlurb()}
                    />
                  </div>
                }
              >
                <FilterPopoverGroup
                  label="开聊状态"
                  value={statusFilter}
                  defaultValue="all"
                  onChange={setStatusFilter}
                  options={CHAR_STATUS_OPTIONS.map((opt) => ({
                    value: opt.value,
                    label: opt.label,
                    count: statusCounts[opt.value],
                    testId: `char-filter-${opt.value}`,
                  }))}
                />
              </FilterPopover>
              <SegmentedControl
                value={layout}
                options={LAYOUT_OPTIONS}
                onChange={handleLayoutChange}
                ariaLabel="角色卡排列方式"
                compact
                className="shrink-0 self-center"
              />
            </div>

            <ActiveFilterStrip
              chips={activeFilterChips}
              summary={`显示 ${String(filtered.length)} / ${String(characters.length)} 位`}
              onClear={resetFilters}
              clearTestId="char-filter-strip-clear"
            />
          </div>

          {importError ? (
            <div
              role="alert"
              data-testid="char-import-error"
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

          {isInitialLoading && characters.length === 0 ? (
            <div
              aria-label="正在加载角色卡"
              className="grid grid-cols-2 gap-5 sm:grid-cols-3 lg:grid-cols-4"
            >
              <DelayedSkeleton className="aspect-[3/4] w-full rounded-[var(--oa-r-card)]" />
              <DelayedSkeleton className="aspect-[3/4] w-full rounded-[var(--oa-r-card)]" />
              <DelayedSkeleton className="aspect-[3/4] w-full rounded-[var(--oa-r-card)]" />
              <DelayedSkeleton className="aspect-[3/4] w-full rounded-[var(--oa-r-card)]" />
            </div>
          ) : isError && characters.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载角色卡失败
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
          ) : characters.length === 0 ? (
            <div
              data-testid="char-gallery-empty"
              className="relative flex flex-col items-center justify-center py-20 text-center"
            >
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <CassiniArcs />
              </div>
              <div className="relative z-[var(--oa-z-base)] max-w-md">
                <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                  尚未收录任何角色卡
                </p>
                <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                  可将 PNG / JSON 角色卡直接拖入此页面（≤ 20 MB），或从零撰写一位全新角色。
                </p>
                <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                  <OaButton
                    variant="secondary"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload className="size-3.5" aria-hidden="true" />
                    <span>导入角色卡</span>
                  </OaButton>
                  <OaButton variant="primary" onClick={onCreateCharacter}>
                    <Plus className="size-3.5" aria-hidden="true" />
                    <span>新建角色</span>
                  </OaButton>
                </div>
              </div>
            </div>
          ) : filtered.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                {formatScopedEmptySearchText("角色卡", trimmedQuery, searchScope)}
              </p>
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
                    setStatusFilter("all");
                    search.setImmediate("");
                  }}
                >
                  {statusFilter !== "all" ? "清空筛选" : "清空搜索"}
                </OaButton>
              </div>
            </div>
          ) : layout === "grid" ? (
            <ul
              data-testid="char-list-grid"
              aria-label="角色卡画廊"
              className="grid grid-cols-2 gap-x-5 gap-y-6 sm:grid-cols-3 lg:grid-cols-4"
            >
              {filtered.map((ch) => {
                const blurb = ch.description.replace(/\s+/g, " ").trim();
                const sessCount = sessionCountByChar.get(ch.id) ?? 0;
                return (
                  <li key={ch.id} className="min-w-0">
                    <button
                      type="button"
                      data-testid={`char-card-${ch.id}`}
                      onClick={() => onOpenCharacter(ch.id)}
                      className="group block w-full text-left focus-visible:outline-offset-4"
                    >
                      <div className="relative aspect-[3/4] w-full overflow-hidden rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] transition-[border-color] duration-[140ms] group-hover:border-[var(--oa-line-hover)]">
                        <CharacterPortrait character={ch} variant="card" />
                      </div>

                      <div className="mt-2.5 px-0.5">
                        <p
                          title={ch.name}
                          className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]"
                        >
                          {ch.name}
                        </p>
                        {sessCount > 0 || ch.embeddedBookEntryCount > 0 ? (
                          <p className="oa-tnum mt-0.5 flex flex-wrap items-center gap-x-1.5 font-mono text-oa-micro text-[var(--oa-ink-3)]">
                            {sessCount > 0 ? (
                              <span>{String(sessCount)} 对话</span>
                            ) : null}
                            {sessCount > 0 && ch.embeddedBookEntryCount > 0 ? (
                              <span aria-hidden="true">·</span>
                            ) : null}
                            {ch.embeddedBookEntryCount > 0 ? (
                              <span>{String(ch.embeddedBookEntryCount)} 词条</span>
                            ) : null}
                          </p>
                        ) : null}
                      </div>

                      {showBlurb ? (
                        <p
                          data-testid={`char-blurb-${ch.id}`}
                          className="mt-0.5 line-clamp-1 px-0.5 text-oa-meta text-[var(--oa-ink-3)]"
                        >
                          {blurb || "暂无角色简述"}
                        </p>
                      ) : null}
                    </button>
                  </li>
                );
              })}
            </ul>
          ) : (
            <ul
              data-testid="char-list-row"
              aria-label="角色卡列表"
              className="divide-y divide-[var(--oa-rule)]"
            >
              {filtered.map((ch) => {
                const blurb = ch.description.replace(/\s+/g, " ").trim();
                const sessCount = sessionCountByChar.get(ch.id) ?? 0;
                const greetingCount =
                  (ch.firstMes.trim().length > 0 ? 1 : 0) +
                  ch.alternateGreetings.filter((g) => g.trim().length > 0).length;
                return (
                  <li key={ch.id}>
                    <button
                      type="button"
                      data-testid={`char-card-${ch.id}`}
                      onClick={() => onOpenCharacter(ch.id)}
                      className="group -mx-3.5 flex w-[calc(100%+1.75rem)] items-center gap-3.5 rounded-[var(--oa-r-card)] px-3.5 py-3 text-left transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)]"
                    >
                      <div className="size-12 shrink-0 overflow-hidden rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)]">
                        <CharacterPortrait character={ch} variant="thumb" />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-baseline gap-2">
                          <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                            {ch.name}
                          </span>
                          <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                            {String(greetingCount)} 开场白
                          </span>
                          {sessCount > 0 ? (
                            <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                              · {String(sessCount)} 对话
                            </span>
                          ) : null}
                          {ch.embeddedBookEntryCount > 0 ? (
                            <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                              · {String(ch.embeddedBookEntryCount)} 词条
                            </span>
                          ) : null}
                        </div>
                        {showBlurb ? (
                          <p
                            data-testid={`char-blurb-${ch.id}`}
                            className="mt-0.5 line-clamp-1 text-oa-meta text-[var(--oa-ink-3)]"
                          >
                            {blurb || "暂无角色简述"}
                          </p>
                        ) : null}
                      </div>
                      <ChevronRight
                        aria-hidden="true"
                        className="size-4 shrink-0 text-[var(--oa-ink-4)] transition-colors duration-[140ms] group-hover:text-[var(--oa-ink-2)]"
                      />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}

          {characters.length > 0 ? (
            <p className="mt-8 text-center text-oa-micro text-[var(--oa-ink-3)]">
              支持直接将 PNG / JSON 角色卡拖入此页面导入（上限 20 MB）
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
