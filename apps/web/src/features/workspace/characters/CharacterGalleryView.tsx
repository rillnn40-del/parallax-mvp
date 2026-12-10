import type { CharacterDto, SessionSummaryDto } from "@parallax/shared";
import {
  AlertCircle,
  BookOpen,
  ChevronRight,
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
import { CassiniArcs, KeplerMark } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  SegmentedControl,
  StageHeader,
} from "../shared/Primitives.tsx";
import {
  type CharacterLayoutMode,
  workspaceStorage,
} from "../shared/storage.ts";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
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
  const [statusFilter, setStatusFilter] = useState<
    "all" | "started" | "unstarted"
  >("all");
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

  const sessionCountByChar = useMemo(() => {
    const counts = new Map<string, number>();
    for (const sess of sessions) {
      counts.set(sess.characterId, (counts.get(sess.characterId) ?? 0) + 1);
    }
    return counts;
  }, [sessions]);

  const normalizedQuery = search.debouncedValue.trim().toLowerCase();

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
    return byStatus.filter((ch) => {
      if (ch.name.toLowerCase().includes(normalizedQuery)) {
        return true;
      }
      if (ch.description.toLowerCase().includes(normalizedQuery)) {
        return true;
      }
      if (ch.creator.toLowerCase().includes(normalizedQuery)) {
        return true;
      }
      return ch.tags.some((t) => t.toLowerCase().includes(normalizedQuery));
    });
  }, [characters, normalizedQuery, sessionCountByChar, statusFilter]);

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
            <h1 className="truncate text-oa-title leading-[1.3] font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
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
        onScroll={(e) => onScrollTopChange(e.currentTarget.scrollTop)}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col-wide">
          {/* Search & persisted layout controls */}
          <div className="mb-6 flex flex-wrap items-center gap-3">
            <label className="flex min-w-[220px] flex-1 items-center gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <Search
                className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                data-testid="char-gallery-search"
                value={search.inputValue}
                aria-label="搜索角色卡"
                placeholder="搜索角色名称、简述、标签或作者…"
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
              aria-label="按开聊状态筛选角色"
              className="flex items-center gap-1"
            >
              {(
                [
                  { value: "all", label: "全部" },
                  { value: "started", label: "已开聊" },
                  { value: "unstarted", label: "未开聊" },
                ] as const
              ).map((opt) => {
                const active = statusFilter === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`char-filter-${opt.value}`}
                    aria-pressed={active}
                    onClick={() => setStatusFilter(opt.value)}
                    className={`rounded-full px-2.5 py-1 text-oa-meta transition-[background-color,color] duration-[120ms] ${
                      active
                        ? "bg-[var(--oa-gold-soft)] font-medium text-[var(--oa-gold)]"
                        : "text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <SegmentedControl
                value={layout}
                options={LAYOUT_OPTIONS}
                onChange={handleLayoutChange}
                ariaLabel="角色卡排列方式"
                compact
              />
              <button
                type="button"
                data-testid="char-blurb-toggle"
                aria-pressed={showBlurb}
                onClick={handleToggleBlurb}
                className={`inline-flex h-8 items-center rounded-[var(--oa-r-ctl)] border px-3 text-oa-ctl transition-[background-color,border-color,color] duration-[140ms] ${
                  showBlurb
                    ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                    : "border-[var(--oa-line-soft)] text-[var(--oa-ink-3)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)]"
                }`}
              >
                简述
              </button>
            </div>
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
                没有匹配「{search.debouncedValue.trim()}」的角色卡
              </p>
              <div className="mt-4">
                <OaButton
                  variant="secondary"
                  size="sm"
                  onClick={() => search.setImmediate("")}
                >
                  清空搜索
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
                        {ch.embeddedBookEntryCount > 0 ? (
                          <span
                            title={`内置 ${String(ch.embeddedBookEntryCount)} 条世界书词条`}
                            className="oa-tnum absolute right-2.5 bottom-2.5 inline-flex items-center gap-1 rounded-full border border-[var(--oa-line)] bg-[var(--oa-canvas)]/82 px-2 py-0.5 font-mono text-oa-micro text-[var(--oa-ink-2)]"
                          >
                            <BookOpen className="size-3" aria-hidden="true" />
                            <span>{String(ch.embeddedBookEntryCount)}</span>
                          </span>
                        ) : null}
                      </div>

                      <div className="mt-2.5 flex items-baseline justify-between gap-2 px-0.5">
                        <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                          {ch.name}
                        </span>
                        {sessCount > 0 ? (
                          <span className="oa-tnum shrink-0 font-mono text-oa-micro text-[var(--oa-ink-3)]">
                            {String(sessCount)} 对话
                          </span>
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
            <p className="mt-8 text-center text-oa-micro text-[var(--oa-ink-4)]">
              支持直接将 PNG / JSON 角色卡拖入此页面导入（上限 20 MB）
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
