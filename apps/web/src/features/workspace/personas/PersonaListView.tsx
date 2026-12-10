import type { UserPersonaDto } from "@parallax/shared";
import { ArrowLeft, Check, Pencil, Plus, Search, X } from "lucide-react";
import {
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
  StageHeader,
} from "../shared/Primitives.tsx";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";

export interface PersonaListViewProps {
  readonly personas: readonly UserPersonaDto[];
  readonly isPickMode: boolean;
  readonly activeSessionId: string | null;
  readonly activeSessionTitle: string | null;
  readonly activeSessionPersonaId: string | null;
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly initialQuery: string;
  readonly onQueryChange: (query: string) => void;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onBackToChat: () => void;
  readonly onCreatePersona: () => void;
  readonly onEditPersona: (personaId: string) => void;
  readonly onPickPersona: (
    personaId: string | null,
    personaName: string | null,
  ) => Promise<void>;
}

export function PersonaListView({
  personas,
  isPickMode,
  activeSessionId,
  activeSessionTitle,
  activeSessionPersonaId,
  isInitialLoading,
  isError,
  errorMessage,
  initialQuery,
  onQueryChange,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onBackToChat,
  onCreatePersona,
  onEditPersona,
  onPickPersona,
}: PersonaListViewProps) {
  const [pickingId, setPickingId] = useState<string | null>(null);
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

  const effectiveActivePersonaId = useMemo(() => {
    if (activeSessionPersonaId) {
      return activeSessionPersonaId;
    }
    return personas.find((p) => p.isDefault)?.id ?? null;
  }, [activeSessionPersonaId, personas]);

  const normalizedQuery = search.debouncedValue.trim().toLowerCase();

  const filtered = useMemo(() => {
    const sorted = [...personas].sort((a, b) => {
      if (a.id === effectiveActivePersonaId && b.id !== effectiveActivePersonaId) {
        return -1;
      }
      if (b.id === effectiveActivePersonaId && a.id !== effectiveActivePersonaId) {
        return 1;
      }
      if (a.isDefault !== b.isDefault) {
        return a.isDefault ? -1 : 1;
      }
      return b.updatedAtMs - a.updatedAtMs;
    });
    if (!normalizedQuery) {
      return sorted;
    }
    return sorted.filter(
      (p) =>
        p.name.toLowerCase().includes(normalizedQuery) ||
        p.description.toLowerCase().includes(normalizedQuery),
    );
  }, [effectiveActivePersonaId, normalizedQuery, personas]);

  const canPick = isPickMode && Boolean(activeSessionId);

  const handleSelectPick = async (persona: UserPersonaDto) => {
    if (pickingId !== null) {
      return;
    }
    setPickingId(persona.id);
    try {
      await onPickPersona(persona.id, persona.name);
    } finally {
      setPickingId(null);
    }
  };

  return (
    <div
      data-testid="persona-list-view"
      data-pick-mode={canPick ? "true" : "false"}
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          canPick ? (
            <div className="flex min-w-0 items-center gap-1.5 text-oa-body">
              <button
                type="button"
                data-testid="persona-pick-back-btn"
                onClick={onBackToChat}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              >
                <ArrowLeft className="size-4" aria-hidden="true" />
                <span>返回对话</span>
              </button>
              <span className="text-[var(--oa-ink-4)]" aria-hidden="true">
                /
              </span>
              <h1 className="truncate font-medium text-[var(--oa-ink-1)]">
                选择扮演人设
              </h1>
            </div>
          ) : (
            <div className="flex min-w-0 items-center gap-2">
              <h1 className="truncate text-oa-title leading-[1.3] font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
                扮演人设
              </h1>
              <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
                {String(personas.length)}
              </span>
            </div>
          )
        }
        right={
          <OaButton
            variant="primary"
            size="sm"
            data-testid="persona-create-btn"
            onClick={onCreatePersona}
          >
            <Plus className="size-3.5" aria-hidden="true" />
            <span>新建人设</span>
          </OaButton>
        }
      />

      <div
        ref={scrollRef}
        onScroll={(e) => onScrollTopChange(e.currentTarget.scrollTop)}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col">
          {/* Context cue banner strictly in pick=1 selection mode */}
          {canPick ? (
            <div
              data-testid="persona-pick-banner"
              className="mb-5 flex flex-wrap items-center justify-between gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] px-4 py-2.5 text-oa-meta text-[var(--oa-gold)]"
            >
              <span>
                为「{activeSessionTitle ?? "当前对话"}」选择扮演人设 — 点选后立即生效并返回对话
              </span>
              {activeSessionPersonaId ? (
                <button
                  type="button"
                  disabled={pickingId !== null}
                  onClick={async () => {
                    setPickingId("__clear__");
                    try {
                      await onPickPersona(null, null);
                    } finally {
                      setPickingId(null);
                    }
                  }}
                  className="shrink-0 underline decoration-[var(--oa-gold-line)] underline-offset-3 transition-opacity hover:opacity-80 disabled:opacity-40"
                >
                  恢复默认
                </button>
              ) : null}
            </div>
          ) : null}

          {/* IME search bar */}
          <div className="mb-5">
            <label className="flex items-center gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <Search
                className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                data-testid="persona-search-input"
                value={search.inputValue}
                aria-label="搜索扮演人设"
                placeholder="搜索人设名称或简介…"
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
          </div>

          {isInitialLoading && personas.length === 0 ? (
            <div className="space-y-3 py-4" aria-label="正在加载扮演人设">
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-full" />
            </div>
          ) : isError && personas.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载扮演人设失败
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
          ) : personas.length === 0 ? (
            <div
              data-testid="persona-empty-state"
              className="relative flex flex-col items-center justify-center py-20 text-center"
            >
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <CassiniArcs />
              </div>
              <div className="relative z-[var(--oa-z-base)] max-w-sm">
                <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                  尚未创建扮演人设
                </p>
                <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                  创建你在故事中扮演的身份名称与简介，可随时在不同对话之间切换。
                </p>
                <div className="mt-6">
                  <OaButton variant="primary" onClick={onCreatePersona}>
                    <Plus className="size-3.5" aria-hidden="true" />
                    <span>新建人设</span>
                  </OaButton>
                </div>
              </div>
            </div>
          ) : filtered.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                没有匹配「{search.debouncedValue.trim()}」的人设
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
          ) : (
            <ul aria-label="扮演人设列表" className="divide-y divide-[var(--oa-rule)]">
              {filtered.map((persona) => {
                const isExplicitSessionPersona =
                  Boolean(activeSessionId) &&
                  activeSessionPersonaId === persona.id;
                const isEffectiveSessionPersona =
                  Boolean(activeSessionId) &&
                  effectiveActivePersonaId === persona.id;
                const isBusy = pickingId === persona.id;
                const summary = persona.description.replace(/\s+/g, " ").trim();
                return (
                  <li
                    key={persona.id}
                    data-testid={`persona-row-${persona.id}`}
                    className={`group -mx-3.5 flex items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)] ${
                      canPick && isEffectiveSessionPersona
                        ? "bg-[var(--oa-fill-soft)]"
                        : ""
                    }`}
                  >
                    <button
                      type="button"
                      data-testid={
                        canPick
                          ? `persona-pick-${persona.id}`
                          : `persona-open-${persona.id}`
                      }
                      disabled={pickingId !== null}
                      onClick={() => {
                        if (canPick) {
                          void handleSelectPick(persona);
                        } else {
                          onEditPersona(persona.id);
                        }
                      }}
                      className="flex min-w-0 flex-1 items-center gap-3.5 text-left focus-visible:outline-offset-4 disabled:opacity-55"
                    >
                      <span
                        aria-hidden="true"
                        className={`inline-flex size-10 shrink-0 items-center justify-center rounded-full text-oa-body font-medium ${
                          isEffectiveSessionPersona || persona.isDefault
                            ? "bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                            : "bg-[var(--oa-fill)] text-[var(--oa-ink-2)]"
                        }`}
                      >
                        {persona.name.trim().slice(0, 1) || "我"}
                      </span>

                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                            {persona.name}
                          </span>
                          {persona.isDefault ? (
                            <OaBadge tone="gold">默认</OaBadge>
                          ) : null}
                          {isExplicitSessionPersona ? (
                            <OaBadge tone="neutral">当前会话</OaBadge>
                          ) : null}
                          {isBusy ? (
                            <span className="text-oa-meta text-[var(--oa-ink-3)]">
                              切换中…
                            </span>
                          ) : null}
                        </div>
                        <p className="mt-0.5 line-clamp-1 text-oa-meta text-[var(--oa-ink-3)]">
                          {summary || "暂无身份简介"}
                        </p>
                      </div>

                      {canPick && isEffectiveSessionPersona ? (
                        <Check
                          aria-label="当前已选用"
                          className="size-4 shrink-0 text-[var(--oa-gold)]"
                        />
                      ) : null}
                    </button>

                    {/* Sibling edit action (never nested inside row button) */}
                    {canPick ? (
                      <ActionTooltip
                        tooltip="编辑该人设"
                        aria-label={`编辑人设「${persona.name}」`}
                        data-testid={`persona-edit-btn-${persona.id}`}
                        onClick={() => onEditPersona(persona.id)}
                        className="oa-touch-target inline-flex size-8 shrink-0 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)]"
                      >
                        <Pencil className="size-3.5" aria-hidden="true" />
                      </ActionTooltip>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
