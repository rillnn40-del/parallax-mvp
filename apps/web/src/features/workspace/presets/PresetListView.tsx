import type { PromptPresetDto } from "@parallax/shared";
import { Check, Copy, Plus, Search, Trash2, X } from "lucide-react";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { ConfirmDialog } from "../shared/ConfirmDialog.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  StageHeader,
} from "../shared/Primitives.tsx";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import {
  type PresetMutationResult,
  estimatePromptTokens,
} from "./usePresets.ts";

export interface PresetListViewProps {
  readonly presets: readonly PromptPresetDto[];
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly initialQuery: string;
  readonly onQueryChange: (query: string) => void;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number) => void;
  readonly onRetry: () => void;
  readonly onCreatePreset: () => void;
  readonly onOpenPreset: (presetId: string) => void;
  readonly onActivatePreset: (preset: PromptPresetDto) => Promise<boolean>;
  readonly onDuplicatePreset: (
    preset: PromptPresetDto,
  ) => Promise<PresetMutationResult>;
  readonly onDeletePreset: (id: string, name?: string) => Promise<boolean>;
}

export function PresetListView({
  presets,
  isInitialLoading,
  isError,
  errorMessage,
  initialQuery,
  onQueryChange,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onCreatePreset,
  onOpenPreset,
  onActivatePreset,
  onDuplicatePreset,
  onDeletePreset,
}: PresetListViewProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<PromptPresetDto | null>(
    null,
  );
  const [deleteBusy, setDeleteBusy] = useState(false);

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

  const normalizedQuery = search.debouncedValue.trim().toLowerCase();

  const filtered = useMemo(() => {
    const sorted = [...presets].sort((a, b) => {
      if (a.isDefault !== b.isDefault) {
        return a.isDefault ? -1 : 1;
      }
      return b.updatedAtMs - a.updatedAtMs;
    });
    if (!normalizedQuery) {
      return sorted;
    }
    return sorted.filter(
      (preset) =>
        preset.name.toLowerCase().includes(normalizedQuery) ||
        preset.blocks.some(
          (block) =>
            block.name.toLowerCase().includes(normalizedQuery) ||
            block.content.toLowerCase().includes(normalizedQuery),
        ),
    );
  }, [normalizedQuery, presets]);

  const isLastPreset = presets.length <= 1;

  return (
    <div
      data-testid="preset-list-view"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-oa-title leading-[1.3] font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
              提示词预设
            </h1>
            <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
              {String(presets.length)}
            </span>
          </div>
        }
        right={
          <OaButton
            variant="primary"
            size="sm"
            data-testid="preset-create-btn"
            onClick={onCreatePreset}
          >
            <Plus className="size-3.5" aria-hidden="true" />
            <span>新建预设</span>
          </OaButton>
        }
      />

      <div
        ref={scrollRef}
        onScroll={(e) => onScrollTopChange(e.currentTarget.scrollTop)}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col">
          <div className="mb-5">
            <label className="flex items-center gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <Search
                className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                data-testid="preset-search-input"
                value={search.inputValue}
                aria-label="搜索提示词预设"
                placeholder="搜索预设名称、段落标题或指令正文…"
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

          {isInitialLoading && presets.length === 0 ? (
            <div className="space-y-3 py-4" aria-label="正在加载提示词预设">
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-full" />
            </div>
          ) : isError && presets.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载提示词预设失败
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
          ) : presets.length === 0 ? (
            <div className="relative flex flex-col items-center justify-center py-20 text-center">
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <CassiniArcs />
              </div>
              <div className="relative z-[var(--oa-z-base)] max-w-sm">
                <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                  暂无提示词预设
                </p>
                <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                  创建第一套提示词编排模板，灵活调整系统指令与注入顺序。
                </p>
                <div className="mt-6">
                  <OaButton variant="primary" onClick={onCreatePreset}>
                    <Plus className="size-3.5" aria-hidden="true" />
                    <span>新建预设</span>
                  </OaButton>
                </div>
              </div>
            </div>
          ) : filtered.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                没有匹配「{search.debouncedValue.trim()}」的预设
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
            <ul aria-label="提示词预设列表" className="divide-y divide-[var(--oa-rule)]">
              {filtered.map((preset) => {
                const enabledCount = preset.blocks.filter((b) => b.enabled).length;
                const staticTokens = preset.blocks
                  .filter((b) => b.enabled)
                  .reduce((acc, b) => acc + estimatePromptTokens(b.content), 0);
                const isRowBusy = busyId === preset.id;
                return (
                  <li
                    key={preset.id}
                    data-testid={`preset-row-${preset.id}`}
                    className="group -mx-3.5 flex flex-wrap items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3.5 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)]"
                  >
                    <button
                      type="button"
                      data-testid={`preset-open-${preset.id}`}
                      onClick={() => onOpenPreset(preset.id)}
                      className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                          {preset.name}
                        </span>
                        {preset.isDefault ? (
                          <OaBadge tone="gold">启用中</OaBadge>
                        ) : null}
                        {preset.antiGodmoddingDefault ? (
                          <OaBadge tone="neutral">防抢戏默认</OaBadge>
                        ) : null}
                      </div>
                      <div className="oa-tnum mt-1 flex flex-wrap items-center gap-x-2 text-oa-meta text-[var(--oa-ink-3)]">
                        <span>
                          {String(enabledCount)} / {String(preset.blocks.length)}{" "}
                          段启用
                        </span>
                        <span>· 静态指令约 {String(staticTokens)} Token</span>
                      </div>
                    </button>

                    {/* Sibling actions (never nested inside row button) */}
                    <div className="flex shrink-0 items-center gap-1.5">
                      {preset.isDefault ? (
                        <span className="inline-flex h-8 items-center gap-1 rounded-full border border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] px-3 text-oa-meta text-[var(--oa-gold)]">
                          <Check className="size-3.5" aria-hidden="true" />
                          <span>启用中</span>
                        </span>
                      ) : (
                        <OaButton
                          variant="secondary"
                          size="sm"
                          disabled={isRowBusy}
                          data-testid={`preset-activate-${preset.id}`}
                          onClick={async () => {
                            setBusyId(preset.id);
                            try {
                              await onActivatePreset(preset);
                            } finally {
                              setBusyId(null);
                            }
                          }}
                        >
                          启用
                        </OaButton>
                      )}

                      <ActionTooltip
                        tooltip="复制一份新预设"
                        aria-label={`复制预设「${preset.name}」`}
                        disabled={isRowBusy}
                        data-testid={`preset-duplicate-${preset.id}`}
                        onClick={async () => {
                          setBusyId(preset.id);
                          try {
                            await onDuplicatePreset(preset);
                          } finally {
                            setBusyId(null);
                          }
                        }}
                        className="oa-touch-target inline-flex size-8 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)] disabled:opacity-40"
                      >
                        <Copy className="size-3.5" aria-hidden="true" />
                      </ActionTooltip>

                      <ActionTooltip
                        tooltip="删除此预设"
                        disabled={isLastPreset || isRowBusy}
                        disabledReason="至少需保留 1 套提示词预设"
                        aria-label={`删除预设「${preset.name}」`}
                        data-testid={`preset-delete-${preset.id}`}
                        onClick={() => setPendingDelete(preset)}
                        className="oa-touch-target inline-flex size-8 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-danger-soft)] hover:text-[var(--oa-danger)] disabled:cursor-not-allowed disabled:opacity-35 aria-disabled:cursor-not-allowed aria-disabled:opacity-35 aria-disabled:hover:bg-transparent aria-disabled:hover:text-[var(--oa-ink-3)]"
                      >
                        <Trash2 className="size-3.5" aria-hidden="true" />
                      </ActionTooltip>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      <ConfirmDialog
        open={pendingDelete !== null}
        onOpenChange={(open) => {
          if (!open && !deleteBusy) {
            setPendingDelete(null);
          }
        }}
        title={
          pendingDelete ? `删除预设「${pendingDelete.name}」？` : "删除预设？"
        }
        description={
          pendingDelete?.isDefault
            ? "该预设当前处于启用状态，删除后系统将自动切回另一套可用预设，且无法撤销。"
            : "将永久移除该套提示词预设及其全部段落，无法撤销。"
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        tone="danger"
        busy={deleteBusy}
        testId="delete-preset-dialog"
        onConfirm={async () => {
          if (!pendingDelete) {
            return;
          }
          setDeleteBusy(true);
          const ok = await onDeletePreset(pendingDelete.id, pendingDelete.name);
          setDeleteBusy(false);
          if (ok) {
            setPendingDelete(null);
          }
        }}
      />
    </div>
  );
}
