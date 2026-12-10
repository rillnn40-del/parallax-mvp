import { Combobox } from "@base-ui/react/combobox";
import { Check, ChevronDown, Search, X } from "lucide-react";
import { useMemo, useState } from "react";
import { useImeGuard } from "./useImeGuard.ts";

export interface ModelComboboxProps {
  readonly id?: string;
  readonly value: string;
  readonly options: readonly string[];
  readonly onChange: (nextValue: string) => void;
  readonly onCommit?: (nextValue: string) => void;
  readonly placeholder?: string;
  readonly emptyLabel?: string;
  readonly ariaLabel?: string;
  readonly testId?: string;
  readonly disabled?: boolean;
  readonly allowClear?: boolean;
  readonly slotKind?: "chat" | "embedding" | "auto";
  readonly className?: string;
}

type ModelCategoryFilter = "all" | "recommended" | "embedding";

const EMBEDDING_MODEL_RE = /(?:^|[-_/:.])(embed|embedding|bge|e5|gte|rerank|m3e)/i;
const AUX_NON_CHAT_MODEL_RE = /(?:^|[-_/:.])(tts|whisper|transcribe|speech|moderation|dall-e|imagen)/i;

function isEmbeddingModelId(id: string): boolean {
  return EMBEDDING_MODEL_RE.test(id);
}

function isRecommendedForSlot(
  id: string,
  slotKind: "chat" | "embedding" | "auto",
): boolean {
  if (slotKind === "embedding") {
    return isEmbeddingModelId(id);
  }
  if (slotKind === "chat") {
    return !isEmbeddingModelId(id) && !AUX_NON_CHAT_MODEL_RE.test(id);
  }
  return true;
}

function orderOptionsForSlot(
  items: readonly string[],
  slotKind: "chat" | "embedding" | "auto",
): string[] {
  if (slotKind === "auto" || items.length <= 12) {
    return [...items];
  }
  const preferred: string[] = [];
  const rest: string[] = [];
  for (const item of items) {
    if (isRecommendedForSlot(item, slotKind)) {
      preferred.push(item);
    } else {
      rest.push(item);
    }
  }
  return [...preferred, ...rest];
}

function normalizeModelOptions(options: readonly string[]): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const raw of options) {
    const trimmed = raw.trim();
    if (trimmed.length === 0 || seen.has(trimmed)) {
      continue;
    }
    seen.add(trimmed);
    result.push(trimmed);
  }
  return result;
}

/**
 * IME-safe searchable model selector built on Base UI `Combobox`.
 * Handles 100+ probed models without truncation while allowing custom model IDs.
 */
export function ModelCombobox({
  id,
  value,
  options,
  onChange,
  onCommit,
  placeholder = "搜索或输入模型标识",
  emptyLabel = "无匹配探测模型，可直接保留自定义输入",
  ariaLabel = "模型标识",
  testId,
  disabled = false,
  allowClear = false,
  slotKind = "auto",
  className = "",
}: ModelComboboxProps) {
  const [open, setOpen] = useState(false);
  const [filterEnabled, setFilterEnabled] = useState(false);
  const [categoryFilter, setCategoryFilter] =
    useState<ModelCategoryFilter>("all");
  const ime = useImeGuard();

  const uniqueOptions = useMemo(
    () => orderOptionsForSlot(normalizeModelOptions(options), slotKind),
    [options, slotKind],
  );
  const showCategoryChips =
    uniqueOptions.length > 12 &&
    (slotKind === "chat" || slotKind === "embedding") &&
    uniqueOptions.some(isEmbeddingModelId);

  const normalizedQuery = value.trim().toLowerCase();
  const visibleItems = useMemo(() => {
    const byCategory =
      !showCategoryChips || categoryFilter === "all"
        ? uniqueOptions
        : categoryFilter === "embedding"
          ? uniqueOptions.filter(isEmbeddingModelId)
          : uniqueOptions.filter((item) =>
              isRecommendedForSlot(item, slotKind),
            );
    if (!filterEnabled || normalizedQuery.length === 0) {
      return byCategory;
    }
    return byCategory.filter((item) =>
      item.toLowerCase().includes(normalizedQuery),
    );
  }, [
    categoryFilter,
    filterEnabled,
    normalizedQuery,
    showCategoryChips,
    slotKind,
    uniqueOptions,
  ]);

  const commitIfChanged = (candidate: string) => {
    onCommit?.(candidate.trim());
  };

  const selectedValue = uniqueOptions.includes(value) ? value : null;
  const showClear = allowClear && !disabled && value.length > 0;

  return (
    <Combobox.Root<string>
      items={uniqueOptions}
      filteredItems={visibleItems}
      value={selectedValue}
      inputValue={value}
      open={open}
      disabled={disabled}
      openOnInputClick={uniqueOptions.length > 0}
      onOpenChange={(nextOpen, eventDetails) => {
        if (nextOpen && eventDetails.reason === "trigger-press") {
          setFilterEnabled(false);
        }
        if (!nextOpen) {
          setFilterEnabled(false);
        }
        setOpen(nextOpen);
      }}
      onInputValueChange={(nextInput, eventDetails) => {
        if (
          eventDetails.reason === "input-change" ||
          eventDetails.reason === "input-clear" ||
          eventDetails.reason === "clear-press"
        ) {
          setFilterEnabled(true);
          onChange(nextInput);
          if (uniqueOptions.length > 0 && !open) {
            setOpen(true);
          }
        }
      }}
      onValueChange={(nextSelected) => {
        if (nextSelected === null) {
          return;
        }
        setFilterEnabled(false);
        onChange(nextSelected);
        onCommit?.(nextSelected.trim());
        setOpen(false);
      }}
    >
      <div
        className={`relative flex items-center rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)] ${
          disabled ? "opacity-45" : "hover:border-[var(--oa-line)]"
        } ${className}`}
      >
        <Combobox.Input
          id={id}
          data-testid={testId}
          aria-label={ariaLabel}
          placeholder={placeholder}
          autoComplete="off"
          spellCheck={false}
          {...ime.compositionProps}
          onBlur={() => {
            commitIfChanged(value);
          }}
          onKeyDown={(event) => {
            if (ime.isConfirmBlocked(event)) {
              if (event.key === "Escape" || event.key === "Enter") {
                event.stopPropagation();
              }
              return;
            }
            if (event.key === "Enter" && !open) {
              commitIfChanged(value);
            }
          }}
          className="min-w-0 flex-1 bg-transparent py-2 pr-1 pl-3 font-mono text-oa-ctl text-[var(--oa-ink-1)] placeholder:font-sans placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none"
        />
        {showClear ? (
          <button
            type="button"
            aria-label={`清空${ariaLabel}`}
            onClick={() => {
              setFilterEnabled(false);
              onChange("");
              onCommit?.("");
            }}
            className="inline-flex size-7 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
          >
            <X className="size-3.5" aria-hidden="true" />
          </button>
        ) : null}
        {uniqueOptions.length > 0 ? (
          <Combobox.Trigger
            aria-label={`展开${ariaLabel}候选列表`}
            className="mr-1 inline-flex size-7 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
          >
            <ChevronDown
              className={`size-3.5 transition-transform duration-[140ms] ${
                open ? "rotate-180" : "rotate-0"
              }`}
              aria-hidden="true"
            />
          </Combobox.Trigger>
        ) : null}
      </div>

      <Combobox.Portal>
        <Combobox.Positioner
          side="bottom"
          align="start"
          sideOffset={6}
          className="z-[var(--oa-z-popover)] w-[var(--anchor-width)] min-w-60"
        >
          <Combobox.Popup className="oa-combobox-popup overflow-hidden rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)]">
            <div className="flex items-center justify-between px-2.5 py-1.5 text-oa-micro text-[var(--oa-ink-3)]">
              <span className="inline-flex items-center gap-1.5">
                <Search className="size-3.5" aria-hidden="true" />
                <span>模型目录</span>
              </span>
              <span className="oa-tnum font-mono">
                {String(visibleItems.length)} / {String(uniqueOptions.length)}
              </span>
            </div>
            {showCategoryChips ? (
              <div
                className="mb-1 flex items-center gap-1 px-2"
                role="group"
                aria-label="模型类别筛选"
              >
                {(
                  [
                    { id: "all", label: "全部" },
                    {
                      id: "recommended",
                      label: slotKind === "embedding" ? "推荐向量" : "常用对话",
                    },
                    ...(slotKind === "chat"
                      ? [{ id: "embedding" as const, label: "向量" }]
                      : []),
                  ] as const
                ).map((chip) => {
                  const active = categoryFilter === chip.id;
                  return (
                    <button
                      key={chip.id}
                      type="button"
                      aria-pressed={active}
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => setCategoryFilter(chip.id)}
                      className={`rounded-full px-2 py-0.5 text-oa-micro transition-colors duration-[120ms] ${
                        active
                          ? "bg-[var(--oa-fill)] font-medium text-[var(--oa-ink-1)]"
                          : "text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
                      }`}
                    >
                      {chip.label}
                    </button>
                  );
                })}
              </div>
            ) : null}
            <Combobox.List className="max-h-60 overflow-y-auto">
              {(item: string) => (
                <Combobox.Item
                  key={item}
                  value={item}
                  className="flex cursor-pointer items-center justify-between gap-2 rounded-[10px] px-2.5 py-2 font-mono text-oa-meta text-[var(--oa-ink-2)] outline-none select-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)] data-[selected]:text-[var(--oa-ink-1)]"
                >
                  <span className="truncate">{item}</span>
                  <Combobox.ItemIndicator className="shrink-0 text-[var(--oa-gold)]">
                    <Check className="size-3.5" aria-hidden="true" />
                  </Combobox.ItemIndicator>
                </Combobox.Item>
              )}
            </Combobox.List>
            <Combobox.Empty className="px-3 py-3 text-center text-oa-meta text-[var(--oa-ink-3)] empty:hidden">
              {emptyLabel}
            </Combobox.Empty>
          </Combobox.Popup>
        </Combobox.Positioner>
      </Combobox.Portal>
    </Combobox.Root>
  );
}
