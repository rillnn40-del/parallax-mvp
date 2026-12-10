import type {
  CharacterDto,
  PromptPresetDto,
  UserPersonaDto,
} from "@parallax/shared";
import { Search, X } from "lucide-react";
import type { KeyboardEvent } from "react";
import type { useImeGuard } from "./useImeGuard.ts";

export type SearchScope = "all" | "title" | "content";
export type SearchScopeParam = "title" | "content";

export const SEARCH_SCOPE_LABELS: Readonly<Record<SearchScope, string>> = {
  all: "全部",
  title: "标题",
  content: "内容",
};

const SEARCH_SCOPE_OPTIONS: ReadonlyArray<{
  readonly value: SearchScope;
  readonly label: string;
}> = [
  { value: "all", label: SEARCH_SCOPE_LABELS.all },
  { value: "title", label: SEARCH_SCOPE_LABELS.title },
  { value: "content", label: SEARCH_SCOPE_LABELS.content },
];

export function parseSearchScope(raw: unknown): SearchScope {
  if (raw === "title" || raw === "content") {
    return raw;
  }
  return "all";
}

export function toSearchScopeParam(
  scope: SearchScope,
): SearchScopeParam | undefined {
  return scope === "all" ? undefined : scope;
}

export function matchesCharacterQuery(
  character: CharacterDto,
  normalizedQuery: string,
  scope: SearchScope = "all",
): boolean {
  if (!normalizedQuery) {
    return true;
  }
  const matchTitle = () =>
    character.name.toLowerCase().includes(normalizedQuery);
  const matchContent = () =>
    character.description.toLowerCase().includes(normalizedQuery) ||
    character.personality.toLowerCase().includes(normalizedQuery) ||
    character.scenario.toLowerCase().includes(normalizedQuery) ||
    character.firstMes.toLowerCase().includes(normalizedQuery) ||
    character.alternateGreetings.some((g) =>
      g.toLowerCase().includes(normalizedQuery),
    ) ||
    character.mesExample.toLowerCase().includes(normalizedQuery) ||
    character.creatorNotes.toLowerCase().includes(normalizedQuery) ||
    character.systemPrompt.toLowerCase().includes(normalizedQuery) ||
    character.postHistoryInstructions.toLowerCase().includes(normalizedQuery) ||
    character.creator.toLowerCase().includes(normalizedQuery) ||
    character.tags.some((t) => t.toLowerCase().includes(normalizedQuery));

  switch (scope) {
    case "title":
      return matchTitle();
    case "content":
      return matchContent();
    case "all":
      return matchTitle() || matchContent();
  }
}

export function matchesPersonaQuery(
  persona: UserPersonaDto,
  normalizedQuery: string,
  scope: SearchScope = "all",
): boolean {
  if (!normalizedQuery) {
    return true;
  }
  const matchTitle = () => persona.name.toLowerCase().includes(normalizedQuery);
  const matchContent = () =>
    persona.description.toLowerCase().includes(normalizedQuery);

  switch (scope) {
    case "title":
      return matchTitle();
    case "content":
      return matchContent();
    case "all":
      return matchTitle() || matchContent();
  }
}

export function matchesPresetQuery(
  preset: PromptPresetDto,
  normalizedQuery: string,
  scope: SearchScope = "all",
): boolean {
  if (!normalizedQuery) {
    return true;
  }
  const matchTitle = () =>
    preset.name.toLowerCase().includes(normalizedQuery) ||
    preset.blocks.some((block) =>
      block.name.toLowerCase().includes(normalizedQuery),
    );
  const matchContent = () =>
    preset.blocks.some((block) =>
      block.content.toLowerCase().includes(normalizedQuery),
    );

  switch (scope) {
    case "title":
      return matchTitle();
    case "content":
      return matchContent();
    case "all":
      return matchTitle() || matchContent();
  }
}

export function formatScopedEmptySearchText(
  noun: string,
  trimmedQuery: string,
  scope: SearchScope,
): string {
  if (!trimmedQuery) {
    return `没有符合当前筛选条件的${noun}`;
  }
  if (scope === "all") {
    return `没有匹配「${trimmedQuery}」的${noun}`;
  }
  return `在${SEARCH_SCOPE_LABELS[scope]}中没有匹配「${trimmedQuery}」的${noun}`;
}

export interface ScopedSearchInputProps {
  readonly value: string;
  readonly onValueChange: (next: string) => void;
  readonly onClear: () => void;
  readonly scope: SearchScope;
  readonly onScopeChange: (next: SearchScope) => void;
  readonly ime: ReturnType<typeof useImeGuard>;
  readonly ariaLabel: string;
  readonly clearAriaLabel?: string;
  readonly scopeAriaLabel?: string;
  readonly placeholder: string;
  readonly inputTestId?: string;
  readonly scopeTestIdPrefix?: string;
  readonly compact?: boolean;
  readonly className?: string;
}

/** IME-safe search bar with an inline trailing `全部 | 标题 | 内容` scope switch. */
export function ScopedSearchInput({
  value,
  onValueChange,
  onClear,
  scope,
  onScopeChange,
  ime,
  ariaLabel,
  clearAriaLabel = "清空搜索",
  scopeAriaLabel = "搜索范围",
  placeholder,
  inputTestId,
  scopeTestIdPrefix,
  compact = false,
  className = "",
}: ScopedSearchInputProps) {
  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (ime.isConfirmBlocked(event)) {
      if (event.key === "Escape" || event.key === "Enter") {
        event.stopPropagation();
      }
      return;
    }
    if (event.key === "Escape" && value.length > 0) {
      event.preventDefault();
      event.stopPropagation();
      onClear();
    }
  };

  return (
    <div
      className={`flex items-center border border-[var(--oa-line-soft)] bg-[var(--oa-field)] transition-[border-color,background-color] duration-[140ms] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)] ${
        compact
          ? "gap-1.5 rounded-[var(--oa-r-ctl)] py-1 pr-1 pl-2.5"
          : "min-w-[220px] flex-1 gap-2 rounded-[var(--oa-r-card)] py-1.5 pr-1.5 pl-3.5"
      } ${className}`}
    >
      <Search
        className={`shrink-0 text-[var(--oa-ink-3)] ${compact ? "size-3.5" : "size-4"}`}
        aria-hidden="true"
      />
      <input
        type="text"
        data-testid={inputTestId}
        value={value}
        aria-label={ariaLabel}
        placeholder={placeholder}
        onChange={(event) => onValueChange(event.target.value)}
        {...ime.compositionProps}
        onKeyDown={handleKeyDown}
        className={`min-w-0 flex-1 bg-transparent text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none ${
          compact ? "py-0 text-oa-meta" : "py-0.5 text-oa-body"
        }`}
      />
      {value.length > 0 ? (
        <button
          type="button"
          aria-label={clearAriaLabel}
          onClick={onClear}
          className={`inline-flex shrink-0 items-center justify-center rounded-full text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] ${
            compact ? "size-4" : "size-5"
          }`}
        >
          <X className={compact ? "size-3" : "size-3.5"} aria-hidden="true" />
        </button>
      ) : null}
      <div
        role="group"
        aria-label={scopeAriaLabel}
        className="inline-flex shrink-0 items-center gap-0.5 rounded-[var(--oa-r-ctl)] bg-[var(--oa-fill-soft)] p-0.5"
      >
        {SEARCH_SCOPE_OPTIONS.map((option) => {
          const active = scope === option.value;
          return (
            <button
              key={option.value}
              type="button"
              data-testid={
                scopeTestIdPrefix
                  ? `${scopeTestIdPrefix}-${option.value}`
                  : undefined
              }
              aria-pressed={active}
              onClick={() => {
                if (!active) {
                  onScopeChange(option.value);
                }
              }}
              className={`whitespace-nowrap rounded-[var(--oa-r-in)] text-oa-micro transition-[background-color,color] duration-[120ms] ${
                compact ? "px-1.5 py-0.5" : "px-2 py-1"
              } ${
                active
                  ? "bg-[var(--oa-fill)] font-medium text-[var(--oa-ink-1)]"
                  : "text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
              }`}
            >
              {option.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
