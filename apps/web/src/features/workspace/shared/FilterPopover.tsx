import { Popover } from "@base-ui/react/popover";
import { ListFilter, X } from "lucide-react";
import type { ReactNode } from "react";

export interface FilterPopoverOption<T extends string> {
  readonly value: T;
  readonly label: string;
  readonly count?: number;
  readonly testId?: string;
}

export interface FilterPopoverGroupProps<T extends string> {
  readonly label: string;
  readonly value: T;
  readonly defaultValue: T;
  readonly options: readonly FilterPopoverOption<T>[];
  readonly onChange: (next: T) => void;
}

/** Uniform option cluster used inside `FilterPopover` (gold lights up only on active narrowing filters). */
export function FilterPopoverGroup<T extends string>({
  label,
  value,
  defaultValue,
  options,
  onChange,
}: FilterPopoverGroupProps<T>) {
  return (
    <fieldset className="space-y-2">
      <legend className="text-oa-micro text-[var(--oa-ink-3)]">{label}</legend>
      <div className="flex flex-wrap gap-1.5">
        {options.map((opt) => {
          const selected = opt.value === value;
          const isNarrowing = selected && opt.value !== defaultValue;
          const isEmpty = !selected && opt.count === 0;
          return (
            <button
              key={opt.value}
              type="button"
              data-testid={opt.testId}
              aria-pressed={selected}
              onClick={() => onChange(opt.value)}
              className={`inline-flex h-7 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2.5 text-oa-meta transition-[background-color,color,opacity] duration-[120ms] ${
                isNarrowing
                  ? "bg-[var(--oa-gold-soft)] font-medium text-[var(--oa-gold)]"
                  : selected
                    ? "bg-[var(--oa-fill-strong)] font-medium text-[var(--oa-ink-1)]"
                    : "bg-[var(--oa-fill-soft)] text-[var(--oa-ink-2)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              } ${isEmpty ? "opacity-50" : ""}`}
            >
              <span>{opt.label}</span>
              {opt.count !== undefined ? (
                <span className="oa-tnum font-mono text-oa-micro opacity-75">
                  {String(opt.count)}
                </span>
              ) : null}
            </button>
          );
        })}
      </div>
    </fieldset>
  );
}

export interface FilterPopoverProps {
  readonly activeCount: number;
  readonly onReset: () => void;
  readonly ariaLabel?: string;
  readonly triggerTestId?: string;
  readonly popupTestId?: string;
  readonly resetTestId?: string;
  readonly children: ReactNode;
  readonly footer?: ReactNode;
}

/** Anchored non-modal dark-surface filter popover paired beside a search input. */
export function FilterPopover({
  activeCount,
  onReset,
  ariaLabel = "打开筛选选项",
  triggerTestId,
  popupTestId,
  resetTestId,
  children,
  footer,
}: FilterPopoverProps) {
  const hasActive = activeCount > 0;
  return (
    <Popover.Root modal={false}>
      <Popover.Trigger
        type="button"
        aria-label={hasActive ? `${ariaLabel}（已启用 ${String(activeCount)} 项）` : ariaLabel}
        data-testid={triggerTestId}
        className={`inline-flex min-h-[38px] shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-[var(--oa-r-card)] border px-3.5 text-oa-ctl whitespace-nowrap transition-[background-color,border-color,color] duration-[140ms] focus-visible:outline-none ${
          hasActive
            ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] font-medium text-[var(--oa-gold)]"
            : "border-[var(--oa-line-soft)] bg-[var(--oa-field)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)] data-[popup-open]:border-[var(--oa-line-hover)] data-[popup-open]:bg-[var(--oa-field-focus)] data-[popup-open]:text-[var(--oa-ink-1)]"
        }`}
      >
        <ListFilter className="size-3.5 shrink-0" aria-hidden="true" />
        <span>筛选</span>
        {hasActive ? (
          <span
            data-testid={triggerTestId ? `${triggerTestId}-count` : undefined}
            className="oa-tnum font-mono text-oa-micro"
          >
            {String(activeCount)}
          </span>
        ) : null}
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner
          side="bottom"
          align="end"
          sideOffset={6}
          className="z-[var(--oa-z-popover)] w-[min(19rem,calc(100vw-2.5rem))]"
        >
          <Popover.Popup
            data-testid={popupTestId}
            className="oa-menu-popup rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-3.5 shadow-[var(--oa-shadow-float)] focus:outline-none"
          >
            <div className="mb-3 flex items-center justify-between gap-2">
              <Popover.Title className="text-oa-ctl font-medium text-[var(--oa-ink-1)]">
                筛选
              </Popover.Title>
              <button
                type="button"
                disabled={!hasActive}
                data-testid={resetTestId}
                onClick={onReset}
                className="rounded-[var(--oa-r-in)] px-1.5 py-0.5 text-oa-micro text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:bg-transparent disabled:hover:text-[var(--oa-ink-3)]"
              >
                重置
              </button>
            </div>
            <div className="space-y-3.5">{children}</div>
            {footer ? (
              <div className="mt-3.5 border-t border-[var(--oa-rule)] pt-3">
                {footer}
              </div>
            ) : null}
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  );
}

export interface ActiveFilterChip {
  readonly key: string;
  readonly label: string;
  readonly onRemove: () => void;
  readonly testId?: string;
}

export interface ActiveFilterStripProps {
  readonly chips: readonly ActiveFilterChip[];
  readonly summary?: string;
  readonly onClear: () => void;
  readonly clearTestId?: string;
}

/** Compact removable summary strip mounted strictly while at least one filter is active. */
export function ActiveFilterStrip({
  chips,
  summary,
  onClear,
  clearTestId,
}: ActiveFilterStripProps) {
  if (chips.length === 0) {
    return null;
  }
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-oa-micro">
      {chips.map((chip) => (
        <button
          key={chip.key}
          type="button"
          data-testid={chip.testId}
          aria-label={`移除筛选：${chip.label}`}
          onClick={chip.onRemove}
          className="inline-flex h-6 items-center gap-1 rounded-[var(--oa-r-ctl)] bg-[var(--oa-gold-soft)] px-2 text-[var(--oa-gold)] transition-opacity duration-[120ms] hover:opacity-85"
        >
          <span>{chip.label}</span>
          <X className="size-3" aria-hidden="true" />
        </button>
      ))}
      {summary ? (
        <span className="oa-tnum pl-1 text-[var(--oa-ink-3)]">{summary}</span>
      ) : null}
      <button
        type="button"
        data-testid={clearTestId}
        onClick={onClear}
        className="ml-auto rounded-[var(--oa-r-in)] px-1.5 py-0.5 text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
      >
        清空
      </button>
    </div>
  );
}
