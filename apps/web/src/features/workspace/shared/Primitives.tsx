import { Select } from "@base-ui/react/select";
import { Switch } from "@base-ui/react/switch";
import { Check, ChevronDown } from "lucide-react";
import type {
  ComponentPropsWithRef,
  ComponentPropsWithoutRef,
  ReactNode,
} from "react";

export type OaButtonVariant = "primary" | "secondary" | "ghost" | "danger";
export type OaButtonSize = "sm" | "md" | "icon";

export interface OaButtonProps
  extends Omit<ComponentPropsWithoutRef<"button">, "color"> {
  readonly variant?: OaButtonVariant;
  readonly size?: OaButtonSize;
  readonly active?: boolean;
}

const VARIANT_CLASSES: Readonly<Record<OaButtonVariant, string>> = {
  primary:
    "rounded-full bg-[var(--oa-btn-bg)] text-[var(--oa-btn-fg)] font-medium hover:bg-[var(--oa-btn-bg-hover)] disabled:opacity-40",
  secondary:
    "rounded-full border border-[var(--oa-line)] bg-transparent text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] disabled:opacity-40",
  ghost:
    "rounded-[var(--oa-r-ctl)] bg-transparent text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] disabled:opacity-40",
  danger:
    "rounded-full border border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] text-[var(--oa-danger)] font-medium hover:bg-[rgba(219,134,140,0.18)] disabled:opacity-40",
};

const SIZE_CLASSES: Readonly<Record<OaButtonSize, string>> = {
  sm: "h-8 px-3 text-oa-meta gap-1.5",
  md: "h-9 px-4 text-oa-ctl gap-1.5",
  icon: "size-8 p-0 justify-center",
};

export function OaButton({
  variant = "secondary",
  size = "md",
  active = false,
  type = "button",
  className = "",
  ...rest
}: OaButtonProps) {
  const activeClass =
    active && variant === "secondary"
      ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
      : active && variant === "ghost"
        ? "bg-[var(--oa-fill)] text-[var(--oa-ink-1)]"
        : "";

  return (
    <button
      type={type}
      className={`inline-flex shrink-0 items-center transition-[background-color,color,border-color,transform] duration-[120ms] ease-[var(--motion-ease-default)] active:scale-[0.97] disabled:cursor-not-allowed disabled:active:scale-100 ${VARIANT_CLASSES[variant]} ${SIZE_CLASSES[size]} ${activeClass} ${className}`}
      {...rest}
    />
  );
}

export interface SegmentedOption<T extends string> {
  readonly value: T;
  readonly label: string;
  readonly liveDot?: boolean;
  readonly pulseDot?: boolean;
  readonly title?: string;
  readonly testId?: string;
  readonly disabled?: boolean;
}

export interface SegmentedControlProps<T extends string> {
  readonly value: T;
  readonly options: readonly SegmentedOption<T>[];
  readonly onChange: (next: T) => void;
  readonly ariaLabel: string;
  readonly fullWidth?: boolean;
  readonly compact?: boolean;
  readonly className?: string;
}

/** Concentric segmented switcher (8px track / 6px tab item). */
export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
  fullWidth = false,
  compact = false,
  className = "",
}: SegmentedControlProps<T>) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-grid items-center gap-0.5 rounded-[var(--oa-r-ctl)] bg-[var(--oa-fill-soft)] p-0.5 ${
        fullWidth ? "w-full" : ""
      } ${className}`}
      style={{
        gridTemplateColumns: `repeat(${String(options.length)}, minmax(0, 1fr))`,
      }}
    >
      {options.map((opt) => {
        const selected = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            data-testid={opt.testId}
            title={opt.title}
            aria-selected={selected}
            disabled={opt.disabled}
            onClick={() => {
              if (!selected) {
                onChange(opt.value);
              }
            }}
            className={`inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-[var(--oa-r-in)] transition-[background-color,color] duration-[140ms] ease-[var(--motion-ease-default)] disabled:cursor-not-allowed disabled:opacity-40 ${
              compact ? "px-3 py-1 text-oa-ctl" : "px-3 py-1.5 text-oa-ctl"
            } ${
              selected
                ? "bg-[var(--oa-fill)] font-medium text-[var(--oa-ink-1)]"
                : "text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
            }`}
          >
            {opt.pulseDot ? (
              <span
                aria-hidden="true"
                className="oa-pulse-dot size-[5px] shrink-0 rounded-full bg-[var(--oa-cyan)]"
              />
            ) : opt.liveDot ? (
              <span
                aria-hidden="true"
                className={`size-1.5 shrink-0 rounded-full ${
                  selected
                    ? "bg-[var(--oa-cyan)] shadow-[0_0_0_3px_var(--oa-cyan-soft)]"
                    : "bg-[var(--oa-ink-4)]"
                }`}
              />
            ) : null}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}

export interface StageHeaderProps {
  readonly left: ReactNode;
  readonly center?: ReactNode;
  readonly right?: ReactNode;
  /** Keeps the right slot mounted with `visibility: hidden` so the center never shifts. */
  readonly hideRight?: boolean;
  readonly wide?: boolean;
  readonly className?: string;
}

/** Three-slot fixed grid stage header (`minmax(0, 1fr) auto minmax(0, 1fr)`). */
export function StageHeader({
  left,
  center,
  right,
  hideRight = false,
  wide = false,
  className = "",
}: StageHeaderProps) {
  return (
    <header
      data-wide={wide ? "true" : undefined}
      className={`oa-stage-header shrink-0 px-5 pt-4 pb-3 sm:px-8 ${className}`}
      style={{ paddingTop: "max(16px, env(safe-area-inset-top))" }}
    >
      <div
        className={`oa-optical-col ${wide ? "oa-col-wide" : "oa-col"} grid min-h-[38px] items-center gap-3`}
        style={{
          gridTemplateColumns: center
            ? "minmax(0, 1fr) auto minmax(0, 1fr)"
            : "minmax(0, 1fr) auto",
        }}
      >
        <div className="flex min-w-0 items-center gap-2.5">{left}</div>
        {center ? (
          <div className="flex items-center justify-center">{center}</div>
        ) : null}
        <div
          aria-hidden={hideRight || undefined}
          className={`flex items-center justify-end gap-2 ${
            hideRight ? "invisible pointer-events-none select-none" : ""
          }`}
        >
          {right}
        </div>
      </div>
    </header>
  );
}

export function OaInput({
  className = "",
  ...rest
}: ComponentPropsWithRef<"input">) {
  return (
    <input
      className={`w-full rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2 text-oa-body text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] transition-[border-color,background-color] duration-[140ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-line)] focus:border-[var(--oa-line-hover)] focus:bg-[var(--oa-field-focus)] focus:outline-none focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-45 ${className}`}
      {...rest}
    />
  );
}

export function OaTextarea({
  className = "",
  ...rest
}: ComponentPropsWithRef<"textarea">) {
  return (
    <textarea
      className={`w-full rounded-[var(--oa-r-panel)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3.5 py-2.5 text-oa-body leading-relaxed text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] transition-[border-color,background-color] duration-[140ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-line)] focus:border-[var(--oa-line-hover)] focus:bg-[var(--oa-field-focus)] focus:outline-none focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-45 ${className}`}
      {...rest}
    />
  );
}

export type OaBadgeTone = "neutral" | "gold" | "cyan" | "ok" | "warn" | "danger";

const BADGE_CLASSES: Readonly<Record<OaBadgeTone, string>> = {
  neutral: "bg-[var(--oa-fill)] text-[var(--oa-ink-2)]",
  gold: "bg-[var(--oa-gold-soft)] text-[var(--oa-gold)] border border-[var(--oa-gold-line)]",
  cyan: "bg-[var(--oa-cyan-soft)] text-[var(--oa-cyan)] border border-[var(--oa-cyan-line)]",
  ok: "bg-[var(--oa-ok-soft)] text-[var(--oa-ok)]",
  warn: "bg-[var(--oa-warn-soft)] text-[var(--oa-warn)] border border-[var(--oa-warn-line)]",
  danger:
    "bg-[var(--oa-danger-soft)] text-[var(--oa-danger)] border border-[var(--oa-danger-line)]",
};

export function OaBadge({
  tone = "neutral",
  className = "",
  children,
}: {
  readonly tone?: OaBadgeTone;
  readonly className?: string;
  readonly children: ReactNode;
}) {
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-0.5 text-oa-meta font-medium ${BADGE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function OaKbd({
  tone = "neutral",
  className = "",
  children,
}: {
  readonly tone?: "neutral" | "inverted";
  readonly className?: string;
  readonly children: ReactNode;
}) {
  return (
    <kbd
      className={`inline-flex shrink-0 items-center rounded-[var(--oa-r-in)] border px-1.5 py-0.5 font-mono text-[11px] leading-none ${
        tone === "inverted"
          ? "border-current/25 opacity-75"
          : "border-[var(--oa-line-soft)] bg-[var(--oa-fill-soft)] text-[var(--oa-ink-3)]"
      } ${className}`}
    >
      {children}
    </kbd>
  );
}

export function DelayedSkeleton({
  className = "h-4 w-full",
}: {
  readonly className?: string;
}) {
  return (
    <div
      data-skeleton="true"
      aria-hidden="true"
      className={`oa-skeleton ${className}`}
    />
  );
}

export interface OaSwitchProps {
  readonly id?: string;
  readonly checked: boolean;
  readonly onCheckedChange: (checked: boolean) => void;
  readonly disabled?: boolean;
  readonly ariaLabel?: string;
  readonly testId?: string;
}

/** 34x20px Observatory Almanac pill switch backed by Base UI `Switch`. */
export function OaSwitch({
  id,
  checked,
  onCheckedChange,
  disabled = false,
  ariaLabel,
  testId,
}: OaSwitchProps) {
  return (
    <Switch.Root
      id={id}
      data-testid={testId}
      aria-label={ariaLabel}
      checked={checked}
      disabled={disabled}
      onCheckedChange={onCheckedChange}
      className="group relative inline-flex h-5 w-[34px] shrink-0 cursor-pointer items-center rounded-full border border-[var(--oa-line)] bg-transparent p-0.5 transition-[background-color,border-color] duration-[140ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-line-hover)] data-[checked]:border-[var(--oa-gold-line)] data-[checked]:bg-[var(--oa-gold-soft)] data-[disabled]:cursor-not-allowed data-[disabled]:opacity-40"
    >
      <Switch.Thumb className="pointer-events-none block size-3.5 rounded-full bg-[var(--oa-ink-3)] transition-[transform,background-color] duration-[140ms] ease-[var(--motion-ease-main)] data-[checked]:translate-x-[14px] data-[checked]:bg-[var(--oa-gold)]" />
    </Switch.Root>
  );
}

export interface OaSelectOption {
  readonly value: string;
  readonly label: string;
  readonly hint?: string;
  readonly disabled?: boolean;
}

export interface OaSelectProps {
  readonly id?: string;
  readonly value: string;
  readonly onValueChange: (nextValue: string) => void;
  readonly options: readonly OaSelectOption[];
  /** Secondary fallback option rendered below a subtle divider at the bottom of the popup. */
  readonly footerOption?: OaSelectOption;
  readonly placeholder?: string;
  readonly ariaLabel?: string;
  readonly testId?: string;
  readonly disabled?: boolean;
  readonly className?: string;
}

const SELECT_EMPTY_SENTINEL = "__oa_select_empty__";

function encodeSelectValue(raw: string): string {
  return raw === "" ? SELECT_EMPTY_SENTINEL : raw;
}

function decodeSelectValue(encoded: string): string {
  return encoded === SELECT_EMPTY_SENTINEL ? "" : encoded;
}

/** Observatory Almanac dark-surface select menu backed by Base UI `Select`. */
export function OaSelect({
  id,
  value,
  onValueChange,
  options,
  footerOption,
  placeholder = "请选择",
  ariaLabel,
  testId,
  disabled = false,
  className = "",
}: OaSelectProps) {
  const allOptions = footerOption ? [...options, footerOption] : options;
  const selected = allOptions.find((opt) => opt.value === value) ?? null;
  const rootValue = selected ? encodeSelectValue(selected.value) : null;

  const renderItem = (opt: OaSelectOption, muted = false) => (
    <Select.Item
      key={encodeSelectValue(opt.value)}
      value={encodeSelectValue(opt.value)}
      disabled={opt.disabled}
      className={`flex cursor-pointer items-center justify-between gap-2 rounded-[10px] px-2.5 py-1.5 outline-none select-none data-[disabled]:cursor-not-allowed data-[disabled]:opacity-40 data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)] data-[selected]:text-[var(--oa-ink-1)] ${
        muted ? "text-[var(--oa-ink-3)]" : "text-[var(--oa-ink-2)]"
      }`}
    >
      <span className="flex min-w-0 items-baseline gap-1.5">
        <Select.ItemText className="truncate">{opt.label}</Select.ItemText>
        {opt.hint ? (
          <span className="shrink-0 text-oa-micro text-[var(--oa-ink-3)]">
            {opt.hint}
          </span>
        ) : null}
      </span>
      <Select.ItemIndicator className="shrink-0 text-[var(--oa-gold)]">
        <Check className="size-3.5" aria-hidden="true" />
      </Select.ItemIndicator>
    </Select.Item>
  );

  return (
    <Select.Root
      modal={false}
      value={rootValue}
      disabled={disabled}
      onValueChange={(nextEncoded) => {
        if (nextEncoded === null) {
          return;
        }
        onValueChange(decodeSelectValue(nextEncoded));
      }}
    >
      <Select.Trigger
        id={id}
        data-testid={testId}
        aria-label={ariaLabel}
        className={`inline-flex w-full min-w-0 cursor-pointer items-center justify-between gap-2 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-3 py-2 text-left text-oa-ctl text-[var(--oa-ink-1)] transition-[border-color,background-color] duration-[140ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-line)] focus-visible:border-[var(--oa-line-hover)] focus-visible:bg-[var(--oa-field-focus)] focus-visible:outline-none data-[popup-open]:border-[var(--oa-line-hover)] data-[popup-open]:bg-[var(--oa-field-focus)] disabled:cursor-not-allowed disabled:opacity-45 ${className}`}
      >
        <Select.Value
          className={`min-w-0 truncate ${
            selected ? "text-[var(--oa-ink-1)]" : "text-[var(--oa-ink-3)]"
          }`}
        >
          {selected ? selected.label : placeholder}
        </Select.Value>
        <Select.Icon className="shrink-0 text-[var(--oa-ink-3)]">
          <ChevronDown className="size-3.5" aria-hidden="true" />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Positioner
          side="bottom"
          align="start"
          sideOffset={6}
          alignItemWithTrigger={false}
          className="z-[var(--oa-z-popover)] w-[var(--anchor-width)] min-w-44"
        >
          <Select.Popup className="oa-menu-popup max-h-68 overflow-y-auto rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl shadow-[var(--oa-shadow-float)] focus:outline-none">
            <Select.List>
              {options.map((opt) => renderItem(opt))}
              {footerOption ? (
                <>
                  {options.length > 0 ? (
                    <Select.Separator className="my-1 h-px bg-[var(--oa-rule)]" />
                  ) : null}
                  {renderItem(footerOption, true)}
                </>
              ) : null}
            </Select.List>
          </Select.Popup>
        </Select.Positioner>
      </Select.Portal>
    </Select.Root>
  );
}

export async function copyTextWithFallback(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to legacy textarea copy for non-HTTPS contexts.
    }
  }
  if (typeof document === "undefined") {
    return false;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.top = "-9999px";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  } finally {
    document.body.removeChild(textarea);
  }
  return ok;
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}
