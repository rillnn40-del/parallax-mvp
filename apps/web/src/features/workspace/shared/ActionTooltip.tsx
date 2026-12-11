import { Button } from "@base-ui/react/button";
import { Tooltip } from "@base-ui/react/tooltip";
import type { ComponentPropsWithoutRef, ReactNode } from "react";

export interface ActionTooltipProviderProps {
  readonly delay?: number;
  readonly closeDelay?: number;
  readonly children: ReactNode;
}

export function ActionTooltipProvider({
  delay = 260,
  closeDelay = 0,
  children,
}: ActionTooltipProviderProps) {
  return (
    <Tooltip.Provider delay={delay} closeDelay={closeDelay}>
      {children}
    </Tooltip.Provider>
  );
}

export interface ActionTooltipProps
  extends Omit<ComponentPropsWithoutRef<"button">, "color"> {
  readonly tooltip?: string;
  readonly disabledReason?: string;
  readonly side?: "top" | "bottom" | "left" | "right";
  readonly sideOffset?: number;
  readonly children: ReactNode;
}

/**
 * Accessible button wrapping Base UI `Button` + `Tooltip` with `focusableWhenDisabled`
 * so disabled reasons remain reachable via keyboard Tab.
 */
export function ActionTooltip({
  tooltip,
  disabledReason,
  disabled = false,
  type = "button",
  side = "top",
  sideOffset = 6,
  className,
  onClick,
  children,
  ...rest
}: ActionTooltipProps) {
  const effectiveReason = disabled ? disabledReason : undefined;
  const popupText = effectiveReason ?? tooltip;
  const hasPopup = Boolean(popupText && popupText.trim().length > 0);

  if (!hasPopup) {
    return (
      <Button
        type={type}
        disabled={disabled}
        data-oa-action-tooltip=""
        onClick={onClick}
        className={className}
        {...rest}
      >
        {children}
      </Button>
    );
  }

  return (
    <Tooltip.Root>
      <Tooltip.Trigger
        render={
          <Button
            type={type}
            disabled={disabled}
            focusableWhenDisabled={Boolean(effectiveReason)}
            aria-description={effectiveReason}
            data-oa-action-tooltip=""
            onClick={onClick}
            className={className}
            {...rest}
          />
        }
      >
        {children}
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Positioner
          side={side}
          sideOffset={sideOffset}
          className="pointer-events-none z-[var(--oa-z-popover)]"
        >
          <Tooltip.Popup
            role="tooltip"
            className="oa-tooltip-popup max-w-64 rounded-[var(--oa-r-ctl)] border border-[var(--oa-line)] bg-[var(--oa-lift)] px-2.5 py-1.5 text-oa-micro leading-snug text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)]"
          >
            {popupText}
          </Tooltip.Popup>
        </Tooltip.Positioner>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
