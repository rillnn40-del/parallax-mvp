import { AlertDialog } from "@base-ui/react/alert-dialog";
import { OaButton } from "./Primitives.tsx";

export interface ConfirmDialogProps {
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly title: string;
  readonly description: string;
  readonly confirmLabel: string;
  readonly cancelLabel?: string;
  /** Optional middle action (e.g. dirty leave guard: discard changes). */
  readonly secondaryLabel?: string;
  readonly onSecondary?: () => void;
  readonly onConfirm: () => void | Promise<void>;
  readonly tone?: "default" | "danger";
  readonly busy?: boolean;
  readonly testId?: string;
}

/**
 * Interruptive confirmation built on Base UI `AlertDialog`.
 * Restricted to <30s destructive, time-loop, or unsaved-form leave confirmations.
 */
export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel,
  cancelLabel = "取消",
  secondaryLabel,
  onSecondary,
  onConfirm,
  tone = "default",
  busy = false,
  testId,
}: ConfirmDialogProps) {
  return (
    <AlertDialog.Root open={open} onOpenChange={onOpenChange}>
      <AlertDialog.Portal>
        <AlertDialog.Backdrop className="oa-dialog-backdrop fixed inset-0 z-[var(--oa-z-dialog)] bg-[var(--oa-scrim)]" />
        <AlertDialog.Popup
          data-testid={testId}
          className="oa-dialog-popup fixed top-1/2 left-1/2 z-[var(--oa-z-dialog)] w-[calc(100vw-2rem)] max-w-md -translate-x-1/2 -translate-y-1/2 rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-5 text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none"
        >
          <AlertDialog.Title className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
            {title}
          </AlertDialog.Title>
          <AlertDialog.Description className="mt-2 text-oa-ctl leading-relaxed text-[var(--oa-ink-2)]">
            {description}
          </AlertDialog.Description>
          <div className="mt-5 flex flex-wrap items-center justify-end gap-2">
            <AlertDialog.Close
              render={
                <OaButton variant="ghost" size="md" disabled={busy}>
                  {cancelLabel}
                </OaButton>
              }
            />
            {secondaryLabel && onSecondary ? (
              <OaButton
                variant="secondary"
                size="md"
                disabled={busy}
                onClick={() => {
                  onSecondary();
                }}
              >
                {secondaryLabel}
              </OaButton>
            ) : null}
            <OaButton
              variant={tone === "danger" ? "danger" : "primary"}
              size="md"
              disabled={busy}
              onClick={() => {
                void onConfirm();
              }}
            >
              {busy ? "处理中…" : confirmLabel}
            </OaButton>
          </div>
        </AlertDialog.Popup>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  );
}
