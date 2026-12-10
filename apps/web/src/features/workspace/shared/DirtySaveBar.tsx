import { AlertTriangle } from "lucide-react";
import { OaButton } from "./Primitives.tsx";

export interface DirtySaveBarProps {
  readonly isDirty: boolean;
  readonly isSaving?: boolean;
  readonly canSave?: boolean;
  readonly saveDisabledReason?: string;
  readonly onDiscard: () => void;
  readonly onSave: () => void | Promise<void>;
  /** Set when a 412 optimistic-concurrency conflict occurred. */
  readonly conflictMessage?: string | null;
  readonly onReloadLatest?: () => void;
  readonly onKeepLocalDraft?: () => void;
  readonly saveLabel?: string;
}

/**
 * Floating bottom pill surfaced only when a form has unsaved edits (`isDirty`),
 * optionally stacking a soft amber 412 version-conflict resolution strip directly above.
 */
export function DirtySaveBar({
  isDirty,
  isSaving = false,
  canSave = true,
  saveDisabledReason,
  onDiscard,
  onSave,
  conflictMessage,
  onReloadLatest,
  onKeepLocalDraft,
  saveLabel = "保存改动",
}: DirtySaveBarProps) {
  if (!isDirty && !conflictMessage) {
    return null;
  }

  return (
    <div
      className="pointer-events-none fixed inset-x-0 bottom-5 z-[var(--oa-z-float)] flex flex-col items-center gap-2 px-4"
      style={{ bottom: "max(20px, env(safe-area-inset-bottom))" }}
    >
      {conflictMessage ? (
        <div
          role="alert"
          data-testid="version-conflict-bar"
          className="oa-dirty-bar pointer-events-auto flex flex-wrap items-center gap-3 rounded-[var(--oa-r-card)] border border-[var(--oa-warn-line)] bg-[var(--oa-lift)] px-3.5 py-2 text-oa-meta text-[var(--oa-warn)] shadow-[var(--oa-shadow-float)]"
        >
          <span className="inline-flex items-center gap-1.5">
            <AlertTriangle className="size-3.5 shrink-0" aria-hidden="true" />
            <span>{conflictMessage}</span>
          </span>
          <div className="flex items-center gap-1.5">
            {onReloadLatest ? (
              <OaButton variant="secondary" size="sm" onClick={onReloadLatest}>
                刷新最新内容
              </OaButton>
            ) : null}
            {onKeepLocalDraft ? (
              <OaButton variant="ghost" size="sm" onClick={onKeepLocalDraft}>
                保留本地草稿
              </OaButton>
            ) : null}
          </div>
        </div>
      ) : null}

      {isDirty ? (
        <div
          role="region"
          aria-label="未保存的改动"
          data-testid="dirty-save-bar"
          className="oa-dirty-bar pointer-events-auto flex items-center gap-3 rounded-full border border-[var(--oa-line)] bg-[var(--oa-lift)] py-1.5 pr-1.5 pl-4 shadow-[var(--oa-shadow-float)]"
        >
          <span className="inline-flex items-center gap-2 text-oa-ctl text-[var(--oa-ink-2)]">
            <span
              aria-hidden="true"
              className="size-1.5 rounded-full bg-[var(--oa-gold)]"
            />
            <span>
              {!isSaving && !canSave && saveDisabledReason
                ? saveDisabledReason
                : "有未保存的改动"}
            </span>
          </span>
          <div className="flex items-center gap-1">
            <OaButton
              variant="ghost"
              size="sm"
              disabled={isSaving}
              onClick={onDiscard}
            >
              放弃
            </OaButton>
            <OaButton
              variant="primary"
              size="sm"
              disabled={isSaving || !canSave}
              title={!isSaving && !canSave ? saveDisabledReason : undefined}
              onClick={() => {
                void onSave();
              }}
            >
              <span>{isSaving ? "保存中…" : saveLabel}</span>
              <kbd className="hidden font-mono text-oa-micro opacity-65 sm:inline">
                Ctrl+S
              </kbd>
            </OaButton>
          </div>
        </div>
      ) : null}
    </div>
  );
}
