import { ArrowLeft } from "lucide-react";
import { type ReactNode, useState } from "react";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import { ConfirmDialog } from "./ConfirmDialog.tsx";
import { DelayedSkeleton, OaButton, StageHeader } from "./Primitives.tsx";

export interface EditStageDeleteConfig {
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly title: string;
  readonly description: string;
  readonly testId: string;
  readonly canConfirm: boolean;
  readonly onConfirm: () => Promise<boolean>;
}

export interface EditStageScaffoldProps {
  readonly testId: string;
  readonly backTestId: string;
  readonly backLabel: string;
  readonly backLabelClassName?: string;
  readonly title: string;
  readonly headerCenter?: ReactNode;
  readonly headerRight?: ReactNode;
  readonly hideHeaderRight?: boolean;
  readonly isMissing: boolean;
  readonly missingMessage: string;
  readonly missingBackLabel: string;
  readonly isLoading: boolean;
  readonly loadingSkeleton?: ReactNode;
  readonly onBack: () => void;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
  readonly deleteDialog: EditStageDeleteConfig;
  readonly children: ReactNode;
}

const DEFAULT_LOADING_SKELETON = (
  <>
    <DelayedSkeleton className="h-10 w-64 rounded-[var(--oa-r-card)]" />
    <DelayedSkeleton className="h-28 w-full rounded-[var(--oa-r-panel)]" />
  </>
);

/**
 * Thin outer stage chrome shared by entity edit views (breadcrumb header,
 * missing/loading gates, and guarded danger delete confirmation dialog).
 * Draft state, patch construction, and save orchestration remain view-local.
 */
export function EditStageScaffold({
  testId,
  backTestId,
  backLabel,
  backLabelClassName,
  title,
  headerCenter,
  headerRight,
  hideHeaderRight,
  isMissing,
  missingMessage,
  missingBackLabel,
  isLoading,
  loadingSkeleton,
  onBack,
  onRegisterDirtyGuard,
  deleteDialog,
  children,
}: EditStageScaffoldProps) {
  const [deleteBusy, setDeleteBusy] = useState(false);

  return (
    <div
      data-testid={testId}
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-1.5 text-oa-body">
            <button
              type="button"
              data-testid={backTestId}
              onClick={onBack}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
            >
              <ArrowLeft className="size-4" aria-hidden="true" />
              <span className={backLabelClassName}>{backLabel}</span>
            </button>
            <span className="text-[var(--oa-ink-4)]" aria-hidden="true">
              /
            </span>
            <h1 className="truncate font-semibold text-[var(--oa-ink-1)]">
              {title}
            </h1>
          </div>
        }
        center={headerCenter}
        hideRight={hideHeaderRight}
        right={headerRight}
      />

      {isMissing ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
          <p className="text-oa-body text-[var(--oa-ink-1)]">
            {missingMessage}
          </p>
          <OaButton variant="secondary" size="sm" onClick={onBack}>
            {missingBackLabel}
          </OaButton>
        </div>
      ) : isLoading ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-6 sm:px-8">
          <div className="oa-optical-col oa-col space-y-4">
            {loadingSkeleton ?? DEFAULT_LOADING_SKELETON}
          </div>
        </div>
      ) : (
        children
      )}

      <ConfirmDialog
        open={deleteDialog.open}
        onOpenChange={(open) => {
          if (!open && !deleteBusy) {
            deleteDialog.onOpenChange(false);
          }
        }}
        title={deleteDialog.title}
        description={deleteDialog.description}
        confirmLabel="确认删除"
        cancelLabel="取消"
        tone="danger"
        busy={deleteBusy}
        testId={deleteDialog.testId}
        onConfirm={async () => {
          if (!deleteDialog.canConfirm || deleteBusy) {
            return;
          }
          setDeleteBusy(true);
          try {
            const ok = await deleteDialog.onConfirm();
            if (ok) {
              deleteDialog.onOpenChange(false);
              onRegisterDirtyGuard(null);
              onBack();
            }
          } finally {
            setDeleteBusy(false);
          }
        }}
      />
    </div>
  );
}
