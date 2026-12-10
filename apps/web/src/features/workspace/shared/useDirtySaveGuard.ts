import { type RefObject, useEffect, useRef } from "react";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";

export interface UseDirtySaveGuardOptions {
  readonly label: string;
  readonly isDirty: boolean;
  readonly isSavingRef: RefObject<boolean>;
  readonly onSave: (options?: {
    readonly leaveAfter?: boolean;
  }) => Promise<boolean>;
  readonly onDiscard: () => void;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

/**
 * Mirrors live dirty/save/discard callbacks into refs and registers a stable
 * `DirtyGuardHandler` with `WorkspaceShell`, unregistering on unmount.
 */
export function useDirtySaveGuard({
  label,
  isDirty,
  isSavingRef,
  onSave,
  onDiscard,
  onRegisterDirtyGuard,
}: UseDirtySaveGuardOptions): void {
  const isDirtyRef = useRef(isDirty);
  const saveRef = useRef(onSave);
  const discardRef = useRef(onDiscard);
  isDirtyRef.current = isDirty;
  saveRef.current = onSave;
  discardRef.current = onDiscard;

  useEffect(() => {
    onRegisterDirtyGuard({
      label,
      isDirty: () => isDirtyRef.current,
      isSaving: () => isSavingRef.current,
      save: (opts) => saveRef.current(opts),
      discard: () => discardRef.current(),
    });
    return () => {
      onRegisterDirtyGuard(null);
    };
  }, [isSavingRef, label, onRegisterDirtyGuard]);
}
