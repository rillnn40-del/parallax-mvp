import { Toast } from "@base-ui/react/toast";
import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { type ReactNode, useMemo } from "react";

export type AppToastTone = "info" | "success" | "error";

export const appToastManager = Toast.createToastManager();

function ToastToneIcon({ tone }: { readonly tone: string | undefined }) {
  if (tone === "success") {
    return (
      <CheckCircle2
        className="mt-0.5 size-4 shrink-0 text-[var(--oa-ok)]"
        aria-hidden="true"
      />
    );
  }
  if (tone === "error") {
    return (
      <AlertCircle
        className="mt-0.5 size-4 shrink-0 text-[var(--oa-danger)]"
        aria-hidden="true"
      />
    );
  }
  return (
    <Info
      className="mt-0.5 size-4 shrink-0 text-[var(--oa-gold)]"
      aria-hidden="true"
    />
  );
}

function AppToastList() {
  const { toasts } = Toast.useToastManager();
  return (
    <Toast.Portal>
      <Toast.Viewport
        aria-label="系统通知"
        aria-live="polite"
        className="fixed right-4 bottom-4 z-[var(--oa-z-toast)] flex w-[calc(100vw-2rem)] max-w-sm flex-col gap-2 outline-none"
        style={{
          bottom: "max(16px, env(safe-area-inset-bottom))",
          right: "max(16px, env(safe-area-inset-right))",
        }}
      >
        {toasts.map((toast) => (
          <Toast.Root
            key={toast.id}
            toast={toast}
            className="oa-toast-root rounded-[var(--oa-r-card)] border border-[var(--oa-line)] bg-[var(--oa-lift)] px-3.5 py-2.5 text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)]"
          >
            <Toast.Content className="flex items-start justify-between gap-2.5">
              <div className="flex min-w-0 items-start gap-2.5">
                <ToastToneIcon tone={toast.type} />
                <div className="min-w-0">
                  {toast.title ? (
                    <Toast.Title className="text-oa-ctl font-medium text-[var(--oa-ink-1)]">
                      {toast.title}
                    </Toast.Title>
                  ) : null}
                  {toast.description ? (
                    <Toast.Description className="mt-0.5 text-oa-meta leading-snug text-[var(--oa-ink-2)]">
                      {toast.description}
                    </Toast.Description>
                  ) : null}
                </div>
              </div>
              <Toast.Close
                aria-label="关闭通知"
                className="inline-flex size-6 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              >
                <X className="size-3.5" aria-hidden="true" />
              </Toast.Close>
            </Toast.Content>
          </Toast.Root>
        ))}
      </Toast.Viewport>
    </Toast.Portal>
  );
}

export interface AppToastProviderProps {
  readonly timeout?: number;
  readonly limit?: number;
  readonly children: ReactNode;
}

export function AppToastProvider({
  timeout = 3600,
  limit = 3,
  children,
}: AppToastProviderProps) {
  return (
    <Toast.Provider
      toastManager={appToastManager}
      timeout={timeout}
      limit={limit}
    >
      {children}
      <AppToastList />
    </Toast.Provider>
  );
}

export function useAppToast() {
  return useMemo(
    () => ({
      notify(options: {
        readonly title: string;
        readonly description?: string;
        readonly tone?: AppToastTone;
        readonly timeout?: number;
      }) {
        return appToastManager.add({
          title: options.title,
          description: options.description,
          type: options.tone ?? "info",
          timeout: options.timeout,
        });
      },
      success(title: string, description?: string) {
        return appToastManager.add({
          title,
          description,
          type: "success",
        });
      },
      error(title: string, description?: string) {
        return appToastManager.add({
          title,
          description,
          type: "error",
          priority: "high",
        });
      },
      info(title: string, description?: string) {
        return appToastManager.add({
          title,
          description,
          type: "info",
        });
      },
      close(toastId?: string) {
        appToastManager.close(toastId);
      },
    }),
    [],
  );
}
