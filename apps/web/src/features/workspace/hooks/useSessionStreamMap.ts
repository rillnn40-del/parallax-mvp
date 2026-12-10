import type { SseFrame } from "@parallax/shared";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_SSE_WATCHDOG_MS,
  SseStreamError,
  consumeSseStream,
} from "../../../lib/sse.ts";

export type StreamKind = "turn" | "swipe" | "continue";

export interface StreamingLookupStep {
  readonly callId: string;
  readonly categoryLabel: string;
  readonly streamingLabel: string;
  readonly query: string;
  readonly summary: string | null;
  readonly done: boolean;
}

const MAX_LIVE_LOOKUP_STEPS = 10;
const STOP_GRACE_MS = 1_200;

const LOOKUP_STREAMING_LABELS: Readonly<Record<string, string>> = {
  search_archive: "正在检索档案…",
  read_entry: "正在精读条目…",
  auto_hybrid_lore: "正在关联世界书…",
  // Read-only compatibility mappings for legacy persisted traces
  search_lorebook: "正在翻阅世界书…",
  get_lorebook_entry: "正在翻阅世界书…",
  search_memory: "正在检索相关记忆…",
  read_past_turns: "正在回查早期对话…",
  investigate_entity: "正在核对人物与档案…",
};

const LOOKUP_CATEGORY_LABELS: Readonly<Record<string, string>> = {
  search_archive: "检索档案",
  read_entry: "精读条目",
  auto_hybrid_lore: "自动联想",
  // Read-only compatibility mappings for legacy persisted traces
  search_lorebook: "世界书",
  get_lorebook_entry: "世界书",
  search_memory: "相关记忆",
  read_past_turns: "早期对话",
  investigate_entity: "综合查档",
};

/**
 * Maps internal lookup tool identifiers to calm, jargon-free Chinese live status copy.
 */
export function getLookupToolStreamingLabel(toolName: string): string {
  return LOOKUP_STREAMING_LABELS[toolName] ?? "正在查阅相关资料…";
}

/**
 * Maps internal lookup tool identifiers to concise Chinese category labels.
 */
export function getLookupToolCategoryLabel(toolName: string): string {
  return LOOKUP_CATEGORY_LABELS[toolName] ?? "档案查阅";
}

function parseStreamingToolQuery(argsJson: string): string {
  const trimmed = argsJson.trim();
  if (trimmed.length === 0 || !trimmed.startsWith("{")) {
    return "";
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return "";
    }
    const rec = parsed as Record<string, unknown>;
    for (const key of ["entity", "query", "keyword"]) {
      const value = rec[key];
      if (typeof value === "string" && value.trim().length > 0) {
        const clean = value.trim();
        return clean.length > 48 ? `${clean.slice(0, 48)}…` : clean;
      }
    }
  } catch {
    // Ignore malformed partial args
  }
  return "";
}

export interface SessionStreamEntry {
  readonly sessionId: string;
  readonly kind: StreamKind;
  readonly status: "streaming" | "aborted";
  readonly turnId: string | null;
  readonly userNodeId: string | null;
  readonly assistantNodeId: string | null;
  readonly targetNodeId: string | null;
  readonly baseTargetVersion?: number | null;
  readonly optimisticUserText: string | null;
  readonly thinking: string;
  readonly content: string;
  readonly sceneBrief: string | null;
  readonly usedPrewarmedBrief: boolean;
  readonly activeToolLabel: string | null;
  readonly liveLookupSteps?: readonly StreamingLookupStep[];
  readonly startedAtMs: number;
}

export interface SessionSceneBriefSnapshot {
  readonly brief: string;
  readonly prewarmed: boolean;
  readonly updatedAtMs: number;
}

export interface StartSessionStreamOptions {
  readonly sessionId: string;
  readonly kind: StreamKind;
  readonly url: string;
  readonly body: unknown;
  readonly targetNodeId?: string | null;
  readonly baseTargetVersion?: number | null;
  readonly optimisticUserText?: string | null;
  readonly watchdogMs?: number;
  readonly onDone?: (
    frame: Extract<SseFrame, { readonly type: "done" }>,
    entry: SessionStreamEntry,
  ) => Promise<void> | void;
  readonly onAborted?: (
    entry: SessionStreamEntry,
    info?: { readonly userNodeRolledBack?: boolean },
  ) => Promise<void> | void;
}

export type StartSessionStreamResult =
  | {
      readonly ok: true;
      readonly aborted: false;
      readonly frame: Extract<SseFrame, { readonly type: "done" }> | null;
    }
  | {
      readonly ok: true;
      readonly aborted: true;
      readonly entry: SessionStreamEntry;
      readonly userNodeRolledBack?: boolean;
    }
  | {
      readonly ok: false;
      readonly code: string;
      readonly message: string;
      readonly status?: number;
      readonly userNodeRolledBack?: boolean;
    };

export interface StartAssistStreamResult {
  readonly ok: boolean;
  readonly aborted?: boolean;
  readonly text: string;
  readonly code?: string;
  readonly message?: string;
}

interface MutableStreamState {
  token: number;
  entry: SessionStreamEntry;
  pendingDelta: string;
  pendingThinking: string;
  activeToolLabels: Map<string, string>;
  stopRequested: boolean;
  stopGraceTimer: ReturnType<typeof setTimeout> | null;
}

function clearStopGraceTimer(state: MutableStreamState): void {
  if (state.stopGraceTimer !== null) {
    clearTimeout(state.stopGraceTimer);
    state.stopGraceTimer = null;
  }
}

function isAbortLikeError(err: unknown): boolean {
  return (
    err instanceof Error &&
    (err.name === "AbortError" || err.message === "流式请求已取消")
  );
}

function scheduleFrame(cb: () => void): { cancel: () => void } {
  if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
    const id = window.requestAnimationFrame(cb);
    return {
      cancel: () => {
        window.cancelAnimationFrame(id);
      },
    };
  }
  const timer = setTimeout(cb, 16);
  return {
    cancel: () => {
      clearTimeout(timer);
    },
  };
}

function settleIncompleteLookupSteps(
  state: MutableStreamState,
  fallbackSummary = "查阅已中断",
): boolean {
  const prevSteps = state.entry.liveLookupSteps ?? [];
  const hasIncompleteStep = prevSteps.some((step) => !step.done);
  if (
    state.activeToolLabels.size === 0 &&
    state.entry.activeToolLabel === null &&
    !hasIncompleteStep
  ) {
    return false;
  }
  state.activeToolLabels.clear();
  state.entry = {
    ...state.entry,
    activeToolLabel: null,
    ...(hasIncompleteStep
      ? {
          liveLookupSteps: prevSteps.map((step) =>
            step.done
              ? step
              : {
                  ...step,
                  summary: step.summary ?? fallbackSummary,
                  done: true,
                },
          ),
        }
      : {}),
  };
  return true;
}

/**
 * Manages concurrent SSE streams isolated strictly by `sessionId`.
 * Coalesces high-frequency token/thinking deltas via `requestAnimationFrame`
 * so Markdown rendering stays capped at display refresh cadence.
 */
export function useSessionStreamMap() {
  const statesRef = useRef<Map<string, MutableStreamState>>(new Map());
  const controllersRef = useRef<Map<string, AbortController>>(new Map());
  const graceControllersRef = useRef<Set<AbortController>>(new Set());
  const assistControllersRef = useRef<Map<string, AbortController>>(new Map());
  const tokenCounterRef = useRef(0);
  const rafHandleRef = useRef<{ cancel: () => void } | null>(null);
  const mountedRef = useRef(true);

  const [streamMap, setStreamMap] = useState<
    ReadonlyMap<string, SessionStreamEntry>
  >(() => new Map());
  const [sceneBriefMap, setSceneBriefMap] = useState<
    ReadonlyMap<string, SessionSceneBriefSnapshot>
  >(() => new Map());
  const [assistActiveIds, setAssistActiveIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );

  const commitSnapshotNow = useCallback(() => {
    if (rafHandleRef.current) {
      rafHandleRef.current.cancel();
      rafHandleRef.current = null;
    }
    const next = new Map<string, SessionStreamEntry>();
    for (const [sessionId, state] of statesRef.current.entries()) {
      if (state.pendingDelta.length > 0 || state.pendingThinking.length > 0) {
        state.entry = {
          ...state.entry,
          content: state.entry.content + state.pendingDelta,
          thinking: state.entry.thinking + state.pendingThinking,
        };
        state.pendingDelta = "";
        state.pendingThinking = "";
      }
      next.set(sessionId, state.entry);
    }
    if (mountedRef.current) {
      setStreamMap(next);
    }
  }, []);

  const scheduleFlush = useCallback(() => {
    if (rafHandleRef.current !== null) {
      return;
    }
    rafHandleRef.current = scheduleFrame(() => {
      rafHandleRef.current = null;
      commitSnapshotNow();
    });
  }, [commitSnapshotNow]);

  const stopStream = useCallback(
    (sessionId: string, notifyServer = true): boolean => {
      const controller = controllersRef.current.get(sessionId);
      const state = statesRef.current.get(sessionId);
      if (!controller) {
        return false;
      }
      const activeTurnId = state?.entry.turnId?.trim() || null;
      controllersRef.current.delete(sessionId);

      // Keep `state` in `statesRef` until `startStream` exits so `isCurrent` stays true
      // and `onAborted` still reconciles rollback / partial persistence.
      if (state && state.entry.status === "streaming") {
        state.stopRequested = true;
        settleIncompleteLookupSteps(state, "查阅已取消");
        const mergedContent = state.entry.content + state.pendingDelta;
        const mergedThinking = state.entry.thinking + state.pendingThinking;
        state.pendingDelta = "";
        state.pendingThinking = "";
        state.entry = {
          ...state.entry,
          status: "aborted",
          content: mergedContent,
          thinking: mergedThinking,
          activeToolLabel: null,
        };
        commitSnapshotNow();
      }

      const abortNow = () => {
        if (state) {
          clearStopGraceTimer(state);
        }
        graceControllersRef.current.delete(controller);
        controller.abort(new DOMException("Aborted by user", "AbortError"));
      };

      // Only send turn-scoped /stop once `meta` supplied a turnId (N3.1), allowing a brief
      // grace window to receive the server's terminal `done { userNodeRolledBack }` frame.
      // Pre-meta cancellation relies solely on aborting this connection.
      if (notifyServer && activeTurnId !== null && state) {
        graceControllersRef.current.add(controller);
        state.stopGraceTimer = setTimeout(abortNow, STOP_GRACE_MS);
        void fetch(`/api/sessions/${encodeURIComponent(sessionId)}/stop`, {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ turnId: activeTurnId }),
        })
          .then(async (res) => {
            if (!res.ok) {
              abortNow();
              return;
            }
            try {
              const payload = (await res.json()) as {
                readonly stopped?: unknown;
              };
              if (payload.stopped === false) {
                abortNow();
              }
            } catch {
              // Ignore non-JSON bodies and wait for SSE done or grace timeout.
            }
          })
          .catch(abortNow);
      } else {
        abortNow();
      }
      return true;
    },
    [commitSnapshotNow],
  );

  const clearAbortedEntry = useCallback(
    (sessionId: string) => {
      const state = statesRef.current.get(sessionId);
      if (state && state.entry.status === "aborted") {
        statesRef.current.delete(sessionId);
        commitSnapshotNow();
      }
    },
    [commitSnapshotNow],
  );

  const startStream = useCallback(
    async (
      options: StartSessionStreamOptions,
    ): Promise<StartSessionStreamResult> => {
      const { sessionId } = options;
      const existingController = controllersRef.current.get(sessionId);
      if (existingController && options.kind !== "swipe") {
        return {
          ok: false,
          code: "SESSION_STREAM_ACTIVE",
          message: "当前会话正在生成中，请先停止后再试",
          status: 409,
        };
      }
      if (existingController && options.kind === "swipe") {
        const prevState = statesRef.current.get(sessionId);
        if (prevState) {
          clearStopGraceTimer(prevState);
        }
        controllersRef.current.delete(sessionId);
        graceControllersRef.current.delete(existingController);
        existingController.abort(new DOMException("Superseded by swipe", "AbortError"));
      }

      const token = ++tokenCounterRef.current;
      const controller = new AbortController();
      controllersRef.current.set(sessionId, controller);

      const initialEntry: SessionStreamEntry = {
        sessionId,
        kind: options.kind,
        status: "streaming",
        turnId: null,
        userNodeId: null,
        assistantNodeId: null,
        targetNodeId: options.targetNodeId ?? null,
        baseTargetVersion: options.baseTargetVersion ?? null,
        optimisticUserText: options.optimisticUserText ?? null,
        thinking: "",
        content: "",
        sceneBrief: null,
        usedPrewarmedBrief: false,
        activeToolLabel: null,
        liveLookupSteps: [],
        startedAtMs: Date.now(),
      };

      const mutable: MutableStreamState = {
        token,
        entry: initialEntry,
        pendingDelta: "",
        pendingThinking: "",
        activeToolLabels: new Map(),
        stopRequested: false,
        stopGraceTimer: null,
      };
      statesRef.current.set(sessionId, mutable);
      commitSnapshotNow();

      let terminalDone: Extract<SseFrame, { readonly type: "done" }> | null =
        null;
      let terminalError: Extract<SseFrame, { readonly type: "error" }> | null =
        null;
      let receivedMetaUserNode = false;

      try {
        await consumeSseStream(
          options.url,
          {
            method: "POST",
            body: options.body,
            signal: controller.signal,
            watchdogMs: options.watchdogMs ?? DEFAULT_SSE_WATCHDOG_MS,
          },
          (frame) => {
            const live = statesRef.current.get(sessionId);
            if (!live || live.token !== token) {
              return;
            }
            if (
              live.stopRequested &&
              frame.type !== "meta" &&
              frame.type !== "done" &&
              frame.type !== "error"
            ) {
              return;
            }
            switch (frame.type) {
              case "meta": {
                if (frame.userNodeId !== null) {
                  receivedMetaUserNode = true;
                }
                live.entry = {
                  ...live.entry,
                  turnId: frame.turnId,
                  userNodeId: frame.userNodeId,
                  assistantNodeId: frame.assistantNodeId,
                };
                commitSnapshotNow();
                break;
              }
              case "scene_brief": {
                live.entry = {
                  ...live.entry,
                  sceneBrief: frame.brief,
                  usedPrewarmedBrief: frame.prewarmed,
                };
                if (mountedRef.current) {
                  setSceneBriefMap((prev) => {
                    const copy = new Map(prev);
                    copy.set(sessionId, {
                      brief: frame.brief,
                      prewarmed: frame.prewarmed,
                      updatedAtMs: Date.now(),
                    });
                    return copy;
                  });
                }
                commitSnapshotNow();
                break;
              }
              case "thinking_delta": {
                if (frame.delta.length > 0) {
                  settleIncompleteLookupSteps(live);
                }
                live.pendingThinking += frame.delta;
                scheduleFlush();
                break;
              }
              case "delta": {
                if (frame.delta.length > 0) {
                  settleIncompleteLookupSteps(live);
                }
                live.pendingDelta += frame.delta;
                scheduleFlush();
                break;
              }
              case "tool_call": {
                const streamingLabel = getLookupToolStreamingLabel(
                  frame.toolName,
                );
                const categoryLabel = getLookupToolCategoryLabel(
                  frame.toolName,
                );
                live.activeToolLabels.set(frame.callId, streamingLabel);
                const prevSteps = live.entry.liveLookupSteps ?? [];
                const nextSteps =
                  prevSteps.length < MAX_LIVE_LOOKUP_STEPS &&
                  !prevSteps.some((step) => step.callId === frame.callId)
                    ? [
                        ...prevSteps,
                        {
                          callId: frame.callId,
                          categoryLabel,
                          streamingLabel,
                          query: parseStreamingToolQuery(frame.argsJson),
                          summary: null,
                          done: false,
                        },
                      ]
                    : prevSteps;
                live.entry = {
                  ...live.entry,
                  activeToolLabel: streamingLabel,
                  liveLookupSteps: nextSteps,
                };
                commitSnapshotNow();
                break;
              }
              case "tool_result": {
                live.activeToolLabels.delete(frame.callId);
                const remainingLabels = Array.from(
                  live.activeToolLabels.values(),
                );
                const nextActiveLabel =
                  remainingLabels.length > 0
                    ? (remainingLabels[remainingLabels.length - 1] ?? null)
                    : null;
                const prevSteps = live.entry.liveLookupSteps ?? [];
                const nextSteps = prevSteps.map((step) =>
                  step.callId === frame.callId
                    ? {
                        ...step,
                        summary: frame.summary.trim() || "查阅完成",
                        done: true,
                      }
                    : step,
                );
                live.entry = {
                  ...live.entry,
                  activeToolLabel: nextActiveLabel,
                  liveLookupSteps: nextSteps,
                };
                commitSnapshotNow();
                break;
              }
              case "done": {
                terminalDone = frame;
                settleIncompleteLookupSteps(live);
                live.entry = {
                  ...live.entry,
                  assistantNodeId: frame.assistantNodeId,
                  activeToolLabel: null,
                };
                commitSnapshotNow();
                break;
              }
              case "error": {
                terminalError = frame;
                commitSnapshotNow();
                break;
              }
            }
          },
        );

        clearStopGraceTimer(mutable);
        graceControllersRef.current.delete(controller);
        const finished = statesRef.current.get(sessionId);
        const isCurrent = finished?.token === token;
        if (controllersRef.current.get(sessionId) === controller) {
          controllersRef.current.delete(sessionId);
        }

        const doneFrame = terminalDone as Extract<
          SseFrame,
          { readonly type: "done" }
        > | null;
        const isServerAborted = doneFrame?.finishReason === "aborted";

        // `consumeSseStream` resolves cleanly on graceful aborted `done` frame or caller abort.
        if (isServerAborted || controller.signal.aborted || mutable.stopRequested) {
          const base = isCurrent ? finished : mutable;
          const rolledBack = isServerAborted
            ? doneFrame.userNodeRolledBack === true
            : undefined;
          const mergedEntry: SessionStreamEntry = {
            ...base.entry,
            status: "aborted",
            assistantNodeId:
              doneFrame?.assistantNodeId || base.entry.assistantNodeId,
            content: base.entry.content + base.pendingDelta,
            thinking: base.entry.thinking + base.pendingThinking,
            activeToolLabel: null,
          };
          base.pendingDelta = "";
          base.pendingThinking = "";
          if (isCurrent) {
            if (
              rolledBack === true ||
              (mergedEntry.content.length === 0 &&
                mergedEntry.thinking.length === 0)
            ) {
              statesRef.current.delete(sessionId);
            } else {
              base.entry = mergedEntry;
            }
            commitSnapshotNow();
          }
          if (isCurrent && mountedRef.current && options.onAborted) {
            await options.onAborted(
              mergedEntry,
              rolledBack !== undefined
                ? { userNodeRolledBack: rolledBack }
                : undefined,
            );
          }
          return {
            ok: true,
            aborted: true,
            entry: mergedEntry,
            ...(rolledBack !== undefined
              ? { userNodeRolledBack: rolledBack }
              : {}),
          };
        }

        if (terminalError !== null) {
          const errFrame: Extract<SseFrame, { readonly type: "error" }> =
            terminalError;
          if (isCurrent) {
            statesRef.current.delete(sessionId);
            commitSnapshotNow();
          }
          return {
            ok: false,
            code: errFrame.code,
            message: errFrame.message,
            userNodeRolledBack: errFrame.userNodeRolledBack === true,
          };
        }

        const finalEntry = isCurrent ? finished.entry : mutable.entry;
        if (terminalDone !== null && options.onDone) {
          await options.onDone(terminalDone, finalEntry);
        }
        if (statesRef.current.get(sessionId)?.token === token) {
          statesRef.current.delete(sessionId);
          commitSnapshotNow();
        }
        return {
          ok: true,
          aborted: false,
          frame: terminalDone,
        };
      } catch (caught) {
        clearStopGraceTimer(mutable);
        graceControllersRef.current.delete(controller);
        if (controllersRef.current.get(sessionId) === controller) {
          controllersRef.current.delete(sessionId);
        }

        const current = statesRef.current.get(sessionId);
        const isCurrent = current?.token === token;

        if (
          controller.signal.aborted ||
          mutable.stopRequested ||
          isAbortLikeError(caught)
        ) {
          const base = isCurrent ? current : mutable;
          const mergedEntry: SessionStreamEntry = {
            ...base.entry,
            status: "aborted",
            content: base.entry.content + base.pendingDelta,
            thinking: base.entry.thinking + base.pendingThinking,
            activeToolLabel: null,
          };
          base.pendingDelta = "";
          base.pendingThinking = "";
          if (isCurrent) {
            if (
              mergedEntry.content.length > 0 ||
              mergedEntry.thinking.length > 0
            ) {
              base.entry = mergedEntry;
            } else {
              statesRef.current.delete(sessionId);
            }
            commitSnapshotNow();
          }
          if (isCurrent && mountedRef.current && options.onAborted) {
            await options.onAborted(mergedEntry);
          }
          return {
            ok: true,
            aborted: true,
            entry: mergedEntry,
          };
        }

        if (isCurrent) {
          statesRef.current.delete(sessionId);
          commitSnapshotNow();
        }

        if (caught instanceof SseStreamError) {
          const isLock =
            caught.status === 409 || caught.code === "SESSION_STREAM_ACTIVE";
          return {
            ok: false,
            code: caught.code,
            status: caught.status,
            message: isLock
              ? "当前会话正在生成中，请先停止后再试"
              : caught.message,
            userNodeRolledBack: !receivedMetaUserNode,
          };
        }
        return {
          ok: false,
          code: "STREAM_ERROR",
          message:
            caught instanceof Error ? caught.message : "流式输出发生意外错误",
          userNodeRolledBack: !receivedMetaUserNode,
        };
      }
    },
    [commitSnapshotNow, scheduleFlush],
  );

  const stopAssistStream = useCallback((sessionId: string): boolean => {
    const controller = assistControllersRef.current.get(sessionId);
    if (!controller) {
      return false;
    }
    assistControllersRef.current.delete(sessionId);
    controller.abort(new DOMException("Assist aborted", "AbortError"));
    if (mountedRef.current) {
      setAssistActiveIds((prev) => {
        if (!prev.has(sessionId)) {
          return prev;
        }
        const next = new Set(prev);
        next.delete(sessionId);
        return next;
      });
    }
    return true;
  }, []);

  const startAssistStream = useCallback(
    async (
      sessionId: string,
      draftHint: string,
      onText: (accumulated: string) => void,
    ): Promise<StartAssistStreamResult> => {
      if (assistControllersRef.current.has(sessionId)) {
        stopAssistStream(sessionId);
      }
      const controller = new AbortController();
      assistControllersRef.current.set(sessionId, controller);
      if (mountedRef.current) {
        setAssistActiveIds((prev) => {
          const next = new Set(prev);
          next.add(sessionId);
          return next;
        });
      }

      let accumulated = "";
      let pending = "";
      const frameBox: { handle: { cancel: () => void } | null } = {
        handle: null,
      };
      let errFrame: Extract<SseFrame, { readonly type: "error" }> | null = null;

      const flush = () => {
        if (frameBox.handle) {
          frameBox.handle.cancel();
          frameBox.handle = null;
        }
        if (
          controller.signal.aborted ||
          assistControllersRef.current.get(sessionId) !== controller
        ) {
          pending = "";
          return;
        }
        if (pending.length > 0) {
          accumulated += pending;
          pending = "";
          onText(accumulated);
        }
      };

      try {
        await consumeSseStream(
          `/api/sessions/${encodeURIComponent(sessionId)}/impersonate`,
          {
            method: "POST",
            body: { draftHint },
            signal: controller.signal,
            watchdogMs: DEFAULT_SSE_WATCHDOG_MS,
          },
          (frame) => {
            if (frame.type === "delta") {
              pending += frame.delta;
              if (!frameBox.handle) {
                frameBox.handle = scheduleFrame(() => {
                  frameBox.handle = null;
                  flush();
                });
              }
            } else if (frame.type === "done") {
              flush();
            } else if (frame.type === "error") {
              flush();
              errFrame = frame;
            }
          },
        );

        flush();
        if (controller.signal.aborted) {
          return { ok: true, aborted: true, text: accumulated };
        }
        if (errFrame !== null) {
          const failed: Extract<SseFrame, { readonly type: "error" }> = errFrame;
          return {
            ok: false,
            text: accumulated,
            code: failed.code,
            message: failed.message,
          };
        }
        return { ok: true, text: accumulated };
      } catch (caught) {
        flush();
        if (controller.signal.aborted || isAbortLikeError(caught)) {
          return { ok: true, aborted: true, text: accumulated };
        }
        if (caught instanceof SseStreamError) {
          return {
            ok: false,
            text: accumulated,
            code: caught.code,
            message:
              caught.status === 409 || caught.code === "SESSION_STREAM_ACTIVE"
                ? "当前会话正在生成中，请先停止后再使用帮写"
                : caught.message,
          };
        }
        return {
          ok: false,
          text: accumulated,
          code: "ASSIST_ERROR",
          message:
            caught instanceof Error ? caught.message : "帮写生成失败，请稍后重试",
        };
      } finally {
        if (frameBox.handle) {
          frameBox.handle.cancel();
          frameBox.handle = null;
        }
        if (assistControllersRef.current.get(sessionId) === controller) {
          assistControllersRef.current.delete(sessionId);
          if (mountedRef.current) {
            setAssistActiveIds((prev) => {
              if (!prev.has(sessionId)) {
                return prev;
              }
              const next = new Set(prev);
              next.delete(sessionId);
              return next;
            });
          }
        }
      }
    },
    [stopAssistStream],
  );

  useEffect(() => {
    mountedRef.current = true;
    const states = statesRef.current;
    const controllers = controllersRef.current;
    const graceControllers = graceControllersRef.current;
    const assistControllers = assistControllersRef.current;
    return () => {
      mountedRef.current = false;
      if (rafHandleRef.current) {
        rafHandleRef.current.cancel();
        rafHandleRef.current = null;
      }
      for (const st of states.values()) {
        clearStopGraceTimer(st);
      }
      for (const ctrl of controllers.values()) {
        ctrl.abort();
      }
      controllers.clear();
      for (const ctrl of graceControllers) {
        ctrl.abort();
      }
      graceControllers.clear();
      for (const ctrl of assistControllers.values()) {
        ctrl.abort();
      }
      assistControllers.clear();
    };
  }, []);

  const isSessionStreaming = useCallback(
    (sessionId: string | null | undefined): boolean => {
      if (!sessionId) {
        return false;
      }
      return streamMap.get(sessionId)?.status === "streaming";
    },
    [streamMap],
  );

  return {
    streamMap,
    sceneBriefMap,
    assistActiveIds,
    isSessionStreaming,
    startStream,
    stopStream,
    clearAbortedEntry,
    startAssistStream,
    stopAssistStream,
  } as const;
}
