import type {
  BootstrapResponse,
  DeleteMessageNodeResponse,
  ExecutionMode,
  MessageNodeDto,
  ReasoningEffort,
  SessionDetailDto,
  SessionExportFormat,
  SessionSummaryDto,
  ToolRetrievalArm,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useRef, useState } from "react";
import {
  ApiHttpError,
  apiClient,
  assertApiOk,
  downloadSessionExport,
  isConflictError,
  loopForkSession,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { triggerBlobDownload } from "../shared/Primitives.tsx";
import { workspaceStorage } from "../shared/storage.ts";
import type { useSessionStreamMap } from "./useSessionStreamMap.ts";

type StreamMapApi = ReturnType<typeof useSessionStreamMap>;

export interface UseChatActionsOptions {
  readonly stream: StreamMapApi;
  readonly onSessionSelected?: (sessionId: string, characterId?: string) => void;
  readonly onSessionDeleted?: (deletedId: string) => void;
}

function formatActionError(err: unknown, fallback: string): string {
  if (isConflictError(err)) {
    return "内容已在别处更新，请刷新后重试";
  }
  if (
    err instanceof ApiHttpError &&
    (err.status === 409 || err.code === "SESSION_STREAM_ACTIVE")
  ) {
    return "当前会话正在生成中，请先停止后再修改";
  }
  if (err instanceof Error && err.message.trim().length > 0) {
    return err.message;
  }
  return fallback;
}

type LorePrefState = "pinned" | "muted" | "none";

interface LoreBaseline {
  readonly pinned: readonly string[];
  readonly muted: readonly string[];
  readonly version: number | undefined;
}

interface PendingLoreOp {
  readonly opId: number;
  readonly entryId: string;
  readonly targetState: LorePrefState;
}

const SESSION_LORE_PREF_CAP = 24;

function applySingleLorePref(
  base: { readonly pinned: readonly string[]; readonly muted: readonly string[] },
  entryId: string,
  targetState: LorePrefState,
):
  | { readonly ok: true; readonly pinned: string[]; readonly muted: string[] }
  | { readonly ok: false; readonly reason: "pin_cap" | "mute_cap" } {
  const pinned = base.pinned.filter((id) => id !== entryId);
  const muted = base.muted.filter((id) => id !== entryId);
  if (targetState === "pinned") {
    if (pinned.length >= SESSION_LORE_PREF_CAP) {
      return { ok: false, reason: "pin_cap" };
    }
    return { ok: true, pinned: [...pinned, entryId], muted };
  }
  if (targetState === "muted") {
    if (muted.length >= SESSION_LORE_PREF_CAP) {
      return { ok: false, reason: "mute_cap" };
    }
    return { ok: true, pinned, muted: [...muted, entryId] };
  }
  return { ok: true, pinned, muted };
}

function projectSessionLoreParams(
  session: SessionSummaryDto,
  pinned: readonly string[],
  muted: readonly string[],
  version?: number,
): SessionSummaryDto {
  const nextParams = { ...session.samplingParams };
  if (pinned.length > 0) {
    nextParams.pinnedLoreEntryIds = [...pinned];
  } else {
    delete nextParams.pinnedLoreEntryIds;
  }
  if (muted.length > 0) {
    nextParams.mutedLoreEntryIds = [...muted];
  } else {
    delete nextParams.mutedLoreEntryIds;
  }
  return {
    ...session,
    ...(version !== undefined ? { version } : {}),
    samplingParams: nextParams,
  };
}

function extractLoreBaseline(
  session: SessionSummaryDto | undefined,
): LoreBaseline {
  return {
    pinned: [...(session?.samplingParams.pinnedLoreEntryIds ?? [])],
    muted: [...(session?.samplingParams.mutedLoreEntryIds ?? [])],
    version: session?.version,
  };
}

export function useChatActions({
  stream,
  onSessionSelected,
  onSessionDeleted,
}: UseChatActionsOptions) {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const [busyLoreEntryIds, setBusyLoreEntryIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [updatingReasoningSessionIds, setUpdatingReasoningSessionIds] =
    useState<ReadonlySet<string>>(() => new Set());
  const [updatingRetrievalArmSessionIds, setUpdatingRetrievalArmSessionIds] =
    useState<ReadonlySet<string>>(() => new Set());
  const busyLoreCountsRef = useRef<Map<string, number>>(new Map());
  const loreQueueRef = useRef<Map<string, Promise<void>>>(new Map());
  const loreBaselineRef = useRef<Map<string, LoreBaseline>>(new Map());
  const pendingLoreOpsRef = useRef<Map<string, PendingLoreOp[]>>(new Map());
  const loreOpSeqRef = useRef(0);

  const upsertSessionIntoCaches = useCallback(
    (detail: SessionDetailDto) => {
      queryClient.setQueryData(
        queryKeys.sessionDetail(detail.session.id),
        detail,
      );
      queryClient.setQueryData<BootstrapResponse>(
        queryKeys.bootstrap(),
        (cur) => {
          if (!cur) {
            return cur;
          }
          const exists = cur.sessions.some((s) => s.id === detail.session.id);
          return {
            ...cur,
            sessions: exists
              ? cur.sessions.map((s) =>
                  s.id === detail.session.id ? detail.session : s,
                )
              : [detail.session, ...cur.sessions],
          };
        },
      );
    },
    [queryClient],
  );

  const invalidateSessionQueries = useCallback(
    async (sessionId: string) => {
      await Promise.all([
        queryClient.invalidateQueries({
          queryKey: queryKeys.sessionDetail(sessionId),
        }),
        queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemories(sessionId),
        }),
        queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        }),
      ]);
    },
    [queryClient],
  );

  const refreshSessionAfterStream = useCallback(
    async (sessionId: string) => {
      await queryClient.invalidateQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      });
      void Promise.all([
        queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemories(sessionId),
        }),
        queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        }),
      ]);
    },
    [queryClient],
  );

  const sendTurn = useCallback(
    async (args: {
      readonly sessionId: string;
      readonly content: string;
      readonly directorsNote?: string;
    }) => {
      const trimmed = args.content.trim();
      if (trimmed.length === 0) {
        return { ok: false as const };
      }
      const note = args.directorsNote?.trim();
      let verifiedRolledBack: boolean | undefined;
      const result = await stream.startStream({
        sessionId: args.sessionId,
        kind: "turn",
        url: `/api/sessions/${encodeURIComponent(args.sessionId)}/turns`,
        body: {
          content: trimmed,
          ...(note && note.length > 0 ? { directorsNote: note } : {}),
        },
        optimisticUserText: trimmed,
        onDone: async () => {
          await refreshSessionAfterStream(args.sessionId);
        },
        onAborted: async (entry, info) => {
          await refreshSessionAfterStream(args.sessionId);
          const latest = queryClient.getQueryData<SessionDetailDto>(
            queryKeys.sessionDetail(args.sessionId),
          );
          if (info?.userNodeRolledBack !== undefined) {
            verifiedRolledBack = info.userNodeRolledBack;
          } else if (latest) {
            verifiedRolledBack =
              !entry.userNodeId ||
              !latest.ancestry.some((n) => n.id === entry.userNodeId);
          } else if (!entry.userNodeId) {
            verifiedRolledBack = true;
          }
          if (
            verifiedRolledBack === true ||
            (entry.assistantNodeId &&
              latest?.ancestry.some((n) => n.id === entry.assistantNodeId))
          ) {
            stream.clearAbortedEntry(args.sessionId);
          }
        },
      });
      if (!result.ok) {
        if (!result.userNodeRolledBack) {
          await invalidateSessionQueries(args.sessionId);
        }
        toast.error("发送失败", result.message);
        return { ok: false as const, rolledBack: result.userNodeRolledBack };
      }
      const rolledBack = result.aborted
        ? (result.userNodeRolledBack ?? verifiedRolledBack ?? false)
        : false;
      return { ok: true as const, aborted: result.aborted, rolledBack };
    },
    [
      invalidateSessionQueries,
      queryClient,
      refreshSessionAfterStream,
      stream,
      toast,
    ],
  );

  const swipeNode = useCallback(
    async (args: {
      readonly sessionId: string;
      readonly targetNodeId: string;
      readonly directorsNote?: string;
    }) => {
      const note = args.directorsNote?.trim();
      const result = await stream.startStream({
        sessionId: args.sessionId,
        kind: "swipe",
        url: `/api/sessions/${encodeURIComponent(args.sessionId)}/swipe`,
        body: {
          targetNodeId: args.targetNodeId,
          ...(note && note.length > 0 ? { directorsNote: note } : {}),
        },
        targetNodeId: args.targetNodeId,
        onDone: async () => {
          await refreshSessionAfterStream(args.sessionId);
        },
        onAborted: async (entry) => {
          await refreshSessionAfterStream(args.sessionId);
          const latest = queryClient.getQueryData<SessionDetailDto>(
            queryKeys.sessionDetail(args.sessionId),
          );
          if (
            entry.assistantNodeId &&
            latest?.ancestry.some((n) => n.id === entry.assistantNodeId)
          ) {
            stream.clearAbortedEntry(args.sessionId);
          }
        },
      });
      if (!result.ok) {
        await invalidateSessionQueries(args.sessionId);
        toast.error("重掷失败", result.message);
      }
      return result;
    },
    [
      invalidateSessionQueries,
      queryClient,
      refreshSessionAfterStream,
      stream,
      toast,
    ],
  );

  const continueTurn = useCallback(
    async (args: {
      readonly sessionId: string;
      readonly targetNodeId: string;
      readonly directorsNote?: string;
    }) => {
      const note = args.directorsNote?.trim();
      const cachedBefore = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(args.sessionId),
      );
      const targetBefore = cachedBefore?.ancestry.find(
        (n) => n.id === args.targetNodeId,
      );
      const baseTargetVersion = targetBefore?.version ?? null;
      const baseContentLength = targetBefore?.content.length ?? null;
      const result = await stream.startStream({
        sessionId: args.sessionId,
        kind: "continue",
        url: `/api/sessions/${encodeURIComponent(args.sessionId)}/continue`,
        body: {
          targetNodeId: args.targetNodeId,
          ...(note && note.length > 0 ? { directorsNote: note } : {}),
        },
        targetNodeId: args.targetNodeId,
        baseTargetVersion,
        onDone: async () => {
          await refreshSessionAfterStream(args.sessionId);
        },
        onAborted: async (entry) => {
          await refreshSessionAfterStream(args.sessionId);
          const latest = queryClient.getQueryData<SessionDetailDto>(
            queryKeys.sessionDetail(args.sessionId),
          );
          const latestTarget = latest?.ancestry.find(
            (n) => n.id === args.targetNodeId,
          );
          const persisted =
            latestTarget !== undefined &&
            ((entry.baseTargetVersion !== null &&
              entry.baseTargetVersion !== undefined &&
              latestTarget.version > entry.baseTargetVersion) ||
              (baseContentLength !== null &&
                latestTarget.content.length > baseContentLength));
          if (persisted) {
            stream.clearAbortedEntry(args.sessionId);
          }
        },
      });
      if (!result.ok) {
        await invalidateSessionQueries(args.sessionId);
        toast.error("续写失败", result.message);
      }
      return result;
    },
    [
      invalidateSessionQueries,
      queryClient,
      refreshSessionAfterStream,
      stream,
      toast,
    ],
  );

  const stopTurn = useCallback(
    (sessionId: string) => {
      stream.stopStream(sessionId, true);
    },
    [stream],
  );

  const createSession = useCallback(
    async (args: {
      readonly characterId: string;
      readonly personaId?: string | null;
      readonly title?: string;
      readonly greetingIndex?: number;
      readonly executionMode?: ExecutionMode;
    }): Promise<SessionDetailDto | null> => {
      try {
        const defaultThinking = workspaceStorage.readDefaultThinkingPrefs();
        const initialSamplingParams = {
          ...(defaultThinking.reasoningEffort !== undefined
            ? { reasoningEffort: defaultThinking.reasoningEffort }
            : {}),
          ...(defaultThinking.thinkingBudgetTokens !== undefined
            ? { thinkingBudgetTokens: defaultThinking.thinkingBudgetTokens }
            : {}),
          ...(args.executionMode
            ? { executionMode: args.executionMode }
            : {}),
        };
        const hasInitialSamplingParams =
          Object.keys(initialSamplingParams).length > 0;
        const res = await apiClient.api.sessions.$post({
          json: {
            characterId: args.characterId,
            ...(args.personaId !== undefined
              ? { personaId: args.personaId }
              : {}),
            ...(args.title && args.title.trim().length > 0
              ? { title: args.title.trim() }
              : {}),
            greetingIndex: args.greetingIndex ?? 0,
            ...(hasInitialSamplingParams
              ? { samplingParams: initialSamplingParams }
              : {}),
          },
        });
        const detail = await readApiJson<SessionDetailDto>(res);
        upsertSessionIntoCaches(detail);
        void queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() });
        onSessionSelected?.(detail.session.id, detail.session.characterId);
        return detail;
      } catch (err) {
        toast.error("新建对话失败", formatActionError(err, "无法创建新对话"));
        return null;
      }
    },
    [onSessionSelected, queryClient, toast, upsertSessionIntoCaches],
  );

  const renameSession = useCallback(
    async (
      sessionId: string,
      nextTitle: string,
      expectedVersion?: number,
    ): Promise<boolean> => {
      const trimmed = nextTitle.trim();
      if (trimmed.length === 0) {
        return false;
      }
      await queryClient.cancelQueries({ queryKey: queryKeys.bootstrap() });
      const prevBootstrap = queryClient.getQueryData<BootstrapResponse>(
        queryKeys.bootstrap(),
      );
      const prevDetail = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(sessionId),
      );

      if (prevBootstrap) {
        queryClient.setQueryData<BootstrapResponse>(queryKeys.bootstrap(), {
          ...prevBootstrap,
          sessions: prevBootstrap.sessions.map((s) =>
            s.id === sessionId ? { ...s, title: trimmed } : s,
          ),
        });
      }
      if (prevDetail) {
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          {
            ...prevDetail,
            session: { ...prevDetail.session, title: trimmed },
          },
        );
      }

      try {
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            title: trimmed,
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        const updated = await readApiJson<SessionSummaryDto>(res);
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.map((s) =>
                    s.id === sessionId ? updated : s,
                  ),
                }
              : cur,
        );
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => (cur ? { ...cur, session: updated } : cur),
        );
        toast.success("已重命名对话");
        return true;
      } catch (err) {
        if (prevBootstrap) {
          queryClient.setQueryData(queryKeys.bootstrap(), prevBootstrap);
        }
        if (prevDetail) {
          queryClient.setQueryData(
            queryKeys.sessionDetail(sessionId),
            prevDetail,
          );
        }
        toast.error("重命名失败", formatActionError(err, "无法重命名对话"));
        return false;
      }
    },
    [queryClient, toast],
  );

  const deleteSession = useCallback(
    async (sessionId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"].$delete({
          param: { id: sessionId },
        });
        await assertApiOk(res);
        stream.clearAbortedEntry(sessionId);
        queryClient.removeQueries({
          queryKey: queryKeys.sessionDetail(sessionId),
        });
        queryClient.removeQueries({
          queryKey: queryKeys.sessionMemories(sessionId),
        });
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.filter((s) => s.id !== sessionId),
                }
              : cur,
        );
        onSessionDeleted?.(sessionId);
        toast.success("已删除对话");
        return true;
      } catch (err) {
        toast.error("删除失败", formatActionError(err, "无法删除对话"));
        return false;
      }
    },
    [onSessionDeleted, queryClient, stream, toast],
  );

  const exportSession = useCallback(
    async (
      sessionId: string,
      format: SessionExportFormat,
      fallbackTitle: string,
    ) => {
      try {
        const { blob, filename } = await downloadSessionExport(
          sessionId,
          format,
          fallbackTitle,
        );
        triggerBlobDownload(blob, filename);
        toast.success(`已导出 ${format.toUpperCase()}`);
      } catch (err) {
        toast.error("导出失败", formatActionError(err, "无法导出对话记录"));
      }
    },
    [toast],
  );

  const setExecutionMode = useCallback(
    async (
      sessionId: string,
      nextMode: ExecutionMode,
      expectedVersion?: number,
    ): Promise<boolean> => {
      await queryClient.cancelQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      });
      const prevDetail = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(sessionId),
      );
      if (prevDetail) {
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          {
            ...prevDetail,
            session: {
              ...prevDetail.session,
              samplingParams: {
                ...prevDetail.session.samplingParams,
                executionMode: nextMode,
              },
            },
          },
        );
      }

      try {
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            samplingParams: { executionMode: nextMode },
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        const updated = await readApiJson<SessionSummaryDto>(res);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => (cur ? { ...cur, session: updated } : cur),
        );
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.map((s) =>
                    s.id === sessionId ? updated : s,
                  ),
                }
              : cur,
        );
        return true;
      } catch (err) {
        if (prevDetail) {
          queryClient.setQueryData(
            queryKeys.sessionDetail(sessionId),
            prevDetail,
          );
        }
        toast.error("模式切换失败", formatActionError(err, "无法切换演绎模式"));
        return false;
      }
    },
    [queryClient, toast],
  );

  const setReasoningEffort = useCallback(
    async (
      sessionId: string,
      nextEffort: ReasoningEffort | null,
      expectedVersion?: number,
    ): Promise<boolean> => {
      setUpdatingReasoningSessionIds((prev) => {
        const next = new Set(prev);
        next.add(sessionId);
        return next;
      });
      await queryClient.cancelQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      });
      const prevDetail = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(sessionId),
      );
      if (prevDetail) {
        const nextParams = { ...prevDetail.session.samplingParams };
        if (nextEffort === null) {
          delete nextParams.reasoningEffort;
        } else {
          nextParams.reasoningEffort = nextEffort;
        }
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          {
            ...prevDetail,
            session: {
              ...prevDetail.session,
              samplingParams: nextParams,
            },
          },
        );
      }

      try {
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            samplingParams: { reasoningEffort: nextEffort },
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        const updated = await readApiJson<SessionSummaryDto>(res);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => (cur ? { ...cur, session: updated } : cur),
        );
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.map((s) =>
                    s.id === sessionId ? updated : s,
                  ),
                }
              : cur,
        );
        return true;
      } catch (err) {
        if (prevDetail) {
          queryClient.setQueryData(
            queryKeys.sessionDetail(sessionId),
            prevDetail,
          );
        }
        toast.error(
          "推理深度更新失败",
          formatActionError(err, "无法更新当前对话的推理深度"),
        );
        return false;
      } finally {
        setUpdatingReasoningSessionIds((prev) => {
          if (!prev.has(sessionId)) {
            return prev;
          }
          const next = new Set(prev);
          next.delete(sessionId);
          return next;
        });
      }
    },
    [queryClient, toast],
  );

  const setToolRetrievalArm = useCallback(
    async (
      sessionId: string,
      nextArm: ToolRetrievalArm | null,
      expectedVersion?: number,
    ): Promise<boolean> => {
      setUpdatingRetrievalArmSessionIds((prev) => {
        const next = new Set(prev);
        next.add(sessionId);
        return next;
      });
      await queryClient.cancelQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      });
      const prevDetail = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(sessionId),
      );
      if (prevDetail) {
        const nextParams = { ...prevDetail.session.samplingParams };
        if (nextArm === null) {
          delete nextParams.toolRetrievalArm;
        } else {
          nextParams.toolRetrievalArm = nextArm;
        }
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          {
            ...prevDetail,
            session: {
              ...prevDetail.session,
              samplingParams: nextParams,
            },
          },
        );
      }

      try {
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            samplingParams: { toolRetrievalArm: nextArm },
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        const updated = await readApiJson<SessionSummaryDto>(res);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => (cur ? { ...cur, session: updated } : cur),
        );
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.map((s) =>
                    s.id === sessionId ? updated : s,
                  ),
                }
              : cur,
        );
        return true;
      } catch (err) {
        if (prevDetail) {
          queryClient.setQueryData(
            queryKeys.sessionDetail(sessionId),
            prevDetail,
          );
        }
        toast.error(
          "设定检索方式更新失败",
          formatActionError(err, "无法更新当前对话的设定检索方式"),
        );
        return false;
      } finally {
        setUpdatingRetrievalArmSessionIds((prev) => {
          if (!prev.has(sessionId)) {
            return prev;
          }
          const next = new Set(prev);
          next.delete(sessionId);
          return next;
        });
      }
    },
    [queryClient, toast],
  );

  const toggleSessionLorePreference = useCallback(
    async (
      sessionId: string,
      entryId: string,
      kind: "pin" | "mute",
      entryTitle?: string,
    ): Promise<number | null> => {
      const cleanId = entryId.trim();
      if (cleanId.length === 0) {
        return null;
      }

      const readCachedSession = (): SessionSummaryDto | undefined => {
        const detail = queryClient.getQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
        );
        if (detail?.session) {
          return detail.session;
        }
        const bootstrap = queryClient.getQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
        );
        return bootstrap?.sessions.find((s) => s.id === sessionId);
      };

      const reconcileLoreCache = (authoritativeSession?: SessionSummaryDto) => {
        const base =
          loreBaselineRef.current.get(sessionId) ??
          extractLoreBaseline(authoritativeSession ?? readCachedSession());
        const queue = pendingLoreOpsRef.current.get(sessionId) ?? [];
        let projectedPinned = [...base.pinned];
        let projectedMuted = [...base.muted];
        for (const op of queue) {
          const step = applySingleLorePref(
            { pinned: projectedPinned, muted: projectedMuted },
            op.entryId,
            op.targetState,
          );
          if (step.ok) {
            projectedPinned = step.pinned;
            projectedMuted = step.muted;
          }
        }
        const applyToSession = (cur: SessionSummaryDto): SessionSummaryDto =>
          projectSessionLoreParams(
            authoritativeSession ?? cur,
            projectedPinned,
            projectedMuted,
            authoritativeSession?.version ?? base.version,
          );

        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => (cur ? { ...cur, session: applyToSession(cur.session) } : cur),
        );
        queryClient.setQueryData<BootstrapResponse>(
          queryKeys.bootstrap(),
          (cur) =>
            cur
              ? {
                  ...cur,
                  sessions: cur.sessions.map((s) =>
                    s.id === sessionId ? applyToSession(s) : s,
                  ),
                }
              : cur,
        );
      };

      const removePendingOp = (opId: number) => {
        const list = pendingLoreOpsRef.current.get(sessionId);
        if (!list) {
          return;
        }
        const filtered = list.filter((item) => item.opId !== opId);
        if (filtered.length === 0) {
          pendingLoreOpsRef.current.delete(sessionId);
        } else {
          pendingLoreOpsRef.current.set(sessionId, filtered);
        }
      };

      const notifyCapExceeded = (reason: "pin_cap" | "mute_cap") => {
        if (reason === "pin_cap") {
          toast.error("无法设为常驻", "单段对话最多固定 24 条世界书词条");
        } else {
          toast.error("无法设为静音", "单段对话最多静音 24 条世界书词条");
        }
      };

      const currentSession = readCachedSession();
      const curPinned = currentSession?.samplingParams.pinnedLoreEntryIds ?? [];
      const curMuted = currentSession?.samplingParams.mutedLoreEntryIds ?? [];
      const targetState: LorePrefState =
        kind === "pin"
          ? curPinned.includes(cleanId)
            ? "none"
            : "pinned"
          : curMuted.includes(cleanId)
            ? "none"
            : "muted";
      const enabledNext = targetState !== "none";

      const precheck = applySingleLorePref(
        { pinned: curPinned, muted: curMuted },
        cleanId,
        targetState,
      );
      if (!precheck.ok) {
        notifyCapExceeded(precheck.reason);
        return null;
      }

      const existingOps = pendingLoreOpsRef.current.get(sessionId);
      if (!existingOps || existingOps.length === 0) {
        loreBaselineRef.current.set(
          sessionId,
          extractLoreBaseline(currentSession),
        );
      }

      const opId = ++loreOpSeqRef.current;
      const nextOps = [...(existingOps ?? []), { opId, entryId: cleanId, targetState }];
      pendingLoreOpsRef.current.set(sessionId, nextOps);
      reconcileLoreCache();

      busyLoreCountsRef.current.set(
        cleanId,
        (busyLoreCountsRef.current.get(cleanId) ?? 0) + 1,
      );
      setBusyLoreEntryIds((prev) => {
        if (prev.has(cleanId)) {
          return prev;
        }
        const next = new Set(prev);
        next.add(cleanId);
        return next;
      });

      const sendSinglePatch = async (
        base: LoreBaseline,
      ): Promise<SessionSummaryDto | "cap_exceeded"> => {
        const applied = applySingleLorePref(base, cleanId, targetState);
        if (!applied.ok) {
          notifyCapExceeded(applied.reason);
          return "cap_exceeded";
        }
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            ...(base.version !== undefined
              ? { expectedVersion: base.version }
              : {}),
            samplingParams: {
              pinnedLoreEntryIds:
                applied.pinned.length > 0 ? applied.pinned : null,
              mutedLoreEntryIds:
                applied.muted.length > 0 ? applied.muted : null,
            },
          },
        });
        return readApiJson<SessionSummaryDto>(res);
      };

      const previousChain =
        loreQueueRef.current.get(sessionId) ?? Promise.resolve();
      let resultVersion: number | null = null;
      let currentChain!: Promise<void>;
      currentChain = previousChain
        .catch(() => undefined)
        .then(async () => {
          await queryClient.cancelQueries({
            queryKey: queryKeys.sessionDetail(sessionId),
          });
          const latestBaseline =
            loreBaselineRef.current.get(sessionId) ??
            extractLoreBaseline(readCachedSession());
          let outcome: SessionSummaryDto | "cap_exceeded";
          try {
            outcome = await sendSinglePatch(latestBaseline);
          } catch (err) {
            if (!isConflictError(err)) {
              throw err;
            }
            const freshRes = await apiClient.api.sessions[":id"].$get({
              param: { id: sessionId },
            });
            const freshDetail = await readApiJson<SessionDetailDto>(freshRes);
            const freshBaseline = extractLoreBaseline(freshDetail.session);
            loreBaselineRef.current.set(sessionId, freshBaseline);
            reconcileLoreCache(freshDetail.session);
            outcome = await sendSinglePatch(freshBaseline);
          }

          if (outcome === "cap_exceeded") {
            removePendingOp(opId);
            reconcileLoreCache();
            resultVersion = null;
            return;
          }

          loreBaselineRef.current.set(sessionId, extractLoreBaseline(outcome));
          removePendingOp(opId);
          reconcileLoreCache(outcome);
          void queryClient.invalidateQueries({
            queryKey: queryKeys.promptInspectorSession(sessionId),
          });
          const label = entryTitle?.trim()
            ? `「${entryTitle.trim()}」`
            : "该词条";
          if (kind === "pin") {
            toast.success(
              enabledNext
                ? `已将${label}设为本会话常驻`
                : `已取消${label}的本会话常驻`,
            );
          } else {
            toast.success(
              enabledNext
                ? `已在本会话静音${label}`
                : `已取消${label}的本会话静音`,
            );
          }
          resultVersion = outcome.version;
        })
        .catch((err: unknown) => {
          removePendingOp(opId);
          reconcileLoreCache();
          toast.error(
            "词条偏好更新失败",
            formatActionError(err, "无法更新当前对话的世界书偏好"),
          );
          resultVersion = null;
        })
        .finally(() => {
          const remaining = pendingLoreOpsRef.current.get(sessionId);
          if (!remaining || remaining.length === 0) {
            loreBaselineRef.current.delete(sessionId);
          }
          if (loreQueueRef.current.get(sessionId) === currentChain) {
            loreQueueRef.current.delete(sessionId);
          }
          const nextCount = (busyLoreCountsRef.current.get(cleanId) ?? 1) - 1;
          if (nextCount <= 0) {
            busyLoreCountsRef.current.delete(cleanId);
            setBusyLoreEntryIds((prev) => {
              if (!prev.has(cleanId)) {
                return prev;
              }
              const next = new Set(prev);
              next.delete(cleanId);
              return next;
            });
          } else {
            busyLoreCountsRef.current.set(cleanId, nextCount);
          }
        });

      loreQueueRef.current.set(sessionId, currentChain);
      await currentChain;
      return resultVersion;
    },
    [queryClient, toast],
  );

  const toggleStar = useCallback(
    async (sessionId: string, nodeId: string, starred: boolean) => {
      await queryClient.cancelQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      });
      const prevDetail = queryClient.getQueryData<SessionDetailDto>(
        queryKeys.sessionDetail(sessionId),
      );
      if (prevDetail) {
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          {
            ...prevDetail,
            ancestry: prevDetail.ancestry.map((n) =>
              n.id === nodeId ? { ...n, starred } : n,
            ),
          },
        );
      }
      try {
        const res = await apiClient.api.sessions[":id"].messages[
          ":nodeId"
        ].star.$patch({
          param: { id: sessionId, nodeId },
          json: { starred },
        });
        const updated = await readApiJson<MessageNodeDto>(res);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) =>
            cur
              ? {
                  ...cur,
                  ancestry: cur.ancestry.map((n) =>
                    n.id === nodeId ? updated : n,
                  ),
                }
              : cur,
        );
        if (starred) {
          void queryClient.invalidateQueries({
            queryKey: queryKeys.sessionMemories(sessionId),
          });
        }
        return true;
      } catch (err) {
        if (prevDetail) {
          queryClient.setQueryData(
            queryKeys.sessionDetail(sessionId),
            prevDetail,
          );
        }
        toast.error("星标操作失败", formatActionError(err, "无法更新星标状态"));
        return false;
      }
    },
    [queryClient, toast],
  );

  const editMessage = useCallback(
    async (
      sessionId: string,
      nodeId: string,
      content: string,
      expectedVersion?: number,
    ): Promise<boolean> => {
      if (content.length === 0) {
        return false;
      }
      try {
        const res = await apiClient.api.sessions[":id"].messages[
          ":nodeId"
        ].$patch({
          param: { id: sessionId, nodeId },
          json: {
            content,
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        const updated = await readApiJson<MessageNodeDto>(res);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) =>
            cur
              ? {
                  ...cur,
                  ancestry: cur.ancestry.map((n) =>
                    n.id === nodeId ? updated : n,
                  ),
                }
              : cur,
        );
        toast.success("已保存修改");
        return true;
      } catch (err) {
        toast.error("保存失败", formatActionError(err, "无法更新消息内容"));
        return false;
      }
    },
    [queryClient, toast],
  );

  const selectBranch = useCallback(
    async (sessionId: string, nodeId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"]["select-branch"].$post({
          param: { id: sessionId },
          json: { nodeId },
        });
        const detail = await readApiJson<SessionDetailDto>(res);
        stream.clearAbortedEntry(sessionId);
        queryClient.setQueryData(queryKeys.sessionDetail(sessionId), detail);
        void queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemories(sessionId),
        });
        return true;
      } catch (err) {
        toast.error("切换分支失败", formatActionError(err, "无法切换世界线分支"));
        return false;
      }
    },
    [queryClient, stream, toast],
  );

  const switchGreeting = useCallback(
    async (sessionId: string, greetingIndex: number): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"]["switch-greeting"].$post(
          {
            param: { id: sessionId },
            json: { greetingIndex },
          },
        );
        const detail = await readApiJson<SessionDetailDto>(res);
        queryClient.setQueryData(queryKeys.sessionDetail(sessionId), detail);
        return true;
      } catch (err) {
        toast.error("切换开场白失败", formatActionError(err, "无法切换开场白"));
        return false;
      }
    },
    [queryClient, toast],
  );

  const forkFromNode = useCallback(
    async (sessionId: string, fromNodeId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"].fork.$post({
          param: { id: sessionId },
          json: { fromNodeId },
        });
        const detail = await readApiJson<SessionDetailDto>(res);
        upsertSessionIntoCaches(detail);
        void queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() });
        onSessionSelected?.(detail.session.id, detail.session.characterId);
        toast.success("已分叉新对话", detail.session.title);
        return true;
      } catch (err) {
        toast.error("分叉失败", formatActionError(err, "无法从该轮次分叉"));
        return false;
      }
    },
    [onSessionSelected, queryClient, toast, upsertSessionIntoCaches],
  );

  const loopForkFromNode = useCallback(
    async (sessionId: string, fromNodeId: string): Promise<boolean> => {
      try {
        const detail = await loopForkSession(sessionId, { fromNodeId });
        upsertSessionIntoCaches(detail);
        void queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() });
        void queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemories(detail.session.id),
        });
        onSessionSelected?.(detail.session.id, detail.session.characterId);
        toast.success(
          `已开启第 ${String(detail.session.loopCount)} 次轮回`,
          "仅你保留了后续记忆，角色不知情",
        );
        return true;
      } catch (err) {
        toast.error("轮回失败", formatActionError(err, "无法开启轮回分支"));
        return false;
      }
    },
    [onSessionSelected, queryClient, toast, upsertSessionIntoCaches],
  );

  const deleteSubtree = useCallback(
    async (sessionId: string, nodeId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"].messages[
          ":nodeId"
        ].$delete({
          param: { id: sessionId, nodeId },
        });
        const result = await readApiJson<DeleteMessageNodeResponse>(res);
        stream.clearAbortedEntry(sessionId);
        queryClient.setQueryData<SessionDetailDto>(
          queryKeys.sessionDetail(sessionId),
          (cur) => ({
            session: result.session,
            ancestry: result.ancestry,
            activeWorldSnapshot: cur?.activeWorldSnapshot ?? null,
            sleepPending: false,
            serverNowMs: result.serverNowMs,
          }),
        );
        void invalidateSessionQueries(sessionId);
        toast.success(`已删除 ${String(result.deletedNodeIds.length)} 条消息`);
        return true;
      } catch (err) {
        toast.error("删除失败", formatActionError(err, "无法删除消息子树"));
        return false;
      }
    },
    [invalidateSessionQueries, queryClient, stream, toast],
  );

  return {
    sendTurn,
    swipeNode,
    continueTurn,
    stopTurn,
    createSession,
    renameSession,
    deleteSession,
    exportSession,
    setExecutionMode,
    setReasoningEffort,
    updatingReasoningSessionIds,
    setToolRetrievalArm,
    updatingRetrievalArmSessionIds,
    busyLoreEntryIds,
    toggleSessionLorePreference,
    toggleStar,
    editMessage,
    selectBranch,
    switchGreeting,
    forkFromNode,
    loopForkFromNode,
    deleteSubtree,
    invalidateSessionQueries,
  } as const;
}
