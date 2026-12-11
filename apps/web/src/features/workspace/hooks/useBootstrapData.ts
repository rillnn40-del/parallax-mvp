import type {
  BootstrapResponse,
  LorebookDto,
  PromptPresetsResponse,
  SessionDetailDto,
  SessionMemoriesResponse,
} from "@parallax/shared";
import { type QueryClient, keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import {
  apiClient,
  fetchPromptPresets,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";

export async function fetchBootstrap(): Promise<BootstrapResponse> {
  const res = await apiClient.api.bootstrap.$get();
  return readApiJson<BootstrapResponse>(res);
}

export async function fetchSessionDetail(
  sessionId: string,
): Promise<SessionDetailDto> {
  const res = await apiClient.api.sessions[":id"].$get({
    param: { id: sessionId },
  });
  return readApiJson<SessionDetailDto>(res);
}

export async function fetchSessionMemories(
  sessionId: string,
): Promise<SessionMemoriesResponse> {
  const res = await apiClient.api.sessions[":id"].memories.$get({
    param: { id: sessionId },
  });
  return readApiJson<SessionMemoriesResponse>(res);
}

/**
 * Prefetches `/app` bootstrap data and the target session's detail + memories
 * into TanStack Query cache (triggered on intent hover from `/` or route entry).
 * Swallows transport errors so offline `/app` navigation still renders its own retry UI.
 */
export async function prefetchWorkspaceRouteData(
  queryClient: QueryClient,
  requestedSessionId?: string,
): Promise<void> {
  try {
    const bootstrap = await queryClient.fetchQuery({
      queryKey: queryKeys.bootstrap(),
      queryFn: fetchBootstrap,
      staleTime: 10_000,
    });
    const targetSessionId =
      requestedSessionId &&
      bootstrap.sessions.some((s) => s.id === requestedSessionId)
        ? requestedSessionId
        : [...bootstrap.sessions].sort(
            (a, b) => b.updatedAtMs - a.updatedAtMs,
          )[0]?.id;
    if (!targetSessionId) {
      return;
    }
    await Promise.allSettled([
      queryClient.prefetchQuery({
        queryKey: queryKeys.sessionDetail(targetSessionId),
        queryFn: () => fetchSessionDetail(targetSessionId),
        staleTime: 10_000,
      }),
      queryClient.prefetchQuery({
        queryKey: queryKeys.sessionMemories(targetSessionId),
        queryFn: () => fetchSessionMemories(targetSessionId),
        staleTime: 10_000,
      }),
    ]);
  } catch {
    // Non-fatal: WorkspaceShell surfaces connectivity errors via bootstrapQuery.
  }
}

export interface UseBootstrapDataOptions {
  readonly activeSessionId: string | null;
  readonly loadCatalogCounts?: boolean;
}

export interface LorebooksListResponse {
  readonly lorebooks: readonly LorebookDto[];
  readonly serverNowMs: number;
}

export function useBootstrapData({
  activeSessionId,
  loadCatalogCounts = false,
}: UseBootstrapDataOptions) {
  const bootstrapQuery = useQuery<BootstrapResponse>({
    queryKey: queryKeys.bootstrap(),
    placeholderData: keepPreviousData,
    queryFn: fetchBootstrap,
  });

  const sessionDetailQuery = useQuery<SessionDetailDto>({
    queryKey: queryKeys.sessionDetail(activeSessionId),
    enabled: Boolean(activeSessionId),
    placeholderData: keepPreviousData,
    queryFn: async () => {
      if (!activeSessionId) {
        throw new Error("Missing active session ID");
      }
      return fetchSessionDetail(activeSessionId);
    },
  });

  const sessionMemoriesQuery = useQuery<SessionMemoriesResponse>({
    queryKey: queryKeys.sessionMemories(activeSessionId),
    enabled: Boolean(activeSessionId),
    placeholderData: keepPreviousData,
    queryFn: async () => {
      if (!activeSessionId) {
        throw new Error("Missing active session ID");
      }
      return fetchSessionMemories(activeSessionId);
    },
  });

  const lorebooksQuery = useQuery<LorebooksListResponse>({
    queryKey: queryKeys.lorebooks(null),
    enabled: loadCatalogCounts,
    staleTime: 30_000,
    retry: false,
    placeholderData: keepPreviousData,
    queryFn: async () => {
      const res = await apiClient.api.lorebooks.$get();
      return readApiJson<LorebooksListResponse>(res);
    },
  });

  const presetsQuery = useQuery<PromptPresetsResponse>({
    queryKey: queryKeys.presets(),
    enabled: loadCatalogCounts,
    staleTime: 30_000,
    retry: false,
    placeholderData: keepPreviousData,
    queryFn: () => fetchPromptPresets(),
  });

  const serverOffsetMs = useMemo(() => {
    const candidates: ReadonlyArray<{
      readonly serverNow: number | undefined;
      readonly updatedAt: number;
    }> = [
      {
        serverNow: sessionDetailQuery.data?.serverNowMs,
        updatedAt: sessionDetailQuery.dataUpdatedAt,
      },
      {
        serverNow: sessionMemoriesQuery.data?.serverNowMs,
        updatedAt: sessionMemoriesQuery.dataUpdatedAt,
      },
      {
        serverNow: bootstrapQuery.data?.serverNowMs,
        updatedAt: bootstrapQuery.dataUpdatedAt,
      },
    ];
    let best: { readonly serverNow: number; readonly updatedAt: number } | null =
      null;
    for (const c of candidates) {
      if (
        c.serverNow !== undefined &&
        Number.isFinite(c.serverNow) &&
        c.updatedAt > 0 &&
        (!best || c.updatedAt > best.updatedAt)
      ) {
        best = { serverNow: c.serverNow, updatedAt: c.updatedAt };
      }
    }
    return best ? best.serverNow - best.updatedAt : 0;
  }, [
    bootstrapQuery.data?.serverNowMs,
    bootstrapQuery.dataUpdatedAt,
    sessionDetailQuery.data?.serverNowMs,
    sessionDetailQuery.dataUpdatedAt,
    sessionMemoriesQuery.data?.serverNowMs,
    sessionMemoriesQuery.dataUpdatedAt,
  ]);

  const rawDetail = sessionDetailQuery.data;
  const activeSessionDetail =
    activeSessionId && rawDetail && rawDetail.session.id === activeSessionId
      ? rawDetail
      : undefined;

  const isSwitchingSession = Boolean(
    activeSessionId && rawDetail && rawDetail.session.id !== activeSessionId,
  );

  const freshMemoriesData =
    activeSessionId && !sessionMemoriesQuery.isPlaceholderData
      ? sessionMemoriesQuery.data
      : undefined;

  const pendingExtractionCount = freshMemoriesData?.pendingExtractionCount ?? 0;

  const sleepPending = activeSessionDetail?.sleepPending ?? false;

  return {
    bootstrapQuery,
    bootstrap: bootstrapQuery.data,
    sessionDetailQuery,
    /** Matches the current `activeSessionId` strictly (undefined only before first fetch of that ID). */
    activeSessionDetail,
    /** Preserved previous session detail for zero-flash visual transitions. */
    displaySessionDetail: activeSessionId ? rawDetail : undefined,
    isSwitchingSession,
    sessionMemoriesQuery,
    sessionMemories: freshMemoriesData?.memories ?? [],
    pendingExtractionCount,
    sleepPending,
    lorebooksQuery,
    lorebooks: lorebooksQuery.data?.lorebooks,
    presetsQuery,
    presets: presetsQuery.data?.presets,
    serverOffsetMs,
  } as const;
}
