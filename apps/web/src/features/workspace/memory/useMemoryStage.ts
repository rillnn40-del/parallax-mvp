import type {
  CreateMemoryInput,
  MemoryCategory,
  MemoryGraphPayload,
  MemoryItemDto,
  MemoryReindexResponse,
  SessionMemoriesResponse,
  UpdateMemoryInput,
} from "@parallax/shared";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import {
  ApiHttpError,
  apiClient,
  assertApiOk,
  isConflictError,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { type EclipsePhase, getMemoryPhaseMeta } from "../shared/Motifs.tsx";
import {
  MEMORY_CATEGORY_LABELS as SHARED_MEMORY_CATEGORY_LABELS,
  MEMORY_EPISTEMIC_LABELS,
} from "../shared/copy.ts";

export type MemoryPhaseFilter = "all" | EclipsePhase;

export const MEMORY_CATEGORY_LABELS: Readonly<Record<MemoryCategory, string>> =
  SHARED_MEMORY_CATEGORY_LABELS;

export const MEMORY_CATEGORY_OPTIONS: ReadonlyArray<{
  readonly value: MemoryCategory;
  readonly label: string;
}> = [
  { value: "fact", label: SHARED_MEMORY_CATEGORY_LABELS.fact },
  { value: "episodic", label: SHARED_MEMORY_CATEGORY_LABELS.episodic },
  { value: "relationship", label: SHARED_MEMORY_CATEGORY_LABELS.relationship },
  { value: "world_state", label: SHARED_MEMORY_CATEGORY_LABELS.world_state },
];

export const PHASE_FILTER_OPTIONS: ReadonlyArray<{
  readonly value: MemoryPhaseFilter;
  readonly label: string;
  readonly glyph?: EclipsePhase;
}> = [
  { value: "all", label: "全部" },
  { value: "fact", label: MEMORY_EPISTEMIC_LABELS.fact, glyph: "fact" },
  { value: "belief", label: MEMORY_EPISTEMIC_LABELS.belief, glyph: "belief" },
  { value: "lie", label: MEMORY_EPISTEMIC_LABELS.lie, glyph: "lie" },
  { value: "loop", label: "跨轮回", glyph: "loop" },
];

export function matchesMemoryPhaseFilter(
  memory: MemoryItemDto,
  filter: MemoryPhaseFilter,
): boolean {
  if (filter === "all") {
    return true;
  }
  if (filter === "loop") {
    return Boolean(memory.isLoopCarryover);
  }
  return getMemoryPhaseMeta(memory).phase === filter;
}

export function countMemoriesByPhase(
  memories: readonly MemoryItemDto[],
): Readonly<Record<MemoryPhaseFilter, number>> {
  let fact = 0;
  let belief = 0;
  let lie = 0;
  let loop = 0;
  for (const mem of memories) {
    const phase = getMemoryPhaseMeta(mem).phase;
    if (phase === "loop") {
      loop += 1;
    } else if (phase === "belief") {
      belief += 1;
    } else if (phase === "lie") {
      lie += 1;
    } else {
      fact += 1;
    }
  }
  return {
    all: memories.length,
    fact,
    belief,
    lie,
    loop,
  };
}

export function filterMemoryGraphPayload(
  payload: MemoryGraphPayload | null,
  memories: readonly MemoryItemDto[],
  filter: MemoryPhaseFilter,
): MemoryGraphPayload | null {
  if (!payload || filter === "all") {
    return payload;
  }
  const byId = new Map<string, MemoryItemDto>();
  for (const mem of memories) {
    byId.set(mem.id, mem);
  }
  const keptNodes = payload.nodes.filter((node) => {
    const meta = byId.get(node.id);
    if (!meta) {
      return false;
    }
    return matchesMemoryPhaseFilter(meta, filter);
  });
  const keptIds = new Set(keptNodes.map((n) => n.id));
  const keptEdges = payload.edges.filter(
    (edge) =>
      keptIds.has(edge.sourceMemoryId) && keptIds.has(edge.targetMemoryId),
  );
  return {
    ...payload,
    nodes: keptNodes,
    edges: keptEdges,
  };
}

export type MemoryMutationResult =
  | { readonly ok: true; readonly item: MemoryItemDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
      readonly isStreamLocked: boolean;
    };

function classifyMemoryError(
  err: unknown,
  fallback: string,
): {
  readonly message: string;
  readonly isConflict: boolean;
  readonly isStreamLocked: boolean;
} {
  if (isConflictError(err)) {
    return {
      message: "这条记忆已在别处更新，请刷新最新内容或保留本地草稿。",
      isConflict: true,
      isStreamLocked: false,
    };
  }
  if (
    err instanceof ApiHttpError &&
    (err.status === 409 || err.code === "SESSION_STREAM_ACTIVE")
  ) {
    return {
      message: "当前会话正在生成中，请先停止后再修改记忆。",
      isConflict: false,
      isStreamLocked: true,
    };
  }
  return {
    message:
      err instanceof Error && err.message.trim().length > 0
        ? err.message
        : fallback,
    isConflict: false,
    isStreamLocked: false,
  };
}

export interface UseMemoryStageOptions {
  readonly sessionId: string | null;
  readonly loadGraph?: boolean;
}

export function useMemoryStage({
  sessionId,
  loadGraph = false,
}: UseMemoryStageOptions) {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const [isReindexing, setIsReindexing] = useState(false);

  const graphQuery = useQuery<MemoryGraphPayload>({
    queryKey: queryKeys.sessionMemoryGraph(sessionId),
    enabled: Boolean(sessionId) && loadGraph,
    placeholderData: keepPreviousData,
    queryFn: async () => {
      if (!sessionId) {
        throw new Error("Missing session ID");
      }
      const res = await apiClient.api.sessions[":id"]["memory-graph"].$get({
        param: { id: sessionId },
      });
      return readApiJson<MemoryGraphPayload>(res);
    },
  });

  const invalidateMemoryQueries = useCallback(
    async (targetSessionId: string | null) => {
      if (!targetSessionId) {
        return;
      }
      await Promise.all([
        queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemories(targetSessionId),
        }),
        queryClient.invalidateQueries({
          queryKey: queryKeys.sessionMemoryGraph(targetSessionId),
        }),
      ]);
    },
    [queryClient],
  );

  const createMemory = useCallback(
    async (input: CreateMemoryInput): Promise<MemoryMutationResult> => {
      if (!sessionId) {
        return {
          ok: false,
          message: "请先选择一个活跃会话。",
          isConflict: false,
          isStreamLocked: false,
        };
      }
      try {
        const res = await apiClient.api.sessions[":id"].memories.$post({
          param: { id: sessionId },
          json: input,
        });
        const item = await readApiJson<MemoryItemDto>(res);
        await invalidateMemoryQueries(sessionId);
        toast.success("已新增记忆");
        return { ok: true, item };
      } catch (err) {
        const classified = classifyMemoryError(err, "无法新增记忆");
        toast.error("新增记忆失败", classified.message);
        return { ok: false, ...classified };
      }
    },
    [invalidateMemoryQueries, sessionId, toast],
  );

  const updateMemory = useCallback(
    async (
      memoryId: string,
      input: UpdateMemoryInput,
    ): Promise<MemoryMutationResult> => {
      try {
        const res = await apiClient.api.memories[":id"].$patch({
          param: { id: memoryId },
          json: input,
        });
        const item = await readApiJson<MemoryItemDto>(res);
        if (sessionId) {
          queryClient.setQueryData<SessionMemoriesResponse>(
            queryKeys.sessionMemories(sessionId),
            (cur) =>
              cur
                ? {
                    ...cur,
                    memories: cur.memories.map((m) =>
                      m.id === item.id ? item : m,
                    ),
                  }
                : cur,
          );
        }
        await invalidateMemoryQueries(sessionId);
        toast.success("已保存记忆改动");
        return { ok: true, item };
      } catch (err) {
        const classified = classifyMemoryError(err, "无法保存记忆改动");
        if (!classified.isConflict) {
          toast.error("保存失败", classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [invalidateMemoryQueries, sessionId, toast],
  );

  const deleteMemory = useCallback(
    async (memoryId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.memories[":id"].$delete({
          param: { id: memoryId },
        });
        await assertApiOk(res);
        await invalidateMemoryQueries(sessionId);
        toast.success("已删除记忆");
        return true;
      } catch (err) {
        const classified = classifyMemoryError(err, "无法删除记忆");
        toast.error("删除失败", classified.message);
        return false;
      }
    },
    [invalidateMemoryQueries, sessionId, toast],
  );

  const reindexMemories =
    useCallback(async (): Promise<MemoryReindexResponse | null> => {
      if (isReindexing) {
        return null;
      }
      setIsReindexing(true);
      try {
        const res = await apiClient.api.memory.reindex.$post();
        const result = await readApiJson<MemoryReindexResponse>(res);
        await invalidateMemoryQueries(sessionId);
        const backendNote =
          result.vectorBackend === "sqlite-vec" ? "语义向量索引" : "全文检索模式";
        toast.success(
          `已重建 ${String(result.reindexedCount)} 条记忆索引`,
          backendNote,
        );
        return result;
      } catch (err) {
        const classified = classifyMemoryError(err, "无法重建索引");
        toast.error("重建索引失败", classified.message);
        return null;
      } finally {
        setIsReindexing(false);
      }
    },
    [invalidateMemoryQueries, isReindexing, sessionId, toast],
  );

  const rawGraph = graphQuery.data;
  const graphPayload =
    sessionId && rawGraph && rawGraph.sessionId === sessionId
      ? rawGraph
      : null;

  return {
    graphQuery,
    graphPayload,
    isReindexing,
    createMemory,
    updateMemory,
    deleteMemory,
    reindexMemories,
    invalidateMemoryQueries,
  } as const;
}
