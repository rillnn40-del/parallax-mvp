import type {
  CreateProviderInput,
  ModelSlot,
  ModelSlotBindingDto,
  ProbeKind,
  ProbeProviderInput,
  ProbeProviderResponse,
  ProviderKind,
  ProviderProfileDto,
  UpdateProviderInput,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import {
  apiClient,
  assertApiOk,
  isConflictError,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { workspaceStorage } from "../shared/storage.ts";

export const PROVIDER_KIND_LABELS: Readonly<Record<ProviderKind, string>> = {
  "openai-compatible": "OpenAI 兼容",
  anthropic: "Anthropic 原生",
  google: "Google Gemini",
  faux: "本地模拟",
};

export const PROVIDER_KIND_OPTIONS: ReadonlyArray<{
  readonly value: ProviderKind;
  readonly label: string;
  readonly defaultBaseUrl: string;
}> = [
  {
    value: "openai-compatible",
    label: "OpenAI 兼容接口",
    defaultBaseUrl: "https://api.openai.com/v1",
  },
  {
    value: "anthropic",
    label: "Anthropic 原生接口",
    defaultBaseUrl: "https://api.anthropic.com",
  },
  {
    value: "google",
    label: "Google Gemini 原生接口",
    defaultBaseUrl: "https://generativelanguage.googleapis.com",
  },
  {
    value: "faux",
    label: "本地模拟端点（离线测试）",
    defaultBaseUrl: "faux://local",
  },
];

export const MODEL_SLOT_META: ReadonlyArray<{
  readonly slot: ModelSlot;
  readonly label: string;
  readonly description: string;
  readonly emptyFallback?: string;
  readonly probeKind: ProbeKind;
}> = [
  {
    slot: "chat",
    label: "主对话",
    description: "承担核心角色扮演回复、续写、重掷与帮写生成。",
    probeKind: "chat",
  },
  {
    slot: "director",
    label: "离线索引",
    description:
      "用于世界书「重建索引」时的目录摘要与别名提取；未单独绑定时顺延至记忆整理或主对话。",
    emptyFallback: "自动顺延",
    probeKind: "chat",
  },
  {
    slot: "memory",
    label: "记忆整理",
    description: "抽取候选记忆、判定知晓范围并归纳阶段剧情摘要。",
    emptyFallback: "跟随主对话",
    probeKind: "chat",
  },
  {
    slot: "embedding",
    label: "语义向量",
    description: "生成记忆向量以支持语义召回与三维星图投影。",
    emptyFallback: "仅本地全文检索",
    probeKind: "embedding",
  },
  {
    slot: "rerank",
    label: "重排模型",
    description:
      "用于对查档候选做二次精排，提升多条件设定检索准确度；留空则直接使用混合排序。",
    emptyFallback: "暂不启用",
    probeKind: "auto",
  },
  {
    slot: "image",
    label: "场景插画",
    description: "预留给多模态视觉与场景配图扩展。",
    emptyFallback: "暂不启用",
    probeKind: "auto",
  },
];

export const PROBE_KIND_OPTIONS: ReadonlyArray<{
  readonly value: ProbeKind;
  readonly label: string;
}> = [
  { value: "auto", label: "自动探测" },
  { value: "chat", label: "对话接口" },
  { value: "embedding", label: "向量接口" },
];

export type ProviderMutationResult =
  | { readonly ok: true; readonly provider: ProviderProfileDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
    };

function classifyProviderError(
  err: unknown,
  fallback: string,
): { readonly message: string; readonly isConflict: boolean } {
  if (isConflictError(err)) {
    return {
      message: "该模型端点已在别处更新，请刷新最新内容或保留本地草稿。",
      isConflict: true,
    };
  }
  return {
    message:
      err instanceof Error && err.message.trim().length > 0
        ? err.message
        : fallback,
    isConflict: false,
  };
}

export function useProviders() {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const [probeResults, setProbeResults] = useState<
    Readonly<Record<string, ProbeProviderResponse>>
  >({});
  const [probedModels, setProbedModels] = useState<
    Readonly<Record<string, readonly string[]>>
  >(() => workspaceStorage.readProbedModels());
  const [probingKey, setProbingKey] = useState<string | null>(null);

  const createProvider = useCallback(
    async (input: CreateProviderInput): Promise<ProviderMutationResult> => {
      try {
        const res = await apiClient.api.providers.$post({ json: input });
        const created = await readApiJson<ProviderProfileDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(`已添加端点「${created.name}」`);
        return { ok: true, provider: created };
      } catch (err) {
        const classified = classifyProviderError(err, "添加模型端点失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const updateProvider = useCallback(
    async (
      id: string,
      input: UpdateProviderInput,
    ): Promise<ProviderMutationResult> => {
      try {
        const res = await apiClient.api.providers[":id"].$patch({
          param: { id },
          json: input,
        });
        const updated = await readApiJson<ProviderProfileDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(`已保存端点「${updated.name}」`);
        return { ok: true, provider: updated };
      } catch (err) {
        const classified = classifyProviderError(err, "保存模型端点失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const deleteProvider = useCallback(
    async (id: string, name?: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.providers[":id"].$delete({
          param: { id },
        });
        await assertApiOk(res);
        workspaceStorage.removeProbedModels(id);
        setProbedModels((prev) => {
          if (!(id in prev)) {
            return prev;
          }
          const next = { ...prev };
          delete next[id];
          return next;
        });
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(name ? `已删除端点「${name}」` : "已删除模型端点");
        return true;
      } catch (err) {
        const classified = classifyProviderError(err, "删除模型端点失败");
        toast.error(classified.message);
        return false;
      }
    },
    [queryClient, toast],
  );

  const bindSlot = useCallback(
    async (
      slot: ModelSlot,
      providerId: string | null,
      modelId: string,
    ): Promise<boolean> => {
      try {
        const res = await apiClient.api.providers.slots[":slot"].$put({
          param: { slot },
          json: {
            providerId,
            modelId: providerId ? modelId.trim() : "",
          },
        });
        await readApiJson<ModelSlotBindingDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        const label =
          MODEL_SLOT_META.find((m) => m.slot === slot)?.label ?? slot;
        toast.success(
          providerId ? `已更新「${label}」槽位绑定` : `已清空「${label}」槽位`,
        );
        return true;
      } catch (err) {
        const classified = classifyProviderError(err, "更新槽位绑定失败");
        toast.error(classified.message);
        return false;
      }
    },
    [queryClient, toast],
  );

  const probeEndpoint = useCallback(
    async (
      input: ProbeProviderInput,
      options?: {
        readonly cacheKey?: string;
        readonly label?: string;
      },
    ): Promise<ProbeProviderResponse | null> => {
      const key = options?.cacheKey ?? input.providerId ?? "draft";
      setProbingKey(key);
      try {
        const res = await apiClient.api.providers.probe.$post({ json: input });
        const result = await readApiJson<ProbeProviderResponse>(res);
        if (options?.cacheKey || input.providerId) {
          const targetId = options?.cacheKey ?? input.providerId ?? "";
          if (targetId) {
            setProbeResults((prev) => ({ ...prev, [targetId]: result }));
            if (result.models.length > 0) {
              workspaceStorage.writeProbedModels(targetId, result.models);
              setProbedModels((prev) => ({
                ...prev,
                [targetId]: result.models,
              }));
            }
          }
        }
        if (result.ok) {
          const countHint =
            result.models.length > 0
              ? `，发现 ${String(result.models.length)} 个模型`
              : "";
          toast.success(
            `${options?.label ? `「${options.label}」` : "端点"}连通正常（${String(result.latencyMs)} ms${countHint}）`,
          );
        } else {
          toast.error(result.detail || "端点探测失败");
        }
        return result;
      } catch (err) {
        const msg =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "端点探测请求失败";
        toast.error(msg);
        return null;
      } finally {
        setProbingKey((prev) => (prev === key ? null : prev));
      }
    },
    [toast],
  );

  return {
    probeResults,
    probedModels,
    probingKey,
    createProvider,
    updateProvider,
    deleteProvider,
    bindSlot,
    probeEndpoint,
  } as const;
}
