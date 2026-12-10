import type {
  CreatePromptPresetInput,
  MessageRole,
  PromptBlockDto,
  PromptBlockInput,
  PromptPresetDto,
  PromptPresetsResponse,
  ReplacePromptBlocksInput,
  UpdatePromptPresetInput,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import {
  createPromptPreset,
  deletePromptPreset,
  isConflictError,
  replacePromptPresetBlocks,
  updatePromptPreset,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";

export const CORE_ANCHOR_IDENTIFIERS: ReadonlySet<string> = new Set([
  "main_system",
  "character_core",
  "world_knowledge",
  "chat_history",
  "sandwich_tail",
]);

export const CORE_ANCHOR_DESCRIPTIONS: Readonly<Record<string, string>> = {
  main_system: "核心叙事主指令，位于静态前缀最前端。",
  character_core: "自动注入角色简介、性格、场景、对话示例与当前扮演人设。",
  world_knowledge: "按双池弹性配额自动注入本轮命中的世界书词条与召回记忆。",
  chat_history: "自动插入前情摘要与近期完整对话消息。",
  sandwich_tail: "自动附加历史后置指令、防抢戏边界与单轮导演提示。",
};

export const PRESET_MACRO_CHIPS: ReadonlyArray<{
  readonly label: string;
  readonly snippet: string;
}> = [
  { label: "角色名", snippet: "{{char}}" },
  { label: "扮演名", snippet: "{{user}}" },
  { label: "随机择一", snippet: "{{random:选项A,选项B}}" },
];

export const BLOCK_ROLE_LABELS: Readonly<Record<MessageRole, string>> = {
  system: "系统",
  user: "用户",
  assistant: "助手",
};

export interface EditablePromptBlock {
  readonly localKey: string;
  readonly id?: string;
  readonly identifier: string;
  readonly name: string;
  readonly role: MessageRole;
  readonly content: string;
  readonly enabled: boolean;
  readonly sortOrder: number;
}

export type CompilePreviewZone = "static" | "dynamic" | "history" | "tail";

export interface CompilePreviewGroup {
  readonly zone: CompilePreviewZone;
  readonly title: string;
  readonly subtitle: string;
  readonly blocks: readonly EditablePromptBlock[];
  readonly estimatedTokens: number;
}

export function isCoreAnchorBlock(identifier: string): boolean {
  return CORE_ANCHOR_IDENTIFIERS.has(identifier);
}

/** Lightweight CJK-aware token estimate matching narrative drafting heuristics. */
export function estimatePromptTokens(text: string): number {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return 0;
  }
  let cjkCount = 0;
  let otherCount = 0;
  for (const ch of trimmed) {
    const code = ch.codePointAt(0) ?? 0;
    if (
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0x3400 && code <= 0x4dbf) ||
      (code >= 0x3000 && code <= 0x303f) ||
      (code >= 0xff00 && code <= 0xffef)
    ) {
      cjkCount += 1;
    } else {
      otherCount += 1;
    }
  }
  return Math.max(1, Math.ceil(cjkCount * 1.3 + otherCount / 3.8));
}

export function toEditableBlocks(
  blocks: readonly PromptBlockDto[],
): EditablePromptBlock[] {
  return [...blocks]
    .sort((a, b) => a.sortOrder - b.sortOrder)
    .map((block) => ({
      localKey: block.id || block.identifier,
      id: block.id,
      identifier: block.identifier,
      name: block.name,
      role: block.role,
      content: block.content,
      enabled: block.enabled,
      sortOrder: block.sortOrder,
    }));
}

export function normalizeBlocksForPayload(
  blocks: readonly EditablePromptBlock[],
): PromptBlockInput[] {
  return blocks.map((block, index) => ({
    ...(block.id ? { id: block.id } : {}),
    identifier: block.identifier.trim(),
    name: block.name.trim() || "未命名段落",
    role: block.role,
    content: block.content,
    enabled: block.enabled,
    sortOrder: (index + 1) * 10,
  }));
}

export function reorderBlockList(
  blocks: readonly EditablePromptBlock[],
  fromIndex: number,
  toIndex: number,
): EditablePromptBlock[] {
  if (
    fromIndex < 0 ||
    fromIndex >= blocks.length ||
    toIndex < 0 ||
    toIndex >= blocks.length ||
    fromIndex === toIndex
  ) {
    return [...blocks];
  }
  const next = [...blocks];
  const moved = next.splice(fromIndex, 1)[0];
  if (!moved) {
    return [...blocks];
  }
  next.splice(toIndex, 0, moved);
  return next.map((item, idx) => ({ ...item, sortOrder: (idx + 1) * 10 }));
}

export function makeUniqueBlockIdentifier(
  blocks: readonly EditablePromptBlock[],
  base = "custom_block",
): string {
  const existing = new Set(blocks.map((b) => b.identifier));
  const sanitized =
    base
      .toLowerCase()
      .replace(/[^a-z0-9_]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 60) || "custom_block";
  let candidate = sanitized;
  let seq = 1;
  while (existing.has(candidate)) {
    seq += 1;
    candidate = `${sanitized}_${String(seq)}`;
  }
  return candidate;
}

export function classifyBlockZone(
  blocks: readonly EditablePromptBlock[],
  index: number,
): CompilePreviewZone {
  const block = blocks[index];
  if (!block) {
    return "static";
  }
  if (block.identifier === "chat_history") {
    return "history";
  }
  if (block.identifier === "sandwich_tail") {
    return "tail";
  }
  if (block.identifier === "world_knowledge") {
    return "dynamic";
  }
  const knowledgeIdx = blocks.findIndex(
    (b) => b.identifier === "world_knowledge",
  );
  const historyIdx = blocks.findIndex((b) => b.identifier === "chat_history");
  if (historyIdx >= 0 && index > historyIdx) {
    return "tail";
  }
  if (knowledgeIdx >= 0 && index >= knowledgeIdx) {
    return "dynamic";
  }
  return "static";
}

export function groupBlocksForPreview(
  blocks: readonly EditablePromptBlock[],
): readonly CompilePreviewGroup[] {
  const buckets: Record<CompilePreviewZone, EditablePromptBlock[]> = {
    static: [],
    dynamic: [],
    history: [],
    tail: [],
  };

  for (let i = 0; i < blocks.length; i += 1) {
    const block = blocks[i];
    if (!block || !block.enabled) {
      continue;
    }
    const zone = classifyBlockZone(blocks, i);
    buckets[zone].push(block);
  }

  const sumTokens = (items: readonly EditablePromptBlock[]) =>
    items.reduce((acc, item) => acc + estimatePromptTokens(item.content), 0);

  return [
    {
      zone: "static",
      title: "静态前缀",
      subtitle: "跨轮次稳定，优先复用服务端缓存前缀",
      blocks: buckets.static,
      estimatedTokens: sumTokens(buckets.static),
    },
    {
      zone: "dynamic",
      title: "动态上下文",
      subtitle: "按当前对话轮次动态注入的世界书与召回记忆",
      blocks: buckets.dynamic,
      estimatedTokens: sumTokens(buckets.dynamic),
    },
    {
      zone: "history",
      title: "历史消息",
      subtitle: "前情摘要与预算内的完整对话记录",
      blocks: buckets.history,
      estimatedTokens: sumTokens(buckets.history),
    },
    {
      zone: "tail",
      title: "后置指令",
      subtitle: "紧贴最新一轮之后的文风锚定、防抢戏边界与导演提示",
      blocks: buckets.tail,
      estimatedTokens: sumTokens(buckets.tail),
    },
  ];
}

export type PresetMutationResult =
  | { readonly ok: true; readonly preset: PromptPresetDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
    };

function classifyPresetError(
  err: unknown,
  fallback: string,
): { readonly message: string; readonly isConflict: boolean } {
  if (isConflictError(err)) {
    return {
      message: "该预设已在别处更新，请刷新最新内容或保留本地草稿。",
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

export function usePresets() {
  const queryClient = useQueryClient();
  const toast = useAppToast();

  const invalidatePresets = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.presets() }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.promptInspectorRoot(),
      }),
    ]);
  }, [queryClient]);

  const createPreset = useCallback(
    async (input: CreatePromptPresetInput): Promise<PresetMutationResult> => {
      try {
        const created = await createPromptPreset(input);
        await invalidatePresets();
        toast.success(`已创建预设「${created.name}」`);
        return { ok: true, preset: created };
      } catch (err) {
        const classified = classifyPresetError(err, "创建提示词预设失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      }
    },
    [invalidatePresets, toast],
  );

  const duplicatePreset = useCallback(
    async (source: PromptPresetDto): Promise<PresetMutationResult> => {
      const blocks: PromptBlockInput[] = [...source.blocks]
        .sort((a, b) => a.sortOrder - b.sortOrder)
        .map((block, index) => ({
          identifier: block.identifier,
          name: block.name,
          role: block.role,
          content: block.content,
          enabled: block.enabled,
          sortOrder: (index + 1) * 10,
        }));
      return createPreset({
        name: `${source.name}（副本）`.slice(0, 120),
        isDefault: false,
        antiGodmoddingDefault: source.antiGodmoddingDefault,
        blocks,
      });
    },
    [createPreset],
  );

  const activatePresetOptimistic = useCallback(
    async (target: PromptPresetDto): Promise<boolean> => {
      if (target.isDefault) {
        return true;
      }
      const prevCache = queryClient.getQueryData<PromptPresetsResponse>(
        queryKeys.presets(),
      );
      queryClient.setQueryData<PromptPresetsResponse>(
        queryKeys.presets(),
        (prev) => {
          if (!prev) {
            return prev;
          }
          return {
            ...prev,
            presets: prev.presets.map((item) => ({
              ...item,
              isDefault: item.id === target.id,
            })),
          };
        },
      );
      try {
        await updatePromptPreset(target.id, {
          isDefault: true,
          expectedVersion: target.version,
        });
        await invalidatePresets();
        toast.success(`已启用预设「${target.name}」`);
        return true;
      } catch (err) {
        if (prevCache) {
          queryClient.setQueryData(queryKeys.presets(), prevCache);
        }
        const classified = classifyPresetError(err, "启用预设失败");
        toast.error(classified.message);
        if (classified.isConflict) {
          await invalidatePresets();
        }
        return false;
      }
    },
    [invalidatePresets, queryClient, toast],
  );

  const updateMeta = useCallback(
    async (
      id: string,
      input: UpdatePromptPresetInput,
      options?: { readonly silentSuccess?: boolean },
    ): Promise<PresetMutationResult> => {
      try {
        const updated = await updatePromptPreset(id, input);
        await invalidatePresets();
        if (!options?.silentSuccess) {
          toast.success(`已保存预设「${updated.name}」`);
        }
        return { ok: true, preset: updated };
      } catch (err) {
        const classified = classifyPresetError(err, "保存预设属性失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [invalidatePresets, toast],
  );

  const saveBlocks = useCallback(
    async (
      id: string,
      input: ReplacePromptBlocksInput,
      options?: { readonly silentSuccess?: boolean },
    ): Promise<PresetMutationResult> => {
      try {
        const updated = await replacePromptPresetBlocks(id, input);
        await invalidatePresets();
        if (!options?.silentSuccess) {
          toast.success(`已保存预设编排「${updated.name}」`);
        }
        return { ok: true, preset: updated };
      } catch (err) {
        const classified = classifyPresetError(err, "保存预设段落失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [invalidatePresets, toast],
  );

  const removePreset = useCallback(
    async (id: string, name?: string): Promise<boolean> => {
      try {
        await deletePromptPreset(id);
        await invalidatePresets();
        toast.success(name ? `已删除预设「${name}」` : "已删除提示词预设");
        return true;
      } catch (err) {
        const classified = classifyPresetError(err, "删除预设失败");
        toast.error(classified.message);
        return false;
      }
    },
    [invalidatePresets, toast],
  );

  return {
    createPreset,
    duplicatePreset,
    activatePresetOptimistic,
    updateMeta,
    saveBlocks,
    removePreset,
  } as const;
}
