import type {
  CreateLorebookEntryInput,
  CreateLorebookInput,
  LorebookDto,
  LorebookEntryDto,
  SelectiveLogic,
  UpdateLorebookEntryInput,
  UpdateLorebookInput,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useRef, useState } from "react";
import {
  apiClient,
  assertApiOk,
  downloadLorebookExport,
  isConflictError,
  readApiJson,
  uploadLorebookJsonFile,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import type { LorebooksListResponse } from "../hooks/useBootstrapData.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { triggerBlobDownload } from "../shared/Primitives.tsx";
import type { SearchScope } from "../shared/ScopedSearchInput.tsx";

export const MAX_LOREBOOK_IMPORT_BYTES = 5 * 1024 * 1024;
export const LOREBOOK_PAGE_SIZE = 30;
export const LOREBOOK_COMPACT_THRESHOLD = 10;

export type LorebookScopeFilter = "all" | "global" | "character";
export type LoreEntryStatusFilter = "all" | "constant" | "keyword" | "sticky";
export type LoreEnabledFilter = "all" | "enabled" | "disabled";

export const LORE_ENABLED_FILTER_OPTIONS: ReadonlyArray<{
  readonly value: LoreEnabledFilter;
  readonly label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "enabled", label: "已启用" },
  { value: "disabled", label: "未启用" },
];

export function matchesEnabledFilter(
  enabled: boolean,
  filter: LoreEnabledFilter,
): boolean {
  switch (filter) {
    case "all":
      return true;
    case "enabled":
      return enabled;
    case "disabled":
      return !enabled;
  }
}

export const LORE_SOURCE_LABELS: Readonly<
  Record<LorebookDto["sourceKind"], string>
> = {
  manual: "手动创建",
  embedded: "角色卡内置",
  imported: "外部导入",
};

export const SELECTIVE_LOGIC_OPTIONS: ReadonlyArray<{
  readonly value: SelectiveLogic;
  readonly label: string;
}> = [
  { value: 0, label: "命中任一次关键词" },
  { value: 3, label: "命中全部次关键词" },
  { value: 1, label: "未命中全部次关键词" },
  { value: 2, label: "均未命中次关键词" },
];

export const LORE_POSITION_OPTIONS: ReadonlyArray<{
  readonly value: string;
  readonly label: string;
}> = [
  { value: "before_char", label: "角色设定之前" },
  { value: "after_char", label: "角色设定之后" },
  { value: "at_depth", label: "按对话深度插入" },
  { value: "an_top", label: "作者注顶部" },
  { value: "an_bottom", label: "作者注底部" },
];

const VALID_JSON_EXT_RE = /\.json$/i;
const VALID_JSON_MIME_SET = new Set(["application/json", "text/json"]);

export function validateLorebookFile(file: File): string | null {
  const name = file.name.trim();
  const type = file.type.toLowerCase().trim();
  const hasValidExt = name.length > 0 && VALID_JSON_EXT_RE.test(name);
  const hasValidMime = type.length > 0 && VALID_JSON_MIME_SET.has(type);

  if (!hasValidExt && !hasValidMime) {
    return "仅支持导入 JSON 格式的世界书文件。";
  }
  if (file.size <= 0) {
    return "所选世界书文件为空。";
  }
  if (file.size > MAX_LOREBOOK_IMPORT_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return `世界书文件过大（${sizeMb} MiB），上限为 5 MiB。`;
  }
  return null;
}

export function getLoreEntryDisplayTitle(entry: LorebookEntryDto): string {
  const named = entry.name.trim();
  if (named.length > 0) {
    return named;
  }
  const firstKey = entry.keys.find((k) => k.trim().length > 0)?.trim();
  if (firstKey) {
    return firstKey;
  }
  const snippet = entry.content.replace(/\s+/g, " ").trim();
  if (snippet.length > 0) {
    return snippet.length > 24 ? `${snippet.slice(0, 24)}…` : snippet;
  }
  return "未命名词条";
}

/** Formats stored entry body into a quiet display-only preview line without Markdown markers. */
export function formatLoreEntryPreview(content: string): string {
  return content
    .replace(/^[ \t]*(?:#{1,6}[ \t]+|>[ \t]*|[-*+][ \t]+)/gm, "")
    .replace(/\*\*/g, "")
    .replace(/__/g, "")
    .replace(/`/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function entryMatchesTitle(
  entry: LorebookEntryDto,
  normalizedQuery: string,
): boolean {
  const trimmedName = entry.name.trim();
  if (trimmedName.length > 0) {
    return trimmedName.toLowerCase().includes(normalizedQuery);
  }
  const firstKey = entry.keys.find((k) => k.trim().length > 0)?.trim();
  return firstKey ? firstKey.toLowerCase().includes(normalizedQuery) : false;
}

function entryMatchesContent(
  entry: LorebookEntryDto,
  normalizedQuery: string,
): boolean {
  if (entry.content.toLowerCase().includes(normalizedQuery)) {
    return true;
  }
  if (entry.keys.some((k) => k.toLowerCase().includes(normalizedQuery))) {
    return true;
  }
  return entry.secondaryKeys.some((k) =>
    k.toLowerCase().includes(normalizedQuery),
  );
}

export function entryMatchesQuery(
  entry: LorebookEntryDto,
  normalizedQuery: string,
  scope: SearchScope = "all",
): boolean {
  if (!normalizedQuery) {
    return true;
  }
  switch (scope) {
    case "title":
      return entryMatchesTitle(entry, normalizedQuery);
    case "content":
      return entryMatchesContent(entry, normalizedQuery);
    case "all":
      return (
        entryMatchesTitle(entry, normalizedQuery) ||
        entryMatchesContent(entry, normalizedQuery)
      );
  }
}

export function entryMatchesStatus(
  entry: LorebookEntryDto,
  filter: LoreEntryStatusFilter,
): boolean {
  switch (filter) {
    case "all":
      return true;
    case "constant":
      return entry.constant;
    case "keyword":
      return !entry.constant;
    case "sticky":
      return entry.sticky > 0;
  }
}

export interface LorebookSearchMatch {
  readonly lorebook: LorebookDto;
  readonly bookMatched: boolean;
  readonly matchedEntryCount: number;
}

export function searchLorebookMatches(
  lorebook: LorebookDto,
  boundCharacterName: string | null,
  normalizedQuery: string,
  scope: SearchScope = "all",
): LorebookSearchMatch {
  if (!normalizedQuery) {
    return { lorebook, bookMatched: true, matchedEntryCount: 0 };
  }
  const titleMatched =
    lorebook.name.toLowerCase().includes(normalizedQuery) ||
    Boolean(
      boundCharacterName &&
        boundCharacterName.toLowerCase().includes(normalizedQuery),
    );
  const contentMatched = lorebook.description
    .toLowerCase()
    .includes(normalizedQuery);
  const bookMatched =
    scope === "title"
      ? titleMatched
      : scope === "content"
        ? contentMatched
        : titleMatched || contentMatched;
  let matchedEntryCount = 0;
  for (const entry of lorebook.entries) {
    if (entryMatchesQuery(entry, normalizedQuery, scope)) {
      matchedEntryCount += 1;
    }
  }
  return { lorebook, bookMatched, matchedEntryCount };
}

export function sortLoreEntries(
  entries: readonly LorebookEntryDto[],
): LorebookEntryDto[] {
  return [...entries].sort((a, b) => {
    if (a.insertionOrder !== b.insertionOrder) {
      return a.insertionOrder - b.insertionOrder;
    }
    return a.createdAtMs - b.createdAtMs;
  });
}

export type LorebookMutationResult =
  | { readonly ok: true; readonly lorebook: LorebookDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
    };

export type LoreEntryMutationResult =
  | { readonly ok: true; readonly entry: LorebookEntryDto }
  | { readonly ok: false; readonly message: string };

function classifyLorebookError(
  err: unknown,
  fallback: string,
): { readonly message: string; readonly isConflict: boolean } {
  if (isConflictError(err)) {
    return {
      message: "该世界书已在别处更新，请刷新最新内容或保留本地草稿。",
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

export interface UseLorebooksOptions {
  readonly onIndexActivity?: (
    lorebookId?: string,
    kind?: "import" | "manual-enrich" | "background",
  ) => void;
  readonly onLorebookDeleted?: (lorebookId: string) => void;
}

export function useLorebooks(options?: UseLorebooksOptions) {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const onIndexActivityRef = useRef(options?.onIndexActivity);
  onIndexActivityRef.current = options?.onIndexActivity;
  const onLorebookDeletedRef = useRef(options?.onLorebookDeleted);
  onLorebookDeletedRef.current = options?.onLorebookDeleted;
  const [isImporting, setIsImporting] = useState(false);
  const reindexingIdsRef = useRef<Set<string>>(new Set());
  const [reindexingBookIds, setReindexingBookIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );

  const patchBookInCache = useCallback(
    (lorebookId: string, updater: (book: LorebookDto) => LorebookDto) => {
      queryClient.setQueryData<LorebooksListResponse>(
        queryKeys.lorebooks(null),
        (prev) => {
          if (!prev) {
            return prev;
          }
          return {
            ...prev,
            lorebooks: prev.lorebooks.map((book) =>
              book.id === lorebookId ? updater(book) : book,
            ),
          };
        },
      );
    },
    [queryClient],
  );

  const invalidateLorebooks = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.lorebooksRoot() }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.promptInspectorRoot(),
      }),
    ]);
  }, [queryClient]);

  const createLorebook = useCallback(
    async (input: CreateLorebookInput): Promise<LorebookMutationResult> => {
      try {
        const res = await apiClient.api.lorebooks.$post({ json: input });
        const created = await readApiJson<LorebookDto>(res);
        await invalidateLorebooks();
        toast.success(`已创建世界书「${created.name}」`);
        return { ok: true, lorebook: created };
      } catch (err) {
        const classified = classifyLorebookError(err, "创建世界书失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      }
    },
    [invalidateLorebooks, toast],
  );

  const updateLorebook = useCallback(
    async (
      id: string,
      input: UpdateLorebookInput,
    ): Promise<LorebookMutationResult> => {
      try {
        const res = await apiClient.api.lorebooks[":id"].$patch({
          param: { id },
          json: input,
        });
        const updated = await readApiJson<LorebookDto>(res);
        patchBookInCache(id, () => updated);
        if (
          input.name !== undefined ||
          input.characterId !== undefined ||
          input.enabled === true
        ) {
          onIndexActivityRef.current?.(id, "background");
        }
        await invalidateLorebooks();
        toast.success(`已保存世界书「${updated.name}」`);
        return { ok: true, lorebook: updated };
      } catch (err) {
        const classified = classifyLorebookError(err, "保存世界书失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [invalidateLorebooks, patchBookInCache, toast],
  );

  const toggleLorebookEnabledOptimistic = useCallback(
    async (
      book: LorebookDto,
      nextEnabled: boolean,
    ): Promise<boolean> => {
      const prevEnabled = book.enabled;
      patchBookInCache(book.id, (current) => ({
        ...current,
        enabled: nextEnabled,
      }));
      try {
        const res = await apiClient.api.lorebooks[":id"].$patch({
          param: { id: book.id },
          json: { enabled: nextEnabled, expectedVersion: book.version },
        });
        const updated = await readApiJson<LorebookDto>(res);
        patchBookInCache(book.id, () => updated);
        if (nextEnabled) {
          onIndexActivityRef.current?.(book.id, "background");
        }
        await queryClient.invalidateQueries({
          queryKey: queryKeys.promptInspectorRoot(),
        });
        return true;
      } catch (err) {
        // Per-ID rollback so concurrent toggles on other books remain untouched.
        patchBookInCache(book.id, (current) => ({
          ...current,
          enabled: prevEnabled,
        }));
        const classified = classifyLorebookError(err, "切换世界书状态失败");
        toast.error(classified.message);
        if (classified.isConflict) {
          await invalidateLorebooks();
        }
        return false;
      }
    },
    [invalidateLorebooks, patchBookInCache, queryClient, toast],
  );

  const deleteLorebook = useCallback(
    async (id: string, name?: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.lorebooks[":id"].$delete({
          param: { id },
        });
        await assertApiOk(res);
        onLorebookDeletedRef.current?.(id);
        await invalidateLorebooks();
        toast.success(name ? `已删除世界书「${name}」` : "已删除世界书");
        return true;
      } catch (err) {
        const classified = classifyLorebookError(err, "删除世界书失败");
        toast.error(classified.message);
        return false;
      }
    },
    [invalidateLorebooks, toast],
  );

  const reindexLorebook = useCallback(
    async (id: string, name: string): Promise<boolean> => {
      if (reindexingIdsRef.current.has(id)) {
        return false;
      }
      reindexingIdsRef.current.add(id);
      setReindexingBookIds(new Set(reindexingIdsRef.current));
      onIndexActivityRef.current?.(id, "manual-enrich");
      try {
        const res = await apiClient.api.lorebooks[":id"]["enrich-index"].$post(
          { param: { id } },
          {
            init: {
              headers: { "content-type": "application/json" },
              body: JSON.stringify({ includeEmbeddings: true }),
            },
          },
        );
        const report = await readApiJson<{
          readonly total: number;
          readonly enriched: number;
          readonly reused: number;
          readonly failed: number;
          readonly embedded: number;
          readonly embeddingModel: string | null;
        }>(res);
        if (report.embeddingModel === null) {
          const msg = `「${name}」目录摘要已更新（新生成 ${String(report.enriched)} 条，复用 ${String(report.reused)} 条；尚未配置向量模型）`;
          if (report.failed > 0) {
            toast.error(`${msg.slice(0, -1)}，失败 ${String(report.failed)} 条）`);
            return false;
          }
          toast.success(msg);
          return true;
        }
        const embedNote =
          report.embedded > 0 ? `，更新向量 ${String(report.embedded)} 条` : "";
        if (report.failed > 0) {
          toast.error(
            `「${name}」索引已更新（新生成 ${String(report.enriched)}、复用 ${String(report.reused)}、失败 ${String(report.failed)}${embedNote}）`,
          );
          return false;
        }
        toast.success(
          `「${name}」索引已同步（新生成 ${String(report.enriched)} 条，复用 ${String(report.reused)} 条${embedNote}）`,
        );
        return true;
      } catch (err) {
        const classified = classifyLorebookError(err, "重建世界书索引失败");
        toast.error(classified.message);
        return false;
      } finally {
        if (reindexingIdsRef.current.delete(id)) {
          setReindexingBookIds(new Set(reindexingIdsRef.current));
        }
        onIndexActivityRef.current?.(id, "manual-enrich");
      }
    },
    [toast],
  );

  const importLorebookFile = useCallback(
    async (
      file: File,
      characterId?: string | null,
    ): Promise<LorebookMutationResult> => {
      const validationError = validateLorebookFile(file);
      if (validationError) {
        toast.error(validationError);
        return { ok: false, message: validationError, isConflict: false };
      }
      setIsImporting(true);
      try {
        const imported = await uploadLorebookJsonFile(file, {
          characterId: characterId ?? null,
        });
        onIndexActivityRef.current?.(imported.id, "import");
        await invalidateLorebooks();
        toast.success(
          `已导入世界书「${imported.name}」（${String(imported.entries.length)} 条词条）`,
        );
        return { ok: true, lorebook: imported };
      } catch (err) {
        const classified = classifyLorebookError(err, "导入世界书失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      } finally {
        setIsImporting(false);
      }
    },
    [invalidateLorebooks, toast],
  );

  const exportLorebook = useCallback(
    async (id: string, fallbackName: string): Promise<boolean> => {
      try {
        const { blob, filename } = await downloadLorebookExport(
          id,
          fallbackName,
        );
        triggerBlobDownload(blob, filename);
        toast.success(`已导出 ${filename}`);
        return true;
      } catch (err) {
        const classified = classifyLorebookError(err, "导出世界书失败");
        toast.error(classified.message);
        return false;
      }
    },
    [toast],
  );

  const createEntry = useCallback(
    async (
      lorebookId: string,
      input: CreateLorebookEntryInput,
    ): Promise<LoreEntryMutationResult> => {
      try {
        const res = await apiClient.api.lorebooks[":id"].entries.$post({
          param: { id: lorebookId },
          json: input,
        });
        const created = await readApiJson<LorebookEntryDto>(res);
        if (created.enabled) {
          onIndexActivityRef.current?.(lorebookId, "background");
        }
        await invalidateLorebooks();
        toast.success("已新增词条");
        return { ok: true, entry: created };
      } catch (err) {
        const msg =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "新增词条失败";
        toast.error(msg);
        return { ok: false, message: msg };
      }
    },
    [invalidateLorebooks, toast],
  );

  const updateEntry = useCallback(
    async (
      lorebookId: string,
      entryId: string,
      input: UpdateLorebookEntryInput,
    ): Promise<LoreEntryMutationResult> => {
      try {
        const res = await apiClient.api.lorebooks.entries[":entryId"].$patch({
          param: { entryId },
          json: input,
        });
        const updated = await readApiJson<LorebookEntryDto>(res);
        patchBookInCache(lorebookId, (book) => ({
          ...book,
          entries: book.entries.map((e) => (e.id === entryId ? updated : e)),
        }));
        onIndexActivityRef.current?.(lorebookId, "background");
        await invalidateLorebooks();
        toast.success("已保存词条改动");
        return { ok: true, entry: updated };
      } catch (err) {
        const msg =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "保存词条失败";
        toast.error(msg);
        return { ok: false, message: msg };
      }
    },
    [invalidateLorebooks, patchBookInCache, toast],
  );

  const toggleEntryEnabledOptimistic = useCallback(
    async (
      lorebookId: string,
      entry: LorebookEntryDto,
      nextEnabled: boolean,
    ): Promise<boolean> => {
      const prevEnabled = entry.enabled;
      patchBookInCache(lorebookId, (book) => ({
        ...book,
        entries: book.entries.map((item) =>
          item.id === entry.id ? { ...item, enabled: nextEnabled } : item,
        ),
      }));
      try {
        const res = await apiClient.api.lorebooks.entries[":entryId"].$patch({
          param: { entryId: entry.id },
          json: { enabled: nextEnabled },
        });
        const updated = await readApiJson<LorebookEntryDto>(res);
        patchBookInCache(lorebookId, (book) => ({
          ...book,
          entries: book.entries.map((item) =>
            item.id === entry.id ? updated : item,
          ),
        }));
        if (nextEnabled) {
          onIndexActivityRef.current?.(lorebookId, "background");
        }
        await queryClient.invalidateQueries({
          queryKey: queryKeys.promptInspectorRoot(),
        });
        return true;
      } catch (err) {
        // Per-ID rollback preserves any sibling optimistic toggle in flight.
        patchBookInCache(lorebookId, (book) => ({
          ...book,
          entries: book.entries.map((item) =>
            item.id === entry.id ? { ...item, enabled: prevEnabled } : item,
          ),
        }));
        toast.error(
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "切换词条启停失败",
        );
        return false;
      }
    },
    [patchBookInCache, queryClient, toast],
  );

  const deleteEntry = useCallback(
    async (lorebookId: string, entryId: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.lorebooks.entries[":entryId"].$delete({
          param: { entryId },
        });
        await assertApiOk(res);
        patchBookInCache(lorebookId, (book) => ({
          ...book,
          entries: book.entries.filter((item) => item.id !== entryId),
        }));
        await invalidateLorebooks();
        toast.success("已删除词条");
        return true;
      } catch (err) {
        toast.error(
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "删除词条失败",
        );
        return false;
      }
    },
    [invalidateLorebooks, patchBookInCache, toast],
  );

  return {
    isImporting,
    reindexingBookIds,
    createLorebook,
    updateLorebook,
    toggleLorebookEnabledOptimistic,
    deleteLorebook,
    reindexLorebook,
    importLorebookFile,
    exportLorebook,
    createEntry,
    updateEntry,
    toggleEntryEnabledOptimistic,
    deleteEntry,
  } as const;
}
