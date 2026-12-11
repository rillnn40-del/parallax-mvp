import type {
  AgentLoopConfig,
  AgentMessage,
  AgentTool,
  StreamFn,
} from "@earendil-works/pi-agent-core";
import type {
  Api,
  AssistantMessage,
  Message,
  Model,
  ToolCall,
  ToolResultMessage,
  UserMessage,
} from "@earendil-works/pi-ai";
import type {
  CharacterDto,
  LorebookDto,
  MessageNodeDto,
  PersistedToolCall,
  PersistedToolExchange,
  PersistedToolResult,
  RetrievedTraceItem,
  RetrievedTraceRef,
  SessionSamplingParams,
  SessionSummaryDto,
  ToolRetrievalArm,
  UserPersonaDto,
} from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  buildKwicSnippet,
  retrieveLorebooksBm25f,
} from "../lorebooks/bm25f-retriever.ts";
import {
  type EnrichedLoreIndexFile,
  buildLoreEntryRefMap,
  findLowCompressionAutoBookIds,
  formatStaticEnrichedCatalog,
  hasMatchingEnrichedEntries,
} from "../lorebooks/enriched-index.ts";
import {
  loadEnrichedLoreIndexFromDb,
  loadEnrichedLoreVectorsFromDb,
} from "../lorebooks/enriched-store.ts";
import {
  MAX_LOREBOOK_ENTRY_TOKENS,
  expandLorebookEntryDetail,
  truncateCodePoints,
} from "../lorebooks/search.ts";
import { listLorebooks } from "../lorebooks/service.ts";
import {
  RERANK_MAX_DOCUMENTS,
  formatLorebookRerankDocument,
  rerankCandidates,
} from "../lorebooks/reranker.ts";
import {
  type EmbeddingResult,
  type ResolvedSlotProvider,
  requestEmbedding,
} from "../memory/embeddings.ts";
import { resolveSlotProvider } from "../providers/service.ts";
import {
  type MemoryServiceDeps,
  describeActorVisibleActiveMemories,
} from "../memory/service.ts";
import { resolveEmbeddingSlot } from "../memory/vec-store.ts";
import { computePromptBudget } from "../prompts/compiler-core-tail.ts";
import {
  isAtDepthLoreEntry,
  resolveStaticLoreSelection,
} from "../prompts/static-lore.ts";
import { computeCalibrationFactor, estimateTokens } from "../prompts/token-budget.ts";
import { getSessionStaticLoreLock } from "../sessions/service.ts";
import {
  type ArchivistToolDetails,
  type ArchivistToolResultWithStructured,
  DEFAULT_SEARCH_LIMIT,
  MAX_SECONDARY_SCOPE_LIMIT,
  type OutOfWindowTurnRecord,
  createArchivistTools,
  formatMustIncludeRelaxedNotice,
} from "./archivist-tools.ts";

export const ACTIVE_TOOL_EMBED_TIMEOUT_MS = 4_000;
export const DEFAULT_MAX_TOOL_ROUNDS = 2;
export const DEFAULT_MAX_SEARCH_CALLS = 4;
export const DEFAULT_MAX_READ_CALLS = 6;
export const DEFAULT_MAX_TOTAL_TOOL_CALLS =
  DEFAULT_MAX_SEARCH_CALLS + DEFAULT_MAX_READ_CALLS;
export const DEFAULT_TOOL_FRESHNESS_TURNS = 12;
/**
 * Fixed turn-block cadence for batch-folding expired historical `toolResult` bodies.
 * Aligning expiration to 4-turn blocks avoids mutating the prompt prefix every turn
 * after `DEFAULT_TOOL_FRESHNESS_TURNS`, preserving consecutive-turn KV prompt caching.
 */
export const DEFAULT_TOOL_FOLD_BLOCK_TURNS = 4;

export interface ResolvedToolRetrievalConfig {
  readonly arm: ToolRetrievalArm;
  readonly includeStKeywords: boolean;
  readonly isToolArm: boolean;
  readonly usesCatalog: boolean;
  readonly usesSearchTool: boolean;
}

export function resolveToolRetrievalConfig(
  params: SessionSamplingParams,
): ResolvedToolRetrievalConfig {
  const arm: ToolRetrievalArm = params.toolRetrievalArm ?? "st_keyword";
  const isToolArm = arm !== "st_keyword";
  return {
    arm,
    includeStKeywords: isToolArm ? params.toolIncludeStKeywords !== false : true,
    isToolArm,
    usesCatalog: arm === "catalog_read" || arm === "catalog_plus_search",
    usesSearchTool: arm === "rewritten_hybrid" || arm === "catalog_plus_search",
  };
}

export function buildStaticRetrievalInstruction(args: {
  readonly config: ResolvedToolRetrievalConfig;
  readonly catalogText: string;
  readonly manifestText?: string;
  readonly catalogTruncated: boolean;
  readonly totalDynamicEntries: number;
  readonly hasArchiveHistory: boolean;
}): string {
  const { config, catalogText, catalogTruncated, totalDynamicEntries } = args;
  const manifestText = args.manifestText?.trim() ?? "";
  if (!config.isToolArm) {
    return "";
  }
  if (totalDynamicEntries === 0 && !args.hasArchiveHistory) {
    return "";
  }

  const lines: string[] = [
    "# Archive Retrieval Policy",
    "你配备了只读设定与档案查阅工具，用于在需要核对隐藏设定、外文原名/音译、间接外貌线索或早期已滑出窗口的剧情时按需查证。",
    "- 普通日常对白、情绪承接或当前上下文已足以回答的回合，请**不要**调用任何工具，直接撰写回复正文。",
    "- 仅在当前对话明确出现、提及或暗示未载入正文的人物、地点、物件、别名或早期事件时再调用工具；未在场且未被提及的背景人物/地点无需提前预读。",
    "- 若玩家仅在日常闲聊且未点名离场人物，请优先围绕当前在场角色回应，不要为了拉新人物进场而提前翻阅设定。",
    "- 可单轮并行调用多个工具，最多查档 2 轮（搜索最多 4 次、精读最多 6 次）；查阅时优先传目录短编号（如 L01），也可传精确词条标题。",
    "- 查阅后直接自然融入叙事正文，不要在正文中提及工具名、条目编号或“检索/档案”等系统词汇。",
  ];

  if (config.usesCatalog && catalogText.length > 0) {
    lines.push(
      catalogTruncated
        ? `以下是按需设定目录（已列出前部分，共 ${String(totalDynamicEntries)} 条${config.usesSearchTool ? "；未列出条目可用 search_archive 搜索" : ""}）。命中时直接调用 read_entry(kind="lorebook", id="L01") 读取完整设定：`
        : "以下是完整按需设定目录（命中时直接调用 read_entry(kind=\"lorebook\", id=\"L01\") 读取完整设定）：",
      "<lorebook_catalog>",
      catalogText,
      "</lorebook_catalog>",
    );
  } else if (config.usesSearchTool) {
    if (manifestText.length > 0) {
      lines.push(
        `当前存在 ${String(totalDynamicEntries)} 条未直接展开的按需设定，覆盖以下主题范围（若对话涉及其中具体名称、菜单、规则、物件或人物细节，请先调用 search_archive 查证，切勿凭空编造）：`,
        "<lorebook_manifest>",
        manifestText,
        "</lorebook_manifest>",
        "检索时请用空格分隔多个关键词（如 search_archive(query=\"关键词1 关键词2\")）；若需多条件精确交集，可附加 mustInclude=[\"条件1\", \"条件2\"]。获取候选后再对需要的条目调用 read_entry 读取正文（超长截断时可传 charOffset 续读）。",
      );
    } else {
      lines.push(
        `当前存在 ${String(totalDynamicEntries)} 条未直接展开的按需设定；涉及相关线索时先调用 search_archive(query="关键词1 关键词2")（多个关键词用空格分隔）获取候选，再对需要的条目调用 read_entry 读取全文。`,
      );
    }
  }

  return lines.join("\n");
}

export interface MainActorToolContext {
  readonly config: ResolvedToolRetrievalConfig;
  readonly sessionId: string;
  readonly books: readonly LorebookDto[];
  readonly enrichedIndex?: EnrichedLoreIndexFile;
  /** Lazily loads enriched entries including float32 blobs only when `search_archive` executes. */
  readonly loadEnrichedIndexForSearch?: () => EnrichedLoreIndexFile;
  /** Lazily loads zero-copy `Float32Array` embeddings matched to `(model, dim)` when `search_archive` executes. */
  readonly loadEnrichedVectorsForSearch?: (
    model: string,
    dim: number,
  ) => ReadonlyMap<string, Float32Array>;
  /** Optional resolver returning the bound Cross-Encoder reranker slot when configured. */
  readonly resolveRerankSlot?: () => ResolvedSlotProvider | null;
  readonly memoryDeps: MemoryServiceDeps;
  readonly ancestryNodeIds: readonly string[];
  readonly outOfWindowTurns: readonly OutOfWindowTurnRecord[];
  readonly persistentOrOutOfWindowMemoryCount?: number;
  readonly alreadyInjectedLoreIds: ReadonlySet<string>;
  readonly alreadyInjectedMemoryIds?: ReadonlySet<string>;
  readonly mutedLoreIds: ReadonlySet<string>;
  readonly charName: string;
  readonly userName: string;
  readonly turnSeed: string;
  readonly calibrationFactor: number;
  readonly queryEmbeddingTimeoutMs?: number;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly onToolRecorded?: (record: RecordedToolCallMeta) => void;
}

export interface RecordedToolCallMeta {
  readonly toolCallId: string;
  readonly toolName: string;
  readonly query: string;
  readonly refs: readonly RetrievedTraceRef[];
  readonly entryIds: readonly string[];
}

function formatFullReadEntryText(
  result: ArchivistToolResultWithStructured,
  codeByEntryId?: ReadonlyMap<string, string>,
): string {
  const structured = result.structuredContent;
  if (!structured || structured.kind !== "read_entry") {
    return result.content
      .filter((b): b is { type: "text"; text: string } => b.type === "text")
      .map((b) => b.text)
      .join("\n");
  }
  if (structured.entryKind === "lorebook") {
    if (!structured.found || !structured.entry) {
      return `未找到可读取的世界书条目：${structured.id}`;
    }
    const entry = structured.entry;
    const displayId = codeByEntryId?.get(entry.id) ?? entry.id;
    const totalChars = entry.totalChars ?? Array.from(entry.content).length;
    const sliceStart = entry.sliceStart ?? 0;
    const sliceEnd = entry.sliceEnd ?? totalChars;
    const header = `# ${entry.title} (${displayId})`;
    if (sliceStart === 0 && !entry.truncated) {
      return `${header}\n${entry.content}`;
    }
    const suffix =
      entry.content.length === 0
        ? `[正文提示：偏移 ${String(sliceStart)} 已超出条目末尾（共 ${String(totalChars)} 字）]`
        : `[正文片段：第 ${String(sliceStart + 1)}–${String(sliceEnd)} 字 / 共 ${String(totalChars)} 字${entry.nextCharOffset !== null && entry.nextCharOffset !== undefined ? `；如需续读后文，请调用 read_entry(kind="lorebook", id="${displayId}", charOffset=${String(entry.nextCharOffset)})` : "（已至末尾）"}]`;
    return entry.content.length === 0
      ? `${header}\n${suffix}`
      : `${header}\n${entry.content}\n\n${suffix}`;
  }
  return structured.turns
    .map((turn) => {
      const roleLabel = turn.role === "user" ? "玩家" : "角色";
      return `[第 ${String(turn.turnIndex)} 条 · ${roleLabel} · ${turn.nodeId}]\n${turn.content}`;
    })
    .join("\n\n");
}

function formatEnrichedSearchText(
  loreLines: readonly string[],
  baseResults: ReadonlyArray<ArchivistToolResultWithStructured | null>,
): string {
  const sections: string[] = [];
  if (loreLines.length > 0) {
    sections.push(...loreLines);
  }
  for (const baseResult of baseResults) {
    if (!baseResult || baseResult.structuredContent?.kind !== "search_archive") {
      continue;
    }
    const { memoryHits, pastTurnHits } = baseResult.structuredContent;
    for (const mem of memoryHits) {
      sections.push(
        `- [memory:${mem.epistemicType}] ${mem.id} — ${mem.content}`,
      );
    }
    for (const turn of pastTurnHits) {
      const who = turn.role === "user" ? "玩家" : "角色";
      sections.push(
        `- [past_turn] ${turn.nodeId} | 第${String(turn.turnIndex)}条·${who} — ${turn.snippet120}`,
      );
    }
  }
  return sections.length > 0
    ? sections.join("\n")
    : "未找到与该查询匹配的相关条目。";
}

/**
 * Reuses `createArchivistTools` (keeping `forActorFirewall: true` hardcoded)
 * while returning full macro-expanded prose directly inside `toolResult.content`
 * for the primary actor model and wiring optional offline-enriched lore search.
 */
export function createMainActorRetrievalTools(
  ctx: MainActorToolContext,
): AgentTool<any, ArchivistToolDetails>[] {
  const embeddingTimeoutMs =
    ctx.queryEmbeddingTimeoutMs ?? ACTIVE_TOOL_EMBED_TIMEOUT_MS;
  const precomputedQueryEmbeddings = new Map<
    string,
    { readonly embedding: EmbeddingResult | null; readonly timedOut: boolean }
  >();
  let cachedSearchIndex: EnrichedLoreIndexFile | undefined;
  const cachedVectorsByKey = new Map<string, ReadonlyMap<string, Float32Array>>();
  const getSearchIndexWithEmbeddings = (): EnrichedLoreIndexFile => {
    if (!ctx.loadEnrichedIndexForSearch) {
      return ctx.enrichedIndex!;
    }
    if (cachedSearchIndex === undefined) {
      cachedSearchIndex = ctx.loadEnrichedIndexForSearch();
    }
    return cachedSearchIndex;
  };
  const getSearchVectors = (
    model: string,
    dim: number,
  ): ReadonlyMap<string, Float32Array> | undefined => {
    if (!ctx.loadEnrichedVectorsForSearch) {
      return undefined;
    }
    const cacheKey = `${model}:${String(dim)}`;
    let map = cachedVectorsByKey.get(cacheKey);
    if (!map) {
      map = ctx.loadEnrichedVectorsForSearch(model, dim);
      cachedVectorsByKey.set(cacheKey, map);
    }
    return map;
  };
  const baseTools = createArchivistTools({
    sessionId: ctx.sessionId,
    books: ctx.books,
    memoryDeps: ctx.memoryDeps,
    ancestryNodeIds: ctx.ancestryNodeIds,
    outOfWindowTurns: ctx.outOfWindowTurns,
    persistentOrOutOfWindowMemoryCount: ctx.persistentOrOutOfWindowMemoryCount,
    alreadyInjectedLoreIds: ctx.alreadyInjectedLoreIds,
    alreadyInjectedMemoryIds: ctx.alreadyInjectedMemoryIds,
    mutedLoreIds: ctx.mutedLoreIds,
    charName: ctx.charName,
    userName: ctx.userName,
    turnSeed: ctx.turnSeed,
    calibrationFactor: ctx.calibrationFactor,
    queryEmbeddingTimeoutMs: embeddingTimeoutMs,
    getPrecomputedQueryEmbedding: (callId) =>
      precomputedQueryEmbeddings.get(callId),
    ...(ctx.resolveRerankSlot
      ? { resolveRerankSlot: ctx.resolveRerankSlot }
      : {}),
    fetchImpl: ctx.fetchImpl,
    lookupFn: ctx.lookupFn,
  });

  const baseRead = baseTools.find((t) => t.name === "read_entry")!;
  const baseSearch = baseTools.find((t) => t.name === "search_archive")!;
  const refMap = buildLoreEntryRefMap(ctx.books);

  const wrappedRead: AgentTool<any, ArchivistToolDetails> = {
    ...baseRead,
    description:
      'Read the full text of a single lorebook entry (kind="lorebook", id using short code such as "L01" or exact title) or surrounding out-of-window dialogue turns (kind="past_turn", id, windowRadius 0..4).',
    execute: async (toolCallId, params, signal, onUpdate) => {
      const normalizedParams =
        params &&
        typeof params === "object" &&
        !Array.isArray(params) &&
        (params as { kind?: unknown }).kind === "lorebook" &&
        typeof (params as { id?: unknown }).id === "string"
          ? {
              ...(params as Record<string, unknown>),
              id: refMap.resolve((params as { id: string }).id),
            }
          : params;
      const res = (await baseRead.execute(
        toolCallId,
        normalizedParams,
        signal,
        onUpdate,
      )) as ArchivistToolResultWithStructured;
      const entryIds = res.details.refs
        .filter((r) => r.kind === "lorebook")
        .map((r) => r.id);
      ctx.onToolRecorded?.({
        toolCallId,
        toolName: "read_entry",
        query: res.details.query,
        refs: res.details.refs,
        entryIds,
      });
      if (res.isError) {
        return res;
      }
      return {
        ...res,
        content: [
          { type: "text", text: formatFullReadEntryText(res, refMap.codeByEntryId) },
        ],
      };
    },
  };

  if (!ctx.config.usesSearchTool) {
    return [wrappedRead];
  }

  const useEnrichedLore =
    ctx.enrichedIndex !== undefined &&
    hasMatchingEnrichedEntries(ctx.books, ctx.enrichedIndex);
  const bookById = new Map(ctx.books.map((b) => [b.id, b]));
  const fetchImpl = ctx.fetchImpl ?? ctx.memoryDeps.fetchImpl;
  const lookupFn = ctx.lookupFn ?? ctx.memoryDeps.lookupFn;

  const wrappedSearch: AgentTool<any, ArchivistToolDetails> = {
    ...baseSearch,
    execute: async (toolCallId, params, signal, onUpdate) => {
      const prepared = (baseSearch.prepareArguments?.(params) ?? params) as {
        readonly query?: string;
        readonly scope?: "all" | "lorebook" | "memory" | "past_turns";
        readonly limit?: number;
        readonly mustInclude?: readonly string[];
      };
      const query = typeof prepared.query === "string" ? prepared.query : "";
      const scope = prepared.scope ?? "all";
      const limit = prepared.limit ?? DEFAULT_SEARCH_LIMIT;
      const secondaryLimit = Math.min(limit, MAX_SECONDARY_SCOPE_LIMIT);
      const wantLore = scope === "all" || scope === "lorebook";

      if (!useEnrichedLore || !wantLore || !ctx.enrichedIndex || !query) {
        const res = (await baseSearch.execute(
          toolCallId,
          prepared,
          signal,
          onUpdate,
        )) as ArchivistToolResultWithStructured;
        const entryIds = res.details.refs
          .filter((r) => r.kind === "lorebook")
          .map((r) => r.id);
        ctx.onToolRecorded?.({
          toolCallId,
          toolName: "search_archive",
          query: res.details.query,
          refs: res.details.refs,
          entryIds,
        });
        if (entryIds.length === 0) {
          return res;
        }
        return {
          ...res,
          content: res.content.map((block) => {
            if (block.type !== "text") {
              return block;
            }
            let rewritten = block.text;
            for (const entryId of entryIds) {
              const code = refMap.codeByEntryId.get(entryId);
              if (code) {
                rewritten = rewritten.split(entryId).join(code);
              }
            }
            return { ...block, text: rewritten };
          }),
        };
      }

      const embedSlot = resolveEmbeddingSlot(ctx.memoryDeps);
      let queryVecTimedOut = false;
      const queryVec =
        embedSlot !== null && !signal?.aborted
          ? await requestEmbedding(query, embedSlot, {
              fetchImpl,
              lookupFn,
              signal,
              taskType: "RETRIEVAL_QUERY",
              timeoutMs: embeddingTimeoutMs,
              onTimeout: () => {
                queryVecTimedOut = true;
              },
            })
          : null;

      const rerankSlot = (
        ctx.resolveRerankSlot ??
        (() => resolveSlotProvider(ctx.memoryDeps.db, "rerank"))
      )();
      const candidateLimit = rerankSlot
        ? Math.max(limit, RERANK_MAX_DOCUMENTS)
        : limit;
      const vectorMap =
        queryVec !== null
          ? getSearchVectors(queryVec.model, queryVec.vector.length)
          : undefined;
      const searchIndex =
        queryVec !== null && vectorMap === undefined
          ? getSearchIndexWithEmbeddings()
          : ctx.enrichedIndex;
      const retrieval = retrieveLorebooksBm25f({
        books: ctx.books,
        enrichedIndex: searchIndex,
        ...(vectorMap !== undefined && queryVec !== null
          ? { vectorMap, vectorMapModel: queryVec.model }
          : {}),
        queryText: query,
        queryEmbedding: queryVec
          ? { model: queryVec.model, vector: queryVec.vector }
          : null,
        mustInclude: prepared.mustInclude,
        excludeIds: ctx.alreadyInjectedLoreIds,
        mutedIds: ctx.mutedLoreIds,
        limit: candidateLimit,
      });

      const preparedHits = retrieval.hits.flatMap((hit) => {
        const book = bookById.get(hit.lorebookId);
        if (!book) {
          return [];
        }
        const detail = expandLorebookEntryDetail(book, hit.entry, {
          maxEntryTokens: MAX_LOREBOOK_ENTRY_TOKENS,
          charName: ctx.charName,
          userName: ctx.userName,
          seedPrefix: ctx.turnSeed,
          calibrationFactor: ctx.calibrationFactor,
        });
        const cached = ctx.enrichedIndex!.entries[hit.entry.id];
        const kwic = hit.entry.content.includes("{{")
          ? buildKwicSnippet(
              detail.content,
              retrieval.queryTermIdfs,
              retrieval.mustIncludeTerms,
            ) || hit.kwicSnippet
          : hit.kwicSnippet;
        return [{ hit, detail, cached, kwic }];
      });

      let finalHits = preparedHits.slice(0, limit);
      let rerankLowConfidence = false;
      const isSingleVectorOnlyHit =
        preparedHits.length === 1 &&
        !preparedHits[0]!.hit.lexicalStrong &&
        retrieval.mustIncludeStatus !== "matched";
      if (
        rerankSlot &&
        (preparedHits.length >= 2 || isSingleVectorOnlyHit) &&
        !signal?.aborted
      ) {
        const reranked = await rerankCandidates({
          query,
          candidates: preparedHits.map((item) => ({
            id: item.detail.id,
            text: formatLorebookRerankDocument({
              title: item.detail.title,
              aliases: item.cached?.aliases ?? item.detail.keys,
              summary: item.cached?.summary || (item.kwic ? item.detail.snippet120 : ""),
              kwicSnippet: item.kwic,
              fallbackContent: item.detail.content,
            }),
          })),
          topN: limit,
          slot: rerankSlot,
          verifySingleCandidate: isSingleVectorOnlyHit,
          ...(retrieval.mustIncludeStatus === "matched"
            ? { relativeMinRatio: 0 }
            : {}),
          signal,
          fetchImpl,
          lookupFn,
        });
        rerankLowConfidence = reranked.applied && reranked.lowConfidence === true;
        finalHits = reranked.items
          .map((ordered) => preparedHits[ordered.index])
          .filter(
            (item): item is (typeof preparedHits)[number] => item !== undefined,
          );
      }

      const loreRefs: RetrievedTraceRef[] = [];
      const loreLines: string[] = [];
      if (
        retrieval.mustIncludeStatus === "relaxed" &&
        retrieval.mustIncludeTerms.length > 0 &&
        finalHits.length > 0
      ) {
        loreLines.push(formatMustIncludeRelaxedNotice(retrieval.mustIncludeTerms));
      }
      if (rerankLowConfidence && finalHits.length > 0) {
        loreLines.push(
          "注意：以下档案条目仅与本次查询存在弱关联，若与当前剧情不符请直接忽略，切勿强行套用。",
        );
      }
      for (const { detail, cached, kwic } of finalHits) {
        const summary = cached?.summary || detail.snippet120;
        const aliases =
          cached && cached.aliases.length > 0
            ? `（${cached.aliases.slice(0, 4).join(" / ")}）`
            : "";
        const shortCode = refMap.codeByEntryId.get(detail.id) ?? detail.id;
        const baseLine = `- [lorebook] ${shortCode} | ${detail.title}${aliases} — ${summary}`;
        const formattedLine =
          kwic.length > 0 && cached?.summary
            ? truncateCodePoints(`${baseLine}｜片段：${kwic}`, 260)
            : truncateCodePoints(baseLine, 260);
        loreLines.push(formattedLine);
        loreRefs.push({
          kind: "lorebook",
          id: detail.id,
          lorebookId: detail.lorebookId,
          title: detail.title,
          snippet: kwic || detail.snippet120,
        });
      }

      let restMemory: ArchivistToolResultWithStructured | null = null;
      if (scope === "all" && !signal?.aborted) {
        const memCallId = `${toolCallId}:mem`;
        if (embedSlot !== null) {
          precomputedQueryEmbeddings.set(memCallId, {
            embedding: queryVec,
            timedOut: queryVecTimedOut,
          });
        }
        try {
          restMemory = (await baseSearch.execute(
            memCallId,
            { query, scope: "memory", limit: secondaryLimit },
            signal,
            onUpdate,
          )) as ArchivistToolResultWithStructured;
        } finally {
          precomputedQueryEmbeddings.delete(memCallId);
        }
      }
      const restTurns =
        scope === "all" && ctx.outOfWindowTurns.length > 0 && !signal?.aborted
          ? ((await baseSearch.execute(
              `${toolCallId}:turns`,
              { query, scope: "past_turns", limit: secondaryLimit },
              signal,
              onUpdate,
            )) as ArchivistToolResultWithStructured)
          : null;

      const combinedRefs: RetrievedTraceRef[] = [
        ...loreRefs,
        ...(restMemory?.details.refs ?? []),
        ...(restTurns?.details.refs ?? []),
      ];
      const mergedText = formatEnrichedSearchText(loreLines, [
        restMemory,
        restTurns,
      ]);

      ctx.onToolRecorded?.({
        toolCallId,
        toolName: "search_archive",
        query,
        refs: combinedRefs,
        entryIds: loreRefs.map((r) => r.id),
      });

      return {
        content: [{ type: "text", text: mergedText }],
        details: {
          query,
          hitCount: combinedRefs.length,
          refs: combinedRefs,
        },
      };
    },
  };

  // Canonical `name ASC` order for prefix-cache stability.
  return [wrappedRead, wrappedSearch];
}

export interface HistoricalToolResultMeta {
  readonly entryIds: readonly string[];
  readonly turnsAgo: number;
  readonly turnIndex?: number;
  readonly totalTurns?: number;
}

/**
 * Determines whether a historical tool result turn should be folded into a compact
 * placeholder. When `turnIndex` and `totalTurns` are available and `maxFreshnessTurns > 0`,
 * expiration snaps to fixed `foldBlockTurns` boundaries so prefixes stay byte-identical
 * for `(foldBlockTurns - 1)` consecutive turns between batch folds.
 */
export function isHistoricalToolTurnExpired(args: {
  readonly turnsAgo: number;
  readonly turnIndex?: number;
  readonly totalTurns?: number;
  readonly maxFreshnessTurns: number;
  readonly foldBlockTurns?: number;
}): boolean {
  const maxFreshness = Math.max(0, Math.floor(args.maxFreshnessTurns));
  if (maxFreshness === 0) {
    return args.turnsAgo > 0;
  }
  const requestedBlock = Math.max(
    1,
    Math.floor(args.foldBlockTurns ?? DEFAULT_TOOL_FOLD_BLOCK_TURNS),
  );
  const effectiveBlock = Math.min(requestedBlock, maxFreshness);
  if (
    args.turnIndex !== undefined &&
    args.totalTurns !== undefined &&
    effectiveBlock > 1
  ) {
    const rawCutoff = args.totalTurns - 1 - maxFreshness;
    if (rawCutoff <= 0) {
      return false;
    }
    const alignedCutoff = Math.floor(rawCutoff / effectiveBlock) * effectiveBlock;
    return args.turnIndex < alignedCutoff;
  }
  return args.turnsAgo > maxFreshness;
}

function buildAncestryAssistantTurnIndexMap(
  ancestry: readonly MessageNodeDto[],
): {
  readonly indexByNodeId: Map<string, number>;
  readonly totalAssistantTurns: number;
} {
  const dialogNodes = ancestry.filter(
    (node) => node.role === "user" || node.role === "assistant",
  );
  const priorCount =
    dialogNodes.length > 0 && dialogNodes[dialogNodes.length - 1]?.role === "user"
      ? dialogNodes.length - 1
      : dialogNodes.length;
  const indexByNodeId = new Map<string, number>();
  let assistantIdx = 0;
  for (let i = 0; i < priorCount; i += 1) {
    const node = dialogNodes[i]!;
    if (node.role !== "assistant") {
      continue;
    }
    indexByNodeId.set(node.id, assistantIdx);
    assistantIdx += 1;
  }
  return { indexByNodeId, totalAssistantTurns: assistantIdx };
}

/**
 * Collects lorebook entry IDs fetched via successful `read_entry` tool calls
 * still sitting unfolded in prior ancestry (using the same block-aligned expiration
 * boundary as `createRetrievalTransformContext`), so dynamic ST keyword injection
 * skips verbatim duplicates without mutating the byte-stable static catalog prefix.
 */
export function collectActiveToolReadLoreIds(
  ancestry: readonly MessageNodeDto[],
  maxFreshnessTurns = DEFAULT_TOOL_FRESHNESS_TURNS,
  foldBlockTurns = DEFAULT_TOOL_FOLD_BLOCK_TURNS,
): Set<string> {
  const dialogNodes = ancestry.filter(
    (node) => node.role === "user" || node.role === "assistant",
  );
  const priorCount =
    dialogNodes.length > 0 && dialogNodes[dialogNodes.length - 1]?.role === "user"
      ? dialogNodes.length - 1
      : dialogNodes.length;
  const { indexByNodeId, totalAssistantTurns } =
    buildAncestryAssistantTurnIndexMap(ancestry);
  const activeIds = new Set<string>();
  for (let i = 0; i < priorCount; i += 1) {
    const node = dialogNodes[i]!;
    if (node.role !== "assistant") {
      continue;
    }
    const turnIndex = indexByNodeId.get(node.id);
    const turnsAgo =
      turnIndex !== undefined
        ? Math.max(0, totalAssistantTurns - 1 - turnIndex)
        : Math.max(0, Math.floor((priorCount - i) / 2));
    if (
      isHistoricalToolTurnExpired({
        turnsAgo,
        turnIndex,
        totalTurns: totalAssistantTurns,
        maxFreshnessTurns,
        foldBlockTurns,
      })
    ) {
      continue;
    }
    const exchanges = node.metadata.toolExchanges;
    if (!exchanges || exchanges.length === 0) {
      continue;
    }
    for (const exchange of exchanges) {
      const kindByCallId = new Map(
        exchange.toolCalls.map((tc) => [tc.id, tc.arguments["kind"]]),
      );
      for (const tr of exchange.toolResults) {
        if (
          tr.toolName !== "read_entry" ||
          tr.isError ||
          kindByCallId.get(tr.toolCallId) === "past_turn"
        ) {
          continue;
        }
        for (const id of tr.entryIds ?? []) {
          activeIds.add(id);
        }
      }
    }
  }
  return activeIds;
}

export function expandHistoryWithNativeToolExchanges(args: {
  readonly history: ReadonlyArray<{
    readonly role: "user" | "assistant";
    readonly content: string;
    readonly sourceNodeIds?: readonly string[];
  }>;
  readonly ancestry: readonly MessageNodeDto[];
  readonly currentModel: Model<Api>;
  readonly now?: number;
  readonly maxFreshnessTurns?: number;
  readonly foldBlockTurns?: number;
}): {
  readonly messages: AgentMessage[];
  readonly toolResultMeta: Map<string, HistoricalToolResultMeta>;
  readonly recentlyReadLoreIds: Set<string>;
} {
  const now = args.now ?? Date.now();
  const maxFreshnessTurns =
    args.maxFreshnessTurns ?? DEFAULT_TOOL_FRESHNESS_TURNS;
  const foldBlockTurns = args.foldBlockTurns ?? DEFAULT_TOOL_FOLD_BLOCK_TURNS;
  const nodeById = new Map(args.ancestry.map((node) => [node.id, node]));
  const {
    indexByNodeId: ancestryAssistantIndexById,
    totalAssistantTurns: ancestryAssistantTurns,
  } = buildAncestryAssistantTurnIndexMap(args.ancestry);
  const totalMessages = args.history.length;
  let historyAssistantTurns = 0;
  for (const entry of args.history) {
    if (entry.role === "assistant") {
      historyAssistantTurns += 1;
    }
  }
  const useAncestryTurnGrid =
    ancestryAssistantTurns > 0 && ancestryAssistantTurns >= historyAssistantTurns;

  const messages: AgentMessage[] = [];
  const toolResultMeta = new Map<string, HistoricalToolResultMeta>();
  const recentlyReadLoreIds = new Set<string>();
  let historyAssistantIdx = 0;

  for (let i = 0; i < totalMessages; i += 1) {
    const entry = args.history[i]!;
    if (entry.role === "user") {
      const userMsg: UserMessage = {
        role: "user",
        content: entry.content,
        timestamp: now,
      };
      messages.push(userMsg);
      continue;
    }

    const currentHistoryAssistantIdx = historyAssistantIdx;
    historyAssistantIdx += 1;

    const fallbackTurnsAgo = Math.max(0, Math.floor((totalMessages - i) / 2));
    for (const nodeId of entry.sourceNodeIds ?? []) {
      const exchanges = nodeById.get(nodeId)?.metadata.toolExchanges;
      if (!exchanges || exchanges.length === 0) {
        continue;
      }
      const ancestryIdx = useAncestryTurnGrid
        ? ancestryAssistantIndexById.get(nodeId)
        : undefined;
      const turnIndex =
        ancestryIdx !== undefined ? ancestryIdx : currentHistoryAssistantIdx;
      const totalTurns =
        ancestryIdx !== undefined ? ancestryAssistantTurns : historyAssistantTurns;
      const turnsAgo =
        totalTurns > 0
          ? Math.max(0, totalTurns - 1 - turnIndex)
          : fallbackTurnsAgo;

      for (const exchange of exchanges) {
        const assistantCallMsg: AssistantMessage = {
          role: "assistant",
          api: exchange.api as Api,
          provider: exchange.provider,
          model: exchange.model,
          timestamp: exchange.timestamp,
          stopReason: "toolUse",
          usage: {
            input: 0,
            output: 0,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: 0,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          content: exchange.toolCalls.map(
            (tc): ToolCall => ({
              type: "toolCall",
              id: tc.id,
              name: tc.name,
              arguments: JSON.parse(
                JSON.stringify(tc.arguments),
              ) as ToolCall["arguments"],
              ...(tc.thoughtSignature
                ? { thoughtSignature: tc.thoughtSignature }
                : {}),
            }),
          ),
        };
        messages.push(assistantCallMsg);
        for (const tr of exchange.toolResults) {
          const entryIds = tr.entryIds ?? [];
          toolResultMeta.set(tr.toolCallId, {
            entryIds,
            turnsAgo,
            turnIndex,
            totalTurns,
          });
          if (
            tr.toolName === "read_entry" &&
            !tr.isError &&
            !isHistoricalToolTurnExpired({
              turnsAgo,
              turnIndex,
              totalTurns,
              maxFreshnessTurns,
              foldBlockTurns,
            })
          ) {
            for (const id of entryIds) {
              recentlyReadLoreIds.add(id);
            }
          }
          const resultMsg: ToolResultMessage = {
            role: "toolResult",
            toolCallId: tr.toolCallId,
            toolName: tr.toolName,
            content: [{ type: "text", text: tr.text }],
            isError: tr.isError === true,
            timestamp: tr.timestamp,
          };
          messages.push(resultMsg);
        }
      }
    }

    const assistantTextMsg: AssistantMessage = {
      role: "assistant",
      content: [{ type: "text", text: entry.content }],
      api: args.currentModel.api,
      provider: args.currentModel.provider,
      model: args.currentModel.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: now,
    };
    messages.push(assistantTextMsg);
  }

  return { messages, toolResultMeta, recentlyReadLoreIds };
}

export function createRetrievalTransformContext(args: {
  readonly mutedLoreIds: ReadonlySet<string>;
  readonly toolResultMeta: ReadonlyMap<string, HistoricalToolResultMeta>;
  readonly maxFreshnessTurns?: number;
  readonly foldBlockTurns?: number;
}): NonNullable<AgentLoopConfig["transformContext"]> {
  const maxFreshnessTurns =
    args.maxFreshnessTurns ?? DEFAULT_TOOL_FRESHNESS_TURNS;
  const foldBlockTurns = args.foldBlockTurns ?? DEFAULT_TOOL_FOLD_BLOCK_TURNS;

  return async (messages) => {
    let changed = false;
    const next = messages.map((msg) => {
      if (msg.role !== "toolResult") {
        return msg;
      }
      const meta = args.toolResultMeta.get(msg.toolCallId);
      if (!meta) {
        return msg;
      }
      const isMuted = meta.entryIds.some((id) => args.mutedLoreIds.has(id));
      if (isMuted) {
        changed = true;
        return {
          ...msg,
          content: [{ type: "text" as const, text: "[已静音条目，正文已省略]" }],
        };
      }
      if (
        isHistoricalToolTurnExpired({
          turnsAgo: meta.turnsAgo,
          turnIndex: meta.turnIndex,
          totalTurns: meta.totalTurns,
          maxFreshnessTurns,
          foldBlockTurns,
        })
      ) {
        changed = true;
        const idHint =
          meta.entryIds.length > 0 ? ` (${meta.entryIds.join(", ")})` : "";
        return {
          ...msg,
          content: [
            {
              type: "text" as const,
              text: `[早期已查阅内容${idHint}已折叠，如需请重新调用 read_entry]`,
            },
          ],
        };
      }
      return msg;
    });
    return changed ? next : messages;
  };
}

export function createRetrievalConvertToLlm(options: {
  readonly shouldFlattenTools: () => boolean;
}): AgentLoopConfig["convertToLlm"] {
  return (messages) => {
    const flatten = options.shouldFlattenTools();
    const out: Message[] = [];
    for (const msg of messages) {
      if (
        msg.role !== "system" &&
        msg.role !== "user" &&
        msg.role !== "assistant" &&
        msg.role !== "toolResult"
      ) {
        continue;
      }
      if (!flatten) {
        out.push(msg);
        continue;
      }
      if (msg.role === "assistant") {
        const textBlocks = msg.content.filter((b) => b.type === "text");
        if (textBlocks.length === 0) {
          continue;
        }
        out.push({ ...msg, content: textBlocks });
        continue;
      }
      if (msg.role === "toolResult") {
        const text = msg.content
          .filter((b): b is { type: "text"; text: string } => b.type === "text")
          .map((b) => b.text.trim())
          .filter((t) => t.length > 0)
          .join("\n");
        if (
          text.length === 0 ||
          msg.isError ||
          text === "[已静音条目，正文已省略]"
        ) {
          continue;
        }
        const prev = out.at(-1);
        const note = `[历史查阅参考]\n${text}`;
        if (prev && prev.role === "user" && typeof prev.content === "string") {
          out[out.length - 1] = {
            ...prev,
            content: `${prev.content}\n\n${note}`,
          };
        } else {
          out.push({ role: "user", content: note, timestamp: msg.timestamp });
        }
        continue;
      }
      out.push(msg);
    }
    return out;
  };
}

export interface ToolBudgetGuards {
  readonly beforeToolCall: NonNullable<AgentLoopConfig["beforeToolCall"]>;
  readonly onTurnComplete: (hasToolResults: boolean) => boolean;
  readonly isBudgetExhausted: () => boolean;
  readonly shouldStripTools: () => boolean;
  readonly reset: () => void;
}

export function createToolBudgetGuards(options?: {
  readonly maxRounds?: number;
  readonly maxSearchCalls?: number;
  readonly maxReadCalls?: number;
  readonly maxTotalCalls?: number;
}): ToolBudgetGuards {
  const maxRounds = options?.maxRounds ?? DEFAULT_MAX_TOOL_ROUNDS;
  const maxSearchCalls = options?.maxSearchCalls ?? DEFAULT_MAX_SEARCH_CALLS;
  const maxReadCalls = options?.maxReadCalls ?? DEFAULT_MAX_READ_CALLS;
  const explicitMaxTotal = options?.maxTotalCalls;
  let completedRounds = 0;
  let executedCalls = 0;
  let searchCalls = 0;
  let readCalls = 0;

  return {
    beforeToolCall: async (ctx) => {
      if (completedRounds >= maxRounds) {
        return {
          block: true,
          reason: `已达本轮查档轮次上限（${String(maxRounds)} 轮），请立即基于已有信息撰写正文。`,
        };
      }
      if (explicitMaxTotal !== undefined) {
        if (executedCalls >= explicitMaxTotal) {
          return {
            block: true,
            reason: `已达本轮查档次数上限（${String(explicitMaxTotal)} 次），请立即基于已有信息撰写正文。`,
          };
        }
        executedCalls += 1;
        return undefined;
      }
      const toolName = ctx.toolCall.name;
      if (toolName === "search_archive") {
        if (searchCalls >= maxSearchCalls) {
          return {
            block: true,
            reason: `已达本轮搜索上限（${String(maxSearchCalls)} 次），请直接精读已有候选或撰写正文。`,
          };
        }
        searchCalls += 1;
        executedCalls += 1;
        return undefined;
      }
      if (toolName === "read_entry") {
        if (readCalls >= maxReadCalls) {
          return {
            block: true,
            reason: `已达本轮精读上限（${String(maxReadCalls)} 次），请立即基于已有信息撰写正文。`,
          };
        }
        readCalls += 1;
        executedCalls += 1;
        return undefined;
      }
      if (executedCalls >= maxSearchCalls + maxReadCalls) {
        return {
          block: true,
          reason: "已达本轮查档次数上限，请立即基于已有信息撰写正文。",
        };
      }
      executedCalls += 1;
      return undefined;
    },
    onTurnComplete: (hasToolResults) => {
      if (!hasToolResults) {
        return false;
      }
      completedRounds += 1;
      // Leave room for a prose-only final turn (toolChoice: "none", then tools: [] fallback)
      // before cutting the loop unconditionally.
      return completedRounds > maxRounds + 1;
    },
    isBudgetExhausted: () =>
      completedRounds >= maxRounds ||
      (explicitMaxTotal !== undefined
        ? executedCalls >= explicitMaxTotal
        : searchCalls >= maxSearchCalls && readCalls >= maxReadCalls),
    shouldStripTools: () => completedRounds > maxRounds,
    reset: () => {
      completedRounds = 0;
      executedCalls = 0;
      searchCalls = 0;
      readCalls = 0;
    },
  };
}

/**
 * Forces `toolChoice: "none"` once retrieval budget is exhausted so the model
 * finishes with narrative prose while keeping tool declarations intact for KV caching.
 */
export function wrapStreamFnForToolBudget(
  streamFn: StreamFn,
  guards: ToolBudgetGuards | null,
): StreamFn {
  if (!guards) {
    return streamFn;
  }
  return (model, context, options) =>
    streamFn(
      model,
      context,
      guards.isBudgetExhausted() ? { ...options, toolChoice: "none" } : options,
    );
}

export function buildPersistedToolArtifacts(args: {
  readonly exchanges: ReadonlyArray<{
    readonly assistantMessage: AssistantMessage;
    readonly toolResults: readonly ToolResultMessage[];
  }>;
  readonly recordedByCallId: ReadonlyMap<string, RecordedToolCallMeta>;
}): {
  readonly toolExchanges: PersistedToolExchange[];
  readonly retrievedTrace: RetrievedTraceItem[];
} {
  const toolExchanges: PersistedToolExchange[] = [];
  const retrievedTrace: RetrievedTraceItem[] = [];

  for (let i = 0; i < args.exchanges.length && toolExchanges.length < 4; i += 1) {
    const turn = args.exchanges[i]!;
    const toolCalls: PersistedToolCall[] = [];
    for (const block of turn.assistantMessage.content) {
      if (block.type !== "toolCall") {
        continue;
      }
      const rawArgs =
        block.arguments &&
        typeof block.arguments === "object" &&
        !Array.isArray(block.arguments)
          ? (block.arguments as Record<string, unknown>)
          : {};
      toolCalls.push({
        id: block.id,
        name: block.name,
        arguments: rawArgs,
        ...(block.thoughtSignature
          ? { thoughtSignature: block.thoughtSignature }
          : {}),
      });
    }
    if (toolCalls.length === 0) {
      continue;
    }

    const toolResults: PersistedToolResult[] = turn.toolResults.map((tr) => {
      const meta = args.recordedByCallId.get(tr.toolCallId);
      const text = tr.content
        .filter((b): b is { type: "text"; text: string } => b.type === "text")
        .map((b) => b.text)
        .join("\n");
      if (meta && retrievedTrace.length < 10) {
        retrievedTrace.push({
          toolName: meta.toolName,
          query: meta.query,
          hitCount: meta.refs.length,
          round: i + 1,
          refs: [...meta.refs],
        });
      }
      return {
        toolCallId: tr.toolCallId,
        toolName: tr.toolName,
        text,
        ...(tr.isError ? { isError: true } : {}),
        ...(meta && meta.entryIds.length > 0 ? { entryIds: [...meta.entryIds] } : {}),
        timestamp: tr.timestamp,
      };
    });

    toolExchanges.push({
      api: turn.assistantMessage.api,
      provider: turn.assistantMessage.provider,
      model: turn.assistantMessage.model,
      timestamp: turn.assistantMessage.timestamp,
      toolCalls,
      toolResults,
    });
  }

  return { toolExchanges, retrievedTrace };
}

const TOOLS_UNSUPPORTED_RE =
  /tool(?:s|\s*calling|\s*use)?\s*(?:is|are)?\s*(?:not\s+supported|unsupported|disabled)|does\s+not\s+support\s+(?:tools|function)|function\s*call(?:ing)?\s*(?:is)?\s*(?:not\s+supported|unsupported)|unknown\s+field.*tools/i;

const STATUS_CODE_IN_ERROR_RE = /\b(400|404|422)\b/;

export function isToolsUnsupportedError(
  httpStatus: number | null,
  message: string | null,
): boolean {
  if (message === null || !TOOLS_UNSUPPORTED_RE.test(message)) {
    return false;
  }
  if (httpStatus === 400 || httpStatus === 422 || httpStatus === 404) {
    return true;
  }
  return httpStatus === null && STATUS_CODE_IN_ERROR_RE.test(message);
}

export interface TurnRetrievalRuntime<TCompiled = unknown> {
  readonly tools: AgentTool<any>[];
  readonly mutedLoreIds: ReadonlySet<string>;
  readonly getRecordedByCallId: () => ReadonlyMap<string, RecordedToolCallMeta>;
  readonly resetRecorded: () => void;
  readonly compileFallbackPrompt: (signal: AbortSignal) => Promise<TCompiled>;
}

export interface StaticRetrievalContext {
  readonly config: ResolvedToolRetrievalConfig;
  readonly books: readonly LorebookDto[];
  readonly enrichedIndex: EnrichedLoreIndexFile;
  readonly promotedEntryIds: ReadonlySet<string>;
  readonly extraStaticBookIds: ReadonlySet<string>;
  readonly mutedSet: ReadonlySet<string>;
  readonly staticRetrievalBlock: string;
}

export function buildStaticRetrievalContextForSession(args: {
  readonly db: SqliteDb;
  readonly session: SessionSummaryDto;
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly modelContextWindow?: number;
}): StaticRetrievalContext | null {
  const config = resolveToolRetrievalConfig(args.session.samplingParams);
  if (!config.isToolArm) {
    return null;
  }
  const books = listLorebooks(args.db, args.character.id);
  const enrichedIndex = loadEnrichedLoreIndexFromDb(
    args.db,
    books.map((book) => book.id),
    { includeEmbeddings: false },
  );
  const charName = args.character.name.trim() || "Assistant";
  const userName = args.persona?.name.trim() || "User";
  const staticSeed = `${args.session.id}:static`;
  const mutedLoreIds = args.session.samplingParams.mutedLoreEntryIds ?? [];
  const mutedSet = new Set(mutedLoreIds);
  const { effectiveBudget } = computePromptBudget({
    modelContextWindow: args.modelContextWindow,
    samplingParams: args.session.samplingParams,
  });
  const extraStaticBookIds = config.usesCatalog
    ? findLowCompressionAutoBookIds(books, enrichedIndex, {
        charName,
        estimateRawTokens: (text) => estimateTokens(text, 1.0),
        isEligibleEntry: (entry) => !isAtDepthLoreEntry(entry),
      })
    : new Set<string>();
  const staticLore = resolveStaticLoreSelection({
    books,
    effectiveBudget,
    existingLock: getSessionStaticLoreLock(args.db, args.session.id),
    mutedEntryIds: mutedLoreIds,
    charName,
    userName,
    staticSeed,
    extraStaticBookIds,
  });
  const catalog = formatStaticEnrichedCatalog(books, enrichedIndex, {
    excludeIds: staticLore.promotedEntryIds,
    mutedIds: mutedSet,
    charName,
  });
  const staticRetrievalBlock = buildStaticRetrievalInstruction({
    config,
    catalogText: config.usesCatalog ? catalog.text : "",
    manifestText: config.usesCatalog ? "" : catalog.manifestText,
    catalogTruncated: config.usesCatalog ? catalog.truncated : false,
    totalDynamicEntries: catalog.totalDynamicEntries,
    hasArchiveHistory: config.usesSearchTool,
  });
  return {
    config,
    books,
    enrichedIndex,
    promotedEntryIds: staticLore.promotedEntryIds,
    extraStaticBookIds,
    mutedSet,
    staticRetrievalBlock,
  };
}

export function createTurnRetrievalSession<TCompiled>(args: {
  readonly db: SqliteDb;
  readonly memoryDeps: MemoryServiceDeps;
  readonly session: SessionSummaryDto;
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly ancestry: readonly MessageNodeDto[];
  readonly outOfWindowNodeIds: readonly string[];
  readonly alreadyInjectedLoreIds: readonly string[];
  readonly alreadyInjectedMemoryIds: readonly string[];
  readonly mode: "turn" | "swipe";
  readonly targetModelId: string;
  readonly modelContextWindow?: number;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly compileFallbackPrompt: (signal: AbortSignal) => Promise<TCompiled>;
}): TurnRetrievalRuntime<TCompiled> | null {
  const ctx = buildStaticRetrievalContextForSession({
    db: args.db,
    session: args.session,
    character: args.character,
    persona: args.persona,
    modelContextWindow: args.modelContextWindow,
  });
  if (!ctx || ctx.staticRetrievalBlock.length === 0) {
    return null;
  }
  const outOfWindowSet = new Set(args.outOfWindowNodeIds);
  const ancestryNodeIds = args.ancestry.map((node) => node.id);
  const inWindowNodeIds = new Set(
    ancestryNodeIds.filter((id) => !outOfWindowSet.has(id)),
  );
  const outOfWindowTurns: OutOfWindowTurnRecord[] = [];
  let dialogTurnIdx = 0;
  for (const node of args.ancestry) {
    if (node.role !== "user" && node.role !== "assistant") {
      continue;
    }
    dialogTurnIdx += 1;
    if (outOfWindowSet.has(node.id)) {
      outOfWindowTurns.push({
        nodeId: node.id,
        turnIndex: dialogTurnIdx,
        role: node.role,
        rawContent: node.content,
      });
    }
  }
  const injectedMemorySet = new Set(args.alreadyInjectedMemoryIds);
  const memorySummary = describeActorVisibleActiveMemories(
    args.db,
    args.session.id,
    args.character.id,
    ancestryNodeIds,
    inWindowNodeIds,
    injectedMemorySet,
  );
  const charName = args.character.name.trim() || "Assistant";
  const userName = args.persona?.name.trim() || "User";
  const activeLeafId =
    args.session.activeLeafId ?? args.ancestry.at(-1)?.id ?? null;
  const recorded = new Map<string, RecordedToolCallMeta>();
  const tools = createMainActorRetrievalTools({
    config: ctx.config,
    sessionId: args.session.id,
    books: ctx.books,
    enrichedIndex: ctx.enrichedIndex,
    loadEnrichedIndexForSearch: () =>
      loadEnrichedLoreIndexFromDb(
        args.db,
        ctx.books.filter((book) => book.enabled).map((book) => book.id),
        { includeEmbeddings: true },
      ),
    loadEnrichedVectorsForSearch: (model, dim) =>
      loadEnrichedLoreVectorsFromDb(
        args.db,
        ctx.books.filter((book) => book.enabled).map((book) => book.id),
        model,
        dim,
      ),
    resolveRerankSlot: () => resolveSlotProvider(args.db, "rerank"),
    memoryDeps: args.memoryDeps,
    ancestryNodeIds,
    outOfWindowTurns,
    persistentOrOutOfWindowMemoryCount:
      memorySummary.persistentOrOutOfWindowCount,
    alreadyInjectedLoreIds: new Set([
      ...ctx.promotedEntryIds,
      ...args.alreadyInjectedLoreIds,
    ]),
    alreadyInjectedMemoryIds: injectedMemorySet,
    mutedLoreIds: ctx.mutedSet,
    charName,
    userName,
    turnSeed: `${args.session.id}:${activeLeafId ?? "root"}:${args.mode}`,
    calibrationFactor: computeCalibrationFactor(args.ancestry, args.targetModelId),
    fetchImpl: args.fetchImpl,
    lookupFn: args.lookupFn,
    onToolRecorded: (record) => {
      recorded.set(record.toolCallId, record);
    },
  });

  return {
    tools,
    mutedLoreIds: ctx.mutedSet,
    getRecordedByCallId: () => recorded,
    resetRecorded: () => {
      recorded.clear();
    },
    compileFallbackPrompt: args.compileFallbackPrompt,
  };
}
