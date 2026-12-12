import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  type EmbeddingResult,
  type ResolvedSlotProvider,
  bufferToFloat32,
  requestEmbedding,
} from "../memory/embeddings.ts";
import {
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE,
  DEFAULT_CANDIDATE_POOL_PER_CHANNEL,
  type MustIncludeStatus,
  retrieveLorebooksBm25f,
} from "./bm25f-retriever.ts";
import { expandMacros } from "../prompts/macros.ts";
import {
  LORE_SEPARATOR_OVERHEAD_TOKENS,
  formatLoreSnippet,
} from "../prompts/tier2-allocator.ts";
import { estimateTokens } from "../prompts/token-budget.ts";
import {
  hasIndexedLorebookEntryEmbeddings,
  loadLorebookEmbeddingRows,
  resolveEffectiveEmbeddingModelId,
} from "./index-store.ts";

/**
 * Absolute cosine similarity floor applied to zero-lexical candidates in active hybrid
 * search (`search_archive`), aligned with `bm25f-retriever.ts` so the relative z-score
 * tail gate (`max(floor, median + z * scaled MAD)`) adapts cleanly across embedding models.
 */
export const DEFAULT_LORE_MIN_COSINE = DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE;
/** Stricter absolute cosine cutoff for passive automatic dialogue recall. */
export const AUTO_LORE_MIN_COSINE = 0.55;
/** Query embedding timeout for explicit tool search (`search_archive`). */
export const LORE_QUERY_EMBED_TIMEOUT_MS = 1_200;
/** Raised query embedding timeout for user-opted-in passive semantic lore recall. */
export const AUTO_LORE_QUERY_EMBED_TIMEOUT_MS = 2_500;
export const HYBRID_LORE_MAX_ITEMS = 4;
export const HYBRID_LORE_MAX_TOKENS_CAP = 1_600;
export const HYBRID_LORE_BUDGET_RATIO = 0.08;

const SHORT_QUERY_MAX_CHARS = 4;
const CONTEXT_QUERY_MAX_CHARS = 120;
const STRIP_PUNCT_RE = /[\p{P}\p{S}\s]+/gu;

export type LoreHybridMatchSource = "vector" | "fts" | "substring";
export type LoreHybridLexicalMode = "hybrid" | "rerank_only";

export type LoreHybridDegradedReason =
  | "aborted"
  | "embedding_timeout"
  | "short_query"
  | "no_embedding_slot"
  | "no_indexed_entries"
  | null;

export interface HybridLoreSearchDeps {
  readonly db: SqliteDb;
  readonly resolveEmbeddingProvider: () => ResolvedSlotProvider | null;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export interface HybridLoreSearchOptions {
  readonly books: readonly LorebookDto[];
  readonly queryText: string;
  readonly contextQueryText?: string;
  readonly mustInclude?: readonly string[];
  readonly mode?: "turn" | "swipe" | "continue" | "impersonate";
  readonly excludeIds?: ReadonlySet<string> | readonly string[];
  readonly mutedIds?: ReadonlySet<string> | readonly string[];
  readonly maxItems?: number;
  readonly maxTokens?: number;
  readonly minCosine?: number;
  /**
   * Controls how `FTS5 trigram` + exact substring participate in RRF:
   * - `"hybrid"` (default): explicit short-query tool lookup (`search_archive`), lexical channels may recall standalone.
   * - `"rerank_only"`: passive automatic dialogue recall, lexical channels only rerank candidates that already passed `minCosine`.
   */
  readonly lexicalMode?: LoreHybridLexicalMode;
  readonly embeddingTimeoutMs?: number;
  /**
   * Precomputed query embedding shared with memory retrieval in the same turn.
   * Pass `undefined` to let this function fetch when eligible, or `null` when
   * the caller already attempted/skipped remote embedding this turn.
   */
  readonly precomputedQueryEmbedding?: EmbeddingResult | null;
  readonly precomputedEmbeddingTimedOut?: boolean;
  readonly charName?: string;
  readonly userName?: string;
  readonly seedPrefix?: string;
  readonly calibrationFactor?: number;
  readonly signal?: AbortSignal;
}

export interface HybridLoreSearchHit {
  readonly id: string;
  readonly lorebookId: string;
  readonly bookName: string;
  readonly entry: LorebookEntryDto;
  readonly score: number;
  readonly lexicalStrong?: boolean;
  readonly cosineSimilarity: number | null;
  readonly matchedBy: readonly LoreHybridMatchSource[];
  readonly tokens: number;
  readonly kwicSnippet?: string;
}

export interface HybridLoreSearchResult {
  readonly hits: readonly HybridLoreSearchHit[];
  readonly vectorHitCount: number;
  readonly topCosine: number | null;
  readonly degradedReason: LoreHybridDegradedReason;
  readonly mustIncludeTerms?: readonly string[];
  readonly mustIncludeStatus?: MustIncludeStatus;
}

interface CandidateEntry {
  readonly book: LorebookDto;
  readonly entry: LorebookEntryDto;
  readonly normTitle: string;
  readonly normKeys: readonly string[];
  readonly normSecondaryKeys: readonly string[];
  readonly normBody: string;
}

function toIdSet(
  input: ReadonlySet<string> | readonly string[] | undefined,
): ReadonlySet<string> {
  if (!input) {
    return new Set();
  }
  return input instanceof Set ? input : new Set(input);
}

export function computeHybridLoreMaxTokens(effectiveBudget: number): number {
  if (!Number.isFinite(effectiveBudget) || effectiveBudget <= 0) {
    return 0;
  }
  return Math.min(
    HYBRID_LORE_MAX_TOKENS_CAP,
    Math.floor(effectiveBudget * HYBRID_LORE_BUDGET_RATIO),
  );
}

export function shouldSkipRemoteLoreEmbedding(
  queryText: string,
  mode?: "turn" | "swipe" | "continue" | "impersonate",
): boolean {
  if (mode === "continue" || mode === "impersonate") {
    return true;
  }
  const stripped = queryText.normalize("NFKC").replace(STRIP_PUNCT_RE, "");
  return Array.from(stripped).length <= SHORT_QUERY_MAX_CHARS;
}

function estimateEntryTokens(
  entry: LorebookEntryDto,
  options: HybridLoreSearchOptions,
): number {
  const charName = options.charName?.trim() || "Assistant";
  const userName = options.userName?.trim() || "User";
  const seedPrefix = options.seedPrefix ?? "hybrid";
  const rawTitle = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
  const expandedTitle = expandMacros(rawTitle, {
    charName,
    userName,
    seed: `${seedPrefix}:lore:${entry.id}:name`,
  });
  const expandedBody = expandMacros(entry.content.trim(), {
    charName,
    userName,
    seed: `${seedPrefix}:lore:${entry.id}:body`,
  });
  const formatted = formatLoreSnippet(expandedTitle, expandedBody);
  if (formatted.length === 0) {
    return 0;
  }
  return (
    estimateTokens(formatted, options.calibrationFactor ?? 1.0) +
    LORE_SEPARATOR_OVERHEAD_TOKENS
  );
}

/**
 * Zero-LLM three-way hybrid lorebook recall:
 * 1. Exact JS cosine similarity over `lorebook_entry_embeddings` (strict model + dim
 *    match, gated by absolute `minCosine` BEFORE RRF).
 * 2. SQLite `lorebook_entries_fts` trigram BM25 (`title` / `keys_text` weighted above `content`).
 * 3. Lightweight exact substring fallback covering 2-char CJK words missed by trigrams.
 */
export async function hybridSearchLorebooks(
  deps: HybridLoreSearchDeps,
  options: HybridLoreSearchOptions,
): Promise<HybridLoreSearchResult> {
  if (options.signal?.aborted) {
    return { hits: [], vectorHitCount: 0, topCosine: null, degradedReason: "aborted" };
  }

  const excludeSet = toIdSet(options.excludeIds);
  const mutedSet = toIdSet(options.mutedIds);
  const candidates: CandidateEntry[] = [];
  const eligibleBookIdSet = new Set<string>();

  for (const book of options.books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.content.trim().length === 0 ||
        excludeSet.has(entry.id) ||
        mutedSet.has(entry.id)
      ) {
        continue;
      }
      eligibleBookIdSet.add(book.id);
      candidates.push({
        book,
        entry,
        normTitle: entry.name.normalize("NFKC").toLowerCase(),
        normKeys: entry.keys.map((k) => k.normalize("NFKC").toLowerCase()),
        normSecondaryKeys: entry.secondaryKeys.map((k) =>
          k.normalize("NFKC").toLowerCase(),
        ),
        normBody: entry.content.normalize("NFKC").toLowerCase(),
      });
    }
  }

  if (candidates.length === 0) {
    return { hits: [], vectorHitCount: 0, topCosine: null, degradedReason: null };
  }

  const candidateMap = new Map(candidates.map((c) => [c.entry.id, c]));
  const eligibleBookIds = Array.from(eligibleBookIdSet);
  const resolvedSlot = deps.resolveEmbeddingProvider();
  const activeModel = resolveEffectiveEmbeddingModelId(resolvedSlot);
  const minCosine = options.minCosine ?? DEFAULT_LORE_MIN_COSINE;
  const lexicalMode = options.lexicalMode ?? "hybrid";
  const maxItems = Math.max(
    0,
    Math.floor(options.maxItems ?? HYBRID_LORE_MAX_ITEMS),
  );
  const skipRemote = shouldSkipRemoteLoreEmbedding(options.queryText, options.mode);
  const isNonTurnSkip =
    options.mode === "continue" || options.mode === "impersonate";
  const allowShortQueryVectorFallback =
    skipRemote &&
    !isNonTurnSkip &&
    lexicalMode === "hybrid" &&
    options.queryText.trim().length > 0;

  let precomputedLexicalRetrieval: ReturnType<typeof retrieveLorebooksBm25f> | null =
    null;
  let effectiveSkipRemote = skipRemote;
  if (allowShortQueryVectorFallback) {
    precomputedLexicalRetrieval = retrieveLorebooksBm25f({
      books: options.books,
      queryText: options.queryText,
      queryEmbedding: null,
      mustInclude: options.mustInclude,
      excludeIds: excludeSet,
      mutedIds: mutedSet,
      limit: Math.max(DEFAULT_CANDIDATE_POOL_PER_CHANNEL, maxItems),
      minVectorOnlyCosine: minCosine,
      lexicalMode,
    });
    if (precomputedLexicalRetrieval.hits.length === 0) {
      effectiveSkipRemote = false;
    }
  }

  let degradedReason: LoreHybridDegradedReason = null;
  let queryEmbedding: EmbeddingResult | null = null;

  if (options.precomputedQueryEmbedding !== undefined) {
    queryEmbedding = effectiveSkipRemote ? null : options.precomputedQueryEmbedding;
    if (effectiveSkipRemote) {
      degradedReason = "short_query";
    } else if (queryEmbedding === null && options.precomputedEmbeddingTimedOut) {
      degradedReason = "embedding_timeout";
    }
  } else if (effectiveSkipRemote) {
    degradedReason = "short_query";
  } else if (!resolvedSlot || !activeModel) {
    degradedReason = "no_embedding_slot";
  } else if (
    !hasIndexedLorebookEntryEmbeddings(
      deps.db,
      Array.from(candidateMap.keys()),
      activeModel,
    )
  ) {
    degradedReason = "no_indexed_entries";
  } else {
    const trimmedPrimary = options.queryText.trim();
    const rawContext = (options.contextQueryText ?? "").trim();
    const contextChars = Array.from(rawContext);
    const trimmedContext =
      contextChars.length <= CONTEXT_QUERY_MAX_CHARS
        ? rawContext
        : contextChars.slice(-CONTEXT_QUERY_MAX_CHARS).join("");
    const embedInput =
      trimmedPrimary.length > 0 && trimmedContext.length > 0
        ? `${trimmedPrimary}\n${trimmedContext}`
        : trimmedPrimary || trimmedContext;
    let timedOut = false;
    queryEmbedding = await requestEmbedding(embedInput, resolvedSlot, {
      fetchImpl: deps.fetchImpl,
      lookupFn: deps.lookupFn,
      signal: options.signal,
      taskType: "RETRIEVAL_QUERY",
      timeoutMs: options.embeddingTimeoutMs ?? LORE_QUERY_EMBED_TIMEOUT_MS,
      onTimeout: () => {
        timedOut = true;
      },
    });
    if (options.signal?.aborted) {
      return { hits: [], vectorHitCount: 0, topCosine: null, degradedReason: "aborted" };
    }
    if (queryEmbedding === null && timedOut) {
      degradedReason = "embedding_timeout";
    }
  }

  const vectorMap = new Map<string, Float32Array>();
  if (
    queryEmbedding !== null &&
    activeModel !== null &&
    queryEmbedding.model === activeModel
  ) {
    const rows = loadLorebookEmbeddingRows(
      deps.db,
      eligibleBookIds,
      queryEmbedding.model,
      queryEmbedding.dim,
    );
    for (const row of rows) {
      if (!candidateMap.has(row.entry_id)) {
        continue;
      }
      const vec = bufferToFloat32(row.embedding_blob);
      if (vec && vec.length === queryEmbedding.dim) {
        vectorMap.set(row.entry_id, vec);
      }
    }
  }

  const resolvedQueryEmbedding =
    queryEmbedding !== null &&
    activeModel !== null &&
    queryEmbedding.model === activeModel
      ? { model: queryEmbedding.model, vector: queryEmbedding.vector }
      : null;

  const retrieval =
    resolvedQueryEmbedding === null && precomputedLexicalRetrieval !== null
      ? precomputedLexicalRetrieval
      : retrieveLorebooksBm25f({
          books: options.books,
          vectorMap,
          ...(activeModel !== null ? { vectorMapModel: activeModel } : {}),
          queryText: options.queryText,
          queryEmbedding: resolvedQueryEmbedding,
          mustInclude: options.mustInclude,
          excludeIds: excludeSet,
          mutedIds: mutedSet,
          limit: Math.max(DEFAULT_CANDIDATE_POOL_PER_CHANNEL, maxItems),
          minVectorOnlyCosine: minCosine,
          lexicalMode,
        });

  const maxTokens = options.maxTokens;
  const hits: HybridLoreSearchHit[] = [];
  let usedTokens = 0;

  for (const item of retrieval.hits) {
    if (hits.length >= maxItems) {
      break;
    }
    const tokens = estimateEntryTokens(item.entry, options);
    if (maxTokens !== undefined && usedTokens + tokens > maxTokens) {
      continue;
    }
    usedTokens += tokens;
    const matchedBy: LoreHybridMatchSource[] = [];
    if (item.cosine !== null && (lexicalMode === "rerank_only" || item.cosine >= minCosine)) {
      matchedBy.push("vector");
    }
    if (item.matchedWord) {
      matchedBy.push("fts");
    }
    if (item.matchedSubgram) {
      matchedBy.push("substring");
    }
    hits.push({
      id: item.entry.id,
      lorebookId: item.lorebookId,
      bookName: item.book.name,
      entry: item.entry,
      score: item.score,
      lexicalStrong: item.lexicalStrong,
      cosineSimilarity: item.cosine,
      matchedBy,
      tokens,
      ...(item.kwicSnippet.length > 0 ? { kwicSnippet: item.kwicSnippet } : {}),
    });
  }

  return {
    hits,
    vectorHitCount: retrieval.vectorHitCount,
    topCosine: retrieval.topCosine,
    degradedReason,
    ...(retrieval.mustIncludeTerms.length > 0
      ? { mustIncludeTerms: retrieval.mustIncludeTerms }
      : {}),
    ...(retrieval.mustIncludeStatus !== "none"
      ? { mustIncludeStatus: retrieval.mustIncludeStatus }
      : {}),
  };
}
