import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  type EmbeddingResult,
  type ResolvedSlotProvider,
  bufferToFloat32,
  cosineSimilarity,
  requestEmbedding,
} from "../memory/embeddings.ts";
import { buildFtsTrigramQuery } from "../memory/retrieval.ts";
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
 * Absolute cosine similarity gate applied BEFORE Reciprocal Rank Fusion.
 * Prevents irrelevant chitchat from surfacing via pure rank (`1 / (60 + 1)`).
 */
export const DEFAULT_LORE_MIN_COSINE = 0.52;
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
const RRF_K = 60;
const SUBSTRING_RRF_WEIGHT = 0.85;
const FTS_CANDIDATE_LIMIT = 40;
const FTS_PREFILTER_MAX_LIMIT = 240;
const SQL_IN_CHUNK_SIZE = 500;
const CONTEXT_QUERY_MAX_CHARS = 120;
const MAX_SUBSTRING_TERMS = 24;
const UBIQUITOUS_MIN_CORPUS = 6;
const UBIQUITOUS_DF_RATIO = 0.5;
const STRIP_PUNCT_RE = /[\p{P}\p{S}\s]+/gu;
const ASCII_TERM_RE = /[a-z0-9]{2,}/g;
const CJK_RUN_RE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2,}/gu;

const STOPWORD_BIGRAMS = new Set([
  "我们", "你们", "他们", "她们", "它们", "什么", "怎么", "为什", "这个",
  "那个", "这里", "那里", "可以", "不是", "没有", "已经", "一下", "一个", "知道",
  "觉得", "现在", "刚才", "时候", "因为", "所以", "如果", "但是", "还是", "或者",
  "自己", "就是", "真是", "好像", "应该", "今天", "昨晚", "今晚", "有点", "哈哈",
]);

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
  readonly cosineSimilarity: number | null;
  readonly matchedBy: readonly LoreHybridMatchSource[];
  readonly tokens: number;
}

export interface HybridLoreSearchResult {
  readonly hits: readonly HybridLoreSearchHit[];
  readonly vectorHitCount: number;
  readonly topCosine: number | null;
  readonly degradedReason: LoreHybridDegradedReason;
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

function scoreExactSubstringCandidates(
  queryText: string,
  candidates: readonly CandidateEntry[],
): Map<string, number> {
  const normalized = queryText.normalize("NFKC").toLowerCase();
  const terms: string[] = [];
  const seen = new Set<string>();
  const pushTerm = (term: string): void => {
    if (terms.length >= MAX_SUBSTRING_TERMS || seen.has(term) || STOPWORD_BIGRAMS.has(term)) {
      return;
    }
    seen.add(term);
    terms.push(term);
  };
  for (const word of normalized.match(ASCII_TERM_RE) ?? []) {
    pushTerm(word);
  }
  for (const run of normalized.match(CJK_RUN_RE) ?? []) {
    const chars = Array.from(run);
    for (let i = 0; i < chars.length - 1; i += 1) {
      pushTerm(`${chars[i]!}${chars[i + 1]!}`);
    }
  }
  const scores = new Map<string, number>();
  if (terms.length === 0) {
    return scores;
  }
  const maxDf =
    candidates.length >= UBIQUITOUS_MIN_CORPUS
      ? Math.floor(candidates.length * UBIQUITOUS_DF_RATIO)
      : candidates.length;
  for (const term of terms) {
    const matches: Array<{ readonly id: string; readonly weight: number }> = [];
    for (const c of candidates) {
      let weight = 0;
      if (c.normTitle.includes(term)) weight = Math.max(weight, 4.0);
      if (c.normKeys.some((k) => k.includes(term))) weight = Math.max(weight, 3.5);
      if (c.normSecondaryKeys.some((k) => k.includes(term))) weight = Math.max(weight, 2.0);
      if (weight === 0 && c.normBody.includes(term)) weight = 1.0;
      if (weight > 0) matches.push({ id: c.entry.id, weight });
    }
    if (matches.length > 0 && matches.length <= maxDf) {
      for (const m of matches) {
        scores.set(m.id, (scores.get(m.id) ?? 0) + m.weight);
      }
    }
  }
  return scores;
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
  const skipRemote = shouldSkipRemoteLoreEmbedding(options.queryText, options.mode);

  let degradedReason: LoreHybridDegradedReason = null;
  let queryEmbedding: EmbeddingResult | null = null;

  if (options.precomputedQueryEmbedding !== undefined) {
    queryEmbedding = skipRemote ? null : options.precomputedQueryEmbedding;
    if (skipRemote) {
      degradedReason = "short_query";
    } else if (queryEmbedding === null && options.precomputedEmbeddingTimedOut) {
      degradedReason = "embedding_timeout";
    }
  } else if (skipRemote) {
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

  const minCosine = options.minCosine ?? DEFAULT_LORE_MIN_COSINE;
  const lexicalMode = options.lexicalMode ?? "hybrid";
  const vecRanks = new Map<string, number>();
  const vecScores = new Map<string, number>();
  let topCosine: number | null = null;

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
    const passing: Array<{ readonly id: string; readonly sim: number }> = [];
    for (const row of rows) {
      if (!candidateMap.has(row.entry_id)) {
        continue;
      }
      const vec = bufferToFloat32(row.embedding_blob);
      if (!vec || vec.length !== queryEmbedding.dim) {
        continue;
      }
      const sim = cosineSimilarity(queryEmbedding.vector, vec);
      if (Number.isFinite(sim)) {
        if (topCosine === null || sim > topCosine) {
          topCosine = sim;
        }
        if (sim >= minCosine) {
          passing.push({ id: row.entry_id, sim });
        }
      }
    }
    passing.sort((a, b) => b.sim - a.sim || a.id.localeCompare(b.id));
    for (let i = 0; i < passing.length; i += 1) {
      const item = passing[i]!;
      vecRanks.set(item.id, i);
      vecScores.set(item.id, item.sim);
    }
  }

  if (lexicalMode === "rerank_only" && vecRanks.size === 0) {
    return { hits: [], vectorHitCount: 0, topCosine, degradedReason };
  }

  const ftsRanks = new Map<string, number>();
  const ftsQuery = buildFtsTrigramQuery(
    options.queryText,
    lexicalMode === "rerank_only" ? undefined : options.contextQueryText,
  );
  if (ftsQuery) {
    const sqlLimit = Math.min(
      FTS_PREFILTER_MAX_LIMIT,
      Math.max(FTS_CANDIDATE_LIMIT, candidateMap.size * 4),
    );
    const scoredFts: Array<{ readonly entry_id: string; readonly bm25: number }> = [];
    for (let offset = 0; offset < eligibleBookIds.length; offset += SQL_IN_CHUNK_SIZE) {
      const chunk = eligibleBookIds.slice(offset, offset + SQL_IN_CHUNK_SIZE);
      try {
        const placeholders = chunk.map(() => "?").join(", ");
        const rows = deps.db
          .prepare(
            `SELECT entry_id, bm25(lorebook_entries_fts, 3.0, 2.5, 1.0) AS rank_score
             FROM lorebook_entries_fts
             WHERE lorebook_entries_fts MATCH ?
               AND lorebook_id IN (${placeholders})
             ORDER BY rank_score ASC
             LIMIT ?`,
          )
          .all(ftsQuery, ...chunk, sqlLimit) as Array<{
            entry_id: string;
            rank_score: number;
          }>;
        for (const row of rows) {
          if (candidateMap.has(row.entry_id)) {
            scoredFts.push({ entry_id: row.entry_id, bm25: row.rank_score });
          }
        }
      } catch {
        // Malformed or overly complex trigram expressions degrade silently to sibling channels.
      }
    }
    scoredFts.sort((a, b) => a.bm25 - b.bm25 || a.entry_id.localeCompare(b.entry_id));
    let rank = 0;
    for (const row of scoredFts) {
      if (ftsRanks.has(row.entry_id)) {
        continue;
      }
      ftsRanks.set(row.entry_id, rank);
      rank += 1;
      if (rank >= FTS_CANDIDATE_LIMIT) {
        break;
      }
    }
  }

  const subRanks = new Map<string, number>();
  const subScores = scoreExactSubstringCandidates(options.queryText, candidates);
  if (subScores.size > 0) {
    const orderedSub = Array.from(subScores.entries()).sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      const ca = candidateMap.get(a[0])!;
      const cb = candidateMap.get(b[0])!;
      return (
        cb.entry.insertionOrder - ca.entry.insertionOrder ||
        a[0].localeCompare(b[0])
      );
    });
    for (let i = 0; i < orderedSub.length; i += 1) {
      subRanks.set(orderedSub[i]![0], i);
    }
  }

  const unionIds =
    lexicalMode === "rerank_only"
      ? new Set<string>(vecRanks.keys())
      : new Set<string>([
          ...vecRanks.keys(),
          ...ftsRanks.keys(),
          ...subRanks.keys(),
        ]);
  const ranked: Array<{
    readonly candidate: CandidateEntry;
    readonly score: number;
    readonly cosine: number | null;
    readonly matchedBy: LoreHybridMatchSource[];
  }> = [];

  for (const id of unionIds) {
    const candidate = candidateMap.get(id);
    if (!candidate) {
      continue;
    }
    const matchedBy: LoreHybridMatchSource[] = [];
    let score = 0;
    const vRank = vecRanks.get(id);
    if (vRank !== undefined) {
      score += 1 / (RRF_K + vRank + 1);
      matchedBy.push("vector");
    }
    const fRank = ftsRanks.get(id);
    if (fRank !== undefined) {
      score += 1 / (RRF_K + fRank + 1);
      matchedBy.push("fts");
    }
    const sRank = subRanks.get(id);
    if (sRank !== undefined) {
      score += SUBSTRING_RRF_WEIGHT / (RRF_K + sRank + 1);
      matchedBy.push("substring");
    }
    ranked.push({
      candidate,
      score,
      cosine: vecScores.get(id) ?? null,
      matchedBy,
    });
  }

  ranked.sort(
    (a, b) =>
      b.score - a.score ||
      (b.cosine ?? -1) - (a.cosine ?? -1) ||
      b.candidate.entry.insertionOrder - a.candidate.entry.insertionOrder ||
      a.candidate.entry.id.localeCompare(b.candidate.entry.id),
  );

  const maxItems = Math.max(
    0,
    Math.floor(options.maxItems ?? HYBRID_LORE_MAX_ITEMS),
  );
  const maxTokens = options.maxTokens;
  const hits: HybridLoreSearchHit[] = [];
  let usedTokens = 0;

  for (const item of ranked) {
    if (hits.length >= maxItems) {
      break;
    }
    const tokens = estimateEntryTokens(item.candidate.entry, options);
    if (maxTokens !== undefined && usedTokens + tokens > maxTokens) {
      continue;
    }
    usedTokens += tokens;
    hits.push({
      id: item.candidate.entry.id,
      lorebookId: item.candidate.book.id,
      bookName: item.candidate.book.name,
      entry: item.candidate.entry,
      score: item.score,
      cosineSimilarity: item.cosine,
      matchedBy: item.matchedBy,
      tokens,
    });
  }

  return {
    hits,
    vectorHitCount: vecRanks.size,
    topCosine,
    degradedReason,
  };
}
