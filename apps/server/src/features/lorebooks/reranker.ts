import * as v from "valibot";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  type ResolvedSlotProvider,
  fetchJsonWithAbortTimeout,
} from "../memory/embeddings.ts";
import { tokenizeQueryForBm25f } from "./bm25f-retriever.ts";
import { truncateCodePoints } from "./search.ts";

export const DEFAULT_RERANK_TIMEOUT_MS = 3_500;
export const RERANK_MAX_DOCUMENTS = 40;
export const RERANK_DOC_MAX_CHARS = 650;
const RERANK_KWIC_MAX_CHARS = 180;
const MIN_DUAL_SEGMENT_LEAD_CHARS = 24;
const MIN_PREFIX_SUMMARY_DEDUP_CHARS = 16;
/**
 * Conservative absolute floor on `[0, 1]` probability rerankers (e.g. Qwen3-Reranker,
 * BGE-Reranker) to abstain cleanly on out-of-domain negative queries without rejecting
 * borderline positive matches.
 */
export const DEFAULT_RERANK_MIN_SCORE = 0.15;
/**
 * The relative cutoff only matters when it exceeds the absolute floor.
 */
export const DEFAULT_RERANK_RELATIVE_MIN_RATIO = 0.28;
export const DEFAULT_RERANK_LOW_CONFIDENCE_CEILING = 0.35;

export type RerankDegradedReason =
  | "unbound"
  | "too_few_candidates"
  | "unsupported_kind"
  | "aborted"
  | "timeout"
  | "upstream_error"
  | "invalid_response"
  | null;

export interface RerankCandidateInput {
  readonly id: string;
  readonly text: string;
}

export interface RerankOrderedItem {
  readonly id: string;
  readonly index: number;
  /** Original model score, before any first-stage rank adjustment. */
  readonly score: number;
}

export interface RerankResult {
  readonly applied: boolean;
  readonly items: readonly RerankOrderedItem[];
  readonly degradedReason: RerankDegradedReason;
  /** True when reranking succeeded on `[0, 1]` scores and all candidates fell below the relevance floor. */
  readonly abstained?: boolean;
  /** True when retained `[0, 1]` candidates sit in the weak-confidence band (`minScore <= top < 0.35`). */
  readonly lowConfidence?: boolean;
  /** Count of scored candidates filtered out by the absolute floor or relative margin gate. */
  readonly filteredOutCount?: number;
}

const RerankResponseSchema = v.object({
  results: v.array(
    v.object({
      index: v.pipe(v.number(), v.integer()),
      relevance_score: v.pipe(v.number(), v.finite()),
    }),
  ),
});

function buildPassthrough(
  candidates: readonly RerankCandidateInput[],
  topN: number,
  degradedReason: Exclude<RerankDegradedReason, null>,
): RerankResult {
  const limit = Math.max(0, Math.min(candidates.length, Math.floor(topN)));
  return {
    applied: false,
    items: candidates.slice(0, limit).map((item, index) => ({
      id: item.id,
      index,
      score: 0,
    })),
    degradedReason,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}

function rerankWithFauxOverlap(
  query: string,
  candidates: readonly RerankCandidateInput[],
  topN: number,
): RerankResult {
  const tokens = tokenizeQueryForBm25f(query, true);
  const scored = candidates.map((candidate, index) => {
    const norm = candidate.text.normalize("NFKC").toLowerCase();
    let score = 0;
    for (const token of tokens) {
      const surface = token.key.slice(2);
      if (surface.length > 0 && norm.includes(surface)) {
        score += token.weight;
      }
    }
    return { id: candidate.id, index, score };
  });
  scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.index - b.index));
  const limit = Math.max(1, Math.min(scored.length, Math.floor(topN)));
  return {
    applied: true,
    items: scored.slice(0, limit),
    degradedReason: null,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}

function codePointLength(text: string): number {
  return Array.from(text).length;
}

/**
 * Builds a bounded contextual reranker input combining entity header fields,
 * a deduplicated deep-body KWIC excerpt, then the entry's leading profile/opening text
 * so cross-encoders see both opening traits/definitions and mid/late-body lexical matches.
 */
export function formatLorebookRerankDocument(args: {
  readonly title: string;
  readonly aliases?: readonly string[];
  readonly summary?: string;
  readonly kwicSnippet?: string;
  readonly fallbackContent?: string;
}): string {
  const title = args.title.trim();
  const aliases = (args.aliases ?? [])
    .map((a) => a.trim())
    .filter((a) => a.length > 0)
    .slice(0, 6);
  const summary = (args.summary ?? "").replace(/\s+/gu, " ").trim();
  const kwic = (args.kwicSnippet ?? "").replace(/\s+/gu, " ").trim();
  const collapsedFallback = (args.fallbackContent ?? "")
    .replace(/\s+/gu, " ")
    .trim();

  const fallbackMatchesSummary =
    collapsedFallback.length > 0 && collapsedFallback === summary;
  const summaryPrefixCore = summary.endsWith("…")
    ? summary.slice(0, -1).trim()
    : summary;
  const fallbackExtendsSummary =
    collapsedFallback.length > summaryPrefixCore.length &&
    codePointLength(summaryPrefixCore) >= MIN_PREFIX_SUMMARY_DEDUP_CHARS &&
    collapsedFallback.startsWith(summaryPrefixCore);

  const headerParts: string[] = [title];
  if (aliases.length > 0) {
    headerParts.push(`（${aliases.join(" / ")}）`);
  }
  if (summary.length > 0 && !fallbackExtendsSummary) {
    headerParts.push(` — ${summary}`);
  }
  const header = headerParts.join("");
  const effectiveLead = fallbackMatchesSummary ? "" : collapsedFallback;

  const headerLen = codePointLength(header);
  const remaining = RERANK_DOC_MAX_CHARS - headerLen;
  if (remaining <= 1) {
    return truncateCodePoints(header, RERANK_DOC_MAX_CHARS);
  }

  const boundedKwic =
    kwic.length > 0
      ? truncateCodePoints(kwic, Math.min(RERANK_KWIC_MAX_CHARS, remaining - 1))
      : "";

  if (effectiveLead.length === 0) {
    return boundedKwic.length > 0
      ? truncateCodePoints(`${header}\n${boundedKwic}`, RERANK_DOC_MAX_CHARS)
      : header;
  }

  const fullLead = truncateCodePoints(effectiveLead, remaining - 1);
  if (boundedKwic.length === 0) {
    return `${header}\n${fullLead}`;
  }

  const kwicCore = boundedKwic
    .replace(/^(?:…|\.\.\.)+/u, "")
    .replace(/(?:…|\.\.\.)+$/u, "")
    .trim();
  if (kwicCore.length > 0 && fullLead.includes(kwicCore)) {
    return `${header}\n${fullLead}`;
  }

  const leadBudget = remaining - 2 - codePointLength(boundedKwic);
  if (leadBudget >= MIN_DUAL_SEGMENT_LEAD_CHARS) {
    const leadSlice = truncateCodePoints(effectiveLead, leadBudget);
    return `${header}\n${boundedKwic}\n${leadSlice}`;
  }

  return truncateCodePoints(`${header}\n${boundedKwic}`, RERANK_DOC_MAX_CHARS);
}

/**
 * Optionally reranks first-stage retrieval candidates through an OpenAI/SiliconFlow-compatible
 * `POST /rerank` endpoint (or deterministic `faux` overlap scorer).
 * Zero retries on the interactive hot path; fails open to the input ranking on any error,
 * SSRF rejection, timeout, abort, or invalid/out-of-range index payload.
 */
export async function rerankCandidates(args: {
  readonly query: string;
  readonly candidates: readonly RerankCandidateInput[];
  readonly topN: number;
  readonly slot: ResolvedSlotProvider | null;
  readonly timeoutMs?: number;
  readonly minRelevanceScore?: number;
  readonly relativeMinRatio?: number;
  /** Allow verifying a lone candidate (e.g. a vector-only hit susceptible to hubness false positives). */
  readonly verifySingleCandidate?: boolean;
  readonly signal?: AbortSignal;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}): Promise<RerankResult> {
  const cleanQuery = args.query.trim();
  const topN = Math.max(1, Math.floor(args.topN));
  const minCandidates =
    args.verifySingleCandidate === true &&
    args.slot?.provider.kind === "openai-compatible"
      ? 1
      : 2;
  if (args.candidates.length < minCandidates || cleanQuery.length === 0) {
    return buildPassthrough(args.candidates, topN, "too_few_candidates");
  }
  if (!args.slot) {
    return buildPassthrough(args.candidates, topN, "unbound");
  }
  const model = args.slot.modelId.trim() || args.slot.provider.defaultModel.trim();
  if (model.length === 0) {
    return buildPassthrough(args.candidates, topN, "unbound");
  }
  const sliced = args.candidates.slice(0, RERANK_MAX_DOCUMENTS);
  const effectiveTopN = Math.max(1, Math.min(sliced.length, topN));

  if (args.slot.provider.kind === "faux") {
    return rerankWithFauxOverlap(cleanQuery, sliced, effectiveTopN);
  }
  if (args.slot.provider.kind !== "openai-compatible") {
    return buildPassthrough(sliced, effectiveTopN, "unsupported_kind");
  }
  if (args.signal?.aborted) {
    return buildPassthrough(sliced, effectiveTopN, "aborted");
  }

  const cleanBase = args.slot.provider.baseUrl.trim().replace(/\/+$/u, "");
  if (cleanBase.length === 0) {
    return buildPassthrough(sliced, effectiveTopN, "upstream_error");
  }
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  const apiKey = args.slot.provider.apiKey.trim();
  if (apiKey.length > 0) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }

  const documents = sliced.map((candidate) =>
    truncateCodePoints(candidate.text, RERANK_DOC_MAX_CHARS),
  );
  const timeoutMs =
    args.timeoutMs !== undefined &&
    Number.isFinite(args.timeoutMs) &&
    args.timeoutMs > 0
      ? Math.max(1, Math.floor(args.timeoutMs))
      : DEFAULT_RERANK_TIMEOUT_MS;

  let timedOut = false;
  const json = await fetchJsonWithAbortTimeout(`${cleanBase}/rerank`, {
    headers,
    body: JSON.stringify({
      model,
      query: cleanQuery,
      documents,
      // Rank fusion must see all scored candidates, even for a one-result request.
      top_n: sliced.length,
      return_documents: false,
    }),
    timeoutMs,
    signal: args.signal,
    fetchImpl: args.fetchImpl,
    lookupFn: args.lookupFn,
    useOutboundProxy: args.slot.provider.useOutboundProxy,
    onTimeout: () => {
      timedOut = true;
    },
  });

  if (args.signal?.aborted) {
    return buildPassthrough(sliced, effectiveTopN, "aborted");
  }
  if (timedOut) {
    return buildPassthrough(sliced, effectiveTopN, "timeout");
  }
  if (json === null) {
    return buildPassthrough(sliced, effectiveTopN, "upstream_error");
  }

  const parsed = v.safeParse(RerankResponseSchema, json);
  if (!parsed.success || parsed.output.results.length === 0) {
    return buildPassthrough(sliced, effectiveTopN, "invalid_response");
  }

  const bestByIndex = new Map<number, number>();
  for (const row of parsed.output.results) {
    if (row.index < 0 || row.index >= sliced.length) {
      return buildPassthrough(sliced, effectiveTopN, "invalid_response");
    }
    const prev = bestByIndex.get(row.index);
    if (prev === undefined || row.relevance_score > prev) {
      bestByIndex.set(row.index, row.relevance_score);
    }
  }
  const scored = Array.from(bestByIndex, ([index, score]) => ({
    id: sliced[index]!.id,
    index,
    score,
  }));
  const isUnitInterval = scored.every(
    (item) => item.score >= 0 && item.score <= 1,
  );
  if (isUnitInterval) {
    const minScore =
      args.minRelevanceScore !== undefined &&
      Number.isFinite(args.minRelevanceScore)
        ? Math.max(0, args.minRelevanceScore)
        : DEFAULT_RERANK_MIN_SCORE;
    const relativeRatio =
      args.relativeMinRatio !== undefined &&
      Number.isFinite(args.relativeMinRatio)
        ? Math.max(0, args.relativeMinRatio)
        : DEFAULT_RERANK_RELATIVE_MIN_RATIO;
    const topScore = Math.max(...bestByIndex.values());
    const cutoff = Math.max(minScore, topScore * relativeRatio);
    const kept = scored.filter((item) => item.score >= cutoff);
    // Apply the reciprocal-rank bonus only to survivors. It cannot revive a
    // rejected item or change abstention, confidence, or the reported score.
    const priority = (item: RerankOrderedItem) =>
      item.score * (1 + 1 / (item.index + 1));
    kept.sort(
      (a, b) => priority(b) - priority(a) || b.score - a.score || a.index - b.index,
    );
    const filteredOutCount = scored.length - kept.length;
    const abstained = kept.length === 0;
    const lowConfidence =
      kept.length > 0 && topScore < DEFAULT_RERANK_LOW_CONFIDENCE_CEILING;
    return {
      applied: true,
      items: kept.slice(0, effectiveTopN),
      degradedReason: null,
      abstained,
      lowConfidence,
      filteredOutCount,
    };
  }

  const ordered = scored.sort((a, b) => b.score - a.score || a.index - b.index);
  if (ordered.length < effectiveTopN) {
    for (let i = 0; i < sliced.length && ordered.length < effectiveTopN; i += 1) {
      if (!bestByIndex.has(i)) {
        ordered.push({ id: sliced[i]!.id, index: i, score: Number.NEGATIVE_INFINITY });
      }
    }
  }

  return {
    applied: true,
    items: ordered.slice(0, effectiveTopN),
    degradedReason: null,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}
