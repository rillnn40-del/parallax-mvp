import { createHash } from "node:crypto";
import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import { cosineSimilarity } from "../memory/embeddings.ts";
import type { EnrichedLoreIndexFile } from "./enriched-index.ts";
import { truncateCodePoints } from "./search.ts";

export type LoreFusionStrategy = "rrf" | "rsf" | "dbsf";
export type MustIncludeStatus = "none" | "matched" | "relaxed";

export const DEFAULT_LORE_FUSION_STRATEGY: LoreFusionStrategy = "rsf";
export const DEFAULT_INCLUDE_CJK_SUBGRAMS = true;
export const DEFAULT_CANDIDATE_POOL_PER_CHANNEL = 40;
export const DEFAULT_RRF_K = 60;
export const DEFAULT_CONVEX_VECTOR_ALPHA = 0.2;
export const DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE = 0.38;
export const DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE = 1.5;
export const DEFAULT_PASSIVE_VECTOR_ONLY_MIN_Z_SCORE = 2.0;
export const DEFAULT_KWIC_WINDOW_CHARS = 140;
export const MAX_MUST_INCLUDE_TERMS = 4;
export const MAX_MUST_INCLUDE_TERM_CHARS = 40;

const BM25F_K1 = 1.2;
const FIELD_WEIGHT_TITLE = 3.2;
const FIELD_WEIGHT_ALIASES = 2.6;
const FIELD_WEIGHT_SUMMARY = 1.8;
const FIELD_WEIGHT_CONTENT = 1.0;

const FIELD_B_TITLE = 0.45;
const FIELD_B_ALIASES = 0.65;
const FIELD_B_SUMMARY = 0.55;
/**
 * Moderate body length normalization (`0.50`, below classic web-page `0.75`) so rich
 * multi-section character sheets (5k-12k chars of biography) are not pushed out of the
 * Top-40 rerank pool by 500-char minor NPC stubs when matching opening appearance traits.
 */
const FIELD_B_CONTENT = 0.5;

const MULTI_CHAR_WORD_WEIGHT = 1.0;
const COVERED_CJK_WORD_WEIGHT = 0.6;
const COVERED_CJK_BIGRAM_BUDGET = 0.4;
const CROSS_WORD_CJK_BIGRAM_WEIGHT = 0.35;
const NON_CJK_PHRASE_WEIGHT = 0.35;
const EXACT_SINGLE_CJK_WEIGHT = 1.0;
const INNER_SINGLE_CJK_WEIGHT = 0.4;
const CJK_BIGRAM_WEIGHT = 0.85;
const MIN_CORPUS_FOR_STATS = 15;
const MAD_TO_SIGMA = 1.4826;
/**
 * Capped extreme-value Z ceiling tuned for correlated real-world RP/novel corpora
 * (effective independent DoF << N): blocks flat high-baseline noise while preserving
 * genuine vector-rank-#1 hits (zMad ~ 2.6-2.8) on homogeneous 100+ entry books.
 */
const MAX_ADAPTIVE_ACTIVE_Z_SCORE = 2.5;
const MAX_ADAPTIVE_PASSIVE_Z_SCORE = 2.85;
const PASSIVE_Z_EXTRA_MARGIN = 0.35;
const MIN_LEXICAL_INFO_MASS = 0.1;
const MUST_INCLUDE_KWIC_BOOST = 2.0;
const KWIC_BOUNDARY_SLACK = 12;
const MAX_KWIC_OUTPUT_CHARS = 158;
const MAX_KWIC_MATCHES_PER_TERM = 48;
const KWIC_SINGLE_REPEAT_BONUS = 0.05;
const MAX_CACHED_SNAPSHOTS = 8;
const SCORE_EPSILON = 1e-9;

const CJK_CHAR_RE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
const CJK_RUN_RE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2,}/gu;
const PHRASE_GAP_RE = /^[ \t-]+$/u;
const SENTENCE_BOUNDARY_RE = /[。！？；.!?;:\n]/u;

const zhWordSegmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });
const vectorArrayCache = new WeakMap<readonly number[], Float32Array>();
const entryContentDigestCache = new WeakMap<
  LorebookEntryDto,
  { readonly rawContent: string; readonly trimmedLen: number; readonly digest: string }
>();
const snapshotCache = new Map<string, CompiledCorpusSnapshot>();

export interface Bm25fQueryToken {
  readonly key: string;
  readonly weight: number;
  /** False for single CJK chars carved out of a multi-char clause (tie-break/refinement only). */
  readonly canTriggerStandalone: boolean;
  /**
   * False for alternate morphological seams (an orphan single CJK char adjoining a multi-char
   * dictionary word, e.g. `龙|尾巴 -> b:龙尾`), which credit `matchedCoreMass` without
   * double-counting the adjoining dictionary word in `totalCoreMass`.
   */
  readonly countsInCoverageDenom?: boolean;
}

export interface RetrieveLorebooksBm25fOptions {
  readonly books: readonly LorebookDto[];
  readonly enrichedIndex?: EnrichedLoreIndexFile;
  /** Optional zero-copy embedding map keyed by canonical `entry.id`. */
  readonly vectorMap?: ReadonlyMap<string, Float32Array>;
  /** Model ID corresponding to entries inside `vectorMap`. */
  readonly vectorMapModel?: string;
  readonly queryText: string;
  readonly queryEmbedding: {
    readonly model: string;
    readonly vector: Float32Array;
  } | null;
  readonly mustInclude?: readonly string[];
  readonly excludeIds?: ReadonlySet<string>;
  readonly mutedIds?: ReadonlySet<string>;
  readonly limit?: number;
  readonly candidatePoolSize?: number;
  readonly strategy?: LoreFusionStrategy;
  readonly convexVectorAlpha?: number;
  readonly rrfK?: number;
  readonly includeCjkSubgrams?: boolean;
  /** Minimum cosine applied when `bm25Score === 0` (or unconditionally when `lexicalMode === "rerank_only"`). */
  readonly minVectorOnlyCosine?: number;
  /**
   * Relative cosine tail gate (`cos >= max(minVectorOnlyCosine, mu + k * sigma)`) active
   * on hybrid corpora with `>= 15` scored vectors. Pass `null` to disable relative gating.
   */
  readonly minVectorOnlyZScore?: number | null;
  readonly lexicalMode?: "hybrid" | "rerank_only";
}

export interface Bm25fLoreSearchHit {
  readonly lorebookId: string;
  readonly book: LorebookDto;
  readonly entry: LorebookEntryDto;
  readonly score: number;
  readonly bm25Score: number;
  /** True when the entry passed the lexical information-mass gate on its own (not vector-only). */
  readonly lexicalStrong: boolean;
  readonly matchedWord: boolean;
  readonly matchedSubgram: boolean;
  readonly cosine: number | null;
  readonly kwicSnippet: string;
  readonly matchedMustInclude: boolean;
}

export interface RetrieveLorebooksBm25fResult {
  readonly hits: readonly Bm25fLoreSearchHit[];
  readonly mustIncludeTerms: readonly string[];
  readonly mustIncludeStatus: MustIncludeStatus;
  readonly bm25HitCount: number;
  readonly vectorHitCount: number;
  readonly topCosine: number | null;
  readonly queryTermIdfs: ReadonlyMap<string, number>;
}

interface IndexedDocMeta {
  readonly lorebookId: string;
  readonly book: LorebookDto;
  readonly entry: LorebookEntryDto;
  readonly lenTitle: number;
  readonly lenAliases: number;
  readonly lenSummary: number;
  readonly lenContent: number;
  readonly normTitle: string;
  readonly normAliases: string;
  readonly normSummary: string;
  readonly normContent: string;
}

interface CompiledCorpusSnapshot {
  readonly docCount: number;
  readonly docs: readonly IndexedDocMeta[];
  readonly docIndexById: ReadonlyMap<string, number>;
  readonly avgTitle: number;
  readonly avgAliases: number;
  readonly avgSummary: number;
  readonly avgContent: number;
  readonly df: ReadonlyMap<string, number>;
  /** Interleaved `[docIdx0, tf0, docIdx1, tf1, ...]` arrays per field to minimize allocation churn. */
  readonly postTitle: ReadonlyMap<string, number[]>;
  readonly postAliases: ReadonlyMap<string, number[]>;
  readonly postSummary: ReadonlyMap<string, number[]>;
  readonly postContent: ReadonlyMap<string, number[]>;
}

function normalizeText(text: string): string {
  return text.normalize("NFKC").toLowerCase();
}

function compareCodePoints(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function smoothedIdf(docCount: number, docFreq: number): number {
  // Clamp unseen query terms to df = 1 so OOV tokens weigh the same as a unique
  // 1-in-N entity rather than taking an artificial 3x jump on small corpora.
  const effectiveDf = Math.max(1, docFreq);
  return Math.log((docCount - effectiveDf + 0.5) / (effectiveDf + 0.5) + 1);
}

/**
 * Computes effective term IDF, smoothly bounding CJK `b:` bigrams by twice the geometric
 * mean of their two standalone single-char endpoint IDFs (`2 * sqrt(IDF(w:c0) * IDF(w:c1))`),
 * the exact AM-GM lower bound on independent 2-char joint self-information (`IDF(c0) + IDF(c1)`).
 * This crushes glue-particle adjacencies (e.g. "的剑", "的了") where one endpoint IDF -> 0
 * while preserving real content compounds (e.g. "龙尾", "黛玉") above their single-char IDFs.
 */
function computeEffectiveIdf(
  key: string,
  df: ReadonlyMap<string, number>,
  docCount: number,
): number {
  const raw = smoothedIdf(docCount, df.get(key) ?? 0);
  if (!key.startsWith("b:")) {
    return raw;
  }
  const chars = Array.from(key.slice(2));
  if (chars.length !== 2) {
    return raw;
  }
  const leftIdf = smoothedIdf(docCount, df.get(`w:${chars[0]!}`) ?? 0);
  const rightIdf = smoothedIdf(docCount, df.get(`w:${chars[1]!}`) ?? 0);
  return Math.min(raw, 2 * Math.sqrt(leftIdf * rightIdf));
}

function addDocumentFieldTokens(
  rawText: string,
  includeCjkSubgrams: boolean,
  tfOut: Map<string, number>,
): number {
  const norm = normalizeText(rawText).trim();
  if (norm.length === 0) {
    return 0;
  }
  let length = 0;
  let prevNonCjk: string | null = null;
  let prevNonCjkEnd = -1;
  for (const part of zhWordSegmenter.segment(norm)) {
    if (!part.isWordLike) {
      continue;
    }
    const seg = part.segment;
    const isCjk = CJK_CHAR_RE.test(seg);
    if (!isCjk && seg.length < 2) {
      prevNonCjk = null;
      prevNonCjkEnd = -1;
      continue;
    }
    const key = `w:${seg}`;
    tfOut.set(key, (tfOut.get(key) ?? 0) + 1);
    length += 1;
    if (!isCjk) {
      if (
        prevNonCjk !== null &&
        PHRASE_GAP_RE.test(norm.slice(prevNonCjkEnd, part.index))
      ) {
        const phraseKey = `p:${prevNonCjk} ${seg}`;
        tfOut.set(phraseKey, (tfOut.get(phraseKey) ?? 0) + 1);
      }
      prevNonCjk = seg;
      prevNonCjkEnd = part.index + seg.length;
    } else {
      prevNonCjk = null;
      prevNonCjkEnd = -1;
    }
  }
  if (includeCjkSubgrams) {
    CJK_RUN_RE.lastIndex = 0;
    let match = CJK_RUN_RE.exec(norm);
    while (match !== null) {
      const chars = Array.from(match[0]);
      for (let i = 0; i < chars.length - 1; i += 1) {
        const key = `b:${chars[i]!}${chars[i + 1]!}`;
        tfOut.set(key, (tfOut.get(key) ?? 0) + 1);
      }
      match = CJK_RUN_RE.exec(norm);
    }
  }
  return length;
}

function tokenizeQueryInternal(
  queryText: string,
  includeCjkSubgrams = DEFAULT_INCLUDE_CJK_SUBGRAMS,
): {
  readonly tokens: Bm25fQueryToken[];
  readonly unitCount: number;
} {
  const norm = normalizeText(queryText).trim();
  if (norm.length === 0) {
    return { tokens: [], unitCount: 0 };
  }
  const weights = new Map<
    string,
    { weight: number; strong: boolean; inDenom: boolean }
  >();
  const setMaxWeight = (
    key: string,
    weight: number,
    strong: boolean,
    inDenom = strong,
  ): void => {
    const prev = weights.get(key);
    if (prev === undefined) {
      weights.set(key, { weight, strong, inDenom });
      return;
    }
    weights.set(key, {
      weight: Math.max(prev.weight, weight),
      strong: prev.strong || strong,
      inDenom: prev.inDenom || inDenom,
    });
  };

  let unitCount = 0;
  for (const clause of norm.split(/\s+/u)) {
    if (clause.length === 0) {
      continue;
    }
    const clauseChars = Array.from(clause);
    const isStandaloneSingleCjk =
      clauseChars.length === 1 && CJK_CHAR_RE.test(clause);
    if (isStandaloneSingleCjk) {
      setMaxWeight(`w:${clause}`, EXACT_SINGLE_CJK_WEIGHT, true);
      unitCount += 1;
      continue;
    }
    const multiCharCjkSpans: Array<{
      readonly start: number;
      readonly end: number;
      readonly segLen: number;
    }> = [];
    for (const part of zhWordSegmenter.segment(clause)) {
      if (!part.isWordLike) {
        continue;
      }
      const seg = part.segment;
      const isCjk = CJK_CHAR_RE.test(seg);
      if (!isCjk && seg.length < 2) {
        continue;
      }
      const segLen = isCjk ? Array.from(seg).length : seg.length;
      const isInnerSingle = isCjk && segLen === 1;
      let wordWeight = isInnerSingle ? INNER_SINGLE_CJK_WEIGHT : MULTI_CHAR_WORD_WEIGHT;
      if (isCjk && segLen >= 2) {
        multiCharCjkSpans.push({
          start: part.index,
          end: part.index + seg.length,
          segLen,
        });
        if (includeCjkSubgrams) {
          wordWeight = COVERED_CJK_WORD_WEIGHT;
        }
        unitCount += 1;
      } else if (!isCjk) {
        unitCount += 1;
      }
      setMaxWeight(`w:${seg}`, wordWeight, !isInnerSingle);
    }
    if (includeCjkSubgrams) {
      CJK_RUN_RE.lastIndex = 0;
      let match = CJK_RUN_RE.exec(clause);
      while (match !== null) {
        const chars = Array.from(match[0]);
        let offset = match.index;
        const charStarts: number[] = [];
        for (const ch of chars) {
          charStarts.push(offset);
          offset += ch.length;
        }
        const findSpan = (pos: number) =>
          multiCharCjkSpans.find((span) => pos >= span.start && pos < span.end);
        let oovBigramsInRun = 0;
        for (let i = 0; i < chars.length - 1; i += 1) {
          const leftSpan = findSpan(charStarts[i]!);
          const rightSpan = findSpan(charStarts[i + 1]!);
          if (leftSpan && leftSpan === rightSpan) {
            setMaxWeight(
              `b:${chars[i]!}${chars[i + 1]!}`,
              COVERED_CJK_BIGRAM_BUDGET / (leftSpan.segLen - 1),
              true,
            );
          } else if (leftSpan && rightSpan) {
            // True seam between two known multi-char dictionary words (e.g. 魔法|学院 -> 法学):
            // both sides already emit strong word tokens, so the seam bigram is refinement only.
            setMaxWeight(
              `b:${chars[i]!}${chars[i + 1]!}`,
              CROSS_WORD_CJK_BIGRAM_WEIGHT,
              false,
            );
          } else if (leftSpan || rightSpan) {
            // Orphaned single CJK char adjoining a multi-char word (e.g. 龙|尾巴 -> 龙尾):
            // credit `matchedCoreMass` as an alternate morphological split without inflating
            // `totalCoreMass` or `unitCount` (the adjoining dictionary word is already counted).
            setMaxWeight(
              `b:${chars[i]!}${chars[i + 1]!}`,
              CJK_BIGRAM_WEIGHT,
              true,
              false,
            );
          } else {
            setMaxWeight(`b:${chars[i]!}${chars[i + 1]!}`, CJK_BIGRAM_WEIGHT, true);
            oovBigramsInRun += 1;
          }
        }
        if (oovBigramsInRun > 0) {
          unitCount += Math.max(1, Math.ceil(oovBigramsInRun / 2));
        }
        match = CJK_RUN_RE.exec(clause);
      }
    }
  }

  // Emit adjacent non-CJK word pairs (`p:<w1> <w2>`) across horizontal whitespace/hyphens
  // without crossing punctuation or line breaks, mirroring cross-word CJK bigram refinement.
  let prevNonCjk: string | null = null;
  let prevNonCjkEnd = -1;
  for (const part of zhWordSegmenter.segment(norm)) {
    if (!part.isWordLike) {
      continue;
    }
    const seg = part.segment;
    const isCjk = CJK_CHAR_RE.test(seg);
    if (!isCjk && seg.length >= 2) {
      if (
        prevNonCjk !== null &&
        PHRASE_GAP_RE.test(norm.slice(prevNonCjkEnd, part.index))
      ) {
        setMaxWeight(`p:${prevNonCjk} ${seg}`, NON_CJK_PHRASE_WEIGHT, false);
      }
      prevNonCjk = seg;
      prevNonCjkEnd = part.index + seg.length;
    } else {
      prevNonCjk = null;
      prevNonCjkEnd = -1;
    }
  }

  return {
    tokens: Array.from(weights.entries(), ([key, info]) => ({
      key,
      weight: info.weight,
      canTriggerStandalone: info.strong,
      ...(info.strong && !info.inDenom ? { countsInCoverageDenom: false } : {}),
    })),
    unitCount,
  };
}

/**
 * Tokenizes a retrieval query using Node's built-in ICU `Intl.Segmenter("zh-CN")`,
 * preserving standalone single-character CJK names and optional contiguous CJK bigrams.
 */
export function tokenizeQueryForBm25f(
  queryText: string,
  includeCjkSubgrams = DEFAULT_INCLUDE_CJK_SUBGRAMS,
): Bm25fQueryToken[] {
  return tokenizeQueryInternal(queryText, includeCjkSubgrams).tokens;
}

export function normalizeMustIncludeTerms(
  rawTerms: readonly string[] | undefined,
): string[] {
  if (!rawTerms || rawTerms.length === 0) {
    return [];
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (const raw of rawTerms) {
    const trimmed = raw.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const chars = Array.from(trimmed);
    const bounded =
      chars.length <= MAX_MUST_INCLUDE_TERM_CHARS
        ? trimmed
        : chars.slice(0, MAX_MUST_INCLUDE_TERM_CHARS).join("").trim();
    const norm = normalizeText(bounded);
    if (norm.length === 0 || seen.has(norm)) {
      continue;
    }
    seen.add(norm);
    result.push(bounded);
    if (result.length >= MAX_MUST_INCLUDE_TERMS) {
      break;
    }
  }
  return result;
}

function buildDeduplicatedAliasText(
  title: string,
  entry: LorebookEntryDto,
  enrichedAliases: readonly string[] | undefined,
): string {
  const normTitle = normalizeText(title).trim();
  const seen = new Set<string>(normTitle.length > 0 ? [normTitle] : []);
  const values: string[] = [];
  const push = (raw: string): void => {
    const trimmed = raw.trim();
    if (trimmed.length === 0 || trimmed.startsWith("/")) {
      return;
    }
    const norm = normalizeText(trimmed);
    if (seen.has(norm)) {
      return;
    }
    seen.add(norm);
    values.push(trimmed);
  };
  for (const alias of enrichedAliases ?? []) {
    push(alias);
  }
  for (const key of entry.keys) {
    push(key);
  }
  for (const key of entry.secondaryKeys) {
    push(key);
  }
  // Separate distinct aliases/keys with newlines so cross-alias non-CJK phrase pairs never form.
  return values.join("\n");
}

function getEntryContentDigest(entry: LorebookEntryDto): {
  readonly trimmedLen: number;
  readonly digest: string;
} {
  const cached = entryContentDigestCache.get(entry);
  if (cached !== undefined && cached.rawContent === entry.content) {
    return cached;
  }
  const trimmed = entry.content.trim();
  const digest =
    trimmed.length > 0
      ? createHash("sha256").update(trimmed, "utf16le").digest("hex")
      : "";
  const record = {
    rawContent: entry.content,
    trimmedLen: trimmed.length,
    digest,
  };
  entryContentDigestCache.set(entry, record);
  return record;
}

function computeSnapshotKey(
  books: readonly LorebookDto[],
  enrichedIndex: EnrichedLoreIndexFile | undefined,
  includeCjkSubgrams: boolean,
): string {
  const hash = createHash("sha256");
  hash.update(includeCjkSubgrams ? "v3:sub:1\0" : "v3:sub:0\0");
  const sortedBooks = books
    .filter((b) => b.enabled)
    .toSorted((a, b) => compareCodePoints(a.id, b.id));
  for (const book of sortedBooks) {
    hash.update(
      `B\0${book.id}\0${String(book.version)}\0${String(book.updatedAtMs)}\0`,
    );
    for (const entry of book.entries) {
      if (!entry.enabled) {
        continue;
      }
      const { trimmedLen, digest } = getEntryContentDigest(entry);
      if (trimmedLen === 0) {
        continue;
      }
      const rec = enrichedIndex?.entries[entry.id];
      hash.update(
        `E\0${entry.id}\0${String(entry.updatedAtMs)}\0${entry.name}\0${String(entry.keys.length)}\0`,
      );
      for (const k of entry.keys) {
        hash.update(`${k}\0`);
      }
      hash.update(`${String(entry.secondaryKeys.length)}\0`);
      for (const k of entry.secondaryKeys) {
        hash.update(`${k}\0`);
      }
      hash.update(`${String(trimmedLen)}\0${digest}\0`);
      if (rec) {
        hash.update(
          `R\0${rec.contentHash}\0${String(rec.updatedAtMs)}\0${rec.title}\0${String(rec.aliases.length)}\0`,
        );
        for (const alias of rec.aliases) {
          hash.update(`${alias}\0`);
        }
        hash.update(`${rec.summary}\0`);
      }
      hash.update("\x1e");
    }
  }
  return hash.digest("hex");
}

function appendFieldPostings(
  docIdx: number,
  tfMap: ReadonlyMap<string, number>,
  postings: Map<string, number[]>,
  seenDocTerms: Set<string>,
): void {
  for (const [term, tf] of tfMap) {
    seenDocTerms.add(term);
    const list = postings.get(term);
    if (list) {
      list.push(docIdx, tf);
    } else {
      postings.set(term, [docIdx, tf]);
    }
  }
}

function getOrBuildSnapshot(
  books: readonly LorebookDto[],
  enrichedIndex: EnrichedLoreIndexFile | undefined,
  includeCjkSubgrams: boolean,
): CompiledCorpusSnapshot {
  const key = computeSnapshotKey(books, enrichedIndex, includeCjkSubgrams);
  const cached = snapshotCache.get(key);
  if (cached) {
    snapshotCache.delete(key);
    snapshotCache.set(key, cached);
    return cached;
  }

  const docs: IndexedDocMeta[] = [];
  const docIndexById = new Map<string, number>();
  const df = new Map<string, number>();
  const postTitle = new Map<string, number[]>();
  const postAliases = new Map<string, number[]>();
  const postSummary = new Map<string, number[]>();
  const postContent = new Map<string, number[]>();

  let sumTitle = 0;
  let sumAliases = 0;
  let sumSummary = 0;
  let sumContent = 0;

  const tfTitle = new Map<string, number>();
  const tfAliases = new Map<string, number>();
  const tfSummary = new Map<string, number>();
  const tfContent = new Map<string, number>();
  const seenDocTerms = new Set<string>();

  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      const content = entry.content.trim();
      if (!entry.enabled || content.length === 0) {
        continue;
      }
      const docIdx = docs.length;
      const rec = enrichedIndex?.entries[entry.id];
      const title =
        rec?.title.trim() || entry.name.trim() || entry.keys[0]?.trim() || entry.id;
      const aliases = buildDeduplicatedAliasText(title, entry, rec?.aliases);
      const summary = rec?.summary.trim() ?? "";

      tfTitle.clear();
      tfAliases.clear();
      tfSummary.clear();
      tfContent.clear();
      seenDocTerms.clear();

      const lenTitle = addDocumentFieldTokens(title, includeCjkSubgrams, tfTitle);
      const lenAliases = addDocumentFieldTokens(aliases, includeCjkSubgrams, tfAliases);
      const lenSummary = addDocumentFieldTokens(summary, includeCjkSubgrams, tfSummary);
      const lenContent = addDocumentFieldTokens(content, includeCjkSubgrams, tfContent);

      appendFieldPostings(docIdx, tfTitle, postTitle, seenDocTerms);
      appendFieldPostings(docIdx, tfAliases, postAliases, seenDocTerms);
      appendFieldPostings(docIdx, tfSummary, postSummary, seenDocTerms);
      appendFieldPostings(docIdx, tfContent, postContent, seenDocTerms);

      for (const term of seenDocTerms) {
        df.set(term, (df.get(term) ?? 0) + 1);
      }

      sumTitle += lenTitle;
      sumAliases += lenAliases;
      sumSummary += lenSummary;
      sumContent += lenContent;

      docs.push({
        lorebookId: book.id,
        book,
        entry,
        lenTitle,
        lenAliases,
        lenSummary,
        lenContent,
        normTitle: normalizeText(title),
        normAliases: normalizeText(aliases),
        normSummary: normalizeText(summary),
        normContent: normalizeText(content),
      });
      docIndexById.set(entry.id, docIdx);
    }
  }

  const docCount = docs.length;
  const snapshot: CompiledCorpusSnapshot = {
    docCount,
    docs,
    docIndexById,
    avgTitle: docCount > 0 ? sumTitle / docCount : 0,
    avgAliases: docCount > 0 ? sumAliases / docCount : 0,
    avgSummary: docCount > 0 ? sumSummary / docCount : 0,
    avgContent: docCount > 0 ? sumContent / docCount : 0,
    df,
    postTitle,
    postAliases,
    postSummary,
    postContent,
  };

  if (snapshotCache.size >= MAX_CACHED_SNAPSHOTS) {
    const oldestKey = snapshotCache.keys().next().value;
    if (oldestKey !== undefined) {
      snapshotCache.delete(oldestKey);
    }
  }
  snapshotCache.set(key, snapshot);
  return snapshot;
}

function accumulateWeightedFieldTf(
  postings: readonly number[] | undefined,
  weight: number,
  b: number,
  avgLen: number,
  getDocLen: (docIdx: number) => number,
  isEligible: (docIdx: number) => boolean,
  out: Map<number, number>,
): void {
  if (!postings || avgLen <= 0) {
    return;
  }
  for (let i = 0; i < postings.length; i += 2) {
    const docIdx = postings[i]!;
    if (!isEligible(docIdx)) {
      continue;
    }
    const tf = postings[i + 1]!;
    const normDenom = 1 - b + b * (getDocLen(docIdx) / avgLen);
    const contrib = weight * (tf / (normDenom > SCORE_EPSILON ? normDenom : 1));
    out.set(docIdx, (out.get(docIdx) ?? 0) + contrib);
  }
}

function computeBm25fScores(
  snapshot: CompiledCorpusSnapshot,
  queryTokens: readonly Bm25fQueryToken[],
  unitCount: number,
  isEligible: (docIdx: number) => boolean,
): {
  readonly scores: Map<number, number>;
  readonly strongDocIds: Set<number>;
  readonly wordDocIds: Set<number>;
  readonly subgramDocIds: Set<number>;
  readonly termIdfs: Map<string, number>;
} {
  const scores = new Map<number, number>();
  const strongDocIds = new Set<number>();
  const wordDocIds = new Set<number>();
  const subgramDocIds = new Set<number>();
  const termIdfs = new Map<string, number>();
  if (snapshot.docCount === 0 || queryTokens.length === 0) {
    return { scores, strongDocIds, wordDocIds, subgramDocIds, termIdfs };
  }

  const pseudoTf = new Map<number, number>();
  const matchedCoreMass = new Map<number, number>();
  const n = snapshot.docCount;

  // Total query core mass for parameter-free Laplace `1/(U+1)` coverage admission.
  // On corpora with `N >= 15`, weight by effective IDF (including OOV tokens clamped at df=1);
  // on tiny corpora (`N < 15`), fall back to pure query token weight to avoid small-N IDF collapse.
  const useIdfCoverage = n >= MIN_CORPUS_FOR_STATS;
  let totalCoreMass = 0;
  for (const token of queryTokens) {
    if (token.canTriggerStandalone && token.countsInCoverageDenom !== false) {
      totalCoreMass += useIdfCoverage
        ? token.weight * computeEffectiveIdf(token.key, snapshot.df, n)
        : token.weight;
    }
  }

  for (const token of queryTokens) {
    const docFreq = snapshot.df.get(token.key) ?? 0;
    if (docFreq <= 0) {
      continue;
    }
    const idf = computeEffectiveIdf(token.key, snapshot.df, n);
    termIdfs.set(token.key, idf * token.weight);
    pseudoTf.clear();

    accumulateWeightedFieldTf(
      snapshot.postTitle.get(token.key),
      FIELD_WEIGHT_TITLE,
      FIELD_B_TITLE,
      snapshot.avgTitle,
      (idx) => snapshot.docs[idx]!.lenTitle,
      isEligible,
      pseudoTf,
    );
    accumulateWeightedFieldTf(
      snapshot.postAliases.get(token.key),
      FIELD_WEIGHT_ALIASES,
      FIELD_B_ALIASES,
      snapshot.avgAliases,
      (idx) => snapshot.docs[idx]!.lenAliases,
      isEligible,
      pseudoTf,
    );
    accumulateWeightedFieldTf(
      snapshot.postSummary.get(token.key),
      FIELD_WEIGHT_SUMMARY,
      FIELD_B_SUMMARY,
      snapshot.avgSummary,
      (idx) => snapshot.docs[idx]!.lenSummary,
      isEligible,
      pseudoTf,
    );
    accumulateWeightedFieldTf(
      snapshot.postContent.get(token.key),
      FIELD_WEIGHT_CONTENT,
      FIELD_B_CONTENT,
      snapshot.avgContent,
      (idx) => snapshot.docs[idx]!.lenContent,
      isEligible,
      pseudoTf,
    );

    const termFactor = token.weight * idf;
    const covMass = useIdfCoverage ? termFactor : token.weight;
    const isSubgram = token.key.startsWith("b:");
    for (const [docIdx, tfHat] of pseudoTf) {
      if (token.canTriggerStandalone) {
        matchedCoreMass.set(
          docIdx,
          (matchedCoreMass.get(docIdx) ?? 0) + covMass,
        );
      }
      if (isSubgram) {
        subgramDocIds.add(docIdx);
      } else {
        wordDocIds.add(docIdx);
      }
      const saturated = (tfHat * (BM25F_K1 + 1)) / (tfHat + BM25F_K1);
      scores.set(docIdx, (scores.get(docIdx) ?? 0) + termFactor * saturated);
    }
  }

  if (totalCoreMass > SCORE_EPSILON) {
    // Parameter-free Laplace 1-unit share: any document matching >= 1 average semantic
    // unit (1 / U) always satisfies > 1 / (U + 1) across short entity queries and long
    // natural-language sentences alike, while sub-unit glue grazes are rejected.
    const requiredCoverage = 1 / (Math.max(1, unitCount) + 1);
    const minInfoMass = n >= MIN_CORPUS_FOR_STATS ? MIN_LEXICAL_INFO_MASS : 0;
    for (const [docIdx, matchedMass] of matchedCoreMass) {
      if (
        matchedMass > SCORE_EPSILON &&
        matchedMass >= minInfoMass &&
        matchedMass / totalCoreMass >= requiredCoverage
      ) {
        strongDocIds.add(docIdx);
      }
    }
  }

  return { scores, strongDocIds, wordDocIds, subgramDocIds, termIdfs };
}

function computeMedianSorted(sorted: Float64Array): number {
  const len = sorted.length;
  const mid = len >> 1;
  return len % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) * 0.5;
}

interface RobustCosineStats {
  readonly center: number;
  readonly scale: number;
  readonly mean: number;
  readonly std: number;
}

/**
 * Estimates background cosine location and spread using median + 1.4826 * MAD
 * so multi-positive semantic clusters (10-30% of corpus) do not inflate `std`
 * and mask themselves. Falls back to mean/std on degenerate quantized corpora
 * where MAD collapses to 0.
 */
function computeRobustCosineStats(
  values: readonly number[],
): RobustCosineStats | null {
  const n = values.length;
  if (n === 0) {
    return null;
  }
  let meanAcc = 0;
  let m2Acc = 0;
  for (let i = 0; i < n; i += 1) {
    const v = values[i]!;
    const delta = v - meanAcc;
    meanAcc += delta / (i + 1);
    m2Acc += delta * (v - meanAcc);
  }
  const std = Math.sqrt(Math.max(0, m2Acc / n));
  const sorted = Float64Array.from(values);
  sorted.sort();
  const median = computeMedianSorted(sorted);
  const absDevs = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    absDevs[i] = Math.abs(sorted[i]! - median);
  }
  absDevs.sort();
  const madSigma = MAD_TO_SIGMA * computeMedianSorted(absDevs);
  if (madSigma > SCORE_EPSILON) {
    return { center: median, scale: madSigma, mean: meanAcc, std };
  }
  return { center: meanAcc, scale: std, mean: meanAcc, std };
}

/**
 * Extreme-value Bonferroni Z-score floor (`sqrt(2 * ln N)`) controlling family-wise
 * false positives across `N >= 15` background vectors, with a stricter margin for
 * passive automatic dialogue recall (`rerank_only`).
 */
function computeAdaptiveVectorZScore(
  scoredVectorCount: number,
  lexicalMode: "hybrid" | "rerank_only",
): number | null {
  if (scoredVectorCount < MIN_CORPUS_FOR_STATS) {
    return null;
  }
  const evZ = Math.sqrt(2 * Math.log(scoredVectorCount));
  if (lexicalMode === "rerank_only") {
    return Math.max(
      DEFAULT_PASSIVE_VECTOR_ONLY_MIN_Z_SCORE,
      Math.min(MAX_ADAPTIVE_PASSIVE_Z_SCORE, evZ + PASSIVE_Z_EXTRA_MARGIN),
    );
  }
  return Math.max(
    DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE,
    Math.min(MAX_ADAPTIVE_ACTIVE_Z_SCORE, evZ),
  );
}

function resolveDocVector(
  entryId: string,
  expectedModel: string,
  expectedDim: number,
  vectorMap: ReadonlyMap<string, Float32Array> | undefined,
  vectorMapModel: string | undefined,
  enrichedIndex: EnrichedLoreIndexFile | undefined,
): Float32Array | null {
  if (vectorMap && (vectorMapModel === undefined || vectorMapModel === expectedModel)) {
    const direct = vectorMap.get(entryId);
    if (direct && direct.length === expectedDim) {
      return direct;
    }
  }
  const emb = enrichedIndex?.entries[entryId]?.embedding;
  if (!emb || emb.model !== expectedModel || emb.dim !== expectedDim) {
    return null;
  }
  let cached = vectorArrayCache.get(emb.vector);
  if (!cached) {
    cached = Float32Array.from(emb.vector);
    vectorArrayCache.set(emb.vector, cached);
  }
  return cached;
}

function normalizeDbsf(
  ordered: ReadonlyArray<readonly [number, number]>,
): Map<number, number> {
  const out = new Map<number, number>();
  if (ordered.length === 0) {
    return out;
  }
  let sum = 0;
  for (const [, score] of ordered) {
    sum += score;
  }
  const mean = sum / ordered.length;
  let variance = 0;
  for (const [, score] of ordered) {
    const diff = score - mean;
    variance += diff * diff;
  }
  const std = Math.sqrt(variance / ordered.length);
  if (std <= SCORE_EPSILON) {
    for (const [docIdx] of ordered) {
      out.set(docIdx, 1.0);
    }
    return out;
  }
  const low = mean - 3 * std;
  const span = 6 * std;
  for (const [docIdx, score] of ordered) {
    const clamped = Math.max(low, Math.min(low + span, score));
    out.set(docIdx, (clamped - low) / span);
  }
  return out;
}

function fuseChannelCandidates(args: {
  readonly bm25Top: ReadonlyArray<readonly [number, number]>;
  readonly vecTop: ReadonlyArray<readonly [number, number]>;
  readonly bm25Scores: ReadonlyMap<number, number>;
  readonly cosines: ReadonlyMap<number, number>;
  readonly corpusCosineMean: number | null;
  readonly scoredVectorCount: number;
  readonly candidateDocIds: ReadonlySet<number>;
  readonly strategy: LoreFusionStrategy;
  readonly rrfK: number;
  readonly convexVectorAlpha: number;
}): Map<number, number> {
  const fused = new Map<number, number>();
  if (args.strategy === "rrf") {
    const bm25Rank = new Map<number, number>();
    for (let i = 0; i < args.bm25Top.length; i += 1) {
      bm25Rank.set(args.bm25Top[i]![0], i);
    }
    const vecRank = new Map<number, number>();
    for (let i = 0; i < args.vecTop.length; i += 1) {
      vecRank.set(args.vecTop[i]![0], i);
    }
    for (const docIdx of args.candidateDocIds) {
      const rLex = bm25Rank.get(docIdx);
      const rVec = vecRank.get(docIdx);
      let score = 0;
      if (rLex !== undefined) {
        score += 1 / (args.rrfK + rLex + 1);
      }
      if (rVec !== undefined) {
        score += 1 / (args.rrfK + rVec + 1);
      }
      fused.set(docIdx, score);
    }
    return fused;
  }

  if (args.strategy === "rsf") {
    // Lower-bound anchored RSF:
    // - Lexical anchored at 0 (`bm25 / maxBm25`), eliminating IIA pool-tail flips and 2-item collapse.
    // - Vector anchored at corpus mean `mu` (falling back to 0 on small corpora `N < 15`),
    //   evaluated continuously over all `candidateDocIds` to avoid a Top-40 rank cliff.
    const maxLex = args.bm25Top.length > 0 ? args.bm25Top[0]![1] : 0;
    const hasLex = maxLex > SCORE_EPSILON;
    const vecFloor =
      args.scoredVectorCount >= MIN_CORPUS_FOR_STATS &&
      args.corpusCosineMean !== null
        ? args.corpusCosineMean
        : 0;
    const maxVec =
      args.vecTop.length > 0 ? args.vecTop[0]![1] : Number.NEGATIVE_INFINITY;
    const vecSpan = maxVec - vecFloor;
    const hasVec = args.vecTop.length > 0 && vecSpan > SCORE_EPSILON;
    const alpha = hasLex && hasVec ? args.convexVectorAlpha : hasVec ? 1 : 0;

    for (const docIdx of args.candidateDocIds) {
      const rawLex = args.bm25Scores.get(docIdx) ?? 0;
      const sLex = hasLex ? Math.min(1, Math.max(0, rawLex) / maxLex) : 0;
      const rawCos = args.cosines.get(docIdx);
      const sVec =
        hasVec && rawCos !== undefined
          ? Math.min(1, Math.max(0, rawCos - vecFloor) / vecSpan)
          : 0;
      fused.set(docIdx, alpha * sVec + (1 - alpha) * sLex);
    }
    return fused;
  }

  const normLex = normalizeDbsf(args.bm25Top);
  const normVec = normalizeDbsf(args.vecTop);
  const hasLex = normLex.size > 0;
  const hasVec = normVec.size > 0;
  const alpha = hasLex && hasVec ? args.convexVectorAlpha : hasVec ? 1 : 0;

  for (const docIdx of args.candidateDocIds) {
    const sLex = normLex.get(docIdx) ?? 0;
    const sVec = normVec.get(docIdx) ?? 0;
    fused.set(docIdx, alpha * sVec + (1 - alpha) * sLex);
  }
  return fused;
}

function docMatchesAllTerms(
  doc: IndexedDocMeta,
  normMustTerms: readonly string[],
): boolean {
  for (const term of normMustTerms) {
    if (
      !doc.normTitle.includes(term) &&
      !doc.normAliases.includes(term) &&
      !doc.normSummary.includes(term) &&
      !doc.normContent.includes(term)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Extracts a compact Unicode-safe Keyword-In-Context snippet from `body` centered
 * around the span maximizing summed IDF weight of matched query and `mustInclude` terms.
 * Returns `""` when `body` contains no lexical matches.
 */
export function buildKwicSnippet(
  body: string,
  termIdfs: ReadonlyMap<string, number>,
  mustIncludeTerms: readonly string[] = [],
  windowChars = DEFAULT_KWIC_WINDOW_CHARS,
): string {
  const trimmed = body.trim();
  if (trimmed.length === 0 || windowChars <= 0) {
    return "";
  }
  const surfaceWeights = new Map<string, number>();
  for (const [prefixedKey, weight] of termIdfs) {
    if (weight <= 0) {
      continue;
    }
    const surface = prefixedKey.slice(2);
    if (surface.length === 0) {
      continue;
    }
    const prev = surfaceWeights.get(surface);
    if (prev === undefined || weight > prev) {
      surfaceWeights.set(surface, weight);
    }
  }
  for (const raw of mustIncludeTerms) {
    const surface = normalizeText(raw).trim();
    if (surface.length === 0) {
      continue;
    }
    surfaceWeights.set(
      surface,
      (surfaceWeights.get(surface) ?? 1) + MUST_INCLUDE_KWIC_BOOST,
    );
  }
  if (surfaceWeights.size === 0) {
    return "";
  }

  const normFull = normalizeText(trimmed);
  const origChars = Array.from(trimmed);
  const normFullChars = Array.from(normFull);
  // Use single-pass normalized string when code-point length is invariant; otherwise map 1:1 per code point.
  const alignedNorm =
    normFullChars.length === origChars.length
      ? normFullChars
      : origChars.map((ch) => {
          const mapped = normalizeText(ch);
          return mapped.length === 1 ? mapped : (mapped[0] ?? " ");
        });
  const normJoined =
    normFullChars.length === origChars.length ? normFull : alignedNorm.join("");
  const cpToUtf16 = new Int32Array(origChars.length + 1);
  let utf16Pos = 0;
  for (let i = 0; i < alignedNorm.length; i += 1) {
    cpToUtf16[i] = utf16Pos;
    utf16Pos += alignedNorm[i]!.length;
  }
  cpToUtf16[origChars.length] = utf16Pos;

  const utf16ToCp = (target: number): number => {
    let lo = 0;
    let hi = origChars.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (cpToUtf16[mid]! < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  interface MatchHit {
    readonly pos: number;
    readonly surface: string;
    readonly weight: number;
  }
  const matches: MatchHit[] = [];
  for (const [surface, weight] of surfaceWeights) {
    let from = 0;
    let countForTerm = 0;
    while (from < normJoined.length && countForTerm < MAX_KWIC_MATCHES_PER_TERM) {
      const idx = normJoined.indexOf(surface, from);
      if (idx < 0) {
        break;
      }
      matches.push({ pos: utf16ToCp(idx), surface, weight });
      from = idx + surface.length;
      countForTerm += 1;
    }
  }
  if (matches.length === 0) {
    return "";
  }
  matches.sort((a, b) => a.pos - b.pos);

  let bestScore = -1;
  let bestCenter = matches[0]!.pos;
  const seenCounts = new Map<string, number>();
  for (let i = 0; i < matches.length; i += 1) {
    const startPos = matches[i]!.pos;
    const limitPos = startPos + windowChars;
    seenCounts.clear();
    let score = 0;
    let lastPos = startPos;
    for (let j = i; j < matches.length && matches[j]!.pos < limitPos; j += 1) {
      const item = matches[j]!;
      lastPos = item.pos;
      const seen = seenCounts.get(item.surface) ?? 0;
      if (seen === 0) {
        score += item.weight;
      } else {
        // Bounded geometric decay (sum < 2 * 0.05 = 0.10 * weight) so dense single-term
        // clusters still outrank sparse mentions without ever overriding distinct-term coverage.
        score += item.weight * (KWIC_SINGLE_REPEAT_BONUS / 2 ** (seen - 1));
      }
      seenCounts.set(item.surface, seen + 1);
    }
    if (score > bestScore) {
      bestScore = score;
      bestCenter = Math.floor((startPos + lastPos) / 2);
    }
  }

  let start = Math.max(0, bestCenter - Math.floor(windowChars / 2));
  let end = Math.min(origChars.length, start + windowChars);
  start = Math.max(0, end - windowChars);

  if (start > 0) {
    const scanStart = Math.max(0, start - KWIC_BOUNDARY_SLACK);
    for (let i = start; i > scanStart; i -= 1) {
      if (SENTENCE_BOUNDARY_RE.test(origChars[i - 1]!)) {
        start = i;
        break;
      }
    }
  }
  if (end < origChars.length) {
    const scanEnd = Math.min(origChars.length, end + KWIC_BOUNDARY_SLACK);
    for (let i = end; i < scanEnd; i += 1) {
      if (SENTENCE_BOUNDARY_RE.test(origChars[i]!)) {
        end = i + 1;
        break;
      }
    }
  }

  const rawSlice = origChars.slice(start, end).join("").replace(/\s+/gu, " ").trim();
  if (rawSlice.length === 0) {
    return "";
  }
  const decorated = `${start > 0 ? "…" : ""}${rawSlice}${end < origChars.length ? "…" : ""}`;
  return truncateCodePoints(decorated, Math.min(MAX_KWIC_OUTPUT_CHARS, windowChars + 18));
}

/**
 * Unified single-core lorebook retriever combining multi-field Okapi BM25F
 * (`title`, `aliases`, `summary`, full `content`), exact zero-copy `Float32Array`
 * cosine similarity without a hard mid-fusion cliff, selectable fusion strategy
 * (`rrf` | `rsf` | `dbsf`), full-corpus `mustInclude` intersection with soft
 * fallback, and IDF-guided KWIC body snippets.
 */
export function retrieveLorebooksBm25f(
  options: RetrieveLorebooksBm25fOptions,
): RetrieveLorebooksBm25fResult {
  const cleanQuery = options.queryText.trim();
  const mustIncludeTerms = normalizeMustIncludeTerms(options.mustInclude);
  if (cleanQuery.length === 0 && mustIncludeTerms.length === 0) {
    return {
      hits: [],
      mustIncludeTerms: [],
      mustIncludeStatus: "none",
      bm25HitCount: 0,
      vectorHitCount: 0,
      topCosine: null,
      queryTermIdfs: new Map(),
    };
  }

  const includeCjkSubgrams =
    options.includeCjkSubgrams ?? DEFAULT_INCLUDE_CJK_SUBGRAMS;
  const strategy = options.strategy ?? DEFAULT_LORE_FUSION_STRATEGY;
  const rrfK = options.rrfK ?? DEFAULT_RRF_K;
  const convexVectorAlpha =
    options.convexVectorAlpha ?? DEFAULT_CONVEX_VECTOR_ALPHA;
  const minVectorOnlyCosine =
    options.minVectorOnlyCosine ?? DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE;
  const lexicalMode = options.lexicalMode ?? "hybrid";
  const limit = Math.max(1, Math.floor(options.limit ?? 10));
  const poolSize = Math.max(
    limit,
    Math.floor(options.candidatePoolSize ?? DEFAULT_CANDIDATE_POOL_PER_CHANNEL),
  );

  const snapshot = getOrBuildSnapshot(
    options.books,
    options.enrichedIndex,
    includeCjkSubgrams,
  );
  if (snapshot.docCount === 0) {
    return {
      hits: [],
      mustIncludeTerms,
      mustIncludeStatus: mustIncludeTerms.length > 0 ? "relaxed" : "none",
      bm25HitCount: 0,
      vectorHitCount: 0,
      topCosine: null,
      queryTermIdfs: new Map(),
    };
  }

  const isEligible = (docIdx: number): boolean => {
    const entryId = snapshot.docs[docIdx]!.entry.id;
    return !options.mutedIds?.has(entryId) && !options.excludeIds?.has(entryId);
  };

  const { tokens: queryTokens, unitCount } = tokenizeQueryInternal(
    cleanQuery,
    includeCjkSubgrams,
  );
  const {
    scores: bm25Scores,
    strongDocIds,
    wordDocIds,
    subgramDocIds,
    termIdfs,
  } = computeBm25fScores(snapshot, queryTokens, unitCount, isEligible);

  const rawCosinePairs: Array<readonly [number, number]> = [];
  const allSims: number[] = [];
  let topCosine: number | null = null;
  const qEmb = options.queryEmbedding;
  if (qEmb && qEmb.vector.length > 0) {
    for (let docIdx = 0; docIdx < snapshot.docCount; docIdx += 1) {
      if (!isEligible(docIdx)) {
        continue;
      }
      const entryId = snapshot.docs[docIdx]!.entry.id;
      const vec = resolveDocVector(
        entryId,
        qEmb.model,
        qEmb.vector.length,
        options.vectorMap,
        options.vectorMapModel,
        options.enrichedIndex,
      );
      if (!vec) {
        continue;
      }
      const sim = cosineSimilarity(qEmb.vector, vec);
      if (!Number.isFinite(sim)) {
        continue;
      }
      allSims.push(sim);
      rawCosinePairs.push([docIdx, sim]);
      if (topCosine === null || sim > topCosine) {
        topCosine = sim;
      }
    }
  }

  const scoredVectorCount = allSims.length;
  const robustStats = computeRobustCosineStats(allSims);
  const corpusCosineCenter = robustStats?.center ?? null;
  const effectiveZ =
    options.minVectorOnlyZScore !== undefined
      ? options.minVectorOnlyZScore
      : computeAdaptiveVectorZScore(scoredVectorCount, lexicalMode);
  const effectiveVectorOnlyMinCosine =
    effectiveZ !== null &&
    Number.isFinite(effectiveZ) &&
    effectiveZ > 0 &&
    scoredVectorCount >= MIN_CORPUS_FOR_STATS &&
    robustStats !== null &&
    robustStats.scale > SCORE_EPSILON
      ? Math.max(
          minVectorOnlyCosine,
          robustStats.center + effectiveZ * robustStats.scale,
        )
      : minVectorOnlyCosine;

  const cosines = new Map<number, number>();
  for (const [docIdx, sim] of rawCosinePairs) {
    if (lexicalMode === "rerank_only" && sim < effectiveVectorOnlyMinCosine) {
      continue;
    }
    cosines.set(docIdx, sim);
  }

  if (lexicalMode === "rerank_only" && cosines.size === 0) {
    return {
      hits: [],
      mustIncludeTerms,
      mustIncludeStatus: mustIncludeTerms.length > 0 ? "relaxed" : "none",
      bm25HitCount: 0,
      vectorHitCount: 0,
      topCosine,
      queryTermIdfs: termIdfs,
    };
  }

  const sortDescByScore = (
    a: readonly [number, number],
    b: readonly [number, number],
  ): number =>
    b[1] !== a[1]
      ? b[1] - a[1]
      : compareCodePoints(
          snapshot.docs[a[0]]!.entry.id,
          snapshot.docs[b[0]]!.entry.id,
        );

  const qualifiesLexically = (docIdx: number): boolean =>
    strongDocIds.has(docIdx) ||
    (cosines.get(docIdx) ?? -Infinity) >= effectiveVectorOnlyMinCosine;

  const bm25Entries = Array.from(bm25Scores.entries()).filter(
    ([docIdx, score]) =>
      score > 0 &&
      qualifiesLexically(docIdx) &&
      (lexicalMode !== "rerank_only" || cosines.has(docIdx)),
  );
  bm25Entries.sort(sortDescByScore);
  const vecEntries = Array.from(cosines.entries());
  vecEntries.sort(sortDescByScore);

  const bm25Top = bm25Entries.slice(0, poolSize);
  const vecTop = vecEntries.slice(0, poolSize);

  const candidateDocIds = new Set<number>();
  for (const [docIdx] of bm25Top) {
    candidateDocIds.add(docIdx);
  }
  for (const [docIdx, sim] of vecTop) {
    if (strongDocIds.has(docIdx) || sim >= effectiveVectorOnlyMinCosine) {
      candidateDocIds.add(docIdx);
    }
  }

  const normMustTerms = mustIncludeTerms.map((term) => normalizeText(term));
  let mustIncludeStatus: MustIncludeStatus = "none";
  const strictDocIds = new Set<number>();
  if (normMustTerms.length > 0) {
    for (let docIdx = 0; docIdx < snapshot.docCount; docIdx += 1) {
      if (!isEligible(docIdx)) {
        continue;
      }
      if (lexicalMode === "rerank_only" && !cosines.has(docIdx)) {
        continue;
      }
      if (
        cleanQuery.length > 0 &&
        lexicalMode !== "rerank_only" &&
        !qualifiesLexically(docIdx)
      ) {
        continue;
      }
      if (docMatchesAllTerms(snapshot.docs[docIdx]!, normMustTerms)) {
        strictDocIds.add(docIdx);
      }
    }
    mustIncludeStatus = strictDocIds.size > 0 ? "matched" : "relaxed";
  }

  const activeDocIds =
    mustIncludeStatus === "matched" ? strictDocIds : candidateDocIds;
  if (activeDocIds.size === 0) {
    return {
      hits: [],
      mustIncludeTerms,
      mustIncludeStatus,
      bm25HitCount: bm25Entries.length,
      vectorHitCount: vecEntries.filter(
        ([, s]) => s >= effectiveVectorOnlyMinCosine,
      ).length,
      topCosine,
      queryTermIdfs: termIdfs,
    };
  }

  const bm25Pool =
    mustIncludeStatus === "matched"
      ? bm25Entries.filter(([docIdx]) => strictDocIds.has(docIdx))
      : bm25Top;
  const vecPool =
    mustIncludeStatus === "matched"
      ? vecEntries.filter(([docIdx]) => strictDocIds.has(docIdx))
      : vecTop.filter(([docIdx]) => candidateDocIds.has(docIdx));

  const fusedScores = fuseChannelCandidates({
    bm25Top: bm25Pool,
    vecTop: vecPool,
    bm25Scores,
    cosines,
    corpusCosineMean: corpusCosineCenter,
    scoredVectorCount,
    candidateDocIds: activeDocIds,
    strategy,
    rrfK,
    convexVectorAlpha,
  });

  const orderedDocIds = Array.from(activeDocIds).toSorted((a, b) => {
    const scoreDiff = (fusedScores.get(b) ?? 0) - (fusedScores.get(a) ?? 0);
    if (Math.abs(scoreDiff) > SCORE_EPSILON) {
      return scoreDiff;
    }
    const bm25Diff = (bm25Scores.get(b) ?? 0) - (bm25Scores.get(a) ?? 0);
    if (Math.abs(bm25Diff) > SCORE_EPSILON) {
      return bm25Diff;
    }
    const cosA = cosines.get(a) ?? -Infinity;
    const cosB = cosines.get(b) ?? -Infinity;
    if (cosB !== cosA) {
      return cosB - cosA;
    }
    return compareCodePoints(
      snapshot.docs[a]!.entry.id,
      snapshot.docs[b]!.entry.id,
    );
  });

  const hits: Bm25fLoreSearchHit[] = [];
  for (const docIdx of orderedDocIds.slice(0, limit)) {
    const doc = snapshot.docs[docIdx]!;
    hits.push({
      lorebookId: doc.lorebookId,
      book: doc.book,
      entry: doc.entry,
      score: fusedScores.get(docIdx) ?? 0,
      bm25Score: bm25Scores.get(docIdx) ?? 0,
      lexicalStrong: strongDocIds.has(docIdx),
      matchedWord: wordDocIds.has(docIdx),
      matchedSubgram: subgramDocIds.has(docIdx),
      cosine: cosines.get(docIdx) ?? null,
      kwicSnippet: buildKwicSnippet(doc.entry.content, termIdfs, mustIncludeTerms),
      matchedMustInclude: strictDocIds.has(docIdx),
    });
  }

  return {
    hits,
    mustIncludeTerms,
    mustIncludeStatus,
    bm25HitCount: bm25Entries.length,
    vectorHitCount: vecEntries.filter(
      ([, s]) => s >= effectiveVectorOnlyMinCosine,
    ).length,
    topCosine,
    queryTermIdfs: termIdfs,
  };
}

export interface PlainBm25Document {
  readonly id: string;
  readonly text: string;
}

export interface PlainBm25Hit {
  readonly id: string;
  readonly score: number;
  readonly lexicalStrong: boolean;
  readonly matchedPrimary: boolean;
}

const PLAIN_BM25_B = 0.65;
const PLAIN_BM25_CONTEXT_WEIGHT = 0.25;

function scorePlainQueryPass(args: {
  readonly docCount: number;
  readonly docLens: readonly number[];
  readonly avgLen: number;
  readonly df: ReadonlyMap<string, number>;
  readonly postings: ReadonlyMap<string, number[]>;
  readonly queryText: string;
  readonly includeCjkSubgrams: boolean;
}): {
  readonly scores: Map<number, number>;
  readonly strongDocIds: Set<number>;
} {
  const scores = new Map<number, number>();
  const strongDocIds = new Set<number>();
  const cleanQuery = args.queryText.trim();
  if (args.docCount === 0 || cleanQuery.length === 0) {
    return { scores, strongDocIds };
  }

  const { tokens, unitCount } = tokenizeQueryInternal(
    cleanQuery,
    args.includeCjkSubgrams,
  );
  if (tokens.length === 0) {
    return { scores, strongDocIds };
  }

  const n = args.docCount;
  const useIdfCoverage = n >= MIN_CORPUS_FOR_STATS;
  let totalCoreMass = 0;
  for (const token of tokens) {
    if (token.canTriggerStandalone && token.countsInCoverageDenom !== false) {
      totalCoreMass += useIdfCoverage
        ? token.weight * computeEffectiveIdf(token.key, args.df, n)
        : token.weight;
    }
  }

  const pseudoTf = new Map<number, number>();
  const matchedCoreMass = new Map<number, number>();
  const alwaysEligible = (): boolean => true;

  for (const token of tokens) {
    const docFreq = args.df.get(token.key) ?? 0;
    if (docFreq <= 0) {
      continue;
    }
    const idf = computeEffectiveIdf(token.key, args.df, n);
    pseudoTf.clear();
    accumulateWeightedFieldTf(
      args.postings.get(token.key),
      1.0,
      PLAIN_BM25_B,
      args.avgLen,
      (idx) => args.docLens[idx] ?? 0,
      alwaysEligible,
      pseudoTf,
    );

    const termFactor = token.weight * idf;
    const covMass = useIdfCoverage ? termFactor : token.weight;
    for (const [docIdx, tfHat] of pseudoTf) {
      if (token.canTriggerStandalone) {
        matchedCoreMass.set(
          docIdx,
          (matchedCoreMass.get(docIdx) ?? 0) + covMass,
        );
      }
      const saturated = (tfHat * (BM25F_K1 + 1)) / (tfHat + BM25F_K1);
      scores.set(docIdx, (scores.get(docIdx) ?? 0) + termFactor * saturated);
    }
  }

  if (totalCoreMass > SCORE_EPSILON) {
    const requiredCoverage = 1 / (Math.max(1, unitCount) + 1);
    const minInfoMass = n >= MIN_CORPUS_FOR_STATS ? MIN_LEXICAL_INFO_MASS : 0;
    for (const [docIdx, matchedMass] of matchedCoreMass) {
      if (
        matchedMass > SCORE_EPSILON &&
        matchedMass >= minInfoMass &&
        matchedMass / totalCoreMass >= requiredCoverage
      ) {
        strongDocIds.add(docIdx);
      }
    }
  }

  return { scores, strongDocIds };
}

/**
 * Single-field Okapi BM25 scorer reusing the exact ICU `zh-CN` tokenizer, balanced
 * CJK subgrams, geometric-mean endpoint effective IDF, and Laplace `1/(U+1)` coverage
 * core from `retrieveLorebooksBm25f`. Supports user-first primary + optional trailing
 * context text so memory retrieval handles 2-char CJK entities and rare nouns cleanly
 * without maintaining a second lexical scoring engine.
 */
export function scorePlainDocumentsBm25(args: {
  readonly docs: readonly PlainBm25Document[];
  readonly queryText: string;
  readonly contextQueryText?: string;
  readonly includeCjkSubgrams?: boolean;
}): readonly PlainBm25Hit[] {
  const includeCjkSubgrams =
    args.includeCjkSubgrams ?? DEFAULT_INCLUDE_CJK_SUBGRAMS;
  const primaryQuery = args.queryText.trim();
  const contextQuery = args.contextQueryText?.trim() ?? "";
  if (
    args.docs.length === 0 ||
    (primaryQuery.length === 0 && contextQuery.length === 0)
  ) {
    return [];
  }

  const docIds: string[] = [];
  const docLens: number[] = [];
  const df = new Map<string, number>();
  const postings = new Map<string, number[]>();
  const tfBuf = new Map<string, number>();
  const seenDocTerms = new Set<string>();
  let totalLen = 0;

  for (const doc of args.docs) {
    const text = doc.text.trim();
    if (text.length === 0) {
      continue;
    }
    const docIdx = docIds.length;
    docIds.push(doc.id);
    tfBuf.clear();
    seenDocTerms.clear();
    const len = addDocumentFieldTokens(text, includeCjkSubgrams, tfBuf);
    appendFieldPostings(docIdx, tfBuf, postings, seenDocTerms);
    for (const term of seenDocTerms) {
      df.set(term, (df.get(term) ?? 0) + 1);
    }
    docLens.push(len);
    totalLen += len;
  }

  const docCount = docIds.length;
  if (docCount === 0) {
    return [];
  }
  const avgLen = totalLen / docCount;

  const primary = scorePlainQueryPass({
    docCount,
    docLens,
    avgLen,
    df,
    postings,
    queryText: primaryQuery,
    includeCjkSubgrams,
  });
  const context =
    contextQuery.length > 0
      ? scorePlainQueryPass({
          docCount,
          docLens,
          avgLen,
          df,
          postings,
          queryText: contextQuery,
          includeCjkSubgrams,
        })
      : { scores: new Map<number, number>(), strongDocIds: new Set<number>() };

  const hits: PlainBm25Hit[] = [];
  for (let docIdx = 0; docIdx < docCount; docIdx += 1) {
    const pStrong = primary.strongDocIds.has(docIdx);
    const cStrong = context.strongDocIds.has(docIdx);
    if (!pStrong && !cStrong) {
      continue;
    }
    const pScore = pStrong ? (primary.scores.get(docIdx) ?? 0) : 0;
    const cScore = cStrong ? (context.scores.get(docIdx) ?? 0) : 0;
    const combined = pScore + cScore * PLAIN_BM25_CONTEXT_WEIGHT;
    if (combined <= SCORE_EPSILON) {
      continue;
    }
    hits.push({
      id: docIds[docIdx]!,
      score: combined,
      lexicalStrong: true,
      matchedPrimary: pStrong,
    });
  }

  hits.sort((a, b) => {
    if (a.matchedPrimary !== b.matchedPrimary) {
      return a.matchedPrimary ? -1 : 1;
    }
    if (Math.abs(b.score - a.score) > SCORE_EPSILON) {
      return b.score - a.score;
    }
    return compareCodePoints(a.id, b.id);
  });
  return hits;
}
