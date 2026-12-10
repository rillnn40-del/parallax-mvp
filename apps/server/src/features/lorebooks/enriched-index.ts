import { createHash, randomBytes } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { dirname } from "node:path";
import {
  type LorebookDto,
  type LorebookEntryDto,
  expandNameMacros,
} from "@parallax/shared";
import * as v from "valibot";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  type ResolvedSlotProvider,
  cosineSimilarity,
  requestEmbeddingsBatch,
} from "../memory/embeddings.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";
import { decodeStructuredJsonObject } from "../runtime/json-guard.ts";
import {
  type SingleTurnTextRequest,
  type SingleTurnTextResult,
  completeSingleTurnText,
} from "../runtime/pi-client.ts";
import { scorePlainTextRelevance, truncateCodePoints } from "./search.ts";

export const DEFAULT_CATALOG_MAX_ENTRIES = 150;
export const DEFAULT_ENRICHED_MIN_COSINE = 0.42;
const MAX_ALIASES = 10;
const MAX_SUMMARY_CHARS = 60;
const MAX_BODY_CHARS_FOR_ENRICH = 2_400;
const EMBEDDING_BATCH_SIZE = 16;

const EnrichedEmbeddingSchema = v.object({
  model: v.string(),
  dim: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8192)),
  vector: v.array(v.pipe(v.number(), v.finite())),
});

export const EnrichedLoreEntryRecordSchema = v.object({
  entryId: v.string(),
  lorebookId: v.string(),
  contentHash: v.string(),
  title: v.string(),
  aliases: v.array(v.string()),
  summary: v.string(),
  searchText: v.string(),
  indexModel: v.string(),
  updatedAtMs: v.number(),
  embedding: v.optional(EnrichedEmbeddingSchema),
});

export const EnrichedLoreIndexFileSchema = v.object({
  schemaVersion: v.literal(1),
  entries: v.record(v.string(), EnrichedLoreEntryRecordSchema),
});

export type EnrichedLoreEntryRecord = v.InferOutput<
  typeof EnrichedLoreEntryRecordSchema
>;
export type EnrichedLoreIndexFile = v.InferOutput<
  typeof EnrichedLoreIndexFileSchema
>;

export function createEmptyEnrichedLoreIndex(): EnrichedLoreIndexFile {
  return { schemaVersion: 1, entries: {} };
}

export function computeLoreEntryContentHash(
  bookName: string,
  entry: Pick<LorebookEntryDto, "name" | "keys" | "secondaryKeys" | "content">,
  charName?: string,
): string {
  const rawBody = entry.content.trim();
  const normalizedBody =
    charName && charName.trim().length > 0
      ? rawBody.replace(/\{\{char\}\}|<char>/gi, charName.trim())
      : rawBody;
  const payload = JSON.stringify({
    bookName: bookName.trim(),
    name: entry.name.trim(),
    keys: entry.keys.map((k) => k.trim()),
    secondaryKeys: entry.secondaryKeys.map((k) => k.trim()),
    content: normalizedBody,
  });
  return createHash("sha256").update(payload).digest("hex");
}

export function loadEnrichedLoreIndex(filePath: string): EnrichedLoreIndexFile {
  if (!existsSync(filePath)) {
    return createEmptyEnrichedLoreIndex();
  }
  try {
    const raw = readFileSync(filePath, "utf8");
    const parsed = v.safeParse(EnrichedLoreIndexFileSchema, JSON.parse(raw));
    return parsed.success ? parsed.output : createEmptyEnrichedLoreIndex();
  } catch {
    return createEmptyEnrichedLoreIndex();
  }
}

export function saveEnrichedLoreIndex(
  filePath: string,
  index: EnrichedLoreIndexFile,
): void {
  const dir = dirname(filePath);
  mkdirSync(dir, { recursive: true });
  const tempPath = `${filePath}.tmp-${String(process.pid)}-${randomBytes(6).toString("hex")}`;
  try {
    writeFileSync(tempPath, JSON.stringify(index, null, 2), "utf8");
    renameSync(tempPath, filePath);
  } catch (err) {
    rmSync(tempPath, { force: true });
    throw err;
  }
}

const LlmEnrichOutputSchema = v.object({
  aliases: v.optional(v.array(v.string()), []),
  summary: v.optional(v.string(), ""),
});

const ENRICH_SYSTEM_PROMPT = [
  "你是角色扮演世界书的离线检索索引生成器。只根据提供的词条原文提炼客观检索元数据，严禁编造设定。",
  "输出严格 JSON 对象：{\"aliases\": string[], \"summary\": string}。",
  "- aliases：最多 10 个高辨识度别名/全名/姓氏/外文原名/中文音译/绰号/专属代称（不含泛词与空字符串）。",
  "- summary：15–35 字客观辨识特征，优先覆盖身份/阵营、显著外貌、招牌物件、核心地点或最易触发回忆的线索，禁空洞形容词。",
].join("\n");

function normalizeStringList(items: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of items) {
    const cleaned = raw.replace(/\s+/g, " ").trim();
    if (cleaned.length === 0) {
      continue;
    }
    const key = cleaned.normalize("NFKC").toLowerCase();
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    out.push(truncateCodePoints(cleaned, 40));
    if (out.length >= MAX_ALIASES) {
      break;
    }
  }
  return out;
}

function buildRewrittenSearchText(args: {
  readonly title: string;
  readonly aliases: readonly string[];
  readonly keys: readonly string[];
  readonly summary: string;
}): string {
  const allNames = normalizeStringList([
    args.title,
    ...args.aliases,
    ...args.keys.filter((k) => !k.startsWith("/")),
  ]);
  const parts = [args.title.trim()];
  if (allNames.length > 0) {
    parts.push(`别名: ${allNames.join(" / ")}`);
  }
  if (args.summary.trim().length > 0) {
    parts.push(`特征: ${args.summary.trim()}`);
  }
  return parts.filter((p) => p.length > 0).join("\n");
}

function fallbackEntrySummary(entry: LorebookEntryDto): string {
  const compact = entry.content.replace(/\s+/g, " ").trim();
  return truncateCodePoints(compact, 42);
}

export interface EnrichLorebookDeps {
  readonly textProvider: {
    readonly provider: ProviderSecretRecord;
    readonly modelId: string;
  } | null;
  readonly embeddingProvider?: ResolvedSlotProvider | null;
  readonly completeText?: (
    req: SingleTurnTextRequest,
  ) => Promise<SingleTurnTextResult>;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export interface BuildEnrichedLorebookResult {
  readonly index: EnrichedLoreIndexFile;
  readonly total: number;
  readonly enriched: number;
  readonly reused: number;
  readonly failed: number;
  readonly embedded: number;
  readonly indexModel: string | null;
  readonly embeddingModel: string | null;
}

export async function buildEnrichedLorebookIndex(
  deps: EnrichLorebookDeps,
  options: {
    readonly book: LorebookDto;
    readonly existingIndex?: EnrichedLoreIndexFile;
    readonly charName?: string;
    readonly includeConstant?: boolean;
    readonly force?: boolean;
    readonly signal?: AbortSignal;
    readonly onProgress?: (done: number, total: number, title: string) => void;
    readonly onEmbeddingProgress?: (done: number, total: number) => void;
  },
): Promise<BuildEnrichedLorebookResult> {
  const nextEntries: Record<string, EnrichedLoreEntryRecord> = {
    ...options.existingIndex?.entries,
  };
  const targets = options.book.entries.filter(
    (entry) =>
      entry.enabled &&
      entry.content.trim().length > 0 &&
      (options.includeConstant === true || !entry.constant),
  );
  const indexModel =
    deps.textProvider !== null
      ? deps.textProvider.modelId.trim() ||
        deps.textProvider.provider.defaultModel.trim()
      : null;
  const completeText = deps.completeText ?? completeSingleTurnText;

  let enriched = 0;
  let reused = 0;
  let failed = 0;

  if (targets.length > 0 && !options.signal?.aborted) {
    const first = targets[0]!;
    const firstTitle = first.name.trim() || first.keys[0]?.trim() || first.id;
    options.onProgress?.(0, targets.length, firstTitle);
  }

  for (let i = 0; i < targets.length; i += 1) {
    if (options.signal?.aborted) {
      break;
    }
    const entry = targets[i]!;
    const title = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
    const contentHash = computeLoreEntryContentHash(
      options.book.name,
      entry,
      options.charName,
    );
    const prev = nextEntries[entry.id];
    const hashMatches = prev !== undefined && prev.contentHash === contentHash;
    const modelMatches =
      indexModel === null || (prev !== undefined && prev.indexModel === indexModel);
    if (!options.force && hashMatches && modelMatches && prev) {
      reused += 1;
      options.onProgress?.(i + 1, targets.length, title);
      continue;
    }

    if (deps.textProvider === null || indexModel === null) {
      const aliases = normalizeStringList(
        entry.keys.filter((k) => !k.startsWith("/")),
      );
      const summary = fallbackEntrySummary(entry);
      const searchText = buildRewrittenSearchText({
        title,
        aliases,
        keys: entry.keys,
        summary,
      });
      nextEntries[entry.id] = {
        entryId: entry.id,
        lorebookId: options.book.id,
        contentHash,
        title,
        aliases,
        summary,
        searchText,
        indexModel: "heuristic-v1",
        updatedAtMs: Date.now(),
      };
      enriched += 1;
      options.onProgress?.(i + 1, targets.length, title);
      continue;
    }

    const bodyForPrompt =
      options.charName && options.charName.trim().length > 0
        ? expandNameMacros(entry.content.trim(), options.charName.trim(), "玩家")
        : entry.content.trim();
    const userPrompt = [
      `书名：${options.book.name.trim() || "未命名世界书"}`,
      `标题：${title}`,
      entry.keys.length > 0 ? `原有关键词：${entry.keys.join(", ")}` : null,
      `正文：\n${truncateCodePoints(bodyForPrompt, MAX_BODY_CHARS_FOR_ENRICH)}`,
    ]
      .filter((line): line is string => line !== null)
      .join("\n");

    const response = await completeText({
      provider: deps.textProvider.provider,
      modelId: indexModel,
      systemPrompt: ENRICH_SYSTEM_PROMPT,
      userPrompt,
      maxTokens: 320,
      temperature: 0.1,
      timeoutMs: 25_000,
      reasoningEffort: "off",
      responseFormat: "json_object",
      signal: options.signal,
      fetchImpl: deps.fetchImpl,
      lookupFn: deps.lookupFn,
    });

    if (response.aborted) {
      break;
    }
    if (response.text === null) {
      failed += 1;
      options.onProgress?.(i + 1, targets.length, title);
      continue;
    }

    const decoded = decodeStructuredJsonObject({
      raw: response.text,
      stopReason: response.stopReason,
      schema: LlmEnrichOutputSchema,
    });
    if (!decoded.ok) {
      failed += 1;
      options.onProgress?.(i + 1, targets.length, title);
      continue;
    }

    const aliases = normalizeStringList(decoded.value.aliases);
    const cleanSummary = truncateCodePoints(
      decoded.value.summary.replace(/\s+/g, " ").trim() ||
        fallbackEntrySummary(entry),
      MAX_SUMMARY_CHARS,
    );
    const searchText = buildRewrittenSearchText({
      title,
      aliases,
      keys: entry.keys,
      summary: cleanSummary,
    });
    nextEntries[entry.id] = {
      entryId: entry.id,
      lorebookId: options.book.id,
      contentHash,
      title,
      aliases,
      summary: cleanSummary,
      searchText,
      indexModel,
      updatedAtMs: Date.now(),
    };
    enriched += 1;
    options.onProgress?.(i + 1, targets.length, title);
  }

  const activeEntryIds = new Set(options.book.entries.map((e) => e.id));
  for (const [id, rec] of Object.entries(nextEntries)) {
    if (rec.lorebookId === options.book.id && !activeEntryIds.has(id)) {
      delete nextEntries[id];
    }
  }

  const embeddingSlot = deps.embeddingProvider ?? null;
  const embeddingModel =
    embeddingSlot !== null
      ? embeddingSlot.modelId.trim() ||
        embeddingSlot.provider.defaultModel.trim()
      : null;
  let embedded = 0;

  if (embeddingSlot !== null && embeddingModel && !options.signal?.aborted) {
    const needEmbed: EnrichedLoreEntryRecord[] = [];
    for (const entry of targets) {
      const rec = nextEntries[entry.id];
      if (!rec) {
        continue;
      }
      if (
        !options.force &&
        rec.embedding &&
        rec.embedding.model === embeddingModel &&
        rec.embedding.vector.length === rec.embedding.dim
      ) {
        continue;
      }
      needEmbed.push(rec);
    }

    if (needEmbed.length > 0) {
      options.onEmbeddingProgress?.(0, needEmbed.length);
    }

    let batchSize = EMBEDDING_BATCH_SIZE;
    for (let i = 0; i < needEmbed.length; ) {
      if (options.signal?.aborted) {
        break;
      }
      const batch = needEmbed.slice(i, i + batchSize);
      const res = await requestEmbeddingsBatch(
        batch.map((item) => item.searchText),
        embeddingSlot,
        {
          fetchImpl: deps.fetchImpl,
          lookupFn: deps.lookupFn,
          signal: options.signal,
          taskType: "RETRIEVAL_DOCUMENT",
        },
      );
      if (
        res.attempts > 2 &&
        batch.length > 1 &&
        res.results.some((item) => item !== null)
      ) {
        batchSize = Math.max(1, Math.floor(batch.length / 2));
      }
      i += batch.length;
      for (let j = 0; j < batch.length; j += 1) {
        const rec = batch[j]!;
        const vec = res.results[j];
        if (!vec) {
          continue;
        }
        nextEntries[rec.entryId] = {
          ...rec,
          embedding: {
            model: vec.model,
            dim: vec.dim,
            vector: Array.from(vec.vector),
          },
        };
        embedded += 1;
      }
      options.onEmbeddingProgress?.(i, needEmbed.length);
    }
  }

  return {
    index: { schemaVersion: 1, entries: nextEntries },
    total: targets.length,
    enriched,
    reused,
    failed,
    embedded,
    indexModel: indexModel ?? "heuristic-v1",
    embeddingModel,
  };
}

export const LOW_COMPRESSION_AUTO_MAX_TOKENS = 12_000;
export const MIN_CATALOG_COMPRESSION_RATIO = 2.5;

function compareDynamicLoreEntries(
  a: { readonly book: LorebookDto; readonly entry: LorebookEntryDto },
  b: { readonly book: LorebookDto; readonly entry: LorebookEntryDto },
): number {
  const aBound = a.book.characterId !== null ? 0 : 1;
  const bBound = b.book.characterId !== null ? 0 : 1;
  if (aBound !== bBound) {
    return aBound - bBound;
  }
  if (a.book.id !== b.book.id) {
    return a.book.id < b.book.id ? -1 : 1;
  }
  if (a.entry.insertionOrder !== b.entry.insertionOrder) {
    return a.entry.insertionOrder - b.entry.insertionOrder;
  }
  return a.entry.id < b.entry.id ? -1 : a.entry.id > b.entry.id ? 1 : 0;
}

export interface LoreEntryRefMap {
  readonly codeByEntryId: ReadonlyMap<string, string>;
  readonly entryIdByCode: ReadonlyMap<string, string>;
  readonly resolve: (rawRef: string) => string;
}

/**
 * Assigns deterministic short catalog codes (`L01`, `L02`, ...) across all
 * enabled non-constant non-empty entries (character-bound books before global
 * books) without shifting numbering when entries are muted or promoted mid-session.
 */
export function buildLoreEntryRefMap(
  books: readonly LorebookDto[],
): LoreEntryRefMap {
  const ordered: Array<{ readonly book: LorebookDto; readonly entry: LorebookEntryDto }> = [];
  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.constant ||
        entry.content.trim().length === 0
      ) {
        continue;
      }
      ordered.push({ book, entry });
    }
  }
  ordered.sort(compareDynamicLoreEntries);

  const padWidth = Math.max(2, String(ordered.length).length);
  const codeByEntryId = new Map<string, string>();
  const entryIdByCode = new Map<string, string>();
  const titleMatches = new Map<string, string[]>();

  for (let i = 0; i < ordered.length; i += 1) {
    const entry = ordered[i]!.entry;
    const code = `L${String(i + 1).padStart(padWidth, "0")}`;
    codeByEntryId.set(entry.id, code);
    entryIdByCode.set(code, entry.id);
    const normTitle = entry.name.normalize("NFKC").trim().toLowerCase();
    if (normTitle.length > 0) {
      const bucket = titleMatches.get(normTitle) ?? [];
      bucket.push(entry.id);
      titleMatches.set(normTitle, bucket);
    }
  }

  return {
    codeByEntryId,
    entryIdByCode,
    resolve: (rawRef: string): string => {
      const trimmed = rawRef.trim();
      if (trimmed.length === 0 || codeByEntryId.has(trimmed)) {
        return trimmed;
      }
      const codeMatch = /^l0*(\d+)$/i.exec(trimmed);
      if (codeMatch) {
        const canonical = `L${codeMatch[1]!.padStart(padWidth, "0")}`;
        const hit = entryIdByCode.get(canonical);
        if (hit) {
          return hit;
        }
      }
      const normTitle = trimmed.normalize("NFKC").toLowerCase();
      const named = titleMatches.get(normTitle);
      if (named && named.length === 1) {
        return named[0]!;
      }
      return trimmed;
    },
  };
}

const MAX_MANIFEST_TOPICS_PER_BOOK = 12;
const MAX_MANIFEST_FALLBACK_TITLES = 8;
const LEADING_BRACKET_TOPIC_RE =
  /^\s*[[【《（(]([^\]】》）)]{1,14})[\]】》）)]/;
const LEADING_DELIMITER_TOPIC_RE =
  /^\s*([^｜|:：/\-\s]{1,12})\s*(?:[｜|：:]|\s[-/]\s)/;

function extractEntryTopicLabel(title: string): string | null {
  const bracketMatch = LEADING_BRACKET_TOPIC_RE.exec(title);
  if (bracketMatch?.[1]) {
    const primary = bracketMatch[1].split(/[·・:/|｜]/)[0]?.trim() ?? "";
    return primary.length > 0 ? primary : null;
  }
  const delimMatch = LEADING_DELIMITER_TOPIC_RE.exec(title);
  if (delimMatch?.[1]) {
    const primary = delimMatch[1].trim();
    return primary.length > 0 ? primary : null;
  }
  return null;
}

function formatBookScopeManifest(
  candidates: ReadonlyArray<{
    readonly book: LorebookDto;
    readonly entry: LorebookEntryDto;
  }>,
  index: EnrichedLoreIndexFile,
): string {
  const byBook = new Map<
    string,
    {
      readonly name: string;
      count: number;
      taggedCount: number;
      readonly topicCounts: Map<string, number>;
      readonly sampleTitles: string[];
    }
  >();

  for (const { book, entry } of candidates) {
    let bucket = byBook.get(book.id);
    if (!bucket) {
      bucket = {
        name: book.name.trim() || book.id,
        count: 0,
        taggedCount: 0,
        topicCounts: new Map(),
        sampleTitles: [],
      };
      byBook.set(book.id, bucket);
    }
    bucket.count += 1;
    const title =
      index.entries[entry.id]?.title.trim() ||
      entry.name.trim() ||
      entry.keys[0]?.trim() ||
      entry.id;
    const topic = extractEntryTopicLabel(title);
    if (topic) {
      bucket.taggedCount += 1;
      bucket.topicCounts.set(topic, (bucket.topicCounts.get(topic) ?? 0) + 1);
    }
    if (bucket.sampleTitles.length < MAX_MANIFEST_FALLBACK_TITLES) {
      bucket.sampleTitles.push(truncateCodePoints(title, 14));
    }
  }

  const lines: string[] = [];
  for (const bucket of byBook.values()) {
    if (bucket.taggedCount >= 2 && bucket.topicCounts.size > 0) {
      const rankedTopics = [...bucket.topicCounts.entries()]
        .sort((a, b) => {
          if (b[1] !== a[1]) {
            return b[1] - a[1];
          }
          return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
        })
        .slice(0, MAX_MANIFEST_TOPICS_PER_BOOK)
        .map(([label]) => label);
      const suffix =
        bucket.topicCounts.size > rankedTopics.length ? "等" : "";
      lines.push(
        `- ${bucket.name}（${String(bucket.count)} 条；涵盖主题：${rankedTopics.join("、")}${suffix}）`,
      );
    } else if (bucket.sampleTitles.length > 0) {
      const suffix =
        bucket.count > bucket.sampleTitles.length ? "等" : "";
      lines.push(
        `- ${bucket.name}（${String(bucket.count)} 条；示例词条：${bucket.sampleTitles.join("、")}${suffix}）`,
      );
    } else {
      lines.push(`- ${bucket.name}（${String(bucket.count)} 条）`);
    }
  }
  return lines.join("\n");
}

export interface FormattedStaticCatalog {
  readonly text: string;
  readonly manifestText: string;
  readonly totalDynamicEntries: number;
  readonly listedCount: number;
  readonly truncated: boolean;
  readonly enrichedCount: number;
  readonly entryIds: readonly string[];
}

export function formatStaticEnrichedCatalog(
  books: readonly LorebookDto[],
  index: EnrichedLoreIndexFile,
  options: {
    readonly excludeIds?: ReadonlySet<string>;
    readonly mutedIds?: ReadonlySet<string>;
    readonly charName?: string;
    readonly maxEntries?: number;
  } = {},
): FormattedStaticCatalog {
  const maxEntries = Math.max(
    1,
    Math.floor(options.maxEntries ?? DEFAULT_CATALOG_MAX_ENTRIES),
  );
  const candidates: Array<{
    readonly book: LorebookDto;
    readonly entry: LorebookEntryDto;
  }> = [];

  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.constant ||
        entry.content.trim().length === 0 ||
        options.mutedIds?.has(entry.id) ||
        options.excludeIds?.has(entry.id)
      ) {
        continue;
      }
      candidates.push({ book, entry });
    }
  }

  candidates.sort(compareDynamicLoreEntries);

  const refMap = buildLoreEntryRefMap(books);
  const sliced = candidates.slice(0, maxEntries);
  const lines: string[] = [];
  const entryIds: string[] = [];
  let enrichedCount = 0;

  for (const { book, entry } of sliced) {
    const fallbackTitle = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
    const expectedHash = computeLoreEntryContentHash(
      book.name,
      entry,
      book.characterId ? options.charName : undefined,
    );
    const cached = index.entries[entry.id];
    const isFresh = cached !== undefined && cached.contentHash === expectedHash;

    let title = fallbackTitle;
    let aliases: readonly string[];
    let summary: string;
    if (isFresh && cached) {
      title = cached.title.trim() || fallbackTitle;
      aliases = cached.aliases.filter(
        (alias) => alias.toLowerCase() !== title.toLowerCase(),
      );
      summary = cached.summary.trim() || fallbackEntrySummary(entry);
      if (cached.indexModel !== "heuristic-v1") {
        enrichedCount += 1;
      }
    } else {
      aliases = normalizeStringList(
        entry.keys.filter(
          (k) => !k.startsWith("/") && k.toLowerCase() !== title.toLowerCase(),
        ),
      ).slice(0, 6);
      summary = fallbackEntrySummary(entry);
    }

    const aliasPart =
      aliases.length > 0 ? `（${aliases.slice(0, 5).join(" / ")}）` : "";
    const shortCode = refMap.codeByEntryId.get(entry.id) ?? entry.id;
    lines.push(`- ${shortCode} | ${title}${aliasPart} | ${summary}`);
    entryIds.push(entry.id);
  }

  const truncated = candidates.length > sliced.length;
  return {
    text: lines.join("\n"),
    manifestText: formatBookScopeManifest(candidates, index),
    totalDynamicEntries: candidates.length,
    listedCount: sliced.length,
    truncated,
    enrichedCount,
    entryIds,
  };
}

/**
 * Identifies enabled `staticPrefixMode = "auto"` books whose full dynamic text
 * fits within `maxRawTokens` (default 12k) and saves less than `minRatio`
 * (default 2.5x) relative to its 1-line catalog representation, where static
 * prefix caching strictly outperforms on-demand tool round-trips.
 */
export function findLowCompressionAutoBookIds(
  books: readonly LorebookDto[],
  index: EnrichedLoreIndexFile,
  options: {
    readonly charName?: string;
    readonly estimateRawTokens: (text: string) => number;
    readonly isEligibleEntry?: (entry: LorebookEntryDto) => boolean;
    readonly maxRawTokens?: number;
    readonly minRatio?: number;
  },
): Set<string> {
  const maxRawTokens = options.maxRawTokens ?? LOW_COMPRESSION_AUTO_MAX_TOKENS;
  const minRatio = options.minRatio ?? MIN_CATALOG_COMPRESSION_RATIO;
  const promoted = new Set<string>();

  for (const book of books) {
    if (!book.enabled || (book.staticPrefixMode ?? "auto") !== "auto") {
      continue;
    }
    let rawTokens = 0;
    let eligibleCount = 0;
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.constant ||
        entry.content.trim().length === 0 ||
        (options.isEligibleEntry && !options.isEligibleEntry(entry))
      ) {
        continue;
      }
      rawTokens += options.estimateRawTokens(entry.content.trim());
      eligibleCount += 1;
    }
    if (eligibleCount === 0 || rawTokens <= 0 || rawTokens > maxRawTokens) {
      continue;
    }
    const catalog = formatStaticEnrichedCatalog([book], index, {
      charName: options.charName,
      maxEntries: eligibleCount,
    });
    const catalogTokens = options.estimateRawTokens(catalog.text);
    if (catalogTokens > 0 && rawTokens / catalogTokens < minRatio) {
      promoted.add(book.id);
    }
  }
  return promoted;
}

export interface EnrichedLoreSearchHit {
  readonly lorebookId: string;
  readonly entry: LorebookEntryDto;
  readonly score: number;
  readonly cosine: number | null;
  readonly lexical: number;
}

export function hasMatchingEnrichedEntries(
  books: readonly LorebookDto[],
  index: EnrichedLoreIndexFile,
): boolean {
  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (entry.enabled && index.entries[entry.id] !== undefined) {
        return true;
      }
    }
  }
  return false;
}

export function searchEnrichedLorebookIndex(
  books: readonly LorebookDto[],
  index: EnrichedLoreIndexFile,
  queryText: string,
  queryEmbedding: { readonly model: string; readonly vector: Float32Array } | null,
  options: {
    readonly excludeIds?: ReadonlySet<string>;
    readonly mutedIds?: ReadonlySet<string>;
    readonly limit?: number;
    readonly minCosine?: number;
  } = {},
): EnrichedLoreSearchHit[] {
  const cleanQuery = queryText.trim();
  if (cleanQuery.length === 0) {
    return [];
  }
  const limit = Math.max(1, Math.floor(options.limit ?? 4));
  const minCosine = options.minCosine ?? DEFAULT_ENRICHED_MIN_COSINE;
  const lowerQuery = cleanQuery.normalize("NFKC").toLowerCase();
  const hits: EnrichedLoreSearchHit[] = [];

  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.content.trim().length === 0 ||
        options.mutedIds?.has(entry.id) ||
        options.excludeIds?.has(entry.id)
      ) {
        continue;
      }
      const rec = index.entries[entry.id];
      const title = rec?.title ?? (entry.name.trim() || entry.keys[0] || entry.id);
      const aliases = rec?.aliases ?? entry.keys.filter((k) => !k.startsWith("/"));
      const summary = rec?.summary ?? fallbackEntrySummary(entry);
      const searchable = rec?.searchText ?? `${title}\n${aliases.join(" ")}\n${summary}`;

      let aliasBonus = 0;
      const lowerTitle = title.normalize("NFKC").toLowerCase();
      if (
        lowerTitle.length >= 2 &&
        (lowerQuery.includes(lowerTitle) || lowerTitle.includes(lowerQuery))
      ) {
        aliasBonus = Math.max(aliasBonus, 1.0);
      }
      for (const alias of aliases) {
        const lowerAlias = alias.normalize("NFKC").toLowerCase();
        if (
          lowerAlias.length >= 2 &&
          (lowerQuery.includes(lowerAlias) || lowerAlias.includes(lowerQuery))
        ) {
          aliasBonus = Math.max(aliasBonus, 0.95);
        }
      }
      const textRel = Math.min(1, scorePlainTextRelevance(searchable, cleanQuery));
      const lexical = Math.max(aliasBonus, textRel * 0.75);

      let cosine: number | null = null;
      if (
        queryEmbedding !== null &&
        rec?.embedding &&
        rec.embedding.model === queryEmbedding.model &&
        rec.embedding.dim === queryEmbedding.vector.length
      ) {
        const sim = cosineSimilarity(
          queryEmbedding.vector,
          Float32Array.from(rec.embedding.vector),
        );
        if (Number.isFinite(sim)) {
          cosine = sim;
        }
      }

      const vectorScore = cosine !== null && cosine >= minCosine ? cosine : 0;
      if (vectorScore <= 0 && lexical <= 0) {
        continue;
      }
      const score = vectorScore * 0.65 + lexical * 0.6;
      hits.push({
        lorebookId: book.id,
        entry,
        score,
        cosine,
        lexical,
      });
    }
  }

  hits.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score;
    }
    return a.entry.id < b.entry.id ? -1 : a.entry.id > b.entry.id ? 1 : 0;
  });
  return hits.slice(0, limit);
}
