import { createHash } from "node:crypto";
import {
  type LorebookIndexJobKind,
  type LorebookIndexJobStatus,
  type LorebookIndexJobTrigger,
  type LorebookReindexResponse,
  LorebookReindexResponseSchema,
} from "@parallax/shared";
import * as v from "valibot";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import type { TaskTracker } from "../../lib/task-tracker.ts";
import {
  EMBEDDING_BATCH_SIZE,
  type ResolvedSlotProvider,
  float32ToBuffer,
  requestEmbeddingsBatch,
} from "../memory/embeddings.ts";
import { FAUX_EMBED_MODEL } from "../providers/service.ts";
import { computeLoreEntryContentHash as computeEnrichedLoreEntryContentHash } from "./enriched-index.ts";
import {
  type CompleteLorebookIndexJobInput,
  type UpdateLorebookIndexJobPatch,
  createLorebookIndexTracker,
  upgradeLorebookIndexTrigger,
} from "./index-status.ts";

export const LORE_EMBEDDING_BODY_MAX_CHARS = 800;
const MAX_EMBEDDING_DIM = 8_192;
const SQL_IN_CHUNK_SIZE = 500;
const CHAR_MACRO_RE = /\{\{char\}\}/gi;

export interface LorebookIndexDeps {
  readonly db: SqliteDb;
  readonly resolveEmbeddingProvider: () => ResolvedSlotProvider | null;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly taskTracker?: TaskTracker;
  readonly shutdownSignal?: AbortSignal;
}

export interface ReindexLorebookOptions {
  readonly signal?: AbortSignal;
  readonly maxRetries?: number;
  readonly retryDelayMs?: number;
  readonly onProgress?: (progress: {
    readonly phase: "embedding";
    readonly done: number;
    readonly total: number;
  }) => void;
}

export interface LorebookEmbeddingRow {
  readonly entry_id: string;
  readonly lorebook_id: string;
  readonly content_hash: string;
  readonly embedding_model: string;
  readonly embedding_dim: number;
  readonly embedding_blob: Buffer;
  readonly updated_at_ms: number;
}

interface BookMetaRow {
  readonly id: string;
  readonly name: string;
  readonly character_id: string | null;
}

interface EntrySourceRow {
  readonly id: string;
  readonly name: string;
  readonly keys_json: string;
  readonly secondary_keys_json: string;
  readonly content: string;
  readonly enabled: number;
}

interface ExistingHashRow {
  readonly entry_id: string;
  readonly content_hash: string;
  readonly embedding_source: "raw" | "enriched";
  readonly embedding_model: string | null;
  readonly embedding_dim: number | null;
  readonly enriched_content_hash: string | null;
}

function parseKeysJson(raw: string): string[] {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .filter((item): item is string => typeof item === "string")
      .map((item) => item.trim())
      .filter((item) => item.length > 0);
  } catch {
    return [];
  }
}

function sliceLeadingCodePoints(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  const chars = Array.from(text);
  return chars.length <= maxChars ? text : chars.slice(0, maxChars).join("");
}

function substituteBoundCharOnly(
  raw: string,
  boundCharName: string | null,
): string {
  if (!boundCharName) {
    return raw;
  }
  return raw.replace(CHAR_MACRO_RE, () => boundCharName);
}

/**
 * Formats an entry's contextual embedding input:
 * `${book.name} | ${entry.name} | ${keys.join(", ")}\n${bodyFirst800Chars}`.
 * Expands `{{char}}` strictly for character-bound books and never substitutes
 * session-scoped `{{user}}` or nondeterministic `{{random}}` macros.
 */
export function buildLoreEntryEmbeddingText(params: {
  readonly bookName: string;
  readonly entryName: string;
  readonly keys: readonly string[];
  readonly content: string;
  readonly boundCharName: string | null;
}): string {
  const charName =
    params.boundCharName && params.boundCharName.trim().length > 0
      ? params.boundCharName.trim()
      : null;
  const bookLabel = substituteBoundCharOnly(params.bookName.trim(), charName);
  const entryLabel = substituteBoundCharOnly(params.entryName.trim(), charName);
  const keysLabel = params.keys
    .map((key) => substituteBoundCharOnly(key.trim(), charName))
    .filter((key) => key.length > 0)
    .join(", ");
  const expandedBody = substituteBoundCharOnly(params.content.trim(), charName);
  const bodySlice = sliceLeadingCodePoints(
    expandedBody,
    LORE_EMBEDDING_BODY_MAX_CHARS,
  );
  return `${bookLabel} | ${entryLabel} | ${keysLabel}\n${bodySlice}`;
}

export function computeLoreEntryContentHash(embeddingText: string): string {
  return createHash("sha256").update(embeddingText, "utf8").digest("hex");
}

export function resolveEffectiveEmbeddingModelId(
  resolved: ResolvedSlotProvider | null,
): string | null {
  if (!resolved) {
    return null;
  }
  const { kind } = resolved.provider;
  if (kind === "faux") {
    return resolved.modelId.trim() || FAUX_EMBED_MODEL;
  }
  if (kind !== "openai-compatible" && kind !== "google") {
    return null;
  }
  if (resolved.provider.baseUrl.trim().length === 0) {
    return null;
  }
  const raw = resolved.modelId.trim() || resolved.provider.defaultModel.trim();
  if (!raw) {
    return null;
  }
  return kind === "google" ? raw.replace(/^models\//, "") : raw;
}

function readBoundCharacterName(
  db: SqliteDb,
  characterId: string | null,
): string | null {
  if (!characterId) {
    return null;
  }
  const row = db
    .prepare("SELECT name FROM characters WHERE id = ?")
    .get(characterId) as { name: string } | undefined;
  return row ? row.name : null;
}

function loadBookMeta(db: SqliteDb, lorebookId: string): BookMetaRow | null {
  const row = db
    .prepare("SELECT id, name, character_id FROM lorebooks WHERE id = ?")
    .get(lorebookId) as BookMetaRow | undefined;
  return row ?? null;
}

export function hasIndexedLorebookEntryEmbeddings(
  db: SqliteDb,
  entryIds: readonly string[],
  embeddingModel: string,
): boolean {
  if (entryIds.length === 0 || embeddingModel.length === 0) {
    return false;
  }
  for (let offset = 0; offset < entryIds.length; offset += SQL_IN_CHUNK_SIZE) {
    const chunk = entryIds.slice(offset, offset + SQL_IN_CHUNK_SIZE);
    const placeholders = chunk.map(() => "?").join(", ");
    const row = db
      .prepare(
        `SELECT 1 AS ok
         FROM lorebook_entry_embeddings
         WHERE entry_id IN (${placeholders})
           AND embedding_model = ?
           AND embedding_blob IS NOT NULL
         LIMIT 1`,
      )
      .get(...chunk, embeddingModel) as { ok: number } | undefined;
    if (row?.ok === 1) {
      return true;
    }
  }
  return false;
}

/**
 * Loads matching same-model embeddings for fallback hybrid search.
 * Under migration 0011's single-row single-vector storage, both `raw` and
 * `enriched` vectors are intentionally eligible so enriched books retain
 * SQLite vector recall (`reindexLorebook` preserves unchanged `enriched` rows).
 */
export function loadLorebookEmbeddingRows(
  db: SqliteDb,
  lorebookIds: readonly string[],
  embeddingModel: string,
  embeddingDim: number,
): LorebookEmbeddingRow[] {
  if (
    lorebookIds.length === 0 ||
    embeddingModel.length === 0 ||
    !Number.isInteger(embeddingDim) ||
    embeddingDim < 1
  ) {
    return [];
  }
  const rows: LorebookEmbeddingRow[] = [];
  for (let offset = 0; offset < lorebookIds.length; offset += SQL_IN_CHUNK_SIZE) {
    const chunk = lorebookIds.slice(offset, offset + SQL_IN_CHUNK_SIZE);
    const placeholders = chunk.map(() => "?").join(", ");
    const part = db
      .prepare(
        `SELECT entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms
         FROM lorebook_entry_embeddings
         WHERE lorebook_id IN (${placeholders})
           AND embedding_model = ?
           AND embedding_dim = ?
           AND embedding_blob IS NOT NULL`,
      )
      .all(...chunk, embeddingModel, embeddingDim) as LorebookEmbeddingRow[];
    for (const row of part) {
      rows.push(row);
    }
  }
  return rows;
}

/**
 * Incrementally indexes a lorebook's enabled non-empty entries into
 * `lorebook_entry_embeddings` in chunks of `EMBEDDING_BATCH_SIZE = 16`.
 * Keeps every write transaction strictly synchronous and free of network I/O,
 * re-checks `content_hash` before upsert to avoid TOCTOU races, and deletes
 * stale vector rows immediately whenever remote re-embedding fails (non-abort).
 */
export async function reindexLorebook(
  deps: LorebookIndexDeps,
  lorebookId: string,
  options?: ReindexLorebookOptions,
): Promise<LorebookReindexResponse> {
  const signal = options?.signal;
  const book = loadBookMeta(deps.db, lorebookId);
  if (!book) {
    throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
  }

  const boundCharName = readBoundCharacterName(deps.db, book.character_id);
  const allEntries = deps.db
    .prepare(
      `SELECT id, name, keys_json, secondary_keys_json, content, enabled
       FROM lorebook_entries
       WHERE lorebook_id = ?
       ORDER BY insertion_order ASC, created_at_ms ASC, id ASC`,
    )
    .all(lorebookId) as EntrySourceRow[];

  const existingRows = deps.db
    .prepare(
      `SELECT entry_id, content_hash, embedding_source, embedding_model, embedding_dim, enriched_content_hash
       FROM lorebook_entry_embeddings
       WHERE lorebook_id = ?`,
    )
    .all(lorebookId) as ExistingHashRow[];
  const existingMap = new Map(existingRows.map((row) => [row.entry_id, row]));

  const inactiveIds: string[] = [];
  const prepared: Array<{
    readonly entryId: string;
    readonly text: string;
    readonly contentHash: string;
    readonly enrichedContentHash: string;
  }> = [];

  for (const entry of allEntries) {
    if (entry.enabled !== 1 || entry.content.trim().length === 0) {
      if (existingMap.has(entry.id)) {
        inactiveIds.push(entry.id);
      }
      continue;
    }
    const keys = parseKeysJson(entry.keys_json);
    const secondaryKeys = parseKeysJson(entry.secondary_keys_json);
    const text = buildLoreEntryEmbeddingText({
      bookName: book.name,
      entryName: entry.name,
      keys,
      content: entry.content,
      boundCharName,
    });
    prepared.push({
      entryId: entry.id,
      text,
      contentHash: computeLoreEntryContentHash(text),
      enrichedContentHash: computeEnrichedLoreEntryContentHash(
        book.name,
        { name: entry.name, keys, secondaryKeys, content: entry.content },
        boundCharName ?? undefined,
      ),
    });
  }

  const total = prepared.length;
  const resolved = deps.resolveEmbeddingProvider();
  const activeModel = resolveEffectiveEmbeddingModelId(resolved);

  const staleWhenUnbound: string[] = [];
  if (!resolved || !activeModel) {
    for (const item of prepared) {
      const existing = existingMap.get(item.entryId);
      const enrichedFresh =
        existing !== undefined &&
        existing.enriched_content_hash === item.enrichedContentHash;
      if (existing && existing.content_hash !== item.contentHash && !enrichedFresh) {
        staleWhenUnbound.push(item.entryId);
      }
    }
  }

  const immediateDeletes = [...inactiveIds, ...staleWhenUnbound];
  if (immediateDeletes.length > 0 && !signal?.aborted) {
    runImmediateTransaction(deps.db, (conn) => {
      const delStmt = conn.prepare(
        "DELETE FROM lorebook_entry_embeddings WHERE entry_id = ?",
      );
      for (const entryId of immediateDeletes) {
        delStmt.run(entryId);
      }
    });
  }

  if (!resolved || !activeModel) {
    return v.parse(LorebookReindexResponseSchema, {
      total,
      embedded: 0,
      skipped: 0,
      failed: total,
      model: null,
      serverNowMs: Date.now(),
    });
  }

  let skipped = 0;
  const toEmbed: typeof prepared = [];
  for (const item of prepared) {
    const existing = existingMap.get(item.entryId);
    if (
      existing &&
      existing.embedding_model === activeModel &&
      existing.embedding_dim !== null &&
      (existing.content_hash === item.contentHash ||
        (existing.embedding_source === "enriched" &&
          existing.enriched_content_hash === item.enrichedContentHash))
    ) {
      skipped += 1;
    } else {
      toEmbed.push(item);
    }
  }

  let embedded = 0;
  let failed = 0;

  if (toEmbed.length > 0 && !signal?.aborted) {
    options?.onProgress?.({
      phase: "embedding",
      done: skipped,
      total,
    });
  }

  for (let offset = 0; offset < toEmbed.length; offset += EMBEDDING_BATCH_SIZE) {
    if (signal?.aborted) {
      break;
    }
    const batch = toEmbed.slice(offset, offset + EMBEDDING_BATCH_SIZE);
    const batchResult = await requestEmbeddingsBatch(
      batch.map((item) => item.text),
      resolved,
      {
        fetchImpl: deps.fetchImpl,
        lookupFn: deps.lookupFn,
        signal,
        taskType: "RETRIEVAL_DOCUMENT",
        maxRetries: options?.maxRetries,
        retryDelayMs: options?.retryDelayMs,
      },
    );

    if (batchResult.aborted || signal?.aborted) {
      break;
    }

    const now = Date.now();
    let modelChangedMidFlight = false;
    runImmediateTransaction(deps.db, (conn) => {
      // Fence against concurrent embedding-slot switches while the HTTP batch was in flight.
      const currentActiveModel = resolveEffectiveEmbeddingModelId(
        deps.resolveEmbeddingProvider(),
      );
      if (currentActiveModel !== activeModel) {
        modelChangedMidFlight = true;
        return;
      }
      const latestBook = loadBookMeta(conn, lorebookId);
      if (!latestBook) {
        return;
      }
      const latestCharName = readBoundCharacterName(
        conn,
        latestBook.character_id,
      );
      const selectEntry = conn.prepare(
        `SELECT id, name, keys_json, secondary_keys_json, content, enabled
         FROM lorebook_entries
         WHERE id = ? AND lorebook_id = ?`,
      );
      const deleteVec = conn.prepare(
        "DELETE FROM lorebook_entry_embeddings WHERE entry_id = ?",
      );
      const clearEmbeddingKeepFreshEnriched = conn.prepare(
        `UPDATE lorebook_entry_embeddings
         SET embedding_source = 'raw',
             embedding_model = NULL,
             embedding_dim = NULL,
             embedding_blob = NULL,
             updated_at_ms = ?
         WHERE entry_id = ? AND enriched_content_hash = ?`,
      );
      const upsertVec = conn.prepare(
        `INSERT INTO lorebook_entry_embeddings (
           entry_id, lorebook_id, content_hash, embedding_source,
           embedding_model, embedding_dim, embedding_blob, updated_at_ms
         ) VALUES (?, ?, ?, 'raw', ?, ?, ?, ?)
         ON CONFLICT(entry_id) DO UPDATE SET
           lorebook_id = excluded.lorebook_id,
           content_hash = excluded.content_hash,
           embedding_source = 'raw',
           embedding_model = excluded.embedding_model,
           embedding_dim = excluded.embedding_dim,
           embedding_blob = excluded.embedding_blob,
           enriched_content_hash = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.enriched_content_hash
             ELSE NULL
           END,
           enriched_title = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.enriched_title
             ELSE NULL
           END,
           aliases_json = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.aliases_json
             ELSE NULL
           END,
           summary = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.summary
             ELSE NULL
           END,
           search_text = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.search_text
             ELSE NULL
           END,
           index_model = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.index_model
             ELSE NULL
           END,
           enriched_updated_at_ms = CASE
             WHEN lorebook_entry_embeddings.enriched_content_hash = ? THEN lorebook_entry_embeddings.enriched_updated_at_ms
             ELSE NULL
           END,
           updated_at_ms = excluded.updated_at_ms`,
      );

      for (let i = 0; i < batch.length; i += 1) {
        const item = batch[i]!;
        const current = selectEntry.get(item.entryId, lorebookId) as
          | EntrySourceRow
          | undefined;
        if (!current || current.enabled !== 1 || current.content.trim().length === 0) {
          deleteVec.run(item.entryId);
          continue;
        }
        const currentText = buildLoreEntryEmbeddingText({
          bookName: latestBook.name,
          entryName: current.name,
          keys: parseKeysJson(current.keys_json),
          content: current.content,
          boundCharName: latestCharName,
        });
        const currentHash = computeLoreEntryContentHash(currentText);
        if (currentHash !== item.contentHash) {
          // A newer concurrent edit landed while this batch was in flight; skip stale write.
          continue;
        }

        const vectorResult = batchResult.results[i] ?? null;
        if (
          vectorResult !== null &&
          Number.isInteger(vectorResult.dim) &&
          vectorResult.dim >= 1 &&
          vectorResult.dim <= MAX_EMBEDDING_DIM &&
          vectorResult.vector.length === vectorResult.dim
        ) {
          upsertVec.run(
            item.entryId,
            lorebookId,
            item.contentHash,
            activeModel,
            vectorResult.dim,
            float32ToBuffer(vectorResult.vector),
            now,
            item.enrichedContentHash,
            item.enrichedContentHash,
            item.enrichedContentHash,
            item.enrichedContentHash,
            item.enrichedContentHash,
            item.enrichedContentHash,
            item.enrichedContentHash,
          );
          embedded += 1;
        } else {
          // Clear outdated embedding immediately; drop the whole row unless enriched metadata matches.
          const kept = clearEmbeddingKeepFreshEnriched.run(
            now,
            item.entryId,
            item.enrichedContentHash,
          );
          if (kept.changes === 0) {
            deleteVec.run(item.entryId);
          }
          failed += 1;
        }
      }
    });
    if (modelChangedMidFlight) {
      break;
    }
    options?.onProgress?.({
      phase: "embedding",
      done: Math.min(total, skipped + embedded + failed),
      total,
    });
  }

  return v.parse(LorebookReindexResponseSchema, {
    total,
    embedded,
    skipped,
    failed,
    model: activeModel,
    serverNowMs: Date.now(),
  });
}

export interface LorebookIndexProgressReporter {
  readonly update: (patch: UpdateLorebookIndexJobPatch) => void;
  readonly complete: (summary: CompleteLorebookIndexJobInput) => void;
}

export interface TrackExclusiveJobOptions {
  readonly kind: LorebookIndexJobKind;
  readonly trigger: LorebookIndexJobTrigger;
}

export interface LorebookIndexWarmer {
  readonly enqueue: (
    lorebookId: string,
    trigger?: LorebookIndexJobTrigger,
  ) => void;
  readonly runExclusive: <T>(
    lorebookId: string,
    taskName: string,
    fn: (
      signal: AbortSignal | undefined,
      report: LorebookIndexProgressReporter,
    ) => Promise<T>,
    callerSignal?: AbortSignal,
    track?: TrackExclusiveJobOptions,
  ) => Promise<T>;
  readonly runSerializedReindex: (
    lorebookId: string,
    callerSignal?: AbortSignal,
    trigger?: LorebookIndexJobTrigger,
  ) => Promise<LorebookReindexResponse>;
  readonly clearLorebook: (lorebookId: string) => void;
  readonly getIndexStatus: () => LorebookIndexJobStatus[];
}

const NOOP_PROGRESS_REPORTER: LorebookIndexProgressReporter = {
  update() {},
  complete() {},
};

function readErrorCode(err: unknown): string {
  if (err instanceof AppError) {
    return err.code;
  }
  if (err instanceof Error && err.name.trim().length > 0) {
    return err.name;
  }
  return "INDEX_FAILED";
}

function linkAbortSignals(
  a?: AbortSignal,
  b?: AbortSignal,
): AbortSignal | undefined {
  if (a && b) {
    return AbortSignal.any([a, b]);
  }
  return a ?? b;
}

/**
 * Coalescing post-commit async pre-warmer bound to `TaskTracker` and server
 * `shutdownSignal`. At most one reindex job runs per lorebook at a time; burst
 * writes during editing collapse into a single trailing incremental pass, and
 * explicit manual reindex calls serialize behind any active pass for the same book.
 */
export function createLorebookIndexWarmer(
  deps: LorebookIndexDeps,
): LorebookIndexWarmer {
  const inFlight = new Map<string, Promise<unknown>>();
  const pendingTriggers = new Map<string, LorebookIndexJobTrigger>();
  const tracker = createLorebookIndexTracker();

  const readBookName = (lorebookId: string): string =>
    loadBookMeta(deps.db, lorebookId)?.name ?? "未命名世界书";

  const enqueue = (
    lorebookId: string,
    trigger: LorebookIndexJobTrigger = "background",
  ): void => {
    if (!lorebookId || deps.shutdownSignal?.aborted) {
      return;
    }
    if (inFlight.has(lorebookId)) {
      pendingTriggers.set(
        lorebookId,
        upgradeLorebookIndexTrigger(pendingTriggers.get(lorebookId), trigger),
      );
      return;
    }

    let nextTrigger: LorebookIndexJobTrigger | undefined = trigger;
    let currentJobId: number | null = tracker.begin({
      lorebookId,
      bookName: readBookName(lorebookId),
      kind: "vector",
      trigger,
      phase: "queued",
    });

    let job: Promise<void> | undefined;
    job = (async () => {
      try {
        while (nextTrigger !== undefined && !deps.shutdownSignal?.aborted) {
          const runTrigger = nextTrigger;
          nextTrigger = undefined;
          const jobId =
            currentJobId ??
            tracker.begin({
              lorebookId,
              bookName: readBookName(lorebookId),
              kind: "vector",
              trigger: runTrigger,
              phase: "embedding",
            });
          currentJobId = null;
          tracker.update(jobId, {
            bookName: readBookName(lorebookId),
            phase: "embedding",
          });
          try {
            const result = await reindexLorebook(deps, lorebookId, {
              signal: deps.shutdownSignal,
              onProgress: (progress) => {
                tracker.update(jobId, progress);
              },
            });
            if (deps.shutdownSignal?.aborted) {
              tracker.discard(jobId);
            } else {
              tracker.complete(jobId, {
                total: result.total,
                embedded: result.embedded,
                reused: result.skipped,
                failed: result.failed,
                hasEmbeddingModel: result.model !== null,
              });
            }
          } catch (err) {
            if (err instanceof AppError && err.code === "LOREBOOK_NOT_FOUND") {
              pendingTriggers.delete(lorebookId);
              tracker.clearLorebook(lorebookId);
              break;
            }
            if (deps.shutdownSignal?.aborted) {
              tracker.discard(jobId);
            } else {
              const code = readErrorCode(err);
              tracker.fail(jobId, code);
              process.stderr.write(
                `${JSON.stringify({ component: "lorebook-index", event: "warm_failed", lorebookId, code })}\n`,
              );
            }
          }
          const queuedTrigger = pendingTriggers.get(lorebookId);
          if (queuedTrigger !== undefined && !deps.shutdownSignal?.aborted) {
            pendingTriggers.delete(lorebookId);
            nextTrigger = queuedTrigger;
          }
        }
      } finally {
        if (currentJobId !== null) {
          tracker.discard(currentJobId);
          currentJobId = null;
        }
        if (inFlight.get(lorebookId) === job) {
          inFlight.delete(lorebookId);
        }
      }
    })();

    inFlight.set(lorebookId, job);
    void deps.taskTracker?.track(`lorebook-index:${lorebookId}`, job);
  };

  const runExclusive = <T>(
    lorebookId: string,
    taskName: string,
    fn: (
      signal: AbortSignal | undefined,
      report: LorebookIndexProgressReporter,
    ) => Promise<T>,
    callerSignal?: AbortSignal,
    track?: TrackExclusiveJobOptions,
  ): Promise<T> => {
    const combinedSignal = linkAbortSignals(callerSignal, deps.shutdownSignal);
    const previous = inFlight.get(lorebookId);
    const jobId = track
      ? tracker.begin({
          lorebookId,
          bookName: readBookName(lorebookId),
          kind: track.kind,
          trigger: track.trigger,
          phase: previous
            ? "queued"
            : track.kind === "enrich"
              ? "enriching"
              : "embedding",
        })
      : null;
    let completedReported = false;
    const reporter: LorebookIndexProgressReporter =
      jobId === null
        ? NOOP_PROGRESS_REPORTER
        : {
            update: (patch) => {
              tracker.update(jobId, patch);
            },
            complete: (summary) => {
              completedReported = true;
              tracker.complete(jobId, summary);
            },
          };
    const job = (async (): Promise<T> => {
      try {
        if (previous) {
          await previous.catch(() => undefined);
        }
        if (!combinedSignal?.aborted) {
          pendingTriggers.delete(lorebookId);
          if (jobId !== null && track) {
            tracker.update(jobId, {
              bookName: readBookName(lorebookId),
              phase: track.kind === "enrich" ? "enriching" : "embedding",
            });
          }
        }
        const value = await fn(combinedSignal, reporter);
        if (jobId !== null) {
          if (combinedSignal?.aborted) {
            tracker.discard(jobId);
          } else if (!completedReported) {
            tracker.complete(jobId, { total: 0, hasEmbeddingModel: true });
          }
        }
        return value;
      } catch (err) {
        if (jobId !== null) {
          if (err instanceof AppError && err.code === "LOREBOOK_NOT_FOUND") {
            tracker.clearLorebook(lorebookId);
          } else if (combinedSignal?.aborted) {
            tracker.discard(jobId);
          } else {
            tracker.fail(jobId, readErrorCode(err));
          }
        }
        throw err;
      }
    })();
    const settled = job.then(
      () => undefined,
      () => undefined,
    );
    let wrapped: Promise<void> | undefined;
    wrapped = settled.finally(() => {
      if (inFlight.get(lorebookId) === wrapped) {
        inFlight.delete(lorebookId);
      }
      const queuedTrigger = pendingTriggers.get(lorebookId);
      if (queuedTrigger !== undefined && !deps.shutdownSignal?.aborted) {
        pendingTriggers.delete(lorebookId);
        enqueue(lorebookId, queuedTrigger);
      }
    });
    inFlight.set(lorebookId, wrapped);
    void deps.taskTracker?.track(`${taskName}:${lorebookId}`, wrapped);
    return job;
  };

  const runSerializedReindex = (
    lorebookId: string,
    callerSignal?: AbortSignal,
    trigger: LorebookIndexJobTrigger = "manual",
  ): Promise<LorebookReindexResponse> =>
    runExclusive(
      lorebookId,
      "lorebook-reindex",
      async (signal, report) => {
        const result = await reindexLorebook(deps, lorebookId, {
          signal,
          onProgress: (progress) => {
            report.update(progress);
          },
        });
        if (!signal?.aborted) {
          report.complete({
            total: result.total,
            embedded: result.embedded,
            reused: result.skipped,
            failed: result.failed,
            hasEmbeddingModel: result.model !== null,
          });
        }
        return result;
      },
      callerSignal,
      { kind: "vector", trigger },
    );

  return {
    enqueue,
    runExclusive,
    runSerializedReindex,
    clearLorebook: (lorebookId) => tracker.clearLorebook(lorebookId),
    getIndexStatus: () => tracker.snapshot(),
  };
}
