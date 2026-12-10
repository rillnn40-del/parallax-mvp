import { existsSync, readFileSync, renameSync } from "node:fs";
import { basename } from "node:path";
import * as v from "valibot";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import { getCharacterById } from "../characters/service.ts";
import {
  type ResolvedSlotProvider,
  bufferToFloat32,
  float32ToBuffer,
} from "../memory/embeddings.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";
import {
  type BuildEnrichedLorebookResult,
  type EnrichedLoreEntryRecord,
  type EnrichedLoreIndexFile,
  EnrichedLoreIndexFileSchema,
  buildEnrichedLorebookIndex,
  computeLoreEntryContentHash as computeEnrichedContentHash,
  createEmptyEnrichedLoreIndex,
} from "./enriched-index.ts";
import {
  buildLoreEntryEmbeddingText,
  computeLoreEntryContentHash as computeRawContentHash,
  resolveEffectiveEmbeddingModelId,
} from "./index-store.ts";
import { getLorebookById } from "./service.ts";

const SQL_IN_CHUNK_SIZE = 500;
const MAX_EMBEDDING_DIM = 8_192;

interface EnrichedDbRow {
  readonly entry_id: string;
  readonly lorebook_id: string;
  readonly enriched_content_hash: string;
  readonly enriched_title: string;
  readonly aliases_json: string;
  readonly summary: string;
  readonly search_text: string;
  readonly index_model: string;
  readonly enriched_updated_at_ms: number;
  readonly embedding_source?: "raw" | "enriched";
  readonly embedding_model?: string | null;
  readonly embedding_dim?: number | null;
  readonly embedding_blob?: Buffer | null;
}

interface LiveEntrySourceRow {
  readonly id: string;
  readonly lorebook_id: string;
  readonly name: string;
  readonly keys_json: string;
  readonly secondary_keys_json: string;
  readonly content: string;
  readonly enabled: number;
  readonly constant: number;
}

interface ExistingEmbeddingMetaRow {
  readonly entry_id: string;
  readonly content_hash: string;
  readonly embedding_source: "raw" | "enriched";
  readonly embedding_model: string | null;
  readonly embedding_dim: number | null;
  readonly embedding_blob: Buffer | null;
  readonly enriched_content_hash: string | null;
}

interface LiveBookJoinRow {
  readonly id: string;
  readonly name: string;
  readonly character_name: string | null;
}

export interface LegacyImportResult {
  readonly imported: number;
  readonly skipped: number;
  readonly renamed: boolean;
}

export interface EnrichLorebookInDbResponse
  extends Omit<BuildEnrichedLorebookResult, "index"> {
  readonly lorebookId: string;
  readonly serverNowMs: number;
}

function parseStringArrayJson(raw: string): string[] {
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

function encodeValidEmbedding(
  embedding: EnrichedLoreEntryRecord["embedding"],
): {
  readonly model: string;
  readonly dim: number;
  readonly blob: Buffer;
} | null {
  if (!embedding) {
    return null;
  }
  const model = embedding.model.trim();
  if (
    model.length === 0 ||
    !Number.isInteger(embedding.dim) ||
    embedding.dim < 1 ||
    embedding.dim > MAX_EMBEDDING_DIM ||
    embedding.vector.length !== embedding.dim
  ) {
    return null;
  }
  const arr = new Float32Array(embedding.dim);
  for (let i = 0; i < embedding.dim; i += 1) {
    const value = embedding.vector[i]!;
    if (!Number.isFinite(value)) {
      return null;
    }
    arr[i] = value;
  }
  return { model, dim: embedding.dim, blob: float32ToBuffer(arr) };
}

function computeEntryHashes(
  bookName: string,
  boundCharName: string | null,
  row: LiveEntrySourceRow,
): { readonly rawHash: string; readonly enrichedHash: string } {
  const keys = parseStringArrayJson(row.keys_json);
  const secondaryKeys = parseStringArrayJson(row.secondary_keys_json);
  const rawHash = computeRawContentHash(
    buildLoreEntryEmbeddingText({
      bookName,
      entryName: row.name,
      keys,
      content: row.content,
      boundCharName,
    }),
  );
  const enrichedHash = computeEnrichedContentHash(
    bookName,
    { name: row.name, keys, secondaryKeys, content: row.content },
    boundCharName ?? undefined,
  );
  return { rawHash, enrichedHash };
}

/**
 * Loads enriched lorebook metadata (and optionally binary float32 embeddings)
 * for `lorebookIds` from the unified `lorebook_entry_embeddings` table.
 * Prompt compilation passes `includeEmbeddings: false` to avoid reading BLOBs
 * on turns that do not invoke `search_archive`.
 */
export function loadEnrichedLoreIndexFromDb(
  db: SqliteDb,
  lorebookIds: readonly string[],
  options?: { readonly includeEmbeddings?: boolean },
): EnrichedLoreIndexFile {
  if (lorebookIds.length === 0) {
    return createEmptyEnrichedLoreIndex();
  }
  const includeEmbeddings = options?.includeEmbeddings === true;
  const selectCols = includeEmbeddings
    ? `entry_id, lorebook_id, enriched_content_hash, enriched_title, aliases_json,
       summary, search_text, index_model, enriched_updated_at_ms,
       embedding_source, embedding_model, embedding_dim, embedding_blob`
    : `entry_id, lorebook_id, enriched_content_hash, enriched_title, aliases_json,
       summary, search_text, index_model, enriched_updated_at_ms`;

  const entries: Record<string, EnrichedLoreEntryRecord> = {};
  for (let offset = 0; offset < lorebookIds.length; offset += SQL_IN_CHUNK_SIZE) {
    const chunk = lorebookIds.slice(offset, offset + SQL_IN_CHUNK_SIZE);
    const placeholders = chunk.map(() => "?").join(", ");
    const rows = db
      .prepare(
        `SELECT ${selectCols}
         FROM lorebook_entry_embeddings
         WHERE lorebook_id IN (${placeholders})
           AND enriched_content_hash IS NOT NULL`,
      )
      .all(...chunk) as EnrichedDbRow[];

    for (const row of rows) {
      let embedding: EnrichedLoreEntryRecord["embedding"];
      if (
        includeEmbeddings &&
        row.embedding_source === "enriched" &&
        row.embedding_model &&
        row.embedding_dim !== null &&
        row.embedding_dim !== undefined &&
        row.embedding_blob
      ) {
        const vec = bufferToFloat32(row.embedding_blob);
        if (vec && vec.length === row.embedding_dim) {
          embedding = {
            model: row.embedding_model,
            dim: row.embedding_dim,
            vector: Array.from(vec),
          };
        }
      }
      entries[row.entry_id] = {
        entryId: row.entry_id,
        lorebookId: row.lorebook_id,
        contentHash: row.enriched_content_hash,
        title: row.enriched_title,
        aliases: parseStringArrayJson(row.aliases_json),
        summary: row.summary,
        searchText: row.search_text,
        indexModel: row.index_model,
        updatedAtMs: row.enriched_updated_at_ms,
        ...(embedding ? { embedding } : {}),
      };
    }
  }
  return { schemaVersion: 1, entries };
}

/**
 * Loads raw `Float32Array` enriched lorebook embeddings directly from SQLite
 * without round-tripping through boxed JavaScript `number[]` arrays.
 */
export function loadEnrichedLoreVectorsFromDb(
  db: SqliteDb,
  lorebookIds: readonly string[],
  expectedModel: string,
  expectedDim: number,
  options?: { readonly includeRaw?: boolean },
): Map<string, Float32Array> {
  const vectors = new Map<string, Float32Array>();
  const cleanModel = expectedModel.trim();
  if (
    lorebookIds.length === 0 ||
    cleanModel.length === 0 ||
    !Number.isInteger(expectedDim) ||
    expectedDim < 1
  ) {
    return vectors;
  }
  const sourceClause =
    options?.includeRaw === true
      ? "AND embedding_source IN ('enriched', 'raw')"
      : "AND embedding_source = 'enriched'";
  for (let offset = 0; offset < lorebookIds.length; offset += SQL_IN_CHUNK_SIZE) {
    const chunk = lorebookIds.slice(offset, offset + SQL_IN_CHUNK_SIZE);
    const placeholders = chunk.map(() => "?").join(", ");
    const rows = db
      .prepare(
        `SELECT entry_id, embedding_blob
         FROM lorebook_entry_embeddings
         WHERE lorebook_id IN (${placeholders})
           AND embedding_model = ?
           AND embedding_dim = ?
           AND embedding_blob IS NOT NULL
           ${sourceClause}`,
      )
      .all(...chunk, cleanModel, expectedDim) as Array<{
      readonly entry_id: string;
      readonly embedding_blob: Buffer;
    }>;
    for (const row of rows) {
      const vec = bufferToFloat32(row.embedding_blob);
      if (vec && vec.length === expectedDim) {
        vectors.set(row.entry_id, vec);
      }
    }
  }
  return vectors;
}

/**
 * Synchronously persists enriched entries for `lorebookId` into
 * `lorebook_entry_embeddings` inside a single `BEGIN IMMEDIATE` transaction,
 * fencing against mid-flight book deletion, concurrent entry edits, and
 * embedding-slot switches.
 */
export function saveEnrichedLorebookIndexToDb(
  db: SqliteDb,
  lorebookId: string,
  index: EnrichedLoreIndexFile,
  options: {
    readonly expectedEmbeddingModel?: string | null;
    readonly resolveCurrentEmbeddingModel?: () => string | null;
  },
): void {
  const now = Date.now();
  runImmediateTransaction(db, (conn) => {
    const book = conn
      .prepare(
        `SELECT l.id, l.name, c.name AS character_name
         FROM lorebooks l
         LEFT JOIN characters c ON c.id = l.character_id
         WHERE l.id = ?`,
      )
      .get(lorebookId) as LiveBookJoinRow | undefined;
    if (!book) {
      return;
    }

    const liveEntries = conn
      .prepare(
        `SELECT id, lorebook_id, name, keys_json, secondary_keys_json, content, enabled, constant
         FROM lorebook_entries
         WHERE lorebook_id = ?`,
      )
      .all(lorebookId) as LiveEntrySourceRow[];
    const existingRows = conn
      .prepare(
        `SELECT entry_id, content_hash, embedding_source, embedding_model,
                embedding_dim, embedding_blob, enriched_content_hash
         FROM lorebook_entry_embeddings
         WHERE lorebook_id = ?`,
      )
      .all(lorebookId) as ExistingEmbeddingMetaRow[];
    const existingMap = new Map(existingRows.map((row) => [row.entry_id, row]));

    const modelChangedMidFlight =
      options.resolveCurrentEmbeddingModel !== undefined &&
      options.resolveCurrentEmbeddingModel() !==
        (options.expectedEmbeddingModel ?? null);

    const deleteRow = conn.prepare(
      "DELETE FROM lorebook_entry_embeddings WHERE entry_id = ?",
    );
    const upsertRow = conn.prepare(
      `INSERT INTO lorebook_entry_embeddings (
         entry_id, lorebook_id, content_hash, embedding_source,
         embedding_model, embedding_dim, embedding_blob,
         enriched_content_hash, enriched_title, aliases_json,
         summary, search_text, index_model, enriched_updated_at_ms,
         updated_at_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(entry_id) DO UPDATE SET
         lorebook_id = excluded.lorebook_id,
         content_hash = excluded.content_hash,
         embedding_source = excluded.embedding_source,
         embedding_model = excluded.embedding_model,
         embedding_dim = excluded.embedding_dim,
         embedding_blob = excluded.embedding_blob,
         enriched_content_hash = excluded.enriched_content_hash,
         enriched_title = excluded.enriched_title,
         aliases_json = excluded.aliases_json,
         summary = excluded.summary,
         search_text = excluded.search_text,
         index_model = excluded.index_model,
         enriched_updated_at_ms = excluded.enriched_updated_at_ms,
         updated_at_ms = excluded.updated_at_ms`,
    );

    for (const entry of liveEntries) {
      if (entry.enabled !== 1 || entry.content.trim().length === 0) {
        if (existingMap.has(entry.id)) {
          deleteRow.run(entry.id);
        }
        continue;
      }
      const rec = index.entries[entry.id];
      if (!rec || rec.lorebookId !== lorebookId) {
        continue;
      }
      const { rawHash, enrichedHash } = computeEntryHashes(
        book.name,
        book.character_name,
        entry,
      );
      if (rec.contentHash !== enrichedHash) {
        // Entry was edited while LLM/embedding HTTP work was in flight; skip stale write.
        continue;
      }

      const existing = existingMap.get(entry.id);
      const encoded = modelChangedMidFlight ? null : encodeValidEmbedding(rec.embedding);
      let embeddingSource: "raw" | "enriched" = "raw";
      let embeddingModel: string | null = null;
      let embeddingDim: number | null = null;
      let embeddingBlob: Buffer | null = null;

      if (encoded) {
        embeddingSource = "enriched";
        embeddingModel = encoded.model;
        embeddingDim = encoded.dim;
        embeddingBlob = encoded.blob;
      } else if (
        // Keep hash-matching raw/enriched blobs on metadata-only enrich, model switches,
        // or transient embedding failures; edited entries fail both hash checks and clear to NULL.
        existing &&
        existing.embedding_model !== null &&
        existing.embedding_dim !== null &&
        existing.embedding_blob !== null &&
        ((existing.embedding_source === "enriched" &&
          existing.enriched_content_hash === enrichedHash) ||
          (existing.embedding_source === "raw" && existing.content_hash === rawHash))
      ) {
        embeddingSource = existing.embedding_source;
        embeddingModel = existing.embedding_model;
        embeddingDim = existing.embedding_dim;
        embeddingBlob = existing.embedding_blob;
      }

      upsertRow.run(
        entry.id,
        lorebookId,
        rawHash,
        embeddingSource,
        embeddingModel,
        embeddingDim,
        embeddingBlob,
        rec.contentHash,
        rec.title,
        JSON.stringify(rec.aliases),
        rec.summary,
        rec.searchText,
        rec.indexModel,
        rec.updatedAtMs,
        now,
      );
    }
  });
}

/**
 * Incrementally enriches aliases/summaries and (optionally) rewritten-feature
 * float32 embeddings for a single lorebook, storing the unified result in SQLite.
 * All outbound network calls complete strictly outside `BEGIN IMMEDIATE`.
 */
export async function enrichLorebookIndexInDb(args: {
  readonly db: SqliteDb;
  readonly lorebookId: string;
  readonly textProvider: {
    readonly provider: ProviderSecretRecord;
    readonly modelId: string;
  } | null;
  readonly embeddingProvider: ResolvedSlotProvider | null;
  readonly resolveCurrentEmbeddingProvider?: () => ResolvedSlotProvider | null;
  readonly force?: boolean;
  readonly signal?: AbortSignal;
  readonly onProgress?: (done: number, total: number, title: string) => void;
  readonly onEmbeddingProgress?: (done: number, total: number) => void;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}): Promise<EnrichLorebookInDbResponse> {
  const book = getLorebookById(args.db, args.lorebookId);
  if (!book) {
    throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
  }
  const charName = book.characterId
    ? getCharacterById(args.db, book.characterId)?.name
    : undefined;
  const effectiveEmbeddingModel = resolveEffectiveEmbeddingModelId(
    args.embeddingProvider,
  );
  const activeEmbeddingProvider =
    effectiveEmbeddingModel !== null ? args.embeddingProvider : null;

  const existingIndex = loadEnrichedLoreIndexFromDb(args.db, [book.id], {
    includeEmbeddings: true,
  });
  const result = await buildEnrichedLorebookIndex(
    {
      textProvider: args.textProvider,
      embeddingProvider: activeEmbeddingProvider,
      fetchImpl: args.fetchImpl,
      lookupFn: args.lookupFn,
    },
    {
      book,
      existingIndex,
      charName,
      force: args.force === true,
      signal: args.signal,
      onProgress: args.onProgress,
      onEmbeddingProgress: args.onEmbeddingProgress,
    },
  );
  if (!args.signal?.aborted) {
    saveEnrichedLorebookIndexToDb(args.db, book.id, result.index, {
      expectedEmbeddingModel: effectiveEmbeddingModel,
      ...(args.resolveCurrentEmbeddingProvider
        ? {
            resolveCurrentEmbeddingModel: () =>
              resolveEffectiveEmbeddingModelId(
                args.resolveCurrentEmbeddingProvider!(),
              ),
          }
        : {}),
    });
  }
  return {
    lorebookId: book.id,
    total: result.total,
    enriched: result.enriched,
    reused: result.reused,
    failed: result.failed,
    embedded: result.embedded,
    indexModel: result.indexModel,
    embeddingModel: effectiveEmbeddingModel,
    serverNowMs: Date.now(),
  };
}

/**
 * Performs a one-time idempotent startup import from the retired plain-JSON
 * `lore-enriched-index.json` cache into `lorebook_entry_embeddings`, skipping
 * orphaned, disabled, stale-hash, and already-enriched rows. Corrupt files are
 * left untouched on disk so no data is silently discarded.
 */
export function importLegacyEnrichedLoreIndexIfPresent(
  db: SqliteDb,
  filePath: string,
): LegacyImportResult {
  if (!existsSync(filePath)) {
    return { imported: 0, skipped: 0, renamed: false };
  }
  const fileLabel = basename(filePath);
  let parsedIndex: EnrichedLoreIndexFile;
  try {
    const raw = readFileSync(filePath, "utf8");
    const validated = v.safeParse(EnrichedLoreIndexFileSchema, JSON.parse(raw));
    if (!validated.success) {
      process.stderr.write(
        `${JSON.stringify({ component: "lorebook-index", event: "legacy_enriched_invalid", file: fileLabel })}\n`,
      );
      return { imported: 0, skipped: 0, renamed: false };
    }
    parsedIndex = validated.output;
  } catch {
    process.stderr.write(
      `${JSON.stringify({ component: "lorebook-index", event: "legacy_enriched_unreadable", file: fileLabel })}\n`,
    );
    return { imported: 0, skipped: 0, renamed: false };
  }

  const records = Object.values(parsedIndex.entries);
  let imported = 0;
  let skipped = 0;
  const now = Date.now();

  runImmediateTransaction(db, (conn) => {
    const books = conn
      .prepare(
        `SELECT l.id, l.name, c.name AS character_name
         FROM lorebooks l
         LEFT JOIN characters c ON c.id = l.character_id`,
      )
      .all() as LiveBookJoinRow[];
    const bookMap = new Map(books.map((b) => [b.id, b]));

    const liveEntries = conn
      .prepare(
        `SELECT id, lorebook_id, name, keys_json, secondary_keys_json, content, enabled, constant
         FROM lorebook_entries`,
      )
      .all() as LiveEntrySourceRow[];
    const entryMap = new Map(liveEntries.map((e) => [e.id, e]));

    const alreadyEnriched = new Set(
      (
        conn
          .prepare(
            `SELECT entry_id
             FROM lorebook_entry_embeddings
             WHERE enriched_content_hash IS NOT NULL`,
          )
          .all() as Array<{ entry_id: string }>
      ).map((r) => r.entry_id),
    );

    const upsertRow = conn.prepare(
      `INSERT INTO lorebook_entry_embeddings (
         entry_id, lorebook_id, content_hash, embedding_source,
         embedding_model, embedding_dim, embedding_blob,
         enriched_content_hash, enriched_title, aliases_json,
         summary, search_text, index_model, enriched_updated_at_ms,
         updated_at_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(entry_id) DO UPDATE SET
         content_hash = excluded.content_hash,
         embedding_source = excluded.embedding_source,
         embedding_model = excluded.embedding_model,
         embedding_dim = excluded.embedding_dim,
         embedding_blob = excluded.embedding_blob,
         enriched_content_hash = excluded.enriched_content_hash,
         enriched_title = excluded.enriched_title,
         aliases_json = excluded.aliases_json,
         summary = excluded.summary,
         search_text = excluded.search_text,
         index_model = excluded.index_model,
         enriched_updated_at_ms = excluded.enriched_updated_at_ms,
         updated_at_ms = excluded.updated_at_ms`,
    );

    for (const rec of records) {
      const entry = entryMap.get(rec.entryId);
      const book = entry ? bookMap.get(entry.lorebook_id) : undefined;
      if (
        !entry ||
        !book ||
        entry.lorebook_id !== rec.lorebookId ||
        entry.enabled !== 1 ||
        entry.content.trim().length === 0 ||
        alreadyEnriched.has(entry.id)
      ) {
        skipped += 1;
        continue;
      }
      const { rawHash, enrichedHash } = computeEntryHashes(
        book.name,
        book.character_name,
        entry,
      );
      if (rec.contentHash !== enrichedHash) {
        skipped += 1;
        continue;
      }
      const encoded = encodeValidEmbedding(rec.embedding);
      upsertRow.run(
        entry.id,
        entry.lorebook_id,
        rawHash,
        encoded ? "enriched" : "raw",
        encoded ? encoded.model : null,
        encoded ? encoded.dim : null,
        encoded ? encoded.blob : null,
        rec.contentHash,
        rec.title,
        JSON.stringify(rec.aliases),
        rec.summary,
        rec.searchText,
        rec.indexModel,
        rec.updatedAtMs,
        now,
      );
      alreadyEnriched.add(entry.id);
      imported += 1;
    }
  });

  let renamed = false;
  try {
    renameSync(filePath, `${filePath}.migrated`);
    renamed = true;
  } catch {
    process.stderr.write(
      `${JSON.stringify({ component: "lorebook-index", event: "legacy_enriched_rename_failed", file: fileLabel })}\n`,
    );
  }
  process.stderr.write(
    `[parallax-server] info: ${JSON.stringify({ component: "lorebook-index", event: "legacy_enriched_imported", file: fileLabel, imported, skipped, renamed })}\n`,
  );
  return { imported, skipped, renamed };
}
