import {
  type EpistemicType,
  EpistemicTypeSchema,
  type MemoryCategory,
  type MemoryHolder,
  MemoryHoldersSchema,
  type MemoryItemDto,
} from "@parallax/shared";
import * as sqliteVec from "sqlite-vec";
import * as v from "valibot";
import type { SqliteDb } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import type { TaskTracker } from "../../lib/task-tracker.ts";
import { resolveSlotProvider } from "../providers/service.ts";
import {
  type EmbeddingResult,
  type ResolvedSlotProvider,
  float32ToBuffer,
} from "./embeddings.ts";

export interface MemoryServiceDeps {
  readonly db: SqliteDb;
  readonly resolveMemoryProvider?: () => ResolvedSlotProvider | null;
  readonly resolveEmbeddingProvider?: () => ResolvedSlotProvider | null;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly forceDisableVec?: boolean;
  readonly taskTracker?: TaskTracker;
  readonly shutdownSignal?: AbortSignal;
  readonly getQueuedExtractionCount?: (sessionId: string) => number;
}

export interface MemoryRow {
  id: string;
  session_id: string | null;
  character_id: string;
  source_node_id: string | null;
  is_global: number;
  category: MemoryCategory;
  content: string;
  salience: number;
  epistemic_type: EpistemicType;
  holders_json: string;
  is_loop_carryover: number;
  embedding_model: string | null;
  embedding_dim: number | null;
  embedding_blob: Buffer | null;
  version: number;
  created_at_ms: number;
  updated_at_ms: number;
}

export interface MemoryEdgeRow {
  id: string;
  session_id: string;
  source_memory_id: string;
  target_memory_id: string;
  relation: string;
  weight: number;
  created_at_node_id: string | null;
  created_at_ms: number;
}

export const SQL_IN_LIMIT = 900;

const VEC_LOADED_BY_DB = new WeakMap<SqliteDb, boolean>();
let lastWriteTimestampMs = 0;

export function nextWriteTimestampMs(): number {
  const now = Date.now();
  lastWriteTimestampMs =
    now > lastWriteTimestampMs ? now : lastWriteTimestampMs + 1;
  return lastWriteTimestampMs;
}

export function clampUnit(value: number, fallback: number): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  if (value < 0) {
    return 0;
  }
  if (value > 1) {
    return 1;
  }
  return value;
}

/**
 * Strictly parses a memory `holders` list (fail-closed).
 * - Omitted (`undefined`) defaults to shared visibility `["*"]`.
 * - Any present but invalid value (non-array, empty array, unknown holder)
 *   returns `null` so callers drop or reject the write instead of widening to `["*"]`.
 */
export function parseStrictMemoryHolders(raw: unknown): MemoryHolder[] | null {
  if (raw === undefined) {
    return ["*"];
  }
  const parsed = v.safeParse(MemoryHoldersSchema, raw);
  return parsed.success ? parsed.output : null;
}

export function normalizeMemoryHolders(
  holders: readonly MemoryHolder[] | undefined,
): MemoryHolder[] {
  const parsed = parseStrictMemoryHolders(holders);
  if (parsed === null) {
    throw new AppError(
      400,
      "INVALID_MEMORY_HOLDERS",
      "Invalid memory holders; refusing to widen visibility.",
    );
  }
  return parsed;
}

export function parseMemoryHoldersJson(
  raw: string | null | undefined,
): MemoryHolder[] {
  if (!raw || raw.trim().length === 0) {
    return ["*"];
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    const result = parseStrictMemoryHolders(parsed);
    // Fail closed to player-only visibility on corrupted non-empty DB payloads.
    return result ?? ["user"];
  } catch {
    return ["user"];
  }
}

export function parseEpistemicType(raw: string | null | undefined): EpistemicType {
  const result = v.safeParse(EpistemicTypeSchema, raw);
  return result.success ? result.output : "fact";
}

export function memoryRowToDto(
  row: MemoryRow,
  isSuperseded?: boolean,
): MemoryItemDto {
  return {
    id: row.id,
    sessionId: row.session_id,
    characterId: row.character_id,
    sourceNodeId: row.source_node_id,
    isGlobal: row.is_global === 1,
    category: row.category,
    content: row.content,
    salience: clampUnit(row.salience, 0.6),
    epistemicType: parseEpistemicType(row.epistemic_type),
    holders: parseMemoryHoldersJson(row.holders_json),
    isLoopCarryover: row.is_loop_carryover === 1,
    ...(isSuperseded !== undefined ? { isSuperseded } : {}),
    embeddingModel: row.embedding_model,
    embeddingDim: row.embedding_dim,
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

export function resolveEmbeddingSlot(
  deps: MemoryServiceDeps,
): ResolvedSlotProvider | null {
  if (deps.resolveEmbeddingProvider) {
    return deps.resolveEmbeddingProvider();
  }
  return resolveSlotProvider(deps.db, "embedding");
}

export function resolveMemorySlot(
  deps: MemoryServiceDeps,
): ResolvedSlotProvider | null {
  if (deps.resolveMemoryProvider) {
    return deps.resolveMemoryProvider();
  }
  return resolveSlotProvider(deps.db, "memory");
}

export function tryInitSqliteVec(
  db: SqliteDb,
  forceDisable = false,
): boolean {
  if (forceDisable) {
    return false;
  }
  const cached = VEC_LOADED_BY_DB.get(db);
  if (cached !== undefined) {
    return cached;
  }
  try {
    sqliteVec.load(db);
    db.prepare("SELECT vec_version() AS version").get();
    VEC_LOADED_BY_DB.set(db, true);
    return true;
  } catch {
    VEC_LOADED_BY_DB.set(db, false);
    return false;
  }
}

export function getVecTableDim(db: SqliteDb): number | null {
  const row = db
    .prepare(
      "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memories_vec'",
    )
    .get() as { sql: string | null } | undefined;
  if (!row || !row.sql) {
    return null;
  }
  const match = /embedding\s+float\[(\d+)\]/i.exec(row.sql);
  if (!match || !match[1]) {
    return null;
  }
  const parsed = Number.parseInt(match[1], 10);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : null;
}

/**
 * Ensures `memories_vec` exists with the requested float dimension.
 * Returns false (without throwing) if sqlite-vec is unavailable OR if `memories_vec`
 * already exists with a different dimension, allowing safe degradation to FTS5.
 */
export function ensureVecTable(
  db: SqliteDb,
  dim: number,
  forceDisable = false,
): boolean {
  if (!Number.isInteger(dim) || dim < 1 || dim > 8192) {
    return false;
  }
  if (!tryInitSqliteVec(db, forceDisable)) {
    return false;
  }
  const existingDim = getVecTableDim(db);
  if (existingDim === null) {
    db.exec(
      `CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(memory_id TEXT PRIMARY KEY, embedding float[${String(dim)}])`,
    );
    return true;
  }
  return existingDim === dim;
}

export function upsertVecRowInTx(
  conn: SqliteDb,
  memoryId: string,
  embedding: EmbeddingResult,
  vecAvailable: boolean,
): boolean {
  if (!vecAvailable) {
    return false;
  }
  const existingDim = getVecTableDim(conn);
  if (existingDim === null) {
    conn.exec(
      `CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(memory_id TEXT PRIMARY KEY, embedding float[${String(embedding.dim)}])`,
    );
  } else if (existingDim !== embedding.dim) {
    return false;
  }

  conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?").run(memoryId);
  conn
    .prepare(
      "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
    )
    .run(memoryId, float32ToBuffer(embedding.vector));
  return true;
}

export function deleteVecRowInTx(
  conn: SqliteDb,
  memoryId: string,
  vecAvailable: boolean,
): void {
  if (!vecAvailable || getVecTableDim(conn) === null) {
    return;
  }
  conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?").run(memoryId);
}

/**
 * Single-writer narrow facade: removes `memories_vec` rows belonging to a session
 * inside the caller's `BEGIN IMMEDIATE` transaction before `DELETE FROM sessions` cascades.
 */
export function purgeSessionMemoryVecInTx(
  conn: SqliteDb,
  sessionId: string,
  forceDisableVec = false,
): void {
  if (!tryInitSqliteVec(conn, forceDisableVec) || getVecTableDim(conn) === null) {
    return;
  }
  const rows = conn
    .prepare("SELECT id FROM memories WHERE session_id = ? AND is_global = 0")
    .all(sessionId) as Array<{ id: string }>;
  if (rows.length === 0) {
    return;
  }
  const delStmt = conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?");
  for (const row of rows) {
    delStmt.run(row.id);
  }
}

/**
 * Single-writer narrow facade: removes `memories_vec` rows belonging to a character
 * inside the caller's `BEGIN IMMEDIATE` transaction before `DELETE FROM characters` cascades.
 */
export function purgeCharacterMemoryVecInTx(
  conn: SqliteDb,
  characterId: string,
  forceDisableVec = false,
): void {
  if (!tryInitSqliteVec(conn, forceDisableVec) || getVecTableDim(conn) === null) {
    return;
  }
  const rows = conn
    .prepare("SELECT id FROM memories WHERE character_id = ?")
    .all(characterId) as Array<{ id: string }>;
  if (rows.length === 0) {
    return;
  }
  const delStmt = conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?");
  for (const row of rows) {
    delStmt.run(row.id);
  }
}

/**
 * Single-writer narrow facade: removes non-global, node-anchored memories (`is_global = 0`)
 * for the specified message nodes inside the caller's `BEGIN IMMEDIATE` transaction.
 * Preserves manual (`source_node_id IS NULL`) and global (`is_global = 1`) memories.
 * FTS5 rows are cleaned by Migration 0005 trigger and `memory_edges` by FK cascade.
 */
export function purgeNodeNonGlobalMemoriesInTx(
  conn: SqliteDb,
  sessionId: string,
  nodeIds: readonly string[],
  forceDisableVec = false,
): void {
  if (nodeIds.length === 0) {
    return;
  }

  const vecReady =
    tryInitSqliteVec(conn, forceDisableVec) && getVecTableDim(conn) !== null;
  const delVecStmt = vecReady
    ? conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?")
    : null;
  const delMemStmt = conn.prepare("DELETE FROM memories WHERE id = ?");

  for (let offset = 0; offset < nodeIds.length; offset += SQL_IN_LIMIT) {
    const batch = nodeIds.slice(offset, offset + SQL_IN_LIMIT);
    const placeholders = batch.map(() => "?").join(", ");
    // Preserve global character memories even if a legacy/direct row still references a deleted node.
    conn
      .prepare(
        `UPDATE memories
         SET source_node_id = NULL
         WHERE is_global = 1
           AND source_node_id IN (${placeholders})`,
      )
      .run(...batch);

    const rows = conn
      .prepare(
        `SELECT id FROM memories
         WHERE session_id = ?
           AND is_global = 0
           AND source_node_id IN (${placeholders})`,
      )
      .all(sessionId, ...batch) as Array<{ id: string }>;

    for (const row of rows) {
      delVecStmt?.run(row.id);
      delMemStmt.run(row.id);
    }
  }
}
