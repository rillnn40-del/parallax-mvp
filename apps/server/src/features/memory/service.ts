import {
  type CreateMemoryRawInput,
  type EpistemicType,
  type MemoryCategory,
  type MemoryHolder,
  type MemoryItemDto,
  type MemoryReindexResponse,
  MemoryReindexResponseSchema,
  type UpdateMemoryInput,
} from "@parallax/shared";
import * as v from "valibot";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import { FAUX_EMBED_MODEL } from "../providers/service.ts";
import {
  getMessageNode,
  getSessionSummary,
  resolveAncestry,
} from "../sessions/service.ts";
import {
  EMBEDDING_BATCH_SIZE,
  EMBEDDING_FAUX_DIM,
  type EmbeddingResult,
  float32ToBuffer,
  requestEmbedding,
  requestEmbeddingsBatch,
} from "./embeddings.ts";
import {
  isMemoryVisibleToUser,
  querySupersededMemoryIds,
} from "./epistemic-ppr.ts";
import { queryAncestryMemoryRows } from "./retrieval.ts";
import {
  type MemoryEdgeRow,
  type MemoryRow,
  type MemoryServiceDeps,
  clampUnit,
  deleteVecRowInTx,
  getVecTableDim,
  memoryRowToDto,
  nextWriteTimestampMs,
  normalizeMemoryHolders,
  parseEpistemicType,
  parseMemoryHoldersJson,
  resolveEmbeddingSlot,
  tryInitSqliteVec,
  upsertVecRowInTx,
} from "./vec-store.ts";

export {
  type SupersedesEdgeLike,
  isMemoryVisibleToActor,
  isMemoryVisibleToUser,
  queryActorRestrictedTurnNodeIds,
  querySupersededMemoryIds,
  resolveSupersededMemoryIds,
} from "./epistemic-ppr.ts";

export {
  type ActiveMemoryComparable,
  type ApplyStagedMemoryOpsInput,
  type ApplyStagedMemoryOpsResult,
  DEFAULT_RECONCILIATION_LIMIT,
  DUPLICATE_JACCARD_THRESHOLD,
  type FindReconciliationCandidatesInput,
  MAX_CONSOLIDATION_OPS_PER_TURN,
  MAX_EXTRA_SUPERSEDE_TARGETS,
  type MemoryOpAction,
  type MemoryStewardFailureReason,
  type MemoryStewardInput,
  type MemoryStewardOutcome,
  type MemoryStewardRunner,
  type PreparedStagedOp,
  RESERVED_BELIEF_RECONCILIATION_SLOTS,
  RESERVED_RECENT_RECONCILIATION_SLOTS,
  SEMANTIC_DUP_CROSS_TURN_COSINE,
  SEMANTIC_DUP_EPISODIC_COSINE,
  SEMANTIC_DUP_SAME_BATCH_COSINE,
  type SemanticDuplicateMatch,
  type SemanticMemoryComparable,
  type StagedMemoryOp,
  applyStagedMemoryOpsInTx,
  computeNgramJaccard,
  findReconciliationCandidates,
  findSemanticDuplicateInPool,
  holdersSignature,
  normalizeAndFoldDuplicateCandidate,
  normalizeForSimilarity,
  resolveSemanticDuplicateThreshold,
  sortStagedMemoryOpsForConsolidation,
} from "./consolidation.ts";
export {
  type DistillEpisodeSummaryOptions,
  type DistillEpisodeSummaryResult,
  type ExtractMemoriesOptions,
  ExtractedMemoriesPayloadSchema,
  type LenientMemoryDecodeResult,
  type MemoryExtractionResult,
  SingleShotJsonMemorySteward,
  decodeLenientMemoryOps,
  extractMemoriesForConfirmedNode,
  getInFlightExtractionCount,
  getPendingExtractionCount,
  isNodeMemoryExtracting,
  maybeDistillEpisodeSummary,
} from "./extraction.ts";
export {
  type ActorVisibleActiveMemorySummary,
  buildMemoryGraphPayload,
  buildUserFirstRetrievalQuery,
  countActorVisibleActiveMemories,
  describeActorVisibleActiveMemories,
  hasPersistentActiveMemories,
  type MemoryMatchSource,
  type RetrieveMemoriesOptions,
  type RetrieveMemoriesResult,
  type RetrievedMemoryEntry,
  type UserFirstRetrievalQuery,
  retrieveAncestryMemories,
} from "./retrieval.ts";
export {
  ensureVecTable,
  getVecTableDim,
  type MemoryServiceDeps,
  purgeCharacterMemoryVecInTx,
  purgeNodeNonGlobalMemoriesInTx,
  purgeSessionMemoryVecInTx,
  tryInitSqliteVec,
} from "./vec-store.ts";

export interface ListMemoriesOptions {
  readonly includeAllBranches?: boolean;
}

export interface ReindexProgress {
  readonly total: number;
  readonly processed: number;
  readonly succeeded: number;
  readonly failed: number;
  readonly completedBatches: number;
  readonly totalBatches: number;
  readonly retriedBatches: number;
}

export interface ReindexMemoriesOptions {
  readonly batchSize?: number;
  readonly maxBatchRetries?: number;
  readonly retryDelayMs?: number;
  readonly onProgress?: (progress: ReindexProgress) => void;
}

const ACTIVE_REINDEX_DBS = new WeakSet<SqliteDb>();
const REINDEX_DB_BATCH_SIZE = 50;

/**
 * Single-writer narrow facade: clones non-global ancestry memories and edges from
 * `sourceSessionId` into `targetSessionId` inside the caller's `BEGIN IMMEDIATE` transaction.
 * Never duplicates `is_global = 1` character memories (shared cross-session by `character_id`).
 */
export function cloneSessionAncestryMemoriesInTx(
  conn: SqliteDb,
  args: {
    readonly sourceSessionId: string;
    readonly targetSessionId: string;
    readonly nodeIdMap: ReadonlyMap<string, string>;
    readonly forceDisableVec?: boolean;
  },
): void {
  const sourceRows = conn
    .prepare(
      `SELECT * FROM memories
       WHERE session_id = ? AND is_global = 0
       ORDER BY created_at_ms ASC, id ASC`,
    )
    .all(args.sourceSessionId) as MemoryRow[];

  const eligibleRows = sourceRows.filter(
    (row) =>
      row.source_node_id === null ||
      row.is_loop_carryover === 1 ||
      args.nodeIdMap.has(row.source_node_id),
  );
  if (eligibleRows.length === 0) {
    return;
  }

  const vecAvailable = tryInitSqliteVec(conn, args.forceDisableVec ?? false);
  const vecDim = vecAvailable ? getVecTableDim(conn) : null;
  const insertMemoryStmt = conn.prepare(
    `INSERT INTO memories (
       id, session_id, character_id, source_node_id, is_global, category,
       content, salience, epistemic_type, holders_json, is_loop_carryover,
       embedding_model, embedding_dim, embedding_blob,
       version, created_at_ms, updated_at_ms
     ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
  );
  const insertFtsStmt = conn.prepare(
    "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
  );
  const insertVecStmt =
    vecDim !== null
      ? conn.prepare(
          "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
        )
      : null;

  const memIdMap = new Map<string, string>();
  const characterId = eligibleRows[0]!.character_id;

  for (const row of eligibleRows) {
    const clonedId = createId("mem");
    const clonedSourceNodeId =
      row.source_node_id !== null
        ? (args.nodeIdMap.get(row.source_node_id) ?? null)
        : null;
    const now = nextWriteTimestampMs();

    insertMemoryStmt.run(
      clonedId,
      args.targetSessionId,
      row.character_id,
      clonedSourceNodeId,
      row.category,
      row.content,
      row.salience,
      row.epistemic_type,
      row.holders_json,
      row.is_loop_carryover,
      row.embedding_model,
      row.embedding_dim,
      row.embedding_blob,
      row.created_at_ms,
      now,
    );
    insertFtsStmt.run(row.content, clonedId, args.targetSessionId);

    if (
      insertVecStmt !== null &&
      vecDim !== null &&
      row.embedding_dim === vecDim &&
      row.embedding_blob !== null
    ) {
      insertVecStmt.run(clonedId, row.embedding_blob);
    }

    memIdMap.set(row.id, clonedId);
  }

  const globalMemoryRows = conn
    .prepare(
      "SELECT id FROM memories WHERE character_id = ? AND is_global = 1",
    )
    .all(characterId) as Array<{ id: string }>;
  const globalMemoryIds = new Set(globalMemoryRows.map((row) => row.id));

  const sourceEdges = conn
    .prepare("SELECT * FROM memory_edges WHERE session_id = ?")
    .all(args.sourceSessionId) as MemoryEdgeRow[];

  if (sourceEdges.length === 0) {
    return;
  }

  const insertEdgeStmt = conn.prepare(
    `INSERT INTO memory_edges (
       id, session_id, source_memory_id, target_memory_id, relation, weight,
       created_at_node_id, created_at_ms
     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  );

  for (const edge of sourceEdges) {
    if (
      edge.created_at_node_id !== null &&
      !args.nodeIdMap.has(edge.created_at_node_id)
    ) {
      continue;
    }
    const clonedCreatedAtNodeId =
      edge.created_at_node_id !== null
        ? (args.nodeIdMap.get(edge.created_at_node_id) ?? null)
        : null;
    const srcCloned = memIdMap.get(edge.source_memory_id);
    const dstCloned = memIdMap.get(edge.target_memory_id);
    const mappedSrc =
      srcCloned ??
      (globalMemoryIds.has(edge.source_memory_id)
        ? edge.source_memory_id
        : null);
    const mappedDst =
      dstCloned ??
      (globalMemoryIds.has(edge.target_memory_id)
        ? edge.target_memory_id
        : null);

    if (
      mappedSrc === null ||
      mappedDst === null ||
      (srcCloned === undefined && dstCloned === undefined)
    ) {
      continue;
    }

    insertEdgeStmt.run(
      createId("edge"),
      args.targetSessionId,
      mappedSrc,
      mappedDst,
      edge.relation,
      edge.weight,
      clonedCreatedAtNodeId,
      nextWriteTimestampMs(),
    );
  }
}

/**
 * Single-writer narrow facade for time-loop forks (`POST /api/sessions/:id/loop-fork`):
 * 1. Clones `root -> fromNodeId` ancestral non-global memories & connecting edges
 *    (reusing `cloneSessionAncestryMemoriesInTx`).
 * 2. Extracts active (non-superseded) non-global memories created strictly AFTER
 *    `fromNodeId` along `activeAncestryNodeIds` that are visible to `"user"` or `"*"`,
 *    and inserts them into `targetSessionId` with `source_node_id = NULL`,
 *    `is_loop_carryover = 1`, and `holders_json = '["user"]'`.
 */
export function cloneLoopForkMemoriesInTx(
  conn: SqliteDb,
  args: {
    readonly sourceSessionId: string;
    readonly targetSessionId: string;
    readonly fromNodeId: string;
    readonly nodeIdMap: ReadonlyMap<string, string>;
    readonly activeAncestryNodeIds: readonly string[];
    readonly forceDisableVec?: boolean;
  },
): void {
  cloneSessionAncestryMemoriesInTx(conn, {
    sourceSessionId: args.sourceSessionId,
    targetSessionId: args.targetSessionId,
    nodeIdMap: args.nodeIdMap,
    forceDisableVec: args.forceDisableVec,
  });

  const forkIdx = args.activeAncestryNodeIds.indexOf(args.fromNodeId);
  if (forkIdx < 0 || forkIdx >= args.activeAncestryNodeIds.length - 1) {
    return;
  }

  const postForkNodeSet = new Set(args.activeAncestryNodeIds.slice(forkIdx + 1));
  if (postForkNodeSet.size === 0) {
    return;
  }

  const sourceRows = conn
    .prepare(
      `SELECT * FROM memories
       WHERE session_id = ?
         AND is_global = 0
         AND is_loop_carryover = 0
         AND source_node_id IS NOT NULL
       ORDER BY created_at_ms ASC, id ASC`,
    )
    .all(args.sourceSessionId) as MemoryRow[];

  const postForkRows = sourceRows.filter(
    (row) => row.source_node_id !== null && postForkNodeSet.has(row.source_node_id),
  );
  if (postForkRows.length === 0) {
    return;
  }

  const supersededIds = querySupersededMemoryIds(
    conn,
    args.sourceSessionId,
    postForkRows.map((row) => row.id),
    args.activeAncestryNodeIds,
  );

  const carryoverRows = postForkRows.filter(
    (row) =>
      !supersededIds.has(row.id) &&
      isMemoryVisibleToUser(parseMemoryHoldersJson(row.holders_json)),
  );
  if (carryoverRows.length === 0) {
    return;
  }

  const vecAvailable = tryInitSqliteVec(conn, args.forceDisableVec ?? false);
  const vecDim = vecAvailable ? getVecTableDim(conn) : null;
  const insertMemoryStmt = conn.prepare(
    `INSERT INTO memories (
       id, session_id, character_id, source_node_id, is_global, category,
       content, salience, epistemic_type, holders_json, is_loop_carryover,
       embedding_model, embedding_dim, embedding_blob,
       version, created_at_ms, updated_at_ms
     ) VALUES (?, ?, ?, NULL, 0, ?, ?, ?, ?, '["user"]', 1, ?, ?, ?, 1, ?, ?)`,
  );
  const insertFtsStmt = conn.prepare(
    "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
  );
  const insertVecStmt =
    vecDim !== null
      ? conn.prepare(
          "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
        )
      : null;

  for (const row of carryoverRows) {
    const clonedId = createId("mem");
    const now = nextWriteTimestampMs();
    insertMemoryStmt.run(
      clonedId,
      args.targetSessionId,
      row.character_id,
      row.category,
      row.content,
      row.salience,
      row.epistemic_type,
      row.embedding_model,
      row.embedding_dim,
      row.embedding_blob,
      row.created_at_ms,
      now,
    );
    insertFtsStmt.run(row.content, clonedId, args.targetSessionId);

    if (
      insertVecStmt !== null &&
      vecDim !== null &&
      row.embedding_dim === vecDim &&
      row.embedding_blob !== null
    ) {
      insertVecStmt.run(clonedId, row.embedding_blob);
    }
  }
}

export interface EpistemicMemoryWriteItem {
  readonly id?: string;
  readonly clientKey?: string;
  readonly content: string;
  readonly category?: MemoryCategory;
  readonly salience?: number;
  readonly epistemicType?: EpistemicType;
  readonly holders?: readonly MemoryHolder[];
  readonly isLoopCarryover?: boolean;
  readonly sourceNodeId?: string | null;
  readonly embedding?: EmbeddingResult | null;
}

export interface EpistemicEdgeWriteItem {
  readonly sourceMemoryId: string;
  readonly targetMemoryId: string;
  readonly relation: string;
  readonly weight?: number;
  readonly createdAtNodeId?: string | null;
}

export interface CommitEpistemicTurnBatchInput {
  readonly sessionId: string;
  readonly characterId: string;
  readonly sourceNodeId: string | null;
  readonly createdAtNodeId?: string | null;
  readonly memories: readonly EpistemicMemoryWriteItem[];
  readonly edges?: readonly EpistemicEdgeWriteItem[];
  readonly forceDisableVec?: boolean;
}

export interface CommitEpistemicTurnBatchResult {
  readonly memories: MemoryItemDto[];
  readonly createdMemoryIds: string[];
  readonly createdEdgeIds: string[];
  readonly idByClientKey: ReadonlyMap<string, string>;
}

/**
 * Single-writer narrow facade (used by background memory extraction inside a `< 5ms`
 * `BEGIN IMMEDIATE` transaction): atomically inserts epistemic memories (plus FTS5 /
 * optional `memories_vec` rows) and branch-anchored `supersedes` / associative edges.
 * All LLM and embedding network I/O must finish BEFORE calling this function.
 */
export function commitEpistemicTurnBatchInTx(
  conn: SqliteDb,
  input: CommitEpistemicTurnBatchInput,
): CommitEpistemicTurnBatchResult {
  const needsVec = input.memories.some(
    (item) => item.embedding !== null && item.embedding !== undefined,
  );
  const vecAvailable =
    needsVec && tryInitSqliteVec(conn, input.forceDisableVec ?? false);

  const insertMemoryStmt = conn.prepare(
    `INSERT INTO memories (
       id, session_id, character_id, source_node_id, is_global, category,
       content, salience, epistemic_type, holders_json, is_loop_carryover,
       embedding_model, embedding_dim, embedding_blob,
       version, created_at_ms, updated_at_ms
     ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
  );
  const insertFtsStmt = conn.prepare(
    "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
  );
  const selectMemoryStmt = conn.prepare("SELECT * FROM memories WHERE id = ?");

  const createdDtos: MemoryItemDto[] = [];
  const createdMemoryIds: string[] = [];
  const idByClientKey = new Map<string, string>();
  const knownValidMemoryIds = new Set<string>();

  for (const item of input.memories) {
    const content = item.content.trim();
    if (content.length === 0) {
      continue;
    }
    const memoryId = item.id?.trim() || createId("mem");
    const sourceNodeId =
      item.sourceNodeId !== undefined ? item.sourceNodeId : input.sourceNodeId;
    const category: MemoryCategory = item.category ?? "fact";
    const salience = clampUnit(item.salience ?? 0.7, 0.7);
    const epistemicType = parseEpistemicType(item.epistemicType);
    const holdersJson = JSON.stringify(normalizeMemoryHolders(item.holders));
    const isLoopCarryover = item.isLoopCarryover ? 1 : 0;
    const embedding = item.embedding ?? null;
    const embeddingBlob = embedding ? float32ToBuffer(embedding.vector) : null;
    const now = nextWriteTimestampMs();

    insertMemoryStmt.run(
      memoryId,
      input.sessionId,
      input.characterId,
      sourceNodeId,
      category,
      content,
      salience,
      epistemicType,
      holdersJson,
      isLoopCarryover,
      embedding?.model ?? null,
      embedding?.dim ?? null,
      embeddingBlob,
      now,
      now,
    );
    insertFtsStmt.run(content, memoryId, input.sessionId);

    if (embedding !== null) {
      upsertVecRowInTx(conn, memoryId, embedding, vecAvailable);
    }

    const row = selectMemoryStmt.get(memoryId) as MemoryRow;
    createdDtos.push(memoryRowToDto(row, false));
    createdMemoryIds.push(memoryId);
    knownValidMemoryIds.add(memoryId);
    if (item.clientKey) {
      idByClientKey.set(item.clientKey, memoryId);
    }
    if (item.id) {
      idByClientKey.set(item.id, memoryId);
    }
  }

  const createdEdgeIds: string[] = [];
  const rawEdges = input.edges ?? [];
  if (rawEdges.length > 0) {
    const defaultCreatedAtNodeId =
      input.createdAtNodeId !== undefined
        ? input.createdAtNodeId
        : input.sourceNodeId;
    const checkScopedMemoryStmt = conn.prepare(
      `SELECT id FROM memories
       WHERE id = ?
         AND (session_id = ? OR (is_global = 1 AND character_id = ?))`,
    );
    const isScopedMemory = (id: string): boolean => {
      if (knownValidMemoryIds.has(id)) {
        return true;
      }
      const found = checkScopedMemoryStmt.get(
        id,
        input.sessionId,
        input.characterId,
      ) as { id: string } | undefined;
      if (found) {
        knownValidMemoryIds.add(id);
        return true;
      }
      return false;
    };

    const insertEdgeStmt = conn.prepare(
      `INSERT INTO memory_edges (
         id, session_id, source_memory_id, target_memory_id, relation, weight,
         created_at_node_id, created_at_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    );

    for (const edge of rawEdges) {
      const relation = edge.relation.trim();
      if (relation.length === 0) {
        continue;
      }
      const srcId = idByClientKey.get(edge.sourceMemoryId) ?? edge.sourceMemoryId;
      const dstId = idByClientKey.get(edge.targetMemoryId) ?? edge.targetMemoryId;
      if (srcId === dstId || !isScopedMemory(srcId) || !isScopedMemory(dstId)) {
        continue;
      }
      const edgeId = createId("edge");
      const createdAtNodeId =
        edge.createdAtNodeId !== undefined
          ? edge.createdAtNodeId
          : defaultCreatedAtNodeId;
      insertEdgeStmt.run(
        edgeId,
        input.sessionId,
        srcId,
        dstId,
        relation,
        clampUnit(edge.weight ?? 0.7, 0.7),
        createdAtNodeId,
        nextWriteTimestampMs(),
      );
      createdEdgeIds.push(edgeId);
    }
  }

  return {
    memories: createdDtos,
    createdMemoryIds,
    createdEdgeIds,
    idByClientKey,
  };
}

export function listSessionMemories(
  db: SqliteDb,
  sessionId: string,
  options: ListMemoriesOptions = {},
): MemoryItemDto[] {
  const session = getSessionSummary(db, sessionId);
  if (!session) {
    throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
  }

  const ancestryIds = resolveAncestry(db, sessionId).map((node) => node.id);
  const rows = options.includeAllBranches
    ? (db
        .prepare(
          `SELECT * FROM memories
           WHERE session_id = ?
              OR (is_global = 1 AND character_id = ?)
           ORDER BY salience DESC, updated_at_ms DESC, id DESC`,
        )
        .all(sessionId, session.characterId) as MemoryRow[])
    : queryAncestryMemoryRows(db, sessionId, session.characterId, ancestryIds);

  const supersededIds = querySupersededMemoryIds(
    db,
    sessionId,
    rows.map((row) => row.id),
    ancestryIds,
  );
  return rows.map((row) => memoryRowToDto(row, supersededIds.has(row.id)));
}

export async function createMemory(
  deps: MemoryServiceDeps,
  sessionId: string,
  input: CreateMemoryRawInput,
  signal?: AbortSignal,
): Promise<MemoryItemDto> {
  const session = getSessionSummary(deps.db, sessionId);
  if (!session) {
    throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
  }

  const isGlobal = input.isGlobal ?? false;
  let sourceNodeId: string | null;
  if (isGlobal) {
    sourceNodeId = null;
  } else if (input.sourceNodeId !== undefined) {
    if (input.sourceNodeId !== null) {
      const node = getMessageNode(deps.db, sessionId, input.sourceNodeId);
      if (!node) {
        throw new AppError(
          404,
          "MESSAGE_NODE_NOT_FOUND",
          "Source message node not found in this session.",
        );
      }
    }
    sourceNodeId = input.sourceNodeId;
  } else {
    sourceNodeId = session.activeLeafId;
  }

  // Embed outside SQLite write transaction (zero network I/O inside BEGIN IMMEDIATE)
  const embedding = await requestEmbedding(
    input.content,
    resolveEmbeddingSlot(deps),
    {
      fetchImpl: deps.fetchImpl,
      lookupFn: deps.lookupFn,
      signal,
      taskType: "RETRIEVAL_DOCUMENT",
    },
  );
  const vecAvailable =
    embedding !== null &&
    tryInitSqliteVec(deps.db, deps.forceDisableVec ?? false);

  const memoryId = createId("mem");
  const now = nextWriteTimestampMs();
  const salience = clampUnit(input.salience ?? 0.7, 0.7);
  const category = input.category ?? "fact";
  const epistemicType = input.epistemicType ?? "fact";
  const holdersJson = JSON.stringify(normalizeMemoryHolders(input.holders));
  const isLoopCarryover = input.isLoopCarryover ? 1 : 0;
  const embeddingBlob = embedding ? float32ToBuffer(embedding.vector) : null;

  const inserted = runImmediateTransaction(deps.db, (conn) => {
    const stillExists = getSessionSummary(conn, sessionId);
    if (!stillExists) {
      throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
    }

    conn
      .prepare(
        `INSERT INTO memories (
           id, session_id, character_id, source_node_id, is_global, category,
           content, salience, epistemic_type, holders_json, is_loop_carryover,
           embedding_model, embedding_dim, embedding_blob,
           version, created_at_ms, updated_at_ms
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(
        memoryId,
        sessionId,
        stillExists.characterId,
        sourceNodeId,
        isGlobal ? 1 : 0,
        category,
        input.content,
        salience,
        epistemicType,
        holdersJson,
        isLoopCarryover,
        embedding?.model ?? null,
        embedding?.dim ?? null,
        embeddingBlob,
        now,
        now,
      );

    conn
      .prepare(
        "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
      )
      .run(input.content, memoryId, sessionId);

    if (embedding !== null) {
      upsertVecRowInTx(conn, memoryId, embedding, vecAvailable);
    }

    return conn
      .prepare("SELECT * FROM memories WHERE id = ?")
      .get(memoryId) as MemoryRow;
  });

  return memoryRowToDto(inserted);
}

export async function updateMemory(
  deps: MemoryServiceDeps,
  memoryId: string,
  input: UpdateMemoryInput,
  signal?: AbortSignal,
): Promise<MemoryItemDto> {
  const existing = deps.db
    .prepare("SELECT * FROM memories WHERE id = ?")
    .get(memoryId) as MemoryRow | undefined;

  if (!existing) {
    throw new AppError(404, "MEMORY_NOT_FOUND", "Memory not found.");
  }

  if (
    input.expectedVersion !== undefined &&
    existing.version !== input.expectedVersion
  ) {
    throw new AppError(
      412,
      "CONFLICT_STALE_VERSION",
      "Memory was updated elsewhere; reload before saving.",
    );
  }

  if (input.isGlobal === false && existing.session_id === null) {
    throw new AppError(
      400,
      "VALIDATION_FAILED",
      "A detached global memory cannot be switched back to session-scoped because its origin session no longer exists.",
    );
  }

  const contentChanged =
    input.content !== undefined && input.content !== existing.content;
  const nextContent = input.content ?? existing.content;

  // Re-embed outside transaction when content changed
  let nextEmbedding: EmbeddingResult | null | undefined;
  if (contentChanged) {
    nextEmbedding = await requestEmbedding(
      nextContent,
      resolveEmbeddingSlot(deps),
      {
        fetchImpl: deps.fetchImpl,
        lookupFn: deps.lookupFn,
        signal,
        taskType: "RETRIEVAL_DOCUMENT",
      },
    );
  }

  const vecAvailable =
    contentChanged && tryInitSqliteVec(deps.db, deps.forceDisableVec ?? false);

  const updated = runImmediateTransaction(deps.db, (conn) => {
    const current = conn
      .prepare("SELECT * FROM memories WHERE id = ?")
      .get(memoryId) as MemoryRow | undefined;
    if (!current) {
      throw new AppError(404, "MEMORY_NOT_FOUND", "Memory not found.");
    }
    if (
      input.expectedVersion !== undefined &&
      current.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "Memory was updated elsewhere; reload before saving.",
      );
    }

    const nextCategory = input.category ?? current.category;
    const nextSalience =
      input.salience !== undefined
        ? clampUnit(input.salience, current.salience)
        : current.salience;
    const nextIsGlobal =
      input.isGlobal !== undefined
        ? input.isGlobal
          ? 1
          : 0
        : current.is_global;
    if (nextIsGlobal === 0 && current.session_id === null) {
      throw new AppError(
        400,
        "VALIDATION_FAILED",
        "A detached global memory cannot be switched back to session-scoped because its origin session no longer exists.",
      );
    }
    const nextSourceNodeId = nextIsGlobal === 1 ? null : current.source_node_id;
    const nextEpistemicType = input.epistemicType ?? current.epistemic_type;
    const nextHoldersJson =
      input.holders !== undefined
        ? JSON.stringify(normalizeMemoryHolders(input.holders))
        : current.holders_json;
    const nextIsLoopCarryover =
      input.isLoopCarryover !== undefined
        ? input.isLoopCarryover
          ? 1
          : 0
        : current.is_loop_carryover;
    const nextEmbeddingModel =
      nextEmbedding !== undefined
        ? (nextEmbedding?.model ?? null)
        : current.embedding_model;
    const nextEmbeddingDim =
      nextEmbedding !== undefined
        ? (nextEmbedding?.dim ?? null)
        : current.embedding_dim;
    const nextEmbeddingBlob =
      nextEmbedding !== undefined
        ? nextEmbedding
          ? float32ToBuffer(nextEmbedding.vector)
          : null
        : current.embedding_blob;
    const now = nextWriteTimestampMs();

    if (input.expectedVersion !== undefined) {
      const res = conn
        .prepare(
          `UPDATE memories
           SET content = ?, category = ?, salience = ?, is_global = ?, source_node_id = ?,
               epistemic_type = ?, holders_json = ?, is_loop_carryover = ?,
               embedding_model = ?, embedding_dim = ?, embedding_blob = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextContent,
          nextCategory,
          nextSalience,
          nextIsGlobal,
          nextSourceNodeId,
          nextEpistemicType,
          nextHoldersJson,
          nextIsLoopCarryover,
          nextEmbeddingModel,
          nextEmbeddingDim,
          nextEmbeddingBlob,
          now,
          memoryId,
          input.expectedVersion,
        );
      if (res.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Memory was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE memories
           SET content = ?, category = ?, salience = ?, is_global = ?, source_node_id = ?,
               epistemic_type = ?, holders_json = ?, is_loop_carryover = ?,
               embedding_model = ?, embedding_dim = ?, embedding_blob = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(
          nextContent,
          nextCategory,
          nextSalience,
          nextIsGlobal,
          nextSourceNodeId,
          nextEpistemicType,
          nextHoldersJson,
          nextIsLoopCarryover,
          nextEmbeddingModel,
          nextEmbeddingDim,
          nextEmbeddingBlob,
          now,
          memoryId,
        );
    }

    if (contentChanged) {
      conn
        .prepare("DELETE FROM memories_fts WHERE memory_id = ?")
        .run(memoryId);
      conn
        .prepare(
          "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
        )
        .run(nextContent, memoryId, current.session_id ?? "");

      deleteVecRowInTx(conn, memoryId, vecAvailable);
      if (nextEmbedding) {
        upsertVecRowInTx(conn, memoryId, nextEmbedding, vecAvailable);
      }
    }

    return conn
      .prepare("SELECT * FROM memories WHERE id = ?")
      .get(memoryId) as MemoryRow;
  });

  return memoryRowToDto(updated);
}

export function deleteMemory(
  db: SqliteDb,
  memoryId: string,
  forceDisableVec = false,
): void {
  const vecAvailable =
    getVecTableDim(db) !== null && tryInitSqliteVec(db, forceDisableVec);

  runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT id FROM memories WHERE id = ?")
      .get(memoryId) as { id: string } | undefined;
    if (!existing) {
      throw new AppError(404, "MEMORY_NOT_FOUND", "Memory not found.");
    }

    conn
      .prepare(
        "DELETE FROM memory_edges WHERE source_memory_id = ? OR target_memory_id = ?",
      )
      .run(memoryId, memoryId);
    conn.prepare("DELETE FROM memories_fts WHERE memory_id = ?").run(memoryId);
    deleteVecRowInTx(conn, memoryId, vecAvailable);
    conn.prepare("DELETE FROM memories WHERE id = ?").run(memoryId);
  });
}

/**
 * Re-embeds all persisted memories with the active embedding slot, rebuilds `memories_vec`
 * with the unified dimension, and repairs `memories_fts` in short batched immediate transactions.
 */
export async function reindexMemories(
  deps: MemoryServiceDeps,
  signal?: AbortSignal,
  options?: ReindexMemoriesOptions,
): Promise<MemoryReindexResponse> {
  if (ACTIVE_REINDEX_DBS.has(deps.db)) {
    throw new AppError(
      409,
      "MEMORY_REINDEX_IN_PROGRESS",
      "Memory reindex is already in progress.",
    );
  }

  const embedBatchSize = Math.max(
    1,
    Math.min(100, Math.floor(options?.batchSize ?? EMBEDDING_BATCH_SIZE)),
  );

  ACTIVE_REINDEX_DBS.add(deps.db);
  try {
    const resolved = resolveEmbeddingSlot(deps);

    if (resolved === null) {
      const snapshotRows = deps.db
        .prepare(
          "SELECT id, session_id, content FROM memories ORDER BY created_at_ms ASC, id ASC",
        )
        .all() as Array<{
        id: string;
        session_id: string | null;
        content: string;
      }>;

      runImmediateTransaction(deps.db, (conn) => {
        conn.exec("DELETE FROM memories_fts");
      });

      let indexedCount = 0;
      for (
        let offset = 0;
        offset < snapshotRows.length;
        offset += REINDEX_DB_BATCH_SIZE
      ) {
        const batch = snapshotRows.slice(
          offset,
          offset + REINDEX_DB_BATCH_SIZE,
        );
        runImmediateTransaction(deps.db, (conn) => {
          const selectCurrentStmt = conn.prepare(
            "SELECT id, session_id, content FROM memories WHERE id = ?",
          );
          const deleteFtsStmt = conn.prepare(
            "DELETE FROM memories_fts WHERE memory_id = ?",
          );
          const insertFtsStmt = conn.prepare(
            "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
          );
          for (const item of batch) {
            const current = selectCurrentStmt.get(item.id) as
              | { id: string; session_id: string | null; content: string }
              | undefined;
            if (!current) {
              continue;
            }
            deleteFtsStmt.run(current.id);
            insertFtsStmt.run(
              current.content,
              current.id,
              current.session_id ?? "",
            );
            indexedCount += 1;
          }
        });
      }

      const missingFtsRows = deps.db
        .prepare(
          `SELECT id, session_id, content FROM memories
           WHERE id NOT IN (SELECT memory_id FROM memories_fts)`,
        )
        .all() as Array<{
        id: string;
        session_id: string | null;
        content: string;
      }>;
      for (
        let offset = 0;
        offset < missingFtsRows.length;
        offset += REINDEX_DB_BATCH_SIZE
      ) {
        const batch = missingFtsRows.slice(
          offset,
          offset + REINDEX_DB_BATCH_SIZE,
        );
        runImmediateTransaction(deps.db, (conn) => {
          const selectCurrentStmt = conn.prepare(
            "SELECT id, session_id, content FROM memories WHERE id = ?",
          );
          const deleteFtsStmt = conn.prepare(
            "DELETE FROM memories_fts WHERE memory_id = ?",
          );
          const insertFtsStmt = conn.prepare(
            "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
          );
          for (const item of batch) {
            const current = selectCurrentStmt.get(item.id) as
              | { id: string; session_id: string | null; content: string }
              | undefined;
            if (!current) {
              continue;
            }
            deleteFtsStmt.run(current.id);
            insertFtsStmt.run(
              current.content,
              current.id,
              current.session_id ?? "",
            );
            indexedCount += 1;
          }
        });
      }

      const vecAvailable = tryInitSqliteVec(
        deps.db,
        deps.forceDisableVec ?? false,
      );
      const existingVecDim = vecAvailable ? getVecTableDim(deps.db) : null;
      const dominantEmbed = deps.db
        .prepare(
          `SELECT embedding_model, embedding_dim, COUNT(*) AS cnt
           FROM memories
           WHERE embedding_dim IS NOT NULL
           GROUP BY embedding_model, embedding_dim
           ORDER BY cnt DESC, embedding_dim DESC
           LIMIT 1`,
        )
        .get() as
        | {
            embedding_model: string | null;
            embedding_dim: number | null;
            cnt: number;
          }
        | undefined;

      return v.parse(MemoryReindexResponseSchema, {
        reindexedCount: indexedCount,
        totalCount: indexedCount,
        batchCount: 0,
        retriedBatches: 0,
        embeddingModel: dominantEmbed?.embedding_model ?? null,
        embeddingDim: dominantEmbed?.embedding_dim ?? existingVecDim,
        vectorBackend:
          existingVecDim !== null ? "sqlite-vec" : "fts5-fallback",
        serverNowMs: Date.now(),
      });
    }

    const rows = deps.db
      .prepare(
        "SELECT id, session_id, content FROM memories ORDER BY created_at_ms ASC, id ASC",
      )
      .all() as Array<{
      id: string;
      session_id: string | null;
      content: string;
    }>;

    const reembedded: Array<{
      readonly id: string;
      readonly sessionId: string | null;
      readonly content: string;
      readonly embedding: EmbeddingResult | null;
    }> = [];

    let targetModel: string | null = null;
    let targetDim: number | null = null;
    const totalBatches =
      rows.length === 0 ? 0 : Math.ceil(rows.length / embedBatchSize);
    let completedBatches = 0;
    let retriedBatches = 0;
    let succeededCount = 0;
    let failedCount = 0;
    let dimMismatchCount = 0;

    for (let offset = 0; offset < rows.length; offset += embedBatchSize) {
      if (signal?.aborted) {
        throw new AppError(
          503,
          "MEMORY_REINDEX_ABORTED",
          "Memory reindex was aborted before applying changes; existing vectors were preserved.",
        );
      }

      const slice = rows.slice(offset, offset + embedBatchSize);
      const batchOutcome = await requestEmbeddingsBatch(
        slice.map((row) => row.content),
        resolved,
        {
          fetchImpl: deps.fetchImpl,
          lookupFn: deps.lookupFn,
          signal,
          taskType: "RETRIEVAL_DOCUMENT",
          maxRetries: options?.maxBatchRetries,
          retryDelayMs: options?.retryDelayMs,
        },
      );

      if (batchOutcome.aborted || signal?.aborted) {
        throw new AppError(
          503,
          "MEMORY_REINDEX_ABORTED",
          "Memory reindex was aborted before applying changes; existing vectors were preserved.",
        );
      }

      if (batchOutcome.attempts > 1) {
        retriedBatches += 1;
      }

      let batchHadFailure = false;
      for (let i = 0; i < slice.length; i += 1) {
        const row = slice[i]!;
        const embedding = batchOutcome.results[i] ?? null;
        if (embedding === null) {
          failedCount += 1;
          batchHadFailure = true;
        } else {
          if (targetDim === null) {
            targetDim = embedding.dim;
            targetModel = embedding.model;
          }
          if (embedding.dim !== targetDim) {
            dimMismatchCount += 1;
            batchHadFailure = true;
          } else {
            succeededCount += 1;
          }
        }
        reembedded.push({
          id: row.id,
          sessionId: row.session_id,
          content: row.content,
          embedding,
        });
      }

      completedBatches += 1;
      options?.onProgress?.({
        total: rows.length,
        processed: reembedded.length,
        succeeded: succeededCount,
        failed: failedCount + dimMismatchCount,
        completedBatches,
        totalBatches,
        retriedBatches,
      });

      // Fail-closed early exit: stop issuing further remote calls once a batch fails or mismatches dimensions
      if (batchHadFailure) {
        break;
      }
    }

    if (signal?.aborted) {
      throw new AppError(
        503,
        "MEMORY_REINDEX_ABORTED",
        "Memory reindex was aborted before applying changes; existing vectors were preserved.",
      );
    }

    if (rows.length > 0 && targetDim === null) {
      throw new AppError(
        502,
        "EMBEDDING_REINDEX_FAILED",
        "Active embedding provider failed for all memories; existing vectors were preserved.",
      );
    }

    const unprocessedCount = Math.max(0, rows.length - reembedded.length);
    if (failedCount > 0 || dimMismatchCount > 0 || unprocessedCount > 0) {
      throw new AppError(
        502,
        "EMBEDDING_REINDEX_INCOMPLETE",
        `Embedding provider failed or returned inconsistent dimensions on ${String(failedCount + dimMismatchCount + unprocessedCount)} of ${String(rows.length)} memories; existing vectors were preserved.`,
      );
    }

    if (rows.length === 0 && resolved.provider.kind === "faux") {
      targetModel = resolved.modelId.trim() || FAUX_EMBED_MODEL;
      targetDim = EMBEDDING_FAUX_DIM;
    }

    const vecAvailable = tryInitSqliteVec(
      deps.db,
      deps.forceDisableVec ?? false,
    );
    const enableVecIndex = vecAvailable && targetDim !== null;

    // Step 1: Recreate virtual indexes in a fast immediate transaction
    runImmediateTransaction(deps.db, (conn) => {
      if (vecAvailable) {
        conn.exec("DROP TABLE IF EXISTS memories_vec");
        if (enableVecIndex && targetDim !== null) {
          conn.exec(
            `CREATE VIRTUAL TABLE memories_vec USING vec0(memory_id TEXT PRIMARY KEY, embedding float[${String(targetDim)}])`,
          );
        }
      }
      conn.exec("DELETE FROM memories_fts");
    });

    let indexedCount = 0;

    // Step 2: Reconcile rows and repopulate virtual tables in small <5ms batches
    for (
      let offset = 0;
      offset < reembedded.length;
      offset += REINDEX_DB_BATCH_SIZE
    ) {
      const batch = reembedded.slice(offset, offset + REINDEX_DB_BATCH_SIZE);
      runImmediateTransaction(deps.db, (conn) => {
        const selectCurrentStmt = conn.prepare(
          `SELECT id, session_id, content, embedding_dim, embedding_blob
           FROM memories WHERE id = ?`,
        );
        const updateStmt = conn.prepare(
          `UPDATE memories
           SET embedding_model = ?, embedding_dim = ?, embedding_blob = ?, updated_at_ms = ?
           WHERE id = ?`,
        );
        const deleteFtsStmt = conn.prepare(
          "DELETE FROM memories_fts WHERE memory_id = ?",
        );
        const insertFtsStmt = conn.prepare(
          "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
        );
        const deleteVecStmt = enableVecIndex
          ? conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?")
          : null;
        const insertVecStmt = enableVecIndex
          ? conn.prepare(
              "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
            )
          : null;

        for (const item of batch) {
          const current = selectCurrentStmt.get(item.id) as
            | {
                id: string;
                session_id: string | null;
                content: string;
                embedding_dim: number | null;
                embedding_blob: Buffer | null;
              }
            | undefined;
          if (!current) {
            continue;
          }

          deleteFtsStmt.run(current.id);
          deleteVecStmt?.run(current.id);

          if (current.content !== item.content) {
            insertFtsStmt.run(
              current.content,
              current.id,
              current.session_id ?? "",
            );
            if (
              insertVecStmt !== null &&
              current.embedding_dim === targetDim &&
              current.embedding_blob !== null
            ) {
              insertVecStmt.run(current.id, current.embedding_blob);
            }
            indexedCount += 1;
            continue;
          }

          const now = nextWriteTimestampMs();
          const blob = item.embedding
            ? float32ToBuffer(item.embedding.vector)
            : null;
          updateStmt.run(
            item.embedding?.model ?? null,
            item.embedding?.dim ?? null,
            blob,
            now,
            current.id,
          );
          insertFtsStmt.run(item.content, current.id, current.session_id ?? "");

          if (
            insertVecStmt !== null &&
            item.embedding !== null &&
            item.embedding.dim === targetDim &&
            blob !== null
          ) {
            insertVecStmt.run(current.id, blob);
          }
          indexedCount += 1;
        }
      });
    }

    // Step 3: Reconcile any memories created concurrently while reindex was in flight
    const missingRows = deps.db
      .prepare(
        `SELECT id, session_id, content, embedding_dim, embedding_blob
         FROM memories
         WHERE id NOT IN (SELECT memory_id FROM memories_fts)`,
      )
      .all() as Array<{
      id: string;
      session_id: string | null;
      content: string;
      embedding_dim: number | null;
      embedding_blob: Buffer | null;
    }>;

    if (missingRows.length > 0) {
      const reconciled: Array<{
        readonly id: string;
        readonly content: string;
        readonly embedding: EmbeddingResult | null;
      }> = missingRows.map((row) => ({
        id: row.id,
        content: row.content,
        embedding: null,
      }));

      const toReembedIndices: number[] = [];
      for (let i = 0; i < missingRows.length; i += 1) {
        const row = missingRows[i]!;
        const needsReembed =
          targetDim !== null &&
          (row.embedding_dim !== targetDim || row.embedding_blob === null);
        if (needsReembed) {
          toReembedIndices.push(i);
        }
      }

      for (
        let offset = 0;
        offset < toReembedIndices.length;
        offset += embedBatchSize
      ) {
        const idxSlice = toReembedIndices.slice(offset, offset + embedBatchSize);
        const texts = idxSlice.map((idx) => missingRows[idx]!.content);
        const outcome = await requestEmbeddingsBatch(texts, resolved, {
          fetchImpl: deps.fetchImpl,
          lookupFn: deps.lookupFn,
          signal,
          taskType: "RETRIEVAL_DOCUMENT",
          maxRetries: options?.maxBatchRetries,
          retryDelayMs: options?.retryDelayMs,
        });
        if (outcome.attempts > 1) {
          retriedBatches += 1;
        }
        for (let i = 0; i < idxSlice.length; i += 1) {
          const targetIdx = idxSlice[i]!;
          const row = missingRows[targetIdx]!;
          reconciled[targetIdx] = {
            id: row.id,
            content: row.content,
            embedding: outcome.results[i] ?? null,
          };
        }
      }

      for (
        let offset = 0;
        offset < reconciled.length;
        offset += REINDEX_DB_BATCH_SIZE
      ) {
        const batch = reconciled.slice(offset, offset + REINDEX_DB_BATCH_SIZE);
        runImmediateTransaction(deps.db, (conn) => {
          const selectCurrentStmt = conn.prepare(
            `SELECT id, session_id, content, embedding_dim, embedding_blob
             FROM memories WHERE id = ?`,
          );
          const updateStmt = conn.prepare(
            `UPDATE memories
             SET embedding_model = ?, embedding_dim = ?, embedding_blob = ?, updated_at_ms = ?
             WHERE id = ?`,
          );
          const deleteFtsStmt = conn.prepare(
            "DELETE FROM memories_fts WHERE memory_id = ?",
          );
          const insertFtsStmt = conn.prepare(
            "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
          );
          const deleteVecStmt = enableVecIndex
            ? conn.prepare("DELETE FROM memories_vec WHERE memory_id = ?")
            : null;
          const insertVecStmt = enableVecIndex
            ? conn.prepare(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
              )
            : null;

          for (const item of batch) {
            const current = selectCurrentStmt.get(item.id) as
              | {
                  id: string;
                  session_id: string | null;
                  content: string;
                  embedding_dim: number | null;
                  embedding_blob: Buffer | null;
                }
              | undefined;
            if (!current) {
              continue;
            }
            deleteFtsStmt.run(current.id);
            deleteVecStmt?.run(current.id);

            let vecBlob: Buffer | null =
              current.embedding_dim === targetDim
                ? current.embedding_blob
                : null;
            if (
              item.embedding !== null &&
              current.content === item.content &&
              (targetDim === null || item.embedding.dim === targetDim)
            ) {
              const blob = float32ToBuffer(item.embedding.vector);
              updateStmt.run(
                item.embedding.model,
                item.embedding.dim,
                blob,
                nextWriteTimestampMs(),
                current.id,
              );
              vecBlob = blob;
            }

            insertFtsStmt.run(
              current.content,
              current.id,
              current.session_id ?? "",
            );
            if (insertVecStmt !== null && vecBlob !== null) {
              insertVecStmt.run(current.id, vecBlob);
            }
            indexedCount += 1;
          }
        });
      }
    }

    return v.parse(MemoryReindexResponseSchema, {
      reindexedCount: indexedCount,
      totalCount: rows.length,
      batchCount: totalBatches,
      retriedBatches,
      embeddingModel: targetModel,
      embeddingDim: targetDim,
      vectorBackend: enableVecIndex ? "sqlite-vec" : "fts5-fallback",
      serverNowMs: Date.now(),
    });
  } finally {
    ACTIVE_REINDEX_DBS.delete(deps.db);
  }
}
