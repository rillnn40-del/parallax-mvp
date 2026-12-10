import type {
  EpistemicType,
  MemoryCategory,
  MemoryHolder,
  MemoryItemDto,
  MessageNodeDto,
} from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { createId } from "../../lib/ids.ts";
import type { SingleTurnResponseFormat } from "../runtime/pi-client.ts";
import { stripThinkTags } from "../runtime/think-splitter.ts";
import {
  type EmbeddingResult,
  type ResolvedSlotProvider,
  cosineSimilarity,
  float32ToBuffer,
} from "./embeddings.ts";
import { querySupersededMemoryIds } from "./epistemic-ppr.ts";
import {
  queryAncestryMemoryRows,
  retrieveAncestryMemories,
} from "./retrieval.ts";
import {
  type MemoryRow,
  type MemoryServiceDeps,
  clampUnit,
  memoryRowToDto,
  nextWriteTimestampMs,
  normalizeMemoryHolders,
  parseEpistemicType,
  parseMemoryHoldersJson,
  tryInitSqliteVec,
  upsertVecRowInTx,
} from "./vec-store.ts";

export const DEFAULT_RECONCILIATION_LIMIT = 12;
export const DUPLICATE_JACCARD_THRESHOLD = 0.85;
export const MAX_CONSOLIDATION_OPS_PER_TURN = 5;
export const MAX_EXTRA_SUPERSEDE_TARGETS = 4;
export const RESERVED_BELIEF_RECONCILIATION_SLOTS = 3;
export const RESERVED_RECENT_RECONCILIATION_SLOTS = 2;
const MIN_LIMIT_FOR_RECENT_RECONCILIATION_SLOTS = 6;
export const SEMANTIC_DUP_SAME_BATCH_COSINE = 0.8;
export const SEMANTIC_DUP_CROSS_TURN_COSINE = 0.85;
export const SEMANTIC_DUP_EPISODIC_COSINE = 0.87;

export type MemoryOpAction = "add" | "update" | "supersede" | "skip";

export type StagedMemoryOp =
  | {
      readonly action: "add";
      readonly content: string;
      readonly category: MemoryCategory;
      readonly salience: number;
      readonly epistemicType: EpistemicType;
      readonly holders: readonly MemoryHolder[];
    }
  | {
      readonly action: "update" | "supersede";
      readonly targetMemoryId: string;
      readonly extraTargetMemoryIds?: readonly string[];
      readonly content: string;
      readonly category: MemoryCategory;
      readonly salience: number;
      readonly epistemicType: EpistemicType;
      readonly holders: readonly MemoryHolder[];
    }
  | {
      readonly action: "skip";
      readonly targetMemoryId?: string;
      readonly salience?: number;
    };

export interface MemoryStewardInput {
  readonly sessionId: string;
  readonly characterId: string;
  readonly targetNodeId: string;
  readonly charName: string;
  readonly userName: string;
  readonly parentUserNode: MessageNodeDto | null;
  readonly confirmedNode: MessageNodeDto;
  readonly candidates: readonly MemoryItemDto[];
  readonly resolvedProvider: ResolvedSlotProvider;
}

export type MemoryStewardFailureReason =
  | "truncated_length"
  | "unbalanced_json"
  | "empty_output"
  | "missing_json_object"
  | "invalid_json"
  | "schema_mismatch"
  | "timeout"
  | "upstream_error"
  | "aborted";

export type MemoryStewardOutcome =
  | {
      readonly ok: true;
      readonly ops: readonly StagedMemoryOp[];
      readonly repaired: boolean;
      readonly stopReason?: string;
      readonly latencyMs: number;
      readonly inputTokens?: number;
      readonly outputTokens?: number;
      readonly downgradedFrom?: SingleTurnResponseFormat | null;
      readonly skippedMalformedCount?: number;
      readonly invalidHoldersCount?: number;
      readonly normalizedCategoryCount?: number;
      readonly normalizedEpistemicCount?: number;
    }
  | {
      readonly ok: false;
      readonly reason: MemoryStewardFailureReason;
      readonly aborted: boolean;
      readonly repaired: boolean;
      readonly stopReason?: string;
      readonly latencyMs: number;
      readonly inputTokens?: number;
      readonly outputTokens?: number;
      readonly downgradedFrom?: SingleTurnResponseFormat | null;
      readonly validationPath?: string;
    };

/**
 * Seam for background memory consolidation.
 * MVP wires `SingleShotJsonMemorySteward`; `Stage 2.5 (B2)` can upgrade to a
 * bounded 2–3 round `AgenticMemorySteward` while reusing this contract and
 * `applyStagedMemoryOpsInTx` unchanged.
 */
export interface MemoryStewardRunner {
  planOps(
    input: MemoryStewardInput,
    signal?: AbortSignal,
  ): Promise<MemoryStewardOutcome>;
}

export interface FindReconciliationCandidatesInput {
  readonly sessionId: string;
  readonly characterId: string;
  readonly ancestryNodeIds: readonly string[];
  readonly queryText: string;
  readonly contextQueryText?: string;
  readonly limit?: number;
  readonly signal?: AbortSignal;
}

export interface ActiveMemoryComparable {
  readonly id: string;
  readonly content: string;
  readonly epistemicType: EpistemicType;
  readonly holders: readonly MemoryHolder[];
}

export interface SemanticMemoryComparable {
  readonly id: string;
  readonly epistemicType: EpistemicType;
  readonly holders: readonly MemoryHolder[];
  readonly category?: MemoryCategory;
  readonly vector: Float32Array;
  readonly sameBatch?: boolean;
}

export interface SemanticDuplicateMatch {
  readonly targetMemoryId: string;
  readonly similarity: number;
  readonly threshold: number;
}

export function resolveSemanticDuplicateThreshold(
  category: MemoryCategory,
  sameBatch: boolean,
): number {
  if (sameBatch) {
    return SEMANTIC_DUP_SAME_BATCH_COSINE;
  }
  return category === "episodic"
    ? SEMANTIC_DUP_EPISODIC_COSINE
    : SEMANTIC_DUP_CROSS_TURN_COSINE;
}

function getStagedOpSortRank(
  op: StagedMemoryOp,
  activeMemoryIds?: ReadonlySet<string>,
): number {
  if (op.action === "update" || op.action === "supersede") {
    if (
      activeMemoryIds === undefined ||
      activeMemoryIds.has(op.targetMemoryId.trim())
    ) {
      return 0;
    }
    // Invalid-target update/supersede degrades to add; run after valid superseding ops.
    return 1;
  }
  if (op.action === "add") {
    return 2;
  }
  return 3;
}

/**
 * Pure stable ordering for same-batch consolidation:
 * processes valid `update`/`supersede` ops BEFORE invalid-target fallbacks, `add`, and `skip`,
 * preserving original order within each priority tier so `[add, supersede]` twin outputs
 * fold the redundant `add` while keeping the `supersedes` edge.
 */
export function sortStagedMemoryOpsForConsolidation(
  ops: readonly StagedMemoryOp[],
  activeMemoryIds?: ReadonlySet<string>,
): StagedMemoryOp[] {
  return ops
    .map((op, index) => ({
      op,
      index,
      rank: getStagedOpSortRank(op, activeMemoryIds),
    }))
    .sort((a, b) => (a.rank !== b.rank ? a.rank - b.rank : a.index - b.index))
    .map((entry) => entry.op);
}

/**
 * Pure CPU vector cosine duplicate detector (runs OUTSIDE `BEGIN IMMEDIATE`).
 * Enforces exact `epistemicType`, canonical `holders`, and vector dimension parity so
 * distinct epistemic compartments (`["user"]` / `["char"]` / `["*"]`) never fold together (`I-3`).
 */
export function findSemanticDuplicateInPool(
  candidate: {
    readonly category: MemoryCategory;
    readonly epistemicType: EpistemicType;
    readonly holders: readonly MemoryHolder[];
    readonly vector: Float32Array;
  },
  pool: readonly SemanticMemoryComparable[],
): SemanticDuplicateMatch | null {
  if (candidate.vector.length === 0) {
    return null;
  }
  const candidateHoldersSig = holdersSignature(candidate.holders);
  let best: SemanticDuplicateMatch | null = null;
  for (const existing of pool) {
    if (existing.epistemicType !== candidate.epistemicType) {
      continue;
    }
    if (holdersSignature(existing.holders) !== candidateHoldersSig) {
      continue;
    }
    if (existing.vector.length !== candidate.vector.length) {
      continue;
    }
    const sim = cosineSimilarity(candidate.vector, existing.vector);
    if (!Number.isFinite(sim)) {
      continue;
    }
    const effectiveCategory: MemoryCategory =
      candidate.category === "episodic" || existing.category === "episodic"
        ? "episodic"
        : candidate.category;
    const threshold = resolveSemanticDuplicateThreshold(
      effectiveCategory,
      existing.sameBatch === true,
    );
    if (sim >= threshold && (best === null || sim > best.similarity)) {
      best = { targetMemoryId: existing.id, similarity: sim, threshold };
    }
  }
  return best;
}

export interface PreparedStagedOp {
  readonly op: StagedMemoryOp;
  readonly memoryId?: string;
  readonly embedding?: EmbeddingResult | null;
  readonly tokens?: ReadonlySet<string>;
}

export interface ApplyStagedMemoryOpsInput {
  readonly sessionId: string;
  readonly characterId: string;
  readonly targetNodeId: string;
  readonly ancestryNodeIds: readonly string[];
  readonly ops: readonly PreparedStagedOp[];
  readonly forceDisableVec?: boolean;
  readonly onInvalidTargetMemoryId?: (info: {
    readonly action: "update" | "supersede";
    readonly reason: "invalid_target_memory_id";
  }) => void;
}

export interface ApplyStagedMemoryOpsResult {
  readonly memories: MemoryItemDto[];
  readonly createdCount: number;
  readonly supersededCount: number;
  readonly skippedCount: number;
  readonly edgeCount: number;
}

const MAX_RECONCILIATION_LIMIT = 48;
const STRIP_PUNCT_AND_SPACE_RE = /[\p{P}\p{S}\p{Z}\s]+/gu;

/**
 * Normalizes text via Unicode NFKC, lowercasing, and stripping all punctuation,
 * symbols, and whitespace for fast duplicate folding across CJK and Latin prose.
 */
export function normalizeForSimilarity(raw: string): string {
  return stripThinkTags(raw)
    .normalize("NFKC")
    .toLowerCase()
    .replace(STRIP_PUNCT_AND_SPACE_RE, "");
}

/**
 * Order-insensitive canonical signature for normalized `MemoryHolder[]`.
 */
export function holdersSignature(holders: readonly MemoryHolder[]): string {
  return [...normalizeMemoryHolders(holders)].sort().join(",");
}

function buildCharNgrams(normalized: string): Set<string> {
  const chars = Array.from(normalized);
  const grams = new Set<string>();
  for (let i = 0; i + 1 < chars.length; i += 1) {
    grams.add(`${chars[i]!}${chars[i + 1]!}`);
  }
  for (let i = 0; i + 2 < chars.length; i += 1) {
    grams.add(`${chars[i]!}${chars[i + 1]!}${chars[i + 2]!}`);
  }
  return grams;
}

/**
 * Computes combined character bigram + trigram Jaccard similarity in `[0, 1]`
 * over NFKC punctuation-stripped strings (surrogate-pair safe).
 */
export function computeNgramJaccard(rawA: string, rawB: string): number {
  const normA = normalizeForSimilarity(rawA);
  const normB = normalizeForSimilarity(rawB);
  if (normA.length === 0 || normB.length === 0) {
    return 0;
  }
  if (normA === normB) {
    return 1;
  }
  const gramsA = buildCharNgrams(normA);
  const gramsB = buildCharNgrams(normB);
  if (gramsA.size === 0 || gramsB.size === 0) {
    return 0;
  }
  const [smaller, larger] =
    gramsA.size <= gramsB.size ? [gramsA, gramsB] : [gramsB, gramsA];
  let intersection = 0;
  for (const gram of smaller) {
    if (larger.has(gram)) {
      intersection += 1;
    }
  }
  const union = gramsA.size + gramsB.size - intersection;
  return union > 0 ? intersection / union : 0;
}

/**
 * Retrieves up to Top-12 active (non-superseded) ancestry memories via hybrid
 * `sqlite-vec` / `FTS5` + `HippoRAG-Lite` PPR for background reconciliation.
 * Runs with `forActorFirewall: false` so background consolidation can also
 * deduplicate and supersede `holders: ["user"]` secrets cleanly (never exposed
 * to the Actor prompt).
 */
export async function findReconciliationCandidates(
  db: SqliteDb,
  deps: MemoryServiceDeps,
  input: FindReconciliationCandidatesInput,
): Promise<MemoryItemDto[]> {
  const rawLimit = input.limit ?? DEFAULT_RECONCILIATION_LIMIT;
  const limit = Number.isFinite(rawLimit)
    ? Math.max(1, Math.min(Math.floor(rawLimit), MAX_RECONCILIATION_LIMIT))
    : DEFAULT_RECONCILIATION_LIMIT;
  const effectiveDeps = deps.db === db ? deps : { ...deps, db };
  const result = await retrieveAncestryMemories(effectiveDeps, {
    sessionId: input.sessionId,
    queryText: input.queryText,
    contextQueryText: input.contextQueryText,
    limit,
    ancestryNodeIds: input.ancestryNodeIds,
    forActorFirewall: false,
    includeSuperseded: false,
    signal: input.signal,
  });
  const ranked = result.memories
    .filter((mem) => mem.characterId === input.characterId)
    .slice(0, limit);

  // Reserve up to RESERVED_BELIEF_RECONCILIATION_SLOTS (<= 3) for unresolved active beliefs
  // plus up to RESERVED_RECENT_RECONCILIATION_SLOTS (<= 2) from the immediately
  // preceding memory-bearing ancestor node so short-reaction follow-up turns still see
  // prior-turn rows for iterative `update` and spoken `belief -> fact` promotion.
  const beliefQuota = Math.min(RESERVED_BELIEF_RECONCILIATION_SLOTS, limit);
  const recentQuota =
    limit >= MIN_LIMIT_FOR_RECENT_RECONCILIATION_SLOTS &&
    input.ancestryNodeIds.length >= 2
      ? Math.min(RESERVED_RECENT_RECONCILIATION_SLOTS, limit - beliefQuota)
      : 0;
  const includedIds = new Set(ranked.map((mem) => mem.id));
  let includedBeliefCount = ranked.reduce(
    (sum, mem) => sum + (mem.epistemicType === "belief" ? 1 : 0),
    0,
  );
  if (includedBeliefCount >= beliefQuota && recentQuota <= 0) {
    return ranked;
  }

  const allAncestryRows = queryAncestryMemoryRows(
    db,
    input.sessionId,
    input.characterId,
    input.ancestryNodeIds,
  );
  if (allAncestryRows.length === 0) {
    return ranked;
  }
  const supersededIds = querySupersededMemoryIds(
    db,
    input.sessionId,
    allAncestryRows.map((row) => row.id),
    input.ancestryNodeIds,
  );
  const activeCharRows = allAncestryRows.filter(
    (row) => row.character_id === input.characterId && !supersededIds.has(row.id),
  );
  const merged = [...ranked];

  if (includedBeliefCount < beliefQuota) {
    const missingBeliefRows = activeCharRows
      .filter(
        (row) =>
          !includedIds.has(row.id) &&
          parseEpistemicType(row.epistemic_type) === "belief",
      )
      .sort((a, b) => {
        if (b.updated_at_ms !== a.updated_at_ms) {
          return b.updated_at_ms - a.updated_at_ms;
        }
        if (b.salience !== a.salience) {
          return b.salience - a.salience;
        }
        return b.id < a.id ? -1 : b.id > a.id ? 1 : 0;
      });

    for (const beliefRow of missingBeliefRows) {
      if (includedBeliefCount >= beliefQuota) {
        break;
      }
      const dto = memoryRowToDto(beliefRow, false);
      if (merged.length < limit) {
        merged.push(dto);
        includedIds.add(dto.id);
        includedBeliefCount += 1;
        continue;
      }
      let displaceIdx = -1;
      for (let idx = merged.length - 1; idx >= 0; idx -= 1) {
        if (merged[idx]?.epistemicType !== "belief") {
          displaceIdx = idx;
          break;
        }
      }
      if (displaceIdx === -1) {
        break;
      }
      const removed = merged.splice(displaceIdx, 1)[0];
      if (removed) {
        includedIds.delete(removed.id);
      }
      merged.push(dto);
      includedIds.add(dto.id);
      includedBeliefCount += 1;
    }
  }

  if (recentQuota > 0 && activeCharRows.length > 0) {
    const rowsBySourceNode = new Map<string, MemoryRow[]>();
    for (const row of activeCharRows) {
      if (!row.source_node_id) {
        continue;
      }
      const bucket = rowsBySourceNode.get(row.source_node_id);
      if (bucket) {
        bucket.push(row);
      } else {
        rowsBySourceNode.set(row.source_node_id, [row]);
      }
    }

    let prevMemoryNodeId: string | null = null;
    for (let i = input.ancestryNodeIds.length - 2; i >= 0; i -= 1) {
      const candidateNodeId = input.ancestryNodeIds[i];
      if (candidateNodeId && rowsBySourceNode.has(candidateNodeId)) {
        prevMemoryNodeId = candidateNodeId;
        break;
      }
    }

    if (prevMemoryNodeId !== null) {
      const prevRows = rowsBySourceNode.get(prevMemoryNodeId) ?? [];
      let includedRecentCount = merged.reduce(
        (sum, mem) => sum + (mem.sourceNodeId === prevMemoryNodeId ? 1 : 0),
        0,
      );
      if (includedRecentCount < recentQuota) {
        const missingPrevRows = prevRows
          .filter((row) => !includedIds.has(row.id))
          .sort((a, b) => {
            if (b.salience !== a.salience) {
              return b.salience - a.salience;
            }
            if (b.updated_at_ms !== a.updated_at_ms) {
              return b.updated_at_ms - a.updated_at_ms;
            }
            return b.id < a.id ? -1 : b.id > a.id ? 1 : 0;
          });

        for (const prevRow of missingPrevRows) {
          if (includedRecentCount >= recentQuota) {
            break;
          }
          const dto = memoryRowToDto(prevRow, false);
          if (merged.length < limit) {
            merged.push(dto);
            includedIds.add(dto.id);
            if (dto.epistemicType === "belief") {
              includedBeliefCount += 1;
            }
            includedRecentCount += 1;
            continue;
          }
          let displaceIdx = -1;
          for (let idx = merged.length - 1; idx >= 0; idx -= 1) {
            const existing = merged[idx];
            if (!existing || existing.sourceNodeId === prevMemoryNodeId) {
              continue;
            }
            if (
              existing.epistemicType === "belief" &&
              dto.epistemicType !== "belief" &&
              includedBeliefCount <= beliefQuota
            ) {
              continue;
            }
            displaceIdx = idx;
            break;
          }
          if (displaceIdx === -1) {
            break;
          }
          const removed = merged.splice(displaceIdx, 1)[0];
          if (removed) {
            includedIds.delete(removed.id);
            if (removed.epistemicType === "belief") {
              includedBeliefCount -= 1;
            }
          }
          merged.push(dto);
          includedIds.add(dto.id);
          if (dto.epistemicType === "belief") {
            includedBeliefCount += 1;
          }
          includedRecentCount += 1;
        }
      }
    }
  }

  return merged;
}

/**
 * Folds an `add` candidate into `skip` when an active memory on the same branch
 * has identical `epistemicType` + normalized `holders` and NFKC bigram/trigram
 * Jaccard similarity `>= 0.85`.
 */
export function normalizeAndFoldDuplicateCandidate(
  candidate: Extract<StagedMemoryOp, { readonly action: "add" }>,
  existingActive: readonly ActiveMemoryComparable[],
  threshold = DUPLICATE_JACCARD_THRESHOLD,
):
  | Extract<StagedMemoryOp, { readonly action: "add" }>
  | Extract<StagedMemoryOp, { readonly action: "skip" }> {
  const candidateNorm = normalizeForSimilarity(candidate.content);
  if (candidateNorm.length === 0) {
    return { action: "skip", salience: candidate.salience };
  }
  const candidateHoldersSig = holdersSignature(candidate.holders);
  let bestMatchId: string | null = null;
  let bestScore = -1;

  for (const existing of existingActive) {
    if (existing.epistemicType !== candidate.epistemicType) {
      continue;
    }
    if (holdersSignature(existing.holders) !== candidateHoldersSig) {
      continue;
    }
    const score = computeNgramJaccard(candidateNorm, existing.content);
    if (score >= threshold && score > bestScore) {
      bestScore = score;
      bestMatchId = existing.id;
    }
  }

  if (bestMatchId !== null) {
    return {
      action: "skip",
      targetMemoryId: bestMatchId,
      salience: candidate.salience,
    };
  }
  return candidate;
}

function rowToComparable(row: MemoryRow): ActiveMemoryComparable {
  return {
    id: row.id,
    content: row.content,
    epistemicType: parseEpistemicType(row.epistemic_type),
    holders: parseMemoryHoldersJson(row.holders_json),
  };
}

/**
 * Single-writer atomic `< 5ms` transaction kernel for `StagedMemoryOp[]`.
 * Caller MUST invoke inside `BEGIN IMMEDIATE` (`runImmediateTransaction`) after
 * all remote LLM and embedding I/O has finished.
 *
 * Invariants:
 * - Append-only tree-temporal graph: never mutates ancestor, manual,
 *   or global rows in place; `update` / `supersede` appends a new row plus a
 *   branch-scoped `supersedes` edge (`created_at_node_id = targetNodeId`).
 * - `skip` may raise `salience` ONLY when `source_node_id === targetNodeId`,
 *   `is_global === 0`, `session_id === sessionId`, and new salience is higher.
 * - Hallucinated or cross-branch `targetMemoryId` never crosses branch lines:
 *   emits a sanitized callback and degrades to `add` behind Jaccard fast-fold.
 */
export function applyStagedMemoryOpsInTx(
  conn: SqliteDb,
  args: ApplyStagedMemoryOpsInput,
): ApplyStagedMemoryOpsResult {
  const allAncestryRows = queryAncestryMemoryRows(
    conn,
    args.sessionId,
    args.characterId,
    args.ancestryNodeIds,
  );
  const supersededIds = querySupersededMemoryIds(
    conn,
    args.sessionId,
    allAncestryRows.map((row) => row.id),
    args.ancestryNodeIds,
  );

  const activeById = new Map<string, MemoryRow>();
  const activePool: ActiveMemoryComparable[] = [];
  for (const row of allAncestryRows) {
    if (supersededIds.has(row.id)) {
      continue;
    }
    activeById.set(row.id, row);
    activePool.push(rowToComparable(row));
  }

  const removeFromActivePool = (id: string) => {
    const idx = activePool.findIndex((item) => item.id === id);
    if (idx !== -1) {
      activePool.splice(idx, 1);
    }
  };

  const needsVec = args.ops.some(
    (item) => item.embedding !== null && item.embedding !== undefined,
  );
  const vecAvailable =
    needsVec && tryInitSqliteVec(conn, args.forceDisableVec ?? false);

  const insertMemoryStmt = conn.prepare(
    `INSERT INTO memories (
       id, session_id, character_id, source_node_id, is_global, category,
       content, salience, epistemic_type, holders_json, is_loop_carryover,
       embedding_model, embedding_dim, embedding_blob,
       version, created_at_ms, updated_at_ms
     ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, 0, ?, ?, ?, 1, ?, ?)`,
  );
  const insertFtsStmt = conn.prepare(
    "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
  );
  const selectMemoryStmt = conn.prepare("SELECT * FROM memories WHERE id = ?");
  const bumpSameNodeSalienceStmt = conn.prepare(
    `UPDATE memories
     SET salience = ?, version = version + 1, updated_at_ms = ?
     WHERE id = ? AND session_id = ? AND source_node_id = ? AND is_global = 0`,
  );
  const insertEdgeStmt = conn.prepare(
    `INSERT INTO memory_edges (
       id, session_id, source_memory_id, target_memory_id, relation, weight,
       created_at_node_id, created_at_ms
     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  );

  const applySameNodeSkip = (
    targetMemoryId: string | undefined,
    salience: number | undefined,
  ): void => {
    if (!targetMemoryId || salience === undefined) {
      return;
    }
    const row = activeById.get(targetMemoryId);
    if (
      !row ||
      row.is_global !== 0 ||
      row.session_id !== args.sessionId ||
      row.source_node_id !== args.targetNodeId
    ) {
      return;
    }
    const nextSalience = clampUnit(salience, row.salience);
    if (nextSalience <= row.salience) {
      return;
    }
    const now = nextWriteTimestampMs();
    bumpSameNodeSalienceStmt.run(
      nextSalience,
      now,
      row.id,
      args.sessionId,
      args.targetNodeId,
    );
    row.salience = nextSalience;
    row.version += 1;
    row.updated_at_ms = now;
    const dtoIdx = createdDtoIndexById.get(row.id);
    if (dtoIdx !== undefined) {
      createdDtos[dtoIdx] = memoryRowToDto(row, false);
    }
  };

  const createdDtos: MemoryItemDto[] = [];
  const createdDtoIndexById = new Map<string, number>();
  const supersededThisBatch = new Set<string>();
  let supersededCount = 0;
  let skippedCount = 0;
  let edgeCount = 0;

  const insertNewMemory = (
    prepared: PreparedStagedOp,
    fields: {
      readonly content: string;
      readonly category: MemoryCategory;
      readonly salience: number;
      readonly epistemicType: EpistemicType;
      readonly holders: readonly MemoryHolder[];
    },
  ): MemoryRow => {
    const memoryId = prepared.memoryId?.trim() || createId("mem");
    const salience = clampUnit(fields.salience, 0.7);
    const epistemicType = parseEpistemicType(fields.epistemicType);
    const normalizedHolders = normalizeMemoryHolders(fields.holders);
    const holdersJson = JSON.stringify(normalizedHolders);
    const embedding = prepared.embedding ?? null;
    const embeddingBlob = embedding ? float32ToBuffer(embedding.vector) : null;
    const now = nextWriteTimestampMs();

    insertMemoryStmt.run(
      memoryId,
      args.sessionId,
      args.characterId,
      args.targetNodeId,
      fields.category,
      fields.content,
      salience,
      epistemicType,
      holdersJson,
      embedding?.model ?? null,
      embedding?.dim ?? null,
      embeddingBlob,
      now,
      now,
    );
    insertFtsStmt.run(fields.content, memoryId, args.sessionId);
    if (embedding !== null) {
      upsertVecRowInTx(conn, memoryId, embedding, vecAvailable);
    }

    const row = selectMemoryStmt.get(memoryId) as MemoryRow;
    createdDtoIndexById.set(memoryId, createdDtos.length);
    createdDtos.push(memoryRowToDto(row, false));
    activeById.set(memoryId, row);
    activePool.push(rowToComparable(row));
    return row;
  };

  const tryAddWithFastFold = (
    prepared: PreparedStagedOp,
    candidate: Extract<StagedMemoryOp, { readonly action: "add" }>,
  ): void => {
    const folded = normalizeAndFoldDuplicateCandidate(candidate, activePool);
    if (folded.action === "skip") {
      applySameNodeSkip(folded.targetMemoryId, folded.salience);
      skippedCount += 1;
      return;
    }
    insertNewMemory(prepared, folded);
  };

  for (const prepared of args.ops) {
    const { op } = prepared;
    if (op.action === "skip") {
      applySameNodeSkip(op.targetMemoryId, op.salience);
      skippedCount += 1;
      continue;
    }

    const cleanContent = stripThinkTags(op.content).trim();
    if (cleanContent.length < 2) {
      continue;
    }
    const normalizedHolders = normalizeMemoryHolders(op.holders);
    const epistemicType = parseEpistemicType(op.epistemicType);
    const salience = clampUnit(op.salience, 0.7);

    if (op.action === "add") {
      tryAddWithFastFold(prepared, {
        action: "add",
        content: cleanContent,
        category: op.category,
        salience,
        epistemicType,
        holders: normalizedHolders,
      });
      continue;
    }

    // update | supersede
    const targetId = op.targetMemoryId.trim();
    const targetRow =
      targetId.length > 0 && !supersededThisBatch.has(targetId)
        ? activeById.get(targetId)
        : undefined;

    if (!targetRow) {
      args.onInvalidTargetMemoryId?.({
        action: op.action,
        reason: "invalid_target_memory_id",
      });
      tryAddWithFastFold(prepared, {
        action: "add",
        content: cleanContent,
        category: op.category,
        salience,
        epistemicType,
        holders: normalizedHolders,
      });
      continue;
    }

    // Validate optional extraTargetMemoryIds (hard cap <= 4, strictly active branch)
    const normalizedExtraIds: string[] = [];
    const seenExtraIds = new Set<string>([targetRow.id]);
    for (const rawExtraId of op.extraTargetMemoryIds ?? []) {
      const trimmedExtra = rawExtraId.trim();
      if (trimmedExtra.length === 0 || seenExtraIds.has(trimmedExtra)) {
        continue;
      }
      seenExtraIds.add(trimmedExtra);
      normalizedExtraIds.push(trimmedExtra);
      if (normalizedExtraIds.length >= MAX_EXTRA_SUPERSEDE_TARGETS) {
        break;
      }
    }
    const validExtraTargetRows: MemoryRow[] = [];
    for (const extraId of normalizedExtraIds) {
      const extraRow = !supersededThisBatch.has(extraId)
        ? activeById.get(extraId)
        : undefined;
      if (!extraRow) {
        args.onInvalidTargetMemoryId?.({
          action: op.action,
          reason: "invalid_target_memory_id",
        });
        continue;
      }
      validExtraTargetRows.push(extraRow);
    }

    // Fold exact-identical no-op updates (same normalized text, epistemicType, and holders)
    // ONLY when there are no extra targets being jointly superseded; still honor deliberate
    // small value edits (e.g. "407" -> "408").
    const isExactNoOp =
      validExtraTargetRows.length === 0 &&
      normalizeForSimilarity(cleanContent) ===
        normalizeForSimilarity(targetRow.content) &&
      epistemicType === parseEpistemicType(targetRow.epistemic_type) &&
      holdersSignature(normalizedHolders) ===
        holdersSignature(parseMemoryHoldersJson(targetRow.holders_json));
    if (isExactNoOp) {
      applySameNodeSkip(targetRow.id, salience);
      skippedCount += 1;
      continue;
    }

    const newRow = insertNewMemory(prepared, {
      content: cleanContent,
      category: op.category,
      salience,
      epistemicType,
      holders: normalizedHolders,
    });
    for (const oldRow of [targetRow, ...validExtraTargetRows]) {
      if (oldRow.id === newRow.id || supersededThisBatch.has(oldRow.id)) {
        continue;
      }
      insertEdgeStmt.run(
        createId("edge"),
        args.sessionId,
        newRow.id,
        oldRow.id,
        "supersedes",
        0.95,
        args.targetNodeId,
        nextWriteTimestampMs(),
      );
      edgeCount += 1;
      supersededCount += 1;
      supersededThisBatch.add(oldRow.id);
      activeById.delete(oldRow.id);
      removeFromActivePool(oldRow.id);
    }
  }

  return {
    memories: createdDtos,
    createdCount: createdDtos.length,
    supersededCount,
    skippedCount,
    edgeCount,
  };
}
