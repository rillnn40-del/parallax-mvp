import type { MemoryHolder } from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { cosineSimilarity } from "./embeddings.ts";
import { clampUnit, parseMemoryHoldersJson } from "./vec-store.ts";

export interface SupersedesEdgeLike {
  readonly targetMemoryId: string;
  readonly relation: string;
  readonly createdAtNodeId: string | null;
}

export interface SafeAssociativeEdge {
  readonly sourceMemoryId: string;
  readonly targetMemoryId: string;
  readonly weight: number;
}

export interface EpistemicPprResult {
  /** Propagated associative mass gained strictly via safe graph walks (excluding self-restart). */
  readonly propagatedGainById: Map<string, number>;
  /** Top associative node IDs ordered descending by propagated gain (`>= minGain`). */
  readonly rankedNodeIds: readonly string[];
}

export const DEFAULT_PPR_DAMPING = 0.3;
export const DEFAULT_PPR_ITERATIONS = 3;
export const DEFAULT_PPR_MAX_SEEDS = 8;
export const DEFAULT_PPR_MIN_GAIN = 0.005;
export const DEFAULT_PPR_MAX_RESULTS = 12;

const SPARSE_SEMANTIC_EDGE_MIN_COSINE = 0.62;
const SPARSE_SEMANTIC_EDGE_PERCENTILE = 0.85;
const SPARSE_SEMANTIC_EDGE_MAX_DEGREE = 2;
const SPARSE_SEMANTIC_EDGE_MAX_NODES = 300;

interface RawSupersedesEdgeRow {
  target_memory_id: string;
  created_at_node_id: string | null;
}

/**
 * Returns true when a memory is visible to the character Actor under the
 * asymmetric epistemic firewall (`holders` includes `"*"` or `"char"`).
 */
export function isMemoryVisibleToActor(
  holders: readonly MemoryHolder[],
): boolean {
  return holders.includes("*") || holders.includes("char");
}

/**
 * Returns true when a memory is visible to the user (`holders` includes `"*"`
 * or `"user"`), e.g. for time-loop carryover extraction.
 */
export function isMemoryVisibleToUser(
  holders: readonly MemoryHolder[],
): boolean {
  return holders.includes("*") || holders.includes("user");
}

/**
 * Resolves the set of memory IDs invalidated on the given branch ancestry by
 * incoming `supersedes` edges whose `createdAtNodeId` is `null` or inside `ancestryNodeIds`.
 */
export function resolveSupersededMemoryIds(
  edges: readonly SupersedesEdgeLike[],
  ancestryNodeIds: ReadonlySet<string> | readonly string[],
): Set<string> {
  const ancestrySet =
    ancestryNodeIds instanceof Set
      ? ancestryNodeIds
      : new Set<string>(ancestryNodeIds);
  const superseded = new Set<string>();
  for (const edge of edges) {
    if (edge.relation !== "supersedes") {
      continue;
    }
    if (edge.createdAtNodeId === null || ancestrySet.has(edge.createdAtNodeId)) {
      superseded.add(edge.targetMemoryId);
    }
  }
  return superseded;
}

/**
 * Queries SQLite for `supersedes` edges in `sessionId` and returns the subset
 * of `candidateIds` that are superseded on `ancestryNodeIds`.
 */
export function querySupersededMemoryIds(
  db: SqliteDb,
  sessionId: string,
  candidateIds: readonly string[],
  ancestryNodeIds: readonly string[],
): Set<string> {
  if (candidateIds.length === 0) {
    return new Set();
  }
  const rows = db
    .prepare(
      `SELECT target_memory_id, created_at_node_id
       FROM memory_edges
       WHERE session_id = ?
         AND relation = 'supersedes'`,
    )
    .all(sessionId) as RawSupersedesEdgeRow[];

  if (rows.length === 0) {
    return new Set();
  }

  const candidateSet = new Set(candidateIds);
  const ancestrySet = new Set(ancestryNodeIds);
  const superseded = new Set<string>();
  for (const row of rows) {
    if (!candidateSet.has(row.target_memory_id)) {
      continue;
    }
    if (
      row.created_at_node_id === null ||
      ancestrySet.has(row.created_at_node_id)
    ) {
      superseded.add(row.target_memory_id);
    }
  }
  return superseded;
}

interface RawRestrictedMemoryRow {
  source_node_id: string | null;
  holders_json: string | null;
}

interface RawNodeParentRow {
  id: string;
  parent_id: string | null;
  role: string;
}

/**
 * Returns dialog node IDs on `ancestryNodeIds` linked to any non-global session
 * memory that fails `isMemoryVisibleToActor` (fail-closed: e.g. `["user"]` or
 * corrupted `holders_json`). Because extraction stamps memories from a
 * `(user, assistant)` exchange onto the confirmed `assistant` node, restricting
 * an `assistant` source node also restricts its immediately preceding `user`
 * node along `parent_id` (even when the assistant node is still in-window).
 *
 * Superseded rows remain restricted intentionally so updating or partially
 * revealing a secret never re-exposes the original raw user turn.
 */
export function queryActorRestrictedTurnNodeIds(
  db: SqliteDb,
  sessionId: string,
  ancestryNodeIds: readonly string[],
): Set<string> {
  if (ancestryNodeIds.length === 0) {
    return new Set();
  }
  const rows = db
    .prepare(
      `SELECT source_node_id, holders_json
       FROM memories
       WHERE session_id = ?
         AND is_global = 0
         AND source_node_id IS NOT NULL`,
    )
    .all(sessionId) as RawRestrictedMemoryRow[];
  if (rows.length === 0) {
    return new Set();
  }

  const ancestrySet = new Set(ancestryNodeIds);
  const restrictedSources = new Set<string>();
  for (const row of rows) {
    if (row.source_node_id === null || !ancestrySet.has(row.source_node_id)) {
      continue;
    }
    if (!isMemoryVisibleToActor(parseMemoryHoldersJson(row.holders_json))) {
      restrictedSources.add(row.source_node_id);
    }
  }
  if (restrictedSources.size === 0) {
    return restrictedSources;
  }

  const restricted = new Set<string>(restrictedSources);
  const selectNode = db.prepare(
    `SELECT id, parent_id, role
     FROM message_nodes
     WHERE id = ? AND session_id = ?`,
  );
  for (const sourceId of restrictedSources) {
    const sourceNode = selectNode.get(sourceId, sessionId) as
      | RawNodeParentRow
      | undefined;
    if (!sourceNode || sourceNode.role !== "assistant") {
      continue;
    }
    let cursorId = sourceNode.parent_id;
    const visited = new Set<string>([sourceNode.id]);
    while (cursorId !== null && !visited.has(cursorId)) {
      visited.add(cursorId);
      const parent = selectNode.get(cursorId, sessionId) as
        | RawNodeParentRow
        | undefined;
      if (!parent || parent.role === "assistant") {
        break;
      }
      if (parent.role === "user") {
        restricted.add(parent.id);
        break;
      }
      cursorId = parent.parent_id;
    }
  }
  return restricted;
}

interface RawAssociativeEdgeRow {
  source_memory_id: string;
  target_memory_id: string;
  weight: number;
  created_at_node_id: string | null;
}

function compareCodePoints(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/**
 * Queries branch-scoped non-`supersedes` associative edges strictly inside
 * `safeCandidateIds` (which must already exclude superseded rows and any rows
 * hidden by the Actor epistemic `holders` firewall).
 */
export function querySafeAssociativeEdges(
  db: SqliteDb,
  sessionId: string,
  safeCandidateIds: ReadonlySet<string>,
  ancestryNodeIds: readonly string[],
): SafeAssociativeEdge[] {
  if (safeCandidateIds.size < 2) {
    return [];
  }
  const rows = db
    .prepare(
      `SELECT source_memory_id, target_memory_id, weight, created_at_node_id
       FROM memory_edges
       WHERE session_id = ?
         AND relation != 'supersedes'`,
    )
    .all(sessionId) as RawAssociativeEdgeRow[];
  if (rows.length === 0) {
    return [];
  }

  const ancestrySet = new Set(ancestryNodeIds);
  const edges: SafeAssociativeEdge[] = [];
  for (const row of rows) {
    if (
      row.source_memory_id === row.target_memory_id ||
      !safeCandidateIds.has(row.source_memory_id) ||
      !safeCandidateIds.has(row.target_memory_id)
    ) {
      continue;
    }
    if (
      row.created_at_node_id !== null &&
      !ancestrySet.has(row.created_at_node_id)
    ) {
      continue;
    }
    edges.push({
      sourceMemoryId: row.source_memory_id,
      targetMemoryId: row.target_memory_id,
      weight: Math.max(0.05, clampUnit(row.weight, 0.5)),
    });
  }
  return edges;
}

/**
 * Derives lightweight, read-only sparse semantic edges strictly over already-filtered
 * `safeCandidateIds` embeddings (`cos >= max(0.62, p85)`, degree `<= 2`), giving
 * HippoRAG-2 style associative recall even before explicit causal edges exist while
 * never crossing firewall or superseded boundaries.
 */
export function deriveSafeSparseSemanticEdges(
  candidates: ReadonlyArray<{
    readonly id: string;
    readonly embedding: Float32Array | null;
  }>,
  existingEdges: readonly SafeAssociativeEdge[],
): SafeAssociativeEdge[] {
  const embedded = candidates
    .filter(
      (c): c is { readonly id: string; readonly embedding: Float32Array } =>
        c.embedding !== null && c.embedding.length > 0,
    )
    .slice(0, SPARSE_SEMANTIC_EDGE_MAX_NODES);
  if (embedded.length < 2) {
    return [];
  }

  const connectedPairs = new Set<string>();
  const degree = new Map<string, number>();
  for (const edge of existingEdges) {
    const [a, b] =
      edge.sourceMemoryId < edge.targetMemoryId
        ? [edge.sourceMemoryId, edge.targetMemoryId]
        : [edge.targetMemoryId, edge.sourceMemoryId];
    connectedPairs.add(`${a}\0${b}`);
    degree.set(a, (degree.get(a) ?? 0) + 1);
    degree.set(b, (degree.get(b) ?? 0) + 1);
  }

  const pairs: Array<{ readonly a: string; readonly b: string; readonly sim: number }> = [];
  for (let i = 0; i < embedded.length; i += 1) {
    const left = embedded[i]!;
    for (let j = i + 1; j < embedded.length; j += 1) {
      const right = embedded[j]!;
      if (left.embedding.length !== right.embedding.length) {
        continue;
      }
      const [a, b] = left.id < right.id ? [left.id, right.id] : [right.id, left.id];
      if (connectedPairs.has(`${a}\0${b}`)) {
        continue;
      }
      const sim = cosineSimilarity(left.embedding, right.embedding);
      if (Number.isFinite(sim)) {
        pairs.push({ a, b, sim });
      }
    }
  }
  if (pairs.length === 0) {
    return [];
  }

  pairs.sort((x, y) => {
    if (y.sim !== x.sim) {
      return y.sim - x.sim;
    }
    const cmpA = compareCodePoints(x.a, y.a);
    return cmpA !== 0 ? cmpA : compareCodePoints(x.b, y.b);
  });

  const cutoffRank = Math.floor(
    (pairs.length - 1) * (1 - SPARSE_SEMANTIC_EDGE_PERCENTILE),
  );
  const threshold = Math.max(
    SPARSE_SEMANTIC_EDGE_MIN_COSINE,
    pairs[cutoffRank]?.sim ?? SPARSE_SEMANTIC_EDGE_MIN_COSINE,
  );
  const maxNewEdges = Math.max(1, embedded.length);
  const derived: SafeAssociativeEdge[] = [];

  for (const pair of pairs) {
    if (pair.sim < threshold || derived.length >= maxNewEdges) {
      break;
    }
    const degA = degree.get(pair.a) ?? 0;
    const degB = degree.get(pair.b) ?? 0;
    if (
      degA >= SPARSE_SEMANTIC_EDGE_MAX_DEGREE ||
      degB >= SPARSE_SEMANTIC_EDGE_MAX_DEGREE
    ) {
      continue;
    }
    const scaledWeight = clampUnit(
      0.25 + ((pair.sim - threshold) / Math.max(1e-6, 1 - threshold)) * 0.6,
      0.5,
    );
    derived.push({
      sourceMemoryId: pair.a,
      targetMemoryId: pair.b,
      weight: scaledWeight,
    });
    degree.set(pair.a, degA + 1);
    degree.set(pair.b, degB + 1);
  }

  return derived;
}

/**
 * Runs conservative damped Personalized PageRank strictly over the pre-filtered
 * safe epistemic subgraph `G_safe = (safeCandidateIds, edges)`. Seeds must come
 * exclusively from positive query-matched signals (never salience alone) so
 * out-of-domain queries cannot trigger phantom graph propagation.
 */
export function runEpistemicPpr(args: {
  readonly safeCandidateIds: ReadonlySet<string>;
  readonly seedScores: ReadonlyMap<string, number>;
  readonly edges: readonly SafeAssociativeEdge[];
  readonly damping?: number;
  readonly iterations?: number;
  readonly maxSeeds?: number;
  readonly minGain?: number;
  readonly maxResults?: number;
}): EpistemicPprResult {
  const propagatedGainById = new Map<string, number>();
  if (
    args.safeCandidateIds.size < 2 ||
    args.seedScores.size === 0 ||
    args.edges.length === 0
  ) {
    return { propagatedGainById, rankedNodeIds: [] };
  }

  const damping = Math.max(
    0.05,
    Math.min(0.85, args.damping ?? DEFAULT_PPR_DAMPING),
  );
  const iterations = Math.max(
    1,
    Math.min(10, Math.floor(args.iterations ?? DEFAULT_PPR_ITERATIONS)),
  );
  const maxSeeds = Math.max(1, Math.floor(args.maxSeeds ?? DEFAULT_PPR_MAX_SEEDS));
  const minGain = Math.max(1e-6, args.minGain ?? DEFAULT_PPR_MIN_GAIN);
  const maxResults = Math.max(
    1,
    Math.floor(args.maxResults ?? DEFAULT_PPR_MAX_RESULTS),
  );

  // Build undirected weighted adjacency strictly within `safeCandidateIds`
  const adj = new Map<string, Map<string, number>>();
  for (const edge of args.edges) {
    if (
      edge.sourceMemoryId === edge.targetMemoryId ||
      !args.safeCandidateIds.has(edge.sourceMemoryId) ||
      !args.safeCandidateIds.has(edge.targetMemoryId)
    ) {
      continue;
    }
    const w = Math.max(0.05, Math.min(1.0, edge.weight));
    let fromSrc = adj.get(edge.sourceMemoryId);
    if (!fromSrc) {
      fromSrc = new Map();
      adj.set(edge.sourceMemoryId, fromSrc);
    }
    fromSrc.set(
      edge.targetMemoryId,
      Math.max(fromSrc.get(edge.targetMemoryId) ?? 0, w),
    );

    let fromDst = adj.get(edge.targetMemoryId);
    if (!fromDst) {
      fromDst = new Map();
      adj.set(edge.targetMemoryId, fromDst);
    }
    fromDst.set(
      edge.sourceMemoryId,
      Math.max(fromDst.get(edge.sourceMemoryId) ?? 0, w),
    );
  }
  if (adj.size === 0) {
    return { propagatedGainById, rankedNodeIds: [] };
  }

  // Select top positive query seeds that exist in `safeCandidateIds`
  const validSeeds = Array.from(args.seedScores.entries())
    .filter(([id, score]) => args.safeCandidateIds.has(id) && score > 0)
    .toSorted((a, b) =>
      b[1] !== a[1] ? b[1] - a[1] : compareCodePoints(a[0], b[0]),
    )
    .slice(0, maxSeeds);
  if (validSeeds.length === 0) {
    return { propagatedGainById, rankedNodeIds: [] };
  }

  let seedSum = 0;
  for (const [, score] of validSeeds) {
    seedSum += score;
  }
  if (seedSum <= 1e-12) {
    return { propagatedGainById, rankedNodeIds: [] };
  }

  const personalization = new Map<string, number>();
  for (const [id, score] of validSeeds) {
    personalization.set(id, score / seedSum);
  }

  // Row-normalized outgoing transition totals
  const outWeightSum = new Map<string, number>();
  for (const [nodeId, neighbors] of adj) {
    let total = 0;
    for (const w of neighbors.values()) {
      total += w;
    }
    if (total > 0) {
      outWeightSum.set(nodeId, total);
    }
  }

  let current = new Map<string, number>(personalization);
  for (let step = 0; step < iterations; step += 1) {
    const next = new Map<string, number>();
    for (const [id, pVal] of personalization) {
      next.set(id, (1 - damping) * pVal);
    }
    for (const [u, mass] of current) {
      if (mass <= 1e-12) {
        continue;
      }
      const neighbors = adj.get(u);
      const denom = outWeightSum.get(u);
      if (!neighbors || !denom) {
        continue;
      }
      const propagated = damping * mass;
      for (const [v, w] of neighbors) {
        next.set(v, (next.get(v) ?? 0) + propagated * (w / denom));
      }
    }
    current = next;
  }

  const gained: Array<readonly [string, number]> = [];
  for (const [id, mass] of current) {
    const selfRestart = (1 - damping) * (personalization.get(id) ?? 0);
    const gain = mass - selfRestart;
    if (gain >= minGain) {
      propagatedGainById.set(id, gain);
      gained.push([id, gain]);
    }
  }

  gained.sort((a, b) =>
    Math.abs(b[1] - a[1]) > 1e-12
      ? b[1] - a[1]
      : compareCodePoints(a[0], b[0]),
  );

  return {
    propagatedGainById,
    rankedNodeIds: gained.slice(0, maxResults).map(([id]) => id),
  };
}
