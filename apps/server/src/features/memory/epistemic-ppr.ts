import type { MemoryHolder } from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { parseMemoryHoldersJson } from "./vec-store.ts";

export interface SupersedesEdgeLike {
  readonly targetMemoryId: string;
  readonly relation: string;
  readonly createdAtNodeId: string | null;
}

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
