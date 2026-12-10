import type { LoopForkSessionInput, SessionDetailDto } from "@parallax/shared";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import {
  type LoopForkSessionHooks,
  SESSION_SUMMARY_SELECT,
  type SessionSummaryRow,
  getSessionDetail,
  nextWriteTimestampMs,
  resolveAncestryRows,
} from "./service.ts";

/**
 * Atomically forks a session back to `input.fromNodeId` as a time-loop branch
 * inside a single `< 5ms` `BEGIN IMMEDIATE` transaction:
 * - Verifies `sessionId` exists and `fromNodeId` belongs to `sessionId`.
 * - Clones the `root -> fromNodeId` linear node chain (preserving `state_snapshot_json`
 *   on `fromNodeId` and every ancestor node).
 * - Creates the new session with `loop_count = sourceSession.loop_count + 1`.
 * - Invokes `hooks.onAfterLoopForkInTx` so the `memory` single-writer slice clones
 *   ancestral non-global memories/edges and carries over active post-`fromNodeId`
 *   user-visible memories as `is_loop_carryover = 1, holders_json = '["user"]'`.
 */
export function loopForkSessionFromNode(
  db: SqliteDb,
  sessionId: string,
  input: LoopForkSessionInput,
  hooks?: LoopForkSessionHooks,
): SessionDetailDto {
  return runImmediateTransaction(db, (conn) => {
    const sourceSession = conn
      .prepare(`${SESSION_SUMMARY_SELECT} WHERE s.id = ?`)
      .get(sessionId) as SessionSummaryRow | undefined;

    if (!sourceSession) {
      throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
    }

    const targetNode = conn
      .prepare("SELECT id FROM message_nodes WHERE id = ? AND session_id = ?")
      .get(input.fromNodeId, sessionId) as { id: string } | undefined;

    if (!targetNode) {
      throw new AppError(
        404,
        "MESSAGE_NODE_NOT_FOUND",
        "Message node not found in this session.",
      );
    }

    const { chain } = resolveAncestryRows(conn, sessionId, input.fromNodeId);
    if (chain.length === 0) {
      throw new AppError(
        404,
        "MESSAGE_NODE_NOT_FOUND",
        "Message node not found in this session.",
      );
    }

    const activeAncestryNodeIds =
      sourceSession.active_leaf_id !== null &&
      sourceSession.active_leaf_id.length > 0
        ? resolveAncestryRows(
            conn,
            sessionId,
            sourceSession.active_leaf_id,
          ).chain.map((node) => node.id)
        : [];

    const idMap = new Map<string, string>();
    for (const node of chain) {
      idMap.set(node.id, createId("msg"));
    }

    const newSessionId = createId("sess");
    const clonedLeafId = idMap.get(input.fromNodeId) ?? null;
    const nextLoopCount = sourceSession.loop_count + 1;
    const now = nextWriteTimestampMs();
    const requestedTitle = input.title?.trim() ?? "";
    const forkedTitle =
      requestedTitle.length > 0
        ? requestedTitle
        : `${sourceSession.title} (轮回 #${String(nextLoopCount)})`.slice(
            0,
            160,
          );

    conn
      .prepare(
        `INSERT INTO sessions (
           id, character_id, persona_id, title, active_leaf_id,
           sampling_params_json, loop_count, version, created_at_ms, updated_at_ms
         ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(
        newSessionId,
        sourceSession.character_id,
        sourceSession.persona_id,
        forkedTitle,
        clonedLeafId,
        sourceSession.sampling_params_json,
        nextLoopCount,
        now,
        now,
      );

    const preserveExtractedAt = hooks?.onAfterLoopForkInTx !== undefined;
    const insertNodeStmt = conn.prepare(
      `INSERT INTO message_nodes (
         id, session_id, parent_id, role, content, sibling_index,
         greeting_index, starred, metadata_json, state_snapshot_json,
         episode_summary, memory_extracted_at, version, created_at_ms, updated_at_ms
       ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
    );

    for (const node of chain) {
      const clonedId = idMap.get(node.id);
      if (!clonedId) {
        continue;
      }
      const clonedParentId =
        node.parent_id !== null ? (idMap.get(node.parent_id) ?? null) : null;

      insertNodeStmt.run(
        clonedId,
        newSessionId,
        clonedParentId,
        node.role,
        node.content,
        node.greeting_index,
        node.starred,
        node.metadata_json,
        node.state_snapshot_json,
        node.episode_summary,
        preserveExtractedAt && !hooks?.isNodeExtracting?.(node.id)
          ? node.memory_extracted_at
          : null,
        node.created_at_ms,
        now,
      );
    }

    hooks?.onAfterLoopForkInTx?.(conn, {
      sourceSessionId: sessionId,
      targetSessionId: newSessionId,
      fromNodeId: input.fromNodeId,
      nodeIdMap: idMap,
      activeAncestryNodeIds,
    });

    return getSessionDetail(conn, newSessionId);
  });
}
