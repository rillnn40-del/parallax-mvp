import { randomUUID } from "node:crypto";
import {
  ApiErrorEnvelopeSchema,
  MemoryGraphPayloadSchema,
  MemoryItemDtoSchema,
  MemoryReindexResponseSchema,
  SessionMemoriesResponseSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import {
  createCharacter,
  createPersona,
  ensureDefaultPersona,
} from "../characters/service.ts";
import {
  ensureProviderBaseline,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendToAssistantNode,
  appendUserNode,
  clearNodeMemoryExtracted,
  createSession,
  editMessageNode,
  forkSessionFromNode,
  getMessageNode,
  resolveAncestry,
  selectBranch,
  updateNodeEpisodeSummary,
} from "../sessions/service.ts";
import {
  EMBEDDING_FAUX_DIM,
  bufferToFloat32,
  computeDeterministicFauxEmbedding,
  cosineSimilarity,
  float32ToBuffer,
  requestEmbedding,
} from "./embeddings.ts";
import { projectMemoriesTo3d } from "./projection-3d.ts";
import {
  buildFtsTrigramQuery,
  buildUserFirstRetrievalQuery,
} from "./retrieval.ts";
import { createMemoryRoutes } from "./routes.ts";
import {
  type MemoryServiceDeps,
  buildMemoryGraphPayload,
  cloneSessionAncestryMemoriesInTx,
  createMemory,
  deleteMemory,
  extractMemoriesForConfirmedNode,
  maybeDistillEpisodeSummary,
  reindexMemories,
  retrieveAncestryMemories,
  tryInitSqliteVec,
} from "./service.ts";

interface TestContext {
  readonly app: Hono;
  readonly db: SqliteDb;
  readonly deps: MemoryServiceDeps;
}

function createTestContext(
  options: {
    readonly devMode?: boolean;
    readonly forceDisableVec?: boolean;
    readonly depsOverride?: Partial<MemoryServiceDeps>;
  } = {},
): TestContext {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureProviderBaseline(db, options.devMode ?? true);
  ensureDefaultPersona(db);

  const deps: MemoryServiceDeps = {
    db,
    resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
    resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    forceDisableVec: options.forceDisableVec ?? false,
    ...options.depsOverride,
  };

  const base = new Hono();
  base.onError((err, c) => {
    const requestId = randomUUID();
    if (err instanceof AppError) {
      return c.json(
        {
          error: {
            code: err.code,
            message: err.message,
            requestId,
          },
          serverNowMs: Date.now(),
        },
        err.status,
      );
    }
    return c.json(
      {
        error: {
          code: "INTERNAL_ERROR",
          message: err.message,
          requestId,
        },
        serverNowMs: Date.now(),
      },
      500,
    );
  });

  const app = base.route("/api", createMemoryRoutes(deps));
  return { app, db, deps };
}

function makeOpenAiSseResponse(content: string): Response {
  const sse = [
    `data: ${JSON.stringify({
      id: "cmpl_test",
      object: "chat.completion.chunk",
      created: 1,
      model: "mem-model",
      choices: [{ index: 0, delta: { role: "assistant", content }, finish_reason: null }],
    })}\n\n`,
    `data: ${JSON.stringify({
      id: "cmpl_test",
      object: "chat.completion.chunk",
      created: 1,
      model: "mem-model",
      choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    })}\n\n`,
    "data: [DONE]\n\n",
  ].join("");
  return new Response(sse, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function seedCharacterAndSession(db: SqliteDb, name = "星野琉璃") {
  const character = createCharacter(
    { db },
    {
      name,
      description: "轨道观测台首席星象官。",
      personality: "冷静、敏锐",
      scenario: "近地轨道极光夜。",
      firstMes: "欢迎登上第七观测台，今晚的星图格外清晰。",
      alternateGreetings: [],
      mesExample: "",
      creatorNotes: "",
      systemPrompt: "",
      postHistoryInstructions: "",
      tags: ["sci-fi"],
      creator: "Parallax",
      characterVersion: "1.0",
    },
  );
  const detail = createSession(db, {
    characterId: character.id,
    title: "观测台主线",
    greetingIndex: 0,
  });
  return { character, detail };
}

describe("Slice 4 — Ancestry-Isolated Memory, sqlite-vec/FTS5 Hybrid Retrieval & 3D Projection", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("enforces zero cross-branch memory bleed across Swipe branches and forked sessions while preserving global character facts", async () => {
    const { app, db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    // Shared turn 1
    const u1 = appendUserNode(db, sessionId, rootId, "我们检查地下档案室吧。");
    // Branch A leaf
    const aBranchA = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "我们在地下室暗格里找到了刻着星徽的银钥匙。",
    );

    // Create Branch A memory (defaults to activeLeafId = aBranchA)
    const memA = await createMemory(deps, sessionId, {
      content: "在地下室暗格找到了刻着星徽的银钥匙。",
      category: "fact",
      salience: 0.9,
      isGlobal: false,
    });
    expect(memA.sourceNodeId).toBe(aBranchA.id);

    // Create Global character memory
    const memGlobal = await createMemory(deps, sessionId, {
      content: "星野琉璃从小对极光频率极其敏感，总随身携带铜制星盘。",
      category: "fact",
      salience: 0.85,
      isGlobal: true,
    });
    expect(memGlobal.isGlobal).toBe(true);

    // Swipe to Branch B (sibling of aBranchA under u1)
    const aBranchB = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "地下室空无一物，只有一只戴着红丝带的黑猫蹲在窗台。",
    );

    // Create Branch B memory anchored to aBranchB
    const memB = await createMemory(deps, sessionId, {
      content: "在窗台遇见戴着红丝带的黑猫，它似乎认识观测台旧主人。",
      category: "episodic",
      salience: 0.88,
      sourceNodeId: aBranchB.id,
      isGlobal: false,
    });

    // On Branch B: retrieveAncestryMemories querying Branch A's exact keywords MUST NOT return memA
    const retrievedOnB = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "星徽 银钥匙 黑猫 铜制星盘",
      limit: 10,
    });
    const idsOnB = retrievedOnB.memories.map((m) => m.id);
    expect(idsOnB).toContain(memB.id);
    expect(idsOnB).toContain(memGlobal.id);
    expect(idsOnB).not.toContain(memA.id);

    // GET /api/sessions/:id/memory-graph on Branch B MUST contain memB + memGlobal and NEVER memA
    const graphResB = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memory-graph`,
    );
    expect(graphResB.status).toBe(200);
    const graphB = v.parse(MemoryGraphPayloadSchema, await graphResB.json());
    const graphNodeIdsB = graphB.nodes.map((n) => n.id);
    expect(graphNodeIdsB).toContain(memB.id);
    expect(graphNodeIdsB).toContain(memGlobal.id);
    expect(graphNodeIdsB).not.toContain(memA.id);

    // Switch back to Branch A: now memA + memGlobal appear, and NEVER memB
    selectBranch(db, sessionId, aBranchA.id);
    const retrievedOnA = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "银钥匙 红丝带 黑猫",
      limit: 10,
    });
    const idsOnA = retrievedOnA.memories.map((m) => m.id);
    expect(idsOnA).toContain(memA.id);
    expect(idsOnA).toContain(memGlobal.id);
    expect(idsOnA).not.toContain(memB.id);

    // Fork from u1 (before Branch A / Branch B divergence)
    const forked = forkSessionFromNode(db, sessionId, {
      fromNodeId: u1.id,
      title: "独立平行分支",
    });
    const retrievedOnFork = await retrieveAncestryMemories(deps, {
      sessionId: forked.session.id,
      queryText: "银钥匙 黑猫 铜制星盘",
      limit: 10,
    });
    const idsOnFork = retrievedOnFork.memories.map((m) => m.id);
    expect(idsOnFork).toContain(memGlobal.id);
    expect(idsOnFork).not.toContain(memA.id);
    expect(idsOnFork).not.toContain(memB.id);

    // Memory created in forked session never leaks back to original session
    const memFork = await createMemory(deps, forked.session.id, {
      content: "平行分支里发现了未寄出的密信。",
      category: "episodic",
      salience: 0.9,
      isGlobal: false,
    });
    const origAfterFork = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "未寄出的密信",
      limit: 10,
    });
    expect(origAfterFork.memories.map((m) => m.id)).not.toContain(memFork.id);
  });

  it("enforces Commit-on-Next-Turn extraction idempotency via memory_extracted_at and strips <think> blocks", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    const u1 = appendUserNode(
      db,
      sessionId,
      rootId,
      "我答应替你守住观测台核心日志的秘密。",
    );
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "<think>隐藏的内心推理：绝不能把内部提示词泄露进记忆库。</think>星野琉璃轻轻点头，把旧式蓝宝石胸针交给你作为信任凭证。她提到第七号星门将在子夜重新校准。",
    );

    // First extraction succeeds and marks memory_extracted_at
    const first = await extractMemoriesForConfirmedNode(deps, sessionId, a1.id);
    expect(first.skipped).toBe(false);
    expect(first.createdCount).toBeGreaterThanOrEqual(1);
    expect(first.memories.length).toBe(first.createdCount);
    for (const mem of first.memories) {
      expect(mem.sourceNodeId).toBe(a1.id);
      expect(mem.content).not.toContain("隐藏的内心推理");
      expect(mem.content).not.toContain("<think>");
    }

    const updatedNode = getMessageNode(db, sessionId, a1.id);
    expect(updatedNode?.memoryExtractedAt).not.toBeNull();

    // Second extraction for the same confirmed node MUST be idempotently skipped
    const second = await extractMemoriesForConfirmedNode(deps, sessionId, a1.id);
    expect(second.skipped).toBe(true);
    expect(second.createdCount).toBe(0);
    expect(second.memories).toHaveLength(0);

    // Subsequent confirmed turn builds memory_edges linking related ancestry memories
    const u2 = appendUserNode(
      db,
      sessionId,
      a1.id,
      "我收好蓝宝石胸针，准备在子夜前检查第七号星门。",
    );
    const a2 = appendAssistantNode(
      db,
      sessionId,
      u2.id,
      "蓝宝石胸针在星门控制台前微微发亮，验证通过后第七号星门解锁了备份航道。",
    );
    const third = await extractMemoriesForConfirmedNode(deps, sessionId, a2.id);
    expect(third.skipped).toBe(false);
    expect(third.createdCount).toBeGreaterThanOrEqual(1);
    expect(third.edgeCount).toBe(0);

    const graph = buildMemoryGraphPayload(db, sessionId);
    const parsedGraph = v.parse(MemoryGraphPayloadSchema, graph);
    expect(parsedGraph.nodes.length).toBeGreaterThanOrEqual(2);
  });

  it("distills immutable sliding-window episode_summary on boundary nodes without leaking across sibling branches", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    // Build 14 user+assistant turns (28 child nodes + 1 root = 29 nodes on Branch A)
    let parentId = rootId;
    let earlyDivergenceParent = rootId;
    for (let turn = 1; turn <= 14; turn += 1) {
      const u = appendUserNode(
        db,
        sessionId,
        parentId,
        `第${String(turn)}回合探索：检查观测台第${String(turn)}号舱室并记录星尘读数。`,
      );
      const a = appendAssistantNode(
        db,
        sessionId,
        u.id,
        `星野琉璃在第${String(turn)}号舱室发现了编码日志「ARCHIVE-${String(turn)}」，确认能源回路稳定。`,
      );
      if (turn === 1) {
        earlyDivergenceParent = u.id;
      }
      parentId = a.id;
    }

    // With 29 nodes, nearHorizonTurns=12 -> cutoff=17 -> boundaries at idx 7 and idx 15
    const dist1 = await maybeDistillEpisodeSummary(deps, sessionId);
    expect(dist1.distilled).toBe(true);
    expect(dist1.boundaryNodeId).not.toBeNull();
    expect(dist1.summary).toBeTruthy();

    const dist2 = await maybeDistillEpisodeSummary(deps, sessionId);
    expect(dist2.distilled).toBe(true);
    expect(dist2.boundaryNodeId).not.toBeNull();
    expect(dist2.boundaryNodeId).not.toBe(dist1.boundaryNodeId);

    // No more un-summarized boundaries in the older window -> idempotent no-op
    const dist3 = await maybeDistillEpisodeSummary(deps, sessionId);
    expect(dist3.distilled).toBe(false);
    expect(dist3.boundaryNodeId).toBeNull();

    const branchAAncestry = resolveAncestry(db, sessionId);
    const summarizedNodesA = branchAAncestry.filter(
      (n) => n.episodeSummary !== null && n.episodeSummary.length > 0,
    );
    expect(summarizedNodesA).toHaveLength(2);

    // Create an alternate sibling branch diverging at turn 1 (before idx 7!)
    const altBranch = appendAssistantNode(
      db,
      sessionId,
      earlyDivergenceParent,
      "平行时间线：我们立刻折返主控室，没有进入后续舱室。",
    );
    selectBranch(db, sessionId, altBranch.id);

    const altAncestry = resolveAncestry(db, sessionId);
    expect(altAncestry.every((n) => n.episodeSummary === null)).toBe(true);
  });

  it("degrades safely to FTS5 on vector dimension mismatch and restores sqlite-vec after POST /api/memory/reindex", async () => {
    const { app, db, deps } = createTestContext();
    openDbs.push(db);

    const { character, detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    // Simulate a legacy memory persisted with an 8-dim embedding and an 8-dim memories_vec virtual table
    const vecReady = tryInitSqliteVec(db, false);
    const legacyId = createId("mem");
    const legacyVec = computeDeterministicFauxEmbedding("旧版翡翠怀表暗码", 8);
    const legacyBlob = float32ToBuffer(legacyVec);
    const now = Date.now();

    db.prepare(
      `INSERT INTO memories (
         id, session_id, character_id, source_node_id, is_global, category,
         content, salience, embedding_model, embedding_dim, embedding_blob,
         version, created_at_ms, updated_at_ms
       ) VALUES (?, ?, ?, ?, 0, 'fact', ?, 0.9, 'legacy-embed-8d', 8, ?, 1, ?, ?)`,
    ).run(
      legacyId,
      sessionId,
      character.id,
      rootId,
      "档案馆保险箱里藏着一块刻有翡翠怀表暗码的金属铭牌。",
      legacyBlob,
      now,
      now,
    );
    db.prepare(
      "INSERT INTO memories_fts (content, memory_id, session_id) VALUES (?, ?, ?)",
    ).run("档案馆保险箱里藏着一块刻有翡翠怀表暗码的金属铭牌。", legacyId, sessionId);

    if (vecReady) {
      db.exec(
        "CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(memory_id TEXT PRIMARY KEY, embedding float[8])",
      );
      db.prepare(
        "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
      ).run(legacyId, legacyBlob);
    }

    // Active embedding provider produces dim=16 -> MUST NOT crash, MUST fall back to FTS5 and retrieve the row
    const degraded = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "翡翠怀表暗码 金属铭牌",
      limit: 5,
    });
    expect(degraded.vectorBackend).toBe("fts5-fallback");
    expect(degraded.memories.map((m) => m.id)).toContain(legacyId);

    // Call POST /api/memory/reindex -> unifies all embeddings to dim=16 and recreates memories_vec
    const reindexRes = await app.request(
      "http://127.0.0.1:3001/api/memory/reindex",
      { method: "POST" },
    );
    expect(reindexRes.status).toBe(200);
    const reindexed = v.parse(
      MemoryReindexResponseSchema,
      await reindexRes.json(),
    );
    expect(reindexed.reindexedCount).toBe(1);
    expect(reindexed.embeddingDim).toBe(EMBEDDING_FAUX_DIM);
    if (vecReady) {
      expect(reindexed.vectorBackend).toBe("sqlite-vec");
    }

    // Verify stored row was upgraded to dim=16
    const rowAfter = db
      .prepare(
        "SELECT embedding_dim, embedding_blob FROM memories WHERE id = ?",
      )
      .get(legacyId) as { embedding_dim: number; embedding_blob: Buffer };
    expect(rowAfter.embedding_dim).toBe(EMBEDDING_FAUX_DIM);
    expect(bufferToFloat32(rowAfter.embedding_blob)?.length).toBe(
      EMBEDDING_FAUX_DIM,
    );

    // Retrieval after reindex succeeds and uses sqlite-vec (when available)
    const recovered = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "翡翠怀表暗码",
      limit: 5,
    });
    expect(recovered.memories.map((m) => m.id)).toContain(legacyId);
    if (vecReady) {
      expect(recovered.vectorBackend).toBe("sqlite-vec");
    }

    // Also confirm direct reindexMemories with forceDisableVec degrades cleanly to fts5-fallback
    const fallbackReindex = await reindexMemories({
      ...deps,
      forceDisableVec: true,
    });
    expect(fallbackReindex.vectorBackend).toBe("fts5-fallback");
  });

  it("supports manual memory CRUD with 412 optimistic concurrency conflict and strict 0-byte 204 delete", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;

    // POST create
    const createRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "主角习惯在雨夜喝热姜茶。",
          category: "fact",
          salience: 0.72,
          isGlobal: false,
        }),
      },
    );
    expect(createRes.status).toBe(201);
    const created = v.parse(MemoryItemDtoSchema, await createRes.json());
    expect(created.version).toBe(1);
    expect(created.embeddingDim).toBe(EMBEDDING_FAUX_DIM);

    // GET list
    const listRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
    );
    expect(listRes.status).toBe(200);
    const listBody = (await listRes.json()) as {
      memories: unknown[];
      serverNowMs: number;
    };
    expect(listBody.memories).toHaveLength(1);
    expect(typeof listBody.serverNowMs).toBe("number");

    // PATCH update with matching expectedVersion
    const patchRes = await app.request(
      `http://127.0.0.1:3001/api/memories/${created.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "主角习惯在雨夜喝加肉桂的热姜茶。",
          category: "relationship",
          salience: 0.91,
          expectedVersion: 1,
        }),
      },
    );
    expect(patchRes.status).toBe(200);
    const patched = v.parse(MemoryItemDtoSchema, await patchRes.json());
    expect(patched.version).toBe(2);
    expect(patched.category).toBe("relationship");
    expect(patched.salience).toBe(0.91);
    expect(patched.content).toBe("主角习惯在雨夜喝加肉桂的热姜茶。");

    // PATCH with stale expectedVersion -> 412 CONFLICT_STALE_VERSION
    const staleRes = await app.request(
      `http://127.0.0.1:3001/api/memories/${created.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "过期的修改内容",
          expectedVersion: 1,
        }),
      },
    );
    expect(staleRes.status).toBe(412);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await staleRes.json()).error.code,
    ).toBe("CONFLICT_STALE_VERSION");

    // DELETE -> 204 with strict 0-byte body
    const delRes = await app.request(
      `http://127.0.0.1:3001/api/memories/${created.id}`,
      { method: "DELETE" },
    );
    expect(delRes.status).toBe(204);
    expect(await delRes.text()).toBe("");

    // Deleting again -> 404 MEMORY_NOT_FOUND
    const delAgainRes = await app.request(
      `http://127.0.0.1:3001/api/memories/${created.id}`,
      { method: "DELETE" },
    );
    expect(delAgainRes.status).toBe(404);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await delAgainRes.json()).error.code,
    ).toBe("MEMORY_NOT_FOUND");
  });

  it("produces strictly finite [-1, 1]^3 3D projections without NaN for N = 0, 1, 2, 3, 4, 12, 50 and degenerate identical embeddings", async () => {
    const counts = [0, 1, 2, 3, 4, 12, 50] as const;
    const categories = [
      "episodic",
      "fact",
      "relationship",
      "world_state",
    ] as const;

    for (const count of counts) {
      const { app, db, deps } = createTestContext();
      openDbs.push(db);

      const { detail } = seedCharacterAndSession(db, `角色-${String(count)}`);
      const sessionId = detail.session.id;

      for (let i = 0; i < count; i += 1) {
        await createMemory(deps, sessionId, {
          content: `记忆条目 #${String(i)}：第${String(i * 7 + 3)}星区的观测记录与线索「CODE-${String(i)}」。`,
          category: categories[i % categories.length]!,
          salience: Math.min(1, 0.25 + (i % 10) * 0.08),
          isGlobal: false,
        });
      }

      const res = await app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/memory-graph`,
      );
      expect(res.status).toBe(200);
      const payload = v.parse(MemoryGraphPayloadSchema, await res.json());
      expect(payload.nodes).toHaveLength(count);
      expect(payload.projectionMode).toBe(
        count >= 4 ? "semantic-pca-3d" : "topology-3d",
      );

      for (const node of payload.nodes) {
        for (const coord of node.position3d) {
          expect(Number.isFinite(coord)).toBe(true);
          expect(coord).toBeGreaterThanOrEqual(-1);
          expect(coord).toBeLessThanOrEqual(1);
        }
      }
    }

    // Degenerate identical embeddings MUST automatically fall back to topology-3d without NaN
    const identicalVec = new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]);
    const degenerateItems = Array.from({ length: 6 }, (_, i) => ({
      id: `mem_deg_${String(i)}`,
      category: categories[i % categories.length]!,
      salience: 0.6,
      embedding: identicalVec,
    }));
    const degenerateResult = projectMemoriesTo3d(degenerateItems);
    expect(degenerateResult.projectionMode).toBe("topology-3d");
    expect(degenerateResult.positions.size).toBe(6);
    for (const pos of degenerateResult.positions.values()) {
      for (const coord of pos) {
        expect(Number.isFinite(coord)).toBe(true);
        expect(coord).toBeGreaterThanOrEqual(-1);
        expect(coord).toBeLessThanOrEqual(1);
      }
    }

    // Deterministic faux embeddings produce higher cosine similarity for related CJK text than unrelated text
    const vecKey1 = computeDeterministicFauxEmbedding("地下室找到了银钥匙与星图");
    const vecKey2 = computeDeterministicFauxEmbedding("银钥匙藏在地下室暗格");
    const vecUnrelated = computeDeterministicFauxEmbedding("coffee croissant bakery morning");
    expect(cosineSimilarity(vecKey1, vecKey2)).toBeGreaterThan(
      cosineSimilarity(vecKey1, vecUnrelated),
    );

    // Mixed valid + null + NaN-corrupted embeddings & coplanar 2D vectors stay strictly finite
    const mixedResult = projectMemoriesTo3d([
      { id: "m1", category: "fact", salience: 0.9, embedding: new Float32Array([1, 0, 0, 0]) },
      { id: "m2", category: "episodic", salience: 0.7, embedding: new Float32Array([0, 1, 0, 0]) },
      { id: "m3", category: "relationship", salience: 0.5, embedding: new Float32Array([-1, 0, 0, 0]) },
      { id: "m4", category: "world_state", salience: 0.3, embedding: new Float32Array([0, -1, 0, 0]) },
      { id: "m5", category: "fact", salience: 0.8, embedding: null },
      { id: "m6", category: "episodic", salience: Number.NaN, embedding: new Float32Array([Number.NaN, 1, 0, 0]) },
    ]);
    expect(mixedResult.projectionMode).toBe("semantic-pca-3d");
    expect(mixedResult.positions.size).toBe(6);
    for (const pos of mixedResult.positions.values()) {
      for (const coord of pos) {
        expect(Number.isFinite(coord)).toBe(true);
        expect(coord).toBeGreaterThanOrEqual(-1);
        expect(coord).toBeLessThanOrEqual(1);
      }
    }
  });

  it("handles pure FTS5 mode (no embedding provider), short CJK queries, unaligned buffers, and remote OpenAI-compatible embedding/extraction with graceful fallback", async () => {
    const { db, deps } = createTestContext({
      devMode: false,
      depsOverride: {
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
      },
    });
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;

    // Pure FTS5 mode stores null embeddings and retrieves short 2-char CJK queries cleanly
    const ftsMem = await createMemory(deps, sessionId, {
      content: "窗台上的黑猫衔着一枚铜铃。",
      category: "episodic",
      salience: 0.8,
      isGlobal: false,
    });
    expect(ftsMem.embeddingModel).toBeNull();
    expect(ftsMem.embeddingDim).toBeNull();

    const shortHit = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "黑猫",
      limit: 5,
    });
    expect(shortHit.vectorBackend).toBe("fts5-fallback");
    expect(shortHit.memories[0]?.id).toBe(ftsMem.id);

    // Deterministic topology-3d graph in pure FTS5 mode
    const graph1 = buildMemoryGraphPayload(db, sessionId);
    const graph2 = buildMemoryGraphPayload(db, sessionId);
    expect(graph1.projectionMode).toBe("topology-3d");
    expect(graph1.nodes[0]?.position3d).toEqual(graph2.nodes[0]?.position3d);

    // Unaligned Buffer slice & corrupted Float32 validation
    const raw = Buffer.alloc(17);
    const sampleVec = new Float32Array([0.25, -0.5, 0.75, 1.0]);
    float32ToBuffer(sampleVec).copy(raw, 1);
    const unalignedSlice = raw.subarray(1, 17);
    const decoded = bufferToFloat32(unalignedSlice);
    expect(decoded).not.toBeNull();
    expect(decoded?.length).toBe(4);
    expect(bufferToFloat32(Buffer.from([1, 2, 3]))).toBeNull();
    const nanBuf = float32ToBuffer(new Float32Array([1, Number.NaN, 0, 0]));
    expect(bufferToFloat32(nanBuf)).toBeNull();

    // OpenAI-compatible remote embedding success & graceful failure fallback
    const remoteProvider = {
      provider: {
        id: "prov_remote",
        name: "Remote Embed",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.com/v1",
        apiKey: "test-key",
        defaultModel: "text-embedding-3-small",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "text-embedding-3-small",
    };
    const safeLookup = async () => [{ address: "93.184.216.34", family: 4 }];

    const okEmbed = await requestEmbedding("星图观测记录", remoteProvider, {
      lookupFn: safeLookup,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ data: [{ embedding: [0.1, 0.2, 0.3, 0.4] }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(okEmbed).not.toBeNull();
    expect(okEmbed?.dim).toBe(4);
    expect(okEmbed?.model).toBe("text-embedding-3-small");

    const failedEmbed = await requestEmbedding("星图观测记录", remoteProvider, {
      lookupFn: safeLookup,
      fetchImpl: async () => new Response("upstream down", { status: 500 }),
    });
    expect(failedEmbed).toBeNull();

    // Blocked metadata URL degrades to null instead of throwing
    const blockedEmbed = await requestEmbedding(
      "星图观测记录",
      {
        ...remoteProvider,
        provider: {
          ...remoteProvider.provider,
          baseUrl: "http://169.254.169.254/v1",
        },
      },
      { lookupFn: safeLookup },
    );
    expect(blockedEmbed).toBeNull();

    // Remote OpenAI-compatible structured memory extraction
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(db, sessionId, rootId, "我们把星盘收进铁盒。");
    const a1 = appendAssistantNode(db, sessionId, u1.id, "星野琉璃锁上铁盒，记下了新密码。");
    const remoteDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => null,
      resolveMemoryProvider: () => remoteProvider,
      lookupFn: safeLookup,
      fetchImpl: async () =>
        makeOpenAiSseResponse(
          '```json\n{"memories":[{"content":"星盘已锁入铁盒并设定了新密码。","category":"world_state","salience":0.88}]}\n```',
        ),
    };
    const extractedRemote = await extractMemoriesForConfirmedNode(
      remoteDeps,
      sessionId,
      a1.id,
    );
    expect(extractedRemote.skipped).toBe(false);
    expect(extractedRemote.createdCount).toBe(1);
    expect(extractedRemote.memories[0]?.content).toBe(
      "星盘已锁入铁盒并设定了新密码。",
    );
    expect(extractedRemote.memories[0]?.category).toBe("world_state");
  });

  it("preserves existing embeddings instead of wiping them when active remote embedding provider fails during reindex", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;

    // Seed a memory with a valid Faux embedding first
    const created = await createMemory(deps, sessionId, {
      content: "旧天文台密室的青铜钥匙藏在钟摆下方。",
      category: "fact",
      salience: 0.9,
      isGlobal: false,
    });
    expect(created.embeddingDim).toBe(16);

    const failingRemoteProvider = {
      provider: {
        id: "prov_embed_down",
        name: "Down Embed",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-test-123456",
        defaultModel: "text-embedding-3-small",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "text-embedding-3-small",
    };

    const failingDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => failingRemoteProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () => new Response("service unavailable", { status: 503 }),
    };

    await expect(reindexMemories(failingDeps)).rejects.toMatchObject({
      status: 502,
      code: "EMBEDDING_REINDEX_FAILED",
    });

    // Existing stored embedding must remain intact (no destructive wipe)
    const row = db
      .prepare(
        "SELECT embedding_dim, embedding_blob FROM memories WHERE id = ?",
      )
      .get(created.id) as { embedding_dim: number | null; embedding_blob: Buffer | null };
    expect(row.embedding_dim).toBe(16);
    expect(row.embedding_blob).not.toBeNull();
  });

  it("cleans memories_fts and memories_vec on session/character/message cascade deletes and tolerates empty vec table (FIX-05)", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);

    // 1. Delete session via HTTP cleans memories, memories_fts, and memories_vec
    const { character: char1, detail: sess1 } = seedCharacterAndSession(
      runtime.db,
      "级联测试角色1",
    );
    const root1 = sess1.ancestry[0]!.id;
    const u1 = appendUserNode(runtime.db, sess1.session.id, root1, "我们发现星辰密钥。");
    const a1 = appendAssistantNode(runtime.db, sess1.session.id, u1.id, "星辰密钥已存入保险库。");

    const m1Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sess1.session.id}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "星辰密钥藏在轨道保险库底层。",
          category: "fact",
          salience: 0.9,
          sourceNodeId: a1.id,
          isGlobal: false,
        }),
      },
    );
    expect(m1Res.status).toBe(201);
    const m1 = v.parse(MemoryItemDtoSchema, await m1Res.json());

    const ftsBefore1 = runtime.db
      .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
      .get(m1.id) as { cnt: number };
    expect(ftsBefore1.cnt).toBe(1);

    const hasVec = tryInitSqliteVec(runtime.db, false);
    if (hasVec) {
      const vecBefore1 = runtime.db
        .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
        .get(m1.id) as { cnt: number };
      expect(vecBefore1.cnt).toBe(1);
    }

    const delSessRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sess1.session.id}`,
      { method: "DELETE" },
    );
    expect(delSessRes.status).toBe(204);

    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
          .get(m1.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(m1.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    if (hasVec) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(m1.id) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }

    // 2. Delete character via HTTP cleans memories, memories_fts, and memories_vec
    const sess2 = createSession(runtime.db, {
      characterId: char1.id,
      greetingIndex: 0,
    });
    const m2Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sess2.session.id}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "角色级全局记忆：星港警报密码是 7749。",
          category: "fact",
          salience: 0.9,
          isGlobal: true,
        }),
      },
    );
    expect(m2Res.status).toBe(201);
    const m2 = v.parse(MemoryItemDtoSchema, await m2Res.json());

    const delCharRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/characters/${char1.id}`,
      { method: "DELETE" },
    );
    expect(delCharRes.status).toBe(204);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
          .get(m2.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(m2.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    if (hasVec) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(m2.id) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }

    // 3. Direct message_node delete cascades memories -> trigger cleans memories_fts
    const { detail: sess3 } = seedCharacterAndSession(runtime.db, "节点删除角色");
    const root3 = sess3.ancestry[0]!.id;
    const u3 = appendUserNode(runtime.db, sess3.session.id, root3, "发现密道。");
    const a3 = appendAssistantNode(runtime.db, sess3.session.id, u3.id, "密道通往灯塔。");
    const m3Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sess3.session.id}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "灯塔下方有一条旧密道。",
          category: "world_state",
          salience: 0.8,
          sourceNodeId: a3.id,
          isGlobal: false,
        }),
      },
    );
    expect(m3Res.status).toBe(201);
    const m3 = v.parse(MemoryItemDtoSchema, await m3Res.json());
    runtime.db.prepare("DELETE FROM message_nodes WHERE id = ?").run(a3.id);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(m3.id) as { cnt: number }
      ).cnt,
    ).toBe(0);

    // 4. Deleting session/character on a fresh DB without memories_vec returns 204 cleanly
    const freshRuntime = createServerRuntime({ devMode: false });
    openDbs.push(freshRuntime.db);
    const { character: freshChar, detail: freshSess } = seedCharacterAndSession(
      freshRuntime.db,
      "空向量表角色",
    );
    const delFreshSess = await freshRuntime.app.request(
      `http://127.0.0.1:3001/api/sessions/${freshSess.session.id}`,
      { method: "DELETE" },
    );
    expect(delFreshSess.status).toBe(204);
    const delFreshChar = await freshRuntime.app.request(
      `http://127.0.0.1:3001/api/characters/${freshChar.id}`,
      { method: "DELETE" },
    );
    expect(delFreshChar.status).toBe(204);
  });

  it("rolls back memory_extracted_at on write failure or mid-flight abort so extraction can retry cleanly (FIX-09)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "回滚测试角色");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(db, sessionId, rootId, "我们在北塔发现一枚金钥匙。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "她将金钥匙收进了皮囊，并记住了北塔密室的暗门机关。",
    );

    // 1. Force a SQLite write-stage error -> claim must roll back to NULL and retry must succeed
    db.exec(`
      CREATE TRIGGER trg_fail_memories_insert_once
      BEFORE INSERT ON memories
      BEGIN
        SELECT RAISE(ABORT, 'simulated_memory_write_failure');
      END;
    `);
    await expect(
      extractMemoriesForConfirmedNode(deps, sessionId, a1.id),
    ).rejects.toThrow("simulated_memory_write_failure");
    db.exec("DROP TRIGGER trg_fail_memories_insert_once");

    const nodeAfterWriteError = getMessageNode(db, sessionId, a1.id);
    expect(nodeAfterWriteError?.memoryExtractedAt).toBeNull();

    const retryResult = await extractMemoriesForConfirmedNode(
      deps,
      sessionId,
      a1.id,
    );
    expect(retryResult.skipped).toBe(false);
    expect(retryResult.createdCount).toBeGreaterThan(0);
    expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).not.toBeNull();

    // 2. Mid-flight AbortSignal -> returns skipped: true, rolls back memory_extracted_at to NULL, 0 rows written
    const u2 = appendUserNode(db, sessionId, a1.id, "我们前往南港码头寻找船长。");
    const a2 = appendAssistantNode(
      db,
      sessionId,
      u2.id,
      "船长在南港码头交给你一份密封的航海日志。",
    );
    const controller = new AbortController();
    const remoteProvider = {
      provider: {
        id: "prov_abort_mem",
        name: "Abort Mem",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-test",
        defaultModel: "gpt-test",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "gpt-test",
    };
    const abortDeps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => remoteProvider,
      resolveEmbeddingProvider: () => null,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async (_input, init) => {
        controller.abort(new Error("shutdown-abort"));
        const sig = init?.signal;
        if (sig?.aborted) {
          throw new Error("aborted");
        }
        return new Response("{}", { status: 200 });
      },
    };

    const abortedRes = await extractMemoriesForConfirmedNode(
      abortDeps,
      sessionId,
      a2.id,
      controller.signal,
    );
    expect(abortedRes.skipped).toBe(true);
    expect(abortedRes.createdCount).toBe(0);
    expect(getMessageNode(db, sessionId, a2.id)?.memoryExtractedAt).toBeNull();
    const residual = db
      .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE source_node_id = ?")
      .get(a2.id) as { cnt: number };
    expect(residual.cnt).toBe(0);

    // 3. clearNodeMemoryExtracted rejects mismatched timestamp without clearing, succeeds on match
    const stamped = getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt;
    expect(typeof stamped).toBe("number");
    expect(clearNodeMemoryExtracted(db, a1.id, (stamped ?? 0) + 999)).toBe(false);
    expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).toBe(stamped);
    expect(clearNodeMemoryExtracted(db, a1.id, stamped ?? 0)).toBe(true);
    expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).toBeNull();
  });

  it("serializes per-session memory maintenance in FIFO order and aborts hanging remote calls cleanly on shutdown (FIX-10)", async () => {
    const callOrder: string[] = [];
    let releaseFirstRemote: (() => void) | undefined;
    const firstStarted = new Promise<void>((resolve) => {
      let resolved = false;
      const mark = () => {
        if (!resolved) {
          resolved = true;
          resolve();
        }
      };
      // Triggered inside fetchImpl
      releaseFirstRemote = mark;
    });
    let allowFirstToFinish: (() => void) | undefined;
    const firstGate = new Promise<void>((resolve) => {
      allowFirstToFinish = resolve;
    });

    const runtime = createServerRuntime({
      devMode: false,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (_input, init) => {
        const bodyText = typeof init?.body === "string" ? init.body : "";
        if (bodyText.includes("第一回合蓝宝石")) {
          callOrder.push("start:a1");
          releaseFirstRemote?.();
          await firstGate;
          callOrder.push("end:a1");
          return makeOpenAiSseResponse(
            JSON.stringify({
              memories: [
                {
                  content: "星辰蓝宝石被藏在北塔祭坛下方。",
                  category: "fact",
                  salience: 0.9,
                },
              ],
            }),
          );
        }
        if (bodyText.includes("第二回合蓝宝石")) {
          callOrder.push("start:a2");
          callOrder.push("end:a2");
          return makeOpenAiSseResponse(
            JSON.stringify({
              memories: [
                {
                  content: "角色用星辰蓝宝石激活了北塔祭坛的传送门。",
                  category: "world_state",
                  salience: 0.92,
                },
              ],
            }),
          );
        }
        // Hanging request for shutdown test
        return await new Promise<Response>((resolve, reject) => {
          const onAbort = () => {
            reject(new Error("aborted-by-shutdown"));
          };
          if (init?.signal?.aborted) {
            onAbort();
            return;
          }
          init?.signal?.addEventListener("abort", onAbort, { once: true });
          const fallbackTimer = setTimeout(() => {
            resolve(new Response("{}", { status: 200 }));
          }, 5_000);
          fallbackTimer.unref();
        });
      },
    });
    openDbs.push(runtime.db);

    // Create remote memory provider & bind memory slot
    const provRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/providers",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Serial Mem LLM",
          kind: "openai-compatible",
          baseUrl: "https://api.example.test/v1",
          apiKey: "sk-serial-test",
          defaultModel: "mem-model",
        }),
      },
    );
    expect(provRes.status).toBe(201);
    const prov = (await provRes.json()) as { id: string };
    const slotRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/providers/slots/memory",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providerId: prov.id, modelId: "mem-model" }),
      },
    );
    expect(slotRes.status).toBe(200);

    const { detail } = seedCharacterAndSession(runtime.db, "串行记忆角色");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(runtime.db, sessionId, rootId, "检查第一回合蓝宝石。");
    const a1 = appendAssistantNode(
      runtime.db,
      sessionId,
      u1.id,
      "第一回合蓝宝石闪烁在北塔祭坛下。",
    );
    const u2 = appendUserNode(runtime.db, sessionId, a1.id, "触碰第二回合蓝宝石。");
    const a2 = appendAssistantNode(
      runtime.db,
      sessionId,
      u2.id,
      "第二回合蓝宝石点亮了北塔祭坛。",
    );

    // Fire two stars back-to-back on the same session: a1 is slow, a2 is fast
    const s1 = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a1.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(s1.status).toBe(200);
    await firstStarted;

    const s2 = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a2.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(s2.status).toBe(200);

    // Wait briefly to prove a2 does NOT overtake a1 while a1 is still running
    await new Promise((r) => setTimeout(r, 30));
    expect(callOrder).toEqual(["start:a1"]);

    allowFirstToFinish?.();
    const drained = await runtime.taskTracker.drain(2_000);
    expect(drained.drained).toBe(true);
    expect(callOrder).toEqual(["start:a1", "end:a1", "start:a2", "end:a2"]);

    // Both serialized extraction tasks persisted memories after finishing in FIFO order
    const extractedRows = runtime.db
      .prepare("SELECT id FROM memories WHERE session_id = ?")
      .all(sessionId) as Array<{ id: string }>;
    expect(extractedRows.length).toBeGreaterThanOrEqual(2);

    // Trigger a hanging memory extraction and call shutdown(200) -> must abort cleanly and close DB
    const u3 = appendUserNode(runtime.db, sessionId, a2.id, "触发挂起停机。");
    const a3 = appendAssistantNode(runtime.db, sessionId, u3.id, "正在等待遥远星港回传信号。");
    await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a3.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    await new Promise((r) => setTimeout(r, 20));
    await runtime.shutdown(200);
    expect(runtime.db.open).toBe(false);
    expect(runtime.taskTracker.inFlightCount()).toBe(0);
  });

  it("enforces per-DB reindex mutex, reconciles concurrent creates/deletes, and preserves vectors when embedding slot is unbound (FIX-06)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "重建索引角色");
    const sessionId = detail.session.id;

    const mKeep = await createMemory(deps, sessionId, {
      content: "保留的记忆：星际罗盘指针指向北极星。",
      category: "fact",
      salience: 0.85,
      isGlobal: false,
    });
    const mToDelete = await createMemory(deps, sessionId, {
      content: "即将删除的记忆：旧船票已被烧毁。",
      category: "episodic",
      salience: 0.7,
      isGlobal: false,
    });
    expect(mKeep.embeddingDim).toBe(16);

    // Pause reindex mid-flight on the first remote embedding call
    let signalPaused: (() => void) | undefined;
    const pausedPromise = new Promise<void>((resolve) => {
      signalPaused = resolve;
    });
    let releasePause: (() => void) | undefined;
    const pauseGate = new Promise<void>((resolve) => {
      releasePause = resolve;
    });
    let embedCalls = 0;

    const remoteEmbedProvider = {
      provider: {
        id: "prov_reindex_remote",
        name: "Reindex Remote Embed",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-reindex",
        defaultModel: "embed-4d",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "embed-4d",
    };

    const pausedDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => remoteEmbedProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async (_url, init) => {
        embedCalls += 1;
        if (embedCalls === 1) {
          signalPaused?.();
          await pauseGate;
        }
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          input?: string | string[];
        };
        const count = Array.isArray(parsed.input) ? parsed.input.length : 1;
        return new Response(
          JSON.stringify({
            data: Array.from({ length: count }, (_v, idx) => ({
              index: idx,
              embedding: [0.2, 0.4, 0.6, 0.8],
            })),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    };

    const reindexPromise = reindexMemories(pausedDeps);
    await pausedPromise;

    // 1. Concurrent re-entry on same DB returns 409 MEMORY_REINDEX_IN_PROGRESS
    await expect(reindexMemories(pausedDeps)).rejects.toMatchObject({
      status: 409,
      code: "MEMORY_REINDEX_IN_PROGRESS",
    });

    // 2. While paused: concurrently delete mToDelete and create mConcurrent
    deleteMemory(db, mToDelete.id);
    const mConcurrent = await createMemory(
      {
        ...deps,
        resolveEmbeddingProvider: () => null,
      },
      sessionId,
      {
        content: "并发新增记忆：暗影信号来自第三卫星。",
        category: "world_state",
        salience: 0.9,
        isGlobal: false,
      },
    );

    releasePause?.();
    const res1 = await reindexPromise;
    expect(res1.embeddingDim).toBe(4);

    // Deleted row must NOT leave ghost entries in memories_fts or memories_vec
    expect(
      (
        db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(mToDelete.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    const hasVec = tryInitSqliteVec(db, false);
    if (hasVec) {
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(mToDelete.id) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }

    // Concurrently created row must be reconciled into memories_fts and memories_vec
    expect(
      (
        db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(mConcurrent.id) as { cnt: number }
      ).cnt,
    ).toBe(1);
    if (hasVec) {
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(mConcurrent.id) as { cnt: number }
        ).cnt,
      ).toBe(1);
    }

    // Mutex released: a subsequent reindex succeeds (back to Faux 16-dim)
    const res2 = await reindexMemories(deps);
    expect(res2.embeddingDim).toBe(16);

    // 4. Reindex with unbound embedding slot (resolved === null) preserves existing 16-dim vectors & memories_vec while refreshing FTS
    db.exec("DELETE FROM memories_fts");
    const unboundRes = await reindexMemories({
      ...deps,
      resolveEmbeddingProvider: () => null,
    });
    expect(unboundRes.embeddingDim).toBe(16);
    expect(
      (
        db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(mKeep.id) as { cnt: number }
      ).cnt,
    ).toBe(1);
    const keepRow = db
      .prepare(
        "SELECT embedding_dim, embedding_blob FROM memories WHERE id = ?",
      )
      .get(mKeep.id) as { embedding_dim: number | null; embedding_blob: Buffer | null };
    expect(keepRow.embedding_dim).toBe(16);
    expect(keepRow.embedding_blob).not.toBeNull();
    if (hasVec) {
      expect(unboundRes.vectorBackend).toBe("sqlite-vec");
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(mKeep.id) as { cnt: number }
        ).cnt,
      ).toBe(1);
    }
  });

  it("scopes FTS5 and sqlite-vec retrieval strictly to candidateIds in batches without cross-session starvation while keeping global facts (FIX-07)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { character: charA, detail: sessA } = seedCharacterAndSession(
      db,
      "星海主角A",
    );
    const sessAGlobalHost = createSession(db, {
      characterId: charA.id,
      greetingIndex: 0,
    });
    const { detail: sessB } = seedCharacterAndSession(db, "星海干扰角色B");

    // Seed 140 distracting memories in Session B with the exact same keyword "星海密钥"
    for (let i = 0; i < 140; i += 1) {
      await createMemory(deps, sessB.session.id, {
        content: `星海密钥干扰条目编号 #${String(i)}：星海密钥位于干扰星区。`,
        category: "episodic",
        salience: 0.95,
        isGlobal: false,
      });
    }

    const memA = await createMemory(deps, sessA.session.id, {
      content: "星海密钥藏在观测台主镜后面的暗格里。",
      category: "fact",
      salience: 0.8,
      isGlobal: false,
    });
    const memGlobal = await createMemory(deps, sessAGlobalHost.session.id, {
      content: "星海密钥需要双人同步旋转才会启动。",
      category: "world_state",
      salience: 0.85,
      isGlobal: true,
    });

    // FTS5 mode (vec disabled): Session B's 140 rows must NOT starve Session A or cross-session global memory
    const ftsRes = await retrieveAncestryMemories(
      { ...deps, forceDisableVec: true },
      {
        sessionId: sessA.session.id,
        queryText: "星海密钥",
        limit: 5,
      },
    );
    const ftsHitA = ftsRes.items.find((item) => item.memory.id === memA.id);
    const ftsHitGlobal = ftsRes.items.find(
      (item) => item.memory.id === memGlobal.id,
    );
    expect(ftsHitA).toBeDefined();
    expect(ftsHitGlobal).toBeDefined();
    expect(ftsHitA?.matchedBy).toContain("fts");
    expect(ftsHitGlobal?.matchedBy).toContain("fts");

    // sqlite-vec mode: both local and global memories are found cleanly
    const vecRes = await retrieveAncestryMemories(deps, {
      sessionId: sessA.session.id,
      queryText: "星海密钥",
      limit: 5,
    });
    const vecHitA = vecRes.items.find((item) => item.memory.id === memA.id);
    const vecHitGlobal = vecRes.items.find(
      (item) => item.memory.id === memGlobal.id,
    );
    expect(vecHitA).toBeDefined();
    expect(vecHitGlobal).toBeDefined();
    if (tryInitSqliteVec(db, false)) {
      expect(vecHitA?.matchedBy).toContain("vec");
      expect(vecHitGlobal?.matchedBy).toContain("vec");
    }
  });

  it("falls back seamlessly to JS cosine ranking when sqlite-vec returns zero hits or errors (FIX-08)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "余弦兜底角色");
    const sessionId = detail.session.id;

    const m1 = await createMemory(deps, sessionId, {
      content: "地下室暗格里放着银钥匙与古老星图。",
      category: "fact",
      salience: 0.8,
      isGlobal: false,
    });
    expect(m1.embeddingDim).toBe(16);

    if (tryInitSqliteVec(db, false)) {
      // Clear rows from memories_vec while keeping the table schema (dim 16) and memories.embedding_blob intact
      db.exec("DELETE FROM memories_vec");
    }

    const res = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "银钥匙藏在地下室",
      limit: 5,
    });
    const hit = res.items.find((item) => item.memory.id === m1.id);
    expect(hit).toBeDefined();
    expect(hit?.matchedBy).toContain("cosine");
  });

  it("invalidates stale node memories & descendant episode summaries on edit or continue and re-extracts cleanly while preserving manual/global memories (FIX-11)", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);

    const { detail } = seedCharacterAndSession(runtime.db, "失效重提炼角色");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    // Build branch A: root -> u1 -> a1 -> u2 -> a2, plus sibling branch B: root -> u1 -> a1_sib
    const u1 = appendUserNode(runtime.db, sessionId, rootId, "我们在北塔寻找宝物。");
    const a1 = appendAssistantNode(
      runtime.db,
      sessionId,
      u1.id,
      "你在北塔找到了青铜怀表，表盖刻着旧纪元星纹。",
    );
    const a1Sibling = appendAssistantNode(
      runtime.db,
      sessionId,
      u1.id,
      "另一条支线：我们离开了北塔前往港口。",
    );
    const u2 = appendUserNode(runtime.db, sessionId, a1.id, "继续调查怀表。");
    const a2 = appendAssistantNode(
      runtime.db,
      sessionId,
      u2.id,
      "怀表指针指向了地下温室。",
    );
    selectBranch(runtime.db, sessionId, a2.id);

    // Trigger confirmation & extraction on a1 via star endpoint
    const starRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a1.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(starRes.status).toBe(200);
    await runtime.taskTracker.drain(2_000);

    const oldA1Memories = runtime.db
      .prepare(
        "SELECT id, content FROM memories WHERE session_id = ? AND source_node_id = ? AND is_global = 0",
      )
      .all(sessionId, a1.id) as Array<{ id: string; content: string }>;
    expect(oldA1Memories.length).toBeGreaterThan(0);
    const oldMemIds = oldA1Memories.map((r) => r.id);

    // Anchor episode summaries on descendant a2 and unrelated sibling a1Sibling
    updateNodeEpisodeSummary(runtime.db, a2.id, "旧剧情摘要：青铜怀表指向地下温室。");
    updateNodeEpisodeSummary(runtime.db, a1Sibling.id, "兄弟分支摘要：已前往港口。");

    // Create 1 manual (sourceNodeId: null) and 1 global (isGlobal: true) memory
    const manualRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "手动记忆：主角随身携带放大镜。",
          category: "fact",
          salience: 0.9,
          sourceNodeId: null,
          isGlobal: false,
        }),
      },
    );
    expect(manualRes.status).toBe(201);
    const manualMem = v.parse(MemoryItemDtoSchema, await manualRes.json());

    const globalRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "全局记忆：角色天生对星纹敏感。",
          category: "fact",
          salience: 0.95,
          sourceNodeId: a1.id,
          isGlobal: true,
        }),
      },
    );
    expect(globalRes.status).toBe(201);
    const globalMem = v.parse(MemoryItemDtoSchema, await globalRes.json());

    // Edit confirmed node a1 via HTTP PATCH
    const editRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "你在北塔暗格里发现了一把翡翠匕首与赤红火漆密信。",
        }),
      },
    );
    expect(editRes.status).toBe(200);
    await runtime.taskTracker.drain(2_000);

    // 1. Old a1 non-global memories must be purged from memories, FTS, and vec
    for (const oldId of oldMemIds) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
            .get(oldId) as { cnt: number }
        ).cnt,
      ).toBe(0);
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
            .get(oldId) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }

    // 2. Descendant a2 episode_summary cleared, sibling branch episode_summary preserved
    expect(getMessageNode(runtime.db, sessionId, a2.id)?.episodeSummary).toBeNull();
    expect(
      getMessageNode(runtime.db, sessionId, a1Sibling.id)?.episodeSummary,
    ).toBe("兄弟分支摘要：已前往港口。");

    // 3. Manual & global memories preserved intact
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
          .get(manualMem.id) as { cnt: number }
      ).cnt,
    ).toBe(1);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
          .get(globalMem.id) as { cnt: number }
      ).cnt,
    ).toBe(1);

    // 4. Fresh memories re-extracted matching the edited content
    const newA1Memories = runtime.db
      .prepare(
        "SELECT content FROM memories WHERE session_id = ? AND source_node_id = ? AND is_global = 0",
      )
      .all(sessionId, a1.id) as Array<{ content: string }>;
    expect(newA1Memories.length).toBeGreaterThan(0);
    expect(newA1Memories.some((m) => m.content.includes("翡翠匕首"))).toBe(true);

    // 5. Continuing (POST /continue) an already-confirmed node also invalidates old memories & summary and re-extracts
    updateNodeEpisodeSummary(runtime.db, a2.id, "第二版摘要：即将被续写清空。");
    const preContinueIds = (
      runtime.db
        .prepare(
          "SELECT id FROM memories WHERE session_id = ? AND source_node_id = ? AND is_global = 0",
        )
        .all(sessionId, a1.id) as Array<{ id: string }>
    ).map((r) => r.id);

    // Test Continue route on confirmed node a1
    const contRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/continue`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ targetNodeId: a1.id }),
      },
    );
    expect(contRes.status).toBe(200);
    await contRes.text(); // drain SSE stream
    await runtime.taskTracker.drain(2_000);

    for (const id of preContinueIds) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
            .get(id) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }
    expect(getMessageNode(runtime.db, sessionId, a2.id)?.episodeSummary).toBeNull();
    // Service-level direct appendToAssistantNode backwards compatibility still works with 4 args
    const directAppended = appendToAssistantNode(
      runtime.db,
      sessionId,
      a1Sibling.id,
      " 补充一句尾声。",
    );
    expect(directAppended.content).toContain("补充一句尾声");
  });

  it("clones ancestry non-global memories and edges atomically on session fork without duplicating global memories or leaking abandoned branches (FIX-12)", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);

    const { detail } = seedCharacterAndSession(runtime.db, "分叉克隆角色");
    const sourceSessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    // Shared turn 1
    const u1 = appendUserNode(runtime.db, sourceSessionId, rootId, "检查星图残卷。");
    // Branch A: u1 -> a1 -> u2 -> a2
    const a1 = appendAssistantNode(
      runtime.db,
      sourceSessionId,
      u1.id,
      "我们在星图残卷中发现了银色怀表坐标。",
    );
    const u2 = appendUserNode(runtime.db, sourceSessionId, a1.id, "追查怀表来源。");
    const a2 = appendAssistantNode(
      runtime.db,
      sourceSessionId,
      u2.id,
      "银色怀表属于失踪的观测站台长。",
    );

    // Abandoned Branch B: u1 -> a1_abandoned
    const aAbandoned = appendAssistantNode(
      runtime.db,
      sourceSessionId,
      u1.id,
      "废弃支线：我们销毁了星图并逃离观测台。",
    );

    selectBranch(runtime.db, sourceSessionId, a2.id);

    // Mark a1 as extracted so we can also assert memoryExtractedAt preservation on fork
    const extractedAtStamp = Date.now();
    runtime.db
      .prepare("UPDATE message_nodes SET memory_extracted_at = ? WHERE id = ?")
      .run(extractedAtStamp, a1.id);

    // Seed Branch A memories M1 (on a1) & M2 (on a2)
    const m1Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceSessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "分支A记忆M1：星图残卷记录着银色怀表坐标。",
          category: "fact",
          salience: 0.9,
          sourceNodeId: a1.id,
          isGlobal: false,
        }),
      },
    );
    expect(m1Res.status).toBe(201);
    const m1 = v.parse(MemoryItemDtoSchema, await m1Res.json());

    const m2Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceSessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "分支A记忆M2：银色怀表属于失踪台长。",
          category: "relationship",
          salience: 0.88,
          sourceNodeId: a2.id,
          isGlobal: false,
        }),
      },
    );
    expect(m2Res.status).toBe(201);
    const m2 = v.parse(MemoryItemDtoSchema, await m2Res.json());

    // Add edge E1 between M1 and M2
    runtime.db
      .prepare(
        `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(createId("edge"), sourceSessionId, m1.id, m2.id, "shares_entity", 0.8, Date.now());

    // Abandoned Branch B memory
    const mAbandonedRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceSessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "废弃支线记忆：我们烧毁了星图并逃离。",
          category: "episodic",
          salience: 0.95,
          sourceNodeId: aAbandoned.id,
          isGlobal: false,
        }),
      },
    );
    expect(mAbandonedRes.status).toBe(201);

    // Global character memory (must remain single shared copy, never duplicated)
    const mGlobalRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceSessionId}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "全局记忆：角色左手腕有星盘刺青。",
          category: "fact",
          salience: 0.92,
          isGlobal: true,
        }),
      },
    );
    expect(mGlobalRes.status).toBe(201);
    const mGlobal = v.parse(MemoryItemDtoSchema, await mGlobalRes.json());

    // Fork from Branch A leaf a2 via HTTP POST /api/sessions/:id/fork
    const forkRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceSessionId}/fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: a2.id, title: "分支A独立时间线" }),
      },
    );
    expect(forkRes.status).toBe(201);
    const forkedDetail = (await forkRes.json()) as {
      session: { id: string };
      ancestry: Array<{ id: string; content: string; memoryExtractedAt: number | null }>;
    };
    const forkedSessionId = forkedDetail.session.id;

    // Cloned a1 node preserves memoryExtractedAt
    const clonedA1 = forkedDetail.ancestry.find((n) => n.content === a1.content);
    expect(clonedA1?.memoryExtractedAt).toBe(extractedAtStamp);

    // Inspect forked session 3D memory graph
    const graphRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${forkedSessionId}/memory-graph`,
    );
    expect(graphRes.status).toBe(200);
    const graph = v.parse(MemoryGraphPayloadSchema, await graphRes.json());

    const clonedM1 = graph.nodes.find((n) => n.content === m1.content);
    const clonedM2 = graph.nodes.find((n) => n.content === m2.content);
    const globalCopies = graph.nodes.filter((n) => n.content === mGlobal.content);
    const leakedAbandoned = graph.nodes.find((n) =>
      n.content.includes("废弃支线记忆"),
    );

    expect(clonedM1).toBeDefined();
    expect(clonedM2).toBeDefined();
    expect(clonedM1?.id).not.toBe(m1.id);
    expect(clonedM1?.sourceNodeId).toBe(clonedA1?.id);
    expect(globalCopies).toHaveLength(1);
    expect(globalCopies[0]?.id).toBe(mGlobal.id);
    expect(leakedAbandoned).toBeUndefined();

    // Edge E1 must be cloned between remapped M1 and M2
    expect(
      graph.edges.some(
        (e) =>
          (e.sourceMemoryId === clonedM1?.id &&
            e.targetMemoryId === clonedM2?.id) ||
          (e.sourceMemoryId === clonedM2?.id &&
            e.targetMemoryId === clonedM1?.id),
      ),
    ).toBe(true);

    // Total global memory rows in DB must stay 1 (never duplicated)
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE is_global = 1")
          .get() as { cnt: number }
      ).cnt,
    ).toBe(1);

    // Editing/deleting cloned M1 in forked session must NOT affect source session's M1
    const delClonedRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/memories/${clonedM1!.id}`,
      { method: "DELETE" },
    );
    expect(delClonedRes.status).toBe(204);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = ?")
          .get(m1.id) as { cnt: number }
      ).cnt,
    ).toBe(1);
  });

  it("preserves global memories across host and last-session deletion, rejects switching detached global memory back to local, and isolates memory_edges per session (R3-B1, R3-N1)", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);

    const { character, detail: s1 } = seedCharacterAndSession(
      runtime.db,
      "跨会话全局记忆角色",
    );
    const s2 = createSession(runtime.db, {
      characterId: character.id,
      title: "会话2",
      greetingIndex: 0,
    });

    const root1 = s1.ancestry[0]!.id;
    const u1 = appendUserNode(runtime.db, s1.session.id, root1, "查看星盘铭文。");
    const a1 = appendAssistantNode(
      runtime.db,
      s1.session.id,
      u1.id,
      "铭文写着她的本名是璃月。",
    );

    // Create two global memories from S1 (even passing sourceNodeId -> forced NULL on global)
    const g1Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "全局事实一：角色随身携带编号7749的青铜星盘。",
          category: "fact",
          salience: 0.95,
          sourceNodeId: a1.id,
          isGlobal: true,
        }),
      },
    );
    expect(g1Res.status).toBe(201);
    const g1 = v.parse(MemoryItemDtoSchema, await g1Res.json());
    expect(g1.isGlobal).toBe(true);
    expect(g1.sourceNodeId).toBeNull();

    const g2Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "全局事实二：角色对银杏香气有强烈记忆。",
          category: "fact",
          salience: 0.9,
          isGlobal: true,
        }),
      },
    );
    expect(g2Res.status).toBe(201);
    const g2 = v.parse(MemoryItemDtoSchema, await g2Res.json());

    // R3-N1: Insert edge between g1 and g2 scoped to S1 -> must NOT leak into S2's memory-graph
    runtime.db
      .prepare(
        `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_ms)
         VALUES (?, ?, ?, ?, 'shares_entity', 0.85, ?)`,
      )
      .run(createId("edge"), s1.session.id, g1.id, g2.id, Date.now());

    const s1GraphRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}/memory-graph`,
    );
    expect(s1GraphRes.status).toBe(200);
    const s1Graph = v.parse(MemoryGraphPayloadSchema, await s1GraphRes.json());
    expect(s1Graph.edges).toHaveLength(1);

    const s2GraphRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s2.session.id}/memory-graph`,
    );
    expect(s2GraphRes.status).toBe(200);
    const s2Graph = v.parse(MemoryGraphPayloadSchema, await s2GraphRes.json());
    expect(s2Graph.nodes.map((n) => n.id)).toContain(g1.id);
    expect(s2Graph.nodes.map((n) => n.id)).toContain(g2.id);
    expect(s2Graph.edges).toHaveLength(0);

    // S2 can list & retrieve g1 before deleting S1
    const s2ListBefore = (await (
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${s2.session.id}/memories`,
      )
    ).json()) as { memories: Array<v.InferOutput<typeof MemoryItemDtoSchema>> };
    expect(s2ListBefore.memories.map((m) => m.id)).toContain(g1.id);

    // Delete host session S1 -> global memories survive with sessionId === null, FTS & vec intact
    const delS1Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}`,
      { method: "DELETE" },
    );
    expect(delS1Res.status).toBe(204);

    const s2ListAfterS1 = (await (
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${s2.session.id}/memories`,
      )
    ).json()) as { memories: Array<v.InferOutput<typeof MemoryItemDtoSchema>> };
    const detachedG1 = s2ListAfterS1.memories.find((m) => m.id === g1.id);
    expect(detachedG1).toBeDefined();
    expect(detachedG1?.sessionId).toBeNull();
    expect(detachedG1?.isGlobal).toBe(true);

    // FTS and sqlite-vec rows for g1 remain intact after S1 deletion
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = ?")
          .get(g1.id) as { cnt: number }
      ).cnt,
    ).toBe(1);
    const hasVec = tryInitSqliteVec(runtime.db, false);
    if (hasVec) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id = ?")
            .get(g1.id) as { cnt: number }
        ).cnt,
      ).toBe(1);
    }

    // Retrieval from S2 still finds g1 via hybrid FTS/vec
    const retrievedFromS2 = await retrieveAncestryMemories(
      { db: runtime.db },
      {
        sessionId: s2.session.id,
        queryText: "青铜星盘 7749",
        limit: 5,
      },
    );
    expect(retrievedFromS2.memories.map((m) => m.id)).toContain(g1.id);

    // Detached global memory cannot be switched back to isGlobal: false -> 400 VALIDATION_FAILED (not 500)
    const switchBackRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/memories/${g1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ isGlobal: false }),
      },
    );
    expect(switchBackRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await switchBackRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Detached global memory can still be edited (content/salience) and reindexed safely without null crashes
    const editDetachedRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/memories/${g1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "全局事实一（修订）：角色随身携带编号7749的青铜星盘。",
        }),
      },
    );
    expect(editDetachedRes.status).toBe(200);
    const reindexAfterDetach = await runtime.app.request(
      "http://127.0.0.1:3001/api/memory/reindex",
      { method: "POST" },
    );
    expect(reindexAfterDetach.status).toBe(200);

    // Delete the LAST remaining session S2 -> create new session S3 -> global memories still survive!
    const delS2Res = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${s2.session.id}`,
      { method: "DELETE" },
    );
    expect(delS2Res.status).toBe(204);

    const s3 = createSession(runtime.db, {
      characterId: character.id,
      title: "会话3",
      greetingIndex: 0,
    });
    const s3List = (await (
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${s3.session.id}/memories`,
      )
    ).json()) as { memories: Array<v.InferOutput<typeof MemoryItemDtoSchema>> };
    expect(s3List.memories.map((m) => m.id)).toContain(g1.id);
    expect(s3List.memories.map((m) => m.id)).toContain(g2.id);

    // Delete character -> detached global memories + their FTS/vec rows are completely purged
    const delCharRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/characters/${character.id}`,
      { method: "DELETE" },
    );
    expect(delCharRes.status).toBe(204);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id IN (?, ?)")
          .get(g1.id, g2.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    expect(
      (
        runtime.db
          .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id IN (?, ?)")
          .get(g1.id, g2.id) as { cnt: number }
      ).cnt,
    ).toBe(0);
    if (hasVec) {
      expect(
        (
          runtime.db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_vec WHERE memory_id IN (?, ?)")
            .get(g1.id, g2.id) as { cnt: number }
        ).cnt,
      ).toBe(0);
    }
  });

  it("aborts reindex atomically without destructive writes on partial embedding failure, dim mismatch, or mid-flight abort (R3-B2)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "原子重建角色");
    const sessionId = detail.session.id;

    const m1 = await createMemory(deps, sessionId, {
      content: "第一条重要记忆：北塔钟楼藏着铜制怀表。",
      category: "fact",
      salience: 0.9,
      isGlobal: false,
    });
    const m2 = await createMemory(deps, sessionId, {
      content: "第二条重要记忆：南港灯塔在子夜闪三下红光。",
      category: "world_state",
      salience: 0.85,
      isGlobal: false,
    });
    expect(m1.embeddingDim).toBe(16);
    expect(m2.embeddingDim).toBe(16);

    const remoteProvider = {
      provider: {
        id: "prov_partial_embed",
        name: "Partial Embed",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-partial",
        defaultModel: "embed-3d",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "embed-3d",
    };

    // 1. Partial batch failure: 1st batch returns 3-dim vector, 2nd batch returns 503 (even after retry) -> 502 EMBEDDING_REINDEX_INCOMPLETE, zero DB writes
    let partialCallCount = 0;
    const partialDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => remoteProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () => {
        partialCallCount += 1;
        if (partialCallCount === 1) {
          return new Response(
            JSON.stringify({ data: [{ index: 0, embedding: [0.1, 0.2, 0.3] }] }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response("upstream unavailable", { status: 503 });
      },
    };

    await expect(
      reindexMemories(partialDeps, undefined, {
        batchSize: 1,
        maxBatchRetries: 1,
        retryDelayMs: 5,
      }),
    ).rejects.toMatchObject({
      status: 502,
      code: "EMBEDDING_REINDEX_INCOMPLETE",
    });
    expect(partialCallCount).toBe(3); // 1 ok + 1 fail + 1 retry fail

    // Both rows must retain original 16-dim embeddings & memories_vec remains intact and queryable
    const rowsAfterPartial = db
      .prepare(
        "SELECT id, embedding_dim, embedding_blob FROM memories WHERE id IN (?, ?) ORDER BY id ASC",
      )
      .all(m1.id, m2.id) as Array<{
      id: string;
      embedding_dim: number | null;
      embedding_blob: Buffer | null;
    }>;
    expect(rowsAfterPartial).toHaveLength(2);
    for (const row of rowsAfterPartial) {
      expect(row.embedding_dim).toBe(16);
      expect(row.embedding_blob).not.toBeNull();
    }
    const retrievalAfterPartial = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "北塔钟楼 铜制怀表",
      limit: 5,
    });
    expect(retrievalAfterPartial.memories.map((m) => m.id)).toContain(m1.id);
    if (tryInitSqliteVec(db, false)) {
      expect(retrievalAfterPartial.vectorBackend).toBe("sqlite-vec");
    }

    // 2. Dimension inconsistency within a single batch (3-dim vs 4-dim) -> 502 EMBEDDING_REINDEX_INCOMPLETE
    const mismatchDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => remoteProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            data: [
              { index: 0, embedding: [0.1, 0.2, 0.3] },
              { index: 1, embedding: [0.1, 0.2, 0.3, 0.4] },
            ],
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
    };
    await expect(reindexMemories(mismatchDeps)).rejects.toMatchObject({
      status: 502,
      code: "EMBEDDING_REINDEX_INCOMPLETE",
    });

    // 2b. Short batch response (length mismatch: 1 vector for 2 inputs) -> fail-closed 502 EMBEDDING_REINDEX_FAILED
    const shortBatchDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => remoteProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ data: [{ index: 0, embedding: [0.1, 0.2, 0.3] }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    };
    await expect(reindexMemories(shortBatchDeps)).rejects.toMatchObject({
      status: 502,
      code: "EMBEDDING_REINDEX_FAILED",
    });

    // 3. Mid-flight AbortController.abort() -> 503 MEMORY_REINDEX_ABORTED, existing vectors preserved, lock released
    const abortCtrl = new AbortController();
    const abortDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => remoteProvider,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () => {
        abortCtrl.abort(new Error("client-disconnected"));
        return new Response(
          JSON.stringify({ data: [{ embedding: [0.1, 0.2, 0.3] }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    };
    await expect(
      reindexMemories(abortDeps, abortCtrl.signal),
    ).rejects.toMatchObject({
      status: 503,
      code: "MEMORY_REINDEX_ABORTED",
    });

    // Lock was cleanly released after all failures -> subsequent valid reindex succeeds (not 409)
    const okRetry = await reindexMemories(deps);
    expect(okRetry.embeddingDim).toBe(16);
    expect(okRetry.reindexedCount).toBe(2);
  });

  it("prevents fork from inheriting uncommitted extraction claims and blocks stale writes on concurrent edit during extraction or episode distillation (R3-W1, R3-W2, R3-W3)", async () => {
    // --- W1: Fork during in-flight extraction leaves forked node memoryExtractedAt === null ---
    let onEmbedStarted: (() => void) | undefined;
    const embedStarted = new Promise<void>((resolve) => {
      onEmbedStarted = resolve;
    });
    let releaseEmbed: (() => void) | undefined;
    const embedGate = new Promise<void>((resolve) => {
      releaseEmbed = resolve;
    });
    let gateUsed = false;

    const runtime = createServerRuntime({
      devMode: false,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (input) => {
        const url = String(input);
        if (url.endsWith("/embeddings") && !gateUsed) {
          gateUsed = true;
          onEmbedStarted?.();
          await embedGate;
        }
        return new Response(
          JSON.stringify({ data: [{ embedding: [0.2, 0.4, 0.6, 0.8] }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });
    openDbs.push(runtime.db);

    const provRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/providers",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Gated Embed",
          kind: "openai-compatible",
          baseUrl: "https://api.example.test/v1",
          apiKey: "sk-gated",
          defaultModel: "embed-4d",
        }),
      },
    );
    expect(provRes.status).toBe(201);
    const prov = (await provRes.json()) as { id: string };
    await runtime.app.request(
      "http://127.0.0.1:3001/api/providers/slots/embedding",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providerId: prov.id, modelId: "embed-4d" }),
      },
    );

    const { detail: w1Sess } = seedCharacterAndSession(runtime.db, "分叉竞态角色");
    const w1Root = w1Sess.ancestry[0]!.id;
    const w1U1 = appendUserNode(runtime.db, w1Sess.session.id, w1Root, "寻找旧星图。");
    const w1A1 = appendAssistantNode(
      runtime.db,
      w1Sess.session.id,
      w1U1.id,
      "我们在穹顶夹层找到了刻有暗码的旧星图与铜镜。",
    );

    // Trigger extraction via star -> pauses inside gated embedding call
    const starRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${w1Sess.session.id}/messages/${w1A1.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(starRes.status).toBe(200);
    await embedStarted;

    // While extraction is in-flight, fork from w1A1 -> forked node must NOT inherit uncommitted memoryExtractedAt
    const forkRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${w1Sess.session.id}/fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: w1A1.id, title: "提取中分叉" }),
      },
    );
    expect(forkRes.status).toBe(201);
    const forked = (await forkRes.json()) as {
      session: { id: string };
      ancestry: Array<{ id: string; content: string; memoryExtractedAt: number | null }>;
    };
    const forkedA1 = forked.ancestry.find((n) => n.content === w1A1.content);
    expect(forkedA1).toBeDefined();
    expect(forkedA1?.memoryExtractedAt).toBeNull();

    releaseEmbed?.();
    await runtime.taskTracker.drain(2_000);

    // Forked session can independently extract memories for its cloned node
    const forkedExtract = await extractMemoriesForConfirmedNode(
      {
        db: runtime.db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
      },
      forked.session.id,
      forkedA1!.id,
    );
    expect(forkedExtract.skipped).toBe(false);
    expect(forkedExtract.createdCount).toBeGreaterThan(0);

    // --- W2: Concurrent editMessageNode during in-flight extraction blocks stale commit ---
    const { db: w2Db } = createTestContext({ devMode: false });
    openDbs.push(w2Db);
    const { detail: w2Sess } = seedCharacterAndSession(w2Db, "编辑竞态角色");
    const w2Root = w2Sess.ancestry[0]!.id;
    const w2U1 = appendUserNode(w2Db, w2Sess.session.id, w2Root, "查看桌上的盒子。");
    const w2A1 = appendAssistantNode(
      w2Db,
      w2Sess.session.id,
      w2U1.id,
      "旧内容：盒子里放着一面生锈的旧铜镜。",
    );

    let onW2Started: (() => void) | undefined;
    const w2Started = new Promise<void>((resolve) => {
      onW2Started = resolve;
    });
    let releaseW2: (() => void) | undefined;
    const w2Gate = new Promise<void>((resolve) => {
      releaseW2 = resolve;
    });

    const w2RemoteEmbed = {
      provider: {
        id: "prov_w2_embed",
        name: "W2 Embed",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-w2",
        defaultModel: "embed-4d",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "embed-4d",
    };

    const w2Deps: MemoryServiceDeps = {
      db: w2Db,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => w2RemoteEmbed,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () => {
        onW2Started?.();
        await w2Gate;
        return new Response(
          JSON.stringify({ data: [{ embedding: [0.1, 0.2, 0.3, 0.4] }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    };

    const staleExtractPromise = extractMemoriesForConfirmedNode(
      w2Deps,
      w2Sess.session.id,
      w2A1.id,
    );
    await w2Started;

    // User edits w2A1 while stale extraction is paused on embedding
    editMessageNode(w2Db, w2Sess.session.id, w2A1.id, {
      content: "新内容：盒子里放着一枚全新的蓝宝石怀表。",
    });
    // Fresh extraction runs on edited content
    const freshExtract = await extractMemoriesForConfirmedNode(
      {
        db: w2Db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      },
      w2Sess.session.id,
      w2A1.id,
    );
    expect(freshExtract.skipped).toBe(false);

    // Release paused stale extraction -> CAS rejects stale write cleanly
    releaseW2?.();
    const staleResult = await staleExtractPromise;
    expect(staleResult.skipped).toBe(true);
    expect(staleResult.createdCount).toBe(0);

    const storedW2Memories = w2Db
      .prepare("SELECT content FROM memories WHERE session_id = ?")
      .all(w2Sess.session.id) as Array<{ content: string }>;
    expect(storedW2Memories.some((m) => m.content.includes("旧铜镜"))).toBe(false);
    expect(storedW2Memories.some((m) => m.content.includes("蓝宝石怀表"))).toBe(
      true,
    );

    // --- W3: Concurrent edit inside episode chunk during remote distillation aborts stale summary ---
    const { db: w3Db } = createTestContext({ devMode: false });
    openDbs.push(w3Db);
    const { detail: w3Sess } = seedCharacterAndSession(w3Db, "摘要竞态角色");
    let parentId = w3Sess.ancestry[0]!.id;
    let editableChunkNodeId = parentId;
    // 1 root + 8 turns (16 nodes) = 17 nodes; nearHorizonTurns=6 -> cutoff=11 -> single chunk [0..7] includes turn 2
    for (let turn = 1; turn <= 8; turn += 1) {
      const u = appendUserNode(
        w3Db,
        w3Sess.session.id,
        parentId,
        `第${String(turn)}回合行动：沿回廊调查信号源。`,
      );
      const a = appendAssistantNode(
        w3Db,
        w3Sess.session.id,
        u.id,
        `第${String(turn)}回合记录：在${String(turn)}号阀门发现了旧铜钥匙。`,
      );
      if (turn === 2) {
        editableChunkNodeId = a.id;
      }
      parentId = a.id;
    }

    let onW3Started: (() => void) | undefined;
    const w3Started = new Promise<void>((resolve) => {
      onW3Started = resolve;
    });
    let releaseW3: (() => void) | undefined;
    const w3Gate = new Promise<void>((resolve) => {
      releaseW3 = resolve;
    });

    const w3RemoteMem = {
      provider: {
        id: "prov_w3_mem",
        name: "W3 Mem",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-w3",
        defaultModel: "mem-model",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "mem-model",
    };

    const w3Deps: MemoryServiceDeps = {
      db: w3Db,
      resolveMemoryProvider: () => w3RemoteMem,
      resolveEmbeddingProvider: () => null,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async (_input, init) => {
        const reqBody = typeof init?.body === "string" ? init.body : "";
        expect(reqBody).toContain("在2号阀门发现了旧铜钥匙");
        onW3Started?.();
        await w3Gate;
        return makeOpenAiSseResponse(
          "过期旧摘要：角色在2号阀门发现了旧铜钥匙。",
        );
      },
    };

    const distillPromise = maybeDistillEpisodeSummary(w3Deps, w3Sess.session.id, {
      nearHorizonTurns: 6,
      chunkSize: 8,
    });
    await w3Started;

    // Edit a node inside the chunk being distilled
    editMessageNode(w3Db, w3Sess.session.id, editableChunkNodeId, {
      content: "改写后的第2回合记录：阀门后面是一间空置的星图密室。",
    });

    releaseW3?.();
    const distillRes = await distillPromise;
    expect(distillRes.distilled).toBe(false);
    expect(distillRes.summary).toBeNull();

    const ancestryAfterW3 = resolveAncestry(w3Db, w3Sess.session.id);
    expect(ancestryAfterW3.every((n) => n.episodeSummary === null)).toBe(true);
  });

  it("Slice 4A: runs memory extraction & 900-char episode summary on native google via pi-ai (reasoning off, maxTokens 2048) with stderr fallback warning", async () => {
    const { db } = createTestContext({ devMode: false });
    openDbs.push(db);
    const { detail } = seedCharacterAndSession(db, "谷歌记忆角色");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(db, sessionId, rootId, "我把旧怀表交给了你。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "她收起旧怀表，约定子夜在天文台顶层会合。",
    );

    const googleMemSlot = {
      provider: {
        id: "prov_google_mem",
        name: "Google Mem",
        kind: "google" as const,
        baseUrl: "https://generativelanguage.googleapis.com/v1beta",
        apiKey: "gm-secret-should-not-leak-9911",
        defaultModel: "gemini-2.5-flash",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "gemini-2.5-flash",
    };

    const capturedUrls: string[] = [];
    const capturedBodies: Array<Record<string, unknown>> = [];
    const googleDeps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => googleMemSlot,
      resolveEmbeddingProvider: () => null,
      lookupFn: async () => [{ address: "142.250.190.1", family: 4 }],
      fetchImpl: async (input, init) => {
        capturedUrls.push(String(input));
        if (typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        const sse = `data: ${JSON.stringify({
          candidates: [
            {
              content: {
                role: "model",
                parts: [
                  {
                    text: JSON.stringify({
                      memories: [
                        {
                          content: "角色收下玩家交出的旧怀表，并约定子夜在天文台顶层会合。",
                          category: "relationship",
                          salience: 0.91,
                        },
                      ],
                    }),
                  },
                ],
              },
              finishReason: "STOP",
            },
          ],
          usageMetadata: {
            promptTokenCount: 40,
            candidatesTokenCount: 25,
            totalTokenCount: 65,
          },
        })}\n\n`;
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    };

    const extracted = await extractMemoriesForConfirmedNode(
      googleDeps,
      sessionId,
      a1.id,
    );
    expect(capturedUrls).toHaveLength(1);
    expect(capturedUrls[0]).toContain("gemini-2.5-flash");
    const genCfg = capturedBodies[0]!["generationConfig"] as Record<
      string,
      unknown
    >;
    expect(genCfg["maxOutputTokens"]).toBe(2048);
    expect(genCfg["thinkingConfig"]).toEqual({ thinkingBudget: 0 });
    expect(extracted.createdCount).toBe(1);
    expect(extracted.memories[0]?.content).toContain("旧怀表");

    // Episode summary on google includes text past 300 chars up to 900 chars
    const longMarker = "远端第九百字线索_MARKER_850";
    const padded = `${"甲".repeat(600)}${longMarker}${"乙".repeat(500)}`;
    let parentId = a1.id;
    for (let i = 0; i < 6; i += 1) {
      const u = appendUserNode(db, sessionId, parentId, i === 1 ? padded : `回合${String(i)}行动`);
      const a = appendAssistantNode(db, sessionId, u.id, `回合${String(i)}回应`);
      parentId = a.id;
    }
    const summaryBodies: string[] = [];
    const summaryRes = await maybeDistillEpisodeSummary(
      {
        ...googleDeps,
        fetchImpl: async (_input, init) => {
          summaryBodies.push(typeof init?.body === "string" ? init.body : "");
          const sse = `data: ${JSON.stringify({
            candidates: [
              {
                content: {
                  role: "model",
                  parts: [{ text: "双方交换旧怀表并追踪远端线索。" }],
                },
                finishReason: "STOP",
              },
            ],
          })}\n\n`;
          return new Response(sse, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        },
      },
      sessionId,
      { nearHorizonTurns: 4, chunkSize: 4 },
    );
    expect(summaryRes.distilled).toBe(true);
    expect(summaryRes.summary).toBe("双方交换旧怀表并追踪远端线索。");
    expect(summaryBodies[0]).toContain(longMarker);
    expect(summaryBodies[0]).not.toContain("乙".repeat(400));

    // Remote 500 emits structured stderr warning without leaking apiKey,
    // writes 0 heuristic rows, and rolls back memory_extracted_at = NULL for retry.
    const uFail = appendUserNode(db, sessionId, parentId, "我们检查了北塔密码锁。");
    const aFail = appendAssistantNode(db, sessionId, uFail.id, "密码锁发出清脆的声响并解锁了暗格。");
    const stderrChunks: string[] = [];
    const stderrSpy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((chunk: string | Uint8Array) => {
        stderrChunks.push(
          typeof chunk === "string"
            ? chunk
            : new TextDecoder().decode(chunk),
        );
        return true;
      });
    try {
      const fallbackRes = await extractMemoriesForConfirmedNode(
        {
          ...googleDeps,
          fetchImpl: async () => new Response("internal error", { status: 500 }),
        },
        sessionId,
        aFail.id,
      );
      expect(fallbackRes.skipped).toBe(false);
      expect(fallbackRes.createdCount).toBe(0);
      expect(getMessageNode(db, sessionId, aFail.id)?.memoryExtractedAt).toBeNull();
      const stderrText = stderrChunks.join("");
      expect(stderrText).toContain("memory-extraction");
      expect(stderrText).toContain("prov_google_mem");
      expect(stderrText).not.toContain("gm-secret-should-not-leak-9911");
    } finally {
      stderrSpy.mockRestore();
    }
  });

  it("Slice 4A: heuristic extraction respects dialogue quotes and preserves cleanUser quota", async () => {
    const { db } = createTestContext({ devMode: false });
    openDbs.push(db);
    const { detail } = seedCharacterAndSession(db, "引号断句角色");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(
      db,
      sessionId,
      rootId,
      "我把祖传银钥匙塞进大衣口袋，提醒她留意地下室通风口。",
    );
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "她压低声音说：“别动！钥匙藏在地下室暗格里。”窗外暴雨敲打着穹顶玻璃。煤油灯的火苗剧烈晃动了一下。远处钟楼敲响了午夜十二点。",
    );

    const extracted = await extractMemoriesForConfirmedNode(
      {
        db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      },
      sessionId,
      a1.id,
    );
    expect(extracted.createdCount).toBe(3);
    const contents = extracted.memories.map((m) => m.content);
    // Must keep quoted dialogue intact with balanced quotes
    const quoteMem = contents.find((c) => c.includes("别动！钥匙藏在地下室暗格里。"));
    expect(quoteMem).toBeDefined();
    expect(quoteMem).toContain("“别动！钥匙藏在地下室暗格里。”");
    // Must reserve at least one slot for user message despite 4 assistant sentences
    expect(contents.some((c) => c.includes("祖传银钥匙"))).toBe(true);
  });

  it("Slice 4A: supports native Google Gemini :embedContent with x-goog-api-key and taskType", async () => {
    const calls: Array<{
      url: string;
      headers: Headers;
      body: Record<string, unknown>;
    }> = [];
    const googleEmbedSlot = {
      provider: {
        id: "prov_gm_embed",
        name: "Google Embed",
        kind: "google" as const,
        baseUrl: "https://generativelanguage.googleapis.com/v1beta/",
        apiKey: "gm-embed-key-123",
        defaultModel: "models/gemini-embedding-001",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "models/gemini-embedding-001",
    };

    const docVec = await requestEmbedding("北塔暗门密码是0429", googleEmbedSlot, {
      taskType: "RETRIEVAL_DOCUMENT",
      lookupFn: async () => [{ address: "142.250.190.1", family: 4 }],
      fetchImpl: async (input, init) => {
        calls.push({
          url: String(input),
          headers: new Headers(init?.headers),
          body: JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>,
        });
        return new Response(
          JSON.stringify({ embedding: { values: [0.5, 0.25, -0.5, 0.75] } }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });
    expect(docVec).not.toBeNull();
    expect(docVec?.model).toBe("gemini-embedding-001");
    expect(docVec?.dim).toBe(4);
    expect(calls[0]?.url).toBe(
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
    );
    expect(calls[0]?.headers.get("x-goog-api-key")).toBe("gm-embed-key-123");
    expect(calls[0]?.body).toEqual({
      model: "models/gemini-embedding-001",
      content: { parts: [{ text: "北塔暗门密码是0429" }] },
      taskType: "RETRIEVAL_DOCUMENT",
    });

    // Retrieval sends RETRIEVAL_QUERY
    const { db } = createTestContext({ devMode: false, forceDisableVec: true });
    openDbs.push(db);
    const { detail } = seedCharacterAndSession(db, "向量查询角色");
    const queryTaskTypes: unknown[] = [];
    const memDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => googleEmbedSlot,
      forceDisableVec: true,
      lookupFn: async () => [{ address: "142.250.190.1", family: 4 }],
      fetchImpl: async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<
          string,
          unknown
        >;
        queryTaskTypes.push(parsed["taskType"]);
        return new Response(
          JSON.stringify({ embedding: { values: [0.5, 0.25, -0.5, 0.75] } }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    };
    await createMemory(memDeps, detail.session.id, {
      content: "北塔暗门密码是0429",
      category: "fact",
      salience: 0.9,
      isGlobal: false,
    });
    await retrieveAncestryMemories(memDeps, {
      sessionId: detail.session.id,
      queryText: "北塔暗门",
      limit: 4,
    });
    expect(queryTaskTypes).toEqual(["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]);
  });

  it("prioritizes latest user message with dedicated >=12 trigram quota so a 500-char assistant reply never starves a 6-char CJK user query in FTS5", async () => {
    const { db, deps } = createTestContext({
      devMode: false,
      forceDisableVec: true,
      depsOverride: {
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
      },
    });
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "西关掌柜");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    const verboseAssistant =
      "夜雨淅淅沥沥地敲打着青瓦屋檐，灯笼在潮湿的风里轻轻摇晃，长街尽头传来更夫沉闷的梆子声，柜台后算盘珠子噼啪作响，账房先生低头翻阅泛黄的旧账册，茶壶里的铁观音已经凉透了半截，门环上的铜绿在烛火下显得格外斑驳，走廊转角的木梯发出细碎的吱呀声。".repeat(
        5,
      );
    expect(Array.from(verboseAssistant).length).toBeGreaterThan(500);

    const userTurn = "广式水晶虾饺";
    const built = buildUserFirstRetrievalQuery(
      [
        { role: "assistant", content: verboseAssistant },
        { role: "user", content: userTurn },
      ],
      "西关掌柜",
    );
    expect(built.queryText).toBe(userTurn);
    expect(built.contextQueryText.length).toBeGreaterThan(0);
    expect(Array.from(built.contextQueryText).length).toBeLessThanOrEqual(160);
    expect(verboseAssistant.endsWith(built.contextQueryText)).toBe(true);

    // Long user query gets at least 12 dedicated trigrams even alongside verbose assistant tail
    const longUser = "请帮我核对北纬极光观测站地下档案室里的青铜星盘与银钥匙编号记录";
    const ftsLong = buildFtsTrigramQuery(longUser, verboseAssistant);
    expect(ftsLong).not.toBeNull();
    const emittedTerms = (ftsLong ?? "")
      .split(" OR ")
      .map((token) => token.replace(/^"|"$/g, ""));
    const userOwnedCount = emittedTerms.filter((term) =>
      longUser.includes(term),
    ).length;
    expect(userOwnedCount).toBeGreaterThanOrEqual(12);

    // Seed 10 distractor memories matching the 500-char assistant prose + 1 target matching 6-char user query
    for (let i = 0; i < 10; i += 1) {
      await createMemory(deps, sessionId, {
        content: `雨夜杂记${String(i)}：青瓦屋檐灯笼摇晃，算盘珠子噼啪作响，泛黄旧账册与门环铜绿。`,
        category: "world_state",
        salience: 0.95,
        sourceNodeId: rootId,
        isGlobal: false,
      });
    }
    const target = await createMemory(deps, sessionId, {
      content: "饮食偏好：旅人最爱吃刚出笼的广式水晶虾饺配热普洱。",
      category: "fact",
      salience: 0.55,
      sourceNodeId: rootId,
      isGlobal: false,
    });

    const result = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: built.queryText,
      contextQueryText: built.contextQueryText,
      limit: 4,
    });
    expect(result.vectorBackend).toBe("fts5-fallback");
    expect(result.memories[0]?.id).toBe(target.id);
    expect(result.items[0]?.matchedBy).toContain("fts");
  });

  it("accepts authoritative empty LLM memories:[] without heuristic fallback or warning, while preserving fallback on schema errors", async () => {
    const { db } = createTestContext({
      devMode: false,
      forceDisableVec: true,
    });
    openDbs.push(db);
    const { detail } = seedCharacterAndSession(db, "林雾");
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;

    const u1 = appendUserNode(db, sessionId, rootId, "嗯嗯，好呀，今天天气不错。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "是的呢，风挺轻柔的，喝杯茶休息一下吧。",
    );

    const mockProvider = {
      id: "prov_openai_mem_empty",
      name: "Mock OpenAI",
      kind: "openai-compatible" as const,
      baseUrl: "https://api.example.com/v1",
      apiKey: "sk-test-empty-memories",
      defaultModel: "gpt-4o-mini",
      useOutboundProxy: false,
      isBuiltin: false,
      version: 1,
      createdAtMs: Date.now(),
      updatedAtMs: Date.now(),
    };

    const makeOpenAiSse = (content: string) => {
      const payload = [
        `data: ${JSON.stringify({
          id: "chatcmpl-1",
          object: "chat.completion.chunk",
          created: 1,
          model: "gpt-4o-mini",
          choices: [{ index: 0, delta: { role: "assistant", content }, finish_reason: null }],
        })}`,
        `data: ${JSON.stringify({
          id: "chatcmpl-1",
          object: "chat.completion.chunk",
          created: 1,
          model: "gpt-4o-mini",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        })}`,
        "data: [DONE]",
        "",
      ].join("\n\n");
      return new Response(payload, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    };

    const stderrChunks: string[] = [];
    const stderrSpy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((chunk: string | Uint8Array) => {
        stderrChunks.push(
          typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk),
        );
        return true;
      });

    try {
      const emptyDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => ({
          provider: mockProvider,
          modelId: "gpt-4o-mini",
        }),
        lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
        fetchImpl: async () => makeOpenAiSse('{"memories":[]}'),
      };

      const res = await extractMemoriesForConfirmedNode(emptyDeps, sessionId, a1.id);
      expect(res.skipped).toBe(false);
      expect(res.createdCount).toBe(0);
      expect(res.memories).toEqual([]);
      expect(
        db
          .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE source_node_id = ?")
          .get(a1.id),
      ).toEqual({ cnt: 0 });
      // Stays marked extracted so repeated runs skip idempotently
      expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).not.toBeNull();
      const repeat = await extractMemoriesForConfirmedNode(emptyDeps, sessionId, a1.id);
      expect(repeat.skipped).toBe(true);
      expect(stderrChunks.join("")).not.toContain("empty_memories_payload");

      // Invalid remote schema emits schema_mismatch warning, writes 0 rows,
      // and rolls back memory_extracted_at = NULL instead of persisting heuristic splits.
      const u2 = appendUserNode(db, sessionId, a1.id, "我把银钥匙藏在花盆下方。");
      const a2 = appendAssistantNode(
        db,
        sessionId,
        u2.id,
        "她记下了花盆下的银钥匙位置。",
      );
      const badSchemaRes = await extractMemoriesForConfirmedNode(
        {
          ...emptyDeps,
          fetchImpl: async () => makeOpenAiSse('{"memories":"not-an-array"}'),
        },
        sessionId,
        a2.id,
      );
      expect(badSchemaRes.skipped).toBe(false);
      expect(badSchemaRes.createdCount).toBe(0);
      expect(getMessageNode(db, sessionId, a2.id)?.memoryExtractedAt).toBeNull();
      expect(stderrChunks.join("")).toContain("schema_mismatch");
    } finally {
      stderrSpy.mockRestore();
    }
  });

  it("Slice 4C: GET /api/sessions/:id/memories reports accurate pendingExtractionCount across in-flight & queued tasks and drops to 0 when done", async () => {
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    let releaseSecond!: () => void;
    const secondGate = new Promise<void>((resolve) => {
      releaseSecond = resolve;
    });
    let fetchCalls = 0;

    const runtime = createServerRuntime({
      devMode: false,
      forceDisableVec: true,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async () => {
        fetchCalls += 1;
        const callNum = fetchCalls;
        if (callNum === 1) {
          await firstGate;
        } else if (callNum === 2) {
          await secondGate;
        }
        const sse = [
          `data: ${JSON.stringify({
            id: `chatcmpl-${String(callNum)}`,
            object: "chat.completion.chunk",
            created: 1,
            model: "gpt-4o-mini",
            choices: [
              {
                index: 0,
                delta: {
                  role: "assistant",
                  content: JSON.stringify({
                    memories: [
                      {
                        content: `提取记忆批次 ${String(callNum)}`,
                        category: "fact",
                        salience: 0.8,
                      },
                    ],
                  }),
                },
                finish_reason: null,
              },
            ],
          })}`,
          `data: ${JSON.stringify({
            id: `chatcmpl-${String(callNum)}`,
            object: "chat.completion.chunk",
            created: 1,
            model: "gpt-4o-mini",
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
          })}`,
          "data: [DONE]",
          "",
        ].join("\n\n");
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });
    openDbs.push(runtime.db);

    try {
      const provRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/providers",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Mem Provider",
            kind: "openai-compatible",
            baseUrl: "https://api.example.com/v1",
            apiKey: "sk-mem-queue",
            defaultModel: "gpt-4o-mini",
          }),
        },
      );
      const prov = (await provRes.json()) as { id: string };
      await runtime.app.request(
        "http://127.0.0.1:3001/api/providers/slots/memory",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ providerId: prov.id, modelId: "gpt-4o-mini" }),
        },
      );

      const { detail } = seedCharacterAndSession(runtime.db, "星野琉璃");
      const sessionId = detail.session.id;
      const rootId = detail.ancestry[0]!.id;
      const u1 = appendUserNode(runtime.db, sessionId, rootId, "第一句");
      const a1 = appendAssistantNode(runtime.db, sessionId, u1.id, "第一条助手回复。");
      const u2 = appendUserNode(runtime.db, sessionId, a1.id, "第二句");
      const a2 = appendAssistantNode(runtime.db, sessionId, u2.id, "第二条助手回复。");

      const readMemories = async () => {
        const res = await runtime.app.request(
          `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
        );
        expect(res.status).toBe(200);
        return v.parse(SessionMemoriesResponseSchema, await res.json());
      };

      expect((await readMemories()).pendingExtractionCount).toBe(0);

      // Star a1 and a2 -> 1 in-flight + 1 queued = 2 pending (no double counting)
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a1.id}/star`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ starred: true }),
        },
      );
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a2.id}/star`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ starred: true }),
        },
      );

      await vi.waitFor(() => {
        expect(fetchCalls).toBe(1);
      });
      expect((await readMemories()).pendingExtractionCount).toBe(2);

      releaseFirst();
      await vi.waitFor(() => {
        expect(fetchCalls).toBe(2);
      });
      expect((await readMemories()).pendingExtractionCount).toBe(1);

      releaseSecond();
      await vi.waitFor(async () => {
        expect((await readMemories()).pendingExtractionCount).toBe(0);
      });
      const finalRes = await readMemories();
      expect(finalRes.memories).toHaveLength(2);
    } finally {
      releaseFirst();
      releaseSecond();
      await runtime.shutdown();
    }
  });

  it("batches reindexMemories (OpenAI input: string[] size 16 & Gemini :batchEmbedContents) with single-batch retry, progress, no-retry on 4xx, and fail-closed abort (Slice 4D)", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db, "批量向量角色");
    const sessionId = detail.session.id;

    // Seed 35 memories -> ceil(35 / 16) = 3 OpenAI batches: [16, 16, 3]
    for (let i = 0; i < 35; i += 1) {
      await createMemory(deps, sessionId, {
        content: `记忆条目 #${String(i)}：雾港灯塔记录第 ${String(i)} 号航船。`,
        category: "episodic",
        salience: 0.7,
        isGlobal: false,
      });
    }

    const openaiProvider = {
      provider: {
        id: "prov_batch_oai",
        name: "Batch OpenAI",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.openai.test/v1",
        apiKey: "sk-batch",
        defaultModel: "bge-m3",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "bge-m3",
    };

    const oaiBatchSizes: number[] = [];
    let batch2Attempts = 0;
    const progressEvents: Array<{
      processed: number;
      total: number;
      completedBatches: number;
      totalBatches: number;
      retriedBatches: number;
    }> = [];

    const oaiRes = await reindexMemories(
      {
        db,
        resolveEmbeddingProvider: () => openaiProvider,
        lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
        fetchImpl: async (_url, init) => {
          const parsed = JSON.parse(String(init?.body ?? "{}")) as {
            input: unknown;
          };
          expect(Array.isArray(parsed.input)).toBe(true);
          const inputs = parsed.input as string[];
          // Fail batch #2 once with transient 503 to verify single-batch retry
          if (oaiBatchSizes.length === 1 && batch2Attempts === 0) {
            batch2Attempts += 1;
            return new Response("transient overloaded", { status: 503 });
          }
          oaiBatchSizes.push(inputs.length);
          // Return out-of-order `index` entries to verify index-aligned reordering
          const data = inputs
            .map((text, idx) => {
              const marker = Number(text.match(/#(\d+)/)?.[1] ?? idx);
              return { index: idx, embedding: [marker + 0.1, 0.5, 0.25, 0.75] };
            })
            .reverse();
          return new Response(JSON.stringify({ data }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        },
      },
      undefined,
      {
        retryDelayMs: 5,
        onProgress: (p) => progressEvents.push(p),
      },
    );

    expect(oaiBatchSizes).toEqual([16, 16, 3]);
    expect(batch2Attempts).toBe(1);
    expect(oaiRes.reindexedCount).toBe(35);
    expect(oaiRes.totalCount).toBe(35);
    expect(oaiRes.batchCount).toBe(3);
    expect(oaiRes.retriedBatches).toBe(1);
    expect(oaiRes.embeddingDim).toBe(4);
    expect(progressEvents).toHaveLength(3);
    expect(progressEvents.map((p) => p.processed)).toEqual([16, 32, 35]);

    // Verify out-of-order index alignment persisted exact vector for entry #0 and #17
    const row17 = db
      .prepare("SELECT embedding_blob FROM memories WHERE content LIKE '记忆条目 #17：%'")
      .get() as { embedding_blob: Buffer | null };
    const vec17 = bufferToFloat32(row17.embedding_blob);
    expect(vec17?.[0]).toBeCloseTo(17.1, 4);

    // 2. Native Gemini `:batchEmbedContents` with x-goog-api-key
    const geminiProvider = {
      provider: {
        id: "prov_batch_gemini",
        name: "Batch Gemini",
        kind: "google" as const,
        baseUrl: "https://generativelanguage.googleapis.com/v1beta",
        apiKey: "gm-batch-key",
        defaultModel: "models/gemini-embedding-001",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "models/gemini-embedding-001",
    };

    const geminiBatchSizes: number[] = [];
    const geminiUrls: string[] = [];
    const geminiRes = await reindexMemories(
      {
        db,
        resolveEmbeddingProvider: () => geminiProvider,
        lookupFn: async () => [{ address: "142.250.190.78", family: 4 }],
        fetchImpl: async (url, init) => {
          geminiUrls.push(String(url));
          const headers = new Headers(init?.headers);
          expect(headers.get("x-goog-api-key")).toBe("gm-batch-key");
          const body = JSON.parse(String(init?.body ?? "{}")) as {
            requests: Array<{
              model: string;
              taskType: string;
              content: { parts: Array<{ text: string }> };
            }>;
          };
          expect(body.requests[0]?.model).toBe("models/gemini-embedding-001");
          expect(body.requests[0]?.taskType).toBe("RETRIEVAL_DOCUMENT");
          geminiBatchSizes.push(body.requests.length);
          return new Response(
            JSON.stringify({
              embeddings: body.requests.map(() => ({ values: [0.3, 0.6, 0.9] })),
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        },
      },
      undefined,
      { retryDelayMs: 5 },
    );
    expect(geminiBatchSizes).toEqual([16, 16, 3]);
    expect(
      geminiUrls.every((u) =>
        u.endsWith("/models/gemini-embedding-001:batchEmbedContents"),
      ),
    ).toBe(true);
    expect(geminiRes.embeddingModel).toBe("gemini-embedding-001");
    expect(geminiRes.embeddingDim).toBe(3);

    // 3. Non-retryable 400 client payload error MUST NOT retry and preserves previous 3-dim vectors
    let badReqCalls = 0;
    await expect(
      reindexMemories(
        {
          db,
          resolveEmbeddingProvider: () => openaiProvider,
          lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
          fetchImpl: async () => {
            badReqCalls += 1;
            return new Response("bad payload", { status: 400 });
          },
        },
        undefined,
        { retryDelayMs: 5 },
      ),
    ).rejects.toMatchObject({ status: 502, code: "EMBEDDING_REINDEX_FAILED" });
    expect(badReqCalls).toBe(1);

    const preservedDim = db
      .prepare("SELECT DISTINCT embedding_dim FROM memories")
      .all() as Array<{ embedding_dim: number | null }>;
    expect(preservedDim).toEqual([{ embedding_dim: 3 }]);

    // 4. AbortSignal cancels promptly during retry backoff and preserves existing vectors
    const abortCtrl = new AbortController();
    let abortRetryCalls = 0;
    const abortedPromise = reindexMemories(
      {
        db,
        resolveEmbeddingProvider: () => openaiProvider,
        lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
        fetchImpl: async () => {
          abortRetryCalls += 1;
          setTimeout(() => abortCtrl.abort(new Error("user cancelled")), 10);
          return new Response("busy", { status: 503 });
        },
      },
      abortCtrl.signal,
      { retryDelayMs: 5_000 },
    );
    await expect(abortedPromise).rejects.toMatchObject({
      status: 503,
      code: "MEMORY_REINDEX_ABORTED",
    });
    expect(abortRetryCalls).toBe(1);
  });

  it("persists, updates, and fork-clones epistemicType, holders, isLoopCarryover, and edge created_at_node_id", async () => {
    const { app, db } = createTestContext({ forceDisableVec: true });
    try {
      const { detail } = seedCharacterAndSession(db, "林雾");
      const sessionId = detail.session.id;
      const rootId = detail.session.activeLeafId!;
      const u1 = appendUserNode(db, sessionId, rootId, "我偷偷藏起钥匙。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "她在窗边张望。");

      // Create with defaults
      const defaultRes = await app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "窗外下着大雨。" }),
        },
      );
      expect(defaultRes.status).toBe(201);
      const defaultMem = v.parse(MemoryItemDtoSchema, await defaultRes.json());
      expect(defaultMem.epistemicType).toBe("fact");
      expect(defaultMem.holders).toEqual(["*"]);
      expect(defaultMem.isLoopCarryover).toBe(false);

      // Create with explicit epistemic fields
      const secretRes = await app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: "主角把黄铜钥匙藏进大衣暗袋。",
            sourceNodeId: u1.id,
            epistemicType: "lie",
            holders: ["user", "user"],
            isLoopCarryover: true,
          }),
        },
      );
      expect(secretRes.status).toBe(201);
      const secretMem = v.parse(MemoryItemDtoSchema, await secretRes.json());
      expect(secretMem.epistemicType).toBe("lie");
      expect(secretMem.holders).toEqual(["user"]);
      expect(secretMem.isLoopCarryover).toBe(true);

      // PATCH epistemic fields
      const patchRes = await app.request(
        `http://127.0.0.1:3001/api/memories/${secretMem.id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            epistemicType: "belief",
            holders: ["char", "user"],
            isLoopCarryover: false,
            expectedVersion: secretMem.version,
          }),
        },
      );
      expect(patchRes.status).toBe(200);
      const patched = v.parse(MemoryItemDtoSchema, await patchRes.json());
      expect(patched.epistemicType).toBe("belief");
      expect(patched.holders).toEqual(["char", "user"]);
      expect(patched.isLoopCarryover).toBe(false);

      // Add edges: one created at u1 (kept & remapped on fork from u1), one created at a1 (excluded on fork from u1)
      const rootMemRes = await app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: "钟楼大门反锁。",
            sourceNodeId: rootId,
          }),
        },
      );
      const rootMem = v.parse(MemoryItemDtoSchema, await rootMemRes.json());
      const now = Date.now();
      db.prepare(
        `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
         VALUES ('edge_u1', ?, ?, ?, 'related_to', 0.8, ?, ?),
                ('edge_future', ?, ?, ?, 'supersedes', 1.0, ?, ?)`,
      ).run(
        sessionId,
        secretMem.id,
        rootMem.id,
        u1.id,
        now,
        sessionId,
        secretMem.id,
        rootMem.id,
        a1.id,
        now + 1,
      );

      // Fork at u1
      const forked = forkSessionFromNode(
        db,
        sessionId,
        { fromNodeId: u1.id },
        {
          onAfterForkInTx: (conn, args) => {
            cloneSessionAncestryMemoriesInTx(conn, {
              ...args,
              forceDisableVec: true,
            });
          },
        },
      );

      const forkedListRes = await app.request(
        `http://127.0.0.1:3001/api/sessions/${forked.session.id}/memories`,
      );
      const forkedList = v.parse(
        SessionMemoriesResponseSchema,
        await forkedListRes.json(),
      );
      const clonedSecret = forkedList.memories.find((m) =>
        m.content.includes("黄铜钥匙"),
      );
      expect(clonedSecret?.epistemicType).toBe("belief");
      expect(clonedSecret?.holders).toEqual(["char", "user"]);
      expect(clonedSecret?.isLoopCarryover).toBe(false);

      const forkedEdges = db
        .prepare(
          "SELECT relation, created_at_node_id FROM memory_edges WHERE session_id = ?",
        )
        .all(forked.session.id) as Array<{
        relation: string;
        created_at_node_id: string | null;
      }>;
      const forkedU1Id = forked.ancestry.at(-1)?.id;
      expect(forkedEdges).toEqual([
        { relation: "related_to", created_at_node_id: forkedU1Id },
      ]);
    } finally {
      closeDatabase(db);
    }
  });

  it("expands {{user}} and {{char}} macros during memory extraction and episode summary without mutating raw message nodes", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      ensureProviderBaseline(db, true);
      const persona = createPersona(db, {
        name: "周明远",
        description: "海事保险勘验员",
        isDefault: false,
      });
      const char = createCharacter(
        { db },
        {
          name: "林栀",
          description: "旧钟楼守夜人",
          personality: "",
          scenario: "",
          firstMes: "{{user}} 踏上旧钟楼石阶时，{{char}} 递来一盏滚烫的铜油灯。",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "",
          characterVersion: "",
        },
      );
      const created = createSession(db, {
        characterId: char.id,
        personaId: persona.id,
        greetingIndex: 0,
      });
      const rootId = created.ancestry[0]!.id;
      const deps: MemoryServiceDeps = {
        db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
        forceDisableVec: true,
      };

      const extracted = await extractMemoriesForConfirmedNode(
        deps,
        created.session.id,
        rootId,
      );
      expect(extracted.createdCount).toBeGreaterThan(0);
      const joined = extracted.memories.map((m) => m.content).join("\n");
      expect(joined).toContain("周明远");
      expect(joined).toContain("林栀");
      expect(joined).not.toContain("{{user}}");
      expect(joined).not.toContain("{{char}}");
      // Source message node stays unmutated so persona hot-swap still works
      expect(getMessageNode(db, created.session.id, rootId)?.content).toContain(
        "{{user}}",
      );

      // Episode summary distillation also expands macros without mutating DB text
      const u1 = appendUserNode(
        db,
        created.session.id,
        rootId,
        "{{user}} 接过 {{char}} 递来的铜油灯并检查了表盖。",
      );
      const a1 = appendAssistantNode(
        db,
        created.session.id,
        u1.id,
        "{{char}} 提醒 {{user}} 留意机芯层的铅块。",
      );
      appendUserNode(db, created.session.id, a1.id, "我明白了。");

      const distilled = await maybeDistillEpisodeSummary(
        deps,
        created.session.id,
        { chunkSize: 2, nearHorizonTurns: 2 },
      );
      expect(distilled.distilled).toBe(true);
      expect(distilled.summary).toContain("周明远");
      expect(distilled.summary).toContain("林栀");
      expect(distilled.summary).not.toContain("{{user}}");
      expect(distilled.summary).not.toContain("{{char}}");
    } finally {
      closeDatabase(db);
    }
  });

  it("derives sparse degree-capped read-only constellation edges in buildMemoryGraphPayload without mutating memory_edges", async () => {
    const { db, deps } = createTestContext();
    openDbs.push(db);

    const { detail } = seedCharacterAndSession(db);
    const sessionId = detail.session.id;
    const setVec = (id: string, values: number[]) => {
      db.prepare("UPDATE memories SET embedding_blob = ?, embedding_dim = ? WHERE id = ?").run(
        float32ToBuffer(new Float32Array(values)),
        values.length,
        id,
      );
    };

    const cluster = await Promise.all(
      [
        [1, 0.01, 0, 0],
        [1, 0.02, 0, 0],
        [1, 0.03, 0, 0],
        [1, 0.04, 0, 0],
        [1, 0.05, 0, 0],
      ].map(async (vec, idx) => {
        const m = await createMemory(deps, sessionId, {
          content: `星图同簇记忆 ${String(idx)}`,
          category: "episodic",
        });
        setVec(m.id, vec);
        return m;
      }),
    );
    const outlier = await createMemory(deps, sessionId, {
      content: "完全正交的孤星记忆",
      category: "fact",
    });
    setVec(outlier.id, [0, 0, 1, 0]);
    const wrongDim = await createMemory(deps, sessionId, {
      content: "旧模型不同维度记忆",
      category: "fact",
    });
    setVec(wrongDim.id, [1, 0]);

    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_ms)
       VALUES (?, ?, ?, ?, 'supersedes', 1.0, ?)`,
    ).run("edge_sup_1", sessionId, cluster[0]!.id, cluster[1]!.id, Date.now());

    const graph = buildMemoryGraphPayload(db, sessionId);
    const persisted = graph.edges.filter((e) => e.id === "edge_sup_1");
    const viz = graph.edges.filter((e) => e.id.startsWith("viz:"));

    expect(persisted).toHaveLength(1);
    expect(viz.length).toBeGreaterThanOrEqual(2);
    expect(viz.every((e) => e.relation === "semantic_neighbor")).toBe(true);
    expect(viz.every((e) => e.weight >= 0.25 && e.weight <= 0.8)).toBe(true);

    // No duplicate edge over persisted supersedes pair, no outlier/wrong-dim connections, and degree <= 2.
    const pairKey = (a: string, b: string) => (a < b ? `${a}:${b}` : `${b}:${a}`);
    const supPair = pairKey(cluster[0]!.id, cluster[1]!.id);
    const degree = new Map<string, number>();
    for (const edge of graph.edges) {
      if (edge.id.startsWith("viz:")) {
        expect(pairKey(edge.sourceMemoryId, edge.targetMemoryId)).not.toBe(supPair);
      }
      expect(edge.sourceMemoryId).not.toBe(outlier.id);
      expect(edge.targetMemoryId).not.toBe(outlier.id);
      expect(edge.sourceMemoryId).not.toBe(wrongDim.id);
      expect(edge.targetMemoryId).not.toBe(wrongDim.id);
      degree.set(edge.sourceMemoryId, (degree.get(edge.sourceMemoryId) ?? 0) + 1);
      degree.set(edge.targetMemoryId, (degree.get(edge.targetMemoryId) ?? 0) + 1);
    }
    for (const deg of degree.values()) {
      expect(deg).toBeLessThanOrEqual(2);
    }

    const dbEdgeCount = db
      .prepare("SELECT COUNT(*) AS cnt FROM memory_edges WHERE session_id = ?")
      .get(sessionId) as { cnt: number };
    expect(dbEdgeCount.cnt).toBe(1);
  });
});
