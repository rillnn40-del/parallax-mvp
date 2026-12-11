import {
  CreateCharacterInputSchema,
  SessionMemoriesResponseSchema,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import {
  type SqliteDb,
  closeDatabase,
  openDatabase,
  runImmediateTransaction,
} from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  createCharacter,
  ensureDefaultPersona,
} from "../characters/service.ts";
import {
  ensureProviderBaseline,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  selectBranch,
} from "../sessions/service.ts";
import {
  EMBEDDING_FAUX_DIM,
  computeDeterministicFauxEmbedding,
  float32ToBuffer,
} from "./embeddings.ts";
import {
  formatEpistemicMemoriesBlock,
} from "../prompts/compiler-knowledge.ts";
import {
  isMemoryVisibleToActor,
  isMemoryVisibleToUser,
  resolveSupersededMemoryIds,
} from "./epistemic-ppr.ts";
import { extractMemoriesForConfirmedNode } from "./extraction.ts";
import { queryAncestryMemoryRows } from "./retrieval.ts";
import {
  type MemoryServiceDeps,
  commitEpistemicTurnBatchInTx,
  createMemory,
  listSessionMemories,
  retrieveAncestryMemories,
  tryInitSqliteVec,
} from "./service.ts";

function setupMemoryEnv(devMode = true): {
  readonly db: SqliteDb;
  readonly deps: MemoryServiceDeps;
  readonly characterId: string;
  readonly sessionId: string;
  readonly rootNodeId: string;
} {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureProviderBaseline(db, devMode);
  ensureDefaultPersona(db);

  const character = createCharacter(
    { db },
    v.parse(CreateCharacterInputSchema, {
      name: "雾岛绫",
      description: "古宅管家，擅长观察细节。",
      firstMes: "雨夜将至，欢迎回到雾岛宅邸。",
    }),
  );
  const detail = createSession(db, {
    characterId: character.id,
    title: "认知图谱测试",
    greetingIndex: 0,
    samplingParams: { executionMode: "singularity" },
  });
  const deps: MemoryServiceDeps = {
    db,
    resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
    resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    forceDisableVec: false,
  };

  return {
    db,
    deps,
    characterId: character.id,
    sessionId: detail.session.id,
    rootNodeId: detail.ancestry[0]!.id,
  };
}

describe("MVP-B Step 2 — sqlite-vec edge fixes, epistemic firewall, supersedes & PPR", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("retrieves a single embedded candidate via vec without sqlite-vec v0.1.9 IN(?) pushdown degradation", async () => {
    const { db, deps, characterId, sessionId } = setupMemoryEnv(true);
    openDbs.push(db);
    expect(tryInitSqliteVec(db, false)).toBe(true);

    // Seed an exact-matching memory in a DIFFERENT session so sqlite-vec global top-1
    // picks the other session when SQLite rewrites single-item `IN (?)` to `= ?`.
    const otherSession = createSession(db, {
      characterId,
      title: "干扰会话",
      greetingIndex: 0,
    });
    await createMemory(deps, otherSession.session.id, {
      content: "青铜罗盘指向哪个方向",
      category: "fact",
      salience: 0.9,
    });

    const onlyMem = await createMemory(deps, sessionId, {
      content: "阁楼暗门后的青铜罗盘指向正北偏东三度。",
      category: "fact",
      salience: 0.8,
    });
    expect(onlyMem.embeddingDim).toBe(EMBEDDING_FAUX_DIM);

    const result = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "青铜罗盘指向哪个方向",
      limit: 5,
    });

    expect(result.vectorBackend).toBe("sqlite-vec");
    const hit = result.items.find((item) => item.memory.id === onlyMem.id);
    expect(hit).toBeDefined();
    expect(hit?.matchedBy).toContain("vec");
  });

  it("does not allow null-embedding or dim-mismatched rows in the same batch to poison sqlite-vec hits", async () => {
    const { db, deps, characterId, sessionId, rootNodeId } = setupMemoryEnv(true);
    openDbs.push(db);
    expect(tryInitSqliteVec(db, false)).toBe(true);

    const embeddedA = await createMemory(deps, sessionId, {
      content: "书房壁炉左侧第三块砖后藏着遗嘱副本。",
      category: "fact",
      salience: 0.75,
    });
    const embeddedB = await createMemory(deps, sessionId, {
      content: "温室玻璃顶在昨晚的暴风雪中裂开一道缝隙。",
      category: "world_state",
      salience: 0.7,
    });

    // Insert a row with embedding_blob = NULL and a row with mismatched embedding_dim = 4
    const now = Date.now();
    const mismatchBlob = float32ToBuffer(new Float32Array([1, 0, 0, 0]));
    db.prepare(
      `INSERT INTO memories (
         id, session_id, character_id, source_node_id, is_global, category,
         content, salience, epistemic_type, holders_json, is_loop_carryover,
         embedding_model, embedding_dim, embedding_blob, version, created_at_ms, updated_at_ms
       ) VALUES (?, ?, ?, ?, 0, 'fact', ?, 0.9, 'fact', '["*"]', 0, NULL, NULL, NULL, 1, ?, ?),
                (?, ?, ?, ?, 0, 'fact', ?, 0.85, 'fact', '["*"]', 0, 'legacy-4d', 4, ?, 1, ?, ?)`,
    ).run(
      "mem_null_blob",
      sessionId,
      characterId,
      rootNodeId,
      "尚未生成向量的普通笔记。",
      now,
      now,
      "mem_dim_mismatch",
      sessionId,
      characterId,
      rootNodeId,
      "旧模型四维向量记录。",
      mismatchBlob,
      now + 1,
      now + 1,
    );

    const result = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "壁炉砖后的遗嘱副本",
      limit: 5,
    });

    expect(result.vectorBackend).toBe("sqlite-vec");
    const hitA = result.items.find((item) => item.memory.id === embeddedA.id);
    const hitB = result.items.find((item) => item.memory.id === embeddedB.id);
    expect(hitA?.matchedBy).toContain("vec");
    expect(hitB).toBeDefined();
  });

  it("enforces zero-leak Actor epistemic firewall on user-only secrets and blocks hidden PPR bridges", async () => {
    const { db, deps, sessionId, rootNodeId } = setupMemoryEnv(false);
    openDbs.push(db);

    const sharedAnchor = await createMemory(deps, sessionId, {
      content: "午夜钟声响起时客厅停电了。",
      category: "episodic",
      salience: 0.7,
      holders: ["*"],
      epistemicType: "fact",
    });
    const userSecretBridge = await createMemory(deps, sessionId, {
      content: "玩家在密室通风口独自看见保险箱密码是7391。",
      category: "fact",
      salience: 0.99,
      holders: ["user"],
      epistemicType: "fact",
    });
    const charBelief = await createMemory(deps, sessionId, {
      content: "雾岛绫怀疑停电只是老旧电路跳闸所致。",
      category: "fact",
      salience: 0.72,
      holders: ["char"],
      epistemicType: "belief",
    });
    const secretConnected = await createMemory(deps, sessionId, {
      content: "蓝色信封躺在地下金库最底层。",
      category: "fact",
      salience: 0.2,
      holders: ["*"],
      epistemicType: "fact",
    });

    const now = Date.now();
    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES ('e_anchor_secret', ?, ?, ?, 'related_to', 1.0, ?, ?),
              ('e_secret_vault', ?, ?, ?, 'related_to', 1.0, ?, ?)`,
    ).run(
      sessionId,
      sharedAnchor.id,
      userSecretBridge.id,
      rootNodeId,
      now,
      sessionId,
      userSecretBridge.id,
      secretConnected.id,
      rootNodeId,
      now + 1,
    );

    expect(isMemoryVisibleToActor(["user"])).toBe(false);
    expect(isMemoryVisibleToActor(["char"])).toBe(true);
    expect(isMemoryVisibleToActor(["*"])).toBe(true);
    expect(isMemoryVisibleToUser(["char"])).toBe(false);
    expect(isMemoryVisibleToUser(["user"])).toBe(true);
    expect(isMemoryVisibleToUser(["*"])).toBe(true);

    // Direct query for the user-only secret MUST return 0 bytes of it under forActorFirewall
    const actorRecall = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "保险箱密码7391 密室通风口 午夜钟声停电",
      limit: 10,
      forActorFirewall: true,
    });
    const actorIds = actorRecall.memories.map((m) => m.id);
    expect(actorIds).not.toContain(userSecretBridge.id);
    expect(actorIds).toContain(sharedAnchor.id);
    expect(actorIds).toContain(charBelief.id);
    expect(
      actorRecall.memories.some((m) => m.content.includes("7391")),
    ).toBe(false);

    // The node reachable ONLY through the user-only secret bridge must NOT get PPR boost
    const vaultEntry = actorRecall.items.find(
      (item) => item.memory.id === secretConnected.id,
    );
    expect(vaultEntry?.matchedBy).not.toContain("ppr");

    // Without firewall (e.g. impersonate / user view), user-only secret is visible
    const fullRecall = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "保险箱密码7391",
      limit: 10,
      forActorFirewall: false,
    });
    expect(fullRecall.memories.map((m) => m.id)).toContain(userSecretBridge.id);
  });

  it("computes tree-temporal supersedes invalidation and restores refuted beliefs across sibling branches", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);
    const db = runtime.db;
    const deps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    };

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "白石真琴",
        description: "侦探",
        firstMes: "案件开始了。",
      }),
    );
    const created = createSession(db, {
      characterId: character.id,
      greetingIndex: 0,
    });
    const sessionId = created.session.id;
    const rootId = created.ancestry[0]!.id;

    const u1 = appendUserNode(db, sessionId, rootId, "你觉得凶手是谁？");
    const a1BranchA = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "我核对了船票，园丁其实有不在场证明。",
    );
    const a1BranchB = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "目前还没有任何新证据。",
    );

    const oldBelief = await createMemory(deps, sessionId, {
      content: "园丁在案发当晚潜入了书房。",
      category: "fact",
      salience: 0.92,
      sourceNodeId: rootId,
      epistemicType: "belief",
    });
    const newFact = await createMemory(deps, sessionId, {
      content: "船票存根证实园丁案发当晚身在港岛。",
      category: "fact",
      salience: 0.9,
      sourceNodeId: a1BranchA.id,
      epistemicType: "fact",
    });

    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES ('edge_refute_a', ?, ?, ?, 'supersedes', 1.0, ?, ?)`,
    ).run(sessionId, newFact.id, oldBelief.id, a1BranchA.id, Date.now());

    // Branch A: oldBelief is superseded; list API returns it with isSuperseded=true, recall excludes it
    selectBranch(db, sessionId, a1BranchA.id);
    const listARes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/memories`,
    );
    const listA = v.parse(SessionMemoriesResponseSchema, await listARes.json());
    expect(listA.memories.find((m) => m.id === oldBelief.id)?.isSuperseded).toBe(
      true,
    );
    expect(listA.memories.find((m) => m.id === newFact.id)?.isSuperseded).toBe(
      false,
    );

    const recallA = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "园丁案发当晚潜入书房",
      limit: 10,
    });
    expect(recallA.memories.map((m) => m.id)).not.toContain(oldBelief.id);
    expect(recallA.memories.map((m) => m.id)).toContain(newFact.id);

    // Switch to sibling Branch B: refutation edge created at a1BranchA does NOT apply -> oldBelief restored!
    selectBranch(db, sessionId, a1BranchB.id);
    const listB = listSessionMemories(db, sessionId);
    expect(listB.find((m) => m.id === oldBelief.id)?.isSuperseded).toBe(false);
    expect(listB.find((m) => m.id === newFact.id)).toBeUndefined();

    const recallB = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "园丁案发当晚潜入书房",
      limit: 10,
    });
    expect(recallB.memories.map((m) => m.id)).toContain(oldBelief.id);

    // Pure helper check: createdAtNodeId = null supersedes unconditionally
    const globalSuperseded = resolveSupersededMemoryIds(
      [
        {
          targetMemoryId: oldBelief.id,
          relation: "supersedes",
          createdAtNodeId: null,
        },
      ],
      [rootId],
    );
    expect(globalSuperseded.has(oldBelief.id)).toBe(true);
  });

  it("includes is_loop_carryover = 1 rows in queryAncestryMemoryRows and commits atomic batches via commitEpistemicTurnBatchInTx", async () => {
    const { db, deps, characterId, sessionId, rootNodeId } = setupMemoryEnv(true);
    openDbs.push(db);
    const otherNode = appendAssistantNode(db, sessionId, rootNodeId, "分支节点");

    const baseMem = await createMemory(deps, sessionId, {
      content: "管家宣称酒窖钥匙早已遗失。",
      category: "fact",
      salience: 0.7,
      sourceNodeId: rootNodeId,
      epistemicType: "lie",
      holders: ["char"],
    });

    const vec = computeDeterministicFauxEmbedding("酒窖钥匙藏在花瓶底部");
    const batchResult = runImmediateTransaction(db, (conn) =>
      commitEpistemicTurnBatchInTx(conn, {
        sessionId,
        characterId,
        sourceNodeId: otherNode.id,
        createdAtNodeId: otherNode.id,
        memories: [
          {
            clientKey: "new_fact",
            content: "酒窖钥匙其实藏在玄关青花瓷花瓶底部。",
            category: "fact",
            salience: 0.9,
            epistemicType: "fact",
            holders: ["user"],
            embedding: {
              vector: vec,
              model: "faux-embed-v1",
              dim: EMBEDDING_FAUX_DIM,
            },
          },
          {
            clientKey: "carry_clue",
            content: "上一周目得知地窖暗锁密码是0412。",
            category: "fact",
            salience: 0.95,
            epistemicType: "fact",
            holders: ["user"],
            isLoopCarryover: true,
            sourceNodeId: otherNode.id,
          },
        ],
        edges: [
          {
            sourceMemoryId: "new_fact",
            targetMemoryId: baseMem.id,
            relation: "supersedes",
            weight: 1.0,
          },
          {
            sourceMemoryId: "new_fact",
            targetMemoryId: "non_existent_mem_id",
            relation: "related_to",
            weight: 0.5,
          },
        ],
      }),
    );

    expect(batchResult.createdMemoryIds).toHaveLength(2);
    expect(batchResult.createdEdgeIds).toHaveLength(1);
    const carryoverId = batchResult.idByClientKey.get("carry_clue")!;
    expect(carryoverId).toBeTruthy();

    // Even when querying ancestry [rootNodeId] (excluding otherNode), is_loop_carryover=1 is included
    const rootRows = queryAncestryMemoryRows(db, sessionId, characterId, [
      rootNodeId,
    ]);
    expect(rootRows.map((r) => r.id)).toContain(carryoverId);

    // At otherNode, baseMem is superseded by new_fact
    const listAtOther = listSessionMemories(db, sessionId);
    expect(listAtOther.find((m) => m.id === baseMem.id)?.isSuperseded).toBe(true);
  });

  it("tags user-turn heuristic fallback memories as user-only holders when memory slot is unbound", async () => {
    const { db, deps, sessionId, rootNodeId } = setupMemoryEnv(false);
    const unboundDeps: MemoryServiceDeps = {
      ...deps,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
    };

    const userNode = appendUserNode(
      db,
      sessionId,
      rootNodeId,
      "我独自把黄铜密钥9941藏进了书桌暗格。",
    );
    const assistantNode = appendAssistantNode(
      db,
      sessionId,
      userNode.id,
      "走廊尽头的旧挂钟敲响了十二下。",
    );

    const extracted = await extractMemoriesForConfirmedNode(
      unboundDeps,
      sessionId,
      assistantNode.id,
    );
    expect(extracted.failed).toBe(false);
    const userMem = extracted.memories.find((m) => m.content.includes("9941"));
    const assistantMem = extracted.memories.find((m) =>
      m.content.includes("挂钟"),
    );
    expect(userMem?.holders).toEqual(["user"]);
    expect(assistantMem?.holders).toEqual(["*"]);

    const actorRecall = await retrieveAncestryMemories(unboundDeps, {
      sessionId,
      queryText: "黄铜密钥9941",
      limit: 10,
      forActorFirewall: true,
    });
    expect(
      actorRecall.memories.some((m) => m.content.includes("9941")),
    ).toBe(false);
  });

  it("ranks rare 2-char CJK entities above high-DF distractor memories via unified continuous-IDF BM25 and suppresses glue-only matches", async () => {
    const { db, deps, sessionId } = setupMemoryEnv(false);
    openDbs.push(db);

    for (let i = 0; i < 20; i += 1) {
      await createMemory(deps, sessionId, {
        content: `昨天在客厅说过的那件事情让第${String(i)}位客人一直在喝茶聊天。`,
        category: "episodic",
        salience: 0.9,
      });
    }
    const targetMem = await createMemory(deps, sessionId, {
      content: "青霜悄悄把旧海图留在走廊尽头的柜子里。",
      category: "fact",
      salience: 0.5,
    });

    const recall = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "青霜昨天在客厅说过的那件事情",
      limit: 5,
    });
    expect(recall.items[0]?.memory.id).toBe(targetMem.id);
    expect(recall.items[0]?.matchedBy).toContain("bm25");

    const glueOnly = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "的了在",
      limit: 5,
    });
    expect(glueOnly.items.some((item) => item.matchedBy.includes("bm25"))).toBe(
      false,
    );
  });

  it("propagates 1-hop and 2-hop associative recall via damped Epistemic PPR while severing secret, superseded, and sibling-branch bridges", async () => {
    const { db, deps, sessionId, rootNodeId } = setupMemoryEnv(false);
    openDbs.push(db);

    const u1 = appendUserNode(db, sessionId, rootNodeId, "北码头出事了吗？");
    const branchA = appendAssistantNode(db, sessionId, u1.id, "钟楼熄灯了。");
    const branchB = appendAssistantNode(db, sessionId, u1.id, "另一条时间线。");

    // 10 high-salience unrelated distractors
    for (let i = 0; i < 10; i += 1) {
      await createMemory(deps, sessionId, {
        content: `日常茶话会第${String(i)}次记录了庭院花卉修剪进度。`,
        category: "episodic",
        salience: 0.92,
        sourceNodeId: rootNodeId,
      });
    }

    const seedA = await createMemory(deps, sessionId, {
      content: "暴雨夜北码头钟楼突然熄灯停摆。",
      category: "episodic",
      salience: 0.7,
      sourceNodeId: branchA.id,
    });
    const hop1 = await createMemory(deps, sessionId, {
      content: "灯塔看守人急忙在阁楼点燃备用鲸油灯。",
      category: "episodic",
      salience: 0.4,
      sourceNodeId: branchA.id,
    });
    const hop2 = await createMemory(deps, sessionId, {
      content: "港务长趁机在南舱卸载一批未申报的走私货箱。",
      category: "fact",
      salience: 0.4,
      sourceNodeId: branchA.id,
    });
    const refutedBridge = await createMemory(deps, sessionId, {
      content: "传言电路故障是流浪猫咬断电缆所致。",
      category: "fact",
      salience: 0.6,
      sourceNodeId: rootNodeId,
      epistemicType: "belief",
    });
    const refutation = await createMemory(deps, sessionId, {
      content: "电工检查后证实电缆系人为利器切断。",
      category: "fact",
      salience: 0.85,
      sourceNodeId: branchA.id,
    });
    const behindRefuted = await createMemory(deps, sessionId, {
      content: "流浪猫常在老仓库屋檐下躲雨。",
      category: "fact",
      salience: 0.3,
      sourceNodeId: rootNodeId,
    });
    const siblingTarget = await createMemory(deps, sessionId, {
      content: "兄弟分支独有的隐藏证词藏在红漆匣内。",
      category: "fact",
      salience: 0.3,
      sourceNodeId: rootNodeId,
    });

    const now = Date.now();
    const insEdge = db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    // Valid safe 2-hop chain on Branch A
    insEdge.run("e_a_h1", sessionId, seedA.id, hop1.id, "causes", 0.9, branchA.id, now);
    insEdge.run("e_h1_h2", sessionId, hop1.id, hop2.id, "related_to", 0.85, branchA.id, now + 1);
    // Refuted bridge chain: seedA -> refutedBridge (superseded on Branch A) -> behindRefuted
    insEdge.run("e_a_ref", sessionId, seedA.id, refutedBridge.id, "related_to", 0.9, rootNodeId, now + 2);
    insEdge.run("e_ref_cat", sessionId, refutedBridge.id, behindRefuted.id, "related_to", 0.9, rootNodeId, now + 3);
    insEdge.run("e_sup_ref", sessionId, refutation.id, refutedBridge.id, "supersedes", 1.0, branchA.id, now + 4);
    // Sibling-branch-only associative edge (created on Branch B)
    insEdge.run("e_sib_only", sessionId, seedA.id, siblingTarget.id, "related_to", 0.95, branchB.id, now + 5);

    const branchAAncestry = [rootNodeId, u1.id, branchA.id];
    const recallA = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "北码头钟楼熄灯",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 6,
    });

    expect(recallA.items[0]?.memory.id).toBe(seedA.id);
    const hitHop1 = recallA.items.find((item) => item.memory.id === hop1.id);
    const hitHop2 = recallA.items.find((item) => item.memory.id === hop2.id);
    expect(hitHop1).toBeDefined();
    expect(hitHop1?.matchedBy).toContain("ppr");
    expect(hitHop2).toBeDefined();
    expect(hitHop2?.matchedBy).toContain("ppr");

    // Superseded node and the node reachable ONLY behind it must NOT get PPR boost
    expect(recallA.memories.map((m) => m.id)).not.toContain(refutedBridge.id);
    const hitCat = recallA.items.find((item) => item.memory.id === behindRefuted.id);
    expect(hitCat?.matchedBy ?? []).not.toContain("ppr");

    // Sibling-branch edge created on branchB must NOT propagate on branchA
    const hitSibOnA = recallA.items.find((item) => item.memory.id === siblingTarget.id);
    expect(hitSibOnA?.matchedBy ?? []).not.toContain("ppr");

    // Zero-relevance out-of-domain query must NEVER trigger phantom PPR from salience alone
    const oodRecall = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "火星轨道空间站量子芯片",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    expect(oodRecall.items.some((item) => item.matchedBy.includes("ppr"))).toBe(
      false,
    );
  });

  it("derives zero-migration narrative timeline stages from ancestryNodeIds, breaks equal-relevance ties by narrative recency, and orders epistemic prompt lines chronologically", async () => {
    const { db, deps, sessionId, rootNodeId } = setupMemoryEnv(false);
    openDbs.push(db);

    const ancestry: string[] = [rootNodeId];
    let parentId = rootNodeId;
    const assistantNodeIds: string[] = [];
    for (let t = 1; t <= 5; t += 1) {
      const u = appendUserNode(db, sessionId, parentId, `第${String(t)}轮提问`);
      const a = appendAssistantNode(db, sessionId, u.id, `第${String(t)}轮回复`);
      ancestry.push(u.id, a.id);
      assistantNodeIds.push(a.id);
      parentId = a.id;
    }

    // Create recent memory FIRST so its wall-clock updated_at_ms is OLDER than earlyMem,
    // proving ranking uses narrative ancestry depth rather than wall-clock timestamp.
    const recentMem = await createMemory(deps, sessionId, {
      content: "港务铜钥匙目前放在钟楼二层抽屉里。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: assistantNodeIds[4]!,
    });
    const midMem = await createMemory(deps, sessionId, {
      content: "港务铜钥匙曾在雾夜被借去检修铁闸。",
      category: "episodic",
      salience: 0.75,
      sourceNodeId: assistantNodeIds[2]!,
    });
    const earlyMem = await createMemory(deps, sessionId, {
      content: "港务铜钥匙最初挂在北门值班室墙上。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: assistantNodeIds[0]!,
    });
    const globalMem = await createMemory(deps, sessionId, {
      content: "雾岛绫向来习惯把重要钥匙编上铜牌。",
      category: "fact",
      salience: 0.7,
      isGlobal: true,
    });

    const recall = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "港务铜钥匙",
      ancestryNodeIds: ancestry,
      limit: 6,
    });

    const recentItem = recall.items.find((i) => i.memory.id === recentMem.id);
    const midItem = recall.items.find((i) => i.memory.id === midMem.id);
    const earlyItem = recall.items.find((i) => i.memory.id === earlyMem.id);
    const globalItem = recall.items.find((i) => i.memory.id === globalMem.id);

    expect(recentItem).toBeDefined();
    expect(earlyItem).toBeDefined();
    expect(recentItem!.score).toBeGreaterThan(earlyItem!.score);
    expect(recentItem!.timelineStage).toBe("近期");
    expect(midItem!.timelineStage).toBe("较早");
    expect(earlyItem!.timelineStage).toBe("早期");
    expect(globalItem!.timelineStage).toBe("长期设定");
    expect(recentItem!.narrativeTurnIndex).toBeGreaterThan(
      earlyItem!.narrativeTurnIndex!,
    );

    // Chronological ordering inside epistemic prompt block: 长期设定 -> 早期 -> 较早 -> 近期
    const formatted = formatEpistemicMemoriesBlock([
      {
        id: `memory-${recentMem.id}`,
        rawId: recentMem.id,
        label: "长期记忆",
        tier: "knowledge",
        content: `- [世界状态·近期] ${recentMem.content}`,
        epistemicType: "fact",
        tokens: 20,
        originalIndex: 0,
        narrativeOrder: recentItem!.narrativeTurnIndex ?? -1,
        included: true,
        truncated: false,
        reason: null,
      },
      {
        id: `memory-${earlyMem.id}`,
        rawId: earlyMem.id,
        label: "长期记忆",
        tier: "knowledge",
        content: `- [世界状态·早期] ${earlyMem.content}`,
        epistemicType: "fact",
        tokens: 20,
        originalIndex: 1,
        narrativeOrder: earlyItem!.narrativeTurnIndex ?? -1,
        included: true,
        truncated: false,
        reason: null,
      },
      {
        id: `memory-${globalMem.id}`,
        rawId: globalMem.id,
        label: "长期记忆",
        tier: "knowledge",
        content: `- [事实·长期设定] ${globalMem.content}`,
        epistemicType: "fact",
        tokens: 20,
        originalIndex: 2,
        narrativeOrder: -1,
        included: true,
        truncated: false,
        reason: null,
      },
    ]);
    const idxGlobal = formatted.indexOf("[事实·长期设定]");
    const idxEarly = formatted.indexOf("[世界状态·早期]");
    const idxRecent = formatted.indexOf("[世界状态·近期]");
    expect(idxGlobal).toBeGreaterThanOrEqual(0);
    expect(idxGlobal).toBeLessThan(idxEarly);
    expect(idxEarly).toBeLessThan(idxRecent);
  });
});
