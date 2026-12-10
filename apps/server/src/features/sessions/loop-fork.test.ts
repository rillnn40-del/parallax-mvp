import {
  ApiErrorEnvelopeSchema,
  CreateCharacterInputSchema,
  SessionDetailDtoSchema,
  SessionMemoriesResponseSchema,
  type WorldStateSnapshot,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase } from "../../db/database.ts";
import { createCharacter, getDefaultPersona } from "../characters/service.ts";
import {
  createMemory,
  retrieveAncestryMemories,
  tryInitSqliteVec,
} from "../memory/service.ts";
import { buildGoldenPrompt } from "../prompts/golden-prompt.ts";
import { resolveSlotProvider } from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  selectBranch,
  updateNodeStateSnapshot,
} from "./service.ts";

describe("MVP-B Step 2 — POST /api/sessions/:id/loop-fork integration", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("clones root->fromNodeId with snapshot, increments loopCount, carries over active user-visible post-fork memories behind Actor firewall, and excludes char-only/superseded/sibling memories", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);
    const db = runtime.db;
    const app = runtime.app;
    const memoryDeps = {
      db,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    };

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "黑泽玲",
        description: "时钟塔守夜人。",
        firstMes: "钟楼大门刚刚合拢。",
      }),
    );
    const persona = getDefaultPersona(db);
    const source = createSession(db, {
      characterId: character.id,
      personaId: persona?.id ?? null,
      title: "午夜钟楼",
      greetingIndex: 0,
      samplingParams: { executionMode: "singularity" },
    });
    const sourceId = source.session.id;
    const rootId = source.ancestry[0]!.id;

    // Build main active branch: root -> u1 -> a1 -> u2 -> a2 (death leaf)
    const u1 = appendUserNode(db, sourceId, rootId, "先检查一楼大厅。");
    const a1 = appendAssistantNode(db, sourceId, u1.id, "大厅吊灯微微摇晃。");
    const u2 = appendUserNode(db, sourceId, a1.id, "推开地下室铁门。");
    const a2 = appendAssistantNode(
      db,
      sourceId,
      u2.id,
      "毒雾涌出，你在倒下前看清了门牌密码4826。",
    );

    // Abandoned sibling branch under a1: root -> u1 -> a1 -> u2_sib
    const u2Sib = appendUserNode(db, sourceId, a1.id, "改去顶楼阳台。");
    // Ensure main branch is active
    selectBranch(db, sourceId, a2.id);

    const snapAtA1: WorldStateSnapshot = {
      worldTick: "23:15 大厅吊灯摇晃",
      tension: 0.42,
      chekhovGuns: [
        {
          id: "gun_key",
          title: "生锈的铜钥匙",
          description: "藏在壁炉灰烬下",
          stage: "planted",
          plantedAtNodeId: a1.id,
        },
      ],
      prewarmedBrief: "她轻声提醒你别碰大厅右侧的暗门。",
      updatedAtMs: 1_765_000_000_100,
    };
    const snapAtA2: WorldStateSnapshot = {
      worldTick: "23:45 地下室毒雾爆发",
      tension: 0.99,
      chekhovGuns: [],
      prewarmedBrief: "一切陷入黑暗。",
      updatedAtMs: 1_765_000_000_200,
    };
    updateNodeStateSnapshot(db, a1.id, JSON.stringify(snapAtA1));
    updateNodeStateSnapshot(db, a2.id, JSON.stringify(snapAtA2));

    // Memories across layers
    const globalMem = await createMemory(memoryDeps, sourceId, {
      content: "黑泽玲左腕戴着从不离身的怀表。",
      category: "fact",
      salience: 0.8,
      isGlobal: true,
    });
    const ancestorMem = await createMemory(memoryDeps, sourceId, {
      content: "一楼大厅的壁炉里还有余温。",
      category: "world_state",
      salience: 0.75,
      sourceNodeId: a1.id,
      holders: ["*"],
      epistemicType: "fact",
    });
    const rootMem = await createMemory(memoryDeps, sourceId, {
      content: "钟楼大门在十一点后自动反锁。",
      category: "world_state",
      salience: 0.7,
      sourceNodeId: rootId,
      holders: ["*"],
    });

    // Post-fork memories on active branch
    const postSharedClue = await createMemory(memoryDeps, sourceId, {
      content: "地下室铁门逃生密码是4826。",
      category: "fact",
      salience: 0.95,
      sourceNodeId: a2.id,
      holders: ["*"],
      epistemicType: "fact",
    });
    const postUserClue = await createMemory(memoryDeps, sourceId, {
      content: "毒雾机关的开关藏在楼梯第三级台阶下。",
      category: "fact",
      salience: 0.92,
      sourceNodeId: u2.id,
      holders: ["user"],
      epistemicType: "fact",
    });
    const postCharSecret = await createMemory(memoryDeps, sourceId, {
      content: "黑泽玲私下准备把真凶的信件烧毁。",
      category: "fact",
      salience: 0.9,
      sourceNodeId: a2.id,
      holders: ["char"],
      epistemicType: "lie",
    });
    const postSuperseded = await createMemory(memoryDeps, sourceId, {
      content: "误以为地下室门密码是1111。",
      category: "fact",
      salience: 0.8,
      sourceNodeId: u2.id,
      holders: ["*"],
      epistemicType: "belief",
    });

    // Sibling branch memory (NOT on active branch)
    await createMemory(memoryDeps, sourceId, {
      content: "顶楼阳台的栏杆断裂了。",
      category: "world_state",
      salience: 0.85,
      sourceNodeId: u2Sib.id,
      holders: ["*"],
    });

    const now = Date.now();
    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES ('lf_anc_edge', ?, ?, ?, 'related_to', 0.8, ?, ?),
              ('lf_refute_post', ?, ?, ?, 'supersedes', 1.0, ?, ?)`,
    ).run(
      sourceId,
      ancestorMem.id,
      rootMem.id,
      a1.id,
      now,
      sourceId,
      postSharedClue.id,
      postSuperseded.id,
      a2.id,
      now + 1,
    );

    // Execute POST /api/sessions/:id/loop-fork
    const res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sourceId}/loop-fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: a1.id }),
      },
    );
    expect(res.status).toBe(201);
    const loop1 = v.parse(SessionDetailDtoSchema, await res.json());

    expect(loop1.session.id).not.toBe(sourceId);
    expect(loop1.session.loopCount).toBe(1);
    expect(loop1.ancestry).toHaveLength(3); // root -> u1 -> a1
    expect(loop1.ancestry.map((n) => n.content)).toEqual([
      "钟楼大门刚刚合拢。",
      "先检查一楼大厅。",
      "大厅吊灯微微摇晃。",
    ]);
    // Preserves state_snapshot_json at fromNodeId (a1), NOT a2!
    expect(loop1.activeWorldSnapshot).toEqual(snapAtA1);

    // Inspect memories in loop1
    const memListRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${loop1.session.id}/memories`,
    );
    expect(memListRes.status).toBe(200);
    const memList = v.parse(
      SessionMemoriesResponseSchema,
      await memListRes.json(),
    );

    // Global memory is shared (not duplicated in memories table)
    const globalCountRow = db
      .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE is_global = 1")
      .get() as { cnt: number };
    expect(globalCountRow.cnt).toBe(1);
    expect(memList.memories.some((m) => m.id === globalMem.id)).toBe(true);

    // Ancestral memories cloned with remapped sourceNodeId
    const clonedAnc = memList.memories.find((m) =>
      m.content.includes("壁炉里还有余温"),
    );
    expect(clonedAnc?.sourceNodeId).toBe(loop1.ancestry[2]!.id);
    expect(clonedAnc?.isLoopCarryover).toBe(false);
    expect(clonedAnc?.holders).toEqual(["*"]);

    // Ancestral edge remapped to cloned a1
    const loopEdges = db
      .prepare(
        "SELECT relation, created_at_node_id FROM memory_edges WHERE session_id = ?",
      )
      .all(loop1.session.id) as Array<{
      relation: string;
      created_at_node_id: string | null;
    }>;
    expect(loopEdges).toEqual([
      { relation: "related_to", created_at_node_id: loop1.ancestry[2]!.id },
    ]);

    // Post-fork active user-visible memories carried over as user-only with sourceNodeId = null
    const carryPassword = memList.memories.find((m) =>
      m.content.includes("4826"),
    );
    expect(carryPassword).toBeDefined();
    expect(carryPassword?.id).not.toBe(postSharedClue.id);
    expect(carryPassword?.sourceNodeId).toBeNull();
    expect(carryPassword?.isLoopCarryover).toBe(true);
    expect(carryPassword?.holders).toEqual(["user"]);

    const carrySwitch = memList.memories.find((m) =>
      m.content.includes("楼梯第三级台阶"),
    );
    expect(carrySwitch).toBeDefined();
    expect(carrySwitch?.id).not.toBe(postUserClue.id);
    expect(carrySwitch?.sourceNodeId).toBeNull();
    expect(carrySwitch?.isLoopCarryover).toBe(true);
    expect(carrySwitch?.holders).toEqual(["user"]);

    // Excluded: char-only secret, superseded belief, abandoned sibling memory
    expect(
      memList.memories.some((m) => m.content.includes(postCharSecret.content)),
    ).toBe(false);
    expect(memList.memories.some((m) => m.content.includes("1111"))).toBe(false);
    expect(
      memList.memories.some((m) => m.content.includes("顶楼阳台")),
    ).toBe(false);

    // Carryover memories are indexed for retrieval (user view) and 0-byte blocked from Actor firewall!
    if (tryInitSqliteVec(db, false)) {
      const vecRow = db
        .prepare("SELECT memory_id FROM memories_vec WHERE memory_id = ?")
        .get(carryPassword!.id) as { memory_id: string } | undefined;
      expect(vecRow?.memory_id).toBe(carryPassword!.id);
    }

    const userRecall = await retrieveAncestryMemories(memoryDeps, {
      sessionId: loop1.session.id,
      queryText: "地下室铁门逃生密码4826",
      forActorFirewall: false,
      limit: 5,
    });
    expect(userRecall.memories.map((m) => m.id)).toContain(carryPassword!.id);

    const actorPrompt = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: loop1.session,
        character,
        persona,
        ancestry: loop1.ancestry,
        mode: "turn",
      },
    );
    expect(actorPrompt.compiled.systemPrompt).not.toContain("4826");
    expect(actorPrompt.compiled.systemPrompt).not.toContain("楼梯第三级台阶");

    // Second loop-fork increments loopCount 1 -> 2 and preserves prior loop carryover memories
    const res2 = await app.request(
      `http://127.0.0.1:3001/api/sessions/${loop1.session.id}/loop-fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fromNodeId: loop1.ancestry[1]!.id,
          title: "自定义三周目",
        }),
      },
    );
    expect(res2.status).toBe(201);
    const loop2 = v.parse(SessionDetailDtoSchema, await res2.json());
    expect(loop2.session.loopCount).toBe(2);
    expect(loop2.session.title).toBe("自定义三周目");
    const loop2Mems = v.parse(
      SessionMemoriesResponseSchema,
      await (
        await app.request(
          `http://127.0.0.1:3001/api/sessions/${loop2.session.id}/memories`,
        )
      ).json(),
    );
    expect(loop2Mems.memories.some((m) => m.content.includes("4826"))).toBe(true);
  });

  it("rejects missing session, cross-session fromNodeId, and invalid payloads with structured ApiErrorEnvelope", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);
    const db = runtime.db;
    const app = runtime.app;

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "校验角色",
        description: "测试",
        firstMes: "你好。",
      }),
    );
    const s1 = createSession(db, { characterId: character.id, greetingIndex: 0 });
    const s2 = createSession(db, { characterId: character.id, greetingIndex: 0 });

    const missingSession = await app.request(
      "http://127.0.0.1:3001/api/sessions/sess_missing/loop-fork",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: s1.ancestry[0]!.id }),
      },
    );
    expect(missingSession.status).toBe(404);
    const missingEnv = v.parse(
      ApiErrorEnvelopeSchema,
      await missingSession.json(),
    );
    expect(missingEnv.error.code).toBe("SESSION_NOT_FOUND");

    const crossSession = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}/loop-fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: s2.ancestry[0]!.id }),
      },
    );
    expect(crossSession.status).toBe(404);
    const crossEnv = v.parse(ApiErrorEnvelopeSchema, await crossSession.json());
    expect(crossEnv.error.code).toBe("MESSAGE_NODE_NOT_FOUND");

    const badBody = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}/loop-fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: "" }),
      },
    );
    expect(badBody.status).toBe(400);
    const badEnv = v.parse(ApiErrorEnvelopeSchema, await badBody.json());
    expect(badEnv.error.code).toBe("VALIDATION_FAILED");
  });
});
