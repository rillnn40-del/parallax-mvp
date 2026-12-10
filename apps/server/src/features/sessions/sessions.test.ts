import { randomUUID } from "node:crypto";
import {
  ApiErrorEnvelopeSchema,
  DeleteMessageNodeResponseSchema,
  MessageNodeDtoSchema,
  SessionDetailDtoSchema,
  SessionExportJsonSchema,
  SessionExportJsonlMessageSchema,
  SessionExportJsonlMetaSchema,
  SessionSummaryDtoSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { AppError } from "../../lib/errors.ts";
import {
  createCharacter,
  createPersona,
  ensureDefaultPersona,
  getDefaultPersona,
} from "../characters/service.ts";
import {
  createMemory,
  ensureVecTable,
  getVecTableDim,
  tryInitSqliteVec,
} from "../memory/service.ts";
import { createSessionRoutes } from "./routes.ts";
import {
  appendAssistantNode,
  appendToAssistantNode,
  appendUserNode,
  getMessageNode,
  getSessionSummary,
  markNodeMemoryExtracted,
  resolveAncestry,
  resolveDescendantLeaf,
  saveSessionStaticLoreLock,
  updateNodeEpisodeSummary,
  updateNodeStateSnapshot,
  updateSession,
} from "./service.ts";

function createTestContext(
  onNodeStarred?: (sessionId: string, nodeId: string) => void,
): { readonly app: Hono; readonly db: SqliteDb } {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureDefaultPersona(db);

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

  const app = base.route(
    "/api/sessions",
    createSessionRoutes({ db, onNodeStarred }),
  );

  return { app, db };
}

function seedCharacter(
  db: SqliteDb,
  overrides: {
    readonly name?: string;
    readonly firstMes?: string;
    readonly alternateGreetings?: string[];
  } = {},
) {
  return createCharacter(
    { db },
    {
      name: overrides.name ?? "星野琉璃",
      description: "轨道观测台首席星象官。",
      personality: "冷静、敏锐",
      scenario: "近地轨道极光夜。",
      firstMes: overrides.firstMes ?? "欢迎登上第七观测台，今晚的星图格外清晰。",
      alternateGreetings: overrides.alternateGreetings ?? [
        "备用开场一：太阳风暴预警刚刚解除。",
        "备用开场二：档案室的旧钟停在了零点。",
      ],
      mesExample: "",
      creatorNotes: "",
      systemPrompt: "",
      postHistoryInstructions: "",
      tags: ["sci-fi"],
      creator: "Parallax",
      characterVersion: "1.0",
    },
  );
}

describe("Slice 3 — Branching Session Tree & Message Nodes", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("handles session CRUD, default persona resolution, character filtering, samplingParams merge, 412 conflict, and 0-byte 204 cascade delete", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const charA = seedCharacter(db, { name: "莉娅" });
    const charB = seedCharacter(db, {
      name: "无开场白角色",
      firstMes: "",
      alternateGreetings: [],
    });
    const defaultPersona = getDefaultPersona(db);
    expect(defaultPersona).not.toBeNull();

    const altPersona = createPersona(db, {
      name: "星际旅者",
      description: "记录宇宙历史的旅人。",
      isDefault: false,
    });

    // Missing character -> 404 CHARACTER_NOT_FOUND
    const missingCharRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: "char_nonexistent" }),
    });
    expect(missingCharRes.status).toBe(404);
    const missingCharErr = v.parse(
      ApiErrorEnvelopeSchema,
      await missingCharRes.json(),
    );
    expect(missingCharErr.error.code).toBe("CHARACTER_NOT_FOUND");

    // Unknown personaId -> 404 PERSONA_NOT_FOUND
    const missingPersonaRes = await app.request(
      "http://127.0.0.1:3001/api/sessions",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          characterId: charA.id,
          personaId: "pers_missing",
        }),
      },
    );
    expect(missingPersonaRes.status).toBe(404);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await missingPersonaRes.json()).error.code,
    ).toBe("PERSONA_NOT_FOUND");

    // Create session 1 with default persona & greeting 0 & samplingParams
    const create1Res = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterId: charA.id,
        title: "初见观测台",
        samplingParams: {
          temperature: 0.85,
          topP: 0.92,
          antiGodmodding: true,
          directorsNote: "保持慢节奏叙事",
        },
      }),
    });
    expect(create1Res.status).toBe(201);
    const s1 = v.parse(SessionDetailDtoSchema, await create1Res.json());
    expect(s1.session.characterId).toBe(charA.id);
    expect(s1.session.personaId).toBe(defaultPersona?.id ?? null);
    expect(s1.session.title).toBe("初见观测台");
    expect(s1.session.messageCount).toBe(1);
    expect(s1.session.activeLeafId).not.toBeNull();
    expect(s1.ancestry).toHaveLength(1);
    expect(s1.ancestry[0]?.role).toBe("assistant");
    expect(s1.ancestry[0]?.content).toBe(charA.firstMes);
    expect(s1.ancestry[0]?.greetingIndex).toBe(0);
    expect(s1.ancestry[0]?.siblingIndex).toBe(0);
    expect(s1.ancestry[0]?.siblingCount).toBe(1);
    expect(s1.ancestry[0]?.siblingIds).toEqual([s1.ancestry[0]?.id]);

    // Create session 2 with alternate greeting 1 and explicit persona
    const create2Res = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterId: charA.id,
        personaId: altPersona.id,
        greetingIndex: 1,
      }),
    });
    expect(create2Res.status).toBe(201);
    const s2 = v.parse(SessionDetailDtoSchema, await create2Res.json());
    expect(s2.session.personaId).toBe(altPersona.id);
    expect(s2.ancestry).toHaveLength(1);
    expect(s2.ancestry[0]?.content).toBe(charA.alternateGreetings[0]);
    expect(s2.ancestry[0]?.greetingIndex).toBe(1);

    // Create session 3 for character without greeting text -> activeLeafId null, ancestry []
    const create3Res = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: charB.id }),
    });
    expect(create3Res.status).toBe(201);
    const s3 = v.parse(SessionDetailDtoSchema, await create3Res.json());
    expect(s3.session.activeLeafId).toBeNull();
    expect(s3.session.messageCount).toBe(0);
    expect(s3.ancestry).toEqual([]);

    // PATCH session 1 merges samplingParams cleanly and increments version
    const patch1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "观测台·修订标题",
          personaId: null,
          samplingParams: {
            temperature: 0.65,
            maxTokens: 2048,
          },
          expectedVersion: 1,
        }),
      },
    );
    expect(patch1Res.status).toBe(200);
    const patched1 = v.parse(SessionSummaryDtoSchema, await patch1Res.json());
    expect(patched1.version).toBe(2);
    expect(patched1.title).toBe("观测台·修订标题");
    expect(patched1.personaId).toBeNull();
    expect(patched1.samplingParams).toEqual({
      temperature: 0.65,
      topP: 0.92,
      maxTokens: 2048,
      antiGodmodding: true,
      directorsNote: "保持慢节奏叙事",
    });

    // Stale expectedVersion -> 412 CONFLICT_STALE_VERSION
    const staleRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "冲突标题",
          expectedVersion: 1,
        }),
      },
    );
    expect(staleRes.status).toBe(412);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await staleRes.json()).error.code,
    ).toBe("CONFLICT_STALE_VERSION");

    // GET /api/sessions lists newest-updated first; s1 was patched last so it comes first
    const listAllRes = await app.request("http://127.0.0.1:3001/api/sessions");
    expect(listAllRes.status).toBe(200);
    const listAllBody = (await listAllRes.json()) as {
      sessions: Array<v.InferOutput<typeof SessionSummaryDtoSchema>>;
      serverNowMs: number;
    };
    expect(listAllBody.sessions).toHaveLength(3);
    expect(listAllBody.sessions[0]?.id).toBe(s1.session.id);
    expect(typeof listAllBody.serverNowMs).toBe("number");

    // Filter by characterId
    const listCharARes = await app.request(
      `http://127.0.0.1:3001/api/sessions?characterId=${charA.id}`,
    );
    expect(listCharARes.status).toBe(200);
    const listCharABody = (await listCharARes.json()) as {
      sessions: Array<v.InferOutput<typeof SessionSummaryDtoSchema>>;
    };
    expect(listCharABody.sessions).toHaveLength(2);
    expect(listCharABody.sessions.every((s) => s.characterId === charA.id)).toBe(
      true,
    );

    // Append a child turn under s1, then DELETE s1 -> 0-byte 204 & cascade deletes message_nodes
    const u1 = appendUserNode(
      db,
      s1.session.id,
      s1.session.activeLeafId,
      "今晚的观测计划是什么？",
    );
    expect(u1.parentId).toBe(s1.session.activeLeafId);

    const delRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}`,
      { method: "DELETE" },
    );
    expect(delRes.status).toBe(204);
    expect(await delRes.text()).toBe("");

    const remainingNodes = db
      .prepare("SELECT COUNT(*) AS count FROM message_nodes WHERE session_id = ?")
      .get(s1.session.id) as { count: number };
    expect(remainingNodes.count).toBe(0);

    const getAfterDelRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${s1.session.id}`,
    );
    expect(getAfterDelRes.status).toBe(404);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await getAfterDelRes.json()).error.code,
    ).toBe("SESSION_NOT_FOUND");
  });

  it("switches root greetings lazily, validates bounds, and restores each greeting branch's descendant leaf", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const char = seedCharacter(db);
    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id }),
    });
    const initial = v.parse(SessionDetailDtoSchema, await createRes.json());
    const root0 = initial.ancestry[0]!;

    // Add conversation under greeting 0
    const u0 = appendUserNode(db, initial.session.id, root0.id, "问候0的用户消息");
    const a0 = appendAssistantNode(
      db,
      initial.session.id,
      u0.id,
      "问候0的助手回复",
    );

    // Out-of-bounds greetingIndex -> 400 VALIDATION_FAILED
    const badSwitchRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${initial.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 5 }),
      },
    );
    expect(badSwitchRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await badSwitchRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Switch to greeting 1 -> inserts a new root sibling
    const sw1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${initial.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 1 }),
      },
    );
    expect(sw1Res.status).toBe(200);
    const afterSw1 = v.parse(SessionDetailDtoSchema, await sw1Res.json());
    expect(afterSw1.ancestry).toHaveLength(1);
    const root1 = afterSw1.ancestry[0]!;
    expect(root1.parentId).toBeNull();
    expect(root1.greetingIndex).toBe(1);
    expect(root1.content).toBe(char.alternateGreetings[0]);
    expect(root1.siblingIndex).toBe(1);
    expect(root1.siblingCount).toBe(2);
    expect(root1.siblingIds).toEqual([root0.id, root1.id]);
    expect(afterSw1.session.activeLeafId).toBe(root1.id);

    // Build a conversation under greeting 1
    const u1 = appendUserNode(db, initial.session.id, root1.id, "问候1的用户消息");
    const a1 = appendAssistantNode(
      db,
      initial.session.id,
      u1.id,
      "问候1的助手回复",
    );

    // Switch back to greeting 0 -> reuses existing root0 and restores a0 leaf!
    const back0Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${initial.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 0 }),
      },
    );
    expect(back0Res.status).toBe(200);
    const back0 = v.parse(SessionDetailDtoSchema, await back0Res.json());
    expect(back0.session.activeLeafId).toBe(a0.id);
    expect(back0.ancestry.map((n) => n.id)).toEqual([root0.id, u0.id, a0.id]);
    expect(back0.ancestry[0]?.siblingIndex).toBe(0);
    expect(back0.ancestry[0]?.siblingCount).toBe(2);

    // Switch back to greeting 1 -> reuses existing root1 (does NOT duplicate!) and restores a1 leaf
    const back1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${initial.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 1 }),
      },
    );
    expect(back1Res.status).toBe(200);
    const back1 = v.parse(SessionDetailDtoSchema, await back1Res.json());
    expect(back1.session.activeLeafId).toBe(a1.id);
    expect(back1.ancestry.map((n) => n.id)).toEqual([root1.id, u1.id, a1.id]);
    expect(back1.ancestry[0]?.siblingCount).toBe(2);
    expect(back1.session.messageCount).toBe(6);
  });

  it("isolates multi-branch ancestry, populates sibling metadata, resolves most-recently-updated descendant leaf, enforces cross-session isolation, and guards against cycles", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const char = seedCharacter(db);
    const createA = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id }),
    });
    const sessionA = v.parse(SessionDetailDtoSchema, await createA.json());
    const rootA = sessionA.ancestry[0]!;

    const createB = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id }),
    });
    const sessionB = v.parse(SessionDetailDtoSchema, await createB.json());
    const rootB = sessionB.ancestry[0]!;

    // Build branching tree in Session A:
    // rootA -> u1 -> a1 -> u2a -> a2a
    //             -> a2 -> u2b -> a2b
    //             -> a3
    const u1 = appendUserNode(db, sessionA.session.id, rootA.id, "进入地下室。");
    const a1 = appendAssistantNode(db, sessionA.session.id, u1.id, "分支1：发现银钥匙。");
    const u2a = appendUserNode(db, sessionA.session.id, a1.id, "拿起银钥匙。");
    const a2a = appendAssistantNode(db, sessionA.session.id, u2a.id, "银钥匙发出微光。");

    const a2 = appendAssistantNode(db, sessionA.session.id, u1.id, "分支2：遇见黑猫。");
    const u2b = appendUserNode(db, sessionA.session.id, a2.id, "轻抚黑猫。");
    const a2b = appendAssistantNode(db, sessionA.session.id, u2b.id, "黑猫跃上书架。");

    const a3 = appendAssistantNode(db, sessionA.session.id, u1.id, "分支3：灯火熄灭。");

    // Current active leaf is a3; ancestry must only contain [rootA, u1, a3]
    const activeAncestry = resolveAncestry(db, sessionA.session.id);
    expect(activeAncestry.map((n) => n.id)).toEqual([rootA.id, u1.id, a3.id]);
    expect(activeAncestry[2]?.siblingIndex).toBe(2);
    expect(activeAncestry[2]?.siblingCount).toBe(3);
    expect(activeAncestry[2]?.siblingIds).toEqual([a1.id, a2.id, a3.id]);

    // Select branch a1 -> resolves descendant leaf to a2a
    const sel1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionA.session.id}/select-branch`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nodeId: a1.id }),
      },
    );
    expect(sel1Res.status).toBe(200);
    const sel1 = v.parse(SessionDetailDtoSchema, await sel1Res.json());
    expect(sel1.session.activeLeafId).toBe(a2a.id);
    expect(sel1.ancestry.map((n) => n.id)).toEqual([
      rootA.id,
      u1.id,
      a1.id,
      u2a.id,
      a2a.id,
    ]);
    expect(sel1.ancestry[2]?.siblingIndex).toBe(0);
    expect(sel1.ancestry[2]?.siblingCount).toBe(3);
    expect(sel1.ancestry[2]?.siblingIds).toEqual([a1.id, a2.id, a3.id]);

    // Select branch a2 -> resolves descendant leaf to a2b
    const sel2Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionA.session.id}/select-branch`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nodeId: a2.id }),
      },
    );
    expect(sel2Res.status).toBe(200);
    const sel2 = v.parse(SessionDetailDtoSchema, await sel2Res.json());
    expect(sel2.session.activeLeafId).toBe(a2b.id);
    expect(sel2.ancestry.map((n) => n.id)).toEqual([
      rootA.id,
      u1.id,
      a2.id,
      u2b.id,
      a2b.id,
    ]);
    expect(sel2.ancestry[2]?.siblingIndex).toBe(1);

    // resolveDescendantLeaf from u1 picks most recently updated child
    db.prepare("UPDATE message_nodes SET updated_at_ms = ? WHERE id = ?").run(
      Date.now() + 50_000,
      a1.id,
    );
    expect(resolveDescendantLeaf(db, sessionA.session.id, u1.id)).toBe(a2a.id);

    // Cross-session isolation: selecting Session B's node on Session A -> 404 MESSAGE_NODE_NOT_FOUND
    const crossSessionRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionA.session.id}/select-branch`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nodeId: rootB.id }),
      },
    );
    expect(crossSessionRes.status).toBe(404);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await crossSessionRes.json()).error.code,
    ).toBe("MESSAGE_NODE_NOT_FOUND");

    // Cycle guard test: corrupt parent_id into a 2-node cycle on Session B and verify termination
    const cycleChild = appendUserNode(
      db,
      sessionB.session.id,
      rootB.id,
      "循环测试节点",
    );
    db.prepare("UPDATE message_nodes SET parent_id = ? WHERE id = ?").run(
      cycleChild.id,
      rootB.id,
    );

    const cyclicAncestry = resolveAncestry(db, sessionB.session.id, cycleChild.id);
    expect(cyclicAncestry).toHaveLength(2);
    const cyclicLeaf = resolveDescendantLeaf(db, sessionB.session.id, rootB.id);
    expect([rootB.id, cycleChild.id]).toContain(cyclicLeaf);
  });

  it("supports inline message editing with 412 version check and starring with post-commit onNodeStarred callback", async () => {
    const starredEvents: Array<{
      readonly sessionId: string;
      readonly nodeId: string;
      readonly persistedStarred: number;
    }> = [];

    let dbRef: SqliteDb | null = null;
    const { app, db } = createTestContext((sessionId, nodeId) => {
      const row = dbRef
        ?.prepare("SELECT starred FROM message_nodes WHERE id = ?")
        .get(nodeId) as { starred: number } | undefined;
      starredEvents.push({
        sessionId,
        nodeId,
        persistedStarred: row?.starred ?? -1,
      });
    });
    dbRef = db;
    openDbs.push(db);

    const char = seedCharacter(db);
    const created = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request("http://127.0.0.1:3001/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char.id }),
        })
      ).json(),
    );
    const root = created.ancestry[0]!;
    const u1 = appendUserNode(db, created.session.id, root.id, "原始消息");

    // Edit with valid expectedVersion
    const editRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/messages/${u1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "编辑后的消息内容",
          expectedVersion: 1,
        }),
      },
    );
    expect(editRes.status).toBe(200);
    const edited = v.parse(MessageNodeDtoSchema, await editRes.json());
    expect(edited.content).toBe("编辑后的消息内容");
    expect(edited.version).toBe(2);

    // Edit with stale version -> 412 CONFLICT_STALE_VERSION
    const staleEditRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/messages/${u1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "过期的编辑",
          expectedVersion: 1,
        }),
      },
    );
    expect(staleEditRes.status).toBe(412);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await staleEditRes.json()).error.code,
    ).toBe("CONFLICT_STALE_VERSION");

    // Star node -> sets starred=true and invokes onNodeStarred AFTER commit
    const starRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/messages/${root.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(starRes.status).toBe(200);
    const starredNode = v.parse(MessageNodeDtoSchema, await starRes.json());
    expect(starredNode.starred).toBe(true);
    expect(starredEvents).toEqual([
      {
        sessionId: created.session.id,
        nodeId: root.id,
        persistedStarred: 1,
      },
    ]);

    // Unstar node -> sets starred=false and does NOT invoke onNodeStarred
    const unstarRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/messages/${root.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: false }),
      },
    );
    expect(unstarRes.status).toBe(200);
    const unstarredNode = v.parse(MessageNodeDtoSchema, await unstarRes.json());
    expect(unstarredNode.starred).toBe(false);
    expect(starredEvents).toHaveLength(1);
  });

  it("forks a session from a mid-tree node, cloning ONLY ancestry with remapped IDs and preserved node payloads", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const char = seedCharacter(db);
    const source = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request("http://127.0.0.1:3001/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            characterId: char.id,
            title: "主时间线",
            samplingParams: { temperature: 0.77, antiGodmodding: false },
          }),
        })
      ).json(),
    );
    const root = source.ancestry[0]!;
    const u1 = appendUserNode(db, source.session.id, root.id, "打开星门。");
    const a1 = appendAssistantNode(
      db,
      source.session.id,
      u1.id,
      "星门缓缓开启，露出蓝色光幕。",
      {
        thinking: "先描写光影变化再推动剧情。",
        modelId: "deepseek-chat",
        providerId: "prov_1",
        promptTokens: 320,
        completionTokens: 48,
        finishReason: "stop",
      },
    );
    // Abandoned sibling of a1
    appendAssistantNode(
      db,
      source.session.id,
      u1.id,
      "（被放弃的分支）星门警报骤响。",
    );
    // Child below a1 (must NOT be included when forking from a1)
    appendUserNode(db, source.session.id, a1.id, "（分叉点之后的消息）跨入光幕。");

    // Enrich a1 with starred, state_snapshot_json, episode_summary
    await app.request(
      `http://127.0.0.1:3001/api/sessions/${source.session.id}/messages/${a1.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    updateNodeEpisodeSummary(db, a1.id, "主角在观测台成功启动了蓝色星门。");
    updateNodeStateSnapshot(
      db,
      a1.id,
      JSON.stringify({ hp: 92, inventory: ["星门密钥"] }),
    );

    // Fork from a1 with default title
    const forkRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${source.session.id}/fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: a1.id }),
      },
    );
    expect(forkRes.status).toBe(201);
    const forked = v.parse(SessionDetailDtoSchema, await forkRes.json());
    expect(forked.session.id).not.toBe(source.session.id);
    expect(forked.session.title).toBe("主时间线 (分支)");
    expect(forked.session.characterId).toBe(source.session.characterId);
    expect(forked.session.personaId).toBe(source.session.personaId);
    expect(forked.session.samplingParams).toEqual({
      temperature: 0.77,
      antiGodmodding: false,
    });
    // ONLY root, u1, a1 cloned -> messageCount === 3 (no abandoned sibling, no descendant)
    expect(forked.session.messageCount).toBe(3);
    expect(forked.ancestry).toHaveLength(3);

    const [clonedRoot, clonedU1, clonedA1] = forked.ancestry;
    expect(clonedRoot!.id).not.toBe(root.id);
    expect(clonedU1!.id).not.toBe(u1.id);
    expect(clonedA1!.id).not.toBe(a1.id);

    expect(clonedRoot!.parentId).toBeNull();
    expect(clonedRoot!.greetingIndex).toBe(0);
    expect(clonedU1!.parentId).toBe(clonedRoot!.id);
    expect(clonedA1!.parentId).toBe(clonedU1!.id);
    expect(forked.session.activeLeafId).toBe(clonedA1!.id);

    // Every cloned node has siblingCount === 1 (abandoned siblings stripped)
    expect(forked.ancestry.every((n) => n.siblingCount === 1)).toBe(true);
    expect(clonedA1!.role).toBe("assistant");
    expect(clonedA1!.content).toBe("星门缓缓开启，露出蓝色光幕。");
    expect(clonedA1!.starred).toBe(true);
    expect(clonedA1!.metadata).toEqual({
      thinking: "先描写光影变化再推动剧情。",
      modelId: "deepseek-chat",
      providerId: "prov_1",
      promptTokens: 320,
      completionTokens: 48,
      finishReason: "stop",
    });
    expect(clonedA1!.episodeSummary).toBe("主角在观测台成功启动了蓝色星门。");

    const clonedSnapshotRow = db
      .prepare("SELECT state_snapshot_json FROM message_nodes WHERE id = ?")
      .get(clonedA1!.id) as { state_snapshot_json: string | null } | undefined;
    expect(clonedSnapshotRow?.state_snapshot_json).toBe(
      JSON.stringify({ hp: 92, inventory: ["星门密钥"] }),
    );

    // Source session remains untouched with all 5 nodes
    const sourceAfter = getSessionSummary(db, source.session.id);
    expect(sourceAfter?.messageCount).toBe(5);

    // Fork with custom title
    const customForkRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${source.session.id}/fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fromNodeId: u1.id, title: "平行分支·星门前" }),
      },
    );
    expect(customForkRes.status).toBe(201);
    const customFork = v.parse(SessionDetailDtoSchema, await customForkRes.json());
    expect(customFork.session.title).toBe("平行分支·星门前");
    expect(customFork.session.messageCount).toBe(2);
  });

  it("exposes single-writer mutators for runtime continuation, episode summaries, atomic idempotent memory extraction, and state snapshots", () => {
    const { db } = createTestContext();
    openDbs.push(db);

    const char = seedCharacter(db);
    const sessId = appendSetupSession(db, char.id);
    const u1 = appendUserNode(db, sessId, null, "请继续讲述星港的故事。");
    const a1 = appendAssistantNode(
      db,
      sessId,
      u1.id,
      "星港外环的灯塔在雾中亮起，",
      {
        thinking: "第一段构思",
        modelId: "deepseek-chat",
        providerId: "prov_deepseek",
        promptTokens: 100,
        completionTokens: 20,
      },
    );

    // appendToAssistantNode appends deltaText and merges metadataPatch cleanly
    const continued = appendToAssistantNode(
      db,
      sessId,
      a1.id,
      "远航舰缓缓驶入泊位。",
      {
        completionTokens: 45,
        finishReason: "stop",
      },
    );
    expect(continued.content).toBe(
      "星港外环的灯塔在雾中亮起，远航舰缓缓驶入泊位。",
    );
    expect(continued.metadata).toEqual({
      thinking: "第一段构思",
      modelId: "deepseek-chat",
      providerId: "prov_deepseek",
      promptTokens: 100,
      completionTokens: 45,
      finishReason: "stop",
    });
    expect(continued.version).toBe(2);

    // Cannot appendToAssistantNode on a user node
    expect(() =>
      appendToAssistantNode(db, sessId, u1.id, "非法追加"),
    ).toThrow(AppError);

    // updateNodeEpisodeSummary
    updateNodeEpisodeSummary(db, a1.id, "远航舰抵达雾中的星港外环泊位。");
    expect(getMessageNode(db, sessId, a1.id)?.episodeSummary).toBe(
      "远航舰抵达雾中的星港外环泊位。",
    );

    // markNodeMemoryExtracted is atomic & idempotent
    const claimedAt = 1_735_000_000_000;
    expect(markNodeMemoryExtracted(db, a1.id, claimedAt)).toBe(true);
    expect(markNodeMemoryExtracted(db, a1.id, claimedAt + 5000)).toBe(false);
    expect(getMessageNode(db, sessId, a1.id)?.memoryExtractedAt).toBe(claimedAt);
    expect(markNodeMemoryExtracted(db, "msg_missing", claimedAt)).toBe(false);

    // updateNodeStateSnapshot
    const snapshot = JSON.stringify({ stamina: 80, location: "星港外环" });
    updateNodeStateSnapshot(db, a1.id, snapshot);
    const snapRow = db
      .prepare("SELECT state_snapshot_json FROM message_nodes WHERE id = ?")
      .get(a1.id) as { state_snapshot_json: string | null } | undefined;
    expect(snapRow?.state_snapshot_json).toBe(snapshot);

    expect(() =>
      updateNodeEpisodeSummary(db, "msg_missing", "summary"),
    ).toThrow(AppError);
    expect(() =>
      updateNodeStateSnapshot(db, "msg_missing", "{}"),
    ).toThrow(AppError);
  });

  it("rejects unknown PATCH keys and empty/expectedVersion-only PATCH without incrementing version (R3-W5)", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const char = seedCharacter(db);
    const created = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request("http://127.0.0.1:3001/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char.id, title: "原始标题" }),
        })
      ).json(),
    );
    const sessionId = created.session.id;
    expect(created.session.version).toBe(1);

    // Unknown top-level key {"titl": "New"} -> 400 VALIDATION_FAILED
    const typoRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ titl: "New" }),
      },
    );
    expect(typoRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await typoRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Empty {} PATCH -> 400 VALIDATION_FAILED
    const emptyRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      },
    );
    expect(emptyRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await emptyRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Only expectedVersion -> 400 VALIDATION_FAILED
    const versionOnlyRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expectedVersion: 1 }),
      },
    );
    expect(versionOnlyRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await versionOnlyRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Unknown nested samplingParams key -> 400 VALIDATION_FAILED
    const nestedTypoRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ samplingParams: { temprature: 0.9 } }),
      },
    );
    expect(nestedTypoRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await nestedTypoRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // Session version must remain 1 (no spurious bump)
    const unchanged = getSessionSummary(db, sessionId);
    expect(unchanged?.version).toBe(1);
    expect(unchanged?.title).toBe("原始标题");
  });

  it("Slice 4A: PATCH samplingParams with explicit null deletes saved numeric and reasoningEffort keys", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);
    const char = seedCharacter(db);

    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterId: char.id,
        samplingParams: {
          temperature: 0.8,
          topP: 0.9,
          maxTokens: 1024,
          presencePenalty: 0.2,
          frequencyPenalty: 0.1,
          contextBudgetTokens: 8192,
          reasoningEffort: "high",
          antiGodmodding: true,
          directorsNote: "雨夜氛围",
        },
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(SessionDetailDtoSchema, await createRes.json());
    expect(created.session.samplingParams.maxTokens).toBe(1024);
    expect(created.session.samplingParams.reasoningEffort).toBe("high");

    const patchRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          samplingParams: {
            maxTokens: null,
            topP: null,
            presencePenalty: null,
            reasoningEffort: null,
          },
          expectedVersion: 1,
        }),
      },
    );
    expect(patchRes.status).toBe(200);
    const patched = v.parse(SessionSummaryDtoSchema, await patchRes.json());
    expect("maxTokens" in patched.samplingParams).toBe(false);
    expect("topP" in patched.samplingParams).toBe(false);
    expect("presencePenalty" in patched.samplingParams).toBe(false);
    expect("reasoningEffort" in patched.samplingParams).toBe(false);
    expect(patched.samplingParams).toEqual({
      temperature: 0.8,
      frequencyPenalty: 0.1,
      contextBudgetTokens: 8192,
      antiGodmodding: true,
      directorsNote: "雨夜氛围",
    });

    const reloaded = getSessionSummary(db, created.session.id)!;
    expect("maxTokens" in reloaded.samplingParams).toBe(false);
    expect("reasoningEffort" in reloaded.samplingParams).toBe(false);
    expect(reloaded.samplingParams.temperature).toBe(0.8);
  });

  it("Slice 4C: DELETE /api/sessions/:id/messages/:nodeId cascades subtree, purges non-global memories/FTS/vec, preserves global & manual memories, clears episode_summary, and rolls back active_leaf_id", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);
    try {
      const char = seedCharacter(runtime.db, {
        firstMes: "雨夜钟楼传来一声低鸣。",
      });
      const createRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/sessions",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char.id }),
        },
      );
      expect(createRes.status).toBe(201);
      const created = v.parse(SessionDetailDtoSchema, await createRes.json());
      const sessionId = created.session.id;
      const rootId = created.ancestry[0]!.id;

      // Branch A: root -> u1 -> a1 -> u2 -> a2 (with episode_summary)
      const u1 = appendUserNode(runtime.db, sessionId, rootId, "推开钟楼铁门");
      const a1 = appendAssistantNode(
        runtime.db,
        sessionId,
        u1.id,
        "铁门后是一架螺旋木梯。",
      );
      const u2 = appendUserNode(runtime.db, sessionId, a1.id, "拾级而上");
      const a2 = appendAssistantNode(
        runtime.db,
        sessionId,
        u2.id,
        "顶层放着一枚青铜星盘。",
      );
      updateNodeEpisodeSummary(runtime.db, a2.id, "登上钟楼发现青铜星盘。");

      // Sibling branch under root: root -> u1_alt -> a1_alt
      const u1Alt = appendUserNode(runtime.db, sessionId, rootId, "绕道侧门");
      const a1Alt = appendAssistantNode(
        runtime.db,
        sessionId,
        u1Alt.id,
        "侧门挂着旧铜锁。",
      );
      updateNodeEpisodeSummary(runtime.db, a1Alt.id, "绕道侧门发现旧铜锁。");

      // Switch active branch back to a2
      await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/select-branch`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ nodeId: a2.id }),
        },
      );

      const memDeps = { db: runtime.db };
      const vecSupported = tryInitSqliteVec(runtime.db, false);
      if (vecSupported) {
        ensureVecTable(runtime.db, 32, false);
      }

      const memOnA1 = await createMemory(memDeps, sessionId, {
        content: "螺旋木梯通往钟楼顶层",
        category: "world_state",
        salience: 0.8,
        sourceNodeId: a1.id,
        isGlobal: false,
      });
      const memOnA2 = await createMemory(memDeps, sessionId, {
        content: "青铜星盘刻着子夜坐标",
        category: "fact",
        salience: 0.9,
        sourceNodeId: a2.id,
        isGlobal: false,
      });
      const memOnSibling = await createMemory(memDeps, sessionId, {
        content: "侧门挂着一把生锈旧铜锁",
        category: "fact",
        salience: 0.7,
        sourceNodeId: a1Alt.id,
        isGlobal: false,
      });
      const manualSessionMem = await createMemory(memDeps, sessionId, {
        content: "手动记录：今晚雾气极重",
        category: "world_state",
        salience: 0.6,
        sourceNodeId: null,
        isGlobal: false,
      });
      const globalMem = await createMemory(memDeps, sessionId, {
        content: "全局设定：星野琉璃随身携带怀表",
        category: "fact",
        salience: 0.95,
        isGlobal: true,
      });
      // Edge case: global row with a lingering source_node_id pointing inside deleted subtree must STILL survive
      runtime.db
        .prepare("UPDATE memories SET source_node_id = ? WHERE id = ?")
        .run(a1.id, globalMem.id);

      // Connect a deleted memory to a surviving memory via memory_edges
      runtime.db
        .prepare(
          `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_ms)
           VALUES (?, ?, ?, ?, 'related_to', 0.7, ?)`,
        )
        .run("edge_del_1", sessionId, memOnA2.id, globalMem.id, Date.now());

      // 1) Delete u1 (active branch subtree [u1, a1, u2, a2]) -> active_leaf_id rolls back to surviving sibling's leaf (a1Alt)
      const delU1Res = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${u1.id}`,
        { method: "DELETE" },
      );
      expect(delU1Res.status).toBe(200);
      const afterDelU1 = v.parse(
        DeleteMessageNodeResponseSchema,
        await delU1Res.json(),
      );
      expect(new Set(afterDelU1.deletedNodeIds)).toEqual(
        new Set([u1.id, a1.id, u2.id, a2.id]),
      );
      expect(afterDelU1.session.activeLeafId).toBe(a1Alt.id);
      expect(afterDelU1.ancestry.map((n) => n.id)).toEqual([
        rootId,
        u1Alt.id,
        a1Alt.id,
      ]);

      // Non-global subtree memories removed from memories, memories_fts, memories_vec, and memory_edges
      for (const purgedId of [memOnA1.id, memOnA2.id]) {
        expect(
          runtime.db
            .prepare("SELECT id FROM memories WHERE id = ?")
            .get(purgedId),
        ).toBeUndefined();
        expect(
          runtime.db
            .prepare("SELECT memory_id FROM memories_fts WHERE memory_id = ?")
            .get(purgedId),
        ).toBeUndefined();
        if (getVecTableDim(runtime.db) !== null) {
          expect(
            runtime.db
              .prepare("SELECT memory_id FROM memories_vec WHERE memory_id = ?")
              .get(purgedId),
          ).toBeUndefined();
        }
      }
      expect(
        runtime.db
          .prepare("SELECT id FROM memory_edges WHERE id = 'edge_del_1'")
          .get(),
      ).toBeUndefined();

      // Sibling, manual session-scoped, and global memories MUST remain intact (and sibling summary intact)
      for (const keepId of [memOnSibling.id, manualSessionMem.id, globalMem.id]) {
        expect(
          runtime.db
            .prepare("SELECT id FROM memories WHERE id = ?")
            .get(keepId),
        ).toBeDefined();
      }
      const survivingGlobal = runtime.db
        .prepare("SELECT is_global, source_node_id FROM memories WHERE id = ?")
        .get(globalMem.id) as { is_global: number; source_node_id: string | null };
      expect(survivingGlobal).toEqual({ is_global: 1, source_node_id: null });
      expect(getMessageNode(runtime.db, sessionId, a1Alt.id)?.episodeSummary).toBe(
        "绕道侧门发现旧铜锁。",
      );

      // 2) Delete inactive sibling without changing active_leaf_id
      const a1AltSibling = appendAssistantNode(
        runtime.db,
        sessionId,
        u1Alt.id,
        "侧门虚掩着。",
      );
      expect(getSessionSummary(runtime.db, sessionId)?.activeLeafId).toBe(
        a1AltSibling.id,
      );
      const delInactiveRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${a1Alt.id}`,
        { method: "DELETE" },
      );
      expect(delInactiveRes.status).toBe(200);
      const afterInactive = v.parse(
        DeleteMessageNodeResponseSchema,
        await delInactiveRes.json(),
      );
      expect(afterInactive.session.activeLeafId).toBe(a1AltSibling.id);

      // 3) Delete u1Alt (no surviving sibling under root) -> rolls back to parent_id (rootId)
      const delU1AltRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${u1Alt.id}`,
        { method: "DELETE" },
      );
      expect(delU1AltRes.status).toBe(200);
      const afterU1Alt = v.parse(
        DeleteMessageNodeResponseSchema,
        await delU1AltRes.json(),
      );
      expect(afterU1Alt.session.activeLeafId).toBe(rootId);
      expect(afterU1Alt.ancestry.map((n) => n.id)).toEqual([rootId]);

      // 4) Delete root node (no surviving root sibling) -> rolls back to null
      const delRootRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${rootId}`,
        { method: "DELETE" },
      );
      expect(delRootRes.status).toBe(200);
      const afterRoot = v.parse(
        DeleteMessageNodeResponseSchema,
        await delRootRes.json(),
      );
      expect(afterRoot.session.activeLeafId).toBeNull();
      expect(afterRoot.ancestry).toEqual([]);
      expect(afterRoot.session.messageCount).toBe(0);

      // 5) Missing node -> 404 MESSAGE_NODE_NOT_FOUND
      const missingRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/msg_missing`,
        { method: "DELETE" },
      );
      expect(missingRes.status).toBe(404);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await missingRes.json()).error.code,
      ).toBe("MESSAGE_NODE_NOT_FOUND");
    } finally {
      await runtime.shutdown();
    }
  });

  it("Slice 4C: switchGreeting skips inserting empty assistant root for blank first_mes and reuses non-empty user root when present", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);
    const char = seedCharacter(db, {
      firstMes: "   ",
      alternateGreetings: ["第二条正式开场白。"],
    });

    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id, greetingIndex: 0 }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(SessionDetailDtoSchema, await createRes.json());
    expect(created.session.activeLeafId).toBeNull();
    expect(created.session.messageCount).toBe(0);

    // Switching to empty greeting 0 must NOT insert an empty assistant root node
    const sw0Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 0 }),
      },
    );
    expect(sw0Res.status).toBe(200);
    const afterSw0 = v.parse(SessionDetailDtoSchema, await sw0Res.json());
    expect(afterSw0.session.activeLeafId).toBeNull();
    expect(afterSw0.ancestry).toEqual([]);
    expect(afterSw0.session.messageCount).toBe(0);

    // Switch to non-empty greeting 1 -> inserts assistant root with greetingIndex=1
    const sw1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 1 }),
      },
    );
    expect(sw1Res.status).toBe(200);
    const afterSw1 = v.parse(SessionDetailDtoSchema, await sw1Res.json());
    expect(afterSw1.ancestry).toHaveLength(1);
    expect(afterSw1.ancestry[0]?.greetingIndex).toBe(1);

    // Switch back to empty greeting 0 when no user root exists -> activeLeafId = null, still 1 node total
    const backEmptyRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 0 }),
      },
    );
    expect(backEmptyRes.status).toBe(200);
    const afterBackEmpty = v.parse(
      SessionDetailDtoSchema,
      await backEmptyRes.json(),
    );
    expect(afterBackEmpty.session.activeLeafId).toBeNull();
    expect(afterBackEmpty.ancestry).toEqual([]);
    expect(afterBackEmpty.session.messageCount).toBe(1);

    // Add a non-empty user root conversation, switch to greeting 1, then switch back to 0 -> resumes user root leaf
    const userRoot = appendUserNode(
      db,
      created.session.id,
      null,
      "直接由玩家开启第一句。",
    );
    const userReply = appendAssistantNode(
      db,
      created.session.id,
      userRoot.id,
      "我抬头看向来者。",
    );
    await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 1 }),
      },
    );
    const backToUserRootRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 0 }),
      },
    );
    expect(backToUserRootRes.status).toBe(200);
    const resumed = v.parse(
      SessionDetailDtoSchema,
      await backToUserRootRes.json(),
    );
    expect(resumed.session.activeLeafId).toBe(userReply.id);
    expect(resumed.session.messageCount).toBe(3);
  });

  it("Slice 4C: starMessageNode triggers extraction only for assistant nodes with non-empty stripped content", async () => {
    const starredTriggers: Array<{ sessionId: string; nodeId: string }> = [];
    const { app, db } = createTestContext((sessionId, nodeId) => {
      starredTriggers.push({ sessionId, nodeId });
    });
    openDbs.push(db);
    const char = seedCharacter(db, { firstMes: "开场白内容。" });
    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id }),
    });
    const created = v.parse(SessionDetailDtoSchema, await createRes.json());
    const sessionId = created.session.id;
    const rootId = created.ancestry[0]!.id;

    const userNode = appendUserNode(db, sessionId, rootId, "玩家台词");
    const emptyAssistant = appendAssistantNode(db, sessionId, userNode.id, "   ");
    const thinkOnlyAssistant = appendAssistantNode(
      db,
      sessionId,
      userNode.id,
      "<think>只有思考没有正文</think>",
    );
    const validAssistant = appendAssistantNode(
      db,
      sessionId,
      userNode.id,
      "<think>内部推理</think>正式剧情正文。",
    );

    for (const skipNode of [userNode, emptyAssistant, thinkOnlyAssistant]) {
      const res = await app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${skipNode.id}/star`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ starred: true }),
        },
      );
      expect(res.status).toBe(200);
      expect(v.parse(MessageNodeDtoSchema, await res.json()).starred).toBe(true);
    }
    expect(starredTriggers).toEqual([]);

    const okStarRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${validAssistant.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: true }),
      },
    );
    expect(okStarRes.status).toBe(200);
    expect(starredTriggers).toEqual([{ sessionId, nodeId: validAssistant.id }]);

    // Unstarring does not trigger extraction
    await app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${validAssistant.id}/star`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ starred: false }),
      },
    );
    expect(starredTriggers).toHaveLength(1);
  });

  it("exports full message tree as JSON and active branch only as JSONL via GET /api/sessions/:id/export (Slice 4D)", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const char = createCharacter(
      { db },
      {
        name: "星野琉璃",
        description: "观测台首席星象官",
        personality: "",
        scenario: "",
        firstMes: "欢迎登站，{{user}}。",
        alternateGreetings: [],
        mesExample: "",
        creatorNotes: "",
        systemPrompt: "",
        postHistoryInstructions: "",
        tags: [],
        creator: "Parallax",
        characterVersion: "1.0",
      },
    );
    const persona = createPersona(db, {
      name: "林澈",
      description: "工程师",
      isDefault: true,
    });

    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterId: char.id,
        personaId: persona.id,
        title: "观测台备份测试",
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(SessionDetailDtoSchema, await createRes.json());
    const rootId = created.ancestry[0]!.id;
    const u1 = appendUserNode(db, created.session.id, rootId, "今晚极光如何？");
    const a1Abandoned = appendAssistantNode(
      db,
      created.session.id,
      u1.id,
      "被放弃的分支回复。",
      { thinking: "旧思考" },
    );
    const a2Active = appendAssistantNode(
      db,
      created.session.id,
      u1.id,
      "当前激活分支回复。\n第二行内容。",
      { thinking: "新思考", finishReason: "stop" },
    );

    // 1. Default / format=json exports ALL 4 nodes in tree (including abandoned swipe)
    const jsonRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/export?format=json`,
    );
    expect(jsonRes.status).toBe(200);
    expect(jsonRes.headers.get("content-type")).toContain("application/json");
    expect(jsonRes.headers.get("content-disposition")).toContain("attachment");
    expect(jsonRes.headers.get("x-content-type-options")).toBe("nosniff");
    const treeExport = v.parse(SessionExportJsonSchema, await jsonRes.json());
    expect(treeExport.session.id).toBe(created.session.id);
    expect(treeExport.character).toEqual({ id: char.id, name: "星野琉璃" });
    expect(treeExport.persona).toEqual({ id: persona.id, name: "林澈" });
    expect(treeExport.activeAncestryIds).toEqual([rootId, u1.id, a2Active.id]);
    expect(treeExport.nodes.map((n) => n.id)).toEqual(
      expect.arrayContaining([rootId, u1.id, a1Abandoned.id, a2Active.id]),
    );
    expect(treeExport.nodes).toHaveLength(4);

    // 2. format=jsonl exports meta header + strictly active ancestry (excludes abandoned sibling)
    const jsonlRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/export?format=jsonl`,
    );
    expect(jsonlRes.status).toBe(200);
    expect(jsonlRes.headers.get("content-type")).toContain("ndjson");
    expect(jsonlRes.headers.get("content-disposition")).toContain(".jsonl");
    expect(jsonlRes.headers.get("x-content-type-options")).toBe("nosniff");
    const rawText = await jsonlRes.text();
    const lines = rawText.trim().split("\n");
    expect(lines).toHaveLength(4); // 1 meta + 3 active messages

    const meta = v.parse(SessionExportJsonlMetaSchema, JSON.parse(lines[0]!));
    expect(meta.sessionId).toBe(created.session.id);
    expect(meta.character_name).toBe("星野琉璃");
    expect(meta.user_name).toBe("林澈");
    expect(meta.messageCount).toBe(3);

    const exportedMsgs = lines
      .slice(1)
      .map((line) => v.parse(SessionExportJsonlMessageSchema, JSON.parse(line)));
    expect(exportedMsgs.map((m) => m.id)).toEqual([rootId, u1.id, a2Active.id]);
    expect(exportedMsgs[1]).toMatchObject({
      role: "user",
      name: "林澈",
      is_user: true,
      is_system: false,
      mes: "今晚极光如何？",
    });
    expect(exportedMsgs[2]).toMatchObject({
      role: "assistant",
      name: "星野琉璃",
      is_user: false,
      content: "当前激活分支回复。\n第二行内容。",
      metadata: { thinking: "新思考", finishReason: "stop" },
    });

    // 3. Invalid format -> 400; missing session -> 404
    const badFmt = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}/export?format=xml`,
    );
    expect(badFmt.status).toBe(400);
    const missingSess = await app.request(
      "http://127.0.0.1:3001/api/sessions/sess_missing/export?format=json",
    );
    expect(missingSess.status).toBe(404);
  });

  it("exposes loopCount, sleepPending=false, activeWorldSnapshot from active leaf, executionMode patch/clear, and singularity node metadata", async () => {
    const { app, db } = createTestContext();
    const char = seedCharacter(db);

    const createRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterId: char.id,
        samplingParams: { executionMode: "singularity" },
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(SessionDetailDtoSchema, await createRes.json());
    expect(created.session.loopCount).toBe(0);
    expect(created.session.samplingParams.executionMode).toBe("singularity");
    expect(created.activeWorldSnapshot).toBeNull();
    expect(created.sleepPending).toBe(false);

    const leafId = created.session.activeLeafId!;

    // Legacy non-WorldStateSnapshot JSON safely resolves to null
    updateNodeStateSnapshot(db, leafId, JSON.stringify({ hp: 80 }));
    const legacyDetail = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request(
          `http://127.0.0.1:3001/api/sessions/${created.session.id}`,
        )
      ).json(),
    );
    expect(legacyDetail.activeWorldSnapshot).toBeNull();

    // Valid WorldStateSnapshot JSON parses into activeWorldSnapshot
    const validSnap = {
      worldTick: "海雾笼罩灯塔外墙。",
      tension: 0.65,
      chekhovGuns: [
        {
          id: "gun_watch",
          title: "停摆的银怀表",
          description: "指针卡在零点十三分",
          stage: "simmering" as const,
          plantedAtNodeId: leafId,
        },
      ],
      prewarmedBrief: "她留意到你袖口沾着潮湿海盐。",
      updatedAtMs: 1_765_000_000_000,
    };
    updateNodeStateSnapshot(db, leafId, JSON.stringify(validSnap));
    const snapDetail = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request(
          `http://127.0.0.1:3001/api/sessions/${created.session.id}`,
        )
      ).json(),
    );
    expect(snapDetail.activeWorldSnapshot).toEqual(validSnap);
    expect(snapDetail.sleepPending).toBe(false);

    // Patching executionMode to null deletes the persisted override key
    const clearRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${created.session.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ samplingParams: { executionMode: null } }),
      },
    );
    expect(clearRes.status).toBe(200);
    const clearedSummary = v.parse(
      SessionSummaryDtoSchema,
      await clearRes.json(),
    );
    expect("executionMode" in clearedSummary.samplingParams).toBe(false);

    // Node metadata merges executionMode, sceneBrief, usedPrewarmedBrief
    const updatedNode = appendToAssistantNode(
      db,
      created.session.id,
      leafId,
      " 远处传来雾笛。",
      {
        executionMode: "singularity",
        sceneBrief: "雾笛响起。",
        usedPrewarmedBrief: true,
      },
    );
    expect(updatedNode.metadata.executionMode).toBe("singularity");
    expect(updatedNode.metadata.sceneBrief).toBe("雾笛响起。");
    expect(updatedNode.metadata.usedPrewarmedBrief).toBe(true);
  });

  it("preserves valid sampling params, legacy/unknown keys, and unparseable JSON across static-lore lock and title updates", () => {
    const { db } = createTestContext();
    const char = seedCharacter(db, { name: "采样保护测试角色" });
    const lock = {
      autoEligible: true,
      autoLockedBookIds: ["lbk_01"],
      thresholdTokens: 8000,
      rawTotalTokens: 1200,
      modeSignature: "v1:auto",
      lockedAtMs: 1_770_000_000_000,
    };

    // 1) Legacy read-only compatibility fields must not trigger empty fallback or wipe on write-back.
    const legacySessionId = appendSetupSession(db, char.id);
    db.prepare("UPDATE sessions SET sampling_params_json = ? WHERE id = ?").run(
      JSON.stringify({
        temperature: 0.72,
        semanticLoreEnabled: true,
        disableSemanticLore: false,
      }),
      legacySessionId,
    );
    saveSessionStaticLoreLock(db, legacySessionId, lock);
    const legacyAfterLock = v.parse(
      SessionSummaryDtoSchema,
      getSessionSummary(db, legacySessionId),
    );
    expect(legacyAfterLock.samplingParams.temperature).toBe(0.72);
    expect(legacyAfterLock.samplingParams.semanticLoreEnabled).toBe(true);
    expect(legacyAfterLock.samplingParams.disableSemanticLore).toBe(false);

    // 2) Unknown keys are omitted from validated DTO but preserved on disk across metadata-only updates.
    const unknownKeySessionId = appendSetupSession(db, char.id);
    db.prepare("UPDATE sessions SET sampling_params_json = ? WHERE id = ?").run(
      JSON.stringify({
        topP: 0.85,
        futureExperimentFlag: "keep-me",
        temperature: 99,
      }),
      unknownKeySessionId,
    );
    const unknownDto = v.parse(
      SessionSummaryDtoSchema,
      updateSession(db, unknownKeySessionId, { title: "仅改标题" }),
    );
    expect(unknownDto.samplingParams).toEqual({ topP: 0.85 });
    const unknownStored = JSON.parse(
      (
        db
          .prepare("SELECT sampling_params_json FROM sessions WHERE id = ?")
          .get(unknownKeySessionId) as { sampling_params_json: string }
      ).sampling_params_json,
    ) as Record<string, unknown>;
    expect(unknownStored["topP"]).toBe(0.85);
    expect(unknownStored["futureExperimentFlag"]).toBe("keep-me");
    expect(unknownStored["temperature"]).toBeUndefined();

    // 3) Syntactically corrupt JSON stays verbatim across static-lore lock and title-only PATCH.
    const corruptSessionId = appendSetupSession(db, char.id);
    const corruptRaw = "{corrupt-sampling-json";
    db.prepare("UPDATE sessions SET sampling_params_json = ? WHERE id = ?").run(
      corruptRaw,
      corruptSessionId,
    );
    saveSessionStaticLoreLock(db, corruptSessionId, lock);
    updateSession(db, corruptSessionId, { title: "损坏行改标题" });
    const corruptAfter = (
      db
        .prepare("SELECT sampling_params_json FROM sessions WHERE id = ?")
        .get(corruptSessionId) as { sampling_params_json: string }
    ).sampling_params_json;
    expect(corruptAfter).toBe(corruptRaw);
  });
});

function appendSetupSession(db: SqliteDb, characterId: string): string {
  const now = Date.now();
  const id = `sess_mutator_test_${randomUUID().slice(0, 8)}`;
  db.prepare(
    `INSERT INTO sessions (id, character_id, persona_id, title, active_leaf_id, sampling_params_json, version, created_at_ms, updated_at_ms)
     VALUES (?, ?, NULL, '测试会话', NULL, '{}', 1, ?, ?)`,
  ).run(id, characterId, now, now);
  return id;
}
