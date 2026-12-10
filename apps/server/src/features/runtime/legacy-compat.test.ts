import {
  CreateCharacterInputSchema,
  type SseFrame,
  type WorldStateSnapshot,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createServerRuntime } from "../../app.ts";
import {
  type SqliteDb,
  closeDatabase,
  openDatabase,
} from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  createCharacter,
  ensureDefaultPersona,
} from "../characters/service.ts";
import {
  type MemoryServiceDeps,
  createMemory,
  maybeDistillEpisodeSummary,
} from "../memory/service.ts";
import {
  bindSlot,
  createProvider,
  ensureProviderBaseline,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  getMessageNode,
  getSessionDetail,
  parseWorldStateSnapshotJson,
  resolveAncestry,
  saveNodeWorldSnapshot,
} from "../sessions/service.ts";

function makeOpenAiSseResponse(
  text: string,
  status = 200,
  options?: {
    readonly finishReason?: string;
    readonly promptTokens?: number;
    readonly completionTokens?: number;
  },
): Response {
  const finishReason = options?.finishReason ?? "stop";
  const promptTokens = options?.promptTokens ?? 48;
  const completionTokens = options?.completionTokens ?? 32;
  const payload = [
    `data: ${JSON.stringify({
      id: "chatcmpl_test",
      object: "chat.completion.chunk",
      created: 1_765_000_000,
      model: "director-test",
      choices: [
        {
          index: 0,
          delta: { role: "assistant", content: text },
          finish_reason: null,
        },
      ],
    })}\n\n`,
    `data: ${JSON.stringify({
      id: "chatcmpl_test",
      object: "chat.completion.chunk",
      created: 1_765_000_000,
      model: "director-test",
      choices: [{ index: 0, delta: {}, finish_reason: finishReason }],
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
      },
    })}\n\n`,
    "data: [DONE]\n\n",
  ].join("");
  return new Response(payload, {
    status,
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
}

async function readSseFrames(res: Response): Promise<SseFrame[]> {
  const raw = await res.text();
  const frames: SseFrame[] = [];
  for (const block of raw.split("\n\n")) {
    const dataLine = block
      .split("\n")
      .find((line) => line.startsWith("data: "));
    if (!dataLine) {
      continue;
    }
    frames.push(JSON.parse(dataLine.slice(6)) as SseFrame);
  }
  return frames;
}

function makeSnapshot(
  overrides: Partial<WorldStateSnapshot> = {},
): WorldStateSnapshot {
  return {
    worldTick: "雨势渐急，窗棂轻响。",
    tension: 0.4,
    chekhovGuns: [],
    prewarmedBrief: "室内光线低沉，角色仍在试探对方来意。",
    updatedAtMs: 1_765_000_000_000,
    ...overrides,
  };
}

function setupBasicDb(devMode = false) {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureProviderBaseline(db, devMode);
  ensureDefaultPersona(db);
  const character = createCharacter(
    { db },
    v.parse(CreateCharacterInputSchema, {
      name: "白井雾",
      description: "钟楼档案管理员，冷静克制。",
      firstMes: "雨夜的钟楼从不招待不速之客。",
      alternateGreetings: ["灯油快见底了，有话请直说。"],
    }),
  );
  const detail = createSession(db, {
    characterId: character.id,
    title: "兼容性与摘要重试测试",
    greetingIndex: 0,
    samplingParams: { executionMode: "singularity" },
  });
  return {
    db,
    character,
    sessionId: detail.session.id,
    rootNodeId: detail.ancestry[0]!.id,
  };
}

describe("Runtime legacy compatibility — episode summary retry guard, snapshot saver & read-only sceneBrief", () => {
  const openDbs: SqliteDb[] = [];
  const activeRuntimes: Array<ReturnType<typeof createServerRuntime>> = [];

  afterEach(async () => {
    vi.restoreAllMocks();
    for (const rt of activeRuntimes.splice(0)) {
      await rt.shutdown(1_000);
    }
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("keeps episodeSummary null on remote 500/empty/short failure and writes cleanly once remote recovers (while unconfigured/faux retain deterministic fallback)", async () => {
    const { db, sessionId, rootNodeId } = setupBasicDb(false);
    openDbs.push(db);

    let parentId = rootNodeId;
    for (let i = 0; i < 6; i += 1) {
      const u = appendUserNode(
        db,
        sessionId,
        parentId,
        `第${String(i)}轮探索：检查钟楼齿轮室的暗刻编号。`,
      );
      const a = appendAssistantNode(
        db,
        sessionId,
        u.id,
        `第${String(i)}轮回应：白井雾记录下齿轮间的异常磨损痕迹。`,
      );
      parentId = a.id;
    }

    const remoteMemSlot = {
      provider: {
        id: "prov_remote_sum",
        name: "Remote Summary",
        kind: "openai-compatible" as const,
        baseUrl: "https://api.example.test/v1",
        apiKey: "sk-summary-secret-7788",
        defaultModel: "sum-model",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      modelId: "sum-model",
    };

    const stderrChunks: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      stderrChunks.push(
        typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk),
      );
      return true;
    });

    let callIndex = 0;
    const deps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => remoteMemSlot,
      resolveEmbeddingProvider: () => null,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async () => {
        callIndex += 1;
        if (callIndex === 1) {
          return new Response("upstream down", { status: 500 });
        }
        if (callIndex === 2) {
          return makeOpenAiSseResponse("   ");
        }
        if (callIndex === 3) {
          return makeOpenAiSseResponse("短");
        }
        return makeOpenAiSseResponse(
          "双方排查了钟楼齿轮室的暗刻编号并记录下异常磨损痕迹。",
        );
      },
    };

    // 1) HTTP 500 -> does NOT persist 48-char deterministic fallback
    const fail500 = await maybeDistillEpisodeSummary(deps, sessionId, {
      nearHorizonTurns: 4,
      chunkSize: 4,
    });
    expect(fail500).toEqual({
      distilled: false,
      boundaryNodeId: null,
      summary: null,
    });
    expect(
      resolveAncestry(db, sessionId).every((n) => n.episodeSummary === null),
    ).toBe(true);

    // 2) Empty output -> remains NULL
    const failEmpty = await maybeDistillEpisodeSummary(deps, sessionId, {
      nearHorizonTurns: 4,
      chunkSize: 4,
    });
    expect(failEmpty.distilled).toBe(false);
    expect(
      resolveAncestry(db, sessionId).every((n) => n.episodeSummary === null),
    ).toBe(true);

    // 3) Too short output (< 4 chars) -> remains NULL
    const failShort = await maybeDistillEpisodeSummary(deps, sessionId, {
      nearHorizonTurns: 4,
      chunkSize: 4,
    });
    expect(failShort.distilled).toBe(false);
    expect(
      resolveAncestry(db, sessionId).every((n) => n.episodeSummary === null),
    ).toBe(true);

    // Warning emitted without leaking API key
    const combinedStderr = stderrChunks.join("");
    expect(combinedStderr).toContain("episode_summary");
    expect(combinedStderr).not.toContain("sk-summary-secret-7788");

    // 4) Remote recovers -> automatically retries and persists real summary
    const recovered = await maybeDistillEpisodeSummary(deps, sessionId, {
      nearHorizonTurns: 4,
      chunkSize: 4,
    });
    expect(recovered.distilled).toBe(true);
    expect(recovered.boundaryNodeId).not.toBeNull();
    expect(recovered.summary).toBe(
      "双方排查了钟楼齿轮室的暗刻编号并记录下异常磨损痕迹。",
    );
    const boundary = getMessageNode(db, sessionId, recovered.boundaryNodeId!);
    expect(boundary?.episodeSummary).toBe(recovered.summary);

    // Unconfigured slot retains deterministic fallback
    const unconfigured = setupBasicDb(false);
    openDbs.push(unconfigured.db);
    let p2 = unconfigured.rootNodeId;
    for (let i = 0; i < 4; i += 1) {
      const u = appendUserNode(
        unconfigured.db,
        unconfigured.sessionId,
        p2,
        `离线行动${String(i)}`,
      );
      const a = appendAssistantNode(
        unconfigured.db,
        unconfigured.sessionId,
        u.id,
        `离线回应${String(i)}`,
      );
      p2 = a.id;
    }
    const uncfgRes = await maybeDistillEpisodeSummary(
      {
        db: unconfigured.db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      },
      unconfigured.sessionId,
      { nearHorizonTurns: 2, chunkSize: 4 },
    );
    expect(uncfgRes.distilled).toBe(true);
    expect(uncfgRes.summary).toBeTruthy();

    // Faux slot retains deterministic fallback
    const fauxEnv = setupBasicDb(true);
    openDbs.push(fauxEnv.db);
    let p3 = fauxEnv.rootNodeId;
    for (let i = 0; i < 4; i += 1) {
      const u = appendUserNode(
        fauxEnv.db,
        fauxEnv.sessionId,
        p3,
        `模拟行动${String(i)}`,
      );
      const a = appendAssistantNode(
        fauxEnv.db,
        fauxEnv.sessionId,
        u.id,
        `模拟回应${String(i)}`,
      );
      p3 = a.id;
    }
    const fauxRes = await maybeDistillEpisodeSummary(
      {
        db: fauxEnv.db,
        resolveMemoryProvider: () => resolveSlotProvider(fauxEnv.db, "memory"),
        resolveEmbeddingProvider: () => null,
      },
      fauxEnv.sessionId,
      { nearHorizonTurns: 2, chunkSize: 4 },
    );
    expect(fauxRes.distilled).toBe(true);
    expect(fauxRes.summary).toBeTruthy();
  });

  it("saveNodeWorldSnapshot enforces active_leaf_id fence, preserves non-strict sceneLedger compatibility, and prunes ancestor prewarmedBrief beyond depth 5", () => {
    const { db, sessionId, rootNodeId } = setupBasicDb(true);
    openDbs.push(db);

    const nodeIds: string[] = [rootNodeId];
    for (let i = 1; i <= 7; i += 1) {
      const node =
        i % 2 === 1
          ? appendUserNode(db, sessionId, nodeIds[i - 1]!, `用户消息${String(i)}`)
          : appendAssistantNode(
              db,
              sessionId,
              nodeIds[i - 1]!,
              `角色回复${String(i)}`,
            );
      nodeIds.push(node.id);
      const saved = saveNodeWorldSnapshot(db, {
        sessionId,
        nodeId: node.id,
        snapshot: makeSnapshot({
          worldTick: `tick-${String(i)}`,
          tension: 0.2 + i * 0.05,
          prewarmedBrief: `brief-${String(i)}`,
          updatedAtMs: 1_765_000_000_000 + i,
        }),
        pruneAncestorPrewarmDepth: 5,
      });
      expect(saved).toBe(true);
    }

    const readSnap = (id: string) => {
      const row = db
        .prepare("SELECT state_snapshot_json FROM message_nodes WHERE id = ?")
        .get(id) as { state_snapshot_json: string | null };
      return parseWorldStateSnapshotJson(row.state_snapshot_json);
    };

    expect(readSnap(nodeIds[1]!)?.prewarmedBrief).toBeNull();
    expect(readSnap(nodeIds[1]!)?.worldTick).toBe("tick-1");
    expect(readSnap(nodeIds[1]!)?.tension).toBeCloseTo(0.25, 6);

    for (let idx = 2; idx <= 7; idx += 1) {
      expect(readSnap(nodeIds[idx]!)?.prewarmedBrief).toBe(`brief-${String(idx)}`);
    }

    // Non-strict WorldStateSnapshotSchema accepts future Stage 2.5 sceneLedger key
    const futurePayload = JSON.stringify({
      ...makeSnapshot(),
      sceneLedger: { location: "雾钟港检疫站", customFields: {} },
    });
    expect(parseWorldStateSnapshotJson(futurePayload)?.worldTick).toBe(
      "雨势渐急，窗棂轻响。",
    );

    let callbackRan = false;
    const staleSaved = saveNodeWorldSnapshot(db, {
      sessionId,
      nodeId: nodeIds[5]!,
      snapshot: makeSnapshot({ worldTick: "stale-overwrite" }),
      pruneAncestorPrewarmDepth: 5,
      onAfterSaveInTx: () => {
        callbackRan = true;
      },
    });
    expect(staleSaved).toBe(false);
    expect(callbackRan).toBe(false);
    expect(readSnap(nodeIds[5]!)?.worldTick).toBe("tick-5");
  });

  it("A1: disables live_scene_brief, prewarmedBrief injection, and automatic sleep evolution across turn/swipe/continue/impersonate, skips Archivist when only user-only secrets exist, and strips tools on Actor streams", async () => {
    let directorCalls = 0;
    let actorCalls = 0;
    const capturedActorPayloads: Array<Record<string, unknown>> = [];

    const runtime = createServerRuntime({
      devMode: false,
      fauxChunkDelayMs: 0,
      forceDisableVec: true,
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (input, init) => {
        const url = String(input);
        const bodyStr = typeof init?.body === "string" ? init.body : "";
        if (url.includes("director.example.test")) {
          directorCalls += 1;
          return makeOpenAiSseResponse("SHOULD_NEVER_BE_CALLED");
        }
        actorCalls += 1;
        if (bodyStr.length > 0) {
          capturedActorPayloads.push(JSON.parse(bodyStr) as Record<string, unknown>);
        }
        return makeOpenAiSseResponse("白井雾轻轻抬眼，将手边的档案册合拢。");
      },
    });
    activeRuntimes.push(runtime);
    const { db, app, taskTracker } = runtime;

    const lookupFn = async () => [{ address: "93.184.216.34", family: 4 as const }];
    const chatProv = await createProvider(
      { db, lookupFn },
      {
        name: "Chat Remote",
        kind: "openai-compatible",
        baseUrl: "https://chat.example.test/v1",
        apiKey: "sk-chat",
        defaultModel: "actor-model",
        useOutboundProxy: false,
      },
    );
    const dirProv = await createProvider(
      { db, lookupFn },
      {
        name: "Director Remote",
        kind: "openai-compatible",
        baseUrl: "https://director.example.test/v1",
        apiKey: "sk-dir",
        defaultModel: "director-model",
        useOutboundProxy: false,
      },
    );
    bindSlot(db, "chat", { providerId: chatProv.id, modelId: "actor-model" });
    bindSlot(db, "director", { providerId: dirProv.id, modelId: "director-model" });

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "白井雾",
        description: "钟楼档案管理员。",
        firstMes: "请进，门外风大。",
      }),
    );
    const session = createSession(db, {
      characterId: character.id,
      title: "查档停用导演验证",
      greetingIndex: 0,
      samplingParams: { executionMode: "singularity" },
    });
    const sessionId = session.session.id;
    const rootId = session.ancestry[0]!.id;

    saveNodeWorldSnapshot(db, {
      sessionId,
      nodeId: rootId,
      snapshot: makeSnapshot({
        worldTick: "旧快照刻度：海雾浓重。",
        tension: 0.62,
        prewarmedBrief: "LEGACY_PREWARMED_BRIEF_MUST_NOT_INJECT",
      }),
    });

    // Only a user-only secret exists -> Actor-visible count is 0, so Skip Gate bypasses Archivist too.
    await createMemory(
      {
        db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
        forceDisableVec: true,
      },
      sessionId,
      {
        content: "玩家口袋里藏着仅自己知晓的407号铜钥匙（key_407）。",
        category: "fact",
        salience: 0.99,
        sourceNodeId: null,
        epistemicType: "fact",
        holders: ["user"],
      },
    );

    const t1Res = await app.request(`/api/sessions/${sessionId}/turns`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "我想借阅去年的407号铜钥匙记录。" }),
    });
    expect(t1Res.status).toBe(200);
    const t1Frames = await readSseFrames(t1Res);
    expect(t1Frames.some((f) => f.type === "scene_brief")).toBe(false);
    const t1Done = t1Frames.find((f) => f.type === "done");
    expect(t1Done?.type).toBe("done");

    const afterT1Res = await app.request(`/api/sessions/${sessionId}`);
    const afterT1 = (await afterT1Res.json()) as {
      sleepPending: boolean;
      activeWorldSnapshot: WorldStateSnapshot | null;
    };
    expect(afterT1.sleepPending).toBe(false);
    expect(afterT1.activeWorldSnapshot).toBeNull();

    const a1Node = getMessageNode(
      db,
      sessionId,
      t1Done?.type === "done" ? t1Done.assistantNodeId : "",
    );
    expect(a1Node?.metadata.executionMode).toBe("singularity");
    expect(a1Node?.metadata.sceneBrief).toBeUndefined();
    expect(a1Node?.metadata.usedPrewarmedBrief).toBeUndefined();

    const firstActorPayloadJson = JSON.stringify(capturedActorPayloads.at(-1));
    expect(firstActorPayloadJson).not.toContain("<scene_brief>");
    expect(firstActorPayloadJson).not.toContain(
      "LEGACY_PREWARMED_BRIEF_MUST_NOT_INJECT",
    );
    expect(firstActorPayloadJson).not.toContain("key_407");
    expect(capturedActorPayloads.at(-1)?.["tools"]).toBeUndefined();

    const swipeRes = await app.request(`/api/sessions/${sessionId}/swipe`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetNodeId: a1Node!.id }),
    });
    expect(swipeRes.status).toBe(200);
    const swipeFrames = await readSseFrames(swipeRes);
    expect(swipeFrames.some((f) => f.type === "scene_brief")).toBe(false);
    const swipeDone = swipeFrames.find((f) => f.type === "done");
    const swipeNode = getMessageNode(
      db,
      sessionId,
      swipeDone?.type === "done" ? swipeDone.assistantNodeId : "",
    );
    expect(swipeNode?.metadata.sceneBrief).toBeUndefined();
    expect(swipeNode?.metadata.usedPrewarmedBrief).toBeUndefined();
    expect(JSON.stringify(capturedActorPayloads.at(-1))).not.toContain(
      "<scene_brief>",
    );
    expect(capturedActorPayloads.at(-1)?.["tools"]).toBeUndefined();

    const contRes = await app.request(`/api/sessions/${sessionId}/continue`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    expect(contRes.status).toBe(200);
    const contFrames = await readSseFrames(contRes);
    expect(contFrames.some((f) => f.type === "scene_brief")).toBe(false);
    expect(JSON.stringify(capturedActorPayloads.at(-1))).not.toContain("key_407");

    const impRes = await app.request(`/api/sessions/${sessionId}/impersonate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ draftHint: "礼貌追问407号铜钥匙" }),
    });
    expect(impRes.status).toBe(200);
    const impFrames = await readSseFrames(impRes);
    expect(impFrames.some((f) => f.type === "scene_brief")).toBe(false);
    expect(JSON.stringify(capturedActorPayloads.at(-1))).toContain("key_407");

    const classicSess = createSession(db, {
      characterId: character.id,
      title: "直出模式验证",
      greetingIndex: 0,
      samplingParams: { executionMode: "classic" },
    });
    const classicRootId = classicSess.ancestry[0]!.id;
    await createMemory(
      {
        db,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
        forceDisableVec: true,
      },
      classicSess.session.id,
      {
        content: "仅玩家知晓的直出模式秘密 key_407_classic。",
        category: "fact",
        salience: 0.99,
        sourceNodeId: classicRootId,
        epistemicType: "fact",
        holders: ["user"],
      },
    );
    const classicRes = await app.request(
      `/api/sessions/${classicSess.session.id}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "提起 key_407_classic 的线索。" }),
      },
    );
    expect(classicRes.status).toBe(200);
    const classicFrames = await readSseFrames(classicRes);
    expect(classicFrames.some((f) => f.type === "scene_brief")).toBe(false);
    expect(JSON.stringify(capturedActorPayloads.at(-1))).not.toContain(
      "仅玩家知晓的直出模式秘密",
    );
    expect(JSON.stringify(capturedActorPayloads.at(-1))).not.toContain(
      "<scene_brief>",
    );

    await taskTracker.drain(1_000);
    expect(directorCalls).toBe(0);
    expect(actorCalls).toBe(5);
    expect(getSessionDetail(db, sessionId).sleepPending).toBe(false);
    expect(getSessionDetail(db, classicSess.session.id).sleepPending).toBe(false);
    expect("sleepEngine" in runtime).toBe(false);
  });

  it("A1: emits zero scene_brief and creates zero automatic state snapshots in --dev Faux mode", async () => {
    const runtime = createServerRuntime({
      devMode: true,
      fauxChunkDelayMs: 0,
      forceDisableVec: true,
    });
    activeRuntimes.push(runtime);
    const { db, app, taskTracker } = runtime;

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "白井雾",
        firstMes: "雨夜安静得很。",
      }),
    );
    const session = createSession(db, {
      characterId: character.id,
      title: "Faux 查档模式",
      greetingIndex: 0,
      samplingParams: { executionMode: "singularity" },
    });
    const sessionId = session.session.id;

    const r1 = await app.request(`/api/sessions/${sessionId}/turns`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "查看桌上的旧怀表。" }),
    });
    expect(r1.status).toBe(200);
    const f1 = await readSseFrames(r1);
    expect(f1.some((f) => f.type === "scene_brief")).toBe(false);
    const done1 = f1.find((f) => f.type === "done");
    const a1 = getMessageNode(
      db,
      sessionId,
      done1?.type === "done" ? done1.assistantNodeId : "",
    );
    expect(a1?.metadata.sceneBrief).toBeUndefined();

    await taskTracker.drain(1_000);
    const detail = getSessionDetail(db, sessionId);
    expect(detail.sleepPending).toBe(false);
    expect(detail.activeWorldSnapshot).toBeNull();
  });

  it("A1: preserves read-only compatibility for legacy state_snapshot_json and metadata.sceneBrief across GET detail and JSON/JSONL export", async () => {
    const runtime = createServerRuntime({
      devMode: true,
      fauxChunkDelayMs: 0,
      forceDisableVec: true,
    });
    activeRuntimes.push(runtime);
    const { db, app } = runtime;

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "白井雾",
        firstMes: "雾钟港潮声低沉。",
      }),
    );
    const created = createSession(db, {
      characterId: character.id,
      title: "历史老会话兼容",
      greetingIndex: 0,
      samplingParams: { executionMode: "singularity" },
    });
    const sessionId = created.session.id;
    const rootId = created.ancestry[0]!.id;
    const u1 = appendUserNode(db, sessionId, rootId, "推开旧灯塔木门。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "煤油灯在风里晃了一下。",
      {
        executionMode: "singularity",
        sceneBrief: "历史幕后简报：潮气漫过门槛。",
        usedPrewarmedBrief: true,
        thinking: "历史思考过程。",
      },
    );
    saveNodeWorldSnapshot(db, {
      sessionId,
      nodeId: a1.id,
      snapshot: makeSnapshot({
        worldTick: "子夜前十分钟，港湾起雾。",
        tension: 0.74,
        prewarmedBrief: "历史预热暗流：码头巡警即将换班。",
        chekhovGuns: [
          {
            id: "gun_legacy_1",
            title: "生锈的闸门锁链",
            description: "涨潮时可能崩断",
            stage: "primed",
            plantedAtNodeId: a1.id,
            updatedAtMs: Date.now(),
          },
        ],
      }),
    });

    const detailRes = await app.request(`/api/sessions/${sessionId}`);
    expect(detailRes.status).toBe(200);
    const detailBody = (await detailRes.json()) as {
      sleepPending: boolean;
      activeWorldSnapshot: WorldStateSnapshot | null;
      ancestry: Array<{
        id: string;
        metadata: { sceneBrief?: string; usedPrewarmedBrief?: boolean };
      }>;
    };
    expect(detailBody.sleepPending).toBe(false);
    expect(detailBody.activeWorldSnapshot?.tension).toBe(0.74);
    expect(detailBody.activeWorldSnapshot?.prewarmedBrief).toBe(
      "历史预热暗流：码头巡警即将换班。",
    );
    expect(detailBody.activeWorldSnapshot?.chekhovGuns[0]?.title).toBe(
      "生锈的闸门锁链",
    );
    const legacyNode = detailBody.ancestry.find((n) => n.id === a1.id);
    expect(legacyNode?.metadata.sceneBrief).toBe("历史幕后简报：潮气漫过门槛。");
    expect(legacyNode?.metadata.usedPrewarmedBrief).toBe(true);

    const jsonRes = await app.request(
      `/api/sessions/${sessionId}/export?format=json`,
    );
    expect(jsonRes.status).toBe(200);
    const jsonText = await jsonRes.text();
    expect(jsonText).toContain("历史幕后简报：潮气漫过门槛。");
    expect(jsonText).toContain("煤油灯在风里晃了一下。");

    const jsonlRes = await app.request(
      `/api/sessions/${sessionId}/export?format=jsonl`,
    );
    expect(jsonlRes.status).toBe(200);
    const jsonlText = await jsonlRes.text();
    expect(jsonlText).toContain("煤油灯在风里晃了一下。");
  });
});
