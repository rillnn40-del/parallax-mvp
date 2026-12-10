import {
  BootstrapResponseSchema,
  CharacterDtoSchema,
  MemoryGraphPayloadSchema,
  PromptInspectorPayloadSchema,
  SessionDetailDtoSchema,
} from "@parallax/shared";
import * as v from "valibot";
import { describe, expect, it } from "vitest";
import { createServerRuntime } from "./app.ts";

describe("Stage 1 Golden Turn Pipeline — Full Server Integration (Slices 1–4)", () => {
  it("runs V3 card import -> lorebook auto-sync -> SSE turns -> Commit-on-Next-Turn memory -> Swipe branch isolation -> Prompt Inspector -> 3D graph -> graceful shutdown", async () => {
    const runtime = createServerRuntime({
      devMode: true,
      dbPath: ":memory:",
      fauxChunkDelayMs: 0,
    });
    const { app, taskTracker } = runtime;

    // 1. Bootstrap returns seeded Faux provider, 4 slots, default persona
    const bootRes = await app.request("http://127.0.0.1:3001/api/bootstrap");
    expect(bootRes.status).toBe(200);
    const boot = v.parse(BootstrapResponseSchema, await bootRes.json());
    expect(boot.providers.some((p) => p.kind === "faux")).toBe(true);
    expect(boot.personas.length).toBeGreaterThanOrEqual(1);

    // 2. Import SillyTavern V3 JSON card with embedded character_book & alternate_greetings
    const v3Card = {
      spec: "chara_card_v3",
      spec_version: "3.0",
      data: {
        name: "林雾",
        description: "雨夜钟楼的守望者。",
        personality: "冷静、克制、敏锐。",
        scenario: "潮湿的港城雾夜。",
        first_mes: "*她合上怀表，抬头看向推门而入的{{user}}。* “你来得比约定早了三分钟。”",
        alternate_greetings: [
          "*雨滴敲打着高窗，她把一杯热茶推向{{user}}。* “先暖暖手吧。”",
        ],
        mes_example: "<START>\n{{user}}: 今晚雾很大。\n{{char}}: “越是起雾，港口越安静。”",
        system_prompt: "",
        post_history_instructions: "保持克制的悬疑叙事氛围。",
        tags: ["悬疑", "雨夜"],
        creator: "Parallax",
        character_version: "1.0",
        extensions: { custom_flag: true },
        character_book: {
          name: "港城设定集",
          description: "随卡世界书",
          scan_depth: 6,
          token_budget: 512,
          recursive_scanning: true,
          entries: [
            {
              id: 1,
              keys: ["怀表", "钟楼"],
              content: "林雾的青铜怀表刻有海港潮汐刻度，能开启地下暗门。",
              enabled: true,
              insertion_order: 10,
              constant: false,
            },
            {
              id: 2,
              keys: ["地下暗门"],
              content: "地下暗门通往旧灯塔的档案室。",
              enabled: true,
              insertion_order: 20,
              constant: false,
            },
          ],
        },
      },
    };

    const importRes = await app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(v3Card),
      },
    );
    expect(importRes.status).toBe(201);
    const char = v.parse(CharacterDtoSchema, await importRes.json());
    expect(char.embeddedBookEntryCount).toBe(2);

    // Confirm embedded character_book was automatically synced into lorebooks
    const loreRes = await app.request(
      `http://127.0.0.1:3001/api/lorebooks?characterId=${encodeURIComponent(char.id)}`,
    );
    expect(loreRes.status).toBe(200);
    const loreJson = (await loreRes.json()) as {
      lorebooks: Array<{ entries: unknown[] }>;
    };
    expect(loreJson.lorebooks.length).toBeGreaterThanOrEqual(1);
    expect(loreJson.lorebooks[0]?.entries.length).toBe(2);

    // 3. Create session & switch greeting to alternate greeting 1
    const sessRes = await app.request("http://127.0.0.1:3001/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ characterId: char.id, greetingIndex: 0 }),
    });
    expect(sessRes.status).toBe(201);
    const sessDetail = v.parse(SessionDetailDtoSchema, await sessRes.json());
    const sessionId = sessDetail.session.id;

    const greetRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/switch-greeting`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ greetingIndex: 1 }),
      },
    );
    expect(greetRes.status).toBe(200);

    // 4. Send Turn 1 mentioning "怀表" (triggers lorebook hop-0 + hop-1 recursion!)
    const turn1Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "我把从旧钟楼捡到的青铜怀表放在桌上，询问它的来历。",
          directorsNote: "暗示怀表与海港潮汐有关",
        }),
      },
    );
    expect(turn1Res.status).toBe(200);
    expect(turn1Res.headers.get("cache-control")).toBe(
      "no-cache, no-transform",
    );
    expect(turn1Res.headers.get("x-accel-buffering")).toBe("no");
    const turn1Sse = await turn1Res.text();
    expect(turn1Sse).toContain("event: meta");
    expect(turn1Sse).toContain("event: thinking_delta");
    expect(turn1Sse).toContain("event: delta");
    expect(turn1Sse).toContain("event: done");

    // 5. Inspect compiled prompt via read-only Prompt Inspector
    const inspRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/prompt-inspector`,
    );
    expect(inspRes.status).toBe(200);
    const inspector = v.parse(PromptInspectorPayloadSchema, await inspRes.json());
    expect(inspector.usedTokens).toBeLessThanOrEqual(inspector.budgetTokens);
    expect(inspector.antiGodmoddingEnabled).toBe(true);
    // Both hop-0 ("怀表") and hop-1 recursive ("地下暗门") entries triggered!
    expect(inspector.triggeredLorebookIds.length).toBe(2);
    expect(inspector.compiledMessages.every((m) => !m.content.includes("<think>"))).toBe(true);

    // 6. Send Turn 2 to confirm Turn 1 assistant node -> triggers Commit-on-Next-Turn extraction!
    const turn2Res = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "我们决定立刻出发前往旧灯塔查看档案室里的线索。",
        }),
      },
    );
    expect(turn2Res.status).toBe(200);
    await turn2Res.text();

    // Drain detached memory extraction background task
    const drained = await taskTracker.drain(3_000);
    expect(drained.drained).toBe(true);

    const detailAfterT2 = v.parse(
      SessionDetailDtoSchema,
      await (
        await app.request(
          `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}`,
        )
      ).json(),
    );
    const branchALeafId = detailAfterT2.session.activeLeafId!;

    // Add a branch-A-specific manual memory anchored on branchALeafId
    const memARes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/memories`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "分支A独占记忆：灯塔门锁已经生锈断裂。",
          category: "world_state",
          salience: 0.92,
          sourceNodeId: branchALeafId,
        }),
      },
    );
    expect(memARes.status).toBe(201);

    // 7. Swipe Turn 2 assistant node -> creates sibling Branch B
    const swipeRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/swipe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ targetNodeId: branchALeafId }),
      },
    );
    expect(swipeRes.status).toBe(200);
    await swipeRes.text();

    // Verify 3D memory graph on Branch B contains NO Branch A memories and all coords are finite [-1, 1]^3
    const graphRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${encodeURIComponent(sessionId)}/memory-graph`,
    );
    expect(graphRes.status).toBe(200);
    const graph = v.parse(MemoryGraphPayloadSchema, await graphRes.json());
    expect(graph.nodes.some((n) => n.content.includes("分支A独占记忆"))).toBe(
      false,
    );
    for (const node of graph.nodes) {
      for (const coord of node.position3d) {
        expect(Number.isFinite(coord)).toBe(true);
        expect(coord).toBeGreaterThanOrEqual(-1);
        expect(coord).toBeLessThanOrEqual(1);
      }
    }

    // 8. Graceful shutdown marks server draining (503) and closes SQLite cleanly
    runtime.setDraining(true);
    const drainCheck = await app.request("http://127.0.0.1:3001/api/healthz");
    expect(drainCheck.status).toBe(503);
    await runtime.shutdown(2_000);
    expect(runtime.db.open).toBe(false);
  });
});
