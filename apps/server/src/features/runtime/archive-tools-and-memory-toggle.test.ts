import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { createCharacter } from "../characters/service.ts";
import {
  createLorebook,
  createLorebookEntry,
  listLorebooks,
} from "../lorebooks/service.ts";
import {
  type MemoryServiceDeps,
  createMemory,
  listSessionMemories,
} from "../memory/service.ts";
import { buildGoldenPrompt } from "../prompts/golden-prompt.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  resolveAncestry,
  updateSession,
} from "../sessions/service.ts";
import {
  type ArchivistToolResultWithStructured,
  createArchivistTools,
} from "./archivist-tools.ts";

const openDbs: SqliteDb[] = [];
const runtimes: Array<{ shutdown: () => Promise<void> }> = [];

afterEach(async () => {
  while (runtimes.length > 0) {
    await runtimes.pop()!.shutdown();
  }
  while (openDbs.length > 0) {
    closeDatabase(openDbs.pop()!);
  }
});

function makeCharInput(name: string, description: string, firstMes: string) {
  return {
    name,
    description,
    personality: "",
    scenario: "",
    firstMes,
    alternateGreetings: [],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    tags: [],
    creator: "",
    characterVersion: "",
  };
}

function makeEntryInput(name: string, keys: string[], content: string) {
  return {
    name,
    keys,
    secondaryKeys: [],
    content,
    enabled: true,
    constant: false,
    selective: false,
    selectiveLogic: 0 as const,
    useRegex: false,
    caseSensitive: false,
    matchWholeWords: false,
    preventRecursion: false,
    excludeRecursion: false,
    insertionOrder: 10,
    position: "after_char" as const,
    depth: null,
    sticky: 0,
  };
}

describe("archive tools & session memory extraction toggle", () => {
  it("enforces actor firewall, strips forged args, oversamples past already-injected memories, and slices out-of-window turns", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const character = createCharacter(
      { db },
      makeCharInput("许知微", "寡言的吉他手。", "嗯。"),
    );
    const book = createLorebook(db, {
      name: "角色档案",
      description: "",
      characterId: character.id,
      scanDepth: 6,
      tokenBudget: 4096,
      recursiveScanning: false,
      enabled: true,
      staticPrefixMode: "never",
    });
    const entryVisible = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("药草温室", ["温室"], "她在阳台种了一排迷迭香。"),
    );
    const entryMuted = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("禁用设定", ["禁用"], "MUTED_SECRET_BODY"),
    );

    const { session } = createSession(db, {
      characterId: character.id,
      greetingIndex: 0,
    });
    const u1 = appendUserNode(db, session.id, session.activeLeafId, "关于温室钥匙的线索");
    const memoryDeps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
      forceDisableVec: true,
    };

    const injectedMem = await createMemory(memoryDeps, session.id, {
      content: "旧温室铜钥匙挂在排练室门后的第一枚钉子上。",
      category: "fact",
      salience: 0.95,
      isGlobal: true,
      holders: ["*"],
    });
    const uninjectedMem = await createMemory(memoryDeps, session.id, {
      content: "旧温室铜钥匙的备用件收在器材箱夹层里。",
      category: "fact",
      salience: 0.7,
      isGlobal: true,
      holders: ["*"],
    });
    await createMemory(memoryDeps, session.id, {
      content: "PLAYER_ONLY_SECRET_407 旧温室铜钥匙是我昨晚偷藏的。",
      category: "fact",
      salience: 0.99,
      isGlobal: true,
      holders: ["user"],
    });

    const tools = createArchivistTools({
      sessionId: session.id,
      books: listLorebooks(db, character.id),
      memoryDeps,
      ancestryNodeIds: resolveAncestry(db, session.id, u1.id).map((n) => n.id),
      outOfWindowTurns: [
        { nodeId: "n1", turnIndex: 1, role: "user", rawContent: "第一句" },
        { nodeId: "n2", turnIndex: 2, role: "assistant", rawContent: "第二句" },
        { nodeId: "n3", turnIndex: 3, role: "user", rawContent: "第三句" },
        { nodeId: "n4", turnIndex: 4, role: "assistant", rawContent: "第四句" },
      ],
      alreadyInjectedLoreIds: new Set(),
      alreadyInjectedMemoryIds: new Set([injectedMem.id]),
      mutedLoreIds: new Set([entryMuted.id]),
      charName: character.name,
      userName: "旅人",
      turnSeed: "seed-1",
      calibrationFactor: 1,
    });
    const readEntry = tools.find((t) => t.name === "read_entry")!;
    const searchArchive = tools.find((t) => t.name === "search_archive")!;

    // Forged forActorFirewall=false is stripped and limit=1 still surfaces uninjectedMem via oversampling.
    const prepared = searchArchive.prepareArguments!({
      query: "旧温室铜钥匙",
      scope: "memory",
      limit: 1,
      forActorFirewall: false,
    });
    expect("forActorFirewall" in (prepared as Record<string, unknown>)).toBe(false);

    const searchRes = (await searchArchive.execute(
      "tc-1",
      prepared,
    )) as ArchivistToolResultWithStructured;
    expect(searchRes.structuredContent?.kind).toBe("search_archive");
    if (searchRes.structuredContent?.kind === "search_archive") {
      expect(searchRes.structuredContent.memoryHits.map((m) => m.id)).toEqual([
        uninjectedMem.id,
      ]);
      expect(JSON.stringify(searchRes.structuredContent)).not.toContain(
        "PLAYER_ONLY_SECRET_407",
      );
    }

    const okRead = (await readEntry.execute("tc-2", {
      kind: "lorebook",
      id: entryVisible.id,
    })) as ArchivistToolResultWithStructured;
    expect(okRead.isError).not.toBe(true);

    const mutedRead = (await readEntry.execute("tc-3", {
      kind: "lorebook",
      id: entryMuted.id,
    })) as ArchivistToolResultWithStructured;
    expect(mutedRead.isError).toBe(true);

    const turnSlice = (await readEntry.execute("tc-4", {
      kind: "past_turn",
      id: "n2",
      windowRadius: 1,
    })) as ArchivistToolResultWithStructured;
    if (
      turnSlice.structuredContent?.kind === "read_entry" &&
      turnSlice.structuredContent.entryKind === "past_turn"
    ) {
      expect(turnSlice.structuredContent.turns.map((t) => t.nodeId)).toEqual([
        "n1",
        "n2",
        "n3",
      ]);
    } else {
      throw new Error("Expected past_turn structured content");
    }
  });

  it("never triggers passive lorebook semantic lookup even when legacy semanticLoreEnabled=true exists in session JSON", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const character = createCharacter(
      { db },
      makeCharInput("林青禾", "键盘手。", "你好。"),
    );
    const book = createLorebook(db, {
      name: "设定集",
      description: "",
      characterId: character.id,
      scanDepth: 6,
      tokenBudget: 4096,
      recursiveScanning: false,
      enabled: true,
      staticPrefixMode: "never",
    });
    createLorebookEntry(
      db,
      book.id,
      makeEntryInput("旧钢琴", ["三角钢琴"], "旧礼堂大厅里摆着一架黑色三角钢琴。"),
    );
    const { session } = createSession(db, {
      characterId: character.id,
      greetingIndex: 0,
      samplingParams: { semanticLoreEnabled: true },
    });
    const u1 = appendUserNode(db, session.id, session.activeLeafId, "今晚月色不错");
    let fetchCalls = 0;
    const out = await buildGoldenPrompt(
      {
        db,
        memoryDeps: {
          db,
          resolveMemoryProvider: () => null,
          resolveEmbeddingProvider: () => null,
          forceDisableVec: true,
        },
        fetchImpl: async () => {
          fetchCalls += 1;
          throw new Error("Unexpected outbound call");
        },
      },
      {
        session,
        character,
        persona: null,
        ancestry: resolveAncestry(db, session.id, u1.id),
        mode: "turn",
      },
    );
    expect(fetchCalls).toBe(0);
    expect(out.inspector.triggeredLorebookIds).toEqual([]);
  });

  it("skips automatic background memory extraction on confirmed turns when memoryExtractionEnabled is false", async () => {
    const runtime = createServerRuntime({ devMode: true, forceDisableVec: true });
    runtimes.push(runtime);

    const character = createCharacter(
      { db: runtime.db },
      makeCharInput("程晚舟", "主唱。", "那个……欢迎。"),
    );
    const disabledSession = createSession(runtime.db, {
      characterId: character.id,
      greetingIndex: 0,
      samplingParams: { memoryExtractionEnabled: false },
    }).session;
    const enabledSession = createSession(runtime.db, {
      characterId: character.id,
      greetingIndex: 0,
    }).session;

    const sendTurn = async (sessionId: string, content: string) => {
      const res = await runtime.app.request(`/api/sessions/${sessionId}/turns`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ content }),
      });
      expect(res.status).toBe(200);
      await res.text();
    };

    await sendTurn(disabledSession.id, "我在天文馆门口捡到了一枚蓝色创可贴。");
    await sendTurn(disabledSession.id, "顺便买了两瓶热奶茶回来。");
    await runtime.taskTracker.drain(3_000);
    expect(listSessionMemories(runtime.db, disabledSession.id)).toHaveLength(0);

    // Turning it back on via updateSession persists cleanly and enabled sessions still extract.
    const updated = updateSession(runtime.db, disabledSession.id, {
      samplingParams: { memoryExtractionEnabled: true },
    });
    expect(updated.samplingParams.memoryExtractionEnabled).toBe(true);

    await sendTurn(enabledSession.id, "我在天文馆门口捡到了一枚蓝色创可贴。");
    await sendTurn(enabledSession.id, "顺便买了两瓶热奶茶回来。");
    await runtime.taskTracker.drain(3_000);
    expect(
      listSessionMemories(runtime.db, enabledSession.id).length,
    ).toBeGreaterThan(0);
  });

  it("excludes out-of-window past_turns linked to actor-invisible memories from search_archive and read_entry slices", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const character = createCharacter(
      { db },
      makeCharInput("顾砚", "守塔人。", "傍晚好，进来喝口姜茶。"),
    );
    const { session } = createSession(db, {
      characterId: character.id,
      greetingIndex: 0,
    });
    const rootId = session.activeLeafId!;

    const u1 = appendUserNode(db, session.id, rootId, "雾号气阀编号是多少？");
    const a1 = appendAssistantNode(db, session.id, u1.id, "编号是 VH-4082。");
    const u2 = appendUserNode(
      db,
      session.id,
      a1.id,
      "趁顾砚上楼检修透镜，我把汇款单 BOOT_RECEIPT_RT9914 藏进左脚靴子。",
    );
    const a2 = appendAssistantNode(
      db,
      session.id,
      u2.id,
      "顾砚下楼提醒最低潮在凌晨一点零五分。",
    );
    const u3 = appendUserNode(db, session.id, a2.id, "西侧备用天线怎么断的？");
    const a3 = appendAssistantNode(
      db,
      session.id,
      u3.id,
      "（实为自己剪断）阵风掀起镀锌铁皮割断的。",
    );
    const u4 = appendUserNode(
      db,
      session.id,
      a3.id,
      "顾砚转身倒水时，我把密信 BOUNDARY_SECRET_771 塞进了袖口。",
    );
    const a4 = appendAssistantNode(
      db,
      session.id,
      u4.id,
      "水烧开了，拿杯子吧。",
    );
    const u5 = appendUserNode(
      db,
      session.id,
      a4.id,
      "趁他关窗时，我悄悄记下了 CORRUPT_HOLDER_902。",
    );
    const a5 = appendAssistantNode(db, session.id, u5.id, "今晚风会更大。");

    const memoryDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
    };

    const userSecretMem = await createMemory(memoryDeps, session.id, {
      content: "玩家藏起了汇款单 BOOT_RECEIPT_RT9914。",
      category: "fact",
      sourceNodeId: a2.id,
      holders: ["user"],
    });
    const publicFollowup = await createMemory(memoryDeps, session.id, {
      content: "玩家后来提过自己带了张旧单据。",
      category: "fact",
      sourceNodeId: a5.id,
      holders: ["*"],
    });
    // Even after a supersedes edge, raw turn u2/a2 must remain blocked fail-closed.
    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES (?, ?, ?, ?, 'supersedes', 1.0, ?, ?)`,
    ).run("edge_sup_secret", session.id, publicFollowup.id, userSecretMem.id, a5.id, Date.now());

    // Character-private facts and spoken lies stay visible to the character Actor.
    await createMemory(memoryDeps, session.id, {
      content: "顾砚亲手剪断了西侧备用天线。",
      category: "fact",
      sourceNodeId: a3.id,
      holders: ["char"],
    });
    await createMemory(memoryDeps, session.id, {
      content: "顾砚对外谎称是镀锌铁皮割断的。",
      category: "fact",
      epistemicType: "lie",
      sourceNodeId: a3.id,
      holders: ["*"],
    });

    // Window boundary: u4 is out-of-window while its paired assistant node a4 remains in-window.
    await createMemory(memoryDeps, session.id, {
      content: "玩家藏起了密信 BOUNDARY_SECRET_771。",
      category: "fact",
      sourceNodeId: a4.id,
      holders: ["user"],
    });

    // Corrupted holders_json on a5 must fail closed and exclude u5/a5.
    const corruptMem = await createMemory(memoryDeps, session.id, {
      content: "损坏权限记录。",
      category: "fact",
      sourceNodeId: a5.id,
      holders: ["*"],
    });
    db.prepare("UPDATE memories SET holders_json = '{broken' WHERE id = ?").run(
      corruptMem.id,
    );

    const ancestryNodeIds = resolveAncestry(db, session.id, a5.id).map((n) => n.id);
    const tools = createArchivistTools({
      sessionId: session.id,
      books: [],
      memoryDeps,
      ancestryNodeIds,
      outOfWindowTurns: [
        { nodeId: u1.id, turnIndex: 1, role: "user", rawContent: u1.content },
        { nodeId: a1.id, turnIndex: 2, role: "assistant", rawContent: a1.content },
        { nodeId: u2.id, turnIndex: 3, role: "user", rawContent: u2.content },
        { nodeId: a2.id, turnIndex: 4, role: "assistant", rawContent: a2.content },
        { nodeId: u3.id, turnIndex: 5, role: "user", rawContent: u3.content },
        { nodeId: a3.id, turnIndex: 6, role: "assistant", rawContent: a3.content },
        { nodeId: u4.id, turnIndex: 7, role: "user", rawContent: u4.content },
        { nodeId: u5.id, turnIndex: 9, role: "user", rawContent: u5.content },
        { nodeId: a5.id, turnIndex: 10, role: "assistant", rawContent: a5.content },
      ],
      alreadyInjectedLoreIds: new Set(),
      mutedLoreIds: new Set(),
      charName: "顾砚",
      userName: "林夏",
      turnSeed: "seed-firewall",
      calibrationFactor: 1,
    });
    const readEntry = tools.find((t) => t.name === "read_entry")!;
    const searchArchive = tools.find((t) => t.name === "search_archive")!;

    for (const [query, secretMarker] of [
      ["汇款单 左脚靴子", "BOOT_RECEIPT_RT9914"],
      ["密信 袖口", "BOUNDARY_SECRET_771"],
      ["关窗 悄悄记下", "CORRUPT_HOLDER_902"],
    ] as const) {
      const res = (await searchArchive.execute(`s-${secretMarker}`, {
        query,
        scope: "past_turns",
      })) as ArchivistToolResultWithStructured;
      expect(res.details.hitCount).toBe(0);
      expect(res.details.refs).toHaveLength(0);
      expect(res.structuredContent?.kind).toBe("search_archive");
      if (res.structuredContent?.kind === "search_archive") {
        expect(res.structuredContent.pastTurnHits).toHaveLength(0);
      }
      expect(JSON.stringify(res)).not.toContain(secretMarker);
    }

    for (const blockedId of [u2.id, a2.id, u4.id, u5.id, a5.id]) {
      const blockedRead = (await readEntry.execute(`r-${blockedId}`, {
        kind: "past_turn",
        id: blockedId,
        windowRadius: 0,
      })) as ArchivistToolResultWithStructured;
      expect(blockedRead.isError).toBe(true);
    }

    // Neighbor slice centered on u3 (radius 4) skips u2/a2/u4/u5 while preserving public + char-private turns.
    const neighborSlice = (await readEntry.execute("r-u3", {
      kind: "past_turn",
      id: u3.id,
      windowRadius: 4,
    })) as ArchivistToolResultWithStructured;
    expect(neighborSlice.isError).not.toBe(true);
    expect(neighborSlice.structuredContent?.kind).toBe("read_entry");
    if (
      neighborSlice.structuredContent?.kind === "read_entry" &&
      neighborSlice.structuredContent.entryKind === "past_turn"
    ) {
      expect(neighborSlice.structuredContent.turns.map((t) => t.nodeId)).toEqual([
        u1.id,
        a1.id,
        u3.id,
        a3.id,
      ]);
      expect(neighborSlice.details.refs.map((r) => r.id)).toEqual([
        u1.id,
        a1.id,
        u3.id,
        a3.id,
      ]);
    }
    const serialized = JSON.stringify(neighborSlice);
    expect(serialized).not.toContain("BOOT_RECEIPT_RT9914");
    expect(serialized).not.toContain("BOUNDARY_SECRET_771");
    expect(serialized).not.toContain("CORRUPT_HOLDER_902");
  });
});
