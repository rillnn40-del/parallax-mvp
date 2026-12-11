import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { StreamFn } from "@earendil-works/pi-agent-core";
import {
  type AssistantMessage,
  type Context,
  type Model,
  type Api,
  createAssistantMessageEventStream,
} from "@earendil-works/pi-ai";
import type { MessageNodeDto } from "@parallax/shared";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { createCharacter, getCharacterById } from "../characters/service.ts";
import {
  buildEnrichedLorebookIndex,
  buildLoreEntryRefMap,
  findLowCompressionAutoBookIds,
  formatStaticEnrichedCatalog,
  loadEnrichedLoreIndex,
  saveEnrichedLoreIndex,
  searchEnrichedLorebookIndex,
} from "../lorebooks/enriched-index.ts";
import {
  createLorebook,
  createLorebookEntry,
  listLorebooks,
  updateLorebookEntry,
} from "../lorebooks/service.ts";
import { type MemoryServiceDeps, createMemory } from "../memory/service.ts";
import { buildGoldenPrompt } from "../prompts/golden-prompt.ts";
import {
  type ProviderSecretRecord,
  ensureProviderBaseline,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendToAssistantNode,
  appendUserNode,
  createSession,
  deleteMessageNode,
  getMessageNode,
  getSessionDetail,
  updateSession,
} from "../sessions/service.ts";
import {
  buildStaticRetrievalContextForSession,
  buildStaticRetrievalInstruction,
  collectActiveToolReadLoreIds,
  createMainActorRetrievalTools,
  createRetrievalConvertToLlm,
  createRetrievalTransformContext,
  createToolBudgetGuards,
  createTurnRetrievalSession,
  expandHistoryWithNativeToolExchanges,
  isToolsUnsupportedError,
  resolveToolRetrievalConfig,
} from "./tool-retrieval.ts";
import { type PromptCompilerFn, type RuntimeSessionStore, TurnRunner } from "./turn-runner.ts";

const openDbs: SqliteDb[] = [];
const tempDirs: string[] = [];
const runtimes: Array<{ shutdown: () => Promise<void> }> = [];

afterEach(async () => {
  while (runtimes.length > 0) {
    await runtimes.pop()!.shutdown();
  }
  while (openDbs.length > 0) {
    closeDatabase(openDbs.pop()!);
  }
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

function makeTempIndexPath(): string {
  const dir = mkdtempSync(join(tmpdir(), "parallax-enriched-test-"));
  tempDirs.push(dir);
  return join(dir, "lore-enriched-index.json");
}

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

function makeEntryInput(
  name: string,
  keys: string[],
  content: string,
  insertionOrder = 10,
) {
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
    insertionOrder,
    position: "after_char" as const,
    depth: null,
    sticky: 0,
  };
}

const TEST_PROVIDER: ProviderSecretRecord = {
  id: "prov_test_openai",
  name: "Test OpenAI",
  kind: "openai-compatible",
  baseUrl: "https://api.example.test/v1",
  apiKey: "sk-test-secret-do-not-leak",
  defaultModel: "test-reasoning-1",
  useOutboundProxy: false,
  isBuiltin: false,
};

const EMPTY_USAGE = {
  input: 120,
  output: 24,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 144,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function makeTestModel(): Model<Api> {
  return {
    id: "test-reasoning-1",
    name: "test-reasoning-1",
    api: "openai-completions",
    provider: "openai",
    baseUrl: "https://api.example.test/v1",
    reasoning: true,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 65_536,
    maxTokens: 2_048,
  };
}

function makeBookInput(name: string, characterId: string | null) {
  return {
    name,
    description: "",
    characterId,
    scanDepth: 6,
    tokenBudget: 4096,
    recursiveScanning: false,
    enabled: true,
    staticPrefixMode: "never" as const,
  };
}

describe("offline enriched lorebook index", () => {
  it("builds, persists atomically, reuses unchanged hashes, invalidates on edit/force, formats deterministic catalog, and scores cosine/alias hits", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const book = createLorebook(db, makeBookInput("月影档案", null));
    const entryA = createLorebookEntry(
      db,
      book.id,
      makeEntryInput(
        "林青禾",
        ["青禾"],
        "原 SOLSTICE 键盘手，深蓝长发，常在雨夜车站独自弹奏雨夜小奏鸣曲。",
        1,
      ),
    );
    const entryB = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("青崖中学", ["青崖"], "历史悠久的中学天文社所在。", 2),
    );
    const loadedBook = listLorebooks(db)[0]!;

    let llmCalls = 0;
    // Reject batch size > 1 with HTTP 400 to verify adaptive batch halving in requestEmbeddingsBatch.
    const fakeEmbedFetch: typeof fetch = async (_url, init) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { input: string[] };
      if (body.input.length > 1) {
        return new Response(JSON.stringify({ error: "batch size exceeded" }), {
          status: 400,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          data: body.input.map((text, index) => ({
            index,
            embedding: text.includes("Nocturne") ? [1, 0] : [0, 1],
          })),
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const publicLookup = async () => [{ address: "93.184.216.34", family: 4 }];
    const first = await buildEnrichedLorebookIndex(
      {
        textProvider: { provider: TEST_PROVIDER, modelId: "idx-mini" },
        embeddingProvider: { provider: TEST_PROVIDER, modelId: "emb-1" },
        fetchImpl: fakeEmbedFetch,
        lookupFn: publicLookup,
        completeText: async (req) => {
          llmCalls += 1;
          const isPrimary = req.userPrompt.includes("林青禾");
          return {
            text: JSON.stringify(
              isPrimary
                ? {
                    aliases: ["Qinghe Lin", "Nocturne", "阿禾"],
                    summary: "蓝发编发键盘手，常在雨夜车站弹琴",
                  }
                : {
                    aliases: ["Qingya"],
                    summary: "拥有天文社的中学",
                  },
            ),
            stopReason: "stop",
            responseFormat: "json_object",
            aborted: false,
          };
        },
      },
      { book: loadedBook },
    );

    expect(first.total).toBe(2);
    expect(first.enriched).toBe(2);
    expect(first.reused).toBe(0);
    expect(first.embedded).toBe(2);
    expect(llmCalls).toBe(2);

    const indexPath = makeTempIndexPath();
    saveEnrichedLoreIndex(indexPath, first.index);
    const reloaded = loadEnrichedLoreIndex(indexPath);

    const second = await buildEnrichedLorebookIndex(
      {
        textProvider: { provider: TEST_PROVIDER, modelId: "idx-mini" },
        embeddingProvider: { provider: TEST_PROVIDER, modelId: "emb-1" },
        fetchImpl: fakeEmbedFetch,
        lookupFn: publicLookup,
        completeText: async () => {
          llmCalls += 1;
          throw new Error("should reuse cached entries");
        },
      },
      { book: loadedBook, existingIndex: reloaded },
    );
    expect(second.reused).toBe(2);
    expect(second.enriched).toBe(0);

    // Gateways that shard multi-item requests and reset `index` to 0 per shard must split and re-request cleanly.
    const shardResetBatchSizes: number[] = [];
    const shardResetEmbedFetch: typeof fetch = async (_url, init) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { input: string[] };
      shardResetBatchSizes.push(body.input.length);
      return new Response(
        JSON.stringify({
          data: body.input.map((text) => ({
            index: 0,
            embedding: text.includes("Nocturne") ? [1, 0, 0] : [0, 1, 0],
          })),
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };
    const reembedded = await buildEnrichedLorebookIndex(
      {
        textProvider: { provider: TEST_PROVIDER, modelId: "idx-mini" },
        embeddingProvider: { provider: TEST_PROVIDER, modelId: "emb-2" },
        fetchImpl: shardResetEmbedFetch,
        lookupFn: publicLookup,
        completeText: async () => {
          llmCalls += 1;
          throw new Error("should reuse cached entries when only embedding model changes");
        },
      },
      { book: loadedBook, existingIndex: reloaded },
    );
    expect(reembedded.reused).toBe(2);
    expect(reembedded.enriched).toBe(0);
    expect(reembedded.embedded).toBe(2);
    expect(shardResetBatchSizes).toEqual([2, 1, 1]);

    updateLorebookEntry(db, entryB.id, { content: "新增屋顶花坛与旧钢琴室设定。" });
    const updatedBook = listLorebooks(db)[0]!;
    const third = await buildEnrichedLorebookIndex(
      {
        textProvider: { provider: TEST_PROVIDER, modelId: "idx-mini" },
        embeddingProvider: null,
        completeText: async () => {
          llmCalls += 1;
          return {
            text: JSON.stringify({ aliases: ["青崖中学"], summary: "含屋顶花坛与旧钢琴室" }),
            stopReason: "stop",
            responseFormat: "json_object",
            aborted: false,
          };
        },
      },
      { book: updatedBook, existingIndex: reloaded },
    );
    expect(third.reused).toBe(1);
    expect(third.enriched).toBe(1);

    const catalog = formatStaticEnrichedCatalog([updatedBook], third.index, {
      maxEntries: 1,
    });
    expect(catalog.totalDynamicEntries).toBe(2);
    expect(catalog.listedCount).toBe(1);
    expect(catalog.truncated).toBe(true);
    expect(catalog.text).toContain("- L01 |");
    expect(catalog.text).not.toContain(entryA.id);
    expect(catalog.text).toContain("Nocturne");
    expect(catalog.manifestText).toContain("2 条；示例词条：");

    const taggedBook = {
      ...updatedBook,
      id: "lbk_tagged_manifest",
      name: "园区设定",
      entries: [
        { ...updatedBook.entries[0]!, id: "e_d1", name: "[饮品] 焙茶生椰厚乳" },
        { ...updatedBook.entries[1]!, id: "e_d2", name: "[饮品] 桂花拿铁" },
        { ...updatedBook.entries[0]!, id: "e_p1", name: "港式｜鸳鸯" },
      ],
    };
    const taggedCatalog = formatStaticEnrichedCatalog([taggedBook], {
      schemaVersion: 1,
      entries: {},
    });
    expect(taggedCatalog.manifestText).toContain("园区设定（3 条；涵盖主题：饮品、港式）");
    const hybridInstruction = buildStaticRetrievalInstruction({
      config: resolveToolRetrievalConfig({ toolRetrievalArm: "rewritten_hybrid" }),
      catalogText: "",
      manifestText: taggedCatalog.manifestText,
      catalogTruncated: false,
      totalDynamicEntries: taggedCatalog.totalDynamicEntries,
      hasArchiveHistory: true,
    });
    expect(hybridInstruction).toContain("<lorebook_manifest>");
    expect(hybridInstruction).toContain("涵盖主题：饮品、港式");
    expect(hybridInstruction).toContain("用空格分隔多个关键词");

    // Muting L01 keeps L02's assigned short code pinned (zero renumbering drift).
    const afterMuteCatalog = formatStaticEnrichedCatalog([updatedBook], third.index, {
      mutedIds: new Set([entryA.id]),
    });
    expect(afterMuteCatalog.text).toContain("- L02 |");
    expect(afterMuteCatalog.text).not.toContain("- L01 |");

    const hits = searchEnrichedLorebookIndex(
      [updatedBook],
      third.index,
      "那个叫 Nocturne 的蓝发少女",
      { model: "emb-1", vector: Float32Array.from([1, 0]) },
      { limit: 3 },
    );
    expect(hits[0]?.entry.id).toBe(entryA.id);

    // Character-bound books sort ahead of global books even with a lexically larger book ID.
    const globalEarlier = { ...updatedBook, id: "lbk_000_global", characterId: null };
    const charLater = {
      ...updatedBook,
      id: "lbk_999_char",
      characterId: "char_1",
      entries: [
        { ...updatedBook.entries[0]!, id: "lbe_char_only", lorebookId: "lbk_999_char" },
      ],
    };
    const orderedRefs = buildLoreEntryRefMap([globalEarlier, charLater]);
    expect(orderedRefs.codeByEntryId.get("lbe_char_only")).toBe("L01");

    // Low-compression short-entry `auto` books qualify for static promotion; `never` books do not.
    const autoShort = { ...updatedBook, id: "lbk_auto_short", staticPrefixMode: "auto" as const };
    const neverShort = { ...updatedBook, id: "lbk_never_short", staticPrefixMode: "never" as const };
    const autoLong = {
      ...updatedBook,
      id: "lbk_auto_long",
      staticPrefixMode: "auto" as const,
      entries: [
        {
          ...updatedBook.entries[0]!,
          id: "lbe_long",
          lorebookId: "lbk_auto_long",
          content: "详细世界观历史设定正文段落。".repeat(40),
        },
      ],
    };
    const lowComp = findLowCompressionAutoBookIds([autoShort, neverShort, autoLong], third.index, {
      estimateRawTokens: (text) => text.length,
    });
    expect(lowComp.has("lbk_auto_short")).toBe(true);
    expect(lowComp.has("lbk_never_short")).toBe(false);
    expect(lowComp.has("lbk_auto_long")).toBe(false);

    // Tool arms default to complementary ST keyword direct injection unless explicitly turned off.
    expect(resolveToolRetrievalConfig({ toolRetrievalArm: "catalog_plus_search" }).includeStKeywords).toBe(true);
    expect(resolveToolRetrievalConfig({ toolRetrievalArm: "catalog_plus_search", toolIncludeStKeywords: false }).includeStKeywords).toBe(false);
  });
});

describe("Pi-native main-actor retrieval tools and replay helpers", () => {
  it("exposes per-arm tool sets, returns full expanded body in read_entry.content, merges past_turns cleanly, enforces actor firewall & budget guards", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const character = createCharacter(
      { db },
      makeCharInput("许知微", "寡言的吉他手。", "嗯。"),
    );
    const { session } = createSession(db, {
      characterId: character.id,
      title: "工具单测",
      greetingIndex: 0,
    });
    const u1 = appendUserNode(db, session.id, session.activeLeafId, "关于那把七弦吉他");
    const longTail = "TAIL_SECRET_MARKER_FULL_PROSE_42";
    const fullBody = `{{char}}在地下练习室保存着定制七弦木吉他，${"琴身带有细密木纹与旧日演出贴纸。".repeat(12)}${longTail}`;

    const book = createLorebook(db, makeBookInput("乐器档案", character.id));
    const guitarEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("七弦吉他", ["吉他"], fullBody, 1),
    );
    const books = listLorebooks(db, character.id);
    const memoryDeps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
      forceDisableVec: true,
    };

    await createMemory(memoryDeps, session.id, {
      category: "fact",
      content: "玩家暗中准备了银色灯塔徽章作为生日惊喜。",
      salience: 1,
      epistemicType: "fact",
      holders: ["user"],
      isGlobal: true,
    });

    const enriched = await buildEnrichedLorebookIndex(
      { textProvider: null, embeddingProvider: null },
      { book: books[0]!, charName: "许知微" },
    );

    const catalogOnlyTools = createMainActorRetrievalTools({
      config: resolveToolRetrievalConfig({ toolRetrievalArm: "catalog_read" }),
      sessionId: session.id,
      books,
      enrichedIndex: enriched.index,
      memoryDeps,
      ancestryNodeIds: [u1.id],
      outOfWindowTurns: [],
      alreadyInjectedLoreIds: new Set(),
      mutedLoreIds: new Set(),
      charName: "许知微",
      userName: "林溯",
      turnSeed: "seed:1",
      calibrationFactor: 1,
    });
    expect(catalogOnlyTools.map((t) => t.name)).toEqual(["read_entry"]);

    // Resolves short codes (case-insensitive / unpadded), exact unique titles, and canonical IDs.
    for (const ref of ["L01", "l1", "七弦吉他", guitarEntry.id]) {
      const readResult = await catalogOnlyTools[0]!.execute(`call_read_${ref}`, {
        kind: "lorebook",
        id: ref,
      });
      const readText = readResult.content
        .filter((b): b is { type: "text"; text: string } => b.type === "text")
        .map((b) => b.text)
        .join("\n");
      expect(readText).toContain("# 七弦吉他 (L01)");
      expect(readText).toContain("许知微在地下练习室");
      expect(readText).toContain(longTail);
    }

    const comboTools = createMainActorRetrievalTools({
      config: resolveToolRetrievalConfig({
        toolRetrievalArm: "catalog_plus_search",
      }),
      sessionId: session.id,
      books,
      enrichedIndex: enriched.index,
      memoryDeps,
      ancestryNodeIds: [u1.id],
      outOfWindowTurns: [
        {
          nodeId: "node_old_9",
          turnIndex: 1,
          role: "user",
          rawContent: "上周我们在银色灯塔徽章摊位前避过一阵雷雨。",
        },
      ],
      persistentOrOutOfWindowMemoryCount: 1,
      alreadyInjectedLoreIds: new Set(),
      mutedLoreIds: new Set(),
      charName: "许知微",
      userName: "林溯",
      turnSeed: "seed:1",
      calibrationFactor: 1,
    });
    expect(comboTools.map((t) => t.name)).toEqual([
      "read_entry",
      "search_archive",
    ]);

    const searchResult = await comboTools[1]!.execute("call_search_1", {
      query: "银色灯塔徽章",
      scope: "all",
      limit: 4,
    });
    const searchText = searchResult.content
      .filter((b): b is { type: "text"; text: string } => b.type === "text")
      .map((b) => b.text)
      .join("\n");
    expect(searchText).toContain("node_old_9");
    expect(searchText).not.toContain("生日惊喜");
    expect(searchText).not.toContain("未找到与该查询匹配的相关条目");

    const makeDummyCtx = (name: string) =>
      ({
        assistantMessage: {
          role: "assistant",
          content: [],
          api: "openai-completions",
          provider: "openai",
          model: "test-reasoning-1",
          usage: EMPTY_USAGE,
          stopReason: "toolUse",
          timestamp: 0,
        },
        toolCall: { type: "toolCall", id: "c1", name, arguments: {} },
        args: {},
        context: { messages: [] },
      }) satisfies Parameters<typeof guards.beforeToolCall>[0];
    const guards = createToolBudgetGuards({ maxRounds: 2, maxSearchCalls: 2, maxReadCalls: 1 });
    expect(await guards.beforeToolCall(makeDummyCtx("search_archive"))).toBeUndefined();
    expect(await guards.beforeToolCall(makeDummyCtx("search_archive"))).toBeUndefined();
    expect((await guards.beforeToolCall(makeDummyCtx("search_archive")))?.block).toBe(true);
    expect(guards.isBudgetExhausted()).toBe(false);
    expect(await guards.beforeToolCall(makeDummyCtx("read_entry"))).toBeUndefined();
    expect((await guards.beforeToolCall(makeDummyCtx("read_entry")))?.block).toBe(true);
    expect(guards.isBudgetExhausted()).toBe(true);
    expect(guards.onTurnComplete(true)).toBe(false);
    expect(guards.shouldStripTools()).toBe(false);
    expect(guards.onTurnComplete(true)).toBe(false);
    expect(guards.shouldStripTools()).toBe(false);
    expect(guards.onTurnComplete(true)).toBe(false);
    expect(guards.shouldStripTools()).toBe(true);
    expect(guards.onTurnComplete(true)).toBe(true);
  });

  it("folds muted and stale historical tool results in transformContext while flattening on downgrade in convertToLlm", async () => {
    const model = makeTestModel();
    const history: Array<{
      role: "user" | "assistant";
      content: string;
      sourceNodeIds?: string[];
    }> = [
      { role: "user", content: "old q" },
      { role: "assistant", content: "old a", sourceNodeIds: ["a_old"] },
    ];
    for (let i = 0; i < 14; i += 1) {
      history.push({ role: "user", content: `u${String(i)}` });
      history.push({ role: "assistant", content: `a${String(i)}` });
    }
    history.push({ role: "user", content: "mid q" });
    history.push({ role: "assistant", content: "mid a", sourceNodeIds: ["a_muted"] });
    history.push({ role: "user", content: "fresh q" });
    history.push({ role: "assistant", content: "fresh a", sourceNodeIds: ["a_fresh"] });

    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    const char = createCharacter({ db }, makeCharInput("琉璃", "守夜人", "你好"));
    const { session } = createSession(db, { characterId: char.id, greetingIndex: 0 });
    const persistToolNode = (callId: string, entryId: string, text: string) =>
      appendAssistantNode(db, session.id, session.activeLeafId, callId, {
        toolExchanges: [
          {
            api: model.api,
            provider: model.provider,
            model: model.id,
            timestamp: 100,
            toolCalls: [
              {
                id: callId,
                name: "read_entry",
                arguments: { kind: "lorebook", id: entryId },
                thoughtSignature: `sig_${callId}`,
              },
            ],
            toolResults: [
              {
                toolCallId: callId,
                toolName: "read_entry",
                text,
                entryIds: [entryId],
                timestamp: 101,
              },
            ],
          },
        ],
      });
    const nOld = persistToolNode("c_old", "e_old", "STALE_BODY");
    const nMuted = persistToolNode("c_muted", "e_muted", "MUTED_BODY");
    const nFresh = persistToolNode("c_fresh", "e_fresh", "FRESH_BODY");

    const modelHistory = history.map((item) => {
      if (item.sourceNodeIds?.[0] === "a_old") {
        return { ...item, sourceNodeIds: [nOld.id] };
      }
      if (item.sourceNodeIds?.[0] === "a_muted") {
        return { ...item, sourceNodeIds: [nMuted.id] };
      }
      if (item.sourceNodeIds?.[0] === "a_fresh") {
        return { ...item, sourceNodeIds: [nFresh.id] };
      }
      return item;
    });

    const expanded = expandHistoryWithNativeToolExchanges({
      history: modelHistory,
      ancestry: [nOld, nMuted, nFresh],
      currentModel: model,
    });
    const transform = createRetrievalTransformContext({
      mutedLoreIds: new Set(["e_muted"]),
      toolResultMeta: expanded.toolResultMeta,
      maxFreshnessTurns: 12,
    });
    const transformed = await transform(expanded.messages);
    const toolTexts = new Map(
      transformed
        .filter((m) => m.role === "toolResult")
        .map((m) => [
          m.toolCallId,
          m.content
            .filter((b): b is { type: "text"; text: string } => b.type === "text")
            .map((b) => b.text)
            .join(""),
        ]),
    );
    expect(toolTexts.get("c_old")).toContain("已折叠");
    expect(toolTexts.get("c_muted")).toBe("[已静音条目，正文已省略]");
    expect(toolTexts.get("c_fresh")).toBe("FRESH_BODY");

    let flatten = false;
    const convert = createRetrievalConvertToLlm({
      shouldFlattenTools: () => flatten,
    });
    const nativeOut = await convert(transformed);
    expect(nativeOut.some((m) => m.role === "toolResult")).toBe(true);
    flatten = true;
    const flattened = await convert(transformed);
    expect(flattened.some((m) => m.role === "toolResult")).toBe(false);
    expect(
      flattened.some(
        (m) =>
          m.role === "user" &&
          typeof m.content === "string" &&
          m.content.includes("[历史查阅参考]") &&
          m.content.includes("FRESH_BODY"),
      ),
    ).toBe(true);

    expect(isToolsUnsupportedError(400, "tools are not supported")).toBe(true);
    expect(isToolsUnsupportedError(500, "tools are not supported")).toBe(false);
    expect(isToolsUnsupportedError(null, "422 model does not support tools")).toBe(true);
  });

  it("folds stale historical toolResults in fixed 4-turn blocks to preserve consecutive-turn KV prompt prefixes", async () => {
    const model: Model<Api> = {
      id: "test-chat",
      name: "Test Chat",
      api: "openai-completions",
      provider: "test",
      baseUrl: "https://api.example.com/v1",
      reasoning: false,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 128_000,
      maxTokens: 4096,
    };

    const ancestry: MessageNodeDto[] = [];
    const history: Array<{
      readonly role: "user" | "assistant";
      readonly content: string;
      readonly sourceNodeIds: readonly string[];
    }> = [];

    let prevSerialized: string[] | null = null;
    let longHorizonTurns = 0;
    let longHorizonPrefixHits = 0;
    let prevFolded = 0;
    let foldEvents = 0;

    for (let turn = 1; turn <= 24; turn += 1) {
      const uId = `u_${String(turn)}`;
      const aId = `a_${String(turn)}`;
      const hasTool = turn % 2 === 1;
      const uNode: MessageNodeDto = {
        id: uId,
        sessionId: "sess_kv",
        parentId: ancestry.at(-1)?.id ?? null,
        role: "user",
        content: `问题 ${String(turn)}`,
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: [uId],
        greetingIndex: null,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: turn * 1000,
        updatedAtMs: turn * 1000,
      };
      const aNode: MessageNodeDto = {
        id: aId,
        sessionId: "sess_kv",
        parentId: uId,
        role: "assistant",
        content: `回答 ${String(turn)}`,
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: [aId],
        greetingIndex: null,
        starred: false,
        metadata: hasTool
          ? {
              toolExchanges: [
                {
                  api: model.api,
                  provider: model.provider,
                  model: model.id,
                  timestamp: turn * 1000 + 10,
                  toolCalls: [
                    {
                      id: `call_${String(turn)}`,
                      name: "read_entry",
                      arguments: { kind: "lorebook", id: `lore_${String(turn)}` },
                    },
                  ],
                  toolResults: [
                    {
                      toolCallId: `call_${String(turn)}`,
                      toolName: "read_entry",
                      text: `正文_${String(turn)}`,
                      entryIds: [`lore_${String(turn)}`],
                      timestamp: turn * 1000 + 20,
                    },
                  ],
                },
              ],
            }
          : {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: turn * 1000 + 30,
        updatedAtMs: turn * 1000 + 30,
      };

      if (history.length > 0) {
        const expanded = expandHistoryWithNativeToolExchanges({
          history,
          ancestry,
          currentModel: model,
          now: 100_000,
        });
        const transform = createRetrievalTransformContext({
          mutedLoreIds: new Set(),
          toolResultMeta: expanded.toolResultMeta,
          maxFreshnessTurns: 12,
        });
        const transformed = await transform(expanded.messages);
        const activeIdsFromAncestry = collectActiveToolReadLoreIds(ancestry, 12);

        const unfoldedLoreIds = new Set<string>();
        let foldedCount = 0;
        for (const msg of transformed) {
          if (msg.role !== "toolResult") {
            continue;
          }
          const txt = msg.content
            .filter((b): b is { type: "text"; text: string } => b.type === "text")
            .map((b) => b.text)
            .join("");
          if (txt.includes("已折叠")) {
            foldedCount += 1;
          } else {
            const meta = expanded.toolResultMeta.get(msg.toolCallId);
            for (const id of meta?.entryIds ?? []) {
              unfoldedLoreIds.add(id);
            }
          }
        }
        // Unfolded set must stay in exact lockstep with `collectActiveToolReadLoreIds`.
        expect(Array.from(activeIdsFromAncestry).sort()).toEqual(
          Array.from(unfoldedLoreIds).sort(),
        );

        const serialized = transformed.map((m) =>
          JSON.stringify({
            role: m.role,
            toolCallId: m.role === "toolResult" ? m.toolCallId : undefined,
            content: m.content,
          }),
        );
        if (prevSerialized !== null && turn > 13) {
          longHorizonTurns += 1;
          if (prevSerialized.every((line, idx) => serialized[idx] === line)) {
            longHorizonPrefixHits += 1;
          }
          if (foldedCount > prevFolded) {
            foldEvents += 1;
          }
        }
        prevSerialized = serialized;
        prevFolded = foldedCount;
      }

      ancestry.push(uNode, aNode);
      history.push(
        { role: "user", content: uNode.content, sourceNodeIds: [uId] },
        { role: "assistant", content: aNode.content, sourceNodeIds: [aId] },
      );
    }

    // With 4-turn block batching over 11 long-horizon turns (t = 14..24),
    // only 2 batch fold boundaries fire (at t = 18 and t = 22), preserving >= 75% KV prefix hits.
    expect(foldEvents).toBeLessThanOrEqual(2);
    expect(longHorizonPrefixHits / longHorizonTurns).toBeGreaterThanOrEqual(0.75);
  });
});

describe("TurnRunner native tool persistence, muted replay, Fail-Open retry, and enrich-index route", () => {
  it("persists thoughtSignature & trace, scrubs muted tool body on turn 2, and downgrades once on 400 tools_unsupported", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    ensureProviderBaseline(db, true);

    const character = createCharacter(
      { db },
      makeCharInput("星野琉璃", "安静的天文台守夜人。", "晚安。"),
    );
    const book = createLorebook(db, makeBookInput("天文台秘档", character.id));
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput(
        "赤铜星盘",
        ["星盘"],
        "赤铜星盘是一具流传自百年前海岸旧港的天文测绘仪，外框以暗色黄铜与松木匣仔细包裹，平时收在北侧穹顶的隐蔽暗格深处，背面刻着旧观测站编号 OBS-99。",
        1,
      ),
    );
    createLorebookEntry(
      db,
      book.id,
      makeEntryInput(
        "旧港灯塔",
        ["灯塔"],
        "旧港防波堤尽头的白色石砌灯塔，每逢大雾夜晚会以三短一长节奏鸣响雾号。",
        2,
      ),
    );
    const { session } = createSession(db, {
      characterId: character.id,
      title: "星盘验证",
      greetingIndex: 0,
    });
    updateSession(db, session.id, {
      expectedVersion: session.version,
      samplingParams: {
        toolRetrievalArm: "catalog_read",
        toolIncludeStKeywords: false,
        memoryExtractionEnabled: false,
      },
    });

    const memoryDeps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
    };
    const goldenDeps = { db, memoryDeps };
    const compiler: PromptCompilerFn = async (args) => {
      const ctx = buildStaticRetrievalContextForSession({
        db,
        session: args.session,
        character: args.character,
        persona: args.persona,
        modelContextWindow: args.modelContextWindow,
      });
      const out = await buildGoldenPrompt(goldenDeps, {
        ...args,
        skipDynamicStLore: ctx ? !ctx.config.includeStKeywords : false,
        staticRetrievalBlock: ctx?.staticRetrievalBlock,
      });
      return {
        ...out.compiled,
        outOfWindowNodeIds: out.outOfWindowNodeIds,
        injectedLoreIds: out.inspector.triggeredLorebookIds,
        injectedMemoryIds: out.inspector.injectedMemoryIds,
      };
    };
    const store: RuntimeSessionStore = {
      getSessionDetail: (id) => getSessionDetail(db, id),
      getCharacterById: (id) => getCharacterById(db, id),
      getPersonaById: () => null,
      appendUserNode: (sid, pid, content) => appendUserNode(db, sid, pid, content),
      appendAssistantNode: (sid, pid, content, metadata, greetingIndex) =>
        appendAssistantNode(db, sid, pid, content, metadata, greetingIndex),
      appendToAssistantNode: (sid, nid, delta, patch) =>
        appendToAssistantNode(db, sid, nid, delta, patch),
      getMessageNode: (sid, nid) => getMessageNode(db, sid, nid),
      deleteMessageNode: (sid, nid, opts) =>
        deleteMessageNode(db, sid, nid, undefined, opts),
    };

    const seenContexts: Context[] = [];
    let callIdx = 0;
    const streamFn: StreamFn = (model, context) => {
      seenContexts.push(context);
      const stream = createAssistantMessageEventStream();
      const idx = callIdx;
      callIdx += 1;
      queueMicrotask(() => {
        if (idx === 0) {
          const msg: AssistantMessage = {
            role: "assistant",
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: EMPTY_USAGE,
            stopReason: "toolUse",
            timestamp: Date.now(),
            content: [
              {
                type: "toolCall",
                id: "tc_astrolabe",
                name: "read_entry",
                arguments: { kind: "lorebook", id: "L01" },
                thoughtSignature: "sig_gemini_verbatim_123",
              },
            ],
          };
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "done", reason: "toolUse", message: msg });
          return;
        }
        if (idx === 1 || idx === 2) {
          const text = idx === 1 ? "她打开北侧暗格，取出了赤铜星盘。" : "夜空渐渐放晴了。";
          const msg: AssistantMessage = {
            role: "assistant",
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: EMPTY_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
            content: [{ type: "text", text }],
          };
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "text_start", contentIndex: 0, partial: msg });
          stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial: msg });
          stream.push({ type: "text_end", contentIndex: 0, content: text, partial: msg });
          stream.push({ type: "done", reason: "stop", message: msg });
          return;
        }
        if (idx === 3) {
          const errMsg: AssistantMessage = {
            role: "assistant",
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: EMPTY_USAGE,
            stopReason: "error",
            errorMessage: "400 Bad Request: tools are not supported for this model",
            timestamp: Date.now(),
            content: [],
          };
          stream.push({ type: "error", reason: "error", error: errMsg });
          return;
        }
        const fallbackText = "降级后仍按关键词找到了星盘线索。";
        const okMsg: AssistantMessage = {
          role: "assistant",
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: EMPTY_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
          content: [{ type: "text", text: fallbackText }],
        };
        stream.push({ type: "start", partial: okMsg });
        stream.push({ type: "text_start", contentIndex: 0, partial: okMsg });
        stream.push({ type: "text_delta", contentIndex: 0, delta: fallbackText, partial: okMsg });
        stream.push({ type: "text_end", contentIndex: 0, content: fallbackText, partial: okMsg });
        stream.push({ type: "done", reason: "stop", message: okMsg });
      });
      return stream;
    };

    const runner = new TurnRunner({
      store,
      resolveChatProvider: () => ({
        provider: TEST_PROVIDER,
        modelId: TEST_PROVIDER.defaultModel,
      }),
      promptCompiler: compiler,
      resolveRetrievalRuntime: (args) =>
        createTurnRetrievalSession({
          db,
          memoryDeps,
          session: args.session,
          character: args.character,
          persona: args.persona,
          ancestry: args.ancestry,
          outOfWindowNodeIds: args.compiled.outOfWindowNodeIds ?? [],
          alreadyInjectedLoreIds: args.compiled.injectedLoreIds ?? [],
          alreadyInjectedMemoryIds: args.compiled.injectedMemoryIds ?? [],
          mode: args.mode,
          targetModelId: args.targetModelId,
          modelContextWindow: args.modelContextWindow,
          compileFallbackPrompt: async (signal) => {
            const fb = await buildGoldenPrompt(goldenDeps, {
              session: args.session,
              character: args.character,
              persona: args.persona,
              ancestry: args.ancestry,
              mode: args.mode,
              targetModelId: args.targetModelId,
              modelContextWindow: args.modelContextWindow,
              skipDynamicStLore: false,
              staticRetrievalBlock: undefined,
              signal,
            });
            return fb.compiled;
          },
        }),
      streamFnOverride: streamFn,
    });

    const runTurn = async (content: string) => {
      const prepared = runner.prepareTurn(session.id, { content });
      const frames: unknown[] = [];
      try {
        await prepared.execute((f) => frames.push(f));
      } finally {
        prepared.release();
      }
      return frames;
    };

    // Turn 1: catalog_read skips dynamic ST body, triggers read_entry, persists thoughtSignature + trace.
    await runTurn("你能看看那个星盘吗？");
    const step0Sys = seenContexts[0]?.messages.find((m) => m.role === "system");
    expect(typeof step0Sys?.content === "string" && step0Sys.content.includes("<lorebook_catalog>")).toBe(true);
    expect(JSON.stringify(seenContexts[0]?.messages)).not.toContain("OBS-99");
    expect(JSON.stringify(seenContexts[1]?.messages)).toContain("OBS-99");

    const afterTurn1 = getSessionDetail(db, session.id);
    const assistant1 = afterTurn1.ancestry.at(-1)!;
    expect(assistant1.content).toContain("赤铜星盘");
    expect(assistant1.metadata.toolExchanges).toHaveLength(1);
    expect(assistant1.metadata.toolExchanges?.[0]?.toolCalls[0]?.thoughtSignature).toBe(
      "sig_gemini_verbatim_123",
    );
    expect(assistant1.metadata.retrievedTrace?.[0]?.toolName).toBe("read_entry");

    // Turn 2: mute entry -> replay keeps toolCall signature but replaces toolResult body with 1-line stub.
    updateSession(db, session.id, {
      expectedVersion: afterTurn1.session.version,
      samplingParams: { mutedLoreEntryIds: [entry.id] },
    });
    await runTurn("今晚风大吗？");
    const turn2Json = JSON.stringify(seenContexts[2]?.messages);
    expect(turn2Json).toContain("sig_gemini_verbatim_123");
    expect(turn2Json).toContain("[已静音条目，正文已省略]");
    expect(turn2Json).not.toContain("OBS-99");

    // Turn 3: unmute & simulate 400 tools_unsupported -> single-shot Fail-Open retry restores ST keyword injection.
    const afterTurn2 = getSessionDetail(db, session.id);
    updateSession(db, session.id, {
      expectedVersion: afterTurn2.session.version,
      samplingParams: { mutedLoreEntryIds: null },
    });
    await runTurn("再提一次星盘。");
    const extractAddedTools = (ctx: Context | undefined): string[] =>
      (ctx?.messages ?? []).flatMap((m) =>
        m.role === "system" && "toolsAdded" in m && Array.isArray(m.toolsAdded)
          ? m.toolsAdded.map((t: { name: string }) => t.name)
          : [],
      );
    expect(extractAddedTools(seenContexts[3])).toEqual(["read_entry"]);
    expect(extractAddedTools(seenContexts[4])).toEqual([]);
    expect(seenContexts[4]?.tools).toBeUndefined();
    expect(JSON.stringify(seenContexts[4]?.messages)).toContain("OBS-99");
    expect(getSessionDetail(db, session.id).ancestry.at(-1)?.metadata.toolExchanges).toBeUndefined();
    expect(resolveSlotProvider(db, "chat")).not.toBeNull();
  });

  it("serves POST /api/lorebooks/:id/enrich-index with strict validation and no filesystem path disclosure", async () => {
    const indexPath = makeTempIndexPath();
    const rt = createServerRuntime({ enrichedLoreIndexPath: indexPath });
    runtimes.push(rt);

    const createRes = await rt.app.request("/api/lorebooks", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: "设定集" }),
    });
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as { id: string };

    await rt.app.request(`/api/lorebooks/${created.id}/entries`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(makeEntryInput("白银之钥", ["钥匙"], "开启地下档案室的古老钥匙。")),
    });

    const badBodyRes = await rt.app.request(`/api/lorebooks/${created.id}/enrich-index`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ unknownFlag: true }),
    });
    expect(badBodyRes.status).toBe(400);

    const missingRes = await rt.app.request("/api/lorebooks/lbk_missing/enrich-index", {
      method: "POST",
    });
    expect(missingRes.status).toBe(404);

    const okRes = await rt.app.request(`/api/lorebooks/${created.id}/enrich-index`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ includeEmbeddings: false }),
    });
    expect(okRes.status).toBe(200);
    const okText = await okRes.text();
    expect(okText).not.toContain(indexPath);
    expect(JSON.parse(okText)).toMatchObject({
      lorebookId: created.id,
      total: 1,
      enriched: 1,
      reused: 0,
      failed: 0,
      indexModel: "heuristic-v1",
    });

    const memOnlyRt = createServerRuntime();
    runtimes.push(memOnlyRt);
    const missingOnMemRes = await memOnlyRt.app.request("/api/lorebooks/any/enrich-index", {
      method: "POST",
    });
    expect(missingOnMemRes.status).toBe(404);
  });

  it("collectActiveToolReadLoreIds skips errors, past_turn reads, and entries older than maxFreshnessTurns, and excludes fresh reads from ST dynamic lore", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    const char = createCharacter({ db }, makeCharInput("青禾", "测试角色。", "开始吧。"));
    const book = createLorebook(db, makeBookInput("乐队设定", char.id));
    const constEntry = createLorebookEntry(db, book.id, {
      ...makeEntryInput("常驻世界观", [], "必须始终注入的常驻设定。", 1),
      constant: true,
    });
    const freshEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("白桦学院", ["白桦学院"], "历史悠久的女子学园完整条目正文。", 2),
    );
    const otherEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("青崖", ["青崖"], "尚未读入的另一条动态条目正文。", 3),
    );
    const created = createSession(db, {
      characterId: char.id,
      title: "去重测试",
      greetingIndex: 0,
    });
    const u1 = appendUserNode(db, created.session.id, created.session.activeLeafId, "聊聊白桦学院");
    const a1 = appendAssistantNode(db, created.session.id, u1.id, "好的。", {
      toolExchanges: [
        {
          api: "google-generative-ai",
          provider: "google",
          model: "gemini-test",
          timestamp: Date.now(),
          toolCalls: [
            { id: "tc_ok", name: "read_entry", arguments: { kind: "lorebook", id: "L01" } },
            { id: "tc_err", name: "read_entry", arguments: { kind: "lorebook", id: "L02" } },
            { id: "tc_turn", name: "read_entry", arguments: { kind: "past_turn", id: u1.id } },
          ],
          toolResults: [
            { toolCallId: "tc_ok", toolName: "read_entry", text: "正文", entryIds: [freshEntry.id], timestamp: Date.now() },
            { toolCallId: "tc_err", toolName: "read_entry", text: "err", entryIds: [otherEntry.id], isError: true, timestamp: Date.now() },
            { toolCallId: "tc_turn", toolName: "read_entry", text: "旧回合", entryIds: [otherEntry.id], timestamp: Date.now() },
          ],
        },
      ],
    });
    const u2 = appendUserNode(db, created.session.id, a1.id, "继续聊一会儿。");
    const a2 = appendAssistantNode(db, created.session.id, u2.id, "嗯。");
    appendUserNode(db, created.session.id, a2.id, "顺便提一下白桦学院和青崖。");

    const detail = getSessionDetail(db, created.session.id)!;
    const active = collectActiveToolReadLoreIds(detail.ancestry, 12);
    expect(active.has(freshEntry.id)).toBe(true);
    expect(active.has(otherEntry.id)).toBe(false);
    expect(collectActiveToolReadLoreIds(detail.ancestry, 0).size).toBe(0);

    const compiled = await buildGoldenPrompt(
      { db, memoryDeps: { db, resolveEmbeddingProvider: () => null } },
      {
        session: detail.session,
        character: getCharacterById(db, char.id)!,
        persona: null,
        ancestry: detail.ancestry,
        mode: "turn",
        excludeDynamicLoreIds: active,
      },
    );
    expect(compiled.inspector.triggeredLorebookIds).toContain(constEntry.id);
    expect(compiled.inspector.triggeredLorebookIds).toContain(otherEntry.id);
    expect(compiled.inspector.triggeredLorebookIds).not.toContain(freshEntry.id);
  });

  it("reuses query embedding across lore and memory for scope=all and memoizes enriched index loads per turn", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    const char = createCharacter({ db }, makeCharInput("林雾", "档案员。", "你好。"));
    const book = createLorebook(db, makeBookInput("港城档案", char.id));
    createLorebookEntry(
      db,
      book.id,
      makeEntryInput("旧灯塔", ["灯塔"], "港口北崖的百年旧灯塔。", 1),
    );
    const created = createSession(db, {
      characterId: char.id,
      title: "检索复用测试",
      greetingIndex: 0,
    });
    const books = listLorebooks(db, char.id);
    const embedProvider: ProviderSecretRecord = {
      id: "prov_embed_reuse",
      name: "Embed",
      kind: "openai-compatible",
      baseUrl: "https://embed.example.test/v1",
      apiKey: "test-key",
      defaultModel: "embed-4d",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const safeLookup = async () => [{ address: "93.184.216.34", family: 4 as const }];
    const embedSlot = { provider: embedProvider, modelId: "embed-4d" };
    const built = await buildEnrichedLorebookIndex(
      { textProvider: null, embeddingProvider: null },
      { book: books[0]!, charName: char.name },
    );
    let embedRequests = 0;
    const embedFetch = async () => {
      embedRequests += 1;
      return new Response(
        JSON.stringify({
          object: "list",
          model: "embed-4d",
          data: [{ object: "embedding", index: 0, embedding: [0.5, 0.5, 0.5, 0.5] }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };
    const memoryDeps: MemoryServiceDeps = {
      db,
      resolveEmbeddingProvider: () => embedSlot,
      fetchImpl: embedFetch,
      lookupFn: safeLookup,
    };
    await createMemory(
      { db, resolveEmbeddingProvider: () => null },
      created.session.id,
      {
        content: "港城旧灯塔在冬至夜会熄灯十分钟。",
        category: "fact",
        salience: 0.9,
        isGlobal: true,
        epistemicType: "fact",
        holders: ["*"],
      },
    );

    let indexLoads = 0;
    const tools = createMainActorRetrievalTools({
      config: resolveToolRetrievalConfig({ toolRetrievalArm: "catalog_plus_search" }),
      sessionId: created.session.id,
      books,
      enrichedIndex: built.index,
      loadEnrichedIndexForSearch: () => {
        indexLoads += 1;
        return built.index;
      },
      memoryDeps,
      ancestryNodeIds: created.ancestry.map((n) => n.id),
      outOfWindowTurns: [],
      persistentOrOutOfWindowMemoryCount: 1,
      alreadyInjectedLoreIds: new Set(),
      mutedLoreIds: new Set(),
      charName: char.name,
      userName: "玩家",
      turnSeed: "seed-reuse",
      calibrationFactor: 1,
      lookupFn: safeLookup,
      fetchImpl: embedFetch,
    });
    const searchTool = tools.find((tool) => tool.name === "search_archive")!;

    await searchTool.execute("tc_1", { query: "港城旧灯塔冬至夜", scope: "all", limit: 4 });
    expect(embedRequests).toBe(1);
    expect(indexLoads).toBe(1);

    await searchTool.execute("tc_2", { query: "港城旧灯塔冬至夜", scope: "lorebook", limit: 4 });
    expect(indexLoads).toBe(1);

    // When query embedding is unavailable (null), skip loading BLOB index entirely.
    let nullVecLoads = 0;
    const noEmbedTools = createMainActorRetrievalTools({
      config: resolveToolRetrievalConfig({ toolRetrievalArm: "catalog_plus_search" }),
      sessionId: created.session.id,
      books,
      enrichedIndex: built.index,
      loadEnrichedIndexForSearch: () => {
        nullVecLoads += 1;
        return built.index;
      },
      memoryDeps: { db, resolveEmbeddingProvider: () => null },
      ancestryNodeIds: created.ancestry.map((n) => n.id),
      outOfWindowTurns: [],
      persistentOrOutOfWindowMemoryCount: 0,
      alreadyInjectedLoreIds: new Set(),
      mutedLoreIds: new Set(),
      charName: char.name,
      userName: "玩家",
      turnSeed: "seed-no-embed",
      calibrationFactor: 1,
    });
    const noEmbedSearch = noEmbedTools.find((tool) => tool.name === "search_archive")!;
    await noEmbedSearch.execute("tc_3", { query: "灯塔", scope: "lorebook", limit: 4 });
    expect(nullVecLoads).toBe(0);
  });
});
