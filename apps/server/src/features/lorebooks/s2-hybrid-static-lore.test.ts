import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { LookupFn } from "../../lib/outbound.ts";
import { StaticLoreLockSchema } from "@parallax/shared";
import * as v from "valibot";
import { createApp } from "../../app.ts";
import { closeDatabase, openDatabase } from "../../db/database.ts";
import { MIGRATIONS, runMigrations } from "../../db/migrations.ts";
import { TaskTracker } from "../../lib/task-tracker.ts";
import { createCharacter, deleteCharacter } from "../characters/service.ts";
import {
  createMemory,
  type MemoryServiceDeps,
} from "../memory/service.ts";
import { buildGoldenPrompt } from "../prompts/golden-prompt.ts";
import {
  buildStaticLoreModeSignature,
  computeStaticLoreAutoThreshold,
  isAtDepthLoreEntry,
  resolveStaticLoreSelection,
} from "../prompts/static-lore.ts";
import {
  bindSlot,
  createProvider,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  getSessionStaticLoreLock,
  getSessionSummary,
  resolveAncestry,
} from "../sessions/service.ts";
import {
  computeHybridLoreMaxTokens,
  DEFAULT_LORE_MIN_COSINE,
  HYBRID_LORE_MAX_ITEMS,
  hybridSearchLorebooks,
  LORE_QUERY_EMBED_TIMEOUT_MS,
  shouldSkipRemoteLoreEmbedding,
} from "./hybrid-search.ts";
import {
  buildLoreEntryEmbeddingText,
  createLorebookIndexWarmer,
  reindexLorebook,
} from "./index-store.ts";
import {
  createLorebook,
  createLorebookEntry,
  deleteLorebook,
  deleteLorebookEntry,
  getLorebookById,
  listLorebooks,
  updateLorebook,
  updateLorebookEntry,
} from "./service.ts";
import { describe, expect, it } from "vitest";

const SAFE_LOOKUP: LookupFn = async () => [{ address: "93.184.216.34", family: 4 }];

function makeUnitVector(dim: number, hotIndex: number, bias = 0): number[] {
  const arr = Array.from({ length: dim }, () => bias);
  arr[hotIndex] = 1;
  let norm = 0;
  for (const val of arr) {
    norm += val * val;
  }
  const scale = Math.sqrt(norm) || 1;
  return arr.map((val) => val / scale);
}

function makeOpenAiEmbedResponse(vectors: readonly number[][], model = "test-embed-v1"): Response {
  return new Response(
    JSON.stringify({
      object: "list",
      model,
      data: vectors.map((embedding, index) => ({
        object: "embedding",
        index,
        embedding,
      })),
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

async function setupDbWithRemoteEmbedding(modelId = "test-embed-v1") {
  const db = openDatabase(":memory:");
  runMigrations(db);
  const provider = await createProvider(
    { db, lookupFn: SAFE_LOOKUP },
    {
      name: "Embed Test",
      kind: "openai-compatible",
      baseUrl: "https://embed.example.test/v1",
      apiKey: "test-key-not-real",
      defaultModel: modelId,
      useOutboundProxy: false,
    },
  );
  bindSlot(db, "embedding", { providerId: provider.id, modelId });
  const character = createCharacter(
    { db },
    {
      name: "雾原澪",
      description: "旧天文台值夜观测员。",
      personality: "冷静克制。",
      scenario: "暴雨夜的灰潮天文台。",
      firstMes: "穹顶齿轮刚停下来。",
      alternateGreetings: [],
      mesExample: "",
      creatorNotes: "",
      systemPrompt: "",
      postHistoryInstructions: "",
      tags: [],
      creator: "",
      characterVersion: "1.0",
    },
  );
  return { db, provider, character, modelId };
}

function addEntry(
  db: ReturnType<typeof openDatabase>,
  lorebookId: string,
  overrides: Partial<Parameters<typeof createLorebookEntry>[2]> & {
    readonly name: string;
    readonly content: string;
    readonly keys?: string[];
  },
) {
  return createLorebookEntry(db, lorebookId, {
    name: overrides.name,
    keys: overrides.keys ?? [overrides.name],
    secondaryKeys: overrides.secondaryKeys ?? [],
    content: overrides.content,
    enabled: overrides.enabled ?? true,
    constant: overrides.constant ?? false,
    selective: overrides.selective ?? false,
    selectiveLogic: overrides.selectiveLogic ?? 0,
    useRegex: overrides.useRegex ?? false,
    caseSensitive: overrides.caseSensitive ?? false,
    matchWholeWords: overrides.matchWholeWords ?? false,
    preventRecursion: overrides.preventRecursion ?? false,
    excludeRecursion: overrides.excludeRecursion ?? false,
    insertionOrder: overrides.insertionOrder ?? 100,
    position: overrides.position ?? "after_char",
    depth: overrides.depth ?? null,
    sticky: overrides.sticky ?? 0,
  });
}

describe("S2 migration 0010, pre-migration backup, and orphan-free triggers", () => {
  it("creates pre-migration .bak backup (retaining newest 3) for file-backed DBs with spaces in path and skips idempotent reruns", () => {
    const dir = mkdtempSync(join(tmpdir(), "parallax s2 bak "));
    const dbPath = join(dir, "state.db");
    const db = openDatabase(dbPath);
    try {
      const through9 = MIGRATIONS.filter((m) => m.version <= 9);
      runMigrations(db, through9);
      // Fresh DB migration from version 0 should not clutter directory with pre-m1 backups.
      const beforeUpgrade = readdirSync(dir).filter((f) => f.endsWith(".bak"));
      expect(beforeUpgrade).toHaveLength(0);

      // Seed 3 historical backups to verify pruning keeps at most 3 total after upgrade backup.
      writeFileSync(join(dir, "state.db.pre-m2-1000.bak"), "old-1");
      writeFileSync(join(dir, "state.db.pre-m4-2000.bak"), "old-2");
      writeFileSync(join(dir, "state.db.pre-m8-3000.bak"), "old-3");

      const now = Date.now();
      db.prepare(
        `INSERT INTO lorebooks (id, name, description, character_id, source_kind, scan_depth, token_budget, recursive_scanning, enabled, version, created_at_ms, updated_at_ms)
         VALUES ('lbk_seed', '雾钟港志', '', NULL, 'manual', 8, 2048, 0, 1, 1, ?, ?)`,
      ).run(now, now);

      runMigrations(db);
      const afterUpgrade = readdirSync(dir)
        .filter((f) => f.startsWith("state.db.pre-m") && f.endsWith(".bak"))
        .sort();
      expect(afterUpgrade).toHaveLength(3);
      expect(afterUpgrade.some((f) => f.startsWith("state.db.pre-m10-"))).toBe(true);
      expect(afterUpgrade).not.toContain("state.db.pre-m2-1000.bak");

      // Idempotent second run must not generate another backup.
      runMigrations(db);
      const afterRerun = readdirSync(dir)
        .filter((f) => f.startsWith("state.db.pre-m") && f.endsWith(".bak"))
        .sort();
      expect(afterRerun).toEqual(afterUpgrade);
    } finally {
      closeDatabase(db);
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("backfills lorebook_entries_fts from 0009, enforces static_prefix_mode CHECK, and leaves 0 orphan rows on update/delete/cascade", () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db, MIGRATIONS.filter((m) => m.version <= 9));
      const now = Date.now();
      db.prepare(
        `INSERT INTO characters (id, name, description, personality, scenario, first_mes, alternate_greetings_json, mes_example, creator_notes, system_prompt, post_history_instructions, tags_json, creator, character_version, spec_version, raw_card_json, version, created_at_ms, updated_at_ms)
         VALUES ('char_1', '林雾', '', '', '', '', '[]', '', '', '', '', '[]', '', '1.0', 'v2', '{}', 1, ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO lorebooks (id, name, description, character_id, source_kind, scan_depth, token_budget, recursive_scanning, enabled, version, created_at_ms, updated_at_ms)
         VALUES
           ('lbk_char', '灰潮志', '', 'char_1', 'manual', 8, 2048, 0, 1, 1, ?, ?),
           ('lbk_global', '港区档案', '', NULL, 'manual', 8, 2048, 0, 1, 1, ?, ?)`,
      ).run(now, now, now, now);
      db.prepare(
        `INSERT INTO lorebook_entries (id, lorebook_id, uid, name, keys_json, secondary_keys_json, content, enabled, constant, selective, selective_logic, use_regex, case_sensitive, match_whole_words, prevent_recursion, exclude_recursion, insertion_order, position, depth, sticky, created_at_ms, updated_at_ms)
         VALUES
           ('ent_c1', 'lbk_char', 'u1', '天文台钟摆', '["铜制钟摆"]', '["旧齿轮"]', '地下室悬挂着三米长的潮汐钟摆。', 1, 0, 0, 0, 0, 0, 0, 0, 0, 100, 'after_char', NULL, 0, ?, ?),
           ('ent_g1', 'lbk_global', 'u2', '琥珀灯塔', '["雾灯塔"]', '[]', '港口东堤的信号灯只在涨潮前亮起。', 1, 0, 0, 0, 0, 0, 0, 0, 0, 100, 'after_char', NULL, 0, ?, ?),
           ('ent_g2', 'lbk_global', 'u3', '防波堤栈桥', '["木栈桥"]', '[]', '退潮时会露出锈蚀的系缆桩。', 1, 0, 0, 0, 0, 0, 0, 0, 0, 90, 'after_char', NULL, 0, ?, ?)`,
      ).run(now, now, now, now, now, now);

      runMigrations(db);

      const modeRow = db
        .prepare("SELECT static_prefix_mode FROM lorebooks WHERE id = 'lbk_char'")
        .get() as { static_prefix_mode: string };
      expect(modeRow.static_prefix_mode).toBe("auto");

      expect(() =>
        db
          .prepare("UPDATE lorebooks SET static_prefix_mode = 'bogus' WHERE id = 'lbk_char'")
          .run(),
      ).toThrow();

      // Backfilled trigram search matches pre-existing 0009 row.
      const hitBefore = db
        .prepare(
          `SELECT entry_id FROM lorebook_entries_fts WHERE lorebook_entries_fts MATCH '"潮汐钟"'`,
        )
        .all() as Array<{ entry_id: string }>;
      expect(hitBefore.map((r) => r.entry_id)).toEqual(["ent_c1"]);

      // Seed fake embedding rows for all three entries.
      const blob = Buffer.from(new Float32Array([1, 0, 0, 0]).buffer);
      const insVec = db.prepare(
        `INSERT INTO lorebook_entry_embeddings (entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms)
         VALUES (?, ?, 'h', 'm', 4, ?, ?)`,
      );
      insVec.run("ent_c1", "lbk_char", blob, now);
      insVec.run("ent_g1", "lbk_global", blob, now);
      insVec.run("ent_g2", "lbk_global", blob, now);

      // Updating entry title/keys/content removes old FTS tokens and inserts new ones (no dupes).
      updateLorebookEntry(db, "ent_c1", {
        name: "星象仪穹顶",
        keys: ["黄铜轨道"],
        content: "穹顶中央刻着南北天球经纬线。",
      });
      expect(
        db
          .prepare(`SELECT entry_id FROM lorebook_entries_fts WHERE lorebook_entries_fts MATCH '"潮汐钟"'`)
          .all(),
      ).toHaveLength(0);
      expect(
        db
          .prepare(`SELECT entry_id FROM lorebook_entries_fts WHERE lorebook_entries_fts MATCH '"星象仪"'`)
          .all(),
      ).toHaveLength(1);
      expect(
        db
          .prepare(`SELECT entry_id FROM lorebook_entries_fts WHERE lorebook_entries_fts MATCH '"黄铜轨"'`)
          .all(),
      ).toHaveLength(1);

      // Delete single entry -> 0 orphans for that entry.
      deleteLorebookEntry(db, "ent_g2");
      expect(
        db.prepare("SELECT entry_id FROM lorebook_entries_fts WHERE entry_id = 'ent_g2'").all(),
      ).toHaveLength(0);
      expect(
        db.prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = 'ent_g2'").all(),
      ).toHaveLength(0);

      // Delete global book -> cascades entry embeddings & cleans FTS5.
      deleteLorebook(db, "lbk_global");
      expect(
        db.prepare("SELECT entry_id FROM lorebook_entries_fts WHERE lorebook_id = 'lbk_global'").all(),
      ).toHaveLength(0);
      expect(
        db.prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE lorebook_id = 'lbk_global'").all(),
      ).toHaveLength(0);

      // Delete owning character -> cascades lorebook, entries, embeddings, and cleans FTS5.
      deleteCharacter(db, "char_1");
      expect(db.prepare("SELECT COUNT(*) AS n FROM lorebook_entries_fts").get()).toEqual({ n: 0 });
      expect(db.prepare("SELECT COUNT(*) AS n FROM lorebook_entry_embeddings").get()).toEqual({ n: 0 });
    } finally {
      closeDatabase(db);
    }
  });
});

describe("S2 contextual header, incremental reindex, stale vector eviction, and warmer", () => {
  it("formats contextual header substituting {{char}} only for bound books without expanding {{user}} or {{random}}", () => {
    const longBody = "甲".repeat(850);
    const bound = buildLoreEntryEmbeddingText({
      bookName: "{{char}}的观测录",
      entryName: "{{user}}来访记录",
      keys: ["{{char}}", "{{random:a,b}}"],
      content: longBody,
      boundCharName: "雾原澪",
    });
    expect(bound.startsWith("雾原澪的观测录 | {{user}}来访记录 | 雾原澪, {{random:a,b}}\n")).toBe(true);
    const bodyPart = bound.slice(bound.indexOf("\n") + 1);
    expect(Array.from(bodyPart)).toHaveLength(800);

    const globalText = buildLoreEntryEmbeddingText({
      bookName: "{{char}}档案",
      entryName: "条目",
      keys: ["{{char}}"],
      content: "正文 {{user}}",
      boundCharName: null,
    });
    expect(globalText).toBe("{{char}}档案 | 条目 | {{char}}\n正文 {{user}}");
  });

  it("batches embeddings at size 16, skips unchanged hashes, deletes stale vectors on re-embed failure, and coalesces async warming in TaskTracker", async () => {
    const { db, character, modelId } = await setupDbWithRemoteEmbedding();
    try {
      const book = createLorebook(db, {
        name: "天文台条目",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 4096,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const entryIds: string[] = [];
      for (let i = 0; i < 18; i += 1) {
        const entry = addEntry(db, book.id, {
          name: `词条${String(i)}`,
          content: `观测记录编号${String(i)}。`,
        });
        entryIds.push(entry.id);
      }

      const batchSizes: number[] = [];
      let shouldFail = false;
      const fetchImpl: typeof fetch = async (_url, init) => {
        if (shouldFail) {
          return new Response("upstream error", { status: 500 });
        }
        const parsed = JSON.parse(String(init?.body ?? "{}")) as { input: string[] };
        batchSizes.push(parsed.input.length);
        return makeOpenAiEmbedResponse(
          parsed.input.map((_, idx) => makeUnitVector(4, idx % 4)),
          modelId,
        );
      };

      const indexDeps = {
        db,
        resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
        fetchImpl,
        lookupFn: SAFE_LOOKUP,
      };

      const first = await reindexLorebook(indexDeps, book.id);
      expect(first.total).toBe(18);
      expect(first.embedded).toBe(18);
      expect(first.skipped).toBe(0);
      expect(first.failed).toBe(0);
      expect(first.model).toBe(modelId);
      expect(batchSizes).toEqual([16, 2]);

      // Repeat with unchanged entries -> 0 HTTP requests, all skipped.
      batchSizes.length = 0;
      const second = await reindexLorebook(indexDeps, book.id);
      expect(second.embedded).toBe(0);
      expect(second.skipped).toBe(18);
      expect(batchSizes).toEqual([]);

      // Update one entry and simulate remote 500 -> stale embedding must be removed immediately.
      const editedId = entryIds[0]!;
      updateLorebookEntry(db, editedId, { content: "彻底改写后的观测结论。" });
      shouldFail = true;
      const third = await reindexLorebook(indexDeps, book.id, { maxRetries: 0, retryDelayMs: 0 });
      expect(third.skipped).toBe(17);
      expect(third.failed).toBe(1);
      const staleRow = db
        .prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .get(editedId);
      expect(staleRow).toBeUndefined();

      // Verify TaskTracker warmer drains cleanly and recovers the missing row.
      shouldFail = false;
      const taskTracker = new TaskTracker();
      const shutdown = new AbortController();
      const warmer = createLorebookIndexWarmer({
        ...indexDeps,
        taskTracker,
        shutdownSignal: shutdown.signal,
      });
      warmer.enqueue(book.id);
      warmer.enqueue(book.id);
      const drained = await taskTracker.drain(5_000);
      expect(drained.drained).toBe(true);
      const restored = db
        .prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .get(editedId);
      expect(restored).toEqual({ entry_id: editedId });

      // Disabling an entry prunes its embedding on reindex.
      updateLorebookEntry(db, editedId, { enabled: false });
      const fourth = await reindexLorebook(indexDeps, book.id);
      expect(fourth.total).toBe(17);
      expect(
        db.prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?").get(editedId),
      ).toBeUndefined();
    } finally {
      closeDatabase(db);
    }
  });
});

describe("S2 hybrid lorebook search, degradation, and shared query embedding", () => {
  it("gates cosine hits by DEFAULT_LORE_MIN_COSINE before RRF, enforces model/dim/mute/exclude isolation, skips short queries, and degrades at ~1.2s with 2-char CJK fallback", async () => {
    expect(LORE_QUERY_EMBED_TIMEOUT_MS).toBe(1_200);
    expect(HYBRID_LORE_MAX_ITEMS).toBe(4);
    expect(computeHybridLoreMaxTokens(65_536)).toBe(1_600);
    expect(computeHybridLoreMaxTokens(10_000)).toBe(800);
    expect(shouldSkipRemoteLoreEmbedding("嗯嗯？！")).toBe(true);
    expect(shouldSkipRemoteLoreEmbedding("好的呀。")).toBe(true);
    expect(shouldSkipRemoteLoreEmbedding("关于那根鼓棒的事")).toBe(false);
    expect(shouldSkipRemoteLoreEmbedding("这是一段很长的句子用于测试", "continue")).toBe(true);
    expect(shouldSkipRemoteLoreEmbedding("这是一段很长的句子用于测试", "impersonate")).toBe(true);

    const { db, character, modelId } = await setupDbWithRemoteEmbedding();
    try {
      const book = createLorebook(db, {
        name: "乐队后台",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 4096,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const semanticEntry = addEntry(db, book.id, {
        name: "雨夜天台约定",
        keys: ["天台"],
        content: "散场后两人在漏雨的铁门旁分了一把黑色长柄伞。",
      });
      const drumstickEntry = addEntry(db, book.id, {
        name: "备用器材袋",
        keys: ["鼓棒"],
        content: "帆布袋夹层里塞着一对磨毛的胡桃木鼓棒。",
      });
      const mutedEntry = addEntry(db, book.id, {
        name: "剧透密信",
        keys: ["密信"],
        content: "隐藏真相只写在这封蜡封信纸里。",
      });
      const excludedEntry = addEntry(db, book.id, {
        name: "已命中条目",
        keys: ["长柄伞"],
        content: "已经被规则注入过的伞具说明。",
      });
      const wrongModelEntry = addEntry(db, book.id, {
        name: "旧模型条目",
        keys: ["旧模型"],
        content: "不该参与现役模型打分的陈旧向量。",
      });
      const wrongDimEntry = addEntry(db, book.id, {
        name: "错维条目",
        keys: ["错维"],
        content: "维度不一致的损坏向量。",
      });

      const now = Date.now();
      const insVec = db.prepare(
        `INSERT INTO lorebook_entry_embeddings (entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      );
      insVec.run(semanticEntry.id, book.id, "h1", modelId, 4, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), now);
      insVec.run(drumstickEntry.id, book.id, "h2", modelId, 4, Buffer.from(new Float32Array([0, 1, 0, 0]).buffer), now);
      insVec.run(mutedEntry.id, book.id, "h3", modelId, 4, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), now);
      insVec.run(excludedEntry.id, book.id, "h4", modelId, 4, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), now);
      insVec.run(wrongModelEntry.id, book.id, "h5", "legacy-embed-v0", 4, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), now);
      insVec.run(wrongDimEntry.id, book.id, "h6", modelId, 3, Buffer.from(new Float32Array([1, 0, 0]).buffer), now);

      const books = listLorebooks(db, character.id);
      let httpCalls = 0;
      let queryVec = [0, 0, 0, 1];
      let hangRequest = false;
      const fetchImpl: typeof fetch = async (_url, init) => {
        httpCalls += 1;
        if (hangRequest) {
          return await new Promise<Response>((_resolve, reject) => {
            const timer = setTimeout(() => {
              reject(new Error("unexpected 3s expiry"));
            }, 3_000);
            init?.signal?.addEventListener("abort", () => {
              clearTimeout(timer);
              reject(new DOMException("Aborted", "AbortError"));
            });
          });
        }
        return makeOpenAiEmbedResponse([queryVec], modelId);
      };

      const searchDeps = {
        db,
        resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
        fetchImpl,
        lookupFn: SAFE_LOOKUP,
      };

      // 1. Orthogonal chitchat (< DEFAULT_LORE_MIN_COSINE) returns 0 vector hits & 0 total hits.
      expect(DEFAULT_LORE_MIN_COSINE).toBeGreaterThanOrEqual(0.25);
      const chitchat = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "今晚的风吹得挺舒服哈哈",
      });
      expect(httpCalls).toBe(1);
      expect(chitchat.vectorHitCount).toBe(0);
      expect(chitchat.hits).toHaveLength(0);

      // 2. Semantic match respects mute/exclude/model/dim isolation.
      queryVec = [0.99, 0, 0.14, 0];
      const matched = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "那天下雨我们共撑着走回车站",
        mutedIds: [mutedEntry.id],
        excludeIds: [excludedEntry.id],
      });
      expect(matched.vectorHitCount).toBe(1);
      expect(matched.hits.map((h) => h.id)).toEqual([semanticEntry.id]);
      expect(matched.hits[0]?.matchedBy).toContain("vector");

      // 3. Short query skips remote embedding (0 HTTP calls) while 2-char CJK substring still works.
      httpCalls = 0;
      const shortHit = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "鼓棒？",
      });
      expect(httpCalls).toBe(0);
      expect(shortHit.hits.map((h) => h.id)).toEqual([drumstickEntry.id]);
      expect(shortHit.hits[0]?.matchedBy).toContain("substring");

      // 3b. Active short query (<= 4 chars) with ZERO lexical hits falls back to remote vector embedding
      // and accepts moderate-cosine semantic matches (>= 0.38, previously killed by hardcoded 0.52 floor).
      httpCalls = 0;
      queryVec = [0.45, 0, 0, Math.sqrt(1 - 0.45 * 0.45)];
      const shortAliasMiss = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "黑伞",
        mutedIds: [mutedEntry.id],
        excludeIds: [excludedEntry.id],
      });
      expect(httpCalls).toBe(1);
      expect(shortAliasMiss.degradedReason).toBeNull();
      expect(shortAliasMiss.hits.map((h) => h.id)).toEqual([semanticEntry.id]);
      expect(shortAliasMiss.hits[0]?.matchedBy).toContain("vector");

      // 3c. Passive rerank_only mode still skips remote embedding for short queries (0 HTTP calls).
      httpCalls = 0;
      const passiveShort = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "黑伞",
        lexicalMode: "rerank_only",
      });
      expect(httpCalls).toBe(0);
      expect(passiveShort.degradedReason).toBe("short_query");
      expect(passiveShort.hits).toHaveLength(0);

      // 4. Hung 3s embedding degrades around ~1.2s to FTS5 + 2-char CJK substring fallback.
      hangRequest = true;
      httpCalls = 0;
      const startedAt = Date.now();
      const degraded = await hybridSearchLorebooks(searchDeps, {
        books,
        queryText: "帮我找一下刚才掉在沙发旁的鼓棒",
      });
      const elapsedMs = Date.now() - startedAt;
      expect(httpCalls).toBe(1);
      expect(elapsedMs).toBeLessThan(2_600);
      expect(degraded.degradedReason).toBe("embedding_timeout");
      expect(degraded.hits.map((h) => h.id)).toEqual([drumstickEntry.id]);
    } finally {
      closeDatabase(db);
    }
  });

  it("skips passive lorebook embedding HTTP during buildGoldenPrompt while still recalling persistent memory", async () => {
    const { db, character, modelId } = await setupDbWithRemoteEmbedding();
    try {
      const book = createLorebook(db, {
        name: "港区秘闻",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 4096,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const lore = addEntry(db, book.id, {
        name: "沉船打捞清单",
        keys: ["打捞清单"],
        content: "档案室铁柜锁着三十年前灰潮号的货舱编号。",
      });
      db.prepare(
        `INSERT INTO lorebook_entry_embeddings (entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms)
         VALUES (?, ?, 'h-lore', ?, 4, ?, ?)`,
      ).run(lore.id, book.id, modelId, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), Date.now());

      const created = createSession(db, { characterId: character.id, greetingIndex: 0 });
      const session = created.session;
      const userNode = appendUserNode(
        db,
        session.id,
        session.activeLeafId,
        "你记得三十年前沉没船只的档案锁在哪里吗",
      );

      let embeddingHttpCalls = 0;
      const fetchImpl: typeof fetch = async () => {
        embeddingHttpCalls += 1;
        return makeOpenAiEmbedResponse([[1, 0, 0, 0]], modelId);
      };

      const memoryDeps: MemoryServiceDeps = {
        db,
        resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
        fetchImpl,
        lookupFn: SAFE_LOOKUP,
      };
      await createMemory(memoryDeps, session.id, {
        content: "雾原澪曾把旧港口船运编号抄在牛皮笔记本末页。",
        category: "fact",
        salience: 0.9,
        isGlobal: true,
        holders: ["*"],
      });
      embeddingHttpCalls = 0;

      const latestSession = getSessionSummary(db, session.id)!;
      const ancestry = resolveAncestry(db, session.id, userNode.id);
      const output = await buildGoldenPrompt(
        { db, memoryDeps, fetchImpl, lookupFn: SAFE_LOOKUP },
        {
          session: latestSession,
          character,
          persona: null,
          ancestry,
          mode: "turn",
        },
      );

      expect(embeddingHttpCalls).toBe(1);
      expect(output.inspector.triggeredLorebookIds).toEqual([]);
      expect(output.inspector.injectedMemoryIds).toHaveLength(1);
    } finally {
      closeDatabase(db);
    }
  });
});

describe("small-book static prefix lock", () => {
  it("handles D-3 threshold and treats SillyTavern before_char + depth=4 as non-at_depth while excluding true at_depth entries", () => {
    expect(computeStaticLoreAutoThreshold(65_536)).toBe(8_000);
    expect(computeStaticLoreAutoThreshold(20_000)).toBe(4_400);
    expect(isAtDepthLoreEntry({ position: "before_char", depth: 4 })).toBe(false);
    expect(isAtDepthLoreEntry({ position: "after_char", depth: 4 })).toBe(false);
    expect(isAtDepthLoreEntry({ position: "at_depth", depth: 4 })).toBe(true);
    expect(isAtDepthLoreEntry({ position: "in_chat", depth: 2 })).toBe(true);
    expect(isAtDepthLoreEntry({ position: "at_depth", depth: 0 })).toBe(true);
  });

  it("latches borderline auto book at session start without flipping when calibrationFactor swings from 0.9 to 1.3, excludes at_depth and muted entries, and respects never/always modes", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      const character = createCharacter(
        { db },
        {
          name: "白川凛",
          description: "旧书店管理员。",
          personality: "温和严谨。",
          scenario: "雨后的商店街。",
          firstMes: "欢迎光临。",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "",
          characterVersion: "1.0",
        },
      );

      // Build an auto book whose uncalibrated raw total (~4,000 tok) sits just below
      // threshold(20_000) = 4,400, so calibrated 1.3x (~5,200 tok) would exceed 4,400.
      const book = createLorebook(db, {
        name: "商店街风物志",
        description: "",
        characterId: character.id,
        scanDepth: 4,
        tokenBudget: 512,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "auto",
      });
      const chunk = "钟表铺阁楼收藏着明治时期的发条座钟与手绘潮汐表。".repeat(22);
      const mainEntries = [];
      for (let i = 0; i < 6; i += 1) {
        mainEntries.push(
          addEntry(db, book.id, {
            name: `店铺档案${String(i)}`,
            keys: [`冷门触发词${String(i)}`],
            content: chunk,
            position: "before_char",
            depth: 4, // SillyTavern legacy stale depth with before_char
          }),
        );
      }
      const depthEntry = addEntry(db, book.id, {
        name: "深层氛围提示",
        keys: ["深层氛围"],
        content: "AT_DEPTH_SENTINEL_NEVER_IN_STATIC_PREFIX",
        position: "at_depth",
        depth: 2,
      });

      const created = createSession(
        db,
        {
          characterId: character.id,
          greetingIndex: 0,
          samplingParams: {
            contextBudgetTokens: 24_096,
            maxTokens: 4_096,
            mutedLoreEntryIds: [mainEntries[5]!.id],
          },
        },
      );
      const session = created.session;

      // Add a prior assistant turn calibrated around 0.9x.
      const u1 = appendUserNode(db, session.id, session.activeLeafId, "今天下雨了。");
      const a1 = appendAssistantNode(db, session.id, u1.id, "我把伞收在门口。", {
        promptTokens: 450,
        estimatedPromptTokens: 500,
      });
      const u2 = appendUserNode(db, session.id, a1.id, "喝杯热茶吧。");

      const memoryDeps: MemoryServiceDeps = {
        db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
      };
      const outLow = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u2.id),
          mode: "turn",
          targetModelId: "cal-test-model",
        },
      );

      const lockAfterTurn1 = getSessionStaticLoreLock(db, session.id);
      expect(lockAfterTurn1?.autoEligible).toBe(true);
      expect(lockAfterTurn1?.autoLockedBookIds).toEqual([book.id]);
      expect(outLow.compiled.staticSystemPrefix).toContain("店铺档案0");
      expect(outLow.compiled.staticSystemPrefix).not.toContain("店铺档案5"); // muted
      expect(outLow.compiled.staticSystemPrefix).not.toContain(
        "AT_DEPTH_SENTINEL_NEVER_IN_STATIC_PREFIX",
      );
      expect(depthEntry.position).toBe("at_depth");

      // Push EMA calibration factor up to ~1.3x and verify staticSystemPrefix stays byte-identical.
      const a2 = appendAssistantNode(db, session.id, u2.id, "红茶刚沏好。", {
        promptTokens: 1300,
        estimatedPromptTokens: 1000,
        modelId: "cal-test-model",
      });
      const u3 = appendUserNode(db, session.id, a2.id, "窗外雾更浓了。");
      const a3 = appendAssistantNode(db, session.id, u3.id, "街灯都亮起来了。", {
        promptTokens: 1300,
        estimatedPromptTokens: 1000,
        modelId: "cal-test-model",
      });
      const u4 = appendUserNode(db, session.id, a3.id, "今晚真安静。");
      const outHigh = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u4.id),
          mode: "turn",
          targetModelId: "cal-test-model",
        },
      );
      expect(outHigh.compiled.staticSystemPrefix).toBe(outLow.compiled.staticSystemPrefix);

      // Switching staticPrefixMode to "never" invalidates lock immediately; even small book stops auto-exposing.
      updateLorebook(db, book.id, { staticPrefixMode: "never" });
      const outNever = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u4.id),
          mode: "turn",
          targetModelId: "cal-test-model",
        },
      );
      expect(outNever.compiled.staticSystemPrefix).not.toContain("店铺档案0");

      // Switching staticPrefixMode to "always" forces promotion even above 22% threshold, bounded by 35% cap.
      updateLorebook(db, book.id, { staticPrefixMode: "always" });
      const alwaysBook = getLorebookById(db, book.id)!;
      const selection = resolveStaticLoreSelection({
        books: [alwaysBook],
        effectiveBudget: 12_000, // 22% = 2,640 (< raw ~4,000), 35% cap = 4,200
        existingLock: null,
        mutedEntryIds: [],
        charName: character.name,
        userName: "User",
        staticSeed: `${session.id}:static`,
      });
      expect(selection.promotedEntries.length).toBeGreaterThan(0);
      expect(selection.promotedRawTokens).toBeLessThanOrEqual(Math.floor(12_000 * 0.35));
    } finally {
      closeDatabase(db);
    }
  });

  it("exposes POST /api/lorebooks/:id/reindex, keeps prompt-inspector GET read-only, and rejects client-forged staticLoreLock", async () => {
    const db = openDatabase(":memory:");
    runMigrations(db);
    const provider = await createProvider(
      { db, lookupFn: SAFE_LOOKUP },
      {
        name: "Embed Test",
        kind: "openai-compatible",
        baseUrl: "https://embed.example.test/v1",
        apiKey: "test-key",
        defaultModel: "embed-route-v1",
        useOutboundProxy: false,
      },
    );
    bindSlot(db, "embedding", { providerId: provider.id, modelId: "embed-route-v1" });

    const app = createApp({
      db,
      outboundFetchImpl: async (_url, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as { input: string[] };
        return makeOpenAiEmbedResponse(
          parsed.input.map(() => [1, 0, 0, 0]),
          "embed-route-v1",
        );
      },
      lookupFn: SAFE_LOOKUP,
    });
    try {
      const char = createCharacter(
        { db },
        {
          name: "测试角色",
          description: "desc",
          personality: "pers",
          scenario: "scen",
          firstMes: "hi",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "",
          characterVersion: "1.0",
        },
      );
      const book = createLorebook(db, {
        name: "小书",
        description: "",
        characterId: char.id,
        scanDepth: 4,
        tokenBudget: 1024,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "auto",
      });
      addEntry(db, book.id, { name: "条目一", content: "测试设定正文。" });

      const reindexRes = await app.request(`/api/lorebooks/${book.id}/reindex`, {
        method: "POST",
      });
      expect(reindexRes.status).toBe(200);
      const reindexBody = (await reindexRes.json()) as {
        total: number;
        embedded: number;
        skipped: number;
        failed: number;
        model: string | null;
      };
      expect(reindexBody.total).toBe(1);
      expect(reindexBody.embedded).toBe(1);
      expect(reindexBody.model).toBe("embed-route-v1");

      const { session } = createSession(db, { characterId: char.id, greetingIndex: 0 });
      const inspectRes = await app.request(`/api/sessions/${session.id}/prompt-inspector`);
      expect(inspectRes.status).toBe(200);
      expect(getSessionStaticLoreLock(db, session.id)).toBeNull();

      const forgeRes = await app.request(`/api/sessions/${session.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          samplingParams: {
            staticLoreLock: {
              autoEligible: true,
              autoLockedBookIds: [book.id],
              thresholdTokens: 8000,
              rawTotalTokens: 10,
              modeSignature: "x",
              lockedAtMs: 1,
            },
          },
        }),
      });
      expect(forgeRes.status).toBe(400);
    } finally {
      closeDatabase(db);
    }
  });
});

describe("S2 Review #1 regression guards (#1, #2, #4, #5, #7, #8, #9b)", () => {
  it("keeps static-locked auto entries intact under EMA 1.25x drift with overflowing memories and sibling matchedInWindow constant (#1)", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      const character = createCharacter(
        { db },
        {
          name: "星野",
          description: "观测员。",
          personality: "冷静。",
          scenario: "天文台。",
          firstMes: "你好。",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "",
          characterVersion: "1.0",
        },
      );
      // ~4,000 raw tok book under effectiveBudget = 20_000 (auto threshold = 4_400, loreFloor = 4_900)
      const autoBook = createLorebook(db, {
        name: "核心小书",
        description: "",
        characterId: character.id,
        scanDepth: 4,
        tokenBudget: 512,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "auto",
      });
      const chunk = "钟摆地下室刻录着灰潮港百年潮位记录与天文经纬刻度。".repeat(22);
      for (let i = 0; i < 6; i += 1) {
        addEntry(db, autoBook.id, {
          name: `小书条目${String(i)}`,
          keys: [`冷门词${String(i)}`],
          content: chunk,
          position: "before_char",
          depth: 4,
          insertionOrder: 100 - i,
        });
      }
      // Sibling "never" book with constant=1 matching the scan window
      const siblingBook = createLorebook(db, {
        name: "外部动态书",
        description: "",
        characterId: character.id,
        scanDepth: 4,
        tokenBudget: 4_096,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      addEntry(db, siblingBook.id, {
        name: "触发常驻条",
        keys: ["天文台"],
        content: "外部常驻提示。".repeat(120),
        constant: true,
        position: "after_char",
        insertionOrder: 999,
      });

      const { session } = createSession(db, {
        characterId: character.id,
        greetingIndex: 0,
        samplingParams: {
          contextBudgetTokens: 24_096,
          maxTokens: 4_096,
        },
      });
      const u1 = appendUserNode(db, session.id, session.activeLeafId, "今晚去天文台吗？");
      const memoryDeps: MemoryServiceDeps = {
        db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
      };
      const outBase = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u1.id),
          mode: "turn",
          targetModelId: "drift-model",
        },
      );
      expect(outBase.compiled.staticSystemPrefix).toContain("小书条目5");

      // Inject heavy persistent memories (~2,600 tok) and swing calibrationFactor up to ~1.25x
      for (let i = 0; i < 6; i += 1) {
        await createMemory(memoryDeps, session.id, {
          content: `天文台长期记忆${String(i)}：${"昨晚在穹顶观测站记录到潮汐偏航数据。".repeat(22)}`,
          category: "fact",
          salience: 0.95,
          isGlobal: true,
          holders: ["*"],
        });
      }
      const a1 = appendAssistantNode(db, session.id, u1.id, "走吧。", {
        promptTokens: 1_600,
        estimatedPromptTokens: 1_000,
        modelId: "drift-model",
      });
      const u1b = appendUserNode(db, session.id, a1.id, "带好望远镜。");
      const a1b = appendAssistantNode(db, session.id, u1b.id, "带好了。", {
        promptTokens: 1_600,
        estimatedPromptTokens: 1_000,
        modelId: "drift-model",
      });
      const u1c = appendUserNode(db, session.id, a1b.id, "锁好门。");
      const a1c = appendAssistantNode(db, session.id, u1c.id, "锁好了。", {
        promptTokens: 1_600,
        estimatedPromptTokens: 1_000,
        modelId: "drift-model",
      });
      const u2 = appendUserNode(db, session.id, a1c.id, "继续说说今晚的天文台观测。");
      const outDrifted = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u2.id),
          mode: "turn",
          targetModelId: "drift-model",
        },
      );
      for (let i = 0; i < 6; i += 1) {
        expect(outDrifted.compiled.staticSystemPrefix).toContain(`小书条目${String(i)}`);
      }
    } finally {
      closeDatabase(db);
    }
  });

  it("hashes modeSignature to a 64-char SHA-256 hex digest even with 80 enabled lorebooks (#2)", () => {
    const now = Date.now();
    const manyBooks = Array.from({ length: 80 }, (_, idx) => ({
      id: `lbk_01a259a000000000000000${String(idx).padStart(4, "0")}`,
      name: `Book ${String(idx)}`,
      description: "",
      characterId: null,
      sourceKind: "manual" as const,
      scanDepth: 8,
      tokenBudget: 1024,
      recursiveScanning: false,
      enabled: true,
      staticPrefixMode: "auto" as const,
      entries: [],
      version: 1,
      createdAtMs: now,
      updatedAtMs: now,
    }));
    const sig = buildStaticLoreModeSignature(manyBooks);
    expect(sig).toMatch(/^[0-9a-f]{64}$/);
    expect(
      v.safeParse(StaticLoreLockSchema, {
        autoEligible: false,
        autoLockedBookIds: [],
        thresholdTokens: 8_000,
        rawTotalTokens: 12_000,
        modeSignature: sig,
        lockedAtMs: now,
      }).success,
    ).toBe(true);
  });

  it("synchronously invalidates stale embeddings on entry edit, book rename, and character rename (#4)", async () => {
    const { db, character, modelId } = await setupDbWithRemoteEmbedding();
    try {
      const app = createApp({ db, lookupFn: SAFE_LOOKUP });
      const book = createLorebook(db, {
        name: "原书名",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 2048,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const entry = addEntry(db, book.id, { name: "条目", content: "旧正文" });
      const seedVec = () =>
        db
          .prepare(
            `INSERT OR REPLACE INTO lorebook_entry_embeddings (entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms)
             VALUES (?, ?, 'stale-hash', ?, 4, ?, ?)`,
          )
          .run(entry.id, book.id, modelId, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), Date.now());
      const hasVec = () =>
        db.prepare("SELECT 1 FROM lorebook_entry_embeddings WHERE entry_id = ?").get(entry.id) !==
        undefined;

      seedVec();
      updateLorebookEntry(db, entry.id, { content: "新正文" });
      expect(hasVec()).toBe(false);

      seedVec();
      updateLorebook(db, book.id, { name: "新书名" });
      expect(hasVec()).toBe(false);

      seedVec();
      const renameRes = await app.request(`/api/characters/${character.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "雾原新名" }),
      });
      expect(renameRes.status).toBe(200);
      expect(hasVec()).toBe(false);
    } finally {
      closeDatabase(db);
    }
  });

  it("refuses to overwrite newer model embeddings when embedding slot switches mid-reindex (#5)", async () => {
    const { db, provider, character } = await setupDbWithRemoteEmbedding("model-a");
    try {
      const book = createLorebook(db, {
        name: "竞态测试书",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 2048,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const entry = addEntry(db, book.id, { name: "条目", content: "竞态正文" });
      let releaseModelA!: () => void;
      const modelAGate = new Promise<void>((resolve) => {
        releaseModelA = resolve;
      });
      const jobA = reindexLorebook(
        {
          db,
          resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
          fetchImpl: async () => {
            await modelAGate;
            return makeOpenAiEmbedResponse([[1, 0, 0, 0]], "model-a");
          },
          lookupFn: SAFE_LOOKUP,
        },
        book.id,
      );
      // Switch active slot to model-b and persist model-b's vector while model-a is still in flight.
      await new Promise((resolve) => setTimeout(resolve, 15));
      bindSlot(db, "embedding", { providerId: provider.id, modelId: "model-b" });
      await reindexLorebook(
        {
          db,
          resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
          fetchImpl: async () => makeOpenAiEmbedResponse([[0, 1, 0, 0]], "model-b"),
          lookupFn: SAFE_LOOKUP,
        },
        book.id,
      );
      releaseModelA();
      await jobA;

      const row = db
        .prepare("SELECT embedding_model FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .get(entry.id) as { embedding_model: string } | undefined;
      expect(row?.embedding_model).toBe("model-b");
    } finally {
      closeDatabase(db);
    }
  });

  it("does not permanently latch autoEligible=false for an initially empty auto book (#8) and fails closed on precomputed embedding when slot is unbound (#9b)", async () => {
    const { db, character, modelId } = await setupDbWithRemoteEmbedding();
    try {
      const book = createLorebook(db, {
        name: "初始空书",
        description: "",
        characterId: character.id,
        scanDepth: 8,
        tokenBudget: 2048,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "auto",
      });
      const { session } = createSession(db, { characterId: character.id, greetingIndex: 0 });
      const u1 = appendUserNode(db, session.id, session.activeLeafId, "你好啊。");
      const memoryDeps: MemoryServiceDeps = {
        db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
      };
      await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: getSessionSummary(db, session.id)!,
          character,
          persona: null,
          ancestry: resolveAncestry(db, session.id, u1.id),
          mode: "turn",
        },
      );
      expect(getSessionStaticLoreLock(db, session.id)).toBeNull();

      // Add an entry later and verify fail-closed unbound slot scoring with precomputed embedding.
      const entry = addEntry(db, book.id, { name: "密室", keys: ["暗格"], content: "墙砖后有暗格。" });
      db.prepare(
        `INSERT INTO lorebook_entry_embeddings (entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms)
         VALUES (?, ?, 'h', ?, 4, ?, ?)`,
      ).run(entry.id, book.id, modelId, Buffer.from(new Float32Array([1, 0, 0, 0]).buffer), Date.now());
      const res = await hybridSearchLorebooks(
        { db, resolveEmbeddingProvider: () => null },
        {
          books: listLorebooks(db, character.id),
          queryText: "完全不相关的语义测试语句",
          precomputedQueryEmbedding: {
            vector: new Float32Array([1, 0, 0, 0]),
            model: modelId,
            dim: 4,
          },
        },
      );
      expect(res.vectorHitCount).toBe(0);
    } finally {
      closeDatabase(db);
    }
  });
});
