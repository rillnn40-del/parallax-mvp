import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { MIGRATIONS, runMigrations } from "../../db/migrations.ts";
import { createCharacter } from "../characters/service.ts";
import { type ResolvedSlotProvider, float32ToBuffer } from "../memory/embeddings.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";
import {
  type EnrichedLoreIndexFile,
  computeLoreEntryContentHash as computeEnrichedContentHash,
  saveEnrichedLoreIndex,
} from "./enriched-index.ts";
import {
  enrichLorebookIndexInDb,
  importLegacyEnrichedLoreIndexIfPresent,
  loadEnrichedLoreIndexFromDb,
} from "./enriched-store.ts";
import {
  buildLoreEntryEmbeddingText,
  computeLoreEntryContentHash as computeRawContentHash,
  reindexLorebook,
} from "./index-store.ts";
import {
  createLorebook,
  createLorebookEntry,
  deleteLorebook,
  deleteLorebookEntry,
  updateLorebookEntry,
} from "./service.ts";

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

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "parallax-m0011-"));
  tempDirs.push(dir);
  return dir;
}

function makeBookInput(name: string, characterId: string | null = null) {
  return {
    name,
    description: "",
    characterId,
    scanDepth: 6,
    tokenBudget: 2048,
    recursiveScanning: false,
    enabled: true,
    staticPrefixMode: "auto" as const,
  };
}

function makeEntryInput(name: string, keys: string[], content: string, enabled = true) {
  return {
    name,
    keys,
    secondaryKeys: [] as string[],
    content,
    enabled,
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

function makeFakeProvider(id: string, defaultModel: string): ProviderSecretRecord {
  return {
    id,
    name: id,
    kind: "openai-compatible",
    baseUrl: "https://example.test/v1",
    apiKey: "test-key",
    defaultModel,
    useOutboundProxy: false,
    isBuiltin: false,
  };
}

function makeEmbeddingResponse(vectors: readonly number[][], model: string): Response {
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
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

const SAFE_LOOKUP = async () => [{ address: "93.184.216.34", family: 4 as const }];

describe("migration 0011 — unified SQLite lorebook enriched index", () => {
  it("losslessly upgrades v10 lorebook_entry_embeddings rows and enforces tuple CHECK constraints", () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(
      db,
      MIGRATIONS.filter((m) => m.version <= 10),
    );

    const book = createLorebook(db, makeBookInput("旧版世界书"));
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("青铜灯塔", ["灯塔"], "港口北侧的百年青铜灯塔。"),
    );
    const legacyVec = float32ToBuffer(new Float32Array([0.25, 0.5, -0.5, 0.75]));
    const now = 1_770_000_000_000;
    db.prepare(
      `INSERT INTO lorebook_entry_embeddings (
         entry_id, lorebook_id, content_hash, embedding_model, embedding_dim, embedding_blob, updated_at_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ).run(entry.id, book.id, "hash_v10", "legacy-embed-v1", 4, legacyVec, now);

    // Upgrade to latest (including 0011)
    runMigrations(db);
    const versionRow = db
      .prepare("SELECT MAX(version) AS v FROM schema_migrations")
      .get() as { v: number };
    expect(versionRow.v).toBeGreaterThanOrEqual(11);
    expect(db.pragma("foreign_keys", { simple: true })).toBe(1);

    const migrated = db
      .prepare(
        `SELECT entry_id, lorebook_id, content_hash, embedding_source, embedding_model,
                embedding_dim, embedding_blob, enriched_content_hash, updated_at_ms
         FROM lorebook_entry_embeddings
         WHERE entry_id = ?`,
      )
      .get(entry.id) as {
      entry_id: string;
      lorebook_id: string;
      content_hash: string;
      embedding_source: string;
      embedding_model: string | null;
      embedding_dim: number | null;
      embedding_blob: Buffer | null;
      enriched_content_hash: string | null;
      updated_at_ms: number;
    };
    expect(migrated.entry_id).toBe(entry.id);
    expect(migrated.lorebook_id).toBe(book.id);
    expect(migrated.content_hash).toBe("hash_v10");
    expect(migrated.embedding_source).toBe("raw");
    expect(migrated.embedding_model).toBe("legacy-embed-v1");
    expect(migrated.embedding_dim).toBe(4);
    expect(migrated.embedding_blob?.equals(legacyVec)).toBe(true);
    expect(migrated.enriched_content_hash).toBeNull();
    expect(migrated.updated_at_ms).toBe(now);

    const entry2 = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("潮汐钟", ["钟楼"], "每逢满潮自动报时的铁钟。"),
    );
    // Partial embedding tuple must be rejected by CHECK constraint.
    expect(() =>
      db
        .prepare(
          `INSERT INTO lorebook_entry_embeddings (
             entry_id, lorebook_id, content_hash, embedding_source, embedding_model, updated_at_ms
           ) VALUES (?, ?, 'h2', 'raw', 'm1', ?)`,
        )
        .run(entry2.id, book.id, now),
    ).toThrow();
    // Partial enriched metadata tuple must be rejected by CHECK constraint.
    expect(() =>
      db
        .prepare(
          `INSERT INTO lorebook_entry_embeddings (
             entry_id, lorebook_id, content_hash, embedding_source, enriched_content_hash, updated_at_ms
           ) VALUES (?, ?, 'h2', 'raw', 'eh2', ?)`,
        )
        .run(entry2.id, book.id, now),
    ).toThrow();
  });

  it("persists enriched metadata + binary float32 blobs, lazy-loads vectors, preserves enriched rows during reindex until edited, and cascades on delete", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const bookA = createLorebook(db, makeBookInput("云雀里"));
    const bookB = createLorebook(db, makeBookInput("保留设定书"));
    const entry1 = createLorebookEntry(
      db,
      bookA.id,
      makeEntryInput("焙茶生椰", ["饮品"], "巷口茶铺的招牌冷饮，三十四元。"),
    );
    const entry2 = createLorebookEntry(
      db,
      bookA.id,
      makeEntryInput("蓄水池", ["水塔"], "地下蓄水池西侧存有备用垫片。"),
    );
    const entryB = createLorebookEntry(
      db,
      bookB.id,
      makeEntryInput("港务站", ["电台"], "负责播报航期变更。"),
    );

    const embedSlot: ResolvedSlotProvider = {
      provider: makeFakeProvider("prov_embed", "qwen-embed-4d"),
      modelId: "qwen-embed-4d",
    };

    const resA = await enrichLorebookIndexInDb({
      db,
      lorebookId: bookA.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        makeEmbeddingResponse(
          [
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
          ],
          "qwen-embed-4d",
        ),
    });
    expect(resA).toMatchObject({
      lorebookId: bookA.id,
      total: 2,
      enriched: 2,
      reused: 0,
      embedded: 2,
      failed: 0,
      indexModel: "heuristic-v1",
      embeddingModel: "qwen-embed-4d",
    });

    await enrichLorebookIndexInDb({
      db,
      lorebookId: bookB.id,
      textProvider: null,
      embeddingProvider: null,
    });

    const rawRow = db
      .prepare(
        `SELECT embedding_source, embedding_dim, length(embedding_blob) AS blob_bytes
         FROM lorebook_entry_embeddings
         WHERE entry_id = ?`,
      )
      .get(entry1.id) as {
      embedding_source: string;
      embedding_dim: number;
      blob_bytes: number;
    };
    expect(rawRow).toEqual({
      embedding_source: "enriched",
      embedding_dim: 4,
      blob_bytes: 16,
    });

    // Metadata-only load omits embedding vectors; full load restores float32 values.
    const metaOnly = loadEnrichedLoreIndexFromDb(db, [bookA.id], {
      includeEmbeddings: false,
    });
    expect(metaOnly.entries[entry1.id]?.summary).toContain("招牌冷饮");
    expect(metaOnly.entries[entry1.id]?.embedding).toBeUndefined();

    const withVec = loadEnrichedLoreIndexFromDb(db, [bookA.id], {
      includeEmbeddings: true,
    });
    expect(withVec.entries[entry1.id]?.embedding?.model).toBe("qwen-embed-4d");
    expect(withVec.entries[entry1.id]?.embedding?.dim).toBe(4);
    expect(withVec.entries[entry1.id]?.embedding?.vector[0]).toBeCloseTo(0.1, 5);

    // Re-running reindexLorebook without content edits must preserve enriched embeddings (0 HTTP calls).
    let reindexFetchCalls = 0;
    const warmSkip = await reindexLorebook(
      {
        db,
        resolveEmbeddingProvider: () => embedSlot,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => {
          reindexFetchCalls += 1;
          return makeEmbeddingResponse([[1, 0, 0, 0]], "qwen-embed-4d");
        },
      },
      bookA.id,
    );
    expect(warmSkip.skipped).toBe(2);
    expect(warmSkip.embedded).toBe(0);
    expect(reindexFetchCalls).toBe(0);

    // Editing entry1 invalidates its enriched metadata; a failing reindex clears the stale embedding blob.
    updateLorebookEntry(db, entry1.id, {
      content: "茶铺已停售焙茶生椰，改卖桂花乌龙。",
    });
    const failedWarm = await reindexLorebook(
      {
        db,
        resolveEmbeddingProvider: () => embedSlot,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => new Response("boom", { status: 500 }),
      },
      bookA.id,
      { maxRetries: 0, retryDelayMs: 0 },
    );
    expect(failedWarm.failed).toBe(1);
    expect(failedWarm.skipped).toBe(1);
    const clearedRow = db
      .prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?")
      .get(entry1.id);
    expect(clearedRow).toBeUndefined();

    // Deleting a single entry cascades cleanly.
    deleteLorebookEntry(db, entry2.id);
    expect(
      db
        .prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .get(entry2.id),
    ).toBeUndefined();

    // Deleting bookA leaves bookB's metadata-only row intact; deleting bookB removes it.
    deleteLorebook(db, bookA.id);
    expect(
      db
        .prepare(
          "SELECT entry_id, embedding_blob FROM lorebook_entry_embeddings WHERE entry_id = ?",
        )
        .get(entryB.id),
    ).toEqual({ entry_id: entryB.id, embedding_blob: null });

    deleteLorebook(db, bookB.id);
    const remaining = db
      .prepare("SELECT COUNT(*) AS c FROM lorebook_entry_embeddings")
      .get() as { c: number };
    expect(remaining.c).toBe(0);
  });

  it("skips overwriting a row edited concurrently while enrich HTTP work is in flight", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const book = createLorebook(db, makeBookInput("并发测试书"));
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("旧标题", ["旧键"], "初始正文内容。"),
    );
    const embedSlot: ResolvedSlotProvider = {
      provider: makeFakeProvider("prov_embed", "embed-v1"),
      modelId: "embed-v1",
    };

    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => {
        updateLorebookEntry(db, entry.id, {
          content: "请求在途期间被玩家改成的新正文。",
        });
        return makeEmbeddingResponse([[0.2, 0.4, 0.6, 0.8]], "embed-v1");
      },
    });

    const row = db
      .prepare("SELECT entry_id FROM lorebook_entry_embeddings WHERE entry_id = ?")
      .get(entry.id);
    expect(row).toBeUndefined();
  });

  it("imports matching active legacy JSON entries once, renames to .migrated, stays idempotent, and leaves corrupt JSON untouched", () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const char = createCharacter(
      { db },
      {
        name: "顾砚",
        description: "守塔人",
        personality: "",
        scenario: "",
        firstMes: "你好",
        alternateGreetings: [],
        mesExample: "",
        systemPrompt: "",
        postHistoryInstructions: "",
        creatorNotes: "",
        tags: [],
        creator: "",
        characterVersion: "1.0",
      },
    );
    const book = createLorebook(db, makeBookInput("灯塔志", char.id));
    const freshEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("雾号气阀", ["VH-4082"], "{{char}}负责维护的雾号气阀。"),
    );
    const staleEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("补给船", ["航期"], "改派海燕号。"),
    );
    const disabledEntry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("禁用词条", ["草稿"], "不应导入。", false),
    );

    const freshHash = computeEnrichedContentHash(book.name, freshEntry, char.name);
    const disabledHash = computeEnrichedContentHash(book.name, disabledEntry, char.name);
    const legacy: EnrichedLoreIndexFile = {
      schemaVersion: 1,
      entries: {
        [freshEntry.id]: {
          entryId: freshEntry.id,
          lorebookId: book.id,
          contentHash: freshHash,
          title: "雾号气阀",
          aliases: ["黄铜气阀", "汽笛阀"],
          summary: "顾砚维护的雾号气阀参数。",
          searchText: "雾号气阀 | 黄铜气阀 / 汽笛阀 — 顾砚维护的雾号气阀参数。",
          indexModel: "deepseek-v4",
          updatedAtMs: 1_770_000_001_000,
          embedding: { model: "qwen-4096", dim: 3, vector: [0.3, 0.4, 0.5] },
        },
        [staleEntry.id]: {
          entryId: staleEntry.id,
          lorebookId: book.id,
          contentHash: "stale-hash",
          title: "补给船",
          aliases: ["白鹭号"],
          summary: "旧航期。",
          searchText: "补给船 — 旧航期。",
          indexModel: "deepseek-v4",
          updatedAtMs: 1_770_000_001_000,
        },
        [disabledEntry.id]: {
          entryId: disabledEntry.id,
          lorebookId: book.id,
          contentHash: disabledHash,
          title: "禁用词条",
          aliases: [],
          summary: "草稿",
          searchText: "禁用词条",
          indexModel: "deepseek-v4",
          updatedAtMs: 1_770_000_001_000,
        },
        ent_orphan: {
          entryId: "ent_orphan",
          lorebookId: "lbk_deleted",
          contentHash: "orphan",
          title: "孤儿",
          aliases: [],
          summary: "孤儿词条",
          searchText: "孤儿",
          indexModel: "deepseek-v4",
          updatedAtMs: 1_770_000_001_000,
        },
      },
    };

    const dir = makeTempDir();
    const jsonPath = join(dir, "lore-enriched-index.json");
    saveEnrichedLoreIndex(jsonPath, legacy);

    const first = importLegacyEnrichedLoreIndexIfPresent(db, jsonPath);
    expect(first).toEqual({ imported: 1, skipped: 3, renamed: true });
    expect(existsSync(jsonPath)).toBe(false);
    expect(existsSync(`${jsonPath}.migrated`)).toBe(true);

    const loaded = loadEnrichedLoreIndexFromDb(db, [book.id], {
      includeEmbeddings: true,
    });
    expect(Object.keys(loaded.entries)).toEqual([freshEntry.id]);
    expect(loaded.entries[freshEntry.id]?.aliases).toEqual(["黄铜气阀", "汽笛阀"]);
    expect(loaded.entries[freshEntry.id]?.embedding?.vector[2]).toBeCloseTo(0.5, 5);

    const expectedRawHash = computeRawContentHash(
      buildLoreEntryEmbeddingText({
        bookName: book.name,
        entryName: freshEntry.name,
        keys: freshEntry.keys,
        content: freshEntry.content,
        boundCharName: char.name,
      }),
    );
    const dbRawHash = (
      db
        .prepare("SELECT content_hash FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .get(freshEntry.id) as { content_hash: string }
    ).content_hash;
    expect(dbRawHash).toBe(expectedRawHash);

    // Re-dropping an older legacy file must not clobber already-imported SQLite metadata.
    saveEnrichedLoreIndex(jsonPath, {
      schemaVersion: 1,
      entries: {
        [freshEntry.id]: {
          ...legacy.entries[freshEntry.id]!,
          summary: "不应覆盖的旧摘要。",
        },
      },
    });
    const second = importLegacyEnrichedLoreIndexIfPresent(db, jsonPath);
    expect(second).toEqual({ imported: 0, skipped: 1, renamed: true });
    expect(
      loadEnrichedLoreIndexFromDb(db, [book.id]).entries[freshEntry.id]?.summary,
    ).toBe("顾砚维护的雾号气阀参数。");

    // Corrupt legacy JSON must remain untouched on disk and avoid leaking directory path in stderr.
    const corruptPath = join(dir, "corrupt-index.json");
    writeFileSync(corruptPath, "{not-valid-json", "utf8");
    const stderrChunks: string[] = [];
    const origWrite = process.stderr.write.bind(process.stderr);
    process.stderr.write = ((chunk: string | Uint8Array) => {
      stderrChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
      return true;
    }) as typeof process.stderr.write;
    try {
      const corruptRes = importLegacyEnrichedLoreIndexIfPresent(db, corruptPath);
      expect(corruptRes).toEqual({ imported: 0, skipped: 0, renamed: false });
    } finally {
      process.stderr.write = origWrite;
    }
    expect(readFileSync(corruptPath, "utf8")).toBe("{not-valid-json");
    expect(stderrChunks.join("")).not.toContain(dir);
  });

  it("enables POST /api/lorebooks/:id/enrich-index on in-memory runtimes via SQLite storage", async () => {
    const rt = createServerRuntime();
    runtimes.push(rt);

    const createRes = await rt.app.request("/api/lorebooks", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: "内存世界书" }),
    });
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as { id: string };

    await rt.app.request(`/api/lorebooks/${created.id}/entries`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(makeEntryInput("白银之钥", ["钥匙"], "开启地下档案室的古老钥匙。")),
    });

    const okRes = await rt.app.request(`/api/lorebooks/${created.id}/enrich-index`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ includeEmbeddings: false }),
    });
    expect(okRes.status).toBe(200);
    expect(await okRes.json()).toMatchObject({
      lorebookId: created.id,
      total: 1,
      enriched: 1,
      reused: 0,
      failed: 0,
      indexModel: "heuristic-v1",
    });

    const countBefore = (
      rt.db
        .prepare("SELECT COUNT(*) AS c FROM lorebook_entry_embeddings WHERE lorebook_id = ?")
        .get(created.id) as { c: number }
    ).c;
    expect(countBefore).toBe(1);

    const delRes = await rt.app.request(`/api/lorebooks/${created.id}`, {
      method: "DELETE",
    });
    expect(delRes.status).toBe(204);
    const countAfter = (
      rt.db
        .prepare("SELECT COUNT(*) AS c FROM lorebook_entry_embeddings WHERE lorebook_id = ?")
        .get(created.id) as { c: number }
    ).c;
    expect(countAfter).toBe(0);
  });

  it("ignores raw embeddings when loading enriched index and never relabels raw rows as enriched on reuse", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const book = createLorebook(db, makeBookInput("双源隔离世界书"));
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("雾塔钟摆", ["钟摆"], "每逢大雾自动鸣响的黄铜钟摆。"),
    );
    const embedSlot: ResolvedSlotProvider = {
      provider: makeFakeProvider("prov_embed", "embed-4d"),
      modelId: "embed-4d",
    };

    // 1) Seed a raw-source embedding via reindexLorebook.
    const reindexRes = await reindexLorebook(
      {
        db,
        resolveEmbeddingProvider: () => embedSlot,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => makeEmbeddingResponse([[1, 0, 0, 0]], "embed-4d"),
      },
      book.id,
      { maxRetries: 0 },
    );
    expect(reindexRes.embedded).toBe(1);

    // 2) Enrich metadata without embedding provider -> preserves raw embedding alongside fresh enriched metadata.
    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: null,
    });

    const loadedEnriched = loadEnrichedLoreIndexFromDb(db, [book.id], {
      includeEmbeddings: true,
    });
    expect(loadedEnriched.entries[entry.id]?.summary).toContain("黄铜钟摆");
    expect(loadedEnriched.entries[entry.id]?.embedding).toBeUndefined();

    // 3) Re-running enrich with an active embedding provider must embed rewritten text instead of relabeling the raw vector.
    let embedCalls = 0;
    const enrichRes = await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => {
        embedCalls += 1;
        return makeEmbeddingResponse([[0, 1, 0, 0]], "embed-4d");
      },
    });
    expect(embedCalls).toBe(1);
    expect(enrichRes.embedded).toBe(1);
    const upgraded = loadEnrichedLoreIndexFromDb(db, [book.id], {
      includeEmbeddings: true,
    });
    expect(upgraded.entries[entry.id]?.embedding?.vector[1]).toBeCloseTo(1, 5);
  });

  it("preserves hash-matching raw or enriched embeddings on transient embedding failure and clears stale blobs after edits", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const book = createLorebook(db, makeBookInput("失败保旧世界书"));
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("潮汐闸门", ["闸门"], "控制旧港水位升降的铸铁闸门。"),
    );
    const embedSlot: ResolvedSlotProvider = {
      provider: makeFakeProvider("prov_embed", "embed-4d"),
      modelId: "embed-4d",
    };
    const failingFetch = async () => new Response("upstream down", { status: 500 });

    // Seed raw embedding.
    await reindexLorebook(
      {
        db,
        resolveEmbeddingProvider: () => embedSlot,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => makeEmbeddingResponse([[0.9, 0.1, 0, 0]], "embed-4d"),
      },
      book.id,
      { maxRetries: 0 },
    );

    // 1) Initial enrich fails embedding -> keep hash-matching raw embedding intact (do not null or relabel).
    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: failingFetch,
    });
    const afterRawEnrichFail = db
      .prepare(
        "SELECT embedding_source, embedding_model, embedding_dim, embedding_blob FROM lorebook_entry_embeddings WHERE entry_id = ?",
      )
      .get(entry.id) as {
      embedding_source: string;
      embedding_model: string | null;
      embedding_dim: number | null;
      embedding_blob: Buffer | null;
    };
    expect(afterRawEnrichFail.embedding_source).toBe("raw");
    expect(afterRawEnrichFail.embedding_model).toBe("embed-4d");
    expect(afterRawEnrichFail.embedding_dim).toBe(4);
    expect(afterRawEnrichFail.embedding_blob).not.toBeNull();

    // 2) Successful enrich upgrades row to enriched; subsequent forced enrich failure preserves enriched vector.
    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => makeEmbeddingResponse([[0, 0, 0.8, 0.6]], "embed-4d"),
    });
    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      force: true,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: failingFetch,
    });
    const afterForceFail = loadEnrichedLoreIndexFromDb(db, [book.id], {
      includeEmbeddings: true,
    });
    expect(afterForceFail.entries[entry.id]?.embedding?.vector[2]).toBeCloseTo(0.8, 5);

    // 3) Content change + embedding failure must clear the stale vector fail-closed.
    updateLorebookEntry(db, entry.id, {
      content: "潮汐闸门已改建为全自动蒸汽泄洪装置。",
    });
    await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: failingFetch,
    });
    const afterEditFail = db
      .prepare(
        "SELECT embedding_model, embedding_dim, embedding_blob FROM lorebook_entry_embeddings WHERE entry_id = ?",
      )
      .get(entry.id) as {
      embedding_model: string | null;
      embedding_dim: number | null;
      embedding_blob: Buffer | null;
    };
    expect(afterEditFail).toEqual({
      embedding_model: null,
      embedding_dim: null,
      embedding_blob: null,
    });
  });

  it("embeds contextual body text alongside summary and refreshes legacy summary-only vectors on normal rebuild while reusing summaries", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    const book = createLorebook(db, makeBookInput("星港人物志"));
    const bodyText =
      "基本信息：性别男，身高188cm。\n" +
      "外貌：生有黑白相间长发与异色瞳，身后拖着一条修长白色龙尾。\n" +
      `${"议会纪要与星港航务条款。".repeat(120)}`;
    const entry = createLorebookEntry(
      db,
      book.id,
      makeEntryInput("白曜", ["次席"], bodyText),
    );
    const embedSlot: ResolvedSlotProvider = {
      provider: makeFakeProvider("prov_embed", "embed-4d"),
      modelId: "embed-4d",
    };

    // 1. Seed a legacy summary-only row (same contentHash + same embeddingModel, old search_text without body).
    const enrichedHash = computeEnrichedContentHash(book.name, {
      name: entry.name,
      keys: entry.keys,
      secondaryKeys: entry.secondaryKeys,
      content: entry.content,
    });
    const rawHash = computeRawContentHash(
      buildLoreEntryEmbeddingText({
        bookName: book.name,
        entryName: entry.name,
        keys: entry.keys,
        content: entry.content,
        boundCharName: null,
      }),
    );
    const legacySearchText = "白曜\n别名: 白曜 / 次席\n特征: 星港议会次席，擅推演布局。";
    const legacyBlob = float32ToBuffer(new Float32Array([0.1, 0.1, 0.1, 0.1]));
    db.prepare(
      `INSERT INTO lorebook_entry_embeddings (
         entry_id, lorebook_id, content_hash, embedding_source,
         embedding_model, embedding_dim, embedding_blob,
         enriched_content_hash, enriched_title, aliases_json,
         summary, search_text, index_model, enriched_updated_at_ms, updated_at_ms
       ) VALUES (?, ?, ?, 'enriched', 'embed-4d', 4, ?, ?, ?, ?, ?, ?, 'heuristic-v1', 1000, 1000)`,
    ).run(
      entry.id,
      book.id,
      rawHash,
      legacyBlob,
      enrichedHash,
      "白曜",
      JSON.stringify(["次席"]),
      "星港议会次席，擅推演布局。",
      legacySearchText,
    );

    // 2. If embedding HTTP fails transiently during normal rebuild, legacy search_text stays stale so next rebuild retries.
    const failedRes = await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => new Response("upstream error", { status: 503 }),
    });
    expect(failedRes.reused).toBe(1);
    expect(failedRes.enriched).toBe(0);
    expect(failedRes.embedded).toBe(0);

    // 3. Normal rebuild (force=false) reuses existing summary (0 LLM work) yet refreshes stale vector with contextual body!
    const sentInputs: string[] = [];
    const upgradedRes = await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async (_url, init) => {
        const parsed = JSON.parse(String(init?.body)) as { input: string[] };
        sentInputs.push(...parsed.input);
        return makeEmbeddingResponse([[0.2, 0.4, 0.6, 0.8]], "embed-4d");
      },
    });
    expect(upgradedRes.reused).toBe(1);
    expect(upgradedRes.enriched).toBe(0);
    expect(upgradedRes.embedded).toBe(1);
    expect(sentInputs).toHaveLength(1);
    expect(sentInputs[0]).toContain("星港议会次席，擅推演布局。");
    expect(sentInputs[0]).toContain("黑白相间长发");
    expect(sentInputs[0]).toContain("白色龙尾");
    expect(Array.from(sentInputs[0]!).length).toBeLessThanOrEqual(1_450);

    const afterUpgrade = loadEnrichedLoreIndexFromDb(db, [book.id], {
      includeEmbeddings: true,
    });
    expect(afterUpgrade.entries[entry.id]?.summary).toBe("星港议会次席，擅推演布局。");
    expect(afterUpgrade.entries[entry.id]?.embedding?.vector[3]).toBeCloseTo(0.8, 5);

    // 4. Subsequent normal rebuild is 100% idempotent (0 embedding HTTP calls).
    let secondCalls = 0;
    const warmRes = await enrichLorebookIndexInDb({
      db,
      lorebookId: book.id,
      textProvider: null,
      embeddingProvider: embedSlot,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => {
        secondCalls += 1;
        return makeEmbeddingResponse([[1, 0, 0, 0]], "embed-4d");
      },
    });
    expect(warmRes.reused).toBe(1);
    expect(warmRes.embedded).toBe(0);
    expect(secondCalls).toBe(0);
  });
});
