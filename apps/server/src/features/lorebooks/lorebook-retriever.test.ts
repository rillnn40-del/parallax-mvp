import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import { describe, expect, it } from "vitest";
import { formatOpenAiEmbeddingInput } from "../memory/embeddings.ts";
import {
  type EnrichedLoreIndexFile,
  searchEnrichedLorebookIndex,
} from "./enriched-index.ts";
import {
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE,
  buildKwicSnippet,
  retrieveLorebooksBm25f,
  tokenizeQueryForBm25f,
} from "./bm25f-retriever.ts";
import {
  type ArchivistToolResultWithStructured,
  createArchivistTools,
} from "../runtime/archivist-tools.ts";
import { createMainActorRetrievalTools } from "../runtime/tool-retrieval.ts";
import { closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { expandLorebookEntryDetail } from "./search.ts";

function makeEntry(
  overrides: Partial<LorebookEntryDto> & Pick<LorebookEntryDto, "id" | "name" | "content">,
): LorebookEntryDto {
  return {
    lorebookId: overrides.lorebookId ?? "lbk_test",
    uid: overrides.uid ?? "1",
    keys: overrides.keys ?? [],
    secondaryKeys: overrides.secondaryKeys ?? [],
    enabled: overrides.enabled ?? true,
    constant: overrides.constant ?? false,
    selective: false,
    selectiveLogic: 0,
    useRegex: false,
    caseSensitive: false,
    preventRecursion: false,
    excludeRecursion: false,
    matchWholeWords: false,
    insertionOrder: overrides.insertionOrder ?? 100,
    position: "before_char",
    depth: 4,
    sticky: 0,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
    ...overrides,
  };
}

function makeBook(
  entries: LorebookEntryDto[],
  overrides: Partial<LorebookDto> = {},
): LorebookDto {
  return {
    id: overrides.id ?? "lbk_test",
    name: overrides.name ?? "潮汐档案",
    description: "",
    characterId: null,
    sourceKind: "manual",
    staticPrefixMode: "auto",
    scanDepth: 4,
    tokenBudget: 8192,
    recursiveScanning: false,
    enabled: overrides.enabled ?? true,
    version: overrides.version ?? 1,
    createdAtMs: 1_000,
    updatedAtMs: overrides.updatedAtMs ?? 1_000,
    entries,
  };
}

function makeEnrichedIndex(
  items: Array<{
    readonly entryId: string;
    readonly lorebookId?: string;
    readonly title: string;
    readonly aliases?: string[];
    readonly summary: string;
    readonly vector?: number[];
    readonly model?: string;
  }>,
): EnrichedLoreIndexFile {
  const entries: EnrichedLoreIndexFile["entries"] = {};
  for (const item of items) {
    entries[item.entryId] = {
      entryId: item.entryId,
      lorebookId: item.lorebookId ?? "lbk_test",
      contentHash: `hash_${item.entryId}`,
      title: item.title,
      aliases: item.aliases ?? [],
      summary: item.summary,
      searchText: `${item.title}\n${(item.aliases ?? []).join(" ")}\n${item.summary}`,
      indexModel: "mock-index",
      updatedAtMs: 2_000,
      ...(item.vector
        ? {
            embedding: {
              model: item.model ?? "mock-embed",
              dim: item.vector.length,
              vector: item.vector,
            },
          }
        : {}),
    };
  }
  return { schemaVersion: 1, entries };
}

function unitVec(x: number, y: number, z = 0): Float32Array {
  const norm = Math.hypot(x, y, z) || 1;
  return Float32Array.from([x / norm, y / norm, z / norm]);
}

describe("bm25f-retriever core invariants", () => {
  it("R1 & R2: ranks multi-attribute intersection above single broad-species alias hits", () => {
    const entries = [
      makeEntry({
        id: "e_broad_alias",
        name: "潮生",
        keys: ["潮生", "深澜族"],
        content: "深澜族年轻观测员，淡蓝短发，使用透明长伞。",
      }),
      makeEntry({
        id: "e_target",
        name: "汐岚",
        keys: ["汐岚", "执政官"],
        content: "深澜族技术执政官，淡蓝长发，武器是一柄淡紫蓝大剑，性格温和。",
      }),
      makeEntry({
        id: "e_gs_silver",
        name: "白礁",
        keys: ["白礁"],
        content: "深澜族巡猎者，银白长发，手持黑色大剑。",
      }),
      ...Array.from({ length: 8 }, (_, idx) =>
        makeEntry({
          id: `e_filler_${String(idx)}`,
          name: `海民${String(idx)}`,
          keys: [`海民${String(idx)}`],
          content: "深澜族普通港务员，擅长声呐测绘与修补潜水服，没有配备重型武器。",
        }),
      ),
    ];
    const book = makeBook(entries);
    const enriched = makeEnrichedIndex([
      {
        entryId: "e_broad_alias",
        title: "潮生",
        aliases: ["潮生", "深澜族", "长伞观测员"],
        summary: "深澜族少年，淡蓝短发，持透明长伞。",
      },
      {
        entryId: "e_target",
        title: "汐岚",
        aliases: ["汐岚", "技术执政官"],
        summary: "深澜族技术执政官，淡蓝长发，持淡紫蓝大剑。",
      },
      {
        entryId: "e_gs_silver",
        title: "白礁",
        aliases: ["白礁", "巡猎者"],
        summary: "深澜族巡猎者，银白长发，持黑色大剑。",
      },
      ...Array.from({ length: 8 }, (_, idx) => ({
        entryId: `e_filler_${String(idx)}`,
        title: `海民${String(idx)}`,
        aliases: [`海民${String(idx)}`],
        summary: "深澜族港务员，负责潜水服维护。",
      })),
    ]);

    for (const strategy of ["rrf", "rsf", "dbsf"] as const) {
      const result = retrieveLorebooksBm25f({
        books: [book],
        enrichedIndex: enriched,
        queryText: "深澜族 大剑 蓝发",
        queryEmbedding: null,
        strategy,
        limit: 5,
      });
      expect(result.hits[0]?.entry.id).toBe("e_target");
      expect(result.hits.slice(0, 2).map((h) => h.entry.id)).toEqual([
        "e_target",
        "e_gs_silver",
      ]);
    }
  });

  it("R2: prevents stuffed group alias lists from outranking exact entity entry", () => {
    const book = makeBook([
      makeEntry({
        id: "e_org",
        name: "海渊卫队",
        keys: ["海渊卫队"],
        content: "深澜海域的远征战士组织，成员包括岚歌、白礁、霜帆等。",
      }),
      makeEntry({
        id: "e_char",
        name: "岚歌",
        keys: ["岚歌"],
        content: "海渊卫队成员，银发红瞳，独行剑士。",
      }),
      makeEntry({
        id: "e_partial",
        name: "阿岚羽",
        keys: ["阿岚羽"],
        content: "北境斥候，使用短弓。",
      }),
    ]);
    const enriched = makeEnrichedIndex([
      {
        entryId: "e_org",
        title: "海渊卫队",
        aliases: ["海渊卫队", "远征队", "深渊卫", "岚歌", "白礁", "霜帆", "寒潮", "礁石"],
        summary: "深澜改造战士组织。",
      },
      {
        entryId: "e_char",
        title: "岚歌",
        aliases: ["岚歌"],
        summary: "深澜剑士，持重剑。",
      },
      {
        entryId: "e_partial",
        title: "阿岚羽",
        aliases: ["阿岚羽"],
        summary: "北境斥候，持短弓。",
      },
    ]);

    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex: enriched,
      queryText: "岚歌",
      queryEmbedding: null,
      limit: 3,
    });
    expect(res.hits[0]?.entry.id).toBe("e_char");
  });

  it("R3: avoids a hard 0.42 cosine drop cliff during hybrid fusion while gating zero-lexical noise", () => {
    const book = makeBook([
      makeEntry({
        id: "e_exact",
        name: "斯卡琳",
        content: "远航护卫队长，使用重型断浪剑。",
      }),
      makeEntry({
        id: "e_partial",
        name: "阿斯卡洛",
        content: "沙海情报官，擅长双匕首潜行。",
      }),
      makeEntry({
        id: "e_noise",
        name: "木工守则",
        content: "船舱松木地板每季度需要上桐油防潮。",
      }),
      makeEntry({
        id: "e_semantic",
        name: "赤纹铸师",
        content: "擅长高温冶金与打造兵器，爱拍怪兽短片。",
      }),
    ]);
    const qVec = unitVec(1, 0);
    // e_exact sits just below 0.42 (~0.41); e_partial sits just above (~0.43); e_noise sits far below (~0.10).
    const enriched = makeEnrichedIndex([
      {
        entryId: "e_exact",
        title: "斯卡琳",
        aliases: ["斯卡琳"],
        summary: "远航护卫队长。",
        vector: Array.from(unitVec(0.41, Math.sqrt(1 - 0.41 * 0.41))),
      },
      {
        entryId: "e_partial",
        title: "阿斯卡洛",
        aliases: ["阿斯卡洛"],
        summary: "沙海情报官。",
        vector: Array.from(unitVec(0.43, Math.sqrt(1 - 0.43 * 0.43))),
      },
      {
        entryId: "e_noise",
        title: "木工守则",
        aliases: ["木工守则"],
        summary: "船舱松木地板保养。",
        vector: Array.from(unitVec(0.1, Math.sqrt(1 - 0.01))),
      },
      {
        entryId: "e_semantic",
        title: "赤纹铸师",
        aliases: ["赤纹铸师"],
        summary: "高温冶金锻造师。",
        vector: Array.from(unitVec(0.82, Math.sqrt(1 - 0.82 * 0.82))),
      },
    ]);

    for (const strategy of ["rrf", "rsf", "dbsf"] as const) {
      const res = retrieveLorebooksBm25f({
        books: [book],
        enrichedIndex: enriched,
        queryText: "斯卡琳",
        queryEmbedding: { model: "mock-embed", vector: qVec },
        strategy,
        limit: 5,
      });
      expect(res.hits[0]?.entry.id).toBe("e_exact");
      expect(res.hits.some((h) => h.entry.id === "e_noise")).toBe(false);
    }

    // Pure-noise query with zero lexical match and low cosines returns empty.
    const empty = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex: enriched,
      queryText: "量子超导晶格",
      queryEmbedding: { model: "mock-embed", vector: unitVec(0, 0, 1) },
      limit: 5,
    });
    expect(empty.hits).toHaveLength(0);
  });

  it("R4: preserves standalone single-character CJK names in query and alias indexing", () => {
    const tokens = tokenizeQueryForBm25f("墨 画 渊");
    expect(tokens.some((t) => t.key === "w:墨" && t.weight >= 1)).toBe(true);

    const book = makeBook([
      makeEntry({
        id: "e_group",
        name: "渊",
        content: "古老巨兽本体，曾分化多位化身。",
      }),
      makeEntry({
        id: "e_peer",
        name: "执白",
        content: "渊的化身之一，擅长围棋推演。",
      }),
      makeEntry({
        id: "e_painter",
        name: "墨",
        content: "渊的第十一位化身，久居画卷之中的隐世画师。",
      }),
    ]);
    const enriched = makeEnrichedIndex([
      { entryId: "e_group", title: "渊", aliases: ["渊"], summary: "古老巨兽本体。" },
      { entryId: "e_peer", title: "执白", aliases: ["执白", "渊"], summary: "擅围棋的化身。" },
      { entryId: "e_painter", title: "墨", aliases: ["墨", "画师"], summary: "渊之化身，隐世画师，笔落成画。" },
    ]);

    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex: enriched,
      queryText: "墨 画 渊",
      queryEmbedding: null,
      limit: 3,
    });
    expect(res.hits[0]?.entry.id).toBe("e_painter");
  });

  it("R5: searches full entry body beyond 2400 chars and returns KWIC excerpt around the hit", () => {
    const padding = "港口每日潮汐记录与例行货舱巡检平稳无事。".repeat(160);
    expect(padding.length).toBeGreaterThan(2_800);
    const deepText = `${padding}第三十七夜，塔主启动了星港认证密钥并封锁了北翼闸门。${padding}`;
    const book = makeBook([
      makeEntry({
        id: "e_long",
        name: "雾塔主",
        content: deepText,
      }),
      makeEntry({
        id: "e_short",
        name: "北翼巡夜员",
        content: "负责北翼闸门换班登记。",
      }),
    ]);
    const enriched = makeEnrichedIndex([
      { entryId: "e_long", title: "雾塔主", aliases: ["雾塔主"], summary: "负责灯塔维护的年长学者。" },
      { entryId: "e_short", title: "北翼巡夜员", aliases: ["巡夜员"], summary: "港口普通守卫。" },
    ]);

    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex: enriched,
      queryText: "星港认证密钥",
      queryEmbedding: null,
      limit: 5,
    });
    expect(res.hits[0]?.entry.id).toBe("e_long");
    expect(res.hits[0]?.kwicSnippet).toContain("星港认证密钥");
    expect(Array.from(res.hits[0]?.kwicSnippet ?? "").length).toBeLessThanOrEqual(160);
  });

  it("enforces mustInclude across the full eligible corpus, respects muted/excluded IDs, and falls back softly when empty", () => {
    const book = makeBook([
      makeEntry({ id: "e_both", name: "霜刃", content: "来自北港的工匠，藏有黑曜纹章。" }),
      makeEntry({ id: "e_muted", name: "禁档霜刃", content: "来自北港的工匠，藏有黑曜纹章。" }),
      makeEntry({ id: "e_only_a", name: "北港货商", content: "北港北港北港茶叶商人。" }),
    ]);

    const strict = retrieveLorebooksBm25f({
      books: [book],
      queryText: "北港",
      mustInclude: ["北港", "黑曜纹章"],
      mutedIds: new Set(["e_muted"]),
      queryEmbedding: null,
      limit: 5,
    });
    expect(strict.mustIncludeStatus).toBe("matched");
    expect(strict.hits.map((h) => h.entry.id)).toEqual(["e_both"]);

    const relaxed = retrieveLorebooksBm25f({
      books: [book],
      queryText: "北港 商人",
      mustInclude: ["北港", "不存在的圣物"],
      queryEmbedding: null,
      limit: 5,
    });
    expect(relaxed.mustIncludeStatus).toBe("relaxed");
    expect(relaxed.hits.length).toBeGreaterThan(0);
    expect(relaxed.hits[0]?.entry.id).toBe("e_only_a");
  });

  it("delegates searchEnrichedLorebookIndex through the unified BM25F engine without clamping", () => {
    const book = makeBook([
      makeEntry({ id: "e_1", name: "赤轮", content: "粉发枢机，坐银色轮椅。" }),
      makeEntry({ id: "e_2", name: "粉雾", content: "粉发学徒，持木杖。" }),
      makeEntry({ id: "e_3", name: "粉砂", content: "粉发园丁，持花剪。" }),
    ]);
    const enriched = makeEnrichedIndex([
      { entryId: "e_1", title: "赤轮", summary: "粉发枢机，坐轮椅。" },
      { entryId: "e_2", title: "粉雾", summary: "粉发学徒，持木杖。" },
      { entryId: "e_3", title: "粉砂", summary: "粉发园丁，持花剪。" },
    ]);
    const hits = searchEnrichedLorebookIndex([book], enriched, "轮椅 粉发", null, { limit: 3 });
    expect(hits[0]?.entry.id).toBe("e_1");
  });

  it("buildKwicSnippet returns empty string when body has no lexical term hit", () => {
    const snippet = buildKwicSnippet("今天海面风平浪静。", new Map([["w:星辰", 4.2]]));
    expect(snippet).toBe("");
  });
});

describe("query instruction formatting & read_entry charOffset slicing", () => {
  it("R6: wraps OpenAI-compatible RETRIEVAL_QUERY only for prefix-instruction models or explicit overrides, idempotently", () => {
    expect(
      formatOpenAiEmbeddingInput("斯卡蒂", "Qwen/Qwen3-Embedding-8B", "RETRIEVAL_QUERY"),
    ).toMatch(/^Instruct: .+\nQuery: 斯卡蒂$/);
    expect(
      formatOpenAiEmbeddingInput("斯卡蒂", "Qwen/Qwen3-Embedding-8B", "RETRIEVAL_DOCUMENT"),
    ).toBe("斯卡蒂");
    expect(
      formatOpenAiEmbeddingInput("斯卡蒂", "Qwen/Qwen3-VL-Embedding-8B", "RETRIEVAL_QUERY"),
    ).toMatch(/^Instruct: .+\nQuery: 斯卡蒂$/);
    expect(
      formatOpenAiEmbeddingInput("斯卡蒂", "BAAI/bge-m3", "RETRIEVAL_QUERY"),
    ).toBe("斯卡蒂");
    expect(
      formatOpenAiEmbeddingInput(
        "斯卡蒂",
        "BAAI/bge-m3",
        "RETRIEVAL_QUERY",
        "Retrieve character entries.",
      ),
    ).toBe("Instruct: Retrieve character entries.\nQuery: 斯卡蒂");
    const preformatted = "Instruct: Custom\nQuery: 斯卡蒂";
    expect(
      formatOpenAiEmbeddingInput(preformatted, "Qwen/Qwen3-Embedding-8B", "RETRIEVAL_QUERY"),
    ).toBe(preformatted);
  });

  it("R7: slices long lorebook entries cleanly by Unicode code point with continuation offset", () => {
    const body = `开头😀段落。${"中段设定记录文字。".repeat(220)}结尾密文标记。`;
    const totalChars = Array.from(body).length;
    const entry = makeEntry({ id: "e_slice", name: "长卷", content: body });
    const book = makeBook([entry]);

    const first = expandLorebookEntryDetail(book, entry, {
      maxEntryTokens: 200,
      charOffset: 0,
    });
    expect(first.truncated).toBe(true);
    expect(first.totalChars).toBe(totalChars);
    expect(first.sliceStart).toBe(0);
    expect(first.nextCharOffset).toBe(first.sliceEnd);
    expect((first.sliceEnd ?? 0)).toBeGreaterThan(0);

    // Offset past surrogate pair at index 2 must never produce lone surrogates.
    const emojiOffset = expandLorebookEntryDetail(book, entry, {
      maxEntryTokens: 50,
      charOffset: 3,
    });
    expect(emojiOffset.content.startsWith("段落")).toBe(true);

    const tail = expandLorebookEntryDetail(book, entry, {
      maxEntryTokens: 200,
      charOffset: totalChars - 10,
    });
    expect(tail.truncated).toBe(false);
    expect(tail.nextCharOffset).toBeNull();
    expect(tail.content).toContain("结尾密文标记。");

    const eof = expandLorebookEntryDetail(book, entry, {
      maxEntryTokens: 200,
      charOffset: totalChars + 50,
    });
    expect(eof.content).toBe("");
    expect(eof.truncated).toBe(false);
    expect(eof.nextCharOffset).toBeNull();
  });

  it("wires mustInclude (strict + relaxed notice), KWIC snippets, and read_entry continuation hints in main-actor tools", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      const longTail = `${"常规巡航日志平稳无异常。".repeat(380)}终章暗语：潮汐零点开启。`;
      const book = makeBook([
        makeEntry({
          id: "e_strict",
          name: "汐岚",
          content: "深澜族技术执政官，淡蓝长发，武器是淡紫蓝大剑，常备星盘。",
        }),
        makeEntry({
          id: "e_other",
          name: "潮生",
          content: "深澜族港务员，淡蓝短发，负责维修水阀。",
        }),
        makeEntry({
          id: "e_muted",
          name: "封存执政官",
          content: "深澜族技术执政官，持有淡紫蓝大剑，属于静音测试条目。",
        }),
        makeEntry({
          id: "e_long",
          name: "漫长航志",
          content: longTail,
        }),
      ]);
      const enriched = makeEnrichedIndex([
        { entryId: "e_strict", title: "汐岚", aliases: ["汐岚", "执政官"], summary: "深澜族执政官，持淡紫蓝大剑。" },
        { entryId: "e_other", title: "潮生", aliases: ["潮生"], summary: "深澜族港务员。" },
        { entryId: "e_muted", title: "封存执政官", aliases: ["封存执政官"], summary: "静音条目，持大剑。" },
        { entryId: "e_long", title: "漫长航志", aliases: ["漫长航志"], summary: "长期航行记录。" },
      ]);
      const tools = createMainActorRetrievalTools({
        config: {
          arm: "rewritten_hybrid",
          includeStKeywords: false,
          isToolArm: true,
          usesCatalog: false,
          usesSearchTool: true,
        },
        sessionId: "sess_test",
        books: [book],
        enrichedIndex: enriched,
        memoryDeps: { db, resolveEmbeddingProvider: () => null },
        ancestryNodeIds: [],
        outOfWindowTurns: [],
        persistentOrOutOfWindowMemoryCount: 0,
        alreadyInjectedLoreIds: new Set(),
        mutedLoreIds: new Set(["e_muted"]),
        charName: "旁白",
        userName: "旅人",
        turnSeed: "seed_1",
        calibrationFactor: 1.0,
      });
      const readTool = tools.find((t) => t.name === "read_entry")!;
      const searchTool = tools.find((t) => t.name === "search_archive")!;

      const strictRes = (await searchTool.execute("c1", {
        query: "深澜族",
        scope: "lorebook",
        mustInclude: ["深澜族", "大剑"],
      })) as ArchivistToolResultWithStructured;
      expect(strictRes.details.refs.map((r) => r.id)).toEqual(["e_strict"]);
      const strictText = strictRes.content[0]?.type === "text" ? strictRes.content[0].text : "";
      expect(strictText).toContain("片段：");

      const relaxedRes = (await searchTool.execute("c2", {
        query: "深澜族 维修水阀",
        scope: "lorebook",
        mustInclude: ["深澜族", "失落王冠"],
      })) as ArchivistToolResultWithStructured;
      const relaxedText = relaxedRes.content[0]?.type === "text" ? relaxedRes.content[0].text : "";
      expect(relaxedText).toContain("未找到同时包含「深澜族」「失落王冠」的设定条目");
      expect(relaxedRes.details.refs.length).toBeGreaterThan(0);

      // Truncated read_entry outputs an explicit continuation offset pointing at the remaining text.
      const firstSlice = (await readTool.execute("c3", {
        kind: "lorebook",
        id: "e_long",
      })) as ArchivistToolResultWithStructured;
      const firstText = firstSlice.content[0]?.type === "text" ? firstSlice.content[0].text : "";
      const offsetMatch = /charOffset=(\d+)/.exec(firstText);
      expect(offsetMatch).not.toBeNull();
      const nextOffset = Number(offsetMatch![1]);

      const secondSlice = (await readTool.execute("c4", {
        kind: "lorebook",
        id: "e_long",
        charOffset: nextOffset,
      })) as ArchivistToolResultWithStructured;
      const secondText = secondSlice.content[0]?.type === "text" ? secondSlice.content[0].text : "";
      expect(secondText).toContain("终章暗语：潮汐零点开启。");
      expect(secondText).toContain("已至末尾");

      // prepareArguments strips unknown fields and enforces mustInclude array length <= 4.
      const baseSearch = createArchivistTools({
        sessionId: "sess_test",
        books: [book],
        memoryDeps: { db, resolveEmbeddingProvider: () => null },
        ancestryNodeIds: [],
        outOfWindowTurns: [],
        alreadyInjectedLoreIds: new Set(),
        mutedLoreIds: new Set(),
        charName: "旁白",
        userName: "旅人",
        turnSeed: "seed_1",
        calibrationFactor: 1.0,
      }).find((t) => t.name === "search_archive")!;
      const prepared = baseSearch.prepareArguments?.({
        query: "测试",
        mustInclude: ["一", "二", "三", "四", "五"],
        forActorFirewall: false,
      }) as Record<string, unknown>;
      expect(prepared["forActorFirewall"]).toBeUndefined();
      expect(prepared["mustInclude"]).toEqual(["一", "二", "三", "四"]);
    } finally {
      closeDatabase(db);
    }
  });

  it("balances whole-word CJK + internal bigram total weight to match English words while keeping OOV bigrams strong", () => {
    const book = makeBook([
      makeEntry({ id: "e_zh3", name: "魔法师", content: "魔法师" }),
      makeEntry({ id: "e_en", name: "wizard", content: "wizard" }),
      makeEntry({ id: "e_zh2", name: "学院", content: "学院" }),
      makeEntry({ id: "e_en2", name: "academy", content: "academy" }),
    ]);

    const zh3 = retrieveLorebooksBm25f({
      books: [book],
      queryText: "魔法师",
      queryEmbedding: null,
    }).hits[0];
    const en = retrieveLorebooksBm25f({
      books: [book],
      queryText: "wizard",
      queryEmbedding: null,
    }).hits[0];
    const zh2 = retrieveLorebooksBm25f({
      books: [book],
      queryText: "学院",
      queryEmbedding: null,
    }).hits[0];
    const en2 = retrieveLorebooksBm25f({
      books: [book],
      queryText: "academy",
      queryEmbedding: null,
    }).hits[0];

    expect(zh3?.bm25Score).toBeCloseTo(en!.bm25Score, 6);
    expect(zh2?.bm25Score).toBeCloseTo(en2!.bm25Score, 6);

    // Fragmented OOV names keep full strong bigram recall weight, while cross-word bridge
    // bigrams spanning two distinct multi-char words stay weak refinement-only tokens.
    const oovTokens = new Map(tokenizeQueryForBm25f("艾莉丝", true).map((t) => [t.key, t]));
    expect(oovTokens.get("b:艾莉")?.canTriggerStandalone).toBe(true);
    const astral = tokenizeQueryForBm25f("𠮷魔法学院", true);
    expect(astral.find((t) => t.key === "b:𠮷魔")?.canTriggerStandalone).toBe(true);
    expect(astral.find((t) => t.key === "b:法学")?.canTriggerStandalone).toBe(false);
    const bridgeTokens = new Map(tokenizeQueryForBm25f("魔法学院", true).map((t) => [t.key, t]));
    expect(bridgeTokens.get("b:法学")?.canTriggerStandalone).toBe(false);
    expect(bridgeTokens.get("b:法学")?.weight).toBeLessThan(oovTokens.get("b:艾莉")!.weight);
  });

  it("scores bigrams by their own document frequency and rejects incidental partial matches", () => {
    // 1. High-DF noise bigram (`b:的剑` in 6/20 docs) must not qualify unrelated docs below the vector gate,
    // while matching the actual entity (`艾莉丝`) qualifies cleanly.
    const entries: LorebookEntryDto[] = [];
    for (let i = 0; i < 20; i += 1) {
      entries.push(
        makeEntry({
          id: `e_${String(i).padStart(2, "0")}`,
          name: `条目${String(i)}`,
          content: i === 0 ? "艾莉丝拿着铁器" : i <= 6 ? "他打造的剑" : "无关记录内容",
        }),
      );
    }
    const book = makeBook(entries);
    const lowVecs = new Map<string, Float32Array>(
      entries.map((e) => [e.id, unitVec(0, 1)]),
    );

    const res = retrieveLorebooksBm25f({
      books: [book],
      vectorMap: lowVecs,
      vectorMapModel: "mock-embed",
      queryText: "艾莉丝的剑",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      limit: 20,
    });
    expect(res.hits.map((h) => h.entry.id)).toEqual(["e_00"]);

    // The two rare pairs occur equally often, despite different standalone character
    // frequencies. A lone pair in a long query is not enough for lexical admission;
    // the same two-character name remains searchable on its own.
    const rareGlueEntries: LorebookEntryDto[] = [];
    for (let i = 0; i < 20; i += 1) {
      rareGlueEntries.push(
        makeEntry({
          id: `g_${String(i).padStart(2, "0")}`,
          name: `笔录${String(i)}`,
          content:
            i === 0
              ? "艾莉拿着铁器"
              : i === 1
                ? "他打造的剑"
                : i <= 18
                  ? "桌上的木杯子"
                  : "无关记录内容",
        }),
      );
    }
    const glueBook = makeBook(rareGlueEntries);
    const glueVecs = new Map<string, Float32Array>(
      rareGlueEntries.map((e) => [e.id, unitVec(0, 1)]),
    );
    const glueRes = retrieveLorebooksBm25f({
      books: [glueBook],
      vectorMap: glueVecs,
      vectorMapModel: "mock-embed",
      queryText: "艾莉丝的剑",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      limit: 20,
    });
    expect(glueRes.queryTermIdfs.get("b:艾莉")).toBeGreaterThan(0);
    expect(glueRes.queryTermIdfs.get("b:的剑")).toBeCloseTo(glueRes.queryTermIdfs.get("b:艾莉")!);
    expect(glueRes.hits.some((h) => h.entry.id === "g_01")).toBe(false);
    const exact = retrieveLorebooksBm25f({ books: [glueBook], queryText: "艾莉", queryEmbedding: null });
    expect(exact.hits[0]?.entry.id).toBe("g_00");
  });

  it("breaks exact score ties using deterministic code-point order rather than localeCompare", () => {
    const book = makeBook([
      makeEntry({ id: "a_item", name: "alpha", content: "sharedterm" }),
      makeEntry({ id: "B_item", name: "alpha", content: "sharedterm" }),
    ]);

    const res = retrieveLorebooksBm25f({
      books: [book],
      queryText: "sharedterm",
      queryEmbedding: null,
    });

    // ASCII 'B' (66) precedes 'a' (97) in code-point order (reversed under en-US localeCompare).
    expect(res.hits.map((h) => h.entry.id)).toEqual(["B_item", "a_item"]);
  });

  it("property: lower-bound anchored RSF preserves IIA when low-scoring irrelevant candidates enter and avoids 2-item {1, 0} collapse", () => {
    // 1. Two nearly-identical documents in a 2-item corpus must NOT collapse to {1.0, 0.0}.
    const pairBook = makeBook([
      makeEntry({
        id: "e_a",
        name: "星港观测站",
        content: "位于北崖尽头的星港观测站负责记录潮汐周期与星象。",
      }),
      makeEntry({
        id: "e_b",
        name: "星港观测站日志",
        content: "位于北崖尽头的星港观测站负责记录潮汐周期与星象和气压。",
      }),
    ]);
    const pairVecs = new Map<string, Float32Array>([
      ["e_a", unitVec(0.9, Math.sqrt(1 - 0.81))],
      ["e_b", unitVec(0.89, Math.sqrt(1 - 0.89 * 0.89))],
    ]);
    const pairRes = retrieveLorebooksBm25f({
      books: [pairBook],
      vectorMap: pairVecs,
      vectorMapModel: "mock-embed",
      queryText: "星港观测站 潮汐",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      strategy: "rsf",
      limit: 5,
    });
    expect(pairRes.hits).toHaveLength(2);
    expect(pairRes.hits[0]!.score).toBeGreaterThan(0.95);
    expect(pairRes.hits[1]!.score).toBeGreaterThan(0.85);

    // 2. IIA invariance: adding a low-scoring irrelevant candidate C into the candidate pool
    // must NOT flip the relative order of top candidates A and B.
    const fillerEntries: LorebookEntryDto[] = [];
    const fillerVecs = new Map<string, Float32Array>();
    for (let i = 0; i < 20; i += 1) {
      const id = `bg_${String(i).padStart(2, "0")}`;
      fillerEntries.push(
        makeEntry({
          id,
          name: `背景归档${String(i)}`,
          content: `港务局日常船只出入登记表第${String(i)}页，含普通补给物资与木箱清单。`,
        }),
      );
      fillerVecs.set(id, unitVec(0.3, Math.sqrt(1 - 0.09)));
    }
    const entryA = makeEntry({
      id: "cand_a",
      name: "苍蓝棱镜塔",
      content: "苍蓝棱镜塔高耸在北岸，内置古老棱镜装置与风帆导引灯。",
    });
    const entryB = makeEntry({
      id: "cand_b",
      name: "风帆导引站",
      content: "北岸风帆导引站使用棱镜折射星光指引夜航，但规模小于主塔。",
    });
    const entryC = makeEntry({
      id: "cand_c_weak",
      name: "旧货账本",
      content: `${"无关杂项收支记录。".repeat(30)}角落曾堆放过一块破损棱镜碎片。`,
    });
    const baseVecs = new Map<string, Float32Array>([
      ...fillerVecs,
      [entryA.id, unitVec(0.62, Math.sqrt(1 - 0.62 * 0.62))],
      [entryB.id, unitVec(0.84, Math.sqrt(1 - 0.84 * 0.84))],
      [entryC.id, unitVec(0.31, Math.sqrt(1 - 0.31 * 0.31))],
    ]);

    const resWithoutC = retrieveLorebooksBm25f({
      books: [makeBook([...fillerEntries, entryA, entryB, entryC])],
      vectorMap: baseVecs,
      vectorMapModel: "mock-embed",
      queryText: "苍蓝棱镜塔 风帆",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      excludeIds: new Set([entryC.id]),
      strategy: "rsf",
      convexVectorAlpha: 0.35,
      limit: 5,
    });
    const resWithC = retrieveLorebooksBm25f({
      books: [makeBook([...fillerEntries, entryA, entryB, entryC])],
      vectorMap: baseVecs,
      vectorMapModel: "mock-embed",
      queryText: "苍蓝棱镜塔 风帆",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      strategy: "rsf",
      convexVectorAlpha: 0.35,
      limit: 5,
    });
    expect(resWithoutC.hits.slice(0, 2).map((h) => h.entry.id)).toEqual(
      resWithC.hits.slice(0, 2).map((h) => h.entry.id),
    );
    expect(resWithC.hits[0]!.score).toBeCloseTo(resWithoutC.hits[0]!.score, 3);
    expect(resWithC.hits[1]!.score).toBeCloseTo(resWithoutC.hits[1]!.score, 3);

    // Changing C's text changes document frequencies and average length. Only the
    // relative order of A and B, not their exact scores, should stay stable.
    const entryCNoLex = makeEntry({
      id: entryC.id,
      name: entryC.name,
      content: "无关杂项收支记录。".repeat(30),
    });
    const resCOutsideLexPool = retrieveLorebooksBm25f({
      books: [makeBook([...fillerEntries, entryA, entryB, entryCNoLex])],
      vectorMap: baseVecs,
      vectorMapModel: "mock-embed",
      queryText: "苍蓝棱镜塔 风帆",
      queryEmbedding: { model: "mock-embed", vector: unitVec(1, 0) },
      strategy: "rsf",
      convexVectorAlpha: 0.35,
      limit: 5,
    });
    expect(resCOutsideLexPool.hits.slice(0, 2).map((h) => h.entry.id)).toEqual(
      resWithC.hits.slice(0, 2).map((h) => h.entry.id),
    );
  });

  it("property: English adjacent phrase pairs rank exact phrase ahead of scattered words without crossing punctuation or newlines", () => {
    const tokens = new Map(tokenizeQueryForBm25f("Black Tower").map((t) => [t.key, t]));
    expect(tokens.get("w:black")?.weight).toBe(1.0);
    expect(tokens.get("w:tower")?.weight).toBe(1.0);
    expect(tokens.get("p:black tower")).toBeDefined();
    expect(tokens.get("p:black tower")?.canTriggerStandalone).toBe(false);

    // Punctuation or newline gaps must not emit adjacent phrase pairs.
    const punctTokens = tokenizeQueryForBm25f("Black, Tower");
    expect(punctTokens.some((t) => t.key === "p:black tower")).toBe(false);
    const newlineTokens = tokenizeQueryForBm25f("Black\nTower");
    expect(newlineTokens.some((t) => t.key === "p:black tower")).toBe(false);
    // Hyphenated queries pair symmetrically with space-separated document phrases.
    const hyphenTokens = tokenizeQueryForBm25f("Black-Tower");
    expect(hyphenTokens.some((t) => t.key === "p:black tower")).toBe(true);

    const enBook = makeBook([
      makeEntry({
        id: "e_scatter",
        name: "Pet Note",
        content: "A black cat climbed the tower.",
      }),
      makeEntry({
        id: "e_punct_split",
        name: "Guard Shift",
        content: "Night was pitch black. Tower watch bells rang.",
      }),
      makeEntry({
        id: "e_newline_split",
        name: "Bullet List",
        content: "Color: black\nTower height: 30m.",
      }),
      makeEntry({
        id: "e_phrase",
        name: "Landmark",
        content:
          "History of the port district and trade routes. The Black Tower stands overlooking the eastern harbor bay.",
      }),
    ]);

    const res = retrieveLorebooksBm25f({
      books: [enBook],
      queryText: "Black Tower",
      queryEmbedding: null,
      limit: 4,
    });
    expect(res.hits[0]?.entry.id).toBe("e_phrase");
    expect(res.hits[0]!.bm25Score).toBeGreaterThan(res.hits[1]!.bm25Score);
    expect(res.hits[0]!.kwicSnippet).toContain("Black Tower");

    // Hyphenated query also prioritizes exact phrase entry.
    const hyphenRes = retrieveLorebooksBm25f({
      books: [enBook],
      queryText: "Black-Tower",
      queryEmbedding: null,
      limit: 4,
    });
    expect(hyphenRes.hits[0]?.entry.id).toBe("e_phrase");

    // Distinct keys/aliases must not bridge into a phantom `p:` phrase pair.
    const aliasBook = makeBook([
      makeEntry({
        id: "e_split_aliases",
        name: "Split Entry",
        keys: ["Black", "Tower"],
        content: "Unrelated logistics summary.",
      }),
      makeEntry({
        id: "e_single_phrase_alias",
        name: "Phrase Entry",
        keys: ["Black Tower"],
        content: "Unrelated logistics summary.",
      }),
    ]);
    const aliasRes = retrieveLorebooksBm25f({
      books: [aliasBook],
      queryText: "Black Tower",
      queryEmbedding: null,
      limit: 2,
    });
    expect(aliasRes.hits[0]?.entry.id).toBe("e_single_phrase_alias");
    expect(aliasRes.hits[0]!.bm25Score).toBeGreaterThan(aliasRes.hits[1]!.bm25Score);
  });

  it("uses the exported active gate even near the small-corpus boundary and honors explicit opt-out", () => {
    const entries = Array.from({ length: 15 }, (_, i) =>
      makeEntry({ id: String(i), name: "log", content: "port manifest" }),
    );
    const vectorMap = new Map(entries.map(({ id }, i) => {
      const cosine = i === 0 ? 0.52 : i % 2 ? 0.44 : 0.46;
      return [id, unitVec(cosine, Math.sqrt(1 - cosine ** 2))];
    }));
    const options = {
      books: [makeBook(entries)],
      queryText: "unrelated",
      queryEmbedding: { model: "test", vector: unitVec(1, 0) },
      vectorMap,
      vectorMapModel: "test",
    };
    const defaults = retrieveLorebooksBm25f(options);
    const explicit = retrieveLorebooksBm25f({
      ...options,
      minVectorOnlyZScore: DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE,
    });
    expect(defaults.vectorHitCount).toBe(explicit.vectorHitCount);
    expect(defaults.hits.length).toBeLessThan(
      retrieveLorebooksBm25f({ ...options, minVectorOnlyZScore: null }).hits.length,
    );
  });

  it("property: relative vector tail gate filters high-baseline noise on N>=15 corpora while falling back safely on small corpora", () => {
    // 1. High-baseline corpus (N = 20, unrelated docs cluster around cos ~ 0.45..0.48 > 0.38).
    const entries: LorebookEntryDto[] = [];
    const vecs = new Map<string, Float32Array>();
    for (let i = 0; i < 20; i += 1) {
      const id = `doc_${String(i).padStart(2, "0")}`;
      entries.push(
        makeEntry({
          id,
          name: `档案${String(i)}`,
          content: `普通港口物资清单记录第${String(i)}卷。`,
        }),
      );
      const c = 0.45 + (i % 4) * 0.01;
      vecs.set(id, unitVec(c, Math.sqrt(1 - c * c)));
    }
    const noiseBook = makeBook(entries);

    // Out-of-domain negative query with flat high-floor noise returns empty under default relative gate.
    const negRes = retrieveLorebooksBm25f({
      books: [noiseBook],
      vectorMap: vecs,
      vectorMapModel: "high-floor-emb",
      queryText: "霍格沃茨魁地奇",
      queryEmbedding: { model: "high-floor-emb", vector: unitVec(1, 0) },
      limit: 5,
    });
    expect(negRes.hits).toHaveLength(0);

    // Genuine outlier semantic hit (cos = 0.72, far above the background) passes cleanly while flat noise is blocked.
    const outlierVecs = new Map(vecs);
    outlierVecs.set("doc_07", unitVec(0.72, Math.sqrt(1 - 0.72 * 0.72)));
    const posRes = retrieveLorebooksBm25f({
      books: [noiseBook],
      vectorMap: outlierVecs,
      vectorMapModel: "high-floor-emb",
      queryText: "完全同义改写语义查询",
      queryEmbedding: { model: "high-floor-emb", vector: unitVec(1, 0) },
      limit: 5,
    });
    expect(posRes.hits.map((h) => h.entry.id)).toEqual(["doc_07"]);

    // 2. Small corpus (N = 3 < 15): too few vectors for a reliable background;
    // small-N guard must fall back to absolute floor so semantic recall still works.
    const smallEntries = entries.slice(0, 3);
    const smallVecs = new Map<string, Float32Array>([
      ["doc_00", unitVec(0.95, Math.sqrt(1 - 0.95 * 0.95))],
      ["doc_01", unitVec(0.05, Math.sqrt(1 - 0.0025))],
      ["doc_02", unitVec(0.05, Math.sqrt(1 - 0.0025))],
    ]);
    const smallRes = retrieveLorebooksBm25f({
      books: [makeBook(smallEntries)],
      vectorMap: smallVecs,
      vectorMapModel: "high-floor-emb",
      queryText: "小库纯语义命中",
      queryEmbedding: { model: "high-floor-emb", vector: unitVec(1, 0) },
      limit: 5,
    });
    expect(smallRes.hits.map((h) => h.entry.id)).toEqual(["doc_00"]);
  });

  it("invalidates snapshot cache when middle body text changes with identical length and timestamps", () => {
    const prefix = "这是一段超过二十四个字符的固定前导正文内容用于占位填充。";
    const suffix = "这是一段超过二十四个字符的固定尾部正文内容用于占位填充。";
    const fixedTs = 1_700_000_000_000;
    const bookBefore = {
      ...makeBook([
        {
          ...makeEntry({
            id: "e_mid_edit",
            name: "港口笔记",
            content: `${prefix}旧密语星穹密钥${suffix}`,
          }),
          updatedAtMs: fixedTs,
        },
      ]),
      version: 1,
      updatedAtMs: fixedTs,
    };

    const first = retrieveLorebooksBm25f({
      books: [bookBefore],
      queryText: "星穹密钥",
      queryEmbedding: null,
      limit: 3,
    });
    expect(first.hits.map((h) => h.entry.id)).toEqual(["e_mid_edit"]);

    // Same entry id, same book version/timestamps, same char length, same leading/trailing 24 chars.
    const bookAfter = {
      ...makeBook([
        {
          ...makeEntry({
            id: "e_mid_edit",
            name: "港口笔记",
            content: `${prefix}新暗号月影徽章${suffix}`,
          }),
          updatedAtMs: fixedTs,
        },
      ]),
      version: 1,
      updatedAtMs: fixedTs,
    };

    const staleQuery = retrieveLorebooksBm25f({
      books: [bookAfter],
      queryText: "星穹密钥",
      queryEmbedding: null,
      limit: 3,
    });
    expect(staleQuery.hits).toHaveLength(0);

    const freshQuery = retrieveLorebooksBm25f({
      books: [bookAfter],
      queryText: "月影徽章",
      queryEmbedding: null,
      limit: 3,
    });
    expect(freshQuery.hits.map((h) => h.entry.id)).toEqual(["e_mid_edit"]);

    // In-place mutation of `entry.content` on the exact same object reference must also invalidate.
    (bookAfter.entries[0] as { content: string }).content = `${prefix}终极暗码赤焰符文${suffix}`;
    const mutatedQuery = retrieveLorebooksBm25f({
      books: [bookAfter],
      queryText: "赤焰符文",
      queryEmbedding: null,
      limit: 3,
    });
    expect(mutatedQuery.hits.map((h) => h.entry.id)).toEqual(["e_mid_edit"]);
    const oldAfterMutation = retrieveLorebooksBm25f({
      books: [bookAfter],
      queryText: "月影徽章",
      queryEmbedding: null,
      limit: 3,
    });
    expect(oldAfterMutation.hits).toHaveLength(0);
  });

  it("intersects mustInclude with query relevance so unrelated entries are never returned, while preserving pure-filter empty queries", () => {
    const book = makeBook([
      makeEntry({
        id: "e_port_emblem",
        name: "霜刃",
        content: "来自北港的工匠，藏有黑曜纹章。",
      }),
      makeEntry({
        id: "e_port_tea",
        name: "茶商",
        content: "来自北港的茶叶货商，常年往返码头发货。",
      }),
      makeEntry({
        id: "e_fire_battle",
        name: "赤壁战记",
        content: "借东风行火攻，连环战船尽焚于江面。",
      }),
    ]);

    // 1. Only the relevant subset of mustInclude docs should be returned (no 0-score padding).
    const focused = retrieveLorebooksBm25f({
      books: [book],
      queryText: "黑曜纹章",
      mustInclude: ["北港"],
      queryEmbedding: null,
      limit: 5,
    });
    expect(focused.mustIncludeStatus).toBe("matched");
    expect(focused.hits.map((h) => h.entry.id)).toEqual(["e_port_emblem"]);

    // 2. Query irrelevant to corpus + mustInclude matched docs -> empty (relaxed), never unrelated North Port docs.
    const unrelatedNoHits = retrieveLorebooksBm25f({
      books: [book],
      queryText: "量子跃迁引擎",
      mustInclude: ["北港"],
      queryEmbedding: null,
      limit: 5,
    });
    expect(unrelatedNoHits.mustIncludeStatus).toBe("relaxed");
    expect(unrelatedNoHits.hits).toHaveLength(0);

    // 3. Query hits elsewhere in corpus, zero intersection with mustInclude docs -> relax to query hits.
    const unrelatedRelaxed = retrieveLorebooksBm25f({
      books: [book],
      queryText: "赤壁火攻",
      mustInclude: ["北港"],
      queryEmbedding: null,
      limit: 5,
    });
    expect(unrelatedRelaxed.mustIncludeStatus).toBe("relaxed");
    expect(unrelatedRelaxed.hits.map((h) => h.entry.id)).toEqual(["e_fire_battle"]);

    // 4. Empty queryText with mustInclude remains a pure filter returning all matching docs.
    const pureFilter = retrieveLorebooksBm25f({
      books: [book],
      queryText: "",
      mustInclude: ["北港"],
      queryEmbedding: null,
      limit: 5,
    });
    expect(pureFilter.mustIncludeStatus).toBe("matched");
    expect(pureFilter.hits.map((h) => h.entry.id).toSorted()).toEqual([
      "e_port_emblem",
      "e_port_tea",
    ]);
  });

  it("recalls recurring OOV CJK names (>20% DF & >80% endpoint char) via continuous coverage without regressing glue-bigram noise", () => {
    const entries: LorebookEntryDto[] = [
      makeEntry({
        id: "e_bimawen",
        name: "官封弼马心何足",
        content: "天庭御马监授其弼马温一职，日夜看管天马，弼马温之名传遍天宫。",
      }),
      makeEntry({
        id: "e_alice",
        name: "艾莉丝",
        content: "银发剑士艾莉丝的剑藏在古塔底层。",
      }),
      makeEntry({
        id: "e_forged_sword",
        name: "铁匠铺",
        content: "工匠展示他打造的剑与长枪，也在门外拴了一匹马。",
      }),
      makeEntry({
        id: "e_capital",
        name: "王都",
        content: "王都位于河谷中央，城墙高耸。",
      }),
      makeEntry({
        id: "e_izumi",
        name: "和泉",
        content: "少年剑客和泉来自东方山谷。",
      }),
    ];
    // Populate 35 long-chapter-like background docs so:
    // - standalone "马", "的", "了", "在" all exceed 85% DF
    // - recurring OOV name "弼马温" itself exceeds 25% DF (10/40 docs, breaking any 20% binary DF cutoff!)
    for (let i = 0; i < 35; i += 1) {
      const mentionBimawen = i < 9 ? "曾戏称他作弼马温，" : "";
      entries.push(
        makeEntry({
          id: `e_bg_${String(i).padStart(2, "0")}`,
          name: `第${String(i + 1)}回`,
          content: `众人在营寨外整顿，的 确 了 然 在 心，${mentionBimawen}又牵出一匹马向前行军第${String(i + 1)}里。`,
        }),
      );
    }
    const book = makeBook(entries);

    // 1. Recurring OOV proper noun "弼马温" (25% DF, middle char "马" >90% DF) ranks #1 on pure BM25F.
    const bimawen = retrieveLorebooksBm25f({
      books: [book],
      queryText: "弼马温",
      queryEmbedding: null,
      limit: 5,
    });
    expect(bimawen.hits[0]?.entry.id).toBe("e_bimawen");

    // 2. Question-wrapped entity queries ("我在王都", "和泉在哪") and long conversational sentences
    // cleanly recall their target entity without noise.
    expect(
      retrieveLorebooksBm25f({
        books: [book],
        queryText: "我在王都",
        queryEmbedding: null,
        limit: 5,
      }).hits.map((h) => h.entry.id),
    ).toEqual(["e_capital"]);
    expect(
      retrieveLorebooksBm25f({
        books: [book],
        queryText: "和泉在哪",
        queryEmbedding: null,
        limit: 5,
      }).hits.map((h) => h.entry.id),
    ).toEqual(["e_izumi"]);
    expect(
      retrieveLorebooksBm25f({
        books: [book],
        queryText: "昨晚在酒馆遇见了艾莉丝，她好像很伤心",
        queryEmbedding: null,
        limit: 5,
      }).hits.map((h) => h.entry.id),
    ).toEqual(["e_alice"]);

    // 3. Anti-regression: "艾莉丝的剑" must STILL block unrelated "他打造的剑".
    const aliceSword = retrieveLorebooksBm25f({
      books: [book],
      queryText: "艾莉丝的剑",
      queryEmbedding: null,
      limit: 5,
    });
    expect(aliceSword.hits.map((h) => h.entry.id)).toEqual(["e_alice"]);

    // 4. Adversarial anti-regression: nonexistent prefix "阿卡莎的剑" must NOT match "他打造的剑".
    const missingPrefix = retrieveLorebooksBm25f({
      books: [book],
      queryText: "阿卡莎的剑",
      queryEmbedding: null,
      limit: 5,
    });
    expect(missingPrefix.hits).toHaveLength(0);

    // 5. Pure glue characters (no matching pair) cannot trigger recall from single characters alone.
    const pureGlue = retrieveLorebooksBm25f({
      books: [book],
      queryText: "的了在",
      queryEmbedding: null,
      limit: 5,
    });
    expect(pureGlue.hits).toHaveLength(0);
  });

  it("applies robust median/MAD vector gating to both passive rerank_only and active multi-positive corpora", () => {
    // 1. Passive rerank_only on high-baseline anisotropic embeddings (N = 30, background 0.56 +- 0.04 > 0.55):
    // casual chitchat must NOT flood passive recall, while a genuine semantic outlier (0.79) still recalls cleanly.
    const entries30: LorebookEntryDto[] = [];
    const highBaselineVecs = new Map<string, Float32Array>();
    const offsets = [-0.05, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05];
    for (let i = 0; i < 30; i += 1) {
      const id = `hb_${String(i).padStart(2, "0")}`;
      entries30.push(
        makeEntry({
          id,
          name: `港务条目${String(i)}`,
          content: `这是苍星港码头第${String(i)}份常规记录。`,
        }),
      );
      const c = 0.56 + offsets[i % offsets.length]!;
      highBaselineVecs.set(id, unitVec(c, Math.sqrt(1 - c * c)));
    }
    const book30 = makeBook(entries30);

    const passiveNoise = retrieveLorebooksBm25f({
      books: [book30],
      vectorMap: highBaselineVecs,
      vectorMapModel: "anisotropic-v1",
      queryText: "今天早饭吃得挺饱的咱们出门散步吧",
      queryEmbedding: { model: "anisotropic-v1", vector: unitVec(1, 0) },
      lexicalMode: "rerank_only",
      minVectorOnlyCosine: 0.55,
      limit: 5,
    });
    expect(passiveNoise.hits).toHaveLength(0);

    const passiveWithTrueHit = new Map(highBaselineVecs);
    passiveWithTrueHit.set("hb_12", unitVec(0.79, Math.sqrt(1 - 0.79 * 0.79)));
    const passivePos = retrieveLorebooksBm25f({
      books: [book30],
      vectorMap: passiveWithTrueHit,
      vectorMapModel: "anisotropic-v1",
      queryText: "刚才听说地下室里的潮汐主引擎快过热了",
      queryEmbedding: { model: "anisotropic-v1", vector: unitVec(1, 0) },
      lexicalMode: "rerank_only",
      minVectorOnlyCosine: 0.55,
      limit: 5,
    });
    expect(passivePos.hits.map((h) => h.entry.id)).toEqual(["hb_12"]);

    // 2. Multi-positive semantic cluster (4/20 = 20% of corpus are genuine hits at cos = 0.62,
    // background at 0.24 +- 0.04): robust median/MAD stays anchored on background and recalls all 4,
    // whereas naive mean/std gets inflated by the 4 hits and masks them.
    const entries20 = entries30.slice(0, 20);
    const clusterVecs = new Map<string, Float32Array>();
    const clusterTargets = new Set(["hb_01", "hb_05", "hb_09", "hb_14"]);
    for (let i = 0; i < 20; i += 1) {
      const id = entries20[i]!.id;
      const c = clusterTargets.has(id)
        ? 0.62
        : 0.24 + ((i % 5) - 2) * 0.02; // 0.20..0.28
      clusterVecs.set(id, unitVec(c, Math.sqrt(1 - c * c)));
    }
    const clusterRes = retrieveLorebooksBm25f({
      books: [makeBook(entries20)],
      vectorMap: clusterVecs,
      vectorMapModel: "cluster-v1",
      queryText: "完全不重合字面的多条目语义集群检索",
      queryEmbedding: { model: "cluster-v1", vector: unitVec(1, 0) },
      limit: 10,
    });
    expect(clusterRes.hits.map((h) => h.entry.id).sort()).toEqual([
      "hb_01",
      "hb_05",
      "hb_09",
      "hb_14",
    ]);

    // 3. Active hybrid Gaussian-like negative noise on N = 60 corpus (max random noise z ~ 2.1):
    // the relative floor blocks random noise while passing a real hit (z ~ 4.2).
    const entries60: LorebookEntryDto[] = [];
    const gaussianNoiseVecs = new Map<string, Float32Array>();
    for (let i = 0; i < 60; i += 1) {
      const id = `gn_${String(i).padStart(2, "0")}`;
      entries60.push(
        makeEntry({
          id,
          name: `卷宗${String(i)}`,
          content: `港区普通货运账目明细第${String(i)}号。`,
        }),
      );
      // 59 entries spread around 0.56 +- 0.035, one random upper-tail noise entry at 0.64 (z ~ 2.1)
      const c = i === 59 ? 0.64 : 0.56 + ((i % 7) - 3) * 0.015;
      gaussianNoiseVecs.set(id, unitVec(c, Math.sqrt(1 - c * c)));
    }
    const book60 = makeBook(entries60);
    const activeNoise = retrieveLorebooksBm25f({
      books: [book60],
      vectorMap: gaussianNoiseVecs,
      vectorMapModel: "anisotropic-v1",
      queryText: "微波炉加热说明书",
      queryEmbedding: { model: "anisotropic-v1", vector: unitVec(1, 0) },
      limit: 5,
    });
    expect(activeNoise.hits).toHaveLength(0);

    const activeWithHit = new Map(gaussianNoiseVecs);
    activeWithHit.set("gn_18", unitVec(0.76, Math.sqrt(1 - 0.76 * 0.76)));
    const activePos = retrieveLorebooksBm25f({
      books: [book60],
      vectorMap: activeWithHit,
      vectorMapModel: "anisotropic-v1",
      queryText: "纯语义改写命中目标",
      queryEmbedding: { model: "anisotropic-v1", vector: unitVec(1, 0) },
      limit: 5,
    });
    expect(activePos.hits.map((h) => h.entry.id)).toEqual(["gn_18"]);
  });

  it("keeps complete deep matches after frequent mentions and Unicode expansions", () => {
    const repeated = "船队靠岸，码头照旧轮班。".repeat(80);
    const body = `${repeated}终章：船队找到了ﬂower印记。${"雾".repeat(150)}`;
    const snippet = buildKwicSnippet(body, new Map([["w:船队", 1], ["w:flower", 2]]));
    expect(snippet).toContain("终章：船队找到了ﬂower印记");
    expect(snippet).not.toContain("flower");
    const decomposed = "Cafe\u0301";
    expect(buildKwicSnippet(
      `${"🌊".repeat(50)}${decomposed}${"风".repeat(50)}`,
      new Map([["w:café", 1]]),
      [],
      4,
    )).toContain(decomposed);

    const late = `${repeated}终章：船队船队船队。${"雾".repeat(150)}`;
    expect(buildKwicSnippet(late, new Map([["w:船队", 1]]), [], 16)).toContain("终章");
  });

  it("centers on the entire match and never scores a clipped second term", () => {
    const term = "silver lighthouse";
    const body = `${"🌊".repeat(50)}${term}${"🌊".repeat(50)}`;
    const snippet = buildKwicSnippet(body, new Map([[`p:${term}`, 3]]), [], 20);
    expect(snippet).toContain(term);
    expect(snippet).not.toMatch(/\p{Surrogate}/u);
    const words = new Map([["w:灯", 1], ["w:lighthouse", 2]]);
    const text = `灯${"风".repeat(17)}lighthouse${"雨".repeat(50)}灯与lighthouse`;
    expect(buildKwicSnippet(text, words, [], 20)).toContain("灯与lighthouse");
  });

  it("uses repeat density only to break ties in distinct-term KWIC coverage", () => {
    const body = [
      "外貌：生有黑白长发与一对黑色龙角，左侧头发垂落肩前。",
      "日常记事：".repeat(30),
      "1062年旧案：老真龙病重，现真龙入宫，老真龙退位，现真龙即位，老真龙驾崩，真龙敕令封卷。",
      `${"港务轮班记录提及龙舟一次。".repeat(16)}`,
      "终局伏笔：古碑刻有双龙印与白龙纹，二龙相争终结于北海。",
    ].join("\n");

    // 1. Multi-term query: covering both `头发` (lower IDF) and `龙` (higher IDF) must beat
    // repeating `龙` 6 times in the 1062 historical paragraph.
    const appearanceKwic = buildKwicSnippet(
      body,
      new Map([
        ["w:龙", 2.0],
        ["w:头发", 0.5],
      ]),
    );
    expect(appearanceKwic).toContain("黑白长发");
    expect(appearanceKwic).not.toContain("1062年旧案");

    // 2. Historical query: still lands cleanly on the 1062 historical paragraph.
    const historyKwic = buildKwicSnippet(
      body,
      new Map([
        ["w:龙", 2.0],
        ["w:1062", 3.5],
      ]),
    );
    expect(historyKwic).toContain("1062年旧案");

    // 3. Single-term query on a dense cluster appearing after >12 earlier mentions:
    // still picks the dense late-body cluster (two+ occurrences beat one isolated mention).
    const lateDenseBody = [
      "开头提及星锚一次。",
      ...Array.from({ length: 15 }, (_, i) => `第${String(i + 1)}段航行日志：${"海面平静无事记录。".repeat(12)}仅略提星锚。`),
      "尾声关键：星锚共振启动，主星锚与副星锚同时锁定深海坐标。",
    ].join("\n");
    const lateSingleKwic = buildKwicSnippet(
      lateDenseBody,
      new Map([["w:星锚", 2.4]]),
    );
    expect(lateSingleKwic).toContain("主星锚与副星锚");
  });

  it("admits orphan-single-char CJK seams (e.g. 龙|尾巴 -> 龙尾) as strong while rejecting multi-word seams (魔法|学院 -> 法学) and glue-char seams (的|尾巴)", () => {
    const fillerEntries: LorebookEntryDto[] = Array.from({ length: 30 }, (_, i) =>
      makeEntry({
        id: `seam_bg_${String(i).padStart(2, "0")}`,
        name: `常驻角色${String(i)}`,
        content: `这是第${String(i)}位港务人员，留着普通短发，身穿制服，他的尾巴或者腰带垂在身后，平日负责港口巡逻。`,
      }),
    );
    const book = makeBook([
      ...fillerEntries,
      makeEntry({
        id: "seam_dragon_tail",
        name: "白曜",
        content: "性别：男，身高188cm，留着黑色与白色相间长发，生有一条修长的白色龙尾。",
      }),
      makeEntry({
        id: "seam_glue_only",
        name: "杂役档案",
        content: "他在旧仓库的尾端放置了木箱与绳索，未配备任何饰品。",
      }),
      makeEntry({
        id: "seam_law_only",
        name: "帝国法学典籍",
        content: "本书系统论述近代法学原则与条约解释，与任何奇幻法术或校舍无关。",
      }),
    ]);

    // 1. Standalone "龙尾巴" (ICU: 龙 | 尾巴): must recall the "龙尾" entry via orphan-char seam `b:龙尾`.
    const dragonTailAlone = retrieveLorebooksBm25f({
      books: [book],
      queryText: "龙尾巴",
      queryEmbedding: null,
      limit: 40,
    });
    expect(dragonTailAlone.hits.map((h) => h.entry.id)).toContain("seam_dragon_tail");

    // 2. Multi-clause appearance query with contiguous "龙尾巴": must NOT drop "龙尾" entry from lexical pool.
    const dragonTailMulti = retrieveLorebooksBm25f({
      books: [book],
      queryText: "黑白 头发 龙尾巴 男性 高挑",
      queryEmbedding: null,
      limit: 40,
    });
    expect(dragonTailMulti.hits.map((h) => h.entry.id)).toContain("seam_dragon_tail");

    // 3. Glue-char seam "的尾巴" (ICU: 的 | 尾巴): must NOT recall an entry that only contains "的尾".
    const glueSeam = retrieveLorebooksBm25f({
      books: [book],
      queryText: "的尾巴",
      queryEmbedding: null,
      limit: 40,
    });
    expect(glueSeam.hits.map((h) => h.entry.id)).not.toContain("seam_glue_only");

    // 4. Multi-word seam "魔法学院" (ICU: 魔法 | 学院 -> seam "法学"): must NOT recall "法学" entry.
    const multiWordSeam = retrieveLorebooksBm25f({
      books: [book],
      queryText: "魔法学院",
      queryEmbedding: null,
      limit: 10,
    });
    expect(multiWordSeam.hits.map((h) => h.entry.id)).not.toContain("seam_law_only");
  });
});
