import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import {
  ModelSlotSchema,
  getSlotUnsupportedReason,
  isProviderKindSupportedForSlot,
} from "@parallax/shared";
import * as v from "valibot";
import { describe, expect, it } from "vitest";
import { closeDatabase, openDatabase } from "../../db/database.ts";
import { MIGRATIONS, runMigrations } from "../../db/migrations.ts";
import type { ResolvedSlotProvider } from "../memory/embeddings.ts";
import {
  FAUX_PROVIDER_ID,
  FAUX_RERANK_MODEL,
  bindSlot,
  createProvider,
  ensureProviderBaseline,
  listSlots,
  resolveSlotProvider,
} from "../providers/service.ts";
import type { ArchivistToolResultWithStructured } from "../runtime/archivist-tools.ts";
import { createMainActorRetrievalTools } from "../runtime/tool-retrieval.ts";
import type { EnrichedLoreIndexFile } from "./enriched-index.ts";
import {
  RERANK_DOC_MAX_CHARS,
  RERANK_MAX_DOCUMENTS,
  formatLorebookRerankDocument,
  rerankCandidates,
} from "./reranker.ts";

const SAFE_LOOKUP = async () => [{ address: "93.184.216.34", family: 4 }];

function makeSlot(
  overrides: Partial<ResolvedSlotProvider["provider"]> = {},
  modelId = "Qwen/Qwen3-Reranker-8B",
): ResolvedSlotProvider {
  return {
    modelId,
    provider: {
      id: "prov_rerank_test",
      name: "Rerank Endpoint",
      kind: "openai-compatible",
      baseUrl: "https://api.example.com/v1",
      apiKey: "sk-test-secret",
      defaultModel: modelId,
      useOutboundProxy: false,
      isBuiltin: false,
      ...overrides,
    },
  };
}

function makeEntry(id: string, name: string, content: string): LorebookEntryDto {
  return {
    id,
    lorebookId: "lbk_1",
    uid: id,
    name,
    keys: [name],
    secondaryKeys: [],
    content,
    enabled: true,
    constant: false,
    selective: false,
    selectiveLogic: 0,
    useRegex: false,
    caseSensitive: false,
    preventRecursion: false,
    excludeRecursion: false,
    matchWholeWords: false,
    insertionOrder: 100,
    position: "before_char",
    depth: 4,
    sticky: 0,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
  };
}

function makeBook(entries: LorebookEntryDto[]): LorebookDto {
  return {
    id: "lbk_1",
    name: "测试档案",
    description: "",
    characterId: null,
    sourceKind: "manual",
    staticPrefixMode: "auto",
    scanDepth: 4,
    tokenBudget: 8192,
    recursiveScanning: false,
    enabled: true,
    version: 1,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
    entries,
  };
}

describe("rerank model slot contracts & migration 0012", () => {
  it("exposes rerank strictly for openai-compatible and faux providers with Chinese unsupported messages", () => {
    expect(v.safeParse(ModelSlotSchema, "rerank").success).toBe(true);
    expect(isProviderKindSupportedForSlot("openai-compatible", "rerank")).toBe(true);
    expect(isProviderKindSupportedForSlot("faux", "rerank")).toBe(true);
    expect(isProviderKindSupportedForSlot("anthropic", "rerank")).toBe(false);
    expect(isProviderKindSupportedForSlot("google", "rerank")).toBe(false);
    expect(getSlotUnsupportedReason("anthropic", "rerank")).toBeTruthy();
    expect(getSlotUnsupportedReason("google", "rerank")).toBeTruthy();
  });

  it("upgrades real :memory: SQLite from 0001..0011 to 0012 preserving existing bindings and enforcing CHECK", async () => {
    const db = openDatabase(":memory:");
    try {
      const upTo11 = MIGRATIONS.filter((m) => m.version <= 11);
      runMigrations(db, upTo11);
      const now = Date.now();
      db.prepare(
        `INSERT INTO provider_profiles (id, name, kind, base_url, api_key, default_model, use_outbound_proxy, extra_headers_json, is_builtin, version, created_at_ms, updated_at_ms)
         VALUES ('prov_oai', 'OAI', 'openai-compatible', 'https://api.example.com/v1', '', 'm-chat', 0, '{}', 0, 1, ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms)
         VALUES ('chat', 'prov_oai', 'm-chat', ?)`,
      ).run(now);

      runMigrations(db);
      ensureProviderBaseline(db, true);
      expect(db.pragma("foreign_keys", { simple: true })).toBe(1);

      // Existing slot preserved.
      const existing = resolveSlotProvider(db, "chat");
      expect(existing?.modelId).toBe("m-chat");

      // New rerank slot can be bound on openai-compatible and faux.
      const bound = bindSlot(db, "rerank", {
        providerId: "prov_oai",
        modelId: "Qwen/Qwen3-Reranker-8B",
      });
      expect(bound.slot).toBe("rerank");
      expect(bound.modelId).toBe("Qwen/Qwen3-Reranker-8B");
      expect(listSlots(db).some((s) => s.slot === "rerank")).toBe(true);

      const fauxBound = bindSlot(db, "rerank", {
        providerId: FAUX_PROVIDER_ID,
        modelId: FAUX_RERANK_MODEL,
      });
      expect(fauxBound.modelId).toBe(FAUX_RERANK_MODEL);
      expect(resolveSlotProvider(db, "rerank")?.modelId).toBe(FAUX_RERANK_MODEL);

      // Unsupported provider rejected by service.
      const anthropic = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "Claude",
          kind: "anthropic",
          baseUrl: "https://api.anthropic.com",
          apiKey: "",
          defaultModel: "claude-test",
          useOutboundProxy: false,
        },
      );
      expect(() =>
        bindSlot(db, "rerank", { providerId: anthropic.id, modelId: "claude-test" }),
      ).toThrow();

      // Invalid slot name still rejected by SQLite CHECK constraint.
      expect(() =>
        db
          .prepare(
            "INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms) VALUES ('bogus', NULL, '', ?)",
          )
          .run(now),
      ).toThrow();
    } finally {
      closeDatabase(db);
    }
  });
});

describe("reranker client contract & fail-open behavior", () => {
  it("short-circuits without HTTP when unbound or given fewer than 2 candidates", async () => {
    let calls = 0;
    const fetchImpl: typeof fetch = async () => {
      calls += 1;
      return new Response("{}");
    };
    const rUnbound = await rerankCandidates({
      query: "测试",
      candidates: [
        { id: "a", text: "候选甲" },
        { id: "b", text: "候选乙" },
      ],
      topN: 2,
      slot: null,
      fetchImpl,
      lookupFn: SAFE_LOOKUP,
    });
    expect(rUnbound.applied).toBe(false);
    expect(rUnbound.degradedReason).toBe("unbound");
    expect(rUnbound.items.map((i) => i.id)).toEqual(["a", "b"]);

    const rSingle = await rerankCandidates({
      query: "测试",
      candidates: [{ id: "a", text: "唯一候选" }],
      topN: 5,
      slot: makeSlot(),
      fetchImpl,
      lookupFn: SAFE_LOOKUP,
    });
    expect(rSingle.applied).toBe(false);
    expect(rSingle.degradedReason).toBe("too_few_candidates");
    expect(calls).toBe(0);
  });

  it("posts standard /rerank payload, caps document count/length, deduplicates indices, and reorders descending", async () => {
    let capturedUrl = "";
    let capturedBody: Record<string, unknown> = {};
    const candidates = Array.from({ length: RERANK_MAX_DOCUMENTS + 5 }, (_, idx) => ({
      id: `doc_${String(idx)}`,
      text: `${"长".repeat(RERANK_DOC_MAX_CHARS + 80)}_${String(idx)}`,
    }));

    const res = await rerankCandidates({
      query: "龙族 纹路",
      candidates,
      topN: 3,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async (url, init) => {
        capturedUrl = String(url);
        capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            results: [
              { index: 4, relevance_score: 0.91 },
              { index: 2, relevance_score: 0.97 },
              { index: 4, relevance_score: 0.5 },
              { index: 0, relevance_score: 0.62 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    expect(capturedUrl).toBe("https://api.example.com/v1/rerank");
    expect(capturedBody["return_documents"]).toBe(false);
    expect(capturedBody["top_n"]).toBe(3);
    const sentDocs = capturedBody["documents"] as string[];
    expect(sentDocs).toHaveLength(RERANK_MAX_DOCUMENTS);
    expect(Array.from(sentDocs[0]!).length).toBeLessThanOrEqual(RERANK_DOC_MAX_CHARS);
    expect(res.applied).toBe(true);
    expect(res.degradedReason).toBeNull();
    expect(res.items.map((i) => i.id)).toEqual(["doc_2", "doc_4", "doc_0"]);
  });

  it("fails open back to original candidate order on out-of-bounds indices, empty results, timeout, and SSRF blocks", async () => {
    const candidates = [
      { id: "first", text: "第一候选" },
      { id: "second", text: "第二候选" },
    ];

    const outOfBounds = await rerankCandidates({
      query: "测试",
      candidates,
      topN: 2,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(JSON.stringify({ results: [{ index: 9, relevance_score: 0.9 }] }), {
          status: 200,
        }),
    });
    expect(outOfBounds.applied).toBe(false);
    expect(outOfBounds.degradedReason).toBe("invalid_response");
    expect(outOfBounds.items.map((i) => i.id)).toEqual(["first", "second"]);

    const empty = await rerankCandidates({
      query: "测试",
      candidates,
      topN: 2,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => new Response(JSON.stringify({ results: [] }), { status: 200 }),
    });
    expect(empty.applied).toBe(false);
    expect(empty.degradedReason).toBe("invalid_response");

    const timedOut = await rerankCandidates({
      query: "测试",
      candidates,
      topN: 2,
      timeoutMs: 40,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }),
    });
    expect(timedOut.applied).toBe(false);
    expect(timedOut.degradedReason).toBe("timeout");
    expect(timedOut.items.map((i) => i.id)).toEqual(["first", "second"]);

    const ssrf = await rerankCandidates({
      query: "测试",
      candidates,
      topN: 2,
      slot: makeSlot({ baseUrl: "http://169.254.169.254/latest/meta-data" }),
    });
    expect(ssrf.applied).toBe(false);
    expect(ssrf.degradedReason).toBe("upstream_error");
    expect(ssrf.items.map((i) => i.id)).toEqual(["first", "second"]);
  });

  it("supports deterministic faux reranking and preserves strict mustInclude boundary inside tool-retrieval", async () => {
    const docText = formatLorebookRerankDocument({
      title: "汐岚",
      aliases: ["执政官"],
      summary: "深澜族技术执政官。",
      kwicSnippet: "手持淡紫蓝大剑。",
    });
    expect(docText).toContain("汐岚");
    expect(docText).toContain("手持淡紫蓝大剑");

    const fallbackDoc = formatLorebookRerankDocument({
      title: "王都",
      summary: "北方旧帝国首都。",
      kwicSnippet: "",
      fallbackContent: `坐落于群山之间的古老城邦。\n  ${"石塔与钟楼 ".repeat(120)}`,
    });
    expect(fallbackDoc).toContain("北方旧帝国首都。");
    expect(fallbackDoc).toContain("坐落于群山之间的古老城邦。");
    expect(Array.from(fallbackDoc).length).toBeLessThanOrEqual(500);

    const noDupFallback = formatLorebookRerankDocument({
      title: "王都",
      summary: "同一段短摘要。",
      kwicSnippet: "",
      fallbackContent: "  同一段短摘要。 ",
    });
    expect(noDupFallback).toBe("王都 — 同一段短摘要。");

    const fauxRes = await rerankCandidates({
      query: "淡紫蓝大剑",
      candidates: [
        { id: "a", text: "普通港务员，持扳手。" },
        { id: "b", text: "深澜族执政官，持淡紫蓝大剑。" },
      ],
      topN: 2,
      slot: makeSlot({ kind: "faux", id: FAUX_PROVIDER_ID }, FAUX_RERANK_MODEL),
    });
    expect(fauxRes.applied).toBe(true);
    expect(fauxRes.items[0]?.id).toBe("b");

    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      const book = makeBook([
        makeEntry("e_strict_1", "甲执政", "深澜族成员，配有一柄黑色大剑，性格沉稳。"),
        makeEntry("e_strict_2", "乙执政", "深澜族成员，配有一柄淡紫蓝大剑，爱喝花茶。"),
        makeEntry("e_excluded_by_must", "丙花茶", "爱喝花茶的深澜族文员，没有任何重兵器。"),
      ]);
      const enriched: EnrichedLoreIndexFile = {
        schemaVersion: 1,
        entries: {
          e_strict_1: {
            entryId: "e_strict_1",
            lorebookId: "lbk_1",
            contentHash: "h1",
            title: "甲执政",
            aliases: ["甲执政"],
            summary: "深澜族黑色大剑。",
            searchText: "甲执政 深澜族黑色大剑",
            indexModel: "mock",
            updatedAtMs: 1_000,
          },
          e_strict_2: {
            entryId: "e_strict_2",
            lorebookId: "lbk_1",
            contentHash: "h2",
            title: "乙执政",
            aliases: ["乙执政"],
            summary: "深澜族淡紫蓝大剑，爱喝花茶。",
            searchText: "乙执政 深澜族淡紫蓝大剑 爱喝花茶",
            indexModel: "mock",
            updatedAtMs: 1_000,
          },
          e_excluded_by_must: {
            entryId: "e_excluded_by_must",
            lorebookId: "lbk_1",
            contentHash: "h3",
            title: "丙花茶",
            aliases: ["丙花茶"],
            summary: "爱喝花茶的深澜族文员。",
            searchText: "丙花茶 爱喝花茶 深澜族文员",
            indexModel: "mock",
            updatedAtMs: 1_000,
          },
        },
      };
      let sentCount = 0;
      const tools = createMainActorRetrievalTools({
        config: {
          arm: "rewritten_hybrid",
          includeStKeywords: false,
          isToolArm: true,
          usesCatalog: false,
          usesSearchTool: true,
        },
        sessionId: "sess_rr",
        books: [book],
        enrichedIndex: enriched,
        resolveRerankSlot: () => makeSlot(),
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async (_url, init) => {
          const body = JSON.parse(String(init?.body)) as { documents: string[] };
          sentCount = body.documents.length;
          // Prefer whichever document mentions 淡紫蓝大剑.
          const results = body.documents.map((d, index) => ({
            index,
            relevance_score: d.includes("淡紫蓝大剑") ? 0.99 : 0.2,
          }));
          return new Response(JSON.stringify({ results }), { status: 200 });
        },
        memoryDeps: { db, resolveEmbeddingProvider: () => null },
        ancestryNodeIds: [],
        outOfWindowTurns: [],
        persistentOrOutOfWindowMemoryCount: 0,
        alreadyInjectedLoreIds: new Set(),
        mutedLoreIds: new Set(),
        charName: "旁白",
        userName: "旅人",
        turnSeed: "seed_rr",
        calibrationFactor: 1.0,
      });
      const searchTool = tools.find((t) => t.name === "search_archive")!;
      const res = (await searchTool.execute("c1", {
        query: "深澜族 花茶",
        scope: "lorebook",
        mustInclude: ["深澜族", "大剑"],
        limit: 5,
      })) as ArchivistToolResultWithStructured;
      expect(sentCount).toBe(2);
      expect(res.details.refs.map((r) => r.id)).toEqual(["e_strict_2", "e_strict_1"]);
    } finally {
      closeDatabase(db);
    }
  });

  it("widens candidate cap to 40, abstains on all-low hard negatives, prunes weak tail noise on strong matches, and handles low-confidence hints", async () => {
    expect(RERANK_MAX_DOCUMENTS).toBe(40);

    // 1. Hard-negative abstention: all unit-interval scores below conservative floor (0.15) return empty.
    const negRes = await rerankCandidates({
      query: "地铁早高峰延误通知",
      candidates: [
        { id: "c1", text: "港口巡逻日志" },
        { id: "c2", text: "齿轮渡轮" },
        { id: "c3", text: "船员宿舍杂记" },
      ],
      topN: 5,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: [
              { index: 0, relevance_score: 0.08 },
              { index: 1, relevance_score: 0.13 },
              { index: 2, relevance_score: 0.05 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(negRes.applied).toBe(true);
    expect(negRes.abstained).toBe(true);
    expect(negRes.items).toHaveLength(0);
    expect(negRes.filteredOutCount).toBe(3);

    // 2. Compressed Qwen3-like positive distribution: strong match (0.91) + real secondary (0.52) kept,
    // while weak tail distractors (0.24, 0.19, 0.11) are pruned by relative margin gate.
    const qwenPos = await rerankCandidates({
      query: "艾莉丝之刃 朔月",
      candidates: [
        { id: "bg1", text: "杂记1" },
        { id: "blade", text: "艾莉丝之刃" },
        { id: "core", text: "以太核心" },
        { id: "bg2", text: "杂记2" },
        { id: "bg3", text: "杂记3" },
      ],
      topN: 5,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: [
              { index: 0, relevance_score: 0.24 },
              { index: 1, relevance_score: 0.91 },
              { index: 2, relevance_score: 0.52 },
              { index: 3, relevance_score: 0.19 },
              { index: 4, relevance_score: 0.11 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(qwenPos.applied).toBe(true);
    expect(qwenPos.abstained).toBe(false);
    expect(qwenPos.lowConfidence).toBe(false);
    expect(qwenPos.items.map((i) => i.id)).toEqual(["blade", "core"]);
    expect(qwenPos.filteredOutCount).toBe(3);

    // 3. Low-confidence band (0.15 <= topScore < 0.35): retained with lowConfidence flag instead of over-dropping.
    const weakPos = await rerankCandidates({
      query: "模糊线索",
      candidates: [
        { id: "w1", text: "弱相关甲" },
        { id: "w2", text: "无关乙" },
      ],
      topN: 5,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: [
              { index: 0, relevance_score: 0.26 },
              { index: 1, relevance_score: 0.09 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(weakPos.applied).toBe(true);
    expect(weakPos.abstained).toBe(false);
    expect(weakPos.lowConfidence).toBe(true);
    expect(weakPos.items.map((i) => i.id)).toEqual(["w1"]);

    // 4. Unbounded raw-logit endpoint bypasses [0, 1] probability cutoff safely.
    const rawLogits = await rerankCandidates({
      query: "测试",
      candidates: [
        { id: "r1", text: "甲" },
        { id: "r2", text: "乙" },
      ],
      topN: 2,
      slot: makeSlot(),
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: [
              { index: 0, relevance_score: 3.4 },
              { index: 1, relevance_score: -1.2 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(rawLogits.applied).toBe(true);
    expect(rawLogits.abstained).toBe(false);
    expect(rawLogits.items.map((i) => i.id)).toEqual(["r1", "r2"]);

    // 5. Optional single-candidate verification abstains on lone vector-hubness false positives.
    const loneNeg = await rerankCandidates({
      query: "长坂坡 赵云",
      candidates: [{ id: "hub_doc", text: "不相关的枢纽章节" }],
      topN: 5,
      slot: makeSlot(),
      verifySingleCandidate: true,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ results: [{ index: 0, relevance_score: 0.04 }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    expect(loneNeg.applied).toBe(true);
    expect(loneNeg.abstained).toBe(true);
    expect(loneNeg.items).toHaveLength(0);
  });
});
