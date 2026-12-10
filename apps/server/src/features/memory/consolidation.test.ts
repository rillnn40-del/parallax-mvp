import {
  CreateCharacterInputSchema,
  type MemoryItemDto,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createServerRuntime } from "../../app.ts";
import {
  type SqliteDb,
  closeDatabase,
  openDatabase,
  runImmediateTransaction,
} from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  createCharacter,
  createPersona,
  ensureDefaultPersona,
  getDefaultPersona,
} from "../characters/service.ts";
import { createLorebook, createLorebookEntry } from "../lorebooks/service.ts";
import { buildGoldenPrompt } from "../prompts/golden-prompt.ts";
import { ensureDefaultPromptPreset } from "../prompts/service.ts";
import {
  FAUX_CHAT_MODEL,
  FAUX_PROVIDER_ID,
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
  selectBranch,
  updateSession,
} from "../sessions/service.ts";
import {
  DEFAULT_RECONCILIATION_LIMIT,
  DUPLICATE_JACCARD_THRESHOLD,
  MAX_EXTRA_SUPERSEDE_TARGETS,
  type MemoryStewardRunner,
  RESERVED_BELIEF_RECONCILIATION_SLOTS,
  RESERVED_RECENT_RECONCILIATION_SLOTS,
  SEMANTIC_DUP_CROSS_TURN_COSINE,
  SEMANTIC_DUP_EPISODIC_COSINE,
  SEMANTIC_DUP_SAME_BATCH_COSINE,
  applyStagedMemoryOpsInTx,
  computeNgramJaccard,
  findReconciliationCandidates,
  findSemanticDuplicateInPool,
  normalizeAndFoldDuplicateCandidate,
  sortStagedMemoryOpsForConsolidation,
} from "./consolidation.ts";
import {
  type MemoryServiceDeps,
  createMemory,
  describeActorVisibleActiveMemories,
  extractMemoriesForConfirmedNode,
  listSessionMemories,
  maybeDistillEpisodeSummary,
  retrieveAncestryMemories,
} from "./service.ts";

const SAFE_LOOKUP = async () => [
  { address: "93.184.216.34", family: 4 as const },
];

function makeOpenAiSse(
  text: string,
  options?: {
    readonly finishReason?: "stop" | "length";
    readonly promptTokens?: number;
    readonly completionTokens?: number;
  },
): Response {
  const finishReason = options?.finishReason ?? "stop";
  const promptTokens = options?.promptTokens ?? 320;
  const completionTokens = options?.completionTokens ?? 84;
  const sse = [
    `data: ${JSON.stringify({
      id: "cmpl_a3",
      object: "chat.completion.chunk",
      created: 1,
      model: "deepseek-chat",
      choices: [
        {
          index: 0,
          delta: { role: "assistant", content: text },
          finish_reason: null,
        },
      ],
    })}\n\n`,
    `data: ${JSON.stringify({
      id: "cmpl_a3",
      object: "chat.completion.chunk",
      created: 1,
      model: "deepseek-chat",
      choices: [{ index: 0, delta: {}, finish_reason: finishReason }],
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
      },
    })}\n\n`,
    "data: [DONE]\n\n",
  ].join("");
  return new Response(sse, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function setupMemoryDb(devMode = false) {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureProviderBaseline(db, devMode);
  ensureDefaultPersona(db);
  ensureDefaultPromptPreset(db);
  const persona = getDefaultPersona(db);
  const character = createCharacter(
    { db },
    v.parse(CreateCharacterInputSchema, {
      name: "雾钟港·灰潮天文台",
      description: "",
      firstMes: "海雾漫过青石码头，陆怀舟提着检疫灯站在铁闸旁。",
    }),
  );
  const created = createSession(db, {
    characterId: character.id,
    personaId: persona?.id ?? null,
    title: "雾钟港记忆整合实测",
    greetingIndex: 0,
    samplingParams: { executionMode: "singularity" },
  });
  return {
    db,
    character,
    persona,
    session: created.session,
    sessionId: created.session.id,
    rootNodeId: created.ancestry[0]!.id,
  };
}

async function seedRemoteMemoryProvider(db: SqliteDb) {
  const prov = await createProvider(
    { db, lookupFn: SAFE_LOOKUP },
    {
      name: "Memory DeepSeek",
      kind: "openai-compatible",
      baseUrl: "https://memory.example.test/v1",
      apiKey: "sk-mem-secret-a3-9099",
      defaultModel: "deepseek-chat",
      useOutboundProxy: false,
    },
  );
  bindSlot(db, "memory", { providerId: prov.id, modelId: "deepseek-chat" });
  return prov;
}

describe("Step A3 — Single-Channel Top-12 Memory Consolidation, MemorySteward Seam & #5b Rollback", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    vi.restoreAllMocks();
    while (openDbs.length > 0) {
      const db = openDbs.pop();
      if (db) {
        closeDatabase(db);
      }
    }
  });

  it("folds repeated identity memories across 3 consecutive turns into 1 active row while persisting newly introduced NPCs and items", async () => {
    const { db, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    const capturedBodies: Array<Record<string, unknown>> = [];
    let turnCall = 0;
    const deps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        turnCall += 1;
        if (turnCall === 1) {
          return makeOpenAiSse(
            JSON.stringify({
              memories: [
                {
                  action: "add",
                  content: "陆怀舟是雾钟港的检疫官，负责核查入港船员健康证明。",
                  category: "fact",
                  salience: 0.85,
                  epistemicType: "fact",
                  holders: ["*"],
                },
                {
                  action: "add",
                  content: "周明远是海损公估人，受托核验沉船货单。",
                  category: "fact",
                  salience: 0.82,
                  epistemicType: "fact",
                  holders: ["*"],
                },
              ],
            }),
          );
        }
        if (turnCall === 2) {
          // Model tries to re-add near-identical identity facts (with punctuation/NFKC variance)
          // alongside newly introduced NPC 阿苔 and the oiled-paper box!
          return makeOpenAiSse(
            JSON.stringify({
              memories: [
                {
                  action: "add",
                  content: "陆怀舟是雾钟港的检疫官,负责核查入港船员健康证明!",
                  category: "fact",
                  salience: 0.8,
                  epistemicType: "fact",
                  holders: ["*"],
                },
                {
                  action: "add",
                  content: "周明远是海损公估人，受托核验沉船货单！",
                  category: "fact",
                  salience: 0.8,
                  epistemicType: "fact",
                  holders: ["*"],
                },
                {
                  action: "add",
                  content: "新登场的哑童阿苔在廊下递来一只密封油纸方盒。",
                  category: "episodic",
                  salience: 0.9,
                  epistemicType: "fact",
                  holders: ["*"],
                },
                {
                  action: "add",
                  content: "油纸方盒封口盖着褪色的灰潮天文台火漆印。",
                  category: "fact",
                  salience: 0.86,
                  epistemicType: "fact",
                  holders: ["*"],
                },
              ],
            }),
          );
        }
        // Turn 3: model emits explicit skip for 陆怀舟 + near-duplicate add (Jaccard >= 0.85) + 1 new clue
        const activeLu = listSessionMemories(db, sessionId).find((m) =>
          m.content.includes("陆怀舟"),
        )!;
        return makeOpenAiSse(
          JSON.stringify({
            memories: [
              {
                action: "skip",
                targetMemoryId: activeLu.id,
                salience: 0.99, // MUST NOT mutate ancestor node in place!
              },
              {
                action: "add",
                content: "陆怀舟是雾钟港的检疫官负责核查入港船员健康证明",
                category: "fact",
                salience: 0.84,
                epistemicType: "fact",
                holders: ["*"],
              },
              {
                action: "add",
                content: "油纸方盒内传来微弱的黄铜发条滴答声。",
                category: "episodic",
                salience: 0.78,
                epistemicType: "fact",
                holders: ["*"],
              },
            ],
          }),
        );
      },
    };

    const u1 = appendUserNode(db, sessionId, rootNodeId, "出示海损公估委托书。");
    const a1 = appendAssistantNode(db, sessionId, u1.id, "陆怀舟翻看健康证明。");
    const r1 = await extractMemoriesForConfirmedNode(deps, sessionId, a1.id);
    expect(r1.createdCount).toBe(2);

    const u2 = appendUserNode(db, sessionId, a1.id, "回头看走廊里的脚步声。");
    const a2 = appendAssistantNode(db, sessionId, u2.id, "阿苔抱着油纸方盒走来。");
    const r2 = await extractMemoriesForConfirmedNode(deps, sessionId, a2.id);
    expect(r2.createdCount).toBe(2); // 2 duplicates folded, 阿苔 & 油纸方盒 both inserted!

    const u3 = appendUserNode(db, sessionId, a2.id, "将油纸方盒凑近耳边。");
    const a3 = appendAssistantNode(db, sessionId, u3.id, "盒中传来细微发条声。");
    const r3 = await extractMemoriesForConfirmedNode(deps, sessionId, a3.id);
    expect(r3.createdCount).toBe(1);

    // Verify request used json_object, prompt contains JSON keyword & Top-12 candidates on turn 2/3
    expect(capturedBodies).toHaveLength(3);
    expect(capturedBodies[0]?.["response_format"]).toEqual({ type: "json_object" });
    expect(JSON.stringify(capturedBodies[0])).toContain("JSON");
    expect(JSON.stringify(capturedBodies[1])).toContain("陆怀舟");
    expect(JSON.stringify(capturedBodies[1])).toContain("周明远");

    const activeMemories = listSessionMemories(db, sessionId).filter(
      (m) => !m.isSuperseded,
    );
    const luRows = activeMemories.filter((m) => m.content.includes("陆怀舟"));
    const zhouRows = activeMemories.filter((m) => m.content.includes("周明远"));
    expect(luRows).toHaveLength(1);
    expect(luRows[0]!.salience).toBe(0.85); // Ancestor salience untouched by Turn 3 skip!
    expect(zhouRows).toHaveLength(1);
    expect(activeMemories.some((m) => m.content.includes("阿苔"))).toBe(true);
    expect(activeMemories.some((m) => m.content.includes("火漆印"))).toBe(true);
    expect(activeMemories.some((m) => m.content.includes("黄铜发条"))).toBe(true);

    // Unit-check Jaccard threshold and normalization edge cases
    expect(DUPLICATE_JACCARD_THRESHOLD).toBe(0.85);
    expect(
      computeNgramJaccard(
        "陆怀舟担任雾钟港检疫官负责核查船员健康证明",
        "陆怀舟担任雾钟港检疫官负责核查船员健康证",
      ),
    ).toBeGreaterThanOrEqual(0.85);
    expect(
      computeNgramJaccard("铜钥匙藏在书房抽屉里", "铜钥匙藏在钟楼砖缝里"),
    ).toBeLessThan(0.5);

    // Different holders or epistemicType MUST NOT be folded even with identical text
    const foldedDiffHolder = normalizeAndFoldDuplicateCandidate(
      {
        action: "add",
        content: "陆怀舟是雾钟港的检疫官，负责核查入港船员健康证明。",
        category: "fact",
        salience: 0.9,
        epistemicType: "fact",
        holders: ["user"],
      },
      activeMemories,
    );
    expect(foldedDiffHolder.action).toBe("add");

    const foldedDiffEpistemic = normalizeAndFoldDuplicateCandidate(
      {
        action: "add",
        content: "陆怀舟是雾钟港的检疫官，负责核查入港船员健康证明。",
        category: "fact",
        salience: 0.9,
        epistemicType: "lie",
        holders: ["*"],
      },
      activeMemories,
    );
    expect(foldedDiffEpistemic.action).toBe("add");

    // Reordered holders ["user","char"] vs ["char","user"] count as equal and fold cleanly
    const reorderedBase: MemoryItemDto = {
      ...activeMemories[0]!,
      id: "mem_reordered",
      content: "双方私下约定了码头交接暗语。",
      epistemicType: "fact",
      holders: ["char", "user"],
    };
    const foldedReordered = normalizeAndFoldDuplicateCandidate(
      {
        action: "add",
        content: "双方私下约定了码头交接暗语！",
        category: "fact",
        salience: 0.7,
        epistemicType: "fact",
        holders: ["user", "char"],
      },
      [reorderedBase],
    );
    expect(foldedReordered).toEqual({
      action: "skip",
      targetMemoryId: "mem_reordered",
      salience: 0.7,
    });
  });

  it("caps findReconciliationCandidates at Top-12 active memories and supports same-node salience bump on skip without mutating ancestors", async () => {
    const { db, session, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    const deps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
    };

    const u1 = appendUserNode(db, sessionId, rootNodeId, "查看二十条档案记录。");
    const a1 = appendAssistantNode(db, sessionId, u1.id, "整理完港口档案。");
    for (let i = 0; i < 18; i += 1) {
      await createMemory(deps, sessionId, {
        content: `雾钟港码头货船入港登记档案第${String(i + 1)}号记录。`,
        category: "fact",
        salience: 0.4 + i * 0.02,
        sourceNodeId: a1.id,
        holders: i === 17 ? ["user"] : ["*"], // includes user-only memory so consolidation can reconcile secrets too
      });
    }

    const candidates = await findReconciliationCandidates(db, deps, {
      sessionId,
      characterId: session.characterId,
      ancestryNodeIds: [rootNodeId, u1.id, a1.id],
      queryText: "雾钟港码头货船登记档案",
    });
    expect(DEFAULT_RECONCILIATION_LIMIT).toBe(12);
    expect(candidates).toHaveLength(12);

    // Same-node skip with higher salience bumps salience; lower salience does not drop it
    const targetSameNode = candidates[0]!;
    const bumped = runImmediateTransaction(db, (conn) =>
      applyStagedMemoryOpsInTx(conn, {
        sessionId,
        characterId: session.characterId,
        targetNodeId: a1.id,
        ancestryNodeIds: [rootNodeId, u1.id, a1.id],
        forceDisableVec: true,
        ops: [
          {
            op: {
              action: "skip",
              targetMemoryId: targetSameNode.id,
              salience: 0.99,
            },
          },
          {
            op: {
              action: "skip",
              targetMemoryId: targetSameNode.id,
              salience: 0.1,
            },
          },
        ],
      }),
    );
    expect(bumped.createdCount).toBe(0);
    expect(bumped.skippedCount).toBe(2);
    const rowAfter = listSessionMemories(db, sessionId).find(
      (m) => m.id === targetSameNode.id,
    )!;
    expect(rowAfter.salience).toBe(0.99);
  });

  it("isolates update/supersede to branch A while keeping sibling branch B intact and safely degrades cross-branch/hallucinated targetMemoryId", async () => {
    const { db, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    const baseDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
    };

    const sharedMem = await createMemory(baseDeps, sessionId, {
      content: "铜钥匙最初存放在检疫站前厅抽屉里。",
      category: "fact",
      salience: 0.85,
      sourceNodeId: rootNodeId,
      epistemicType: "fact",
      holders: ["*"],
    });

    // Branch B (sibling) with its own branch-only memory
    const uB = appendUserNode(db, sessionId, rootNodeId, "分支B：去仓库看看。");
    const aB = appendAssistantNode(db, sessionId, uB.id, "分支B发现了暗门。");
    const branchBOnlyMem = await createMemory(baseDeps, sessionId, {
      content: "分支B独有：仓库东墙后有一道生锈暗门。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: aB.id,
      epistemicType: "fact",
      holders: ["*"],
    });

    // Branch A (active): supersedes sharedMem AND tries to target branchBOnlyMem (cross-branch!) & a hallucinated ID
    const uA = appendUserNode(db, sessionId, rootNodeId, "分支A：检查前厅抽屉。");
    const aA = appendAssistantNode(db, sessionId, uA.id, "抽屉空了，钥匙已转交给阿苔。");

    const stderrChunks: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      stderrChunks.push(
        typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
      );
      return true;
    });

    const remoteDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        makeOpenAiSse(
          JSON.stringify({
            memories: [
              {
                action: "supersede",
                targetMemoryId: sharedMem.id,
                content: "铜钥匙已不在前厅抽屉，而是被转交给了哑童阿苔。",
                category: "fact",
                salience: 0.92,
                epistemicType: "fact",
                holders: ["*"],
              },
              {
                action: "update",
                targetMemoryId: branchBOnlyMem.id, // cross-branch MUST be isolated & degraded to add!
                content: "码头北侧出现了一名穿油布雨衣的陌生水手。",
                category: "episodic",
                salience: 0.76,
                epistemicType: "fact",
                holders: ["*"],
              },
              {
                action: "supersede",
                targetMemoryId: "mem_hallucinated_sk_secret_id",
                content: "铜钥匙已不在前厅抽屉，而是被转交给了哑童阿苔！", // degraded -> Jaccard folds to skip!
                category: "fact",
                salience: 0.7,
                epistemicType: "fact",
                holders: ["*"],
              },
            ],
          }),
        ),
    };

    const resA = await extractMemoriesForConfirmedNode(remoteDeps, sessionId, aA.id);
    expect(resA.createdCount).toBe(2); // 1 supersede replacement + 1 degraded add (3rd folded to skip!)

    // Branch A recalls ONLY the new memory, never the superseded sharedMem
    const recallA = await retrieveAncestryMemories(baseDeps, {
      sessionId,
      queryText: "铜钥匙 抽屉 阿苔",
      limit: 10,
      ancestryNodeIds: [rootNodeId, uA.id, aA.id],
      includeSuperseded: false,
    });
    expect(recallA.memories.some((m) => m.id === sharedMem.id)).toBe(false);
    expect(recallA.memories.some((m) => m.content.includes("转交给了哑童阿苔"))).toBe(true);
    expect(recallA.memories.some((m) => m.content.includes("油布雨衣的陌生水手"))).toBe(true);

    // Branch B still sees BOTH sharedMem and branchBOnlyMem active (not superseded!)
    selectBranch(db, sessionId, aB.id);
    const branchBList = listSessionMemories(db, sessionId);
    expect(branchBList.find((m) => m.id === sharedMem.id)?.isSuperseded).toBe(false);
    expect(branchBList.find((m) => m.id === branchBOnlyMem.id)?.isSuperseded).toBe(false);

    // Sanitized warning logged without leaking raw untrusted targetMemoryId
    const logs = stderrChunks.join("");
    expect(logs).toContain("invalid_target_memory_id");
    expect(logs).not.toContain("mem_hallucinated_sk_secret_id");
  });

  it("persists lie, belief, and holders=['user'] secrets and enforces Actor firewall exclusion in buildGoldenPrompt", async () => {
    const { db, character, persona, session, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    const u1 = appendUserNode(
      db,
      sessionId,
      rootNodeId,
      "我暗中把407号铜钥匙藏进大衣衬里，口头上说自己从未进过检疫站。",
    );
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "陆怀舟半信半疑，以为你是港务局派来查账的文员。",
    );

    const deps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () =>
        makeOpenAiSse(
          // Also include unescaped ASCII quotes inside dialogue to verify jsonrepair integration
          '{"memories":[' +
            '{"action":"add","content":"玩家暗中将407号铜钥匙（key_407_private）藏在大衣衬里。","category":"fact","salience":0.96,"epistemicType":"fact","holders":["user"]},' +
            '{"action":"add","content":"玩家谎称"自己从未进过检疫站"。","category":"relationship","salience":0.85,"epistemicType":"lie","holders":["*"]},' +
            '{"action":"add","content":"陆怀舟深信玩家是港务局派来查账的文员。","category":"relationship","salience":0.82,"epistemicType":"belief","holders":["char"]}' +
          "]}",
        ),
    };

    const stderrChunks: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      stderrChunks.push(
        typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
      );
      return true;
    });

    const extracted = await extractMemoriesForConfirmedNode(deps, sessionId, a1.id);
    expect(extracted.createdCount).toBe(3);

    const stored = listSessionMemories(db, sessionId);
    const secret = stored.find((m) => m.content.includes("key_407_private"));
    const lie = stored.find((m) => m.epistemicType === "lie");
    const belief = stored.find((m) => m.epistemicType === "belief");
    expect(secret?.holders).toEqual(["user"]);
    expect(lie?.content).toContain("从未进过检疫站");
    expect(belief?.holders).toEqual(["char"]);
    expect(stderrChunks.join("")).toContain('"repaired":true');

    // Actor prompt physically excludes holders=["user"] key_407_private while keeping lie & belief
    // once a1 slides outside the verbatim history window.
    const padU = appendUserNode(
      db,
      sessionId,
      a1.id,
      "海雾漫过码头石阶，巡逻灯沿着防波堤缓缓扫过。".repeat(24),
    );
    const padA = appendAssistantNode(
      db,
      sessionId,
      padU.id,
      "港务值班室的旧挂钟滴答作响，潮声在廊柱间回荡。".repeat(24),
    );
    const u2 = appendUserNode(db, sessionId, padA.id, "检疫站的407号钥匙去哪了？");
    const compiled = await buildGoldenPrompt(
      { db, memoryDeps: deps },
      {
        session: {
          ...session,
          activeLeafId: u2.id,
          samplingParams: {
            ...session.samplingParams,
            contextBudgetTokens: 1_536,
            maxTokens: 256,
          },
        },
        character,
        persona,
        ancestry: [
          getMessageNode(db, sessionId, rootNodeId)!,
          u1,
          a1,
          padU,
          padA,
          u2,
        ],
        mode: "turn",
      },
    );
    expect(compiled.outOfWindowNodeIds).toContain(a1.id);
    expect(compiled.inspector.injectedMemoryIds).not.toContain(secret!.id);
    expect(compiled.compiled.systemPrompt).not.toContain("key_407_private");
    expect(compiled.compiled.dynamicContext).not.toContain("key_407_private");
    expect(compiled.compiled.dynamicContext).toContain("[你此刻深信的判断]");
    expect(compiled.compiled.dynamicContext).toContain("[你正刻意维持的谎言]");
  });

  it("regression #5b: rolls back memory_extracted_at=NULL and writes 0 heuristic rows on remote 500, timeout, truncated_length, false-stop unbalanced_json, and schema_mismatch, then succeeds on retry", async () => {
    const { db, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    const u1 = appendUserNode(db, sessionId, rootNodeId, "把银怀表递给检疫官。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "陆怀舟打开表盖，发现背面刻着十月十三日的停摆刻度。",
    );

    const stderrChunks: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      stderrChunks.push(
        typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
      );
      return true;
    });

    const failureCases: Array<{
      readonly label: string;
      readonly expectedReason: string;
      readonly fetchImpl: NonNullable<MemoryServiceDeps["fetchImpl"]>;
    }> = [
      {
        label: "HTTP 500",
        expectedReason: "upstream_error",
        fetchImpl: async () =>
          new Response("Internal error sk-mem-secret-a3-9099", { status: 500 }),
      },
      {
        label: "hung timeout",
        expectedReason: "timeout",
        fetchImpl: async () => new Promise<Response>(() => undefined),
      },
      {
        label: "length truncation",
        expectedReason: "truncated_length",
        fetchImpl: async () =>
          makeOpenAiSse(
            '{"memories":[{"content":"被截断的记忆',
            { finishReason: "length" },
          ),
      },
      {
        label: "false-stop unbalanced_json",
        expectedReason: "unbalanced_json",
        fetchImpl: async () =>
          makeOpenAiSse(
            '{"memories":[{"content":"完整一条"},{"content":"假stop截断未闭合',
            { finishReason: "stop" },
          ),
      },
      {
        label: "schema_mismatch",
        expectedReason: "schema_mismatch",
        fetchImpl: async () => makeOpenAiSse('{"memories":[{"action":"add","content":""}]}'),
      },
    ];

    for (const tc of failureCases) {
      stderrChunks.length = 0;
      const failDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
        resolveEmbeddingProvider: () => null,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: tc.fetchImpl,
      };
      const res = await extractMemoriesForConfirmedNode(
        failDeps,
        sessionId,
        a1.id,
        undefined,
        { remoteTimeoutMs: 40 },
      );
      expect(res.createdCount, tc.label).toBe(0);
      expect(res.memories, tc.label).toEqual([]);
      expect(
        getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt,
        `${tc.label} must roll back memory_extracted_at to NULL`,
      ).toBeNull();
      expect(listSessionMemories(db, sessionId), tc.label).toHaveLength(0);
      const logLine = stderrChunks.join("");
      expect(logLine, tc.label).toContain(`"reason":"${tc.expectedReason}"`);
      expect(logLine, tc.label).toContain('"component":"memory-extraction"');
      expect(logLine, tc.label).not.toContain("sk-mem-secret-a3-9099");
    }

    // Subsequent retry succeeds once remote recovers (also testing json_object 400 single-shot downgrade)
    let retryCalls = 0;
    const recoveredDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => {
        retryCalls += 1;
        if (retryCalls === 1) {
          return new Response(
            JSON.stringify({
              error: { message: "response_format json_object is not supported" },
            }),
            { status: 400, headers: { "Content-Type": "application/json" } },
          );
        }
        return makeOpenAiSse(
          JSON.stringify({
            memories: [
              {
                action: "add",
                content: "银怀表背面刻着十月十三日的停摆刻度。",
                category: "fact",
                salience: 0.88,
                epistemicType: "fact",
                holders: ["*"],
              },
            ],
          }),
        );
      },
    };
    const recovered = await extractMemoriesForConfirmedNode(
      recoveredDeps,
      sessionId,
      a1.id,
    );
    expect(retryCalls).toBe(2);
    expect(recovered.createdCount).toBe(1);
    expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).not.toBeNull();
  });

  it("keeps authoritative empty {'memories':[]} marked extracted, retains heuristic fallback for unconfigured/faux slots, and honors custom MemoryStewardRunner seam", async () => {
    const { db, sessionId, rootNodeId } = setupMemoryDb(true);
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    // 1) Authoritative empty {"memories":[]}
    const u1 = appendUserNode(db, sessionId, rootNodeId, "嗯。");
    const a1 = appendAssistantNode(db, sessionId, u1.id, "风吹过灯罩。");
    const emptyDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      lookupFn: SAFE_LOOKUP,
      fetchImpl: async () => makeOpenAiSse('{"memories":[]}'),
    };
    const emptyRes = await extractMemoriesForConfirmedNode(emptyDeps, sessionId, a1.id);
    expect(emptyRes.skipped).toBe(false);
    expect(emptyRes.createdCount).toBe(0);
    expect(getMessageNode(db, sessionId, a1.id)?.memoryExtractedAt).not.toBeNull();
    const repeat = await extractMemoriesForConfirmedNode(emptyDeps, sessionId, a1.id);
    expect(repeat.skipped).toBe(true);

    // 2) Faux slot keeps deterministic quote-aware heuristic fallback (with Jaccard dedupe)
    bindSlot(db, "memory", {
      providerId: FAUX_PROVIDER_ID,
      modelId: FAUX_CHAT_MODEL,
    });
    const u2 = appendUserNode(db, sessionId, a1.id, "我记下了南港旧仓库的暗门密码。");
    const a2 = appendAssistantNode(
      db,
      sessionId,
      u2.id,
      "她将铜制徽章放进你掌心作为信物。",
    );
    const fauxDeps: MemoryServiceDeps = {
      db,
      forceDisableVec: true,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
    };
    const fauxRes = await extractMemoriesForConfirmedNode(fauxDeps, sessionId, a2.id);
    expect(fauxRes.skipped).toBe(false);
    expect(fauxRes.createdCount).toBeGreaterThanOrEqual(1);

    // 3) Unconfigured slot keeps deterministic heuristic fallback
    const u3 = appendUserNode(db, sessionId, a2.id, "我们在灯塔底层发现了潮汐记录仪。");
    const a3 = appendAssistantNode(db, sessionId, u3.id, "记录仪指针停在零点一刻。");
    const uncfgRes = await extractMemoriesForConfirmedNode(
      {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      },
      sessionId,
      a3.id,
    );
    expect(uncfgRes.createdCount).toBeGreaterThanOrEqual(1);

    // 4) Custom MemoryStewardRunner seam (Stage 2.5 AgenticMemorySteward upgrade hook)
    await seedRemoteMemoryProvider(db);
    const u4 = appendUserNode(db, sessionId, a3.id, "检查密封信封。");
    const a4 = appendAssistantNode(db, sessionId, u4.id, "信封里装着港务总长的手谕。");
    const customSteward: MemoryStewardRunner = {
      planOps: async (input) => {
        expect(input.candidates.length).toBeGreaterThan(0);
        return {
          ok: true,
          repaired: false,
          latencyMs: 5,
          ops: [
            {
              action: "add",
              content: "密封信封内藏有港务总长亲笔手谕。",
              category: "fact",
              salience: 0.94,
              epistemicType: "fact",
              holders: ["*"],
            },
          ],
        };
      },
    };
    const seamRes = await extractMemoriesForConfirmedNode(
      {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
        resolveEmbeddingProvider: () => null,
      },
      sessionId,
      a4.id,
      undefined,
      { steward: customSteward },
    );
    expect(seamRes.createdCount).toBe(1);
    expect(seamRes.memories[0]?.content).toBe("密封信封内藏有港务总长亲笔手谕。");
  });

  it("M1: marks remote #5b rollback failed=true, retries failed node on next healthy turn confirmation, backs off on upstream outage, caps retries at 3, and re-extracts on edit", async () => {
    const { db: unitDb, sessionId: unitSessId, rootNodeId: unitRootId } =
      setupMemoryDb();
    openDbs.push(unitDb);
    await seedRemoteMemoryProvider(unitDb);
    const uu = appendUserNode(unitDb, unitSessId, unitRootId, "检查灯塔钥匙。");
    const ua = appendAssistantNode(
      unitDb,
      unitSessId,
      uu.id,
      "铜钥匙上刻着四零七号印记。",
    );
    const failRes = await extractMemoriesForConfirmedNode(
      {
        db: unitDb,
        forceDisableVec: true,
        resolveMemoryProvider: () => resolveSlotProvider(unitDb, "memory"),
        resolveEmbeddingProvider: () => null,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => new Response("server down", { status: 500 }),
      },
      unitSessId,
      ua.id,
    );
    expect(failRes.skipped).toBe(false);
    expect(failRes.failed).toBe(true);

    const okEmptyRes = await extractMemoriesForConfirmedNode(
      {
        db: unitDb,
        forceDisableVec: true,
        resolveMemoryProvider: () => resolveSlotProvider(unitDb, "memory"),
        resolveEmbeddingProvider: () => null,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () => makeOpenAiSse('{"memories":[]}'),
      },
      unitSessId,
      ua.id,
    );
    expect(okEmptyRes.skipped).toBe(false);
    expect(okEmptyRes.failed).toBe(false);

    // Runtime integration: node A fails once with 500, next turn confirms B (also 500 -> no retry storm),
    // third turn confirms C (200 -> retries one failed node), fourth turn confirms D (200 -> retries remaining).
    const extractedBodies: string[] = [];
    let failNodeACount = 1;
    let failAllMemory = false;

    const runtime = createServerRuntime({
      devMode: false,
      fauxChunkDelayMs: 0,
      forceDisableVec: true,
      lookupFn: SAFE_LOOKUP,
      outboundFetchImpl: async (input, init) => {
        const url = String(input);
        const rawBody = typeof init?.body === "string" ? init.body : "";
        if (url.includes("mem-retry.example.test")) {
          extractedBodies.push(rawBody);
          if (failAllMemory) {
            return new Response("outage", { status: 500 });
          }
          if (rawBody.includes("NODE_A_MARKER") && failNodeACount > 0) {
            failNodeACount -= 1;
            return new Response("transient 500", { status: 500 });
          }
          if (rawBody.includes("NODE_A_MARKER")) {
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  {
                    action: "add",
                    content: "节点A恢复抽取：码头铁闸藏有备用铜铃。",
                    category: "fact",
                    salience: 0.9,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                ],
              }),
            );
          }
          if (rawBody.includes("NODE_EDIT_MARKER")) {
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  {
                    action: "add",
                    content: "编辑节点恢复抽取：怀表改刻十月十四日。",
                    category: "fact",
                    salience: 0.88,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                ],
              }),
            );
          }
          return makeOpenAiSse('{"memories":[]}');
        }
        return makeOpenAiSse("主模型正常回应。");
      },
    });
    try {
      const chatProv = await createProvider(
        { db: runtime.db, lookupFn: SAFE_LOOKUP },
        {
          name: "Chat",
          kind: "openai-compatible",
          baseUrl: "https://chat-retry.example.test/v1",
          apiKey: "sk-chat",
          defaultModel: "chat-1",
          useOutboundProxy: false,
        },
      );
      const memProv = await createProvider(
        { db: runtime.db, lookupFn: SAFE_LOOKUP },
        {
          name: "Mem",
          kind: "openai-compatible",
          baseUrl: "https://mem-retry.example.test/v1",
          apiKey: "sk-mem",
          defaultModel: "mem-1",
          useOutboundProxy: false,
        },
      );
      bindSlot(runtime.db, "chat", { providerId: chatProv.id, modelId: "chat-1" });
      bindSlot(runtime.db, "memory", { providerId: memProv.id, modelId: "mem-1" });

      const ch = createCharacter(
        { db: runtime.db },
        v.parse(CreateCharacterInputSchema, { name: "陆怀舟", firstMes: "开场。" }),
      );
      const created = createSession(runtime.db, {
        characterId: ch.id,
        title: "重试验证",
        greetingIndex: 0,
        samplingParams: { executionMode: "classic" },
      });
      const sid = created.session.id;
      const rootId = created.ancestry[0]!.id;
      const u1 = appendUserNode(runtime.db, sid, rootId, "第一轮问询。");
      const nodeA = appendAssistantNode(
        runtime.db,
        sid,
        u1.id,
        "NODE_A_MARKER：码头铁闸后挂着铜铃。",
      );

      // Turn 2 confirms nodeA -> remote returns 500 -> rolled back to NULL
      const t2 = await runtime.app.request(`/api/sessions/${sid}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "继续观察码头。" }),
      });
      await t2.text();
      await runtime.taskTracker.drain(2_000);
      expect(getMessageNode(runtime.db, sid, nodeA.id)?.memoryExtractedAt).toBeNull();
      expect(extractedBodies.filter((b) => b.includes("NODE_A_MARKER"))).toHaveLength(1);

      // Turn 3 confirms nodeB while memory provider is completely down -> must NOT retry nodeA in the same failure cycle
      failAllMemory = true;
      const callsBeforeOutage = extractedBodies.length;
      const t3 = await runtime.app.request(`/api/sessions/${sid}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "沿着栈桥向前走。" }),
      });
      await t3.text();
      await runtime.taskTracker.drain(2_000);
      expect(extractedBodies.length - callsBeforeOutage).toBe(1);

      // Turn 4: memory recovers -> confirms nodeC (200) and retries 1 failed node
      failAllMemory = false;
      const t4 = await runtime.app.request(`/api/sessions/${sid}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "敲响候雾室门环。" }),
      });
      await t4.text();
      await runtime.taskTracker.drain(2_000);

      // Turn 5: confirms nodeD (200) and retries the other failed node (nodeA)
      const t5 = await runtime.app.request(`/api/sessions/${sid}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "推门而入。" }),
      });
      await t5.text();
      await runtime.taskTracker.drain(2_000);

      expect(getMessageNode(runtime.db, sid, nodeA.id)?.memoryExtractedAt).not.toBeNull();
      expect(
        listSessionMemories(runtime.db, sid).some((m) =>
          m.content.includes("节点A恢复抽取"),
        ),
      ).toBe(true);

      // Editing a failed rolled-back node must also trigger re-extraction
      const detailNow = await (
        await runtime.app.request(`/api/sessions/${sid}`)
      ).json() as { session: { activeLeafId: string } };
      const uEdit = appendUserNode(runtime.db, sid, detailNow.session.activeLeafId, "看怀表。");
      const nodeEdit = appendAssistantNode(runtime.db, sid, uEdit.id, "临时失败文本。");
      failAllMemory = true;
      const tFail = await runtime.app.request(`/api/sessions/${sid}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "再看一眼。" }),
      });
      await tFail.text();
      await runtime.taskTracker.drain(2_000);
      expect(getMessageNode(runtime.db, sid, nodeEdit.id)?.memoryExtractedAt).toBeNull();

      failAllMemory = false;
      const patchRes = await runtime.app.request(
        `/api/sessions/${sid}/messages/${nodeEdit.id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "NODE_EDIT_MARKER：怀表刻着十月十四日。" }),
        },
      );
      expect(patchRes.status).toBe(200);
      await runtime.taskTracker.drain(2_000);
      expect(getMessageNode(runtime.db, sid, nodeEdit.id)?.memoryExtractedAt).not.toBeNull();
      expect(
        listSessionMemories(runtime.db, sid).some((m) =>
          m.content.includes("编辑节点恢复抽取"),
        ),
      ).toBe(true);

      // Poison node cap: stops retrying automatically after 3 failed attempts
      const detailPoison = await (
        await runtime.app.request(`/api/sessions/${sid}`)
      ).json() as { session: { activeLeafId: string } };
      const uPoison = appendUserNode(runtime.db, sid, detailPoison.session.activeLeafId, "毒丸。");
      appendAssistantNode(runtime.db, sid, uPoison.id, "NODE_POISON_MARKER");
      failAllMemory = false;
      const poisonStart = extractedBodies.length;
      const poisonRuntime = createServerRuntime({
        devMode: false,
        fauxChunkDelayMs: 0,
        forceDisableVec: true,
        lookupFn: SAFE_LOOKUP,
        outboundFetchImpl: async (input, init) => {
          const url = String(input);
          const rawBody = typeof init?.body === "string" ? init.body : "";
          if (url.includes("mem-poison.example.test")) {
            if (rawBody.includes("POISON_ONLY")) {
              extractedBodies.push("POISON_HIT");
              return new Response("always fail", { status: 500 });
            }
            return makeOpenAiSse('{"memories":[]}');
          }
          return makeOpenAiSse("ok");
        },
      });
      try {
        const pc = await createProvider(
          { db: poisonRuntime.db, lookupFn: SAFE_LOOKUP },
          {
            name: "PC",
            kind: "openai-compatible",
            baseUrl: "https://chat-poison.example.test/v1",
            apiKey: "sk-c",
            defaultModel: "c1",
            useOutboundProxy: false,
          },
        );
        const pm = await createProvider(
          { db: poisonRuntime.db, lookupFn: SAFE_LOOKUP },
          {
            name: "PM",
            kind: "openai-compatible",
            baseUrl: "https://mem-poison.example.test/v1",
            apiKey: "sk-m",
            defaultModel: "m1",
            useOutboundProxy: false,
          },
        );
        bindSlot(poisonRuntime.db, "chat", { providerId: pc.id, modelId: "c1" });
        bindSlot(poisonRuntime.db, "memory", { providerId: pm.id, modelId: "m1" });
        const pch = createCharacter(
          { db: poisonRuntime.db },
          v.parse(CreateCharacterInputSchema, { name: "陆怀舟", firstMes: "hi" }),
        );
        const ps = createSession(poisonRuntime.db, {
          characterId: pch.id,
          title: "毒丸止损",
          greetingIndex: 0,
          samplingParams: { executionMode: "classic" },
        });
        const pu = appendUserNode(poisonRuntime.db, ps.session.id, ps.ancestry[0]!.id, "u");
        appendAssistantNode(poisonRuntime.db, ps.session.id, pu.id, "POISON_ONLY");
        for (let i = 0; i < 6; i += 1) {
          const r = await poisonRuntime.app.request(`/api/sessions/${ps.session.id}/turns`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ content: `第${String(i)}轮推进` }),
          });
          await r.text();
          await poisonRuntime.taskTracker.drain(2_000);
        }
        const poisonHits = extractedBodies
          .slice(poisonStart)
          .filter((entry) => entry === "POISON_HIT").length;
        // Initial attempt (1) + at most 3 auto-retries = 4 total
        expect(poisonHits).toBe(4);
      } finally {
        await poisonRuntime.shutdown();
      }
    } finally {
      await runtime.shutdown();
    }
  });

  it("M7: defers invalid targetMemoryId stderr diagnostics until after BEGIN IMMEDIATE write transaction commits", async () => {
    const { db, sessionId, rootNodeId } = setupMemoryDb();
    openDbs.push(db);
    await seedRemoteMemoryProvider(db);

    const u1 = appendUserNode(db, sessionId, rootNodeId, "核对旧档案编号。");
    const a1 = appendAssistantNode(
      db,
      sessionId,
      u1.id,
      "档案编号已更新为七零二号。",
    );

    const txStatesDuringStderr: boolean[] = [];
    const logged: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      const text =
        typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8");
      if (text.includes("invalid_target_memory_id")) {
        txStatesDuringStderr.push(db.inTransaction);
        logged.push(text);
      }
      return true;
    });

    const res = await extractMemoriesForConfirmedNode(
      {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
        resolveEmbeddingProvider: () => null,
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async () =>
          makeOpenAiSse(
            JSON.stringify({
              memories: [
                {
                  action: "update",
                  targetMemoryId: "mem_nonexistent_ghost_id",
                  content: "档案编号更新为七零二号。",
                  category: "fact",
                  salience: 0.85,
                  epistemicType: "fact",
                  holders: ["*"],
                },
              ],
            }),
          ),
      },
      sessionId,
      a1.id,
    );
    expect(res.failed).not.toBe(true);
    expect(logged.length).toBeGreaterThanOrEqual(1);
    expect(txStatesDuringStderr).toEqual(logged.map(() => false));
  });

  describe("cosine fast-fold, multi-target belief supersede, reserved belief slots & in-window RAG skip", () => {
    it("atomically supersedes multiple prior beliefs via extraTargetMemoryIds (capped <= 4) while keeping sibling forks intact", async () => {
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const deps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };

      const u1 = appendUserNode(db, sessionId, rootNodeId, "电话投诉，声音好耳熟。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "凛音怀疑对方是骚扰来电。");
      const u2 = appendUserNode(db, sessionId, a1.id, "是我，小凛。");
      const a2 = appendAssistantNode(db, sessionId, u2.id, "凛音怀疑是旧乐队黑崎打听的。");
      // Fork a sibling branch right after a2 before Turn 4 supersedes b1 & b2
      const uFork = appendUserNode(db, sessionId, a2.id, "平行分支：挂断电话。");
      selectBranch(db, sessionId, a2.id);
      const u3 = appendUserNode(db, sessionId, a2.id, "我是问母亲才知道的。");
      const a3 = appendAssistantNode(db, sessionId, u3.id, "凛音怀疑消息已经在家族圈传开。");
      const u4 = appendUserNode(db, sessionId, a3.id, "放心，别人不知道你的住址。");
      const a4 = appendAssistantNode(db, sessionId, u4.id, "凛音确认只有对方通过母亲得知近况。");

      const b1 = await createMemory(deps, sessionId, {
        sourceNodeId: a1.id,
        category: "fact",
        content: "凛音怀疑来电者是恶意骚扰的陌生人。",
        epistemicType: "belief",
        holders: ["char"],
        salience: 0.7,
      });
      const b2 = await createMemory(deps, sessionId, {
        sourceNodeId: a2.id,
        category: "fact",
        content: "凛音怀疑是黑崎泄漏了自己的赤川住址。",
        epistemicType: "belief",
        holders: ["char"],
        salience: 0.75,
      });
      const b3 = await createMemory(deps, sessionId, {
        sourceNodeId: a3.id,
        category: "fact",
        content: "凛音怀疑家族圈子里所有人都知道她的住址。",
        epistemicType: "belief",
        holders: ["char"],
        salience: 0.8,
      });

      const activeAncestry = [rootNodeId, u1.id, a1.id, u2.id, a2.id, u3.id, a3.id, u4.id, a4.id];
      const txRes = runImmediateTransaction(db, (conn) =>
        applyStagedMemoryOpsInTx(conn, {
          sessionId,
          characterId: character.id,
          targetNodeId: a4.id,
          ancestryNodeIds: activeAncestry,
          forceDisableVec: true,
          ops: [
            {
              op: {
                action: "supersede",
                targetMemoryId: b3.id,
                extraTargetMemoryIds: [b1.id, b2.id, b3.id], // duplicate of primary must dedupe
                content: "凛音确认仅青梅竹马通过母亲得知自己离开家族，赤川住址未在圈内扩散。",
                category: "fact",
                salience: 0.9,
                epistemicType: "belief",
                holders: ["char"],
              },
            },
          ],
        }),
      );

      expect(txRes.createdCount).toBe(1);
      expect(txRes.supersededCount).toBe(3);

      // Active branch only sees the new belief b4
      const activeRecalled = await retrieveAncestryMemories(deps, {
        sessionId,
        queryText: "凛音 住址 怀疑",
        ancestryNodeIds: activeAncestry,
        forActorFirewall: true,
        includeSuperseded: false,
        limit: 10,
      });
      const activeIds = activeRecalled.memories.map((m) => m.id);
      expect(activeIds).toEqual([txRes.memories[0]!.id]);

      // Sibling fork preserves b1 and b2 as active (I-4)
      const siblingAncestry = [rootNodeId, u1.id, a1.id, u2.id, a2.id, uFork.id];
      const siblingRecalled = await retrieveAncestryMemories(deps, {
        sessionId,
        queryText: "凛音",
        ancestryNodeIds: siblingAncestry,
        forActorFirewall: true,
        includeSuperseded: false,
        limit: 10,
      });
      const siblingIds = new Set(siblingRecalled.memories.map((m) => m.id));
      expect(siblingIds.has(b1.id)).toBe(true);
      expect(siblingIds.has(b2.id)).toBe(true);
      expect(siblingIds.has(txRes.memories[0]!.id)).toBe(false);

      // Hard cap MAX_EXTRA_SUPERSEDE_TARGETS === 4 enforced even when 6 extras are passed
      expect(MAX_EXTRA_SUPERSEDE_TARGETS).toBe(4);
      const extras: MemoryItemDto[] = [];
      for (let i = 0; i < 6; i += 1) {
        extras.push(
          await createMemory(deps, sessionId, {
            sourceNodeId: a4.id,
            category: "fact",
            content: `多余旧信念编号${String(i)}。`,
            epistemicType: "belief",
            holders: ["char"],
            salience: 0.5,
          }),
        );
      }
      const capRes = runImmediateTransaction(db, (conn) =>
        applyStagedMemoryOpsInTx(conn, {
          sessionId,
          characterId: character.id,
          targetNodeId: a4.id,
          ancestryNodeIds: activeAncestry,
          forceDisableVec: true,
          ops: [
            {
              op: {
                action: "supersede",
                targetMemoryId: txRes.memories[0]!.id,
                extraTargetMemoryIds: extras.map((e) => e.id),
                // Exact same text as primary must NOT be folded as no-op when extra targets exist
                content: "凛音确认仅青梅竹马通过母亲得知自己离开家族，赤川住址未在圈内扩散。",
                category: "fact",
                salience: 0.9,
                epistemicType: "belief",
                holders: ["char"],
              },
            },
          ],
        }),
      );
      expect(capRes.createdCount).toBe(1);
      expect(capRes.supersededCount).toBe(1 + MAX_EXTRA_SUPERSEDE_TARGETS);
    });

    it("physically rejects cross-branch extraTargetMemoryIds without creating edges", async () => {
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const deps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };

      const uMain = appendUserNode(db, sessionId, rootNodeId, "主分支开场。");
      const aMain = appendAssistantNode(db, sessionId, uMain.id, "主分支回复。");
      const uSib = appendUserNode(db, sessionId, rootNodeId, "兄弟分支开场。");
      const aSib = appendAssistantNode(db, sessionId, uSib.id, "兄弟分支回复。");

      const mainMem = await createMemory(deps, sessionId, {
        sourceNodeId: aMain.id,
        category: "fact",
        content: "主分支旧判断：钥匙在门卫室。",
        epistemicType: "belief",
        holders: ["char"],
      });
      const sibMem = await createMemory(deps, sessionId, {
        sourceNodeId: aSib.id,
        category: "fact",
        content: "兄弟分支独有判断：钥匙沉入港湾。",
        epistemicType: "belief",
        holders: ["char"],
      });

      const invalidEvents: string[] = [];
      const res = runImmediateTransaction(db, (conn) =>
        applyStagedMemoryOpsInTx(conn, {
          sessionId,
          characterId: character.id,
          targetNodeId: aMain.id,
          ancestryNodeIds: [rootNodeId, uMain.id, aMain.id],
          forceDisableVec: true,
          onInvalidTargetMemoryId: ({ reason }) => invalidEvents.push(reason),
          ops: [
            {
              op: {
                action: "supersede",
                targetMemoryId: mainMem.id,
                extraTargetMemoryIds: [sibMem.id],
                content: "主分支新判断：钥匙在钟楼柜台。",
                category: "fact",
                salience: 0.85,
                epistemicType: "belief",
                holders: ["char"],
              },
            },
          ],
        }),
      );

      expect(res.supersededCount).toBe(1);
      expect(invalidEvents).toEqual(["invalid_target_memory_id"]);
      const badEdges = db
        .prepare("SELECT COUNT(*) AS cnt FROM memory_edges WHERE target_memory_id = ?")
        .get(sibMem.id) as { cnt: number };
      expect(badEdges.cnt).toBe(0);
    });

    it("folds same-batch & cross-turn cosine duplicates outside BEGIN IMMEDIATE while never folding across different holders, epistemicType, or dim", async () => {
      expect(DUPLICATE_JACCARD_THRESHOLD).toBe(0.85);

      const unit = (a: number, b: number) => {
        const norm = Math.hypot(a, b);
        return new Float32Array([a / norm, b / norm, 0, 0]);
      };
      const baseVec = new Float32Array([1, 0, 0, 0]);
      const cos078 = unit(0.78, Math.sqrt(1 - 0.78 * 0.78));
      const cos083 = unit(0.83, Math.sqrt(1 - 0.83 * 0.83));
      const cos085 = unit(0.85, Math.sqrt(1 - 0.85 * 0.85));
      const cos086 = unit(0.86, Math.sqrt(1 - 0.86 * 0.86));
      const cos089 = unit(0.89, Math.sqrt(1 - 0.89 * 0.89));

      // Same-batch threshold = 0.80
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos085 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        )?.targetMemoryId,
      ).toBe("m1");
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos078 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();

      // Cross-turn non-episodic = 0.85; episodic = 0.87
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos083 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: false }],
        )?.targetMemoryId,
      ).toBe("m1");
      expect(
        findSemanticDuplicateInPool(
          { category: "episodic", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "fact", vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      // Symmetric when existing memory is episodic and candidate is fact
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "episodic", vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "episodic", epistemicType: "fact", holders: ["*"], vector: cos089 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: false }],
        )?.targetMemoryId,
      ).toBe("m1");

      // Different holders, epistemicType, or dim must NEVER fold even at cos = 1.0 (I-3)
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["user"], vector: baseVec },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "belief", holders: ["*"], vector: baseVec },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: new Float32Array([1, 0]) },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();

      // End-to-end extractMemoriesForConfirmedNode: same-batch cos=0.85 paraphrase folds outside tx, user-only secret kept
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      await seedRemoteMemoryProvider(db);
      const embedProv = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "Remote Embed",
          kind: "openai-compatible",
          baseUrl: "https://embed.example.test/v1",
          apiKey: "sk-embed-test",
          defaultModel: "bge-m3",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "embedding", { providerId: embedProv.id, modelId: "bge-m3" });

      const u1 = appendUserNode(db, sessionId, rootNodeId, "小凛今晚在赤川见。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "凛音答应下班后赴约。");

      const embedTxStates: boolean[] = [];
      let capturedSystemPrompt = "";
      const extracted = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (url, init) => {
            const urlStr = String(url);
            if (urlStr.includes("/embeddings")) {
              embedTxStates.push(db.inTransaction);
              const body = JSON.parse(String(init?.body ?? "{}")) as { input?: string };
              const text = String(body.input ?? "");
              const vec = text.includes("同义复述")
                ? Array.from(cos085)
                : Array.from(baseVec);
              return new Response(
                JSON.stringify({ data: [{ embedding: vec, index: 0 }] }),
                { status: 200, headers: { "Content-Type": "application/json" } },
              );
            }
            const chatBody = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSystemPrompt =
              chatBody.messages?.find((m) => m.role === "system")?.content ?? "";
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  {
                    action: "add",
                    content: "Alex与沈知南约定晚间八点半于北港站口会面。",
                    category: "fact",
                    salience: 0.75,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                  {
                    action: "add",
                    content: "同义复述：双方商定下班夜里前往北区车站碰头。",
                    category: "fact",
                    salience: 0.9,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                  {
                    action: "add",
                    content: "玩家私藏了当年乐队解散前的备用钥匙。",
                    category: "fact",
                    salience: 0.95,
                    epistemicType: "fact",
                    holders: ["user"],
                  },
                ],
              }),
            );
          },
        },
        sessionId,
        a1.id,
      );

      expect(extracted.failed).not.toBe(true);
      expect(extracted.createdCount).toBe(2); // 2nd same-batch paraphrase folded; 3rd user-only preserved
      expect(extracted.skippedOpsCount).toBe(1);
      expect(embedTxStates.length).toBeGreaterThanOrEqual(3);
      expect(embedTxStates.every((inTx) => inTx === false)).toBe(true);
      expect(capturedSystemPrompt).toContain("extraTargetMemoryIds");
      expect(capturedSystemPrompt).toContain('["char"]');
    });

    it("reserves up to 3 active belief slots inside findReconciliationCandidates even behind 15 high-salience facts", async () => {
      expect(RESERVED_BELIEF_RECONCILIATION_SLOTS).toBe(3);
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const deps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      const u1 = appendUserNode(db, sessionId, rootNodeId, "核查观测台档案。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "已完成档案登记。");
      const ancestryIds = [rootNodeId, u1.id, a1.id];

      for (let i = 0; i < 15; i += 1) {
        await createMemory(deps, sessionId, {
          sourceNodeId: a1.id,
          category: "fact",
          content: `观测台档案高优事实第${String(i + 1)}号：轨道能源读数正常。`,
          salience: 0.98 - i * 0.005,
          epistemicType: "fact",
          holders: ["*"],
        });
      }
      const beliefs: MemoryItemDto[] = [];
      for (let i = 0; i < 4; i += 1) {
        beliefs.push(
          await createMemory(deps, sessionId, {
            sourceNodeId: a1.id,
            category: "fact",
            content: `未解怀疑线索${String(i + 1)}：接线员声音像旧友。`,
            salience: 0.3 + i * 0.04,
            epistemicType: "belief",
            holders: ["char"],
          }),
        );
      }
      // Also create a superseded belief that must NEVER take a reserved slot
      const staleBelief = await createMemory(deps, sessionId, {
        sourceNodeId: a1.id,
        category: "fact",
        content: "已证伪旧怀疑：以为对方打错号码。",
        salience: 0.99,
        epistemicType: "belief",
        holders: ["char"],
      });
      runImmediateTransaction(db, (conn) => {
        conn
          .prepare(
            `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
             VALUES (?, ?, ?, ?, 'supersedes', 0.95, ?, ?)`,
          )
          .run("edge_stale_b", sessionId, beliefs[3]!.id, staleBelief.id, a1.id, Date.now());
      });

      const candidates = await findReconciliationCandidates(db, deps, {
        sessionId,
        characterId: character.id,
        ancestryNodeIds: ancestryIds,
        queryText: "观测台档案",
        limit: DEFAULT_RECONCILIATION_LIMIT,
      });
      expect(candidates).toHaveLength(DEFAULT_RECONCILIATION_LIMIT);
      const beliefCandidates = candidates.filter((m) => m.epistemicType === "belief");
      expect(beliefCandidates.length).toBeGreaterThanOrEqual(3);
      expect(candidates.some((m) => m.id === staleBelief.id)).toBe(false);
    });

    it("skips passive RAG (0 remote embedding calls) when outOfWindowNodeIds is empty and no persistent memories exist, yet recalls global/carryover/manual memories with 0 user-secret leak and splits Archivist memory inventory", async () => {
      const { db, character, persona, session, sessionId, rootNodeId } =
        setupMemoryDb();
      openDbs.push(db);
      const embedProv = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "Remote Embed RAG",
          kind: "openai-compatible",
          baseUrl: "https://embed-rag.example.test/v1",
          apiKey: "sk-embed-rag",
          defaultModel: "bge-m3",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "embedding", { providerId: embedProv.id, modelId: "bge-m3" });

      let embedHttpCalls = 0;
      const deps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
        lookupFn: SAFE_LOOKUP,
        fetchImpl: async (url) => {
          if (String(url).includes("/embeddings")) {
            embedHttpCalls += 1;
            return new Response(
              JSON.stringify({ data: [{ embedding: [1, 0, 0, 0], index: 0 }] }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            );
          }
          return new Response("not found", { status: 404 });
        },
      };

      const u1 = appendUserNode(db, sessionId, rootNodeId, "今天在赤川站台遇见了凛音。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "凛音低声打了个招呼。");
      const u2 = appendUserNode(db, sessionId, a1.id, "你还记得站台的事和全局约定吗？");
      const ancestry = [getMessageNode(db, sessionId, rootNodeId)!, u1, a1, u2];

      // Seed strictly in-window node-linked memory (reset counter after creation)
      const inWindowMem = await createMemory(deps, sessionId, {
        sourceNodeId: a1.id,
        category: "episodic",
        content: "赤川站台打招呼记录。",
        holders: ["*"],
        epistemicType: "fact",
      });
      embedHttpCalls = 0;

      const skippedOut = await buildGoldenPrompt(
        { db, memoryDeps: deps },
        {
          session: {
            ...session,
            activeLeafId: u2.id,
            samplingParams: {
              ...session.samplingParams,
              contextBudgetTokens: 32_768,
              executionMode: "singularity",
            },
          },
          character,
          persona,
          ancestry,
          mode: "turn",
        },
      );
      expect(skippedOut.outOfWindowNodeIds).toEqual([]);
      expect(embedHttpCalls).toBe(0);
      expect(skippedOut.inspector.injectedMemoryIds).toEqual([]);

      // Add global, manual (source_node_id IS NULL), loop carryover, and user-only secret memories
      const globalMem = await createMemory(deps, sessionId, {
        sourceNodeId: null,
        isGlobal: true,
        category: "fact",
        content: "全局约定：雨夜在钟楼屋顶汇合。",
        holders: ["*"],
        epistemicType: "fact",
      });
      const manualMem = await createMemory(deps, sessionId, {
        sourceNodeId: null,
        isGlobal: false,
        category: "relationship",
        content: "手动设定：两人自幼在钢琴教室相识。",
        holders: ["*"],
        epistemicType: "fact",
      });
      const carryoverMem = await createMemory(deps, sessionId, {
        sourceNodeId: a1.id,
        category: "fact",
        content: "周目继承：上一轮的金属徽章编号 09。",
        holders: ["char"],
        epistemicType: "fact",
      });
      db.prepare("UPDATE memories SET is_loop_carryover = 1 WHERE id = ?").run(
        carryoverMem.id,
      );
      const userSecret = await createMemory(deps, sessionId, {
        sourceNodeId: null,
        isGlobal: false,
        category: "fact",
        content: "玩家绝对机密_SECRET_9999。",
        holders: ["user"],
        epistemicType: "fact",
        salience: 1.0,
      });
      embedHttpCalls = 0;

      // Seed 1 unshown lorebook entry so Skip Gate lets Archivist run and we inspect split counts
      const diagBook = createLorebook(db, {
        name: "F4SplitBook",
        description: "",
        characterId: character.id,
        scanDepth: 4,
        tokenBudget: 4_096,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      createLorebookEntry(db, diagBook.id, {
        name: "未触发背景条",
        keys: ["绝不会出现的词"],
        secondaryKeys: [],
        content: "仅供测试查档目录非空。",
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: true,
        excludeRecursion: true,
        insertionOrder: 10,
        position: "before_char",
        depth: 4,
        sticky: 0,
      });

      const persistentOut = await buildGoldenPrompt(
        {
          db,
          memoryDeps: deps,
        },
        {
          session: {
            ...session,
            activeLeafId: u2.id,
            samplingParams: {
              ...session.samplingParams,
              contextBudgetTokens: 32_768,
            },
          },
          character,
          persona,
          ancestry,
          mode: "turn",
        },
      );

      expect(embedHttpCalls).toBe(1);
      expect(persistentOut.inspector.injectedMemoryIds).toContain(globalMem.id);
      expect(persistentOut.inspector.injectedMemoryIds).toContain(manualMem.id);
      expect(persistentOut.inspector.injectedMemoryIds).toContain(carryoverMem.id);
      expect(persistentOut.inspector.injectedMemoryIds).not.toContain(inWindowMem.id);
      expect(persistentOut.inspector.injectedMemoryIds).not.toContain(userSecret.id);
      expect(persistentOut.compiled.dynamicContext).not.toContain("SECRET_9999");

      // Bucket-matched recalledPersistentOrOutOfWindowCount ignores recalled in-window IDs
      const summaryOnlyInWindowRecalled = describeActorVisibleActiveMemories(
        db,
        sessionId,
        character.id,
        ancestry.map((n) => n.id),
        ancestry.map((n) => n.id),
        [inWindowMem.id],
      );
      expect(summaryOnlyInWindowRecalled.persistentOrOutOfWindowCount).toBe(3);
      expect(summaryOnlyInWindowRecalled.recalledPersistentOrOutOfWindowCount).toBe(0);
    });
  });

  describe("supersede-first same-batch dedup, calibrated bge-m3 thresholds, dual fact+belief supersede & userName in episode summaries", () => {
    const unit2 = (cos: number) =>
      new Float32Array([cos, Math.sqrt(Math.max(0, 1 - cos * cos)), 0, 0]);
    const baseVec = new Float32Array([1, 0, 0, 0]);

    it("t10-same-batch-dup: runs valid update/supersede before add & invalid-target ops so [add, supersede] at cos=0.88 persists 1 row with supersedes edge", async () => {
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      await seedRemoteMemoryProvider(db);
      const embedProv = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "Remote Embed G5b",
          kind: "openai-compatible",
          baseUrl: "https://embed.example.test/v1",
          apiKey: "plx-demo-embed-g5b",
          defaultModel: "bge-m3",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "embedding", { providerId: embedProv.id, modelId: "bge-m3" });

      const cos088 = unit2(0.88);
      const orthoVec = new Float32Array([0, 0, 1, 0]);

      const u0 = appendUserNode(db, sessionId, rootNodeId, "明天排练还是下午三点吗？");
      const a0 = appendAssistantNode(db, sessionId, u0.id, "暂时不确定，可能是三点。");
      const seedDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      const oldBelief = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a0.id,
        category: "fact",
        content: "青禾猜测明天排练可能安排在下午三点。",
        salience: 0.7,
        epistemicType: "belief",
        holders: ["*"],
      });
      const oldLoc = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a0.id,
        category: "world_state",
        content: "原定场地在旧仓库排练室。",
        salience: 0.7,
        epistemicType: "fact",
        holders: ["*"],
      });

      const u1 = appendUserNode(db, sessionId, a0.id, "刚确认改到明天五点，场地也换到EchoHall。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "好的，明天下午五点在EchoHall见。");

      const extracted = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (url, init) => {
            const urlStr = String(url);
            if (urlStr.includes("/embeddings")) {
              const body = JSON.parse(String(init?.body ?? "{}")) as { input?: string };
              const text = String(body.input ?? "");
              let vec = baseVec;
              if (text.includes("十七点")) {
                vec = cos088;
              } else if (text.includes("EchoHall")) {
                vec = text.includes("错误目标")
                  ? new Float32Array([0, Math.sqrt(1 - 0.85 * 0.85), 0.85, 0])
                  : orthoVec;
              }
              return new Response(
                JSON.stringify({ data: [{ embedding: Array.from(vec), index: 0 }] }),
                { status: 200, headers: { "Content-Type": "application/json" } },
              );
            }
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  // Model outputs `add` BEFORE `supersede` (exact T10 bug repro)
                  {
                    action: "add",
                    content: "Alex与青禾确认明天排练改到下午五点。",
                    category: "fact",
                    salience: 0.92,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                  {
                    action: "supersede",
                    targetMemoryId: oldBelief.id,
                    content: "双方已确定明日合练改期至十七点。",
                    category: "fact",
                    salience: 0.85,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                  // Also test invalid-target supersede placed BEFORE valid-target update (cos=0.85)
                  {
                    action: "supersede",
                    targetMemoryId: "mem_nonexistent_target",
                    content: "错误目标：排练地点已变更至EchoHall。",
                    category: "world_state",
                    salience: 0.8,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                  {
                    action: "update",
                    targetMemoryId: oldLoc.id,
                    content: "最新场地已改为EchoHall排练厅。",
                    category: "world_state",
                    salience: 0.88,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                ],
              }),
            );
          },
        },
        sessionId,
        a1.id,
      );

      expect(extracted.failed).not.toBe(true);
      expect(extracted.createdCount).toBe(2);
      expect(extracted.skippedOpsCount).toBe(2);
      expect(extracted.supersededCount).toBe(2);

      const allListed = listSessionMemories(db, sessionId);
      const activeIds = new Set(
        allListed.filter((m) => !m.isSuperseded).map((m) => m.id),
      );
      expect(activeIds.has(oldBelief.id)).toBe(false);
      expect(activeIds.has(oldLoc.id)).toBe(false);
      expect(activeIds.size).toBe(2);
      const timeMem = allListed.find(
        (m) => !m.isSuperseded && m.content.includes("十七点"),
      );
      expect(timeMem).toBeDefined();
      expect(timeMem?.salience).toBeCloseTo(0.92, 4);

      const supersedeEdges = db
        .prepare(
          "SELECT target_memory_id FROM memory_edges WHERE session_id = ? AND relation = 'supersedes'",
        )
        .all(sessionId) as Array<{ target_memory_id: string }>;
      expect(supersedeEdges.map((e) => e.target_memory_id).sort()).toEqual(
        [oldBelief.id, oldLoc.id].sort(),
      );

      // Direct pure stability check on sortStagedMemoryOpsForConsolidation
      const sorted = sortStagedMemoryOpsForConsolidation(
        [
          { action: "skip", targetMemoryId: "m_skip" },
          { action: "add", content: "add1", category: "fact", salience: 0.7, epistemicType: "fact", holders: ["*"] },
          { action: "supersede", targetMemoryId: "m_invalid", content: "bad", category: "fact", salience: 0.7, epistemicType: "fact", holders: ["*"] },
          { action: "add", content: "add2", category: "fact", salience: 0.7, epistemicType: "fact", holders: ["*"] },
          { action: "update", targetMemoryId: "m_ok1", content: "u1", category: "fact", salience: 0.8, epistemicType: "fact", holders: ["*"] },
          { action: "supersede", targetMemoryId: "m_ok2", content: "s2", category: "fact", salience: 0.9, epistemicType: "fact", holders: ["*"] },
        ],
        new Set(["m_ok1", "m_ok2"]),
      );
      expect(
        sorted.map((op) =>
          op.action === "skip"
            ? `skip:${op.targetMemoryId ?? ""}`
            : `${op.action}:${op.content}`,
        ),
      ).toEqual([
        "update:u1",
        "supersede:s2",
        "supersede:bad",
        "add:add1",
        "add:add2",
        "skip:m_skip",
      ]);
    });

    it("calibrates bge-m3 semantic dedup thresholds to 0.80 / 0.85 / 0.87 while strictly keeping epistemicType & holders parity at cos=0.99 (I-3)", () => {
      expect(SEMANTIC_DUP_SAME_BATCH_COSINE).toBe(0.8);
      expect(SEMANTIC_DUP_CROSS_TURN_COSINE).toBe(0.85);
      expect(SEMANTIC_DUP_EPISODIC_COSINE).toBe(0.87);

      const cos078 = unit2(0.78);
      const cos081 = unit2(0.81);
      const cos083 = unit2(0.83);
      const cos086 = unit2(0.86);
      const cos088 = unit2(0.88);
      const cos099 = unit2(0.99);

      // Same-batch: 0.80
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos078 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos081 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        )?.targetMemoryId,
      ).toBe("m1");

      // Cross-turn non-episodic: 0.85
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos083 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "fact", vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "fact", vector: baseVec, sameBatch: false }],
        )?.targetMemoryId,
      ).toBe("m1");

      // Cross-turn episodic: 0.87 (symmetric)
      expect(
        findSemanticDuplicateInPool(
          { category: "episodic", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "fact", vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["*"], vector: cos086 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "episodic", vector: baseVec, sameBatch: false }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "episodic", epistemicType: "fact", holders: ["*"], vector: cos088 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], category: "fact", vector: baseVec, sameBatch: false }],
        )?.targetMemoryId,
      ).toBe("m1");

      // I-3 parity: cos = 0.99 across distinct holders or epistemicType MUST NEVER fold
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["user"], vector: cos099 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "fact", holders: ["char"], vector: cos099 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "belief", holders: ["*"], vector: cos099 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
      expect(
        findSemanticDuplicateInPool(
          { category: "fact", epistemicType: "lie", holders: ["*"], vector: cos099 },
          [{ id: "m1", epistemicType: "fact", holders: ["*"], vector: baseVec, sameBatch: true }],
        ),
      ).toBeNull();
    });

    it("t12-bill-retcon-dual-supersede: supersedes both belief and mirror fact atomically and prompts for dual supersede, update preference, and 0-1 restraint", async () => {
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      await seedRemoteMemoryProvider(db);

      const u0 = appendUserNode(db, sessionId, rootNodeId, "刚才咖啡店的账单是你结的吧？");
      const a0 = appendAssistantNode(db, sessionId, u0.id, "嗯，我想应该是我垫付的。");
      const seedDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      const oldBelief = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a0.id,
        category: "fact",
        content: "角色以为咖啡店账单由自己垫付。",
        salience: 0.78,
        epistemicType: "belief",
        holders: ["*"],
      });
      const mirrorFact = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a0.id,
        category: "fact",
        content: "咖啡店账单已由角色在柜台垫付。",
        salience: 0.82,
        epistemicType: "fact",
        holders: ["*"],
      });

      const u1 = appendUserNode(db, sessionId, a0.id, "不对，小票在我兜里，是我扫码付的。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "确实记错了，原来是 Alex 结的账。");

      let capturedSystemPrompt = "";
      const extracted = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => null,
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (_url, init) => {
            const body = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSystemPrompt =
              body.messages?.find((m) => m.role === "system")?.content ?? "";
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  {
                    action: "supersede",
                    targetMemoryId: oldBelief.id,
                    extraTargetMemoryIds: [mirrorFact.id],
                    content: "核对小票后确认咖啡店账单实际由 Alex 扫码支付，并非角色垫付。",
                    category: "fact",
                    salience: 0.9,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                ],
              }),
            );
          },
        },
        sessionId,
        a1.id,
      );

      expect(extracted.failed).not.toBe(true);
      expect(extracted.createdCount).toBe(1);
      expect(extracted.supersededCount).toBe(2);
      const listed = listSessionMemories(db, sessionId);
      const active = listed.filter((m) => !m.isSuperseded);
      expect(active).toHaveLength(1);
      expect(active[0]?.content).toContain("Alex 扫码支付");
      const retiredIds = listed
        .filter((m) => m.isSuperseded)
        .map((m) => m.id)
        .sort();
      expect(retiredIds).toEqual([oldBelief.id, mirrorFact.id].sort());

      // Prompt instructs dual fact+belief supersede, update-over-add for existing facts, and 0-1 restraint
      expect(capturedSystemPrompt).toMatch(/mirror|BOTH.*belief.*fact/i);
      expect(capturedSystemPrompt).toMatch(/action="update"/i);
      expect(capturedSystemPrompt).toMatch(/0\s*(?:or|–|-|to)\s*1/i);
      expect(capturedSystemPrompt).toContain('{"memories":[]}');
    });

    it("distillEpisodeSummary: labels user (Alex) and assistant (charName), instructs preserving names, and aligns chunk boundaries on non-empty dialog nodes (#10)", async () => {
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const rinPersona = createPersona(db, {
        name: "Alex",
        description: "乐队经纪人兼键盘手。",
        isDefault: false,
      });
      updateSession(db, sessionId, { personaId: rinPersona.id });

      // Insert an empty `<think>`-only assistant node to verify #10 does not drift the 8-message dialog chunk boundary
      const emptyThink = appendAssistantNode(
        db,
        sessionId,
        rootNodeId,
        "<think>仅内部思考，无可见正文</think>",
      );
      let parentId = emptyThink.id;
      const dialogNodeIds: string[] = [rootNodeId];
      for (let i = 1; i <= 7; i += 1) {
        const u = appendUserNode(db, sessionId, parentId, `第${String(i)}轮：我去 EchoHall 取琴谱。`);
        dialogNodeIds.push(u.id);
        const a = appendAssistantNode(db, sessionId, u.id, `第${String(i)}轮：收到，在门口等你。`);
        dialogNodeIds.push(a.id);
        parentId = a.id;
      }
      // 15 non-empty dialog nodes (root + 14) + 1 empty think node = 16 raw nodes.
      // With nearHorizonTurns = 4, chunkSize = 8 -> 8th non-empty dialog node is dialogNodeIds[7].
      await seedRemoteMemoryProvider(db);
      let capturedSystem = "";
      let capturedTranscript = "";
      const remoteRes = await maybeDistillEpisodeSummary(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => null,
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (_url, init) => {
            const body = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSystem =
              body.messages?.find((m) => m.role === "system")?.content ?? "";
            capturedTranscript =
              body.messages?.find((m) => m.role === "user")?.content ?? "";
            return makeOpenAiSse(
              `Alex 与${character.name}多次在 EchoHall 交接琴谱并约定门口会合。`,
            );
          },
        },
        sessionId,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );

      expect(remoteRes.distilled).toBe(true);
      expect(remoteRes.boundaryNodeId).toBe(dialogNodeIds[7]);
      expect(capturedTranscript).toContain("user (Alex):");
      expect(capturedTranscript).toContain(`assistant (${character.name}):`);
      expect(capturedSystem).toContain("Alex");
      expect(capturedSystem).toContain(character.name);

      // Offline deterministic fallback also preserves canonical names
      db.prepare("UPDATE message_nodes SET episode_summary = NULL WHERE id = ?").run(
        dialogNodeIds[7]!,
      );
      const offlineRes = await maybeDistillEpisodeSummary(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => null,
          resolveEmbeddingProvider: () => null,
        },
        sessionId,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );
      expect(offlineRes.distilled).toBe(true);
      expect(offlineRes.summary).toContain("Alex：");
      expect(offlineRes.summary).toContain(`${character.name}：`);
    });

    it("Review #2 P2-#7, #8, #9 & Nit-3: syncs createdDtos salience after skip bump, clears shifted legacy interior summaries, guards leading-node concurrent edits, and sanitizes speaker names before prompt/macro expansion", async () => {
      // P2-#7: applySameNodeSkip updates returned `memories` DTO snapshot to match SQLite
      const { db: db7, character: c7, sessionId: s7, rootNodeId: r7 } = setupMemoryDb();
      openDbs.push(db7);
      const u7 = appendUserNode(db7, s7, r7, "约定改到五点。");
      const a7 = appendAssistantNode(db7, s7, u7.id, "好的，五点见。");
      const seed7: MemoryServiceDeps = {
        db: db7,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      const old7 = await createMemory(seed7, s7, {
        sourceNodeId: r7,
        category: "fact",
        content: "原先暂定三点见面。",
        salience: 0.6,
        epistemicType: "belief",
        holders: ["*"],
      });
      const tx7 = runImmediateTransaction(db7, (conn) =>
        applyStagedMemoryOpsInTx(conn, {
          sessionId: s7,
          characterId: c7.id,
          targetNodeId: a7.id,
          ancestryNodeIds: [r7, u7.id, a7.id],
          forceDisableVec: true,
          ops: [
            {
              memoryId: "mem_g5b_r2_primary",
              op: {
                action: "supersede",
                targetMemoryId: old7.id,
                content: "双方确认改到下午五点见面。",
                category: "fact",
                salience: 0.7,
                epistemicType: "fact",
                holders: ["*"],
              },
            },
            {
              op: {
                action: "skip",
                targetMemoryId: "mem_g5b_r2_primary",
                salience: 0.95,
              },
            },
          ],
        }),
      );
      expect(tx7.memories).toHaveLength(1);
      expect(tx7.memories[0]?.salience).toBeCloseTo(0.95, 4);
      expect(tx7.memories[0]?.version).toBe(2);

      // P2-#8, #9a, #9b & Nit-3
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const specialChar = createCharacter(
        { db },
        v.parse(CreateCharacterInputSchema, {
          name: '凛<think>音\n"队长"',
          description: "",
          firstMes: "开场白：{{char}} 欢迎 {{user}}。",
        }),
      );
      const weirdPersona = createPersona(db, {
        name: 'Alex\n"Admin"',
        description: "测试换行与引号。",
        isDefault: false,
      });
      const sess2 = createSession(db, {
        characterId: specialChar.id,
        personaId: weirdPersona.id,
        title: "Review2摘要边界测试",
        greetingIndex: 0,
        samplingParams: { executionMode: "singularity" },
      });
      const sid = sess2.session.id;
      const root2 = sess2.ancestry[0]!.id;
      expect(sessionId).not.toBe(sid);
      expect(rootNodeId).not.toBe(root2);

      // Make root2 itself an empty `<think>` node so `firstAncestryIndex = 1` and `root2` sits BEFORE the chunk slice (#9a)
      db.prepare("UPDATE message_nodes SET content = '<think>隐藏思考</think>' WHERE id = ?").run(
        root2,
      );
      let parentId = root2;
      const dialogs: string[] = [];
      for (let i = 1; i <= 7; i += 1) {
        const u = appendUserNode(db, sid, parentId, `第${String(i)}轮对话。`);
        dialogs.push(u.id);
        const a = appendAssistantNode(
          db,
          sid,
          u.id,
          `<think>内部念头</think>第${String(i)}轮回复：{{char}} 记录完成。`,
        );
        dialogs.push(a.id);
        parentId = a.id;
      }
      // Plant a legacy shifted summary on dialogs[6] (raw ancestry[7])
      db.prepare("UPDATE message_nodes SET episode_summary = ? WHERE id = ?").run(
        "旧版错位摘要",
        dialogs[6]!,
      );
      await seedRemoteMemoryProvider(db);

      // P2-#9a: mutating a leading empty node BEFORE `firstAncestryIndex` in-flight aborts commit
      const raceRes = await maybeDistillEpisodeSummary(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => null,
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async () => {
            db.prepare(
              "UPDATE message_nodes SET content = '现在变成非空正文', version = version + 1 WHERE id = ?",
            ).run(root2);
            return makeOpenAiSse("并发期间生成的过期摘要。");
          },
        },
        sid,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );
      expect(raceRes.distilled).toBe(false);
      // Restore root2 back to empty so dialogs[7] is once again the aligned boundary
      db.prepare(
        "UPDATE message_nodes SET content = '<think>隐藏思考</think>', version = version + 1 WHERE id = ?",
      ).run(root2);

      // P2-#8 & #9b & Nit-3: aligned summary writes to dialogs[7], atomically clears legacy dialogs[6],
      // sanitizes newline/quote speaker names, and strips assistant <think> BEFORE macro expansion
      let capturedSys = "";
      let capturedUser = "";
      const alignedRes = await maybeDistillEpisodeSummary(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => null,
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (_url, init) => {
            const body = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSys = body.messages?.find((m) => m.role === "system")?.content ?? "";
            capturedUser = body.messages?.find((m) => m.role === "user")?.content ?? "";
            return makeOpenAiSse("对齐后的新版摘要内容。");
          },
        },
        sid,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );
      expect(alignedRes.distilled).toBe(true);
      expect(alignedRes.boundaryNodeId).toBe(dialogs[7]);
      expect(getMessageNode(db, sid, dialogs[6]!)?.episodeSummary).toBeNull();
      expect(getMessageNode(db, sid, dialogs[7]!)?.episodeSummary).toBe(
        "对齐后的新版摘要内容。",
      );
      expect(capturedSys).not.toContain("\n");
      expect(capturedSys).toContain('\\"Admin\\"');
      expect(capturedUser).toContain('user (Alex "Admin"):');
      // Assistant `<think>` stripped BEFORE `{{char}}` expansion so `<think>` inside charName survives verbatim
      expect(capturedUser).toContain('凛<think>音\n"队长"');
      expect(capturedUser).not.toContain("内部念头");

      // Offline deterministic summary stays single-line (no raw `\n` from names)
      db.prepare("UPDATE message_nodes SET episode_summary = NULL WHERE id = ?").run(
        dialogs[7]!,
      );
      const offRes = await maybeDistillEpisodeSummary(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => null,
          resolveEmbeddingProvider: () => null,
        },
        sid,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );
      expect(offRes.distilled).toBe(true);
      expect(offRes.summary).not.toContain("\n");
      expect(offRes.summary).toContain('Alex "Admin"：');
    });

    it("G6a: logs desensitized info telemetry with token usage on successful remote extract and episode_summary", async () => {
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const dummyKey = "plx-demo-mem-telemetry-9911";
      const prov = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "Memory Telemetry Provider",
          kind: "openai-compatible",
          baseUrl: "https://memory.example.test/v1",
          apiKey: dummyKey,
          defaultModel: "deepseek-chat",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "memory", { providerId: prov.id, modelId: "deepseek-chat" });

      const u1 = appendUserNode(
        db,
        sessionId,
        rootNodeId,
        "PRIVATE_USER_LINE_CHECK 昨晚把钥匙交给林雾了。",
      );
      const a1 = appendAssistantNode(
        db,
        sessionId,
        u1.id,
        "林雾点头把黄铜钥匙收进大衣内袋。",
      );
      let parentId = a1.id;
      for (let i = 0; i < 6; i += 1) {
        const u = appendUserNode(db, sessionId, parentId, `第 ${String(i + 2)} 轮对话内容`);
        const a = appendAssistantNode(db, sessionId, u.id, `第 ${String(i + 2)} 轮回复内容`);
        parentId = a.id;
      }

      const stderrChunks: string[] = [];
      const origWrite = process.stderr.write.bind(process.stderr);
      process.stderr.write = ((chunk: string | Uint8Array) => {
        stderrChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
        return true;
      }) as typeof process.stderr.write;

      try {
        const extRes = await extractMemoriesForConfirmedNode(
          {
            db,
            forceDisableVec: true,
            resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
            resolveEmbeddingProvider: () => null,
            lookupFn: SAFE_LOOKUP,
            fetchImpl: async () =>
              makeOpenAiSse(
                JSON.stringify({
                  memories: [
                    {
                      action: "add",
                      content: "Alex 将黄铜钥匙交给林雾保管。",
                      category: "fact",
                      salience: 0.85,
                      epistemicType: "fact",
                      holders: ["*"],
                    },
                  ],
                }),
                { promptTokens: 1420, completionTokens: 88 },
              ),
          },
          sessionId,
          a1.id,
        );
        expect(extRes.createdCount).toBe(1);

        const sumRes = await maybeDistillEpisodeSummary(
          {
            db,
            forceDisableVec: true,
            resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
            resolveEmbeddingProvider: () => null,
            lookupFn: SAFE_LOOKUP,
            fetchImpl: async () =>
              makeOpenAiSse("Alex 将黄铜钥匙交给林雾，随后推进了后续对话。", {
                promptTokens: 980,
                completionTokens: 42,
              }),
          },
          sessionId,
          { nearHorizonTurns: 4, chunkSize: 8 },
        );
        expect(sumRes.distilled).toBe(true);
      } finally {
        process.stderr.write = origWrite;
      }

      const rawLog = stderrChunks.join("");
      expect(rawLog).not.toContain(dummyKey);
      expect(rawLog).not.toContain("PRIVATE_USER_LINE_CHECK");
      const infoLines = rawLog
        .split(/\r?\n/)
        .filter((line) => line.startsWith("[parallax-server] info: "))
        .map((line) => JSON.parse(line.slice("[parallax-server] info: ".length)) as Record<string, unknown>)
        .filter((r) => r["component"] === "memory-extraction");

      const extLog = infoLines.find((r) => r["operation"] === "extract");
      expect(extLog).toBeDefined();
      expect(extLog?.["reason"]).toBe("ok");
      expect(extLog?.["sessionId"]).toBe(sessionId);
      expect(extLog?.["nodeId"]).toBe(a1.id);
      expect(extLog?.["inputTokens"]).toBe(1420);
      expect(extLog?.["outputTokens"]).toBe(88);
      expect(extLog?.["opsCount"]).toBe(1);
      expect(extLog?.["createdCount"]).toBe(1);
      expect(extLog?.["supersededCount"]).toBe(0);
      expect(extLog?.["skippedOpsCount"]).toBe(0);
      expect(typeof extLog?.["latencyMs"]).toBe("number");

      const sumLog = infoLines.find((r) => r["operation"] === "episode_summary");
      expect(sumLog).toBeDefined();
      expect(sumLog?.["reason"]).toBe("ok");
      expect(sumLog?.["sessionId"]).toBe(sessionId);
      expect(sumLog?.["inputTokens"]).toBe(980);
      expect(sumLog?.["outputTokens"]).toBe(42);
      expect(sumLog?.["wrote"]).toBe(true);
      expect(typeof sumLog?.["latencyMs"]).toBe("number");
    });

    it("reserves up to 2 active memories from the immediately preceding confirmed turn without breaking Top-12 cap, belief quota, or branch isolation", async () => {
      expect(RESERVED_RECENT_RECONCILIATION_SLOTS).toBe(2);
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const deps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };

      const u1 = appendUserNode(db, sessionId, rootNodeId, "核对天文台主钟校准档案。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "已核对十四条主钟校准档案。");
      for (let i = 0; i < 14; i += 1) {
        await createMemory(deps, sessionId, {
          sourceNodeId: a1.id,
          category: "fact",
          content: `天文台主钟校准档案记录编号 ${String(i + 1)}：齿轮误差恒定。`,
          salience: 0.95 - i * 0.005,
          epistemicType: "fact",
          holders: ["*"],
        });
      }
      for (let i = 0; i < 3; i += 1) {
        await createMemory(deps, sessionId, {
          sourceNodeId: a1.id,
          category: "relationship",
          content: `未揭晓怀疑编号 ${String(i + 1)}：角色暗中担心来客隐瞒真实来意。`,
          salience: 0.62 + i * 0.02,
          epistemicType: "belief",
          holders: ["char"],
        });
      }

      // Immediately preceding turn: two unrelated active memories + one superseded + one sibling-branch memory
      const uPrev = appendUserNode(db, sessionId, a1.id, "第二天下午在白露咖啡馆聊天。");
      const aPrev = appendAssistantNode(db, sessionId, uPrev.id, "许知微把牛皮纸袋推过来。");
      const aPrevSibling = appendAssistantNode(db, sessionId, uPrev.id, "平行分支：去琴行试音。");
      const prevCucumber = await createMemory(deps, sessionId, {
        sourceNodeId: aPrev.id,
        category: "episodic",
        content: "许知微将装着今早刚摘香草的牛皮纸袋推给Alex。",
        salience: 0.82,
        epistemicType: "fact",
        holders: ["*"],
      });
      const prevSms = await createMemory(deps, sessionId, {
        sourceNodeId: aPrev.id,
        category: "fact",
        content: "许知微今早收到青禾发来的简短短信。",
        salience: 0.76,
        epistemicType: "fact",
        holders: ["*"],
      });
      const prevLowSalience = await createMemory(deps, sessionId, {
        sourceNodeId: aPrev.id,
        category: "episodic",
        content: "咖啡馆里放着轻柔爵士乐。",
        salience: 0.4,
        epistemicType: "fact",
        holders: ["*"],
      });
      const prevSuperseded = await createMemory(deps, sessionId, {
        sourceNodeId: aPrev.id,
        category: "episodic",
        content: "已替代的上一轮旧草稿记录。",
        salience: 0.99,
        epistemicType: "fact",
        holders: ["*"],
      });
      runImmediateTransaction(db, (conn) => {
        conn
          .prepare(
            `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
             VALUES (?, ?, ?, ?, 'supersedes', 0.95, ?, ?)`,
          )
          .run("edge_prev_sup", sessionId, prevCucumber.id, prevSuperseded.id, aPrev.id, Date.now());
      });
      const siblingMem = await createMemory(deps, sessionId, {
        sourceNodeId: aPrevSibling.id,
        category: "episodic",
        content: "平行分支记忆：绝不能泄漏进主分支候选。",
        salience: 0.99,
        epistemicType: "fact",
        holders: ["*"],
      });

      // Current short-reaction turn being extracted (no memories yet on aCur)
      const uCur = appendUserNode(db, sessionId, aPrev.id, "「哇！谢谢阿微！」");
      const aCur = appendAssistantNode(db, sessionId, uCur.id, "她轻轻点头。");
      const ancestryIds = [rootNodeId, u1.id, a1.id, uPrev.id, aPrev.id, uCur.id, aCur.id];

      const candidates = await findReconciliationCandidates(db, deps, {
        sessionId,
        characterId: character.id,
        ancestryNodeIds: ancestryIds,
        queryText: "天文台主钟校准档案",
        limit: DEFAULT_RECONCILIATION_LIMIT,
      });

      expect(candidates).toHaveLength(DEFAULT_RECONCILIATION_LIMIT);
      expect(candidates.filter((m) => m.epistemicType === "belief").length).toBeGreaterThanOrEqual(
        RESERVED_BELIEF_RECONCILIATION_SLOTS,
      );
      const ids = new Set(candidates.map((m) => m.id));
      expect(ids.has(prevCucumber.id)).toBe(true);
      expect(ids.has(prevSms.id)).toBe(true);
      expect(ids.has(prevLowSalience.id)).toBe(false);
      expect(ids.has(prevSuperseded.id)).toBe(false);
      expect(ids.has(siblingMem.id)).toBe(false);

      // Tiny limit (< 6) stays bounded without displacing top-ranked / belief quota
      const tiny = await findReconciliationCandidates(db, deps, {
        sessionId,
        characterId: character.id,
        ancestryNodeIds: ancestryIds,
        queryText: "天文台主钟校准档案",
        limit: 4,
      });
      expect(tiny).toHaveLength(4);
    });

    it("hardens consolidation prompt against same-turn belief/fact mirrors and mixed off-screen rows, promotes spoken beliefs cleanly, and logs info telemetry for authoritative empty memories:[]", async () => {
      const { db, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const dummyKey = "plx-demo-g6b-prompt-4421";
      const prov = await createProvider(
        { db, lookupFn: SAFE_LOOKUP },
        {
          name: "G6b Memory Provider",
          kind: "openai-compatible",
          baseUrl: "https://memory.example.test/v1",
          apiKey: dummyKey,
          defaultModel: "deepseek-chat",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "memory", { providerId: prov.id, modelId: "deepseek-chat" });

      const seedDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      const u1 = appendUserNode(db, sessionId, rootNodeId, "「是m...咳咳，我自己打听到的！」");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "青禾端着柠檬水，心里猜到是知微说的。");
      const t07Fact = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a1.id,
        category: "episodic",
        content: "Alex差点说出知微的名字，随即改口称自己打听到北港住处。",
        salience: 0.88,
        epistemicType: "fact",
        holders: ["*"],
      });
      const t07Belief = await createMemory(seedDeps, sessionId, {
        sourceNodeId: a1.id,
        category: "relationship",
        content: "青禾私下推断是知微把北港的事告诉了Alex，心里并未责怪知微。",
        salience: 0.8,
        epistemicType: "belief",
        holders: ["char"],
      });

      const u2 = appendUserNode(db, sessionId, a1.id, "「知道啦知道啦~」");
      const a2 = appendAssistantNode(db, sessionId, u2.id, "青禾笑着当面点破是知微放心不下才透露的，说并不怪她。");

      let capturedSystem = "";
      const promoRes = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          resolveEmbeddingProvider: () => null,
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (_url, init) => {
            const body = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSystem = body.messages?.find((m) => m.role === "system")?.content ?? "";
            return makeOpenAiSse(
              JSON.stringify({
                memories: [
                  {
                    action: "supersede",
                    targetMemoryId: t07Fact.id,
                    extraTargetMemoryIds: [t07Belief.id],
                    content: "青禾当面点破是知微把北港的事告诉了Alex，并表示并未责怪知微。",
                    category: "relationship",
                    salience: 0.88,
                    epistemicType: "fact",
                    holders: ["*"],
                  },
                ],
              }),
              { promptTokens: 1320, completionTokens: 64 },
            );
          },
        },
        sessionId,
        a2.id,
      );
      expect(promoRes.createdCount).toBe(1);
      expect(promoRes.supersededCount).toBe(2);
      const afterPromo = listSessionMemories(db, sessionId);
      expect(afterPromo.filter((m) => !m.isSuperseded)).toHaveLength(1);
      expect(afterPromo.find((m) => m.id === t07Belief.id)?.isSuperseded).toBe(true);
      expect(afterPromo.find((m) => m.id === t07Fact.id)?.isSuperseded).toBe(true);

      // Verify consolidation prompt contracts
      expect(capturedSystem).toMatch(/NO SAME-TURN MIRROR/i);
      expect(capturedSystem).toMatch(/spoken aloud|confessed/i);
      expect(capturedSystem).toMatch(/ongoing.*episodic|episodic.*new detail/i);
      expect(capturedSystem).toMatch(/NEVER bundle.*(?:solo|off-screen|unseen)/i);
      expect(capturedSystem).toMatch(/0[–-]2|0 to 2/i);
      // Threshold remains calibrated at 0.87 so distinct 0.82-0.83 sequential turns are never dropped
      expect(SEMANTIC_DUP_EPISODIC_COSINE).toBe(0.87);

      // Authoritative empty {"memories":[]} still emits desensitized info token telemetry
      const u3 = appendUserNode(db, sessionId, a2.id, "「嗯嗯，走吧~」");
      const a3 = appendAssistantNode(db, sessionId, u3.id, "青禾点点头，顺着街灯往前走。");
      const stderrChunks: string[] = [];
      const origWrite = process.stderr.write.bind(process.stderr);
      process.stderr.write = ((chunk: string | Uint8Array) => {
        stderrChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
        return true;
      }) as typeof process.stderr.write;

      try {
        const emptyRes = await extractMemoriesForConfirmedNode(
          {
            db,
            forceDisableVec: true,
            resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
            resolveEmbeddingProvider: () => null,
            lookupFn: SAFE_LOOKUP,
            fetchImpl: async () =>
              makeOpenAiSse(JSON.stringify({ memories: [] }), {
                promptTokens: 1180,
                completionTokens: 9,
              }),
          },
          sessionId,
          a3.id,
        );
        expect(emptyRes.skipped).toBe(false);
        expect(emptyRes.createdCount).toBe(0);
      } finally {
        process.stderr.write = origWrite;
      }

      expect(getMessageNode(db, sessionId, a3.id)?.memoryExtractedAt).not.toBeNull();
      const rawLog = stderrChunks.join("");
      expect(rawLog).not.toContain(dummyKey);
      const infoLog = rawLog
        .split(/\r?\n/)
        .filter((line) => line.startsWith("[parallax-server] info: "))
        .map((line) => JSON.parse(line.slice("[parallax-server] info: ".length)) as Record<string, unknown>)
        .find((r) => r["component"] === "memory-extraction" && r["nodeId"] === a3.id);
      expect(infoLog).toBeDefined();
      expect(infoLog?.["reason"]).toBe("ok");
      expect(infoLog?.["inputTokens"]).toBe(1180);
      expect(infoLog?.["outputTokens"]).toBe(9);
      expect(infoLog?.["opsCount"]).toBe(0);
      expect(infoLog?.["createdCount"]).toBe(0);
    });

    it("distillEpisodeSummary enforces actor-perspective epistemic privacy instructions and omits player-only turns in deterministic fallback", async () => {
      const { db, character, sessionId, rootNodeId } = setupMemoryDb();
      openDbs.push(db);
      const rinPersona = createPersona(db, {
        name: "Alex",
        description: "来访旅人。",
        isDefault: false,
      });
      updateSession(db, sessionId, { personaId: rinPersona.id });

      const u1 = appendUserNode(db, sessionId, rootNodeId, "今天北码头风不大。");
      const a1 = appendAssistantNode(db, sessionId, u1.id, "对，先记下排班表。");
      const u2 = appendUserNode(
        db,
        sessionId,
        a1.id,
        "趁对方上楼检修时，我把 BOOT_RECEIPT_RT9914 藏进左脚靴子。",
      );
      const a2 = appendAssistantNode(db, sessionId, u2.id, "下楼时提醒潮汐时间。");
      let parentId = a2.id;
      const dialogNodeIds = [rootNodeId, u1.id, a1.id, u2.id, a2.id];
      for (let i = 3; i <= 6; i += 1) {
        const u = appendUserNode(db, sessionId, parentId, `第${String(i)}轮公开对话。`);
        dialogNodeIds.push(u.id);
        const a = appendAssistantNode(db, sessionId, u.id, `第${String(i)}轮公开回应。`);
        dialogNodeIds.push(a.id);
        parentId = a.id;
      }

      const memoryDeps: MemoryServiceDeps = {
        db,
        forceDisableVec: true,
        resolveMemoryProvider: () => null,
        resolveEmbeddingProvider: () => null,
      };
      await createMemory(memoryDeps, sessionId, {
        content: "Alex 趁角色上楼藏起了汇款单 BOOT_RECEIPT_RT9914。",
        category: "fact",
        sourceNodeId: a2.id,
        holders: ["user"],
      });

      await seedRemoteMemoryProvider(db);
      let capturedSystem = "";
      const remoteRes = await maybeDistillEpisodeSummary(
        {
          ...memoryDeps,
          resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async (_url, init) => {
            const body = JSON.parse(String(init?.body ?? "{}")) as {
              messages?: Array<{ role: string; content: string }>;
            };
            capturedSystem =
              body.messages?.find((m) => m.role === "system")?.content ?? "";
            return makeOpenAiSse(`Alex 与${character.name}核对了排班表与潮汐时间。`);
          },
        },
        sessionId,
        { nearHorizonTurns: 4, chunkSize: 8 },
      );
      expect(remoteRes.distilled).toBe(true);
      expect(capturedSystem).toMatch(/epistemic perspective/i);
      expect(capturedSystem).toMatch(/STRICTLY OMIT/i);
      expect(capturedSystem).toMatch(/do NOT hint/i);
      expect(capturedSystem).toMatch(/cover story/i);
      expect(capturedSystem).toMatch(/do not invent or swap locations/i);

      // Offline deterministic fallback must strip turns flagged as actor-invisible.
      db.prepare("UPDATE message_nodes SET episode_summary = NULL WHERE id = ?").run(
        dialogNodeIds[7]!,
      );
      const offlineRes = await maybeDistillEpisodeSummary(memoryDeps, sessionId, {
        nearHorizonTurns: 4,
        chunkSize: 8,
      });
      expect(offlineRes.distilled).toBe(true);
      expect(offlineRes.summary).not.toContain("BOOT_RECEIPT_RT9914");
      expect(offlineRes.summary).not.toContain("潮汐时间");
      expect(offlineRes.summary).toContain("今天北码头风不大");
    });
  });
});
