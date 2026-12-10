import * as v from "valibot";
import { describe, expect, it } from "vitest";
import {
  ApiErrorEnvelopeSchema,
  ArchivistSkipCodeSchema,
  ChekhovStageSchema,
  CreateLorebookEntryInputSchema,
  CreateMemoryInputSchema,
  DEFAULT_CONTEXT_BUDGET_TOKENS,
  DeleteMessageNodeResponseSchema,
  EmbeddedBookEntrySchema,
  EmptyCompletionReasonSchema,
  EpistemicTypeSchema,
  ExecutionModeSchema,
  HealthResponseSchema,
  LoopForkSessionInputSchema,
  LorebookEntryDepthSchema,
  LorebookEntryDtoSchema,
  MemoryGraphPayloadSchema,
  MemoryHolderSchema,
  MemoryItemDtoSchema,
  MessageNodeMetadataSchema,
  ModelSlotSchema,
  PROVIDER_SLOT_CAPABILITIES,
  ProbeProviderInputSchema,
  ReasoningEffortSchema,
  SelectiveLogicSchema,
  SendTurnInputSchema,
  SessionDetailDtoSchema,
  SessionMemoriesResponseSchema,
  SessionSamplingParamsPatchSchema,
  SessionSamplingParamsSchema,
  SessionSummaryDtoSchema,
  SseFrameSchema,
  UpdateCharacterInputSchema,
  UpdateLorebookEntryInputSchema,
  UpdateLorebookInputSchema,
  UpdateMemoryInputSchema,
  UpdateModelSlotInputSchema,
  UpdatePersonaInputSchema,
  UpdateProviderInputSchema,
  UpdateSessionInputSchema,
  WorldStateSnapshotSchema,
  expandNameMacros,
  getSlotUnsupportedReason,
  isProviderKindSupportedForSlot,
} from "./contracts.ts";

describe("@parallax/shared SSoT contracts", () => {
  it("validates health and structured error envelopes", () => {
    const health = v.parse(HealthResponseSchema, {
      status: "ok",
      version: "0.1.0",
      devMode: true,
      serverNowMs: 1_765_000_000_000,
    });
    expect(health.status).toBe("ok");

    const err = v.parse(ApiErrorEnvelopeSchema, {
      error: {
        code: "NOT_FOUND",
        message: "Resource not found",
        requestId: "req_01",
      },
      serverNowMs: 1_765_000_000_000,
    });
    expect(err.error.code).toBe("NOT_FOUND");
  });

  it("rejects NaN or out-of-range 3D memory coordinates to protect WebGL cameras", () => {
    expect(() =>
      v.parse(MemoryGraphPayloadSchema, {
        sessionId: "sess_1",
        projectionMode: "semantic-pca-3d",
        nodes: [
          {
            id: "mem_1",
            content: "Shared an umbrella at the Neon Harbour station.",
            category: "episodic",
            salience: 0.9,
            sourceNodeId: "node_4",
            isGlobal: false,
            createdAtMs: 1_765_000_000_000,
            position3d: [Number.NaN, 0, 0],
          },
        ],
        edges: [],
        serverNowMs: 1_765_000_000_000,
      }),
    ).toThrow();

    const validGraph = v.parse(MemoryGraphPayloadSchema, {
      sessionId: "sess_1",
      projectionMode: "topology-3d",
      nodes: [
        {
          id: "mem_1",
          content: "Shared an umbrella at the Neon Harbour station.",
          category: "episodic",
          salience: 0.9,
          sourceNodeId: "node_4",
          isGlobal: false,
          createdAtMs: 1_765_000_000_000,
          position3d: [0.25, -0.5, 0.75],
        },
      ],
      edges: [],
      serverNowMs: 1_765_000_000_000,
    });
    expect(validGraph.nodes).toHaveLength(1);
  });

  it("validates dual-channel thinking_delta and delta SSE frames", () => {
    const thinking = v.parse(SseFrameSchema, {
      type: "thinking_delta",
      delta: "Evaluating character motivation...",
    });
    expect(thinking.type).toBe("thinking_delta");
  });

  it("allows detached global memories with nullable sessionId (R3-B1) and rejects unknown or empty PATCH payloads (R3-W5)", () => {
    const detachedGlobal = v.parse(MemoryItemDtoSchema, {
      id: "mem_global_1",
      sessionId: null,
      characterId: "char_1",
      sourceNodeId: null,
      isGlobal: true,
      category: "fact",
      content: "脱离原会话后仍存活的角色全局记忆",
      salience: 0.9,
      embeddingModel: null,
      embeddingDim: null,
      version: 1,
      createdAtMs: 1_765_000_000_000,
      updatedAtMs: 1_765_000_000_000,
    });
    expect(detachedGlobal.sessionId).toBeNull();

    // Unknown keys rejected on all Update*InputSchema and SessionSamplingParamsSchema
    expect(v.safeParse(UpdateSessionInputSchema, { titl: "typo" }).success).toBe(false);
    expect(v.safeParse(UpdateSessionInputSchema, {}).success).toBe(false);
    expect(v.safeParse(UpdateSessionInputSchema, { expectedVersion: 1 }).success).toBe(false);
    expect(
      v.safeParse(SessionSamplingParamsSchema, { temprature: 0.9 }).success,
    ).toBe(false);
    expect(
      v.safeParse(UpdateProviderInputSchema, { expectedVersion: 1 }).success,
    ).toBe(false);
    expect(
      v.safeParse(UpdateProviderInputSchema, { name: "ok", bogus: true }).success,
    ).toBe(false);
    expect(
      v.safeParse(UpdateModelSlotInputSchema, {
        providerId: null,
        modelId: "",
        extra: 1,
      }).success,
    ).toBe(false);
    expect(v.safeParse(UpdateCharacterInputSchema, {}).success).toBe(false);
    expect(
      v.safeParse(UpdateCharacterInputSchema, { name: "ok", extra: 1 }).success,
    ).toBe(false);
    expect(
      v.safeParse(UpdatePersonaInputSchema, { expectedVersion: 2 }).success,
    ).toBe(false);
    expect(v.safeParse(UpdateLorebookInputSchema, {}).success).toBe(false);
    expect(v.safeParse(UpdateLorebookEntryInputSchema, {}).success).toBe(false);
    expect(
      v.safeParse(UpdateMemoryInputSchema, { expectedVersion: 1 }).success,
    ).toBe(false);
    expect(
      v.safeParse(UpdateMemoryInputSchema, { content: "valid", extra: 1 }).success,
    ).toBe(false);

    // Valid PATCH payloads continue to pass
    expect(
      v.safeParse(UpdateSessionInputSchema, { title: "新标题", expectedVersion: 1 })
        .success,
    ).toBe(true);
    expect(
      v.safeParse(UpdateMemoryInputSchema, { isGlobal: true }).success,
    ).toBe(true);
  });

  it("validates Slice 4A reasoningEffort, explicit null sampling clears, diagnostic done frames, probeKind, and slot capabilities", () => {
    for (const effort of [
      "auto",
      "off",
      "minimal",
      "low",
      "medium",
      "high",
      "xhigh",
    ]) {
      expect(v.safeParse(ReasoningEffortSchema, effort).success).toBe(true);
    }
    expect(v.safeParse(ReasoningEffortSchema, "turbo").success).toBe(false);

    // Patch schema allows explicit null on numeric & reasoningEffort fields to clear saved overrides
    const cleared = v.parse(UpdateSessionInputSchema, {
      samplingParams: {
        temperature: null,
        topP: null,
        maxTokens: null,
        presencePenalty: null,
        frequencyPenalty: null,
        contextBudgetTokens: null,
        reasoningEffort: null,
      },
    });
    expect(cleared.samplingParams?.maxTokens).toBeNull();
    expect(cleared.samplingParams?.reasoningEffort).toBeNull();
    expect(
      v.safeParse(SessionSamplingParamsPatchSchema, { unknownKey: null })
        .success,
    ).toBe(false);
    // Persisted DTO schema stays non-null (cleared keys are deleted)
    expect(
      v.safeParse(SessionSamplingParamsSchema, { maxTokens: null }).success,
    ).toBe(false);
    expect(
      v.parse(SessionSamplingParamsSchema, { reasoningEffort: "medium" })
        .reasoningEffort,
    ).toBe("medium");

    // SSE done frame accepts optional finishReason & emptyReason
    expect(
      v.parse(EmptyCompletionReasonSchema, "reasoning_exhausted"),
    ).toBe("reasoning_exhausted");
    const doneDiag = v.parse(SseFrameSchema, {
      type: "done",
      assistantNodeId: "msg_1",
      promptTokens: 200,
      completionTokens: 1024,
      finishReason: "length",
      emptyReason: "reasoning_exhausted",
      serverNowMs: 1_765_000_000_000,
    });
    expect(doneDiag.type).toBe("done");
    if (doneDiag.type === "done") {
      expect(doneDiag.finishReason).toBe("length");
      expect(doneDiag.emptyReason).toBe("reasoning_exhausted");
    }

    // Probe input supports modelId & probeKind
    const probe = v.parse(ProbeProviderInputSchema, {
      kind: "openai-compatible",
      baseUrl: "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1",
      modelId: "@cf/baai/bge-m3",
      probeKind: "embedding",
    });
    expect(probe.probeKind).toBe("embedding");
    expect(probe.modelId).toBe("@cf/baai/bge-m3");
    expect(
      v.safeParse(ProbeProviderInputSchema, { probeKind: "unknown" }).success,
    ).toBe(false);

    // Slot capability metadata
    expect(isProviderKindSupportedForSlot("anthropic", "chat")).toBe(true);
    expect(isProviderKindSupportedForSlot("anthropic", "memory")).toBe(true);
    expect(isProviderKindSupportedForSlot("anthropic", "embedding")).toBe(false);
    expect(getSlotUnsupportedReason("anthropic", "embedding")).toBeTruthy();
    expect(isProviderKindSupportedForSlot("google", "embedding")).toBe(true);
    expect(getSlotUnsupportedReason("google", "embedding")).toBeNull();
  });

  it("validates default context budget (65_536) and SillyTavern lorebook compat schemas with pre-0007 defaults", () => {
    expect(DEFAULT_CONTEXT_BUDGET_TOKENS).toBe(65_536);
    expect(v.safeParse(ArchivistSkipCodeSchema, "short_reaction_turn").success).toBe(true);
    expect(v.safeParse(ArchivistSkipCodeSchema, "continuation_micro_action").success).toBe(true);

    for (const logic of [0, 1, 2, 3]) {
      expect(v.safeParse(SelectiveLogicSchema, logic).success).toBe(true);
    }
    expect(v.safeParse(SelectiveLogicSchema, -1).success).toBe(false);
    expect(v.safeParse(SelectiveLogicSchema, 4).success).toBe(false);
    expect(v.safeParse(SelectiveLogicSchema, 1.5).success).toBe(false);

    expect(v.safeParse(LorebookEntryDepthSchema, 0).success).toBe(true);
    expect(v.safeParse(LorebookEntryDepthSchema, 999).success).toBe(true);
    expect(v.safeParse(LorebookEntryDepthSchema, -1).success).toBe(false);
    expect(v.safeParse(LorebookEntryDepthSchema, 1000).success).toBe(false);

    // Pre-0007 embedded_book_json rows without new fields parse cleanly with defaults
    const legacyEmbedded = v.parse(EmbeddedBookEntrySchema, {
      uid: "legacy-1",
      name: "旧词条",
      keys: ["钟楼"],
      secondaryKeys: [],
      content: "存量数据",
      enabled: true,
      constant: false,
      selective: false,
      useRegex: false,
      caseSensitive: false,
      insertionOrder: 100,
      position: "before_char",
      sticky: 0,
    });
    expect(legacyEmbedded.selectiveLogic).toBe(0);
    expect(legacyEmbedded.matchWholeWords).toBe(false);
    expect(legacyEmbedded.preventRecursion).toBe(false);
    expect(legacyEmbedded.excludeRecursion).toBe(false);
    expect(legacyEmbedded.depth).toBeNull();

    const createdInput = v.parse(CreateLorebookEntryInputSchema, {
      content: "广式虾饺皮薄馅鲜。",
    });
    expect(createdInput.selectiveLogic).toBe(0);
    expect(createdInput.matchWholeWords).toBe(false);
    expect(createdInput.preventRecursion).toBe(false);
    expect(createdInput.excludeRecursion).toBe(false);
    expect(createdInput.depth).toBeNull();

    const patchedInput = v.parse(UpdateLorebookEntryInputSchema, {
      selectiveLogic: 2,
      preventRecursion: true,
      excludeRecursion: true,
      matchWholeWords: true,
      depth: 4,
    });
    expect(patchedInput.selectiveLogic).toBe(2);
    expect(patchedInput.depth).toBe(4);
    expect(
      v.parse(UpdateLorebookEntryInputSchema, { depth: null }).depth,
    ).toBeNull();

    const dto = v.parse(LorebookEntryDtoSchema, {
      id: "lbe_1",
      lorebookId: "lbk_1",
      uid: "1",
      name: "茶楼",
      keys: ["虾饺"],
      secondaryKeys: ["早茶"],
      content: "早茶点心。",
      enabled: true,
      constant: false,
      selective: true,
      selectiveLogic: 3,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: true,
      preventRecursion: true,
      excludeRecursion: false,
      insertionOrder: 200,
      position: "at_depth",
      depth: 2,
      sticky: 2,
      createdAtMs: 1,
      updatedAtMs: 1,
    });
    expect(dto.selectiveLogic).toBe(3);
    expect(dto.depth).toBe(2);
  });

  it("validates Slice 4C delete response, pendingExtractionCount memories response, rollback frames, and safe name macro expansion", () => {
    const memoriesRes = v.parse(SessionMemoriesResponseSchema, {
      memories: [],
      pendingExtractionCount: 2,
      serverNowMs: 1_765_000_000_000,
    });
    expect(memoriesRes.pendingExtractionCount).toBe(2);
    expect(
      v.safeParse(SessionMemoriesResponseSchema, {
        memories: [],
        pendingExtractionCount: -1,
        serverNowMs: 1_765_000_000_000,
      }).success,
    ).toBe(false);

    const deleteRes = v.parse(DeleteMessageNodeResponseSchema, {
      session: {
        id: "sess_1",
        characterId: "char_1",
        personaId: null,
        title: "雾港",
        activeLeafId: null,
        samplingParams: {},
        loopCount: 0,
        messageCount: 0,
        version: 1,
        createdAtMs: 1,
        updatedAtMs: 2,
      },
      ancestry: [],
      deletedNodeIds: ["msg_1", "msg_2"],
      serverNowMs: 1_765_000_000_000,
    });
    expect(deleteRes.deletedNodeIds).toEqual(["msg_1", "msg_2"]);

    expect(
      v.parse(SendTurnInputSchema, {
        content: "你好",
        rollbackOnPreChunkFailure: false,
      }).rollbackOnPreChunkFailure,
    ).toBe(false);

    const doneRolledBack = v.parse(SseFrameSchema, {
      type: "done",
      assistantNodeId: "",
      promptTokens: null,
      completionTokens: null,
      finishReason: "aborted",
      userNodeRolledBack: true,
      serverNowMs: 1_765_000_000_000,
    });
    expect(doneRolledBack.type === "done" && doneRolledBack.userNodeRolledBack).toBe(
      true,
    );

    const errRolledBack = v.parse(SseFrameSchema, {
      type: "error",
      code: "UPSTREAM_STREAM_ERROR",
      message: "failed",
      requestId: "req_1",
      userNodeRolledBack: true,
    });
    expect(errRolledBack.type === "error" && errRolledBack.userNodeRolledBack).toBe(
      true,
    );

    expect(
      expandNameMacros(
        "你好，{{user}}！我是{{CHAR}}，{{User}} 与 {{random:a,b}}。",
        "林雾",
        "Mr. $&",
      ),
    ).toBe("你好，Mr. $&！我是林雾，Mr. $& 与 {{random:a,b}}。");

    // SillyTavern angle-bracket <user>/<char> macros without touching <user_id>, </user>, or attributes
    expect(
      expandNameMacros(
        "<user>与<User>遇见<char>（<CHAR>），保留<user_id></user><user class=\"a\"><user/><character>。",
        "林雾",
        "Mr. $&",
      ),
    ).toBe(
      "Mr. $&与Mr. $&遇见林雾（林雾），保留<user_id></user><user class=\"a\"><user/><character>。",
    );
    expect(expandNameMacros("<user>", "林雾", "<char>")).toBe("<char>");
  });

  it("validates Step 1 singularity contracts: director slot, executionMode, epistemic memory fields, WorldStateSnapshot, LoopFork, metadata, and scene_brief SSE frame", () => {
    expect(v.safeParse(ModelSlotSchema, "director").success).toBe(true);
    expect(v.safeParse(ModelSlotSchema, "oracle").success).toBe(false);
    for (const kind of [
      "openai-compatible",
      "anthropic",
      "google",
      "faux",
    ] as const) {
      expect(PROVIDER_SLOT_CAPABILITIES[kind]).toContain("director");
      expect(isProviderKindSupportedForSlot(kind, "director")).toBe(true);
      expect(getSlotUnsupportedReason(kind, "director")).toBeNull();
    }

    expect(v.parse(ExecutionModeSchema, "classic")).toBe("classic");
    expect(v.parse(ExecutionModeSchema, "singularity")).toBe("singularity");
    expect(v.safeParse(ExecutionModeSchema, "autonomous").success).toBe(false);
    expect(
      v.parse(SessionSamplingParamsSchema, { executionMode: "singularity" })
        .executionMode,
    ).toBe("singularity");
    expect(
      v.safeParse(SessionSamplingParamsSchema, { executionMode: null }).success,
    ).toBe(false);
    expect(
      v.parse(SessionSamplingParamsPatchSchema, { executionMode: null })
        .executionMode,
    ).toBeNull();
    expect(
      v.parse(SessionSamplingParamsPatchSchema, {
        executionMode: "singularity",
      }).executionMode,
    ).toBe("singularity");

    // Session-level toggle to skip automatic background memory extraction
    expect(
      v.parse(SessionSamplingParamsSchema, { memoryExtractionEnabled: false })
        .memoryExtractionEnabled,
    ).toBe(false);
    expect(
      v.parse(SessionSamplingParamsPatchSchema, {
        memoryExtractionEnabled: false,
      }).memoryExtractionEnabled,
    ).toBe(false);
    expect(
      v.safeParse(SessionSamplingParamsSchema, {
        memoryExtractionEnabled: null,
      }).success,
    ).toBe(false);
    // Legacy read-only compatibility fields kept on read schema so older DB rows parse cleanly
    expect(
      v.parse(SessionSamplingParamsSchema, { semanticLoreEnabled: true })
        .semanticLoreEnabled,
    ).toBe(true);
    expect(
      v.parse(SessionSamplingParamsSchema, { disableSemanticLore: false })
        .disableSemanticLore,
    ).toBe(false);

    for (const t of ["fact", "belief", "lie"]) {
      expect(v.safeParse(EpistemicTypeSchema, t).success).toBe(true);
    }
    expect(v.safeParse(EpistemicTypeSchema, "rumor").success).toBe(false);

    for (const h of ["*", "user", "char"]) {
      expect(v.safeParse(MemoryHolderSchema, h).success).toBe(true);
    }
    expect(v.safeParse(MemoryHolderSchema, "narrator").success).toBe(false);

    for (const stage of ["planted", "simmering", "primed", "fired"]) {
      expect(v.safeParse(ChekhovStageSchema, stage).success).toBe(true);
    }
    expect(v.safeParse(ChekhovStageSchema, "resolved").success).toBe(false);

    // Memory defaults & explicit values
    const memDefault = v.parse(MemoryItemDtoSchema, {
      id: "mem_1",
      sessionId: "sess_1",
      characterId: "char_1",
      sourceNodeId: null,
      isGlobal: false,
      category: "fact",
      content: "银钥匙在暗格里。",
      salience: 0.8,
      embeddingModel: null,
      embeddingDim: null,
      version: 1,
      createdAtMs: 1,
      updatedAtMs: 1,
    });
    expect(memDefault.epistemicType).toBe("fact");
    expect(memDefault.holders).toEqual(["*"]);
    expect(memDefault.isLoopCarryover).toBe(false);
    expect(memDefault.isSuperseded).toBeUndefined();

    const memEpistemic = v.parse(MemoryItemDtoSchema, {
      id: "mem_2",
      sessionId: "sess_1",
      characterId: "char_1",
      sourceNodeId: "msg_2",
      isGlobal: false,
      category: "relationship",
      content: "玩家在密室偷换了怀表。",
      salience: 0.95,
      epistemicType: "lie",
      holders: ["user", "user"],
      isLoopCarryover: true,
      isSuperseded: true,
      embeddingModel: null,
      embeddingDim: null,
      version: 2,
      createdAtMs: 1,
      updatedAtMs: 2,
    });
    expect(memEpistemic.epistemicType).toBe("lie");
    expect(memEpistemic.holders).toEqual(["user"]);
    expect(memEpistemic.isLoopCarryover).toBe(true);
    expect(memEpistemic.isSuperseded).toBe(true);

    const createMemDefault = v.parse(CreateMemoryInputSchema, {
      content: "雾港钟楼午夜停摆。",
    });
    expect(createMemDefault.epistemicType).toBe("fact");
    expect(createMemDefault.holders).toEqual(["*"]);
    expect(createMemDefault.isLoopCarryover).toBe(false);
    expect(
      v.safeParse(CreateMemoryInputSchema, { content: "x", holders: [] })
        .success,
    ).toBe(false);

    // UpdateMemoryInputSchema must accept epistemic fields without allowing empty expectedVersion-only patches
    expect(
      v.safeParse(UpdateMemoryInputSchema, { expectedVersion: 1 }).success,
    ).toBe(false);
    const patchMem = v.parse(UpdateMemoryInputSchema, {
      epistemicType: "belief",
      holders: ["char"],
      isLoopCarryover: false,
    });
    expect(patchMem.epistemicType).toBe("belief");
    expect(patchMem.holders).toEqual(["char"]);
    expect(patchMem.isLoopCarryover).toBe(false);

    // WorldStateSnapshotSchema constraints
    const validSnapshot = v.parse(WorldStateSnapshotSchema, {
      worldTick: "海雾在灯塔下方悄然抬升。",
      tension: 0.42,
      chekhovGuns: [
        {
          id: "gun_1",
          title: "断裂的铜制怀表",
          stage: "planted",
        },
      ],
      prewarmedBrief: "她尚未察觉怀表已被调包。",
      updatedAtMs: 1_765_000_000_000,
    });
    expect(validSnapshot.tension).toBe(0.42);
    expect(validSnapshot.chekhovGuns).toHaveLength(1);

    expect(
      v.parse(WorldStateSnapshotSchema, {
        ...validSnapshot,
        prewarmedBrief: null,
      }).prewarmedBrief,
    ).toBeNull();
    expect(
      v.safeParse(WorldStateSnapshotSchema, { ...validSnapshot, tension: 1.01 })
        .success,
    ).toBe(false);
    expect(
      v.safeParse(WorldStateSnapshotSchema, { ...validSnapshot, tension: -0.1 })
        .success,
    ).toBe(false);
    expect(
      v.safeParse(WorldStateSnapshotSchema, {
        ...validSnapshot,
        chekhovGuns: Array.from({ length: 9 }, (_, i) => ({
          id: `gun_${String(i)}`,
          title: `伏笔 ${String(i)}`,
          stage: "simmering",
        })),
      }).success,
    ).toBe(false);

    // SessionSummaryDtoSchema & SessionDetailDtoSchema new fields
    const summary = v.parse(SessionSummaryDtoSchema, {
      id: "sess_1",
      characterId: "char_1",
      personaId: null,
      title: "雾港二周目",
      activeLeafId: "msg_1",
      samplingParams: { executionMode: "singularity" },
      loopCount: 2,
      messageCount: 3,
      version: 1,
      createdAtMs: 1,
      updatedAtMs: 2,
    });
    expect(summary.loopCount).toBe(2);
    expect(
      v.safeParse(SessionSummaryDtoSchema, { ...summary, loopCount: -1 })
        .success,
    ).toBe(false);

    const detail = v.parse(SessionDetailDtoSchema, {
      session: summary,
      ancestry: [],
      activeWorldSnapshot: validSnapshot,
      sleepPending: false,
      serverNowMs: 1_765_000_000_000,
    });
    expect(detail.activeWorldSnapshot?.worldTick).toBe(validSnapshot.worldTick);
    expect(detail.sleepPending).toBe(false);

    const detailNull = v.parse(SessionDetailDtoSchema, {
      session: summary,
      ancestry: [],
      activeWorldSnapshot: null,
      sleepPending: true,
      serverNowMs: 1_765_000_000_000,
    });
    expect(detailNull.activeWorldSnapshot).toBeNull();
    expect(detailNull.sleepPending).toBe(true);

    // LoopForkSessionInputSchema
    const loopFork = v.parse(LoopForkSessionInputSchema, {
      fromNodeId: "msg_root",
      title: "  第二周目  ",
    });
    expect(loopFork).toEqual({ fromNodeId: "msg_root", title: "第二周目" });
    expect(
      v.safeParse(LoopForkSessionInputSchema, { fromNodeId: "" }).success,
    ).toBe(false);
    expect(
      v.safeParse(LoopForkSessionInputSchema, {
        fromNodeId: "msg_root",
        title: "x".repeat(161),
      }).success,
    ).toBe(false);

    // MessageNodeMetadataSchema & scene_brief SSE frame
    const meta = v.parse(MessageNodeMetadataSchema, {
      executionMode: "singularity",
      sceneBrief: "暗流涌动。",
      usedPrewarmedBrief: true,
    });
    expect(meta.executionMode).toBe("singularity");
    expect(meta.sceneBrief).toBe("暗流涌动。");
    expect(meta.usedPrewarmedBrief).toBe(true);

    const briefFrame = v.parse(SseFrameSchema, {
      type: "scene_brief",
      brief: "钟声将近，她神色微沉。",
      prewarmed: true,
    });
    expect(briefFrame).toEqual({
      type: "scene_brief",
      brief: "钟声将近，她神色微沉。",
      prewarmed: true,
    });
    expect(
      v.safeParse(SseFrameSchema, { type: "scene_brief", brief: "缺少标志" })
        .success,
    ).toBe(false);
  });
});
