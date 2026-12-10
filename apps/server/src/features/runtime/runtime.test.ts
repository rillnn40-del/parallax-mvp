import { randomUUID } from "node:crypto";
import { createServer, request as httpRequest } from "node:http";
import type { AddressInfo } from "node:net";
import type { AgentTool, StreamFn } from "@earendil-works/pi-agent-core";
import {
  type AssistantMessage,
  type TranscriptContext,
  createAssistantMessageEventStream,
} from "@earendil-works/pi-ai";
import {
  ApiErrorEnvelopeSchema,
  type CharacterDto,
  CreateCharacterInputSchema,
  type MessageNodeDto,
  type MessageNodeMetadata,
  type ReasoningEffort,
  type SessionDetailDto,
  SessionSamplingParamsPatchSchema,
  SessionSamplingParamsSchema,
  type SessionSummaryDto,
  type SseFrame,
  SseFrameSchema,
  type UserPersonaDto,
  mapThinkingBudgetToReasoningEffort,
  summarizeThinkingOverhead,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { describe, expect, it, vi } from "vitest";
import { AppError } from "../../lib/errors.ts";
import {
  assertSafeOutboundUrl,
  closeOutboundProxyAgents,
} from "../../lib/outbound.ts";
import { createServerRuntime } from "../../app.ts";
import { createCharacter } from "../characters/service.ts";
import {
  FAUX_CHAT_MODEL,
  FAUX_PROVIDER_ID,
  type ProviderSecretRecord,
  bindSlot,
  createProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
  getSessionDetail,
} from "../sessions/service.ts";
import {
  DEFAULT_MAX_TOKENS,
  buildPiThinkingBudgets,
  buildProviderOnPayload,
  completeSingleTurnText,
  isGoogleThinkingLevelModel,
  isThinkingBudgetRejectionError,
  resolvePiReasoningOption,
} from "./pi-client.ts";
import { createRuntimeRoutes } from "./routes.ts";
import { ThinkStreamSplitter, stripThinkTags } from "./think-splitter.ts";
import {
  type RuntimeSessionStore,
  TurnRunner,
  type TurnRunnerDeps,
  buildAgentInput,
  buildPiModel,
} from "./turn-runner.ts";

interface InMemoryFixture {
  readonly store: RuntimeSessionStore;
  readonly nodes: Map<string, MessageNodeDto>;
  readonly session: SessionSummaryDto;
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto;
  getAllNodes: () => MessageNodeDto[];
}

function createInMemoryStoreFixture(
  overrides: {
    readonly samplingParams?: SessionSummaryDto["samplingParams"];
    readonly initialGreeting?: string;
  } = {},
): InMemoryFixture {
  const now = Date.now();
  let seq = 1;
  const nextId = (prefix: string) => `${prefix}_${String(seq++).padStart(3, "0")}`;

  const character: CharacterDto = {
    id: "char_001",
    name: "林雾",
    description: "旧城天文台的守夜人，冷静敏锐。",
    personality: "克制、细腻、偶尔带一点冷幽默。",
    scenario: "雨夜的天文台穹顶之下，一盏煤油灯微微摇晃。",
    firstMes:
      overrides.initialGreeting ??
      "*她合上星图册，抬眼看向门口。* \"这么晚还来，是带着新线索吗？\"",
    alternateGreetings: [],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "保持自然沉浸的第二人称/第三人称描写。",
    tags: ["mystery"],
    creator: "test",
    characterVersion: "1.0",
    specVersion: "v2",
    hasAvatar: false,
    avatarUrl: null,
    embeddedBookEntryCount: 0,
    embeddedBook: null,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
  };

  const persona: UserPersonaDto = {
    id: "persona_001",
    name: "旅人",
    description: "随身携带怀表与旧笔记本的调查者。",
    isDefault: true,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
  };

  const nodes = new Map<string, MessageNodeDto>();
  const greetingId = nextId("msg");
  nodes.set(greetingId, {
    id: greetingId,
    sessionId: "sess_001",
    parentId: null,
    role: "assistant",
    content: character.firstMes,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [greetingId],
    greetingIndex: 0,
    starred: false,
    metadata: {},
    episodeSummary: null,
    memoryExtractedAt: null,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
  });

  const session: SessionSummaryDto = {
    id: "sess_001",
    characterId: character.id,
    personaId: persona.id,
    title: "雨夜天文台",
    activeLeafId: greetingId,
    samplingParams: overrides.samplingParams ?? {
      temperature: 0.75,
      topP: 0.9,
      maxTokens: 1024,
      presencePenalty: 0.2,
      frequencyPenalty: 0.1,
    },
    loopCount: 0,
    messageCount: 1,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
  };

  const recomputeSiblings = (parentId: string | null) => {
    const siblings = Array.from(nodes.values())
      .filter((n) => n.parentId === parentId)
      .sort((a, b) => a.createdAtMs - b.createdAtMs || a.id.localeCompare(b.id));
    const siblingIds = siblings.map((s) => s.id);
    siblings.forEach((node, idx) => {
      nodes.set(node.id, {
        ...node,
        siblingIndex: idx,
        siblingCount: siblings.length,
        siblingIds,
      });
    });
  };

  const resolveAncestry = (leafId: string | null): MessageNodeDto[] => {
    const chain: MessageNodeDto[] = [];
    let cursor = leafId;
    while (cursor) {
      const node = nodes.get(cursor);
      if (!node) break;
      chain.push(node);
      cursor = node.parentId;
    }
    return chain.reverse();
  };

  const store: RuntimeSessionStore = {
    getSessionDetail(sessionId: string): SessionDetailDto {
      if (sessionId !== session.id) {
        throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
      }
      return {
        session: { ...session, messageCount: nodes.size },
        ancestry: resolveAncestry(session.activeLeafId),
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: Date.now(),
      };
    },
    getCharacterById(characterId: string): CharacterDto | null {
      return characterId === character.id ? character : null;
    },
    getPersonaById(personaId: string | null): UserPersonaDto | null {
      return personaId === persona.id ? persona : null;
    },
    appendUserNode(
      sessionId: string,
      parentId: string | null,
      content: string,
    ): MessageNodeDto {
      if (sessionId !== session.id) {
        throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
      }
      const id = nextId("msg");
      const ts = Date.now();
      const created: MessageNodeDto = {
        id,
        sessionId,
        parentId,
        role: "user",
        content,
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: [id],
        greetingIndex: null,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: ts,
        updatedAtMs: ts,
      };
      nodes.set(id, created);
      recomputeSiblings(parentId);
      session.activeLeafId = id;
      session.messageCount = nodes.size;
      return nodes.get(id)!;
    },
    appendAssistantNode(
      sessionId: string,
      parentId: string | null,
      content: string,
      metadata: MessageNodeMetadata = {},
      greetingIndex: number | null = null,
    ): MessageNodeDto {
      if (sessionId !== session.id) {
        throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
      }
      const id = nextId("msg");
      const ts = Date.now();
      const created: MessageNodeDto = {
        id,
        sessionId,
        parentId,
        role: "assistant",
        content,
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: [id],
        greetingIndex,
        starred: false,
        metadata,
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: ts,
        updatedAtMs: ts,
      };
      nodes.set(id, created);
      recomputeSiblings(parentId);
      session.activeLeafId = id;
      session.messageCount = nodes.size;
      return nodes.get(id)!;
    },
    appendToAssistantNode(
      sessionId: string,
      nodeId: string,
      deltaText: string,
      metadataPatch: Partial<MessageNodeMetadata> = {},
    ): MessageNodeDto {
      if (sessionId !== session.id) {
        throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
      }
      const existing = nodes.get(nodeId);
      if (!existing) {
        throw new AppError(404, "MESSAGE_NODE_NOT_FOUND", "Node not found.");
      }
      const updated: MessageNodeDto = {
        ...existing,
        content: existing.content + deltaText,
        metadata: { ...existing.metadata, ...metadataPatch },
        version: existing.version + 1,
        updatedAtMs: Date.now(),
      };
      nodes.set(nodeId, updated);
      return updated;
    },
  };

  return {
    store,
    nodes,
    session,
    character,
    persona,
    getAllNodes: () => Array.from(nodes.values()),
  };
}

const FAUX_PROVIDER_RECORD: ProviderSecretRecord = {
  id: FAUX_PROVIDER_ID,
  name: "本地开发模拟引擎",
  kind: "faux",
  baseUrl: "faux://local",
  apiKey: "",
  defaultModel: FAUX_CHAT_MODEL,
  useOutboundProxy: false,
  isBuiltin: true,
};

function createTestRuntimeApp(
  runner: TurnRunner,
  heartbeatIntervalMs = 15_000,
) {
  const app = new Hono();
  app.onError((err, c) => {
    const requestId = randomUUID();
    if (err instanceof AppError) {
      return c.json(
        v.parse(ApiErrorEnvelopeSchema, {
          error: { code: err.code, message: err.message, requestId },
          serverNowMs: Date.now(),
        }),
        err.status,
      );
    }
    return c.json(
      v.parse(ApiErrorEnvelopeSchema, {
        error: {
          code: "INTERNAL_ERROR",
          message: err.message || "Unexpected error",
          requestId,
        },
        serverNowMs: Date.now(),
      }),
      500,
    );
  });
  return app.route(
    "/api/sessions",
    createRuntimeRoutes(runner, { heartbeatIntervalMs }),
  );
}

function parseSseTranscript(raw: string): {
  readonly frames: SseFrame[];
  readonly pingCount: number;
} {
  const blocks = raw.split(/\r?\n\r?\n/);
  const frames: SseFrame[] = [];
  let pingCount = 0;

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;
    if (trimmed === ": ping") {
      pingCount += 1;
      continue;
    }
    const eventNames: string[] = [];
    const dataLines: string[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventNames.push(line.slice("event:".length).trim());
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trim());
      }
    }
    if (dataLines.length > 0) {
      const parsedJson: unknown = JSON.parse(dataLines.join("\n"));
      const parsedFrame = v.parse(SseFrameSchema, parsedJson);
      expect(eventNames[0]).toBe(parsedFrame.type);
      frames.push(parsedFrame);
    }
  }

  return { frames, pingCount };
}

function createZeroUsage() {
  return {
    input: 24,
    output: 18,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 42,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

describe("Slice 3 — Runtime: ThinkStreamSplitter, pi-agent-core TurnRunner & SSE routes", () => {
  it("splits <think> and </think> across 1-character chunks, multiple blocks, false alarms, and unclosed tags without leaking prefixes", () => {
    const splitter = new ThinkStreamSplitter();
    const input =
      "开场<ThInK>第一段思考</tHiNk>正文A<thick>保留标签<think>第二段思考</think>正文B";

    const thinkingParts: string[] = [];
    const textParts: string[] = [];

    for (const ch of input) {
      const emitted = splitter.push(ch);
      for (const item of emitted) {
        if (item.kind === "thinking") {
          thinkingParts.push(item.delta);
        } else {
          // Never leak partial <thi or </th tags into visible text
          expect(item.delta.toLowerCase()).not.toContain("<think");
          expect(item.delta.toLowerCase()).not.toContain("</think");
          textParts.push(item.delta);
        }
      }
    }
    for (const item of splitter.flush()) {
      if (item.kind === "thinking") {
        thinkingParts.push(item.delta);
      } else {
        textParts.push(item.delta);
      }
    }

    expect(thinkingParts.join("")).toBe("第一段思考第二段思考");
    expect(textParts.join("")).toBe("开场正文A<thick>保留标签正文B");

    // Unclosed <think> flushes safely as thinking, and partial trailing <thi outside think flushes as text
    const unclosedSplitter = new ThinkStreamSplitter();
    const unclosedOut = [
      ...unclosedSplitter.push("可见<think>未闭合思"),
      ...unclosedSplitter.push("考</th"),
      ...unclosedSplitter.flush(),
    ];
    expect(
      unclosedOut
        .filter((c) => c.kind === "text")
        .map((c) => c.delta)
        .join(""),
    ).toBe("可见");
    expect(
      unclosedOut
        .filter((c) => c.kind === "thinking")
        .map((c) => c.delta)
        .join(""),
    ).toBe("未闭合思考</th");

    const trailingTagPrefix = new ThinkStreamSplitter();
    const prefixOut = [
      ...trailingTagPrefix.push("普通文本<thi"),
      ...trailingTagPrefix.flush(),
    ];
    expect(prefixOut.map((c) => c.delta).join("")).toBe("普通文本<thi");

    // stripThinkTags removes closed and unclosed <think> blocks and trims excess leading whitespace
    expect(
      stripThinkTags(
        "<think>内心独白\n换行</think>\n\n可见回复一<THINK>二段</THINK>可见回复二",
      ),
    ).toBe("可见回复一可见回复二");
    expect(stripThinkTags("前半段\n<think>未闭合的推理内容")).toBe("前半段");
    expect(stripThinkTags("<think>纯思考无正文")).toBe("");
  });

  it("preserves intra-turn thinking blocks during real pi-agent-core tool-call loops and strips 100% of thinking inter-turn", async () => {
    const fixture = createInMemoryStoreFixture({
      initialGreeting:
        "<think>隐藏开场思考</think>\n*她合上星图册，抬眼看向门口。* \"这么晚还来，是带着新线索吗？\"",
    });
    const capturedTranscripts: TranscriptContext[] = [];
    const capturedSampling: Array<{
      temperature?: number;
      maxTokens?: number;
      samplingParams?: Record<string, unknown>;
    }> = [];

    let callIndex = 0;
    const mockStreamFn: StreamFn = (model, context, options) => {
      capturedTranscripts.push(structuredClone(context));
      capturedSampling.push({
        temperature: options?.temperature,
        maxTokens: options?.maxTokens,
        samplingParams: options?.samplingParams,
      });

      const stream = createAssistantMessageEventStream();
      const currentCall = ++callIndex;

      queueMicrotask(() => {
        if (currentCall === 1) {
          // Turn 1, Step 1: native thinking block (with signature) + tool call
          const msg: AssistantMessage = {
            role: "assistant",
            content: [
              {
                type: "thinking",
                thinking: "先掷一枚二十面骰判定观察结果。",
                thinkingSignature: "sig_reasoner_step1",
              },
              {
                type: "toolCall",
                id: "call_dice_1",
                name: "roll_dice",
                arguments: { sides: 20 },
              },
            ],
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: createZeroUsage(),
            stopReason: "toolUse",
            timestamp: Date.now(),
          };
          stream.push({ type: "start", partial: msg });
          stream.push({
            type: "thinking_start",
            contentIndex: 0,
            partial: msg,
          });
          stream.push({
            type: "thinking_delta",
            contentIndex: 0,
            delta: "先掷一枚二十面骰判定观察结果。",
            partial: msg,
          });
          stream.push({
            type: "thinking_end",
            contentIndex: 0,
            content: "先掷一枚二十面骰判定观察结果。",
            partial: msg,
          });
          stream.push({
            type: "toolcall_end",
            contentIndex: 1,
            toolCall: {
              type: "toolCall",
              id: "call_dice_1",
              name: "roll_dice",
              arguments: { sides: 20 },
            },
            partial: msg,
          });
          stream.push({ type: "done", reason: "toolUse", message: msg });
          stream.end();
          return;
        }

        if (currentCall === 2) {
          // Turn 1, Step 2: after tool result, produce final visible prose
          const msg: AssistantMessage = {
            role: "assistant",
            content: [
              { type: "text", text: "*你借着煤油灯光看清了星盘刻痕。* 检定结果：17。" },
            ],
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: createZeroUsage(),
            stopReason: "stop",
            timestamp: Date.now(),
          };
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "text_start", contentIndex: 0, partial: msg });
          stream.push({
            type: "text_delta",
            contentIndex: 0,
            delta: "*你借着煤油灯光看清了星盘刻痕。* 检定结果：17。",
            partial: msg,
          });
          stream.push({
            type: "text_end",
            contentIndex: 0,
            content: "*你借着煤油灯光看清了星盘刻痕。* 检定结果：17。",
            partial: msg,
          });
          stream.push({ type: "done", reason: "stop", message: msg });
          stream.end();
          return;
        }

        // Turn 2: simple text reply
        const msg: AssistantMessage = {
          role: "assistant",
          content: [{ type: "text", text: "\"这枚刻痕指向北塔。\"" }],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: createZeroUsage(),
          stopReason: "stop",
          timestamp: Date.now(),
        };
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: "\"这枚刻痕指向北塔。\"",
          partial: msg,
        });
        stream.push({
          type: "text_end",
          contentIndex: 0,
          content: "\"这枚刻痕指向北塔。\"",
          partial: msg,
        });
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      });

      return stream;
    };

    const rollDiceTool: AgentTool = {
      name: "roll_dice",
      label: "Roll Dice",
      description: "Roll a die with the given number of sides.",
      parameters: {
        type: "object",
        properties: {
          sides: { type: "number" },
        },
        required: ["sides"],
      },
      execute: async () => ({
        content: [{ type: "text", text: "Rolled 17 on d20" }],
        details: { rolled: 17 },
      }),
    };

    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: mockStreamFn,
      tools: [rollDiceTool],
    });

    const turn1Frames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "我凑近检查星盘上的刻痕。" }, (f) => {
      turn1Frames.push(f);
    });

    expect(capturedTranscripts).toHaveLength(2);
    expect(turn1Frames.some((f) => f.type === "thinking_delta")).toBe(true);
    expect(turn1Frames.some((f) => f.type === "tool_call" && f.toolName === "roll_dice")).toBe(true);
    expect(turn1Frames.some((f) => f.type === "tool_result" && f.toolName === "roll_dice")).toBe(true);

    // Step 2 intra-turn transcript MUST preserve Step 1's thinking block + signature intact!
    const step2Messages = capturedTranscripts[1]!.messages;
    const step1AssistantInStep2 = step2Messages.find(
      (m): m is AssistantMessage =>
        m.role === "assistant" &&
        m.content.some((block) => block.type === "toolCall"),
    );
    expect(step1AssistantInStep2).toBeDefined();
    const preservedThinking = step1AssistantInStep2!.content.find(
      (block) => block.type === "thinking",
    );
    expect(preservedThinking).toEqual({
      type: "thinking",
      thinking: "先掷一枚二十面骰判定观察结果。",
      thinkingSignature: "sig_reasoner_step1",
    });

    // Verify sampling params were forwarded
    expect(capturedSampling[0]?.temperature).toBe(0.75);
    expect(capturedSampling[0]?.maxTokens).toBe(1024);
    expect(capturedSampling[0]?.samplingParams).toEqual({
      top_p: 0.9,
      presence_penalty: 0.2,
      frequency_penalty: 0.1,
    });

    // Turn 2: inter-turn history MUST strip 100% of Turn 1's thinking!
    const turn2Frames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "刻痕指向哪里？" }, (f) => {
      turn2Frames.push(f);
    });

    expect(capturedTranscripts).toHaveLength(3);
    const turn2TranscriptJson = JSON.stringify(capturedTranscripts[2]!.messages);
    expect(turn2TranscriptJson).not.toContain("隐藏开场思考");
    expect(turn2TranscriptJson).not.toContain("先掷一枚二十面骰");
    expect(turn2TranscriptJson).not.toContain("sig_reasoner_step1");
    expect(turn2TranscriptJson).not.toContain("<think>");
    expect(
      capturedTranscripts[2]!.messages.some(
        (m) =>
          m.role === "assistant" &&
          m.content.some((block) => block.type === "thinking"),
      ),
    ).toBe(false);
  });

  it("streams SSE headers, meta/thinking_delta/delta/done frames, : ping heartbeats, and invokes onTurnConfirmed", async () => {
    const fixture = createInMemoryStoreFixture();
    const confirmedCalls: Array<{ sessionId: string; nodeId: string }> = [];
    const initialGreetingId = fixture.session.activeLeafId!;

    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      fauxChunkDelayMs: 8,
      onTurnConfirmed: (sessionId, confirmedAssistantNodeId) => {
        confirmedCalls.push({ sessionId, nodeId: confirmedAssistantNodeId });
      },
    });

    const app = createTestRuntimeApp(runner, 15);
    const res = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "我推开天文台木门，递上一枚旧怀表。" }),
    });

    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("text/event-stream");
    expect(res.headers.get("cache-control")).toBe("no-cache, no-transform");
    expect(res.headers.get("x-accel-buffering")).toBe("no");

    const rawBody = await res.text();
    const { frames, pingCount } = parseSseTranscript(rawBody);

    expect(pingCount).toBeGreaterThanOrEqual(1);
    expect(frames[0]?.type).toBe("meta");
    expect(frames.some((f) => f.type === "thinking_delta")).toBe(true);
    expect(frames.some((f) => f.type === "delta")).toBe(true);
    expect(frames.at(-1)?.type).toBe("done");

    const visibleText = frames
      .filter((f): f is Extract<SseFrame, { type: "delta" }> => f.type === "delta")
      .map((f) => f.delta)
      .join("");
    const thinkingText = frames
      .filter(
        (f): f is Extract<SseFrame, { type: "thinking_delta" }> =>
          f.type === "thinking_delta",
      )
      .map((f) => f.delta)
      .join("");

    expect(visibleText).not.toContain("<think>");
    expect(visibleText).not.toContain("</think>");
    expect(visibleText.length).toBeGreaterThan(10);
    expect(thinkingText.length).toBeGreaterThan(5);

    // Turn 1 confirms the initial greeting assistant node
    expect(confirmedCalls).toEqual([
      { sessionId: "sess_001", nodeId: initialGreetingId },
    ]);

    const doneFrame = frames.at(-1) as Extract<SseFrame, { type: "done" }>;
    const savedAssistant = fixture.nodes.get(doneFrame.assistantNodeId);
    expect(savedAssistant?.role).toBe("assistant");
    expect(savedAssistant?.content).toBe(visibleText);
    expect(savedAssistant?.metadata.thinking).toBe(thinkingText);

    // Turn 2 confirms Turn 1's assistant node
    const res2 = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "怀表指针停在了凌晨两点。" }),
    });
    expect(res2.status).toBe(200);
    await res2.text();

    expect(confirmedCalls).toEqual([
      { sessionId: "sess_001", nodeId: initialGreetingId },
      { sessionId: "sess_001", nodeId: doneFrame.assistantNodeId },
    ]);
  });

  it("returns 409 SESSION_STREAM_ACTIVE JSON envelope on concurrent turn and 400/404 envelopes on invalid requests", async () => {
    const fixture = createInMemoryStoreFixture();
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      fauxChunkDelayMs: 25,
    });
    const app = createTestRuntimeApp(runner);

    // Invalid payload -> 400 JSON envelope before streaming
    const badReq = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "   " }),
    });
    expect(badReq.status).toBe(400);
    const badEnvelope = v.parse(ApiErrorEnvelopeSchema, await badReq.json());
    expect(badEnvelope.error.code).toBe("VALIDATION_FAILED");

    // Unknown session -> 404 JSON envelope before streaming
    const missingReq = await app.request("/api/sessions/sess_missing/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "你好" }),
    });
    expect(missingReq.status).toBe(404);
    const missingEnvelope = v.parse(
      ApiErrorEnvelopeSchema,
      await missingReq.json(),
    );
    expect(missingEnvelope.error.code).toBe("SESSION_NOT_FOUND");

    // Start active stream
    const streamRes = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "第一条并发测试消息" }),
    });
    expect(streamRes.status).toBe(200);
    expect(runner.isSessionActive("sess_001")).toBe(true);

    // Concurrent turn on same session MUST return 409 SESSION_STREAM_ACTIVE JSON envelope
    const conflictRes = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "第二条被拦截的消息" }),
    });
    expect(conflictRes.status).toBe(409);
    const conflictEnvelope = v.parse(
      ApiErrorEnvelopeSchema,
      await conflictRes.json(),
    );
    expect(conflictEnvelope.error.code).toBe("SESSION_STREAM_ACTIVE");

    // Drain first stream and confirm mutex released
    await streamRes.text();
    expect(runner.isSessionActive("sess_001")).toBe(false);
    expect(
      fixture.getAllNodes().some((n) => n.content === "第二条被拦截的消息"),
    ).toBe(false);
  });

  it("aborts downstream inference cleanly on POST /:id/stop and on client disconnect without leaking mutex", async () => {
    const fixture = createInMemoryStoreFixture();
    const observedSignals: AbortSignal[] = [];

    const slowStreamFn: StreamFn = (model, _context, options) => {
      const stream = createAssistantMessageEventStream();
      if (options?.signal) {
        observedSignals.push(options.signal);
      }
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "pending",
        timestamp: Date.now(),
      };
      stream.push({ type: "start", partial: msg });
      stream.push({ type: "text_start", contentIndex: 0, partial: msg });

      const finishAborted = () => {
        msg.stopReason = "aborted";
        msg.errorMessage = "Request aborted";
        stream.push({ type: "error", reason: "aborted", error: msg });
        stream.end();
      };

      if (options?.signal?.aborted) {
        finishAborted();
        return stream;
      }

      const timer = setTimeout(() => {
        const block = msg.content[0];
        if (block?.type === "text") {
          block.text = "不应到达的完整回复";
        }
        msg.stopReason = "stop";
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      }, 2_000);

      options?.signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          finishAborted();
        },
        { once: true },
      );

      return stream;
    };

    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: slowStreamFn,
    });
    const app = createTestRuntimeApp(runner);

    // 1) POST /:id/stop aborts active turn and releases mutex
    const res1 = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "测试手动停止" }),
    });
    expect(res1.status).toBe(200);
    expect(runner.isSessionActive("sess_001")).toBe(true);

    const stopRes = await app.request("/api/sessions/sess_001/stop", {
      method: "POST",
    });
    expect(stopRes.status).toBe(200);
    const stopBody = (await stopRes.json()) as {
      stopped: boolean;
      serverNowMs: number;
    };
    expect(stopBody.stopped).toBe(true);
    expect(typeof stopBody.serverNowMs).toBe("number");

    await res1.text();
    expect(observedSignals[0]?.aborted).toBe(true);
    expect(runner.isSessionActive("sess_001")).toBe(false);
    // Aborted with zero visible text -> must NOT persist an empty broken assistant node
    expect(
      fixture.getAllNodes().filter((n) => n.role === "assistant" && n.content === ""),
    ).toHaveLength(0);

    // 2) Client disconnect via reader.cancel() aborts downstream stream and releases mutex
    const res2 = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "测试客户端断连" }),
    });
    expect(res2.status).toBe(200);
    const reader = res2.body!.getReader();
    await reader.read(); // read meta frame
    await reader.cancel("client disconnected");

    await vi.waitFor(() => {
      expect(observedSignals[1]?.aborted).toBe(true);
      expect(runner.isSessionActive("sess_001")).toBe(false);
    });
  });

  it("scopes POST /:id/stop to matching turnId so a stale stop cannot abort a newer stream", async () => {
    const fixture = createInMemoryStoreFixture();
    const observedSignals: AbortSignal[] = [];

    const holdStreamFn: StreamFn = (model, _context, options) => {
      const stream = createAssistantMessageEventStream();
      if (options?.signal) {
        observedSignals.push(options.signal);
      }
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "pending",
        timestamp: Date.now(),
      };
      stream.push({ type: "start", partial: msg });
      const abortNow = () => {
        msg.stopReason = "aborted";
        msg.errorMessage = "Request aborted";
        stream.push({ type: "error", reason: "aborted", error: msg });
        stream.end();
      };
      if (options?.signal?.aborted) {
        abortNow();
        return stream;
      }
      const timer = setTimeout(abortNow, 2_000).unref();
      options?.signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          abortNow();
        },
        { once: true },
      );
      return stream;
    };

    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: holdStreamFn,
    });
    const app = createTestRuntimeApp(runner);

    const turnRes = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "测试代际停止" }),
    });
    expect(turnRes.status).toBe(200);
    const reader = turnRes.body!.getReader();
    const firstChunk = await reader.read();
    const firstFrames = parseSseTranscript(
      new TextDecoder().decode(firstChunk.value),
    ).frames;
    const metaFrame = firstFrames.find((f) => f.type === "meta");
    expect(metaFrame?.type).toBe("meta");
    const activeTurnId = metaFrame?.type === "meta" ? metaFrame.turnId : "";
    expect(activeTurnId.length).toBeGreaterThan(0);

    // Mismatched turnId (e.g. delayed stop from a previous generation) must NOT abort the active stream.
    const staleStopRes = await app.request("/api/sessions/sess_001/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ turnId: "turn_stale_previous" }),
    });
    expect(staleStopRes.status).toBe(200);
    expect(await staleStopRes.json()).toMatchObject({ stopped: false });
    expect(observedSignals[0]?.aborted).toBe(false);
    expect(runner.isSessionActive("sess_001")).toBe(true);

    // Invalid JSON body must return a structured 400 error without aborting the stream.
    const badJsonRes = await app.request("/api/sessions/sess_001/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{bad-json",
    });
    expect(badJsonRes.status).toBe(400);
    expect(observedSignals[0]?.aborted).toBe(false);

    // Matching turnId aborts the active stream cleanly.
    const matchStopRes = await app.request("/api/sessions/sess_001/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ turnId: activeTurnId }),
    });
    expect(matchStopRes.status).toBe(200);
    expect(await matchStopRes.json()).toMatchObject({ stopped: true });
    await reader.cancel();
    await vi.waitFor(() => {
      expect(observedSignals[0]?.aborted).toBe(true);
      expect(runner.isSessionActive("sess_001")).toBe(false);
    });
  });

  it("supports Swipe sibling creation, Continue with zero consecutive assistant messages, and strictly read-only Impersonate", async () => {
    const fixture = createInMemoryStoreFixture();
    const seenTranscripts: TranscriptContext[] = [];

    let turnVariant = 0;
    const inspectStreamFn: StreamFn = (model, context) => {
      seenTranscripts.push(structuredClone(context));
      const stream = createAssistantMessageEventStream();
      const idx = ++turnVariant;

      queueMicrotask(() => {
        const lastMsg = context.messages.at(-1);
        const lastText =
          lastMsg?.role === "user" && typeof lastMsg.content === "string"
            ? lastMsg.content
            : "";

        let replyText = `回复版本 ${String(idx)}`;
        if (lastText.includes("续写") || lastText.includes("CONTINUE")) {
          replyText = " 接着她又低声补充了一句线索。";
        } else if (lastText.includes("草稿") || lastText.includes("IMPERSONATE")) {
          replyText = "*我微微颔首。* \"那么现在就出发吧。\"";
        }

        const msg: AssistantMessage = {
          role: "assistant",
          content: [{ type: "text", text: replyText }],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: createZeroUsage(),
          stopReason: "stop",
          timestamp: Date.now(),
        };
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: replyText,
          partial: msg,
        });
        stream.push({
          type: "text_end",
          contentIndex: 0,
          content: replyText,
          partial: msg,
        });
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      });

      return stream;
    };

    const deps: TurnRunnerDeps = {
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: inspectStreamFn,
    };
    const runner = new TurnRunner(deps);
    const app = createTestRuntimeApp(runner);

    // 1) Normal turn creates user node + first assistant node
    const turnRes = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "请说说星图上的异常。" }),
    });
    expect(turnRes.status).toBe(200);
    const turnParsed = parseSseTranscript(await turnRes.text());
    const turnDone = turnParsed.frames.at(-1) as Extract<SseFrame, { type: "done" }>;
    const firstAssistant = fixture.nodes.get(turnDone.assistantNodeId)!;
    expect(firstAssistant.content).toBe("回复版本 1");

    // 2) Swipe creates a NEW sibling assistant node under the same user parent, preserving original
    const swipeRes = await app.request("/api/sessions/sess_001/swipe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetNodeId: firstAssistant.id }),
    });
    expect(swipeRes.status).toBe(200);
    const swipeParsed = parseSseTranscript(await swipeRes.text());
    const swipeDone = swipeParsed.frames.at(-1) as Extract<
      SseFrame,
      { type: "done" }
    >;
    const swipedAssistant = fixture.nodes.get(swipeDone.assistantNodeId)!;

    expect(swipedAssistant.id).not.toBe(firstAssistant.id);
    expect(swipedAssistant.parentId).toBe(firstAssistant.parentId);
    expect(fixture.nodes.get(firstAssistant.id)?.content).toBe("回复版本 1");
    expect(swipedAssistant.content).toBe("回复版本 2");
    expect(swipedAssistant.siblingCount).toBe(2);

    // Swiping a user node generates a new assistant child sibling (Slice 4C), while a system node fails with 400
    const userSwipeRes = await app.request("/api/sessions/sess_001/swipe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetNodeId: firstAssistant.parentId! }),
    });
    expect(userSwipeRes.status).toBe(200);
    const userSwipeParsed = parseSseTranscript(await userSwipeRes.text());
    const userSwipeDone = userSwipeParsed.frames.at(-1) as Extract<
      SseFrame,
      { type: "done" }
    >;
    const userSwipedAssistant = fixture.nodes.get(
      userSwipeDone.assistantNodeId,
    )!;
    expect(userSwipedAssistant.parentId).toBe(firstAssistant.parentId);
    expect(userSwipedAssistant.siblingCount).toBe(3);

    const sysNodeId = "msg_sys_invalid_swipe";
    fixture.nodes.set(sysNodeId, {
      ...firstAssistant,
      id: sysNodeId,
      parentId: userSwipedAssistant.id,
      role: "system",
      content: "系统旁白",
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: [sysNodeId],
    });
    const prevLeaf = fixture.session.activeLeafId;
    (fixture.session as { activeLeafId: string | null }).activeLeafId = sysNodeId;
    const badSwipe = await app.request("/api/sessions/sess_001/swipe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetNodeId: sysNodeId }),
    });
    expect(badSwipe.status).toBe(400);
    fixture.nodes.delete(sysNodeId);
    (fixture.session as { activeLeafId: string | null }).activeLeafId =
      swipedAssistant.id;
    expect(prevLeaf).toBe(userSwipedAssistant.id);

    // 3) Continue sends ZERO consecutive assistant messages and appends text to target node
    const nodeCountBeforeContinue = fixture.nodes.size;
    const continueRes = await app.request("/api/sessions/sess_001/continue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetNodeId: swipedAssistant.id }),
    });
    expect(continueRes.status).toBe(200);
    const continueParsed = parseSseTranscript(await continueRes.text());
    const continueDone = continueParsed.frames.at(-1) as Extract<
      SseFrame,
      { type: "done" }
    >;

    const continueTranscript = seenTranscripts.at(-1)!;
    const nonSystemRoles = continueTranscript.messages
      .filter((m) => m.role !== "system")
      .map((m) => m.role);
    for (let i = 1; i < nonSystemRoles.length; i++) {
      expect(
        nonSystemRoles[i] === "assistant" && nonSystemRoles[i - 1] === "assistant",
      ).toBe(false);
    }
    expect(nonSystemRoles.at(-1)).toBe("user");
    expect(continueDone.assistantNodeId).toBe(swipedAssistant.id);
    expect(fixture.nodes.size).toBe(nodeCountBeforeContinue);
    expect(fixture.nodes.get(swipedAssistant.id)?.content).toBe(
      "回复版本 2 接着她又低声补充了一句线索。",
    );

    // 4) Impersonate streams draft text WITHOUT mutating message_nodes!
    const snapshotBeforeImpersonate = structuredClone(fixture.getAllNodes());
    const impersonateRes = await app.request(
      "/api/sessions/sess_001/impersonate",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draftHint: "同意出发" }),
      },
    );
    expect(impersonateRes.status).toBe(200);
    const impParsed = parseSseTranscript(await impersonateRes.text());
    const impMeta = impParsed.frames[0] as Extract<SseFrame, { type: "meta" }>;
    const impDone = impParsed.frames.at(-1) as Extract<
      SseFrame,
      { type: "done" }
    >;
    const impText = impParsed.frames
      .filter((f): f is Extract<SseFrame, { type: "delta" }> => f.type === "delta")
      .map((f) => f.delta)
      .join("");

    expect(impMeta.userNodeId).toBeNull();
    expect(impMeta.assistantNodeId).toBe("draft");
    expect(impDone.assistantNodeId).toBe("draft");
    expect(impText).toContain("出发");
    expect(fixture.getAllNodes()).toEqual(snapshotBeforeImpersonate);
  });

  it("persists partial visible text with finishReason=aborted when stopped mid-stream, supports Faux Continue/Impersonate, and enforces outbound + provider checks", async () => {
    const fixture = createInMemoryStoreFixture();
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      fauxChunkDelayMs: 12,
    });

    // 1) Mid-stream abort via abortAll() after receiving visible delta persists partial node with finishReason="aborted"
    const partialFrames: SseFrame[] = [];
    let abortedAfterDelta = false;
    await runner.runTurn(
      "sess_001",
      { content: "请描述天文台穹顶外的雨夜。" },
      (frame) => {
        partialFrames.push(frame);
        if (frame.type === "delta" && !abortedAfterDelta) {
          abortedAfterDelta = true;
          runner.abortAll();
        }
      },
    );

    const abortedDone = partialFrames.at(-1) as Extract<SseFrame, { type: "done" }>;
    expect(abortedDone.type).toBe("done");
    expect(abortedDone.assistantNodeId).not.toBe("");
    const partialNode = fixture.nodes.get(abortedDone.assistantNodeId)!;
    expect(partialNode.metadata.finishReason).toBe("aborted");
    expect(partialNode.content.length).toBeGreaterThan(0);
    expect(runner.isSessionActive("sess_001")).toBe(false);

    // 2) Faux Continue appends seamless continuation prose to the partial node
    const beforeContinueLen = partialNode.content.length;
    const contFrames: SseFrame[] = [];
    await runner.runContinue("sess_001", { targetNodeId: partialNode.id }, (f) => {
      contFrames.push(f);
    });
    expect(contFrames.at(-1)?.type).toBe("done");
    expect(fixture.nodes.get(partialNode.id)!.content.length).toBeGreaterThan(
      beforeContinueLen,
    );

    // 3) Faux Impersonate streams first-person draft without mutating message_nodes
    const beforeImpSnapshot = structuredClone(fixture.getAllNodes());
    const impFrames: SseFrame[] = [];
    await runner.runImpersonate("sess_001", { draftHint: "追问细节" }, (f) => {
      impFrames.push(f);
    });
    const impDraft = impFrames
      .filter((f): f is Extract<SseFrame, { type: "delta" }> => f.type === "delta")
      .map((f) => f.delta)
      .join("");
    expect(impDraft.length).toBeGreaterThan(5);
    expect(fixture.getAllNodes()).toEqual(beforeImpSnapshot);

    // 4) Unconfigured chat slot returns 400 PROVIDER_NOT_CONFIGURED JSON envelope before SSE
    const unconfiguredRunner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => null,
    });
    const unconfiguredApp = createTestRuntimeApp(unconfiguredRunner);
    const noProviderRes = await unconfiguredApp.request(
      "/api/sessions/sess_001/turns",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "测试未绑定模型" }),
      },
    );
    expect(noProviderRes.status).toBe(400);
    const noProviderEnv = v.parse(
      ApiErrorEnvelopeSchema,
      await noProviderRes.json(),
    );
    expect(noProviderEnv.error.code).toBe("PROVIDER_NOT_CONFIGURED");

    // 5) Real openai-compatible provider path blocks DNS rebinding to cloud metadata
    const ssrfFixture = createInMemoryStoreFixture();
    const fetchSpy = vi.fn();
    const ssrfRunner = new TurnRunner({
      store: ssrfFixture.store,
      resolveChatProvider: () => ({
        provider: {
          id: "prov_ssrf",
          name: "Rebinding Target",
          kind: "openai-compatible",
          baseUrl: "https://evil.rebind.example/v1",
          apiKey: "test-placeholder-key",
          defaultModel: "deepseek-chat",
          useOutboundProxy: false,
          isBuiltin: false,
        },
        modelId: "deepseek-chat",
      }),
      lookupFn: async () => [{ address: "169.254.169.254", family: 4 }],
      outboundFetchImpl: fetchSpy,
    });
    const ssrfFrames: SseFrame[] = [];
    await ssrfRunner.runTurn("sess_001", { content: "测试出站安全拦截" }, (f) => {
      ssrfFrames.push(f);
    });
    expect(fetchSpy).not.toHaveBeenCalled();
    const errFrame = ssrfFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(errFrame).toBeDefined();
    expect(errFrame?.message).toMatch(/metadata|blocked/i);
  });

  it("streams real OpenAI-compatible SSE turns through configured HTTP outbound proxy when useOutboundProxy is enabled (FIX-13)", async () => {
    const prevProxy = process.env["PARALLAX_OUTBOUND_PROXY"];
    const targetServer = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        res.writeHead(200, {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
        });
        const chunk1 = JSON.stringify({
          id: "chatcmpl-proxy-1",
          object: "chat.completion.chunk",
          created: Math.floor(Date.now() / 1000),
          model: "proxy-chat",
          choices: [
            {
              index: 0,
              delta: { role: "assistant", content: "经由代理传回的" },
              finish_reason: null,
            },
          ],
        });
        const chunk2 = JSON.stringify({
          id: "chatcmpl-proxy-1",
          object: "chat.completion.chunk",
          created: Math.floor(Date.now() / 1000),
          model: "proxy-chat",
          choices: [
            {
              index: 0,
              delta: { content: "星港观测回复。" },
              finish_reason: "stop",
            },
          ],
        });
        res.write(`data: ${chunk1}\n\n`);
        res.write(`data: ${chunk2}\n\n`);
        res.write("data: [DONE]\n\n");
        res.end();
      });
    });

    let proxyHits = 0;
    const proxyServer = createServer((clientReq, clientRes) => {
      proxyHits += 1;
      const targetUrl = new URL(clientReq.url ?? "/");
      const upstream = httpRequest(
        {
          hostname: targetUrl.hostname,
          port: targetUrl.port,
          path: `${targetUrl.pathname}${targetUrl.search}`,
          method: clientReq.method,
          headers: clientReq.headers,
        },
        (upstreamRes) => {
          clientRes.writeHead(
            upstreamRes.statusCode ?? 200,
            upstreamRes.headers,
          );
          upstreamRes.pipe(clientRes);
        },
      );
      upstream.on("error", () => {
        clientRes.writeHead(502);
        clientRes.end();
      });
      clientReq.pipe(upstream);
    });

    try {
      await new Promise<void>((resolve) =>
        targetServer.listen(0, "127.0.0.1", () => resolve()),
      );
      await new Promise<void>((resolve) =>
        proxyServer.listen(0, "127.0.0.1", () => resolve()),
      );
      const targetPort = (targetServer.address() as AddressInfo).port;
      const proxyPort = (proxyServer.address() as AddressInfo).port;
      process.env["PARALLAX_OUTBOUND_PROXY"] = `http://127.0.0.1:${String(proxyPort)}`;

      const fixture = createInMemoryStoreFixture();
      const runner = new TurnRunner({
        store: fixture.store,
        resolveChatProvider: () => ({
          provider: {
            id: "prov_proxy_chat",
            name: "Proxied OpenAI",
            kind: "openai-compatible",
            baseUrl: `http://127.0.0.1:${String(targetPort)}/v1`,
            apiKey: "sk-proxy-test",
            defaultModel: "proxy-chat",
            useOutboundProxy: true,
            isBuiltin: false,
          },
          modelId: "proxy-chat",
        }),
      });

      const frames: SseFrame[] = [];
      await runner.runTurn("sess_001", { content: "测试真实代理流式推理" }, (f) => {
        frames.push(f);
      });

      const doneFrame = frames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(doneFrame).toBeDefined();
      const persisted = fixture.nodes.get(doneFrame!.assistantNodeId);
      expect(persisted?.content).toBe("经由代理传回的星港观测回复。");
      expect(proxyHits).toBe(1);
    } finally {
      if (prevProxy === undefined) {
        delete process.env["PARALLAX_OUTBOUND_PROXY"];
      } else {
        process.env["PARALLAX_OUTBOUND_PROXY"] = prevProxy;
      }
      await closeOutboundProxyAgents();
      await new Promise<void>((resolve) => targetServer.close(() => resolve()));
      await new Promise<void>((resolve) => proxyServer.close(() => resolve()));
    }
  });

  it("enforces response-header connect timeout and stream-event idle watchdog without killing healthy multi-chunk streams (FIX-14)", async () => {
    // 1. Connect/response-header blackhole -> emits SSE error frame & releases lock within connectTimeoutMs
    const connectFixture = createInMemoryStoreFixture();
    let connectAborted = false;
    const connectRunner = new TurnRunner({
      store: connectFixture.store,
      resolveChatProvider: () => ({
        provider: {
          id: "prov_blackhole",
          name: "Blackhole OpenAI",
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:19991/v1",
          apiKey: "sk-timeout-test",
          defaultModel: "timeout-chat",
          useOutboundProxy: false,
          isBuiltin: false,
        },
        modelId: "timeout-chat",
      }),
      connectTimeoutMs: 60,
      streamIdleTimeoutMs: 400,
      outboundFetchImpl: async (_url, init) => {
        return await new Promise<Response>((resolve, reject) => {
          const fallback = setTimeout(() => {
            resolve(
              new Response(
                "data: [DONE]\n\n",
                {
                  status: 200,
                  headers: { "Content-Type": "text/event-stream" },
                },
              ),
            );
          }, 350);
          fallback.unref();
          init?.signal?.addEventListener(
            "abort",
            () => {
              connectAborted = true;
              clearTimeout(fallback);
              reject(new Error("connect-aborted"));
            },
            { once: true },
          );
        });
      },
    });

    const connectFrames: SseFrame[] = [];
    const connectStart = Date.now();
    await connectRunner.runTurn(
      "sess_001",
      { content: "测试建连超时黑洞" },
      (f) => connectFrames.push(f),
    );
    const connectElapsed = Date.now() - connectStart;
    expect(connectAborted).toBe(true);
    expect(connectElapsed).toBeLessThan(300);
    expect(connectFrames.some((f) => f.type === "error")).toBe(true);
    expect(connectFrames.some((f) => f.type === "done")).toBe(false);
    expect(connectRunner.isSessionActive("sess_001")).toBe(false);

    // 2. Mid-stream stall -> emits SSE error frame & releases lock within streamIdleTimeoutMs
    const stallFixture = createInMemoryStoreFixture();
    let stallAborted = false;
    const stallStreamFn: StreamFn = (model, _context, options) => {
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "第一段" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "pending",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: "第一段",
          partial: msg,
        });
      });

      const fallback = setTimeout(() => {
        msg.stopReason = "stop";
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      }, 350);
      fallback.unref();

      options?.signal?.addEventListener(
        "abort",
        () => {
          stallAborted = true;
          clearTimeout(fallback);
          msg.stopReason = "aborted";
          msg.errorMessage = "stalled";
          stream.push({ type: "error", reason: "aborted", error: msg });
          stream.end();
        },
        { once: true },
      );
      return stream;
    };

    const stallRunner = new TurnRunner({
      store: stallFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: stallStreamFn,
      streamIdleTimeoutMs: 80,
    });
    const stallFrames: SseFrame[] = [];
    const stallStart = Date.now();
    await stallRunner.runTurn(
      "sess_001",
      { content: "测试流中假死看门狗" },
      (f) => stallFrames.push(f),
    );
    const stallElapsed = Date.now() - stallStart;
    expect(stallAborted).toBe(true);
    expect(stallElapsed).toBeLessThan(300);
    expect(stallFrames.some((f) => f.type === "error")).toBe(true);
    expect(stallFrames.some((f) => f.type === "done")).toBe(false);
    expect(stallRunner.isSessionActive("sess_001")).toBe(false);
    const stalledLeaf = stallFixture.store.getSessionDetail("sess_001").ancestry.at(-1);
    expect(stalledLeaf?.role).toBe("assistant");
    expect(stalledLeaf?.content).toBe("第一段");
    expect(stalledLeaf?.metadata.finishReason).toBe("error");

    // 3. Healthy multi-chunk stream (5 chunks every 25ms = ~125ms > 80ms idle timeout) completes 100% without false kills
    const healthyFixture = createInMemoryStoreFixture();
    const parts = ["片段1-", "片段2-", "片段3-", "片段4-", "片段5"];
    const healthyStreamFn: StreamFn = (model, _context, options) => {
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "pending",
        timestamp: Date.now(),
      };
      void (async () => {
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        let acc = "";
        for (const part of parts) {
          await new Promise((r) => setTimeout(r, 25));
          if (options?.signal?.aborted) {
            msg.stopReason = "aborted";
            stream.push({ type: "error", reason: "aborted", error: msg });
            stream.end();
            return;
          }
          acc += part;
          const block = msg.content[0];
          if (block?.type === "text") {
            block.text = acc;
          }
          stream.push({
            type: "text_delta",
            contentIndex: 0,
            delta: part,
            partial: msg,
          });
        }
        msg.stopReason = "stop";
        stream.push({
          type: "text_end",
          contentIndex: 0,
          content: acc,
          partial: msg,
        });
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      })();
      return stream;
    };

    const healthyRunner = new TurnRunner({
      store: healthyFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: healthyStreamFn,
      connectTimeoutMs: 60,
      streamIdleTimeoutMs: 80,
    });
    const healthyFrames: SseFrame[] = [];
    await healthyRunner.runTurn(
      "sess_001",
      { content: "测试健康长流不误杀" },
      (f) => healthyFrames.push(f),
    );
    const healthyDone = healthyFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(healthyDone).toBeDefined();
    expect(healthyFrames.some((f) => f.type === "error")).toBe(false);
    expect(healthyFixture.nodes.get(healthyDone!.assistantNodeId)?.content).toBe(
      parts.join(""),
    );
    expect(healthyRunner.isSessionActive("sess_001")).toBe(false);
  });

  it("rejects select-branch, switch-greeting, editMessageNode, and deleteSession with 409 SESSION_STREAM_ACTIVE while streaming and restores 200/204 after stream ends (FIX-15)", async () => {
    const runtime = createServerRuntime({
      devMode: true,
      fauxChunkDelayMs: 25,
    });

    try {
      const charRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/characters",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "流互斥测试角色",
            firstMes: "开场白一：星港钟声响起。",
            alternateGreetings: ["开场白二：雨落观测台。"],
          }),
        },
      );
      expect(charRes.status).toBe(201);
      const createdChar = (await charRes.json()) as { id: string };

      const sessRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/sessions",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: createdChar.id }),
        },
      );
      expect(sessRes.status).toBe(201);
      const createdSess = (await sessRes.json()) as {
        session: { id: string };
        ancestry: Array<{ id: string }>;
      };
      const sessionId = createdSess.session.id;
      const rootNodeId = createdSess.ancestry[0]!.id;

      // Start active Faux stream
      const streamRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "请开始缓慢生成回复。" }),
        },
      );
      expect(streamRes.status).toBe(200);
      expect(runtime.turnRunner.isSessionActive(sessionId)).toBe(true);

      // Mutating session branch/messages/delete while streaming -> all 409 SESSION_STREAM_ACTIVE
      const branchRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/select-branch`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ nodeId: rootNodeId }),
        },
      );
      expect(branchRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await branchRes.json()).error.code,
      ).toBe("SESSION_STREAM_ACTIVE");

      const greetingRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/switch-greeting`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ greetingIndex: 1 }),
        },
      );
      expect(greetingRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await greetingRes.json()).error.code,
      ).toBe("SESSION_STREAM_ACTIVE");

      const editRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${rootNodeId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "流期间尝试篡改开场白" }),
        },
      );
      expect(editRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await editRes.json()).error.code,
      ).toBe("SESSION_STREAM_ACTIVE");

      const deleteActiveRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}`,
        { method: "DELETE" },
      );
      expect(deleteActiveRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await deleteActiveRes.json()).error.code,
      ).toBe("SESSION_STREAM_ACTIVE");

      const deleteActiveCharRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/characters/${createdChar.id}`,
        { method: "DELETE" },
      );
      expect(deleteActiveCharRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await deleteActiveCharRes.json()).error
          .code,
      ).toBe("SESSION_STREAM_ACTIVE");

      // Fork is read-only on source session and remains allowed during streaming
      const forkRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/fork`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ fromNodeId: rootNodeId }),
        },
      );
      expect(forkRes.status).toBe(201);

      // Drain stream and verify all routes recover to 200 / 204
      await streamRes.text();
      expect(runtime.turnRunner.isSessionActive(sessionId)).toBe(false);

      const branchOk = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/select-branch`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ nodeId: rootNodeId }),
        },
      );
      expect(branchOk.status).toBe(200);

      const greetingOk = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/switch-greeting`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ greetingIndex: 1 }),
        },
      );
      expect(greetingOk.status).toBe(200);

      const editOk = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${rootNodeId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "流结束后安全编辑开场白" }),
        },
      );
      expect(editOk.status).toBe(200);

      const deleteOk = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}`,
        { method: "DELETE" },
      );
      expect(deleteOk.status).toBe(204);

      const deleteCharOk = await runtime.app.request(
        `http://127.0.0.1:3001/api/characters/${createdChar.id}`,
        { method: "DELETE" },
      );
      expect(deleteCharOk.status).toBe(204);
    } finally {
      await runtime.shutdown(1_000);
    }
  });

  it("accumulates cacheRead/cacheWrite into promptTokens alongside raw estimatedPromptTokens (R3-B3), force-detaches hung streams on hard deadline (R3-W7), aborts during prompt compilation & DNS lookup (R3-W8), and preserves partial text on error/timeout so swipe & continue recover (R3-W9)", async () => {
    // 1. R3-B3: usage.input + cacheRead + cacheWrite persisted with estimatedPromptTokens > 0
    const cacheFixture = createInMemoryStoreFixture();
    const cacheStreamFn: StreamFn = (model) => {
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "缓存命中后的正常回复。" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 120,
          output: 50,
          cacheRead: 3400,
          cacheWrite: 80,
          totalTokens: 3650,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: "缓存命中后的正常回复。",
          partial: msg,
        });
        stream.push({
          type: "text_end",
          contentIndex: 0,
          content: "缓存命中后的正常回复。",
          partial: msg,
        });
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      });
      return stream;
    };

    const cacheRunner = new TurnRunner({
      store: cacheFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: cacheStreamFn,
    });
    const cacheFrames: SseFrame[] = [];
    await cacheRunner.runTurn(
      "sess_001",
      { content: "测试 Prompt Cache 统计口径" },
      (f) => cacheFrames.push(f),
    );
    const cacheDone = cacheFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(cacheDone).toBeDefined();
    expect(cacheDone?.promptTokens).toBe(3600);
    expect(cacheDone?.completionTokens).toBe(50);
    const cacheNode = cacheFixture.nodes.get(cacheDone!.assistantNodeId);
    expect(cacheNode?.metadata.promptTokens).toBe(3600);
    expect(cacheNode?.metadata.cacheReadTokens).toBe(3400);
    expect(cacheNode?.metadata.cacheWriteTokens).toBe(80);
    expect(cacheNode?.metadata.completionTokens).toBe(50);
    expect(cacheNode?.metadata.estimatedPromptTokens).toBeGreaterThan(0);

    // 2. R3-W7: Permanently hung streamFn ignoring AbortSignal is force-detached after maxTurnDurationMs + abortForceDetachMs
    const hungFixture = createInMemoryStoreFixture();
    const hungStreamFn: StreamFn = () => {
      // Never ends and completely ignores AbortSignal!
      return createAssistantMessageEventStream();
    };
    const hungRunner = new TurnRunner({
      store: hungFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: hungStreamFn,
      maxTurnDurationMs: 60,
      abortForceDetachMs: 30,
      streamIdleTimeoutMs: 5_000,
    });
    const hungFrames: SseFrame[] = [];
    const hungStart = Date.now();
    await hungRunner.runTurn("sess_001", { content: "触发硬截止脱离" }, (f) => {
      hungFrames.push(f);
    });
    const hungElapsed = Date.now() - hungStart;
    expect(hungElapsed).toBeLessThan(500);
    expect(hungFrames.some((f) => f.type === "error")).toBe(true);
    expect(hungRunner.isSessionActive("sess_001")).toBe(false);

    // 3. R3-W8: Stop aborts blocked promptCompiler immediately without calling streamFn, AND aborts slow DNS lookup
    const compileFixture = createInMemoryStoreFixture();
    let streamFnCalled = false;
    const stopCompileRunner = new TurnRunner({
      store: compileFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      promptCompiler: async ({ signal }) => {
        await new Promise<void>((resolve, reject) => {
          const t = setTimeout(resolve, 5_000);
          t.unref();
          if (signal?.aborted) {
            clearTimeout(t);
            reject(new Error("aborted-compile"));
            return;
          }
          signal?.addEventListener(
            "abort",
            () => {
              clearTimeout(t);
              reject(new Error("aborted-compile"));
            },
            { once: true },
          );
        });
        return { systemPrompt: "sys", history: [{ role: "user", content: "hi" }] };
      },
      streamFnOverride: (model, context, options) => {
        streamFnCalled = true;
        return cacheStreamFn(model, context, options);
      },
    });

    const stopStart = Date.now();
    const stopFrames: SseFrame[] = [];
    const compileTurnPromise = stopCompileRunner.runTurn(
      "sess_001",
      { content: "编译期按停止" },
      (f) => stopFrames.push(f),
    );
    setTimeout(() => {
      stopCompileRunner.abortSession("sess_001");
    }, 30).unref();
    await compileTurnPromise;
    const stopElapsed = Date.now() - stopStart;
    expect(stopElapsed).toBeLessThan(300);
    expect(streamFnCalled).toBe(false);
    expect(stopCompileRunner.isSessionActive("sess_001")).toBe(false);
    const compileDone = stopFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(compileDone?.assistantNodeId).toBe("");

    // Slow DNS lookup aborted via AbortSignal in assertSafeOutboundUrl
    const dnsAbort = new AbortController();
    setTimeout(() => dnsAbort.abort(new Error("dns-stop")), 25).unref();
    const dnsStart = Date.now();
    await expect(
      assertSafeOutboundUrl("https://slow.dns.example/v1/chat", {
        signal: dnsAbort.signal,
        lookupFn: async () =>
          await new Promise((resolve) => {
            const t = setTimeout(
              () => resolve([{ address: "93.184.216.34", family: 4 }]),
              5_000,
            );
            t.unref();
          }),
      }),
    ).rejects.toThrow(/dns-stop|aborted/i);
    expect(Date.now() - dnsStart).toBeLessThan(300);

    // 4. R3-W9: Partial visible text before upstream error is persisted as finishReason="error" so swipe & continue succeed
    const partialErrFixture = createInMemoryStoreFixture();
    let failFirstCall = true;
    const partialErrStreamFn: StreamFn = (model, context, options) => {
      if (!failFirstCall) {
        return cacheStreamFn(model, context, options);
      }
      failFirstCall = false;
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: "半截剧情内容" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "error",
        errorMessage: "upstream connection reset",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: "半截剧情内容",
          partial: msg,
        });
        stream.push({ type: "error", reason: "error", error: msg });
        stream.end();
      });
      return stream;
    };

    const partialErrRunner = new TurnRunner({
      store: partialErrFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: partialErrStreamFn,
    });

    const partialErrFrames: SseFrame[] = [];
    await partialErrRunner.runTurn(
      "sess_001",
      { content: "触发半截报错" },
      (f) => partialErrFrames.push(f),
    );
    expect(partialErrFrames.some((f) => f.type === "error")).toBe(true);
    const detailAfterErr = partialErrFixture.store.getSessionDetail("sess_001");
    const leafAfterErr = detailAfterErr.ancestry.at(-1);
    expect(leafAfterErr?.role).toBe("assistant");
    expect(leafAfterErr?.content).toBe("半截剧情内容");
    expect(leafAfterErr?.metadata.finishReason).toBe("error");

    // Subsequent swipe & continue on the session MUST succeed (no 400 dangling user leaf)
    const swipeFrames: SseFrame[] = [];
    await partialErrRunner.runSwipe("sess_001", {}, (f) => swipeFrames.push(f));
    const swipeDone = swipeFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(swipeDone).toBeDefined();
    expect(partialErrFixture.nodes.get(swipeDone!.assistantNodeId)?.metadata.cacheReadTokens).toBe(3400);
    expect(partialErrFixture.nodes.get(swipeDone!.assistantNodeId)?.metadata.cacheWriteTokens).toBe(80);

    const continueFrames: SseFrame[] = [];
    await partialErrRunner.runContinue("sess_001", {}, (f) =>
      continueFrames.push(f),
    );
    const contDone = continueFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(contDone).toBeDefined();
    expect(partialErrFixture.nodes.get(contDone!.assistantNodeId)?.metadata.cacheReadTokens).toBe(3400);
    expect(partialErrFixture.nodes.get(contDone!.assistantNodeId)?.metadata.cacheWriteTokens).toBe(80);
  });

  it("Slice 4A: reuses pi-ai catalog capabilities and decouples physical contextWindow from soft contextBudgetTokens", async () => {
    const googleProvider: ProviderSecretRecord = {
      id: "prov_google",
      name: "Google Gemini",
      kind: "google",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta",
      apiKey: "gm-test-key",
      defaultModel: "gemini-3.1-pro-preview",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const googleModel = buildPiModel(googleProvider, "models/gemini-3.1-pro-preview", {
      contextBudgetTokens: 4096,
      maxTokens: 1024,
    });
    expect(googleModel.id).toBe("gemini-3.1-pro-preview");
    expect(googleModel.reasoning).toBe(true);
    expect(googleModel.thinkingLevelMap).toBeDefined();
    expect(googleModel.contextWindow).toBeGreaterThanOrEqual(1_048_576);
    expect(googleModel.baseUrl).toBe(googleProvider.baseUrl);

    const deepseekProvider: ProviderSecretRecord = {
      id: "prov_ds",
      name: "DeepSeek",
      kind: "openai-compatible",
      baseUrl: "https://api.deepseek.com/v1",
      apiKey: "ds-test-key",
      defaultModel: "deepseek-flash",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const dsModel = buildPiModel(deepseekProvider, "deepseek-flash", {
      contextBudgetTokens: 4096,
      maxTokens: 1024,
    });
    expect(dsModel.reasoning).toBe(true);
    expect(dsModel.thinkingLevelMap).toBeDefined();
    expect(dsModel.contextWindow).toBeGreaterThanOrEqual(1_000_000);

    // Custom uncataloged model with small soft contextBudgetTokens must NEVER crush maxTokens to 1
    const customProvider: ProviderSecretRecord = {
      id: "prov_custom",
      name: "Custom OpenAI",
      kind: "openai-compatible",
      baseUrl: "https://api.example.test/v1",
      apiKey: "sk-test",
      defaultModel: "custom-rp-model",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const customSmall = buildPiModel(customProvider, "custom-rp-model", {
      contextBudgetTokens: 4096,
      maxTokens: 1024,
    });
    expect(customSmall.contextWindow).toBeGreaterThanOrEqual(128_000);

    const customHuge = buildPiModel(customProvider, "custom-rp-model", {
      contextBudgetTokens: 131_072,
      maxTokens: 32_768,
    });
    expect(customHuge.contextWindow).toBeGreaterThanOrEqual(
      131_072 + 32_768 + 4_096,
    );

    const capturedBodies: Array<Record<string, unknown>> = [];
    const fixture = createInMemoryStoreFixture({
      samplingParams: {
        contextBudgetTokens: 4096,
        maxTokens: 1024,
        temperature: 0.7,
      },
    });
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: customProvider,
        modelId: "custom-rp-model",
      }),
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        const sse = [
          `data: ${JSON.stringify({ id: "cmpl_1", object: "chat.completion.chunk", created: 1, model: "custom-rp-model", choices: [{ index: 0, delta: { role: "assistant", content: "完整回复" }, finish_reason: null }] })}\n\n`,
          `data: ${JSON.stringify({ id: "cmpl_1", object: "chat.completion.chunk", created: 1, model: "custom-rp-model", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\n`,
          "data: [DONE]\n\n",
        ].join("");
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });

    const frames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "测试 4096 软预算" }, (f) => {
      frames.push(f);
    });
    expect(frames.some((f) => f.type === "done")).toBe(true);
    expect(capturedBodies).toHaveLength(1);
    const sentMax =
      capturedBodies[0]!["max_completion_tokens"] ??
      capturedBodies[0]!["max_tokens"];
    expect(sentMax).toBe(1024);
  });

  it("Slice 4A: forwards Google and Anthropic topP, penalties, and reasoningEffort via onPayload", async () => {
    const googleBodies: Array<Record<string, unknown>> = [];
    const googleProvider: ProviderSecretRecord = {
      id: "prov_gm_payload",
      name: "Google",
      kind: "google",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta",
      apiKey: "gm-key",
      defaultModel: "gemini-4-pro-preview",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const makeGoogleSse = (text: string) =>
      new Response(
        `data: ${JSON.stringify({ candidates: [{ content: { role: "model", parts: [{ text }] }, finishReason: "STOP" }], usageMetadata: { promptTokenCount: 20, candidatesTokenCount: 5, totalTokenCount: 25 } })}\n\n`,
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );

    const gFixture = createInMemoryStoreFixture({
      samplingParams: {
        temperature: 0.8,
        topP: 0.85,
        presencePenalty: 0.3,
        frequencyPenalty: 0.2,
        maxTokens: 2048,
        reasoningEffort: "low",
      },
    });
    const gRunner = new TurnRunner({
      store: gFixture.store,
      resolveChatProvider: () => ({
        provider: googleProvider,
        modelId: "gemini-4-pro-preview",
      }),
      lookupFn: async () => [{ address: "142.250.190.1", family: 4 }],
      outboundFetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          googleBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        return makeGoogleSse("星光落在观测台窗沿。");
      },
    });
    await gRunner.runTurn("sess_001", { content: "看向窗外" }, () => undefined);
    expect(googleBodies).toHaveLength(1);
    const genCfg = googleBodies[0]!["generationConfig"] as Record<
      string,
      unknown
    >;
    expect(genCfg["topP"]).toBe(0.85);
    expect(genCfg["presencePenalty"]).toBe(0.3);
    expect(genCfg["frequencyPenalty"]).toBe(0.2);
    expect(genCfg["maxOutputTokens"]).toBe(2048);
    expect(genCfg["thinkingConfig"]).toEqual({
      includeThoughts: true,
      thinkingLevel: "LOW",
    });

    // Google reasoningEffort: "auto" omits forced thinkingConfig; gemini-2.5-flash "off" sends thinkingBudget: 0
    const gAutoBodies: Array<Record<string, unknown>> = [];
    const gAutoFixture = createInMemoryStoreFixture({
      samplingParams: { reasoningEffort: "auto", maxTokens: 1024 },
    });
    const gAutoRunner = new TurnRunner({
      store: gAutoFixture.store,
      resolveChatProvider: () => ({
        provider: googleProvider,
        modelId: "gemini-4-pro-preview",
      }),
      lookupFn: async () => [{ address: "142.250.190.1", family: 4 }],
      outboundFetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          gAutoBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        return makeGoogleSse("默认推理回复。");
      },
    });
    await gAutoRunner.runTurn("sess_001", { content: "自动推理" }, () => undefined);
    const autoGenCfg = gAutoBodies[0]!["generationConfig"] as Record<
      string,
      unknown
    >;
    expect("thinkingConfig" in autoGenCfg).toBe(false);

    // Anthropic: forwards top_p, disables thinking when reasoningEffort is "off", omits unsupported penalties
    const anthropicBodies: Array<Record<string, unknown>> = [];
    const anthropicProvider: ProviderSecretRecord = {
      id: "prov_ant_payload",
      name: "Anthropic",
      kind: "anthropic",
      baseUrl: "https://api.anthropic.com",
      apiKey: "ant-key",
      defaultModel: "claude-haiku-4-5",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const aFixture = createInMemoryStoreFixture({
      samplingParams: {
        temperature: 0.7,
        topP: 0.88,
        presencePenalty: 0.5,
        frequencyPenalty: 0.4,
        maxTokens: 1024,
        reasoningEffort: "off",
      },
    });
    const aRunner = new TurnRunner({
      store: aFixture.store,
      resolveChatProvider: () => ({
        provider: anthropicProvider,
        modelId: "claude-haiku-4-5",
      }),
      lookupFn: async () => [{ address: "104.18.1.1", family: 4 }],
      outboundFetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          anthropicBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        const sse = [
          `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", content: [], model: "claude-haiku-4-5", stop_reason: null, stop_sequence: null, usage: { input_tokens: 15, output_tokens: 1 } } })}\n\n`,
          `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n\n`,
          `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "灯火微亮。" } })}\n\n`,
          `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n\n`,
          `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 6 } })}\n\n`,
          `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
        ].join("");
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });
    await aRunner.runTurn("sess_001", { content: "点灯" }, () => undefined);
    expect(anthropicBodies).toHaveLength(1);
    expect(anthropicBodies[0]!["top_p"]).toBe(0.88);
    expect(anthropicBodies[0]!["thinking"]).toEqual({ type: "disabled" });
    expect("presence_penalty" in anthropicBodies[0]!).toBe(false);
    expect("frequency_penalty" in anthropicBodies[0]!).toBe(false);
  });

  it("Slice 4A: handles reasoning-exhausted empty prose across turn, swipe, continue, and impersonate", async () => {
    const makeExhaustedStreamFn =
      (stopReason: "length" | "stop" = "length"): StreamFn =>
      (model) => {
        const stream = createAssistantMessageEventStream();
        const thinkingText =
          stopReason === "length" ? "深度推演角色心理直到耗尽输出上限……" : "";
        const msg: AssistantMessage = {
          role: "assistant",
          content: thinkingText
            ? [{ type: "thinking", thinking: thinkingText }]
            : [],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: {
            input: 120,
            output: stopReason === "length" ? 1024 : 0,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: stopReason === "length" ? 1144 : 120,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason,
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "start", partial: msg });
          if (thinkingText) {
            stream.push({ type: "thinking_start", contentIndex: 0, partial: msg });
            stream.push({
              type: "thinking_delta",
              contentIndex: 0,
              delta: thinkingText,
              partial: msg,
            });
            stream.push({
              type: "thinking_end",
              contentIndex: 0,
              content: thinkingText,
              partial: msg,
            });
          }
          stream.push({ type: "done", reason: stopReason, message: msg });
          stream.end();
        });
        return stream;
      };

    // 1. turn retains diagnostic node + done reports finishReason & emptyReason
    const fixture = createInMemoryStoreFixture();
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: makeExhaustedStreamFn("length"),
    });

    const turnFrames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "追问真相" }, (f) => {
      turnFrames.push(f);
    });
    const turnDone = turnFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(turnDone).toBeDefined();
    expect(turnDone?.finishReason).toBe("length");
    expect(turnDone?.emptyReason).toBe("reasoning_exhausted");
    const diagNode = fixture.nodes.get(turnDone!.assistantNodeId);
    expect(diagNode?.role).toBe("assistant");
    expect(diagNode?.content).toBe("");
    expect(diagNode?.metadata.thinking).toContain("耗尽输出上限");
    expect(diagNode?.metadata.finishReason).toBe("length");
    expect(diagNode?.metadata.emptyReason).toBe("reasoning_exhausted");

    // 2. swipe retains diagnostic sibling node + done reports emptyReason
    const swipeFrames: SseFrame[] = [];
    await runner.runSwipe("sess_001", { targetNodeId: diagNode!.id }, (f) => {
      swipeFrames.push(f);
    });
    const swipeDone = swipeFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(swipeDone?.finishReason).toBe("length");
    expect(swipeDone?.emptyReason).toBe("reasoning_exhausted");
    const swipeNode = fixture.nodes.get(swipeDone!.assistantNodeId);
    expect(swipeNode?.content).toBe("");
    expect(swipeNode?.metadata.emptyReason).toBe("reasoning_exhausted");

    // 3. continue with 0 visible text does NOT pollute existing content, thinking, or finishReason
    const continueFixture = createInMemoryStoreFixture();
    const rootId = continueFixture.store.getSessionDetail("sess_001").ancestry[0]!.id;
    const u1 = continueFixture.store.appendUserNode("sess_001", rootId, "你好");
    const a1 = continueFixture.store.appendAssistantNode(
      "sess_001",
      u1.id,
      "原始可见正文。",
      { thinking: "原始思考链", finishReason: "stop" },
    );
    const continueRunner = new TurnRunner({
      store: continueFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: makeExhaustedStreamFn("length"),
    });
    const continueFrames: SseFrame[] = [];
    await continueRunner.runContinue("sess_001", { targetNodeId: a1.id }, (f) => {
      continueFrames.push(f);
    });
    const contDone = continueFrames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(contDone?.finishReason).toBe("length");
    expect(contDone?.emptyReason).toBe("reasoning_exhausted");
    const afterCont = continueFixture.nodes.get(a1.id)!;
    expect(afterCont.content).toBe("原始可见正文。");
    expect(afterCont.metadata.thinking).toBe("原始思考链");
    expect(afterCont.metadata.finishReason).toBe("stop");
    expect(afterCont.metadata.emptyReason).toBeUndefined();

    // 4. impersonate emits structured SSE error frame without mutating DB
    const countBefore = continueFixture.getAllNodes().length;
    const impFrames: SseFrame[] = [];
    await continueRunner.runImpersonate("sess_001", { draftHint: "" }, (f) => {
      impFrames.push(f);
    });
    expect(impFrames.some((f) => f.type === "done")).toBe(false);
    const impErr = impFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(impErr?.code).toBe("REASONING_EXHAUSTED");
    expect(continueFixture.getAllNodes().length).toBe(countBefore);

    // Empty stop completion on impersonate emits EMPTY_COMPLETION
    const emptyImpRunner = new TurnRunner({
      store: continueFixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: makeExhaustedStreamFn("stop"),
    });
    const emptyImpFrames: SseFrame[] = [];
    await emptyImpRunner.runImpersonate("sess_001", { draftHint: "" }, (f) => {
      emptyImpFrames.push(f);
    });
    const emptyImpErr = emptyImpFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(emptyImpErr?.code).toBe("EMPTY_COMPLETION");
  });

  it("Slice 4A: ThinkStreamSplitter and stripThinkTags handle <thought>, <thinking>, and orphan leading </think>", () => {
    const runCharByChar = (input: string) => {
      const splitter = new ThinkStreamSplitter();
      let thinking = "";
      let text = "";
      for (const ch of input) {
        for (const piece of splitter.push(ch)) {
          if (piece.kind === "thinking") {
            thinking += piece.delta;
          } else {
            text += piece.delta;
          }
        }
      }
      for (const piece of splitter.flush()) {
        if (piece.kind === "thinking") {
          thinking += piece.delta;
        } else {
          text += piece.delta;
        }
      }
      return { thinking, text };
    };

    expect(runCharByChar("<thought>分析动机</thought>她轻轻点头。")).toEqual({
      thinking: "分析动机",
      text: "她轻轻点头。",
    });
    expect(runCharByChar("<THINKING>多行\n推演</THINKING>可见正文")).toEqual({
      thinking: "多行\n推演",
      text: "可见正文",
    });
    // Mismatched close tag inside <think> does not prematurely close
    expect(runCharByChar("<think>提及</thought>继续思考</think>正文")).toEqual({
      thinking: "提及</thought>继续思考",
      text: "正文",
    });
    // Orphan leading </think> in 1-char chunks never leaks closing tag
    expect(runCharByChar("</think>直接正文")).toEqual({
      thinking: "",
      text: "直接正文",
    });
    // Orphan leading reasoning + </think> in single chunk classifies leading segment as thinking
    const orphanSplitter = new ThinkStreamSplitter();
    const orphanChunks = [
      ...orphanSplitter.push("前导隐式思考</think>可见回复"),
      ...orphanSplitter.flush(),
    ];
    expect(orphanChunks).toEqual([
      { kind: "thinking", delta: "前导隐式思考" },
      { kind: "text", delta: "可见回复" },
    ]);

    expect(stripThinkTags("<thought>隐藏</thought>\n保留正文")).toBe("保留正文");
    expect(stripThinkTags("<thinking>隐藏1</thinking>正文<thought>未闭合")).toBe(
      "正文",
    );
    expect(stripThinkTags("前导推理内容</think>\n\n最终回复")).toBe("最终回复");
    expect(stripThinkTags("</thought>干净正文")).toBe("干净正文");
    expect(stripThinkTags("<think>正常</think>保留A</think>保留B")).toBe(
      "保留A保留B",
    );
  });

  it("buildAgentInput keeps leading system message strictly byte-stable as staticSystemPrefix and places postHistoryTail after history across providers", () => {
    const model = buildPiModel(
      {
        id: "prov_cache",
        name: "DeepSeek",
        kind: "openai-compatible",
        baseUrl: "https://api.deepseek.com/v1",
        apiKey: "test-key",
        defaultModel: "deepseek-chat",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      "deepseek-chat",
      {},
    );

    const staticPrefix = "# System\nYou are 林雾.\n\n# Character: 林雾\n天文台守夜人。";
    const turn1 = buildAgentInput(
      {
        systemPrompt: `${staticPrefix}\n\n动态A\n\n尾槽A`,
        staticSystemPrefix: staticPrefix,
        dynamicContext: "[世界设定：潮汐]\n今晚大潮。",
        postHistoryTail: "# Director's Note\n保持低沉节奏。",
        history: [
          { role: "assistant", content: "欢迎来到天文台。" },
          { role: "user", content: "潮汐读数如何？" },
        ],
      },
      model,
      undefined,
    );

    const turn2 = buildAgentInput(
      {
        systemPrompt: `${staticPrefix}\n\n动态B\n\n尾槽B`,
        staticSystemPrefix: staticPrefix,
        dynamicContext: "[世界设定：灯塔]\n灯塔重启。",
        postHistoryTail: "# Director's Note\n加快冲突推进。",
        history: [
          { role: "assistant", content: "欢迎来到天文台。" },
          { role: "user", content: "潮汐读数如何？" },
          { role: "assistant", content: "水位比平时高两米。" },
          { role: "user", content: "立刻查看灯塔。" },
        ],
      },
      model,
      undefined,
    );

    // Strictly ONE leading system message (so pi-ai collapseSystemMessages cannot merge volatile blocks into prefix)
    expect(turn1.context.messages.filter((m) => m.role === "system")).toHaveLength(1);
    expect(turn2.context.messages.filter((m) => m.role === "system")).toHaveLength(1);
    expect(turn1.context.messages[0]?.content).toBe(staticPrefix);
    expect(turn2.context.messages[0]?.content).toBe(staticPrefix);

    // Prior history stays verbatim for prefix caching
    expect(turn2.context.messages[1]?.role).toBe("assistant");
    expect(turn2.context.messages[2]).toMatchObject({
      role: "user",
      content: "潮汐读数如何？",
    });

    // Final trigger prompt orders dynamicContext -> user text -> postHistoryTail
    const prompt2Text =
      typeof turn2.prompts[0]?.content === "string"
        ? turn2.prompts[0].content
        : "";
    const dynIdx = prompt2Text.indexOf("灯塔重启。");
    const userIdx = prompt2Text.indexOf("立刻查看灯塔。");
    const tailIdx = prompt2Text.indexOf("加快冲突推进。");
    expect(dynIdx).toBeGreaterThan(-1);
    expect(userIdx).toBeGreaterThan(dynIdx);
    expect(tailIdx).toBeGreaterThan(userIdx);
  });

  it("Slice 4C: DELETE /messages/:nodeId returns 409 while streaming, swipe supports trailing user node & auto-aborts active stream with generation fence", async () => {
    let releaseFirstStream!: () => void;
    const firstStreamGate = new Promise<void>((resolve) => {
      releaseFirstStream = resolve;
    });
    let callCount = 0;

    const runtime = createServerRuntime({
      devMode: true,
      fauxChunkDelayMs: 40,
    });
    try {
      const charRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/characters",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "林雾",
            firstMes: "雨夜开场白。",
          }),
        },
      );
      const char = (await charRes.json()) as { id: string };
      const sessRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/sessions",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char.id }),
        },
      );
      const created = (await sessRes.json()) as SessionDetailDto;
      const sessionId = created.session.id;
      const rootId = created.ancestry[0]!.id;

      // Active stream blocks DELETE /messages/:nodeId with 409 SESSION_STREAM_ACTIVE
      const slowTurnRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "测试删除锁" }),
        },
      );
      expect(slowTurnRes.status).toBe(200);
      const delBusyRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${rootId}`,
        { method: "DELETE" },
      );
      expect(delBusyRes.status).toBe(409);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await delBusyRes.json()).error.code,
      ).toBe("SESSION_STREAM_ACTIVE");
      await slowTurnRes.text();

      // Now delete the trailing assistant node so the active leaf is an orphan `user` node
      const detailRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      );
      const detail = (await detailRes.json()) as SessionDetailDto;
      const userLeaf = detail.ancestry.find((n) => n.role === "user")!;
      const assistantLeaf = detail.ancestry.at(-1)!;
      expect(assistantLeaf.role).toBe("assistant");

      const delAssistantRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/messages/${assistantLeaf.id}`,
        { method: "DELETE" },
      );
      expect(delAssistantRes.status).toBe(200);

      // Swipe targeting the trailing `user` node generates a new assistant child
      const swipeUserRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/swipe`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ targetNodeId: userLeaf.id }),
        },
      );
      expect(swipeUserRes.status).toBe(200);
      const swipeUserFrames = parseSseTranscript(
        await swipeUserRes.text(),
      ).frames;
      const doneFrame = swipeUserFrames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(doneFrame?.assistantNodeId).toBeTruthy();

      const afterSwipeRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}`,
      );
      const afterSwipe = (await afterSwipeRes.json()) as SessionDetailDto;
      const newAssistant = afterSwipe.ancestry.at(-1)!;
      expect(newAssistant.role).toBe("assistant");
      expect(newAssistant.parentId).toBe(userLeaf.id);
      expect(newAssistant.content.trim().length).toBeGreaterThan(0);

      // Generation fence race: old stream ignores abort briefly & resolves with visible text AFTER swipe supersedes it
      const fixture = createInMemoryStoreFixture();
      let firstAborted = false;
      const racingStreamFn: StreamFn = (model, _context, options) => {
        callCount += 1;
        const myCall = callCount;
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: [{ type: "text", text: "" }],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: createZeroUsage(),
          stopReason: "pending",
          timestamp: Date.now(),
        };
        if (myCall === 1) {
          options?.signal?.addEventListener(
            "abort",
            () => {
              firstAborted = true;
            },
            { once: true },
          );
          queueMicrotask(() => {
            stream.push({ type: "start", partial: msg });
            stream.push({ type: "text_start", contentIndex: 0, partial: msg });
            msg.content = [{ type: "text", text: "旧流半截脏文本" }];
            stream.push({
              type: "text_delta",
              contentIndex: 0,
              delta: "旧流半截脏文本",
              partial: msg,
            });
            void firstStreamGate.then(() => {
              msg.stopReason = "aborted";
              stream.push({ type: "error", reason: "aborted", error: msg });
              stream.end();
            });
          });
        } else {
          queueMicrotask(() => {
            stream.push({ type: "start", partial: msg });
            stream.push({ type: "text_start", contentIndex: 0, partial: msg });
            msg.content = [{ type: "text", text: "新重掷唯一合法文本" }];
            stream.push({
              type: "text_delta",
              contentIndex: 0,
              delta: "新重掷唯一合法文本",
              partial: msg,
            });
            msg.stopReason = "stop";
            stream.push({ type: "done", reason: "stop", message: msg });
            stream.end();
          });
        }
        return stream;
      };

      const raceRunner = new TurnRunner({
        store: fixture.store,
        resolveChatProvider: () => ({
          provider: FAUX_PROVIDER_RECORD,
          modelId: FAUX_CHAT_MODEL,
        }),
        streamFnOverride: racingStreamFn,
      });

      const oldFrames: SseFrame[] = [];
      let oldMetaReceived!: () => void;
      const oldMetaReady = new Promise<void>((resolve) => {
        oldMetaReceived = resolve;
      });
      const oldPromise = raceRunner.runTurn(
        "sess_001",
        { content: "发一句触发并发重掷" },
        (frame) => {
          oldFrames.push(frame);
          if (frame.type === "delta") {
            oldMetaReceived();
          }
        },
      );
      await oldMetaReady;

      // Active leaf is now the just-inserted user node; calling swipe while stream 1 is active supersedes it cleanly
      const activeUserId = fixture.store.getSessionDetail("sess_001").session.activeLeafId!;
      const newFrames: SseFrame[] = [];
      await raceRunner.runSwipe("sess_001", { targetNodeId: activeUserId }, (f) => {
        newFrames.push(f);
      });
      expect(firstAborted).toBe(true);
      const newDone = newFrames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(newDone?.assistantNodeId).toBeTruthy();

      // Now let the stale old stream resolve late with partial text -> MUST NOT write any node or hijack activeLeafId
      releaseFirstStream();
      await oldPromise;

      const allNodes = fixture.getAllNodes();
      expect(allNodes.some((n) => n.content.includes("旧流半截脏文本"))).toBe(false);
      expect(allNodes.some((n) => n.content === "新重掷唯一合法文本")).toBe(true);
      expect(fixture.store.getSessionDetail("sess_001").session.activeLeafId).toBe(
        newDone?.assistantNodeId,
      );
      expect(raceRunner.isSessionActive("sess_001")).toBe(false);
    } finally {
      releaseFirstStream();
      await runtime.shutdown();
    }
  });

  it("Slice 4C: prepareTurn validates parentNodeId before streaming and rolls back orphan userNode on pre-first-chunk abort or error", async () => {
    let compileMode: "abort" | "throw" | "ok" = "abort";

    const runtime = createServerRuntime({
      devMode: true,
      promptCompiler: async ({ signal, ancestry }) => {
        if (compileMode === "throw") {
          throw new Error("compiler exploded");
        }
        if (compileMode === "abort") {
          await new Promise<void>((resolve, reject) => {
            const t = setTimeout(resolve, 5_000);
            t.unref();
            signal?.addEventListener(
              "abort",
              () => {
                clearTimeout(t);
                reject(new Error("aborted-in-compile"));
              },
              { once: true },
            );
          });
        }
        return {
          systemPrompt: "sys",
          history: ancestry
            .filter((n) => n.role === "user" || n.role === "assistant")
            .map((n) => ({
              role: n.role as "user" | "assistant",
              content: n.content,
            })),
        };
      },
    });
    try {
      const charRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/characters",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "林雾", firstMes: "初始开场白。" }),
        },
      );
      const char = (await charRes.json()) as { id: string };
      const sessRes = await runtime.app.request(
        "http://127.0.0.1:3001/api/sessions",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char.id }),
        },
      );
      const created = (await sessRes.json()) as SessionDetailDto;
      const sessionId = created.session.id;
      const rootId = created.ancestry[0]!.id;

      // 1) Invalid parentNodeId fails synchronously with 404 before opening SSE stream
      const badParentRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: "孤儿父节点",
            parentNodeId: "msg_does_not_exist",
          }),
        },
      );
      expect(badParentRes.status).toBe(404);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await badParentRes.json()).error.code,
      ).toBe("MESSAGE_NODE_NOT_FOUND");

      // 2) Abort during compilePrompt rolls back orphan userNode & sets userNodeRolledBack: true
      compileMode = "abort";
      const abortRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "编译期取消的消息" }),
        },
      );
      expect(abortRes.status).toBe(200);
      setTimeout(() => {
        runtime.turnRunner.abortSession(sessionId);
      }, 25).unref();
      const abortFrames = parseSseTranscript(await abortRes.text()).frames;
      const abortDone = abortFrames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(abortDone?.userNodeRolledBack).toBe(true);

      const afterAbort = (await (
        await runtime.app.request(`http://127.0.0.1:3001/api/sessions/${sessionId}`)
      ).json()) as SessionDetailDto;
      expect(afterAbort.session.activeLeafId).toBe(rootId);
      expect(afterAbort.session.messageCount).toBe(1);

      // 3) Error thrown in compilePrompt also rolls back orphan userNode & emits error with userNodeRolledBack: true
      compileMode = "throw";
      const errRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "编译期报错的消息" }),
        },
      );
      expect(errRes.status).toBe(200);
      const errFrames = parseSseTranscript(await errRes.text()).frames;
      const errFrame = errFrames.find(
        (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
      );
      expect(errFrame?.userNodeRolledBack).toBe(true);
      const afterErr = (await (
        await runtime.app.request(`http://127.0.0.1:3001/api/sessions/${sessionId}`)
      ).json()) as SessionDetailDto;
      expect(afterErr.session.activeLeafId).toBe(rootId);
      expect(afterErr.session.messageCount).toBe(1);

      // 4) Opt-out rollbackOnPreChunkFailure: false keeps orphan userNode for manual retry
      const keepRes = await runtime.app.request(
        `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: "保留孤儿节点的消息",
            rollbackOnPreChunkFailure: false,
          }),
        },
      );
      expect(keepRes.status).toBe(200);
      const keepFrames = parseSseTranscript(await keepRes.text()).frames;
      const keepErr = keepFrames.find(
        (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
      );
      expect(keepErr?.userNodeRolledBack).toBeUndefined();
      const afterKeep = (await (
        await runtime.app.request(`http://127.0.0.1:3001/api/sessions/${sessionId}`)
      ).json()) as SessionDetailDto;
      expect(afterKeep.session.messageCount).toBe(2);
      expect(afterKeep.ancestry.at(-1)?.role).toBe("user");
      // Rolled-back and failed pre-chunk turns must NOT have triggered extraction on rootId
      const rootRow = runtime.db
        .prepare("SELECT memory_extracted_at FROM message_nodes WHERE id = ?")
        .get(rootId) as { memory_extracted_at: number | null };
      expect(rootRow.memory_extracted_at).toBeNull();

      // 5) Upstream stream error before first delta/thinking chunk also rolls back orphan userNode
      const preChunkFixture = createInMemoryStoreFixture();
      const deletedIds: string[] = [];
      const storeWithDelete: RuntimeSessionStore = {
        ...preChunkFixture.store,
        deleteMessageNode: (_sid, nodeId, opts) => {
          deletedIds.push(nodeId);
          preChunkFixture.nodes.delete(nodeId);
          if (opts?.restoreActiveLeafId !== undefined) {
            (preChunkFixture.session as { activeLeafId: string | null }).activeLeafId =
              opts.restoreActiveLeafId;
          }
        },
      };
      const preChunkErrStream: StreamFn = (model) => {
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: [{ type: "text", text: "" }],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: createZeroUsage(),
          stopReason: "error",
          errorMessage: "upstream 502 before first token",
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "error", reason: "error", error: msg });
          stream.end();
        });
        return stream;
      };
      const preChunkConfirmed: string[] = [];
      const preChunkRunner = new TurnRunner({
        store: storeWithDelete,
        resolveChatProvider: () => ({
          provider: FAUX_PROVIDER_RECORD,
          modelId: FAUX_CHAT_MODEL,
        }),
        streamFnOverride: preChunkErrStream,
        onTurnConfirmed: (_sid, nid) => preChunkConfirmed.push(nid),
      });
      const initialLeaf =
        preChunkFixture.store.getSessionDetail("sess_001").session.activeLeafId;
      const preChunkFrames: SseFrame[] = [];
      await preChunkRunner.runTurn(
        "sess_001",
        { content: "首包前上游报错" },
        (f) => preChunkFrames.push(f),
      );
      const preErr = preChunkFrames.find(
        (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
      );
      expect(preErr?.userNodeRolledBack).toBe(true);
      expect(deletedIds).toHaveLength(1);
      expect(
        preChunkFixture.store.getSessionDetail("sess_001").session.activeLeafId,
      ).toBe(initialLeaf);
      expect(preChunkConfirmed).toEqual([]);
    } finally {
      await runtime.shutdown();
    }
  });

  it("rolls back orphan userNode and sets userNodeRolledBack when retrieval runtime setup or stream execution throws", async () => {
    const setupCase = (options: {
      readonly throwInRetrieval?: boolean;
      readonly throwInStream?: boolean;
    }) => {
      const fixture = createInMemoryStoreFixture();
      const deletedIds: string[] = [];
      const confirmed: string[] = [];
      const initialLeaf = fixture.store.getSessionDetail("sess_001").session.activeLeafId;
      const runner = new TurnRunner({
        store: {
          ...fixture.store,
          deleteMessageNode: (_sid, nodeId, opts) => {
            deletedIds.push(nodeId);
            if (opts?.restoreActiveLeafId !== undefined) {
              (fixture.session as { activeLeafId: string | null }).activeLeafId =
                opts.restoreActiveLeafId;
            }
          },
        },
        resolveChatProvider: () => ({
          provider: FAUX_PROVIDER_RECORD,
          modelId: FAUX_CHAT_MODEL,
        }),
        onTurnConfirmed: (_sid, nodeId) => {
          confirmed.push(nodeId);
        },
        ...(options.throwInRetrieval
          ? {
              resolveRetrievalRuntime: () => {
                throw new Error("retrieval setup boom");
              },
            }
          : {}),
        ...(options.throwInStream
          ? {
              streamFnOverride: () => {
                throw new Error("synchronous stream boom");
              },
            }
          : {}),
      });
      return { fixture, runner, deletedIds, confirmed, initialLeaf };
    };

    // 1) Synchronous throw from resolveRetrievalRuntime
    const retrievalCase = setupCase({ throwInRetrieval: true });
    const retrievalApp = createTestRuntimeApp(retrievalCase.runner);
    const retrievalRes = await retrievalApp.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "检索初始化失败" }),
    });
    expect(retrievalRes.status).toBe(200);
    const retrievalFrames = parseSseTranscript(await retrievalRes.text()).frames;
    const retrievalErr = retrievalFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(retrievalErr?.userNodeRolledBack).toBe(true);
    expect(retrievalCase.deletedIds).toHaveLength(1);
    expect(
      retrievalCase.fixture.store.getSessionDetail("sess_001").session.activeLeafId,
    ).toBe(retrievalCase.initialLeaf);
    expect(retrievalCase.confirmed).toEqual([]);

    // 2) Synchronous throw from stream execution before any chunk is emitted
    const streamCase = setupCase({ throwInStream: true });
    const streamApp = createTestRuntimeApp(streamCase.runner);
    const streamRes = await streamApp.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "上游流同步抛出" }),
    });
    expect(streamRes.status).toBe(200);
    const streamFrames = parseSseTranscript(await streamRes.text()).frames;
    const streamErr = streamFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(streamErr?.userNodeRolledBack).toBe(true);
    expect(streamCase.deletedIds).toHaveLength(1);
    expect(
      streamCase.fixture.store.getSessionDetail("sess_001").session.activeLeafId,
    ).toBe(streamCase.initialLeaf);

    // 3) Opt-out rollbackOnPreChunkFailure: false retains userNode
    const keepCase = setupCase({ throwInRetrieval: true });
    const keepApp = createTestRuntimeApp(keepCase.runner);
    const keepRes = await keepApp.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: "禁止回滚",
        rollbackOnPreChunkFailure: false,
      }),
    });
    const keepFrames = parseSseTranscript(await keepRes.text()).frames;
    const keepErr = keepFrames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(keepErr?.userNodeRolledBack).toBeUndefined();
    expect(keepCase.deletedIds).toHaveLength(0);
  });

  it("rolls back orphan userNode on aborted turn when only thinking_delta streamed with zero visible prose", async () => {
    const fixture = createInMemoryStoreFixture();
    const deletedIds: string[] = [];
    const initialLeaf =
      fixture.store.getSessionDetail("sess_001").session.activeLeafId;
    const thinkingOnlyAbortStream: StreamFn = (model) => {
      const stream = createAssistantMessageEventStream();
      const partial: AssistantMessage = {
        role: "assistant",
        content: [{ type: "thinking", thinking: "先盘点人物立场…" }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createZeroUsage(),
        stopReason: "aborted",
        errorMessage: "Aborted by user",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial });
        stream.push({ type: "thinking_start", contentIndex: 0, partial });
        stream.push({
          type: "thinking_delta",
          contentIndex: 0,
          delta: "先盘点人物立场…",
          partial,
        });
        stream.push({ type: "error", reason: "aborted", error: partial });
        stream.end();
      });
      return stream;
    };
    const runner = new TurnRunner({
      store: {
        ...fixture.store,
        deleteMessageNode: (_sid, nodeId, opts) => {
          deletedIds.push(nodeId);
          fixture.nodes.delete(nodeId);
          if (opts?.restoreActiveLeafId !== undefined) {
            (fixture.session as { activeLeafId: string | null }).activeLeafId =
              opts.restoreActiveLeafId;
          }
        },
      },
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: thinkingOnlyAbortStream,
    });
    const frames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "思考中途中止" }, (f) =>
      frames.push(f),
    );
    const doneFrame = frames.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(doneFrame?.finishReason).toBe("aborted");
    expect(doneFrame?.userNodeRolledBack).toBe(true);
    expect(deletedIds).toHaveLength(1);
    expect(
      fixture.store.getSessionDetail("sess_001").session.activeLeafId,
    ).toBe(initialLeaf);
  });

  it("propagates HTTP X-Request-Id onto in-stream SSE error frames emitted by TurnRunner", async () => {
    const fixture = createInMemoryStoreFixture();
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      promptCompiler: () => {
        throw new Error("compiler failure for requestId check");
      },
    });
    const app = createTestRuntimeApp(runner);

    const res = await app.request("/api/sessions/sess_001/turns", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Request-Id": "req-correlation-777",
      },
      body: JSON.stringify({ content: "检查 requestId" }),
    });
    expect(res.status).toBe(200);
    const frames = parseSseTranscript(await res.text()).frames;
    const errFrame = frames.find(
      (f): f is Extract<SseFrame, { type: "error" }> => f.type === "error",
    );
    expect(errFrame?.requestId).toBe("req-correlation-777");
  });

  it("S1: maps responseFormat safely without tools/json_schema, exposes stopReason & usage, and downgrades 400/422 once", async () => {
    const lookupFn = async () => [
      { address: "93.184.216.34", family: 4 as const },
    ];
    const openaiProvider: ProviderSecretRecord = {
      id: "prov_oai_s1",
      name: "OpenAI Compat",
      kind: "openai-compatible",
      baseUrl: "https://oai.example.test/v1",
      apiKey: "sk-oai-s1",
      defaultModel: "deepseek-chat",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const googleProvider: ProviderSecretRecord = {
      id: "prov_gem_s1",
      name: "Google Gemini",
      kind: "google",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta",
      apiKey: "gm-s1",
      defaultModel: "gemini-4-lite",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const anthropicProvider: ProviderSecretRecord = {
      id: "prov_ant_s1",
      name: "Anthropic",
      kind: "anthropic",
      baseUrl: "https://api.anthropic.com",
      apiKey: "ant-s1",
      defaultModel: "claude-sonnet-4-5",
      useOutboundProxy: false,
      isBuiltin: false,
    };

    const jsonOnPayload = buildProviderOnPayload(
      { reasoningEffort: "off" },
      { responseFormat: "json_object" },
    );

    const oaiModel = buildPiModel(openaiProvider, "deepseek-chat", {});
    const oaiNoTools = jsonOnPayload({ model: "deepseek-chat" }, oaiModel) as
      | Record<string, unknown>
      | undefined;
    expect(oaiNoTools?.["response_format"]).toEqual({ type: "json_object" });
    expect(JSON.stringify(oaiNoTools)).not.toContain("json_schema");

    const oaiWithTools = jsonOnPayload(
      {
        model: "deepseek-chat",
        tools: [{ type: "function", function: { name: "ping" } }],
      },
      oaiModel,
    ) as Record<string, unknown> | undefined;
    expect(oaiWithTools?.["response_format"]).toBeUndefined();

    const gemModel = buildPiModel(googleProvider, "gemini-4-lite", {});
    const gemNoTools = jsonOnPayload({ config: {} }, gemModel) as
      | { config?: Record<string, unknown> }
      | undefined;
    expect(gemNoTools?.config?.["responseMimeType"]).toBe("application/json");

    const gemWithTools = jsonOnPayload(
      { config: { tools: [{ functionDeclarations: [{ name: "ping" }] }] } },
      gemModel,
    ) as { config?: Record<string, unknown> } | undefined;
    expect(gemWithTools?.config?.["responseMimeType"]).toBeUndefined();

    const antModel = buildPiModel(anthropicProvider, "claude-sonnet-4-5", {});
    expect(jsonOnPayload({ model: "claude-sonnet-4-5" }, antModel)).toBeUndefined();

    // 1) Returns stopReason + usage on finish_reason="length"
    const lengthRes = await completeSingleTurnText({
      provider: openaiProvider,
      modelId: "deepseek-chat",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async () =>
        new Response(
          [
            `data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: { role: "assistant", content: '{"a":' }, finish_reason: null }] })}\n\n`,
            `data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: {}, finish_reason: "length" }], usage: { prompt_tokens: 120, completion_tokens: 45, total_tokens: 165 } })}\n\n`,
            "data: [DONE]\n\n",
          ].join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
    });
    expect(lengthRes).toMatchObject({
      text: '{"a":',
      stopReason: "length",
      usage: { inputTokens: 120, outputTokens: 45 },
      responseFormat: "json_object",
      aborted: false,
    });

    // 2) Downgrades 422 once and succeeds; never retries >1 time when both fail with 400
    const bodies422: Array<Record<string, unknown>> = [];
    const downgradeOk = await completeSingleTurnText({
      provider: openaiProvider,
      modelId: "deepseek-chat",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async (_url, init) => {
        bodies422.push(
          JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>,
        );
        if (bodies422.length === 1) {
          return new Response(JSON.stringify({ error: "unsupported" }), {
            status: 422,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(
          [
            `data: ${JSON.stringify({ id: "c2", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: { role: "assistant", content: '{"ok":true}' }, finish_reason: null }] })}\n\n`,
            `data: ${JSON.stringify({ id: "c2", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } })}\n\n`,
            "data: [DONE]\n\n",
          ].join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        );
      },
    });
    expect(bodies422).toHaveLength(2);
    expect(bodies422[0]?.["response_format"]).toEqual({ type: "json_object" });
    expect(bodies422[1]?.["response_format"]).toBeUndefined();
    expect(downgradeOk).toMatchObject({
      text: '{"ok":true}',
      stopReason: "stop",
      responseFormat: "text",
      downgradedResponseFormat: true,
      aborted: false,
    });

    let doubleFailCalls = 0;
    const doubleFail = await completeSingleTurnText({
      provider: openaiProvider,
      modelId: "deepseek-chat",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async () => {
        doubleFailCalls += 1;
        return new Response(JSON.stringify({ error: "still bad" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        });
      },
    });
    expect(doubleFailCalls).toBe(2);
    expect(doubleFail.text).toBeNull();
    expect(doubleFail.downgradedResponseFormat).toBe(true);

    // 3) Does NOT downgrade/retry on HTTP 500
    let serverErrCalls = 0;
    const serverErr = await completeSingleTurnText({
      provider: openaiProvider,
      modelId: "deepseek-chat",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async () => {
        serverErrCalls += 1;
        return new Response("boom", { status: 500 });
      },
    });
    expect(serverErrCalls).toBe(1);
    expect(serverErr.text).toBeNull();

    // 4) Does NOT downgrade/retry deterministic non-format 400 errors (context_length / model_not_found / safety / quota)
    for (const msg of [
      "maximum context length exceeded",
      "model_not_found: bad-model",
      "blocked by safety content_filter",
      "insufficient_quota for billing",
    ]) {
      let calls = 0;
      const nonFormatRes = await completeSingleTurnText({
        provider: openaiProvider,
        modelId: "deepseek-chat",
        systemPrompt: "Return JSON.",
        userPrompt: "Hi",
        responseFormat: "json_object",
        lookupFn,
        fetchImpl: async () => {
          calls += 1;
          return new Response(JSON.stringify({ error: { message: msg } }), {
            status: 400,
            headers: { "Content-Type": "application/json" },
          });
        },
      });
      expect(calls).toBe(1);
      expect(nonFormatRes.text).toBeNull();
    }

    // 5) Includes cached prompt tokens (cacheRead) in usage.inputTokens (parity with turn-runner R3-B3)
    const cachedRes = await completeSingleTurnText({
      provider: openaiProvider,
      modelId: "deepseek-chat",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async () =>
        new Response(
          [
            `data: ${JSON.stringify({ id: "c_cache", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: { role: "assistant", content: '{"ok":true}' }, finish_reason: null }] })}\n\n`,
            `data: ${JSON.stringify({ id: "c_cache", object: "chat.completion.chunk", created: 1, model: "deepseek-chat", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 2000, completion_tokens: 40, total_tokens: 2040, prompt_tokens_details: { cached_tokens: 2000 } } })}\n\n`,
            "data: [DONE]\n\n",
          ].join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
    });
    expect(cachedRes).toMatchObject({
      text: '{"ok":true}',
      usage: { inputTokens: 2000, outputTokens: 40 },
      aborted: false,
    });

    // 6) Reports effective responseFormat="text" for Anthropic where no response_format field is injected
    const antRes = await completeSingleTurnText({
      provider: anthropicProvider,
      modelId: "claude-sonnet-4-5",
      systemPrompt: "Return JSON.",
      userPrompt: "Hi",
      responseFormat: "json_object",
      lookupFn,
      fetchImpl: async () =>
        new Response(
          [
            `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", model: "claude-sonnet-4-5", content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 15, cache_read_input_tokens: 85, output_tokens: 1 } } })}\n\n`,
            `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n\n`,
            `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: '{"ok":true}' } })}\n\n`,
            `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n\n`,
            `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 12 } })}\n\n`,
            `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
          ].join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
    });
    expect(antRes).toMatchObject({
      text: '{"ok":true}',
      responseFormat: "text",
      usage: { inputTokens: 100, outputTokens: 12 },
      aborted: false,
    });
  });

  it("S2: defaults uncataloged maxTokens to 12,288 and keeps it unclamped under an 8,192 soft context budget", async () => {
    expect(DEFAULT_MAX_TOKENS).toBe(12_288);

    const customProvider: ProviderSecretRecord = {
      id: "prov_s2_default",
      name: "Custom Reasoning Endpoint",
      kind: "openai-compatible",
      baseUrl: "https://s2-default.example.test/v1",
      apiKey: "sk-s2-default",
      defaultModel: "custom-longform-rp",
      useOutboundProxy: false,
      isBuiltin: false,
    };

    const model = buildPiModel(customProvider, "custom-longform-rp", {
      contextBudgetTokens: 8_192,
    });
    expect(model.maxTokens).toBe(12_288);
    expect(model.contextWindow).toBeGreaterThanOrEqual(
      Math.max(128_000, 8_192 + 12_288 + 4_096),
    );

    const capturedBodies: Array<Record<string, unknown>> = [];
    const fixture = createInMemoryStoreFixture({
      samplingParams: {
        contextBudgetTokens: 8_192,
      },
    });
    const runner = new TurnRunner({
      store: fixture.store,
      resolveChatProvider: () => ({
        provider: customProvider,
        modelId: "custom-longform-rp",
      }),
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (_url, init) => {
        if (typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        const sse = [
          `data: ${JSON.stringify({ id: "cmpl_s2", object: "chat.completion.chunk", created: 1, model: "custom-longform-rp", choices: [{ index: 0, delta: { role: "assistant", content: "长篇叙事默认回复。" }, finish_reason: null }] })}\n\n`,
          `data: ${JSON.stringify({ id: "cmpl_s2", object: "chat.completion.chunk", created: 1, model: "custom-longform-rp", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\n`,
          "data: [DONE]\n\n",
        ].join("");
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });

    const frames: SseFrame[] = [];
    await runner.runTurn("sess_001", { content: "继续推进今晚的剧情。" }, (f) => {
      frames.push(f);
    });
    expect(frames.some((f) => f.type === "done")).toBe(true);
    expect(capturedBodies).toHaveLength(1);
    const sentMaxTokens =
      capturedBodies[0]!["max_completion_tokens"] ??
      capturedBodies[0]!["max_tokens"];
    expect(sentMaxTokens).toBe(12_288);
  });

  it("A2: reads live reasoningEffort dynamically inside buildProviderOnPayload across Google, Anthropic, and OpenAI", () => {
    let liveEffort: ReasoningEffort | undefined = "auto";
    const onPayload = buildProviderOnPayload(
      { reasoningEffort: "auto" },
      { getEffectiveReasoningEffort: () => liveEffort },
    );

    const googleModel = buildPiModel(
      {
        id: "p_g",
        name: "Google",
        kind: "google",
        baseUrl: "https://generativelanguage.googleapis.com",
        apiKey: "g-key",
        defaultModel: "gemini-2.5-flash",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      "gemini-2.5-flash",
      { reasoningEffort: "auto" },
    );
    const anthropicModel = buildPiModel(
      {
        id: "p_a",
        name: "Anthropic",
        kind: "anthropic",
        baseUrl: "https://api.anthropic.com",
        apiKey: "a-key",
        defaultModel: "claude-haiku-4-5",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      "claude-haiku-4-5",
      { reasoningEffort: "auto" },
    );
    const openaiModel = buildPiModel(
      {
        id: "p_o",
        name: "OpenAI Compat",
        kind: "openai-compatible",
        baseUrl: "https://api.deepseek.com/v1",
        apiKey: "o-key",
        defaultModel: "deepseek-reasoner",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      "deepseek-reasoner",
      { reasoningEffort: "auto" },
    );

    // While liveEffort is "auto", forced-disable markers are stripped
    const gAuto = onPayload(
      { config: { thinkingConfig: { thinkingBudget: 0 } } },
      googleModel,
    ) as { config?: Record<string, unknown> } | undefined;
    expect(gAuto?.config?.["thinkingConfig"]).toBeUndefined();

    const aAuto = onPayload(
      { thinking: { type: "disabled" } },
      anthropicModel,
    ) as Record<string, unknown> | undefined;
    expect(aAuto?.["thinking"]).toBeUndefined();

    const oAuto = onPayload(
      { thinking: { type: "disabled" }, reasoning: { effort: "none" } },
      openaiModel,
    ) as Record<string, unknown> | undefined;
    expect(oAuto?.["thinking"]).toBeUndefined();
    expect(oAuto?.["reasoning"]).toBeUndefined();

    // Once liveEffort flips to "off", the same onPayload callback preserves disabled-thinking markers
    liveEffort = "off";
    const gOff = onPayload(
      { config: { thinkingConfig: { thinkingBudget: 0 } } },
      googleModel,
    );
    expect(gOff).toBeUndefined();

    const aOff = onPayload(
      { thinking: { type: "disabled" } },
      anthropicModel,
    );
    expect(aOff).toBeUndefined();

    const oOff = onPayload(
      { thinking: { type: "disabled" }, reasoning: { effort: "none" } },
      openaiModel,
    );
    expect(oOff).toBeUndefined();
  });

  it("A2: retries once on reasoningEffort=auto length + 0 visible prose over real :memory: SQLite + Google wire payload, trimming failed AssistantMessage and keeping thinkingConfig disabled", async () => {
    const wireBodies: Array<Record<string, unknown>> = [];
    const lookupFn = async () => [{ address: "142.250.190.1", family: 4 as const }];

    const runtime = createServerRuntime({
      devMode: false,
      forceDisableVec: true,
      lookupFn,
      outboundFetchImpl: async (_url, init) => {
        const body =
          typeof init?.body === "string"
            ? (JSON.parse(init.body) as Record<string, unknown>)
            : {};
        wireBodies.push(body);
        if (wireBodies.length === 1) {
          const exhaustedSse = [
            `data: ${JSON.stringify({
              candidates: [
                {
                  content: {
                    role: "model",
                    parts: [{ thought: true, text: "首步思考耗尽配额。" }],
                  },
                  finishReason: "MAX_TOKENS",
                },
              ],
              usageMetadata: {
                promptTokenCount: 150,
                candidatesTokenCount: 0,
                thoughtsTokenCount: 1024,
                totalTokenCount: 1174,
              },
            })}\n\n`,
          ].join("");
          return new Response(exhaustedSse, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }
        const recoveredSse = [
          `data: ${JSON.stringify({
            candidates: [
              {
                content: {
                  role: "model",
                  parts: [{ text: "海雾散开一线，她轻轻推开了百叶窗。" }],
                },
                finishReason: "STOP",
              },
            ],
            usageMetadata: {
              promptTokenCount: 150,
              candidatesTokenCount: 24,
              totalTokenCount: 174,
            },
          })}\n\n`,
        ].join("");
        return new Response(recoveredSse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });

    try {
      const { db, app } = runtime;
      const gProv = await createProvider(
        { db, lookupFn },
        {
          name: "Google Retry Test",
          kind: "google",
          baseUrl: "https://generativelanguage.googleapis.com",
          apiKey: "sk-google-retry",
          defaultModel: "gemini-2.5-flash",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "chat", { providerId: gProv.id, modelId: "gemini-2.5-flash" });

      const character = createCharacter(
        { db },
        v.parse(CreateCharacterInputSchema, {
          name: "林暮零",
          description: "雾港天文台观测员。",
          firstMes: "雨声停了。",
        }),
      );
      const created = createSession(db, {
        characterId: character.id,
        title: "空正文自愈端到端",
        greetingIndex: 0,
        samplingParams: {
          reasoningEffort: "auto",
          maxTokens: 1024,
        },
      });
      const sessionId = created.session.id;

      const res = await app.request(`/api/sessions/${sessionId}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "拉开窗帘看看外面。" }),
      });
      expect(res.status).toBe(200);
      const rawSse = await res.text();
      const { frames } = parseSseTranscript(rawSse);

      expect(wireBodies).toHaveLength(2);

      // Call 1 ("auto"): forced-disable thinkingConfig was stripped
      const genCfg1 = wireBodies[0]!["generationConfig"] as Record<string, unknown>;
      expect("thinkingConfig" in genCfg1).toBe(false);

      // Call 2 (retry with liveReasoningEffort="off"): thinkingConfig disabled is preserved AND last message is still user
      const genCfg2 = wireBodies[1]!["generationConfig"] as Record<string, unknown>;
      expect(genCfg2["thinkingConfig"]).toEqual({ thinkingBudget: 0 });
      const contents2 = wireBodies[1]!["contents"] as Array<{ role: string }>;
      expect(contents2.at(-1)?.role).toBe("user");

      const doneFrame = frames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(doneFrame?.finishReason).toBe("stop");
      expect(doneFrame?.emptyReason).toBeUndefined();

      // Strictly 1 assistant node persisted for the turn (greeting + user + 1 assistant = 3)
      const detail = getSessionDetail(db, sessionId);
      expect(detail.ancestry).toHaveLength(3);
      const savedAssistant = detail.ancestry.at(-1)!;
      expect(savedAssistant.role).toBe("assistant");
      expect(savedAssistant.content).toBe("海雾散开一线，她轻轻推开了百叶窗。");
      expect(savedAssistant.metadata.thinking).toContain("首步思考耗尽配额。");
      expect(savedAssistant.metadata.finishReason).toBe("stop");
      expect(savedAssistant.metadata.emptyReason).toBeUndefined();
    } finally {
      await runtime.shutdown(1_000);
    }
  });

  it("A2: forwards sessionId & cacheRetention='short', resets inline <think> splitter on retry, supports swipe retry, never retries after >=1 visible delta or when reasoningEffort='off' or on continue/impersonate", async () => {
    const runtime = createServerRuntime({ devMode: true, forceDisableVec: true });
    try {
      const { db } = runtime;
      const character = createCharacter(
        { db },
        v.parse(CreateCharacterInputSchema, {
          name: "白井雾",
          firstMes: "请坐。",
        }),
      );
      const created = createSession(db, {
        characterId: character.id,
        title: "缓存亲和与重试边界",
        greetingIndex: 0,
        samplingParams: { reasoningEffort: "auto" },
      });
      const sessionId = created.session.id;

      const sqliteStore: RuntimeSessionStore = {
        getSessionDetail: (sid) => getSessionDetail(db, sid),
        getCharacterById: () => character,
        getPersonaById: () => null,
        appendUserNode: (sid, parentId, content) =>
          appendUserNode(db, sid, parentId, content),
        appendAssistantNode: (sid, parentId, content, metadata, greetingIndex) =>
          appendAssistantNode(db, sid, parentId, content, metadata, greetingIndex),
        appendToAssistantNode: (sid, nodeId, deltaText) => {
          const current = getSessionDetail(db, sid).ancestry.find(
            (n) => n.id === nodeId,
          )!;
          return { ...current, content: current.content + deltaText };
        },
      };

      const makeRunner = (streamFnOverride: StreamFn) =>
        new TurnRunner({
          store: sqliteStore,
          resolveChatProvider: () => ({
            provider: FAUX_PROVIDER_RECORD,
            modelId: FAUX_CHAT_MODEL,
          }),
          streamFnOverride,
        });

      const makeTextStream = (
        text: string,
        stopReason: "stop" | "length",
      ) => {
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: text.length > 0 ? [{ type: "text", text }] : [],
          api: "openai-completions",
          provider: "faux",
          model: FAUX_CHAT_MODEL,
          usage: {
            input: 80,
            output: stopReason === "length" ? 512 : 20,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: stopReason === "length" ? 592 : 100,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason,
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "start", partial: msg });
          if (text.length > 0) {
            stream.push({ type: "text_start", contentIndex: 0, partial: msg });
            stream.push({
              type: "text_delta",
              contentIndex: 0,
              delta: text,
              partial: msg,
            });
            stream.push({
              type: "text_end",
              contentIndex: 0,
              content: text,
              partial: msg,
            });
          }
          stream.push({ type: "done", reason: stopReason, message: msg });
          stream.end();
        });
        return stream;
      };

      // 1) Inline unclosed <think> truncated at length -> retries once, resets splitter, forwards sessionId & cacheRetention
      const seenCalls: Array<{
        sessionId?: string;
        cacheRetention?: string;
        lastRole?: string;
        reasoning?: string;
      }> = [];
      const inlineRetryRunner = makeRunner((_model, ctx, opts) => {
        seenCalls.push({
          sessionId: opts?.sessionId,
          cacheRetention: opts?.cacheRetention,
          lastRole: ctx.messages.at(-1)?.role,
          reasoning: opts?.reasoning,
        });
        if (seenCalls.length === 1) {
          return makeTextStream("<think>未闭合的内联思考直到上限", "length");
        }
        return makeTextStream("补发后的清晰可见正文。", "stop");
      });
      const retryFrames: SseFrame[] = [];
      await inlineRetryRunner.runTurn(
        sessionId,
        { content: "第一问" },
        (f) => retryFrames.push(f),
      );
      expect(seenCalls).toHaveLength(2);
      expect(seenCalls[0]).toEqual({
        sessionId,
        cacheRetention: "short",
        lastRole: "user",
        reasoning: undefined,
      });
      expect(seenCalls[1]).toEqual({
        sessionId,
        cacheRetention: "short",
        lastRole: "user",
        reasoning: undefined,
      });
      const emittedDeltas = retryFrames
        .filter((f): f is Extract<SseFrame, { type: "delta" }> => f.type === "delta")
        .map((f) => f.delta)
        .join("");
      expect(emittedDeltas).toBe("补发后的清晰可见正文。");
      const a1 = getSessionDetail(db, sessionId).ancestry.at(-1)!;
      expect(a1.content).toBe("补发后的清晰可见正文。");
      expect(a1.metadata.thinking).toContain("未闭合的内联思考直到上限");

      // 2) >= 1 visible prose delta emitted before length -> MUST NOT retry
      let partialCalls = 0;
      const partialRunner = makeRunner((_model, _ctx, opts) => {
        partialCalls += 1;
        expect(opts?.sessionId).toBe(sessionId);
        expect(opts?.cacheRetention).toBe("short");
        return makeTextStream("已经吐出的半句可见正文", "length");
      });
      await partialRunner.runTurn(
        sessionId,
        { content: "第二问" },
        () => undefined,
      );
      expect(partialCalls).toBe(1);
      const a2 = getSessionDetail(db, sessionId).ancestry.at(-1)!;
      expect(a2.content).toBe("已经吐出的半句可见正文");
      expect(a2.metadata.finishReason).toBe("length");

      // 3) Double length + 0 prose -> capped at 2 calls, persists single diagnostic node preserving step-1 thinking
      let doubleExhaustCalls = 0;
      const swipeDoubleRunner = makeRunner((_model, ctx) => {
        doubleExhaustCalls += 1;
        expect(ctx.messages.at(-1)?.role).toBe("user");
        return makeTextStream(
          doubleExhaustCalls === 1 ? "<think>首步思考保留" : "",
          "length",
        );
      });
      const swipeFrames: SseFrame[] = [];
      await swipeDoubleRunner.runSwipe(
        sessionId,
        { targetNodeId: a2.id },
        (f) => swipeFrames.push(f),
      );
      expect(doubleExhaustCalls).toBe(2);
      const swipeDone = swipeFrames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(swipeDone?.emptyReason).toBe("reasoning_exhausted");
      const swipeDiag = getSessionDetail(db, sessionId).ancestry.at(-1)!;
      expect(swipeDiag.content).toBe("");
      expect(swipeDiag.metadata.thinking).toContain("首步思考保留");

      // 4) continue and impersonate NEVER retry on length + 0 prose, and still forward sessionId & cacheRetention
      let contCalls = 0;
      const contRunner = makeRunner((_model, _ctx, opts) => {
        contCalls += 1;
        expect(opts?.sessionId).toBe(sessionId);
        expect(opts?.cacheRetention).toBe("short");
        return makeTextStream("<think>续写思考耗尽", "length");
      });
      await contRunner.runContinue(
        sessionId,
        { targetNodeId: a1.id },
        () => undefined,
      );
      expect(contCalls).toBe(1);

      let impCalls = 0;
      const impRunner = makeRunner((_model, _ctx, opts) => {
        impCalls += 1;
        expect(opts?.sessionId).toBe(sessionId);
        expect(opts?.cacheRetention).toBe("short");
        return makeTextStream("<think>代写思考耗尽", "length");
      });
      await impRunner.runImpersonate(sessionId, { draftHint: "" }, () => undefined);
      expect(impCalls).toBe(1);

      // 5) reasoningEffort === "off" NEVER retries on length + 0 prose
      const offSession = createSession(db, {
        characterId: character.id,
        title: "关闭思考不重试",
        greetingIndex: 0,
        samplingParams: { reasoningEffort: "off" },
      });
      let offCalls = 0;
      const offRunner = makeRunner((_model, _ctx, opts) => {
        offCalls += 1;
        expect(opts?.sessionId).toBe(offSession.session.id);
        expect(opts?.cacheRetention).toBe("short");
        return makeTextStream("", "length");
      });
      await offRunner.runTurn(
        offSession.session.id,
        { content: "直接作答" },
        () => undefined,
      );
      expect(offCalls).toBe(1);
    } finally {
      await runtime.shutdown(1_000);
    }
  });

  it("A2 review fix #1: disables Anthropic message-threads beta on api.anthropic.com while preserving ephemeral prompt caching", async () => {
    const capturedHeaders: Headers[] = [];
    const capturedBodies: Array<Record<string, unknown>> = [];
    const lookupFn = async () => [{ address: "160.79.104.10", family: 4 as const }];

    const runtime = createServerRuntime({
      devMode: false,
      forceDisableVec: true,
      lookupFn,
      outboundFetchImpl: async (_url, init) => {
        capturedHeaders.push(new Headers(init?.headers));
        capturedBodies.push(
          typeof init?.body === "string"
            ? (JSON.parse(init.body) as Record<string, unknown>)
            : {},
        );
        const sse = [
          `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "msg_a2", type: "message", role: "assistant", content: [], model: "claude-haiku-4-5", stop_reason: null, stop_sequence: null, usage: { input_tokens: 40, output_tokens: 0 } } })}\n\n`,
          `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n\n`,
          `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: " Anthropic 正常回应。" } })}\n\n`,
          `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n\n`,
          `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 12 } })}\n\n`,
          `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
        ].join("");
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      },
    });

    try {
      const { db, app } = runtime;
      const antProv = await createProvider(
        { db, lookupFn },
        {
          name: "Anthropic Official",
          kind: "anthropic",
          baseUrl: "https://api.anthropic.com",
          apiKey: "sk-ant-test",
          defaultModel: "claude-haiku-4-5",
          useOutboundProxy: false,
        },
      );
      bindSlot(db, "chat", { providerId: antProv.id, modelId: "claude-haiku-4-5" });
      const character = createCharacter(
        { db },
        v.parse(CreateCharacterInputSchema, {
          name: "林暮零",
          description: "雾港天文台观测员。",
          firstMes: "你好。",
        }),
      );
      const created = createSession(db, {
        characterId: character.id,
        title: "Anthropic 无 threads beta",
        greetingIndex: 0,
      });

      const res = await app.request(`/api/sessions/${created.session.id}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "测试缓存与请求头。" }),
      });
      expect(res.status).toBe(200);
      const { frames } = parseSseTranscript(await res.text());
      expect(frames.some((f) => f.type === "done")).toBe(true);

      expect(capturedBodies).toHaveLength(1);
      const betaHeader = capturedHeaders[0]?.get("anthropic-beta") ?? "";
      expect(betaHeader).not.toContain("message-threads");
      expect("thread" in capturedBodies[0]!).toBe(false);
      // Ephemeral prompt caching driven by cacheRetention: "short" stays active
      expect(JSON.stringify(capturedBodies[0])).toContain('"ephemeral"');
    } finally {
      await runtime.shutdown(1_000);
    }
  });

  it("A2 review fix #2 & #5: degrades Step-2 error/timeout to reasoning_exhausted diagnostic node (preserving Step-1 thinking, zero orphan user node, masked stderr), honors explicit high->off transition, token accounting, empty stop, abort, and truncated toolCall guard", async () => {
    const stderrChunks: string[] = [];
    const stderrSpy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((chunk) => {
        stderrChunks.push(
          typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
        );
        return true;
      });

    const runtime = createServerRuntime({ devMode: true, forceDisableVec: true });
    try {
      const { db } = runtime;
      const character = createCharacter(
        { db },
        v.parse(CreateCharacterInputSchema, {
          name: "白井雾",
          firstMes: "夜风微凉。",
        }),
      );
      const sqliteStore: RuntimeSessionStore = {
        getSessionDetail: (sid) => getSessionDetail(db, sid),
        getCharacterById: () => character,
        getPersonaById: () => null,
        appendUserNode: (sid, parentId, content) =>
          appendUserNode(db, sid, parentId, content),
        appendAssistantNode: (sid, parentId, content, metadata, greetingIndex) =>
          appendAssistantNode(db, sid, parentId, content, metadata, greetingIndex),
        appendToAssistantNode: (sid, nodeId, deltaText) => {
          const current = getSessionDetail(db, sid).ancestry.find(
            (n) => n.id === nodeId,
          )!;
          return { ...current, content: current.content + deltaText };
        },
      };

      const makeThinkingExhaustStream = (thinking: string, input = 120, output = 600) => {
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: [{ type: "thinking", thinking }],
          api: "openai-completions",
          provider: "faux",
          model: FAUX_CHAT_MODEL,
          usage: {
            input,
            output,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: input + output,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason: "length",
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "thinking_start", contentIndex: 0, partial: msg });
          stream.push({ type: "thinking_delta", contentIndex: 0, delta: thinking, partial: msg });
          stream.push({ type: "thinking_end", contentIndex: 0, content: thinking, partial: msg });
          stream.push({ type: "done", reason: "length", message: msg });
          stream.end();
        });
        return stream;
      };

      const makeErrorStream = (errorMessage: string) => {
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: [],
          api: "openai-completions",
          provider: "faux",
          model: FAUX_CHAT_MODEL,
          usage: {
            input: 0,
            output: 0,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: 0,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason: "error",
          errorMessage,
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "error", reason: "error", error: msg });
          stream.end();
        });
        return stream;
      };

      const makeOkStream = (text: string, input = 130, output = 40) => {
        const stream = createAssistantMessageEventStream();
        const msg: AssistantMessage = {
          role: "assistant",
          content: text.length > 0 ? [{ type: "text", text }] : [],
          api: "openai-completions",
          provider: "faux",
          model: FAUX_CHAT_MODEL,
          usage: {
            input,
            output,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: input + output,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason: "stop",
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "start", partial: msg });
          if (text.length > 0) {
            stream.push({ type: "text_start", contentIndex: 0, partial: msg });
            stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial: msg });
            stream.push({ type: "text_end", contentIndex: 0, content: text, partial: msg });
          }
          stream.push({ type: "done", reason: "stop", message: msg });
          stream.end();
        });
        return stream;
      };

      // 1) Step 2 upstream HTTP 400 (e.g. gemini-2.5-pro thinkingBudget: 0) -> degrades to reasoning_exhausted diagnostic node
      const sErr = createSession(db, {
        characterId: character.id,
        title: "补发报错降级",
        greetingIndex: 0,
        samplingParams: { reasoningEffort: "auto" },
      });
      let errStep = 0;
      const errRunner = new TurnRunner({
        store: sqliteStore,
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamFnOverride: () => {
          errStep += 1;
          return errStep === 1
            ? makeThinkingExhaustStream("首步思考必须保留。")
            : makeErrorStream("Budget 0 is invalid for sk-retry-secret-777");
        },
      });
      const errFrames: SseFrame[] = [];
      await errRunner.runTurn(sErr.session.id, { content: "试探追问" }, (f) => errFrames.push(f));
      expect(errStep).toBe(2);
      expect(errFrames.some((f) => f.type === "error")).toBe(false);
      const errDone = errFrames.find((f): f is Extract<SseFrame, { type: "done" }> => f.type === "done");
      expect(errDone?.finishReason).toBe("length");
      expect(errDone?.emptyReason).toBe("reasoning_exhausted");
      const errDetail = getSessionDetail(db, sErr.session.id);
      expect(errDetail.ancestry).toHaveLength(3); // greeting + user + diagnostic assistant (zero orphan user node)
      expect(errDetail.ancestry.at(-1)?.role).toBe("assistant");
      expect(errDetail.ancestry.at(-1)?.metadata.thinking).toContain("首步思考必须保留。");
      expect(errDetail.ancestry.at(-1)?.metadata.emptyReason).toBe("reasoning_exhausted");

      // Same graceful degradation on swipe Step-2 timeout
      let timeoutStep = 0;
      const timeoutRunner = new TurnRunner({
        store: sqliteStore,
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamIdleTimeoutMs: 40,
        abortForceDetachMs: 20,
        streamFnOverride: () => {
          timeoutStep += 1;
          if (timeoutStep === 1) {
            return makeThinkingExhaustStream("重掷首步思考保留。");
          }
          // Hang silently so idle timeout triggers on Step 2
          return createAssistantMessageEventStream();
        },
      });
      const timeoutFrames: SseFrame[] = [];
      await timeoutRunner.runSwipe(
        sErr.session.id,
        { targetNodeId: errDetail.ancestry.at(-1)!.id },
        (f) => timeoutFrames.push(f),
      );
      expect(timeoutStep).toBe(2);
      expect(timeoutFrames.some((f) => f.type === "error")).toBe(false);
      const timeoutDone = timeoutFrames.find((f): f is Extract<SseFrame, { type: "done" }> => f.type === "done");
      expect(timeoutDone?.finishReason).toBe("length");
      expect(timeoutDone?.emptyReason).toBe("reasoning_exhausted");
      expect(getSessionDetail(db, sErr.session.id).ancestry.at(-1)?.metadata.thinking).toContain(
        "重掷首步思考保留。",
      );

      const logs = stderrChunks.join("");
      expect(logs).toContain('"reason":"upstream_error"');
      expect(logs).toContain('"reason":"timeout"');
      expect(logs).not.toContain("sk-retry-secret-777");

      // 2) Explicit reasoningEffort: "high" -> Step 1 sends reasoning="high", Step 2 transitions to undefined + 2-step token accounting
      const sHigh = createSession(db, {
        characterId: character.id,
        title: "显式 high 切换 off",
        greetingIndex: 0,
        samplingParams: { reasoningEffort: "high" },
      });
      const highReasonings: Array<string | undefined> = [];
      const highRunner = new TurnRunner({
        store: sqliteStore,
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamFnOverride: (_model, ctx, opts) => {
          highReasonings.push(opts?.reasoning);
          expect(ctx.messages.at(-1)?.role).toBe("user");
          return highReasonings.length === 1
            ? makeThinkingExhaustStream("高强度思考。", 120, 600)
            : makeOkStream("切换关闭思考后成功输出。", 130, 40);
        },
      });
      await highRunner.runTurn(sHigh.session.id, { content: "深入推理" }, () => undefined);
      expect(highReasonings).toEqual(["high", undefined]);
      const highNode = getSessionDetail(db, sHigh.session.id).ancestry.at(-1)!;
      expect(highNode.content).toBe("切换关闭思考后成功输出。");
      expect(highNode.metadata.promptTokens).toBe(250);
      expect(highNode.metadata.completionTokens).toBe(640);
      expect(highNode.metadata.estimatedPromptTokens).toBeNull();

      // 3) Step 1 length + thinking -> Step 2 stop with 0 prose -> empty_completion diagnostic node keeps Step-1 thinking
      let emptyStopStep = 0;
      const emptyStopRunner = new TurnRunner({
        store: sqliteStore,
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamFnOverride: () => {
          emptyStopStep += 1;
          return emptyStopStep === 1
            ? makeThinkingExhaustStream("空停止前的思考。")
            : makeOkStream("");
        },
      });
      const emptyStopFrames: SseFrame[] = [];
      await emptyStopRunner.runTurn(sHigh.session.id, { content: "再次追问" }, (f) =>
        emptyStopFrames.push(f),
      );
      expect(emptyStopStep).toBe(2);
      const emptyStopDone = emptyStopFrames.find(
        (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
      );
      expect(emptyStopDone?.finishReason).toBe("stop");
      expect(emptyStopDone?.emptyReason).toBe("empty_completion");
      const emptyStopNode = getSessionDetail(db, sHigh.session.id).ancestry.at(-1)!;
      expect(emptyStopNode.metadata.thinking).toContain("空停止前的思考。");

      // 4) Step 2 explicit user abort MUST NOT be masked as reasoning_exhausted
      const abortCtrl = new AbortController();
      let abortStep = 0;
      const abortRunner = new TurnRunner({
        store: sqliteStore,
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamFnOverride: () => {
          abortStep += 1;
          if (abortStep === 1) {
            return makeThinkingExhaustStream("中止前思考。");
          }
          const stream = createAssistantMessageEventStream();
          queueMicrotask(() => {
            abortCtrl.abort(new Error("user stopped"));
            stream.push({
              type: "error",
              reason: "aborted",
              error: {
                role: "assistant",
                content: [],
                api: "openai-completions",
                provider: "faux",
                model: FAUX_CHAT_MODEL,
                usage: {
                  input: 0,
                  output: 0,
                  cacheRead: 0,
                  cacheWrite: 0,
                  totalTokens: 0,
                  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
                },
                stopReason: "aborted",
                timestamp: Date.now(),
              },
            });
            stream.end();
          });
          return stream;
        },
      });
      const abortFrames: SseFrame[] = [];
      await abortRunner.runTurn(
        sHigh.session.id,
        { content: "中途取消" },
        (f) => abortFrames.push(f),
        abortCtrl.signal,
      );
      expect(abortStep).toBe(2);
      const abortDone = abortFrames.find((f): f is Extract<SseFrame, { type: "done" }> => f.type === "done");
      expect(abortDone?.finishReason).toBe("aborted");

      // 5) Truncated toolCall at length populates toolResults -> skips empty-prose slice(-1) so toolResult stays intact
      const dummyTool: AgentTool<any> = {
        name: "noop_tool",
        label: "noop",
        description: "noop",
        parameters: { type: "object", properties: {} } as any,
        execute: async () => ({ content: [{ type: "text", text: "ok" }], details: undefined }),
      };
      const toolRolesSeen: string[][] = [];
      const toolRunner = new TurnRunner({
        store: sqliteStore,
        tools: [dummyTool],
        resolveChatProvider: () => ({ provider: FAUX_PROVIDER_RECORD, modelId: FAUX_CHAT_MODEL }),
        streamFnOverride: (_model, ctx) => {
          toolRolesSeen.push(ctx.messages.map((m) => m.role));
          if (toolRolesSeen.length === 1) {
            const stream = createAssistantMessageEventStream();
            const msg: AssistantMessage = {
              role: "assistant",
              content: [{ type: "toolCall", id: "tc_1", name: "noop_tool", arguments: {} }],
              api: "openai-completions",
              provider: "faux",
              model: FAUX_CHAT_MODEL,
              usage: {
                input: 90,
                output: 120,
                cacheRead: 0,
                cacheWrite: 0,
                totalTokens: 210,
                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
              },
              stopReason: "length",
              timestamp: Date.now(),
            };
            queueMicrotask(() => {
              stream.push({ type: "start", partial: msg });
              stream.push({ type: "done", reason: "length", message: msg });
              stream.end();
            });
            return stream;
          }
          return makeOkStream("工具失败后继续回答。");
        },
      });
      await toolRunner.runTurn(sHigh.session.id, { content: "调用工具" }, () => undefined);
      expect(toolRolesSeen).toHaveLength(2);
      // pi-agent-core appends toolResult after truncated toolCall; empty-prose retry must NOT slice it off!
      expect(toolRolesSeen[1]?.at(-1)).toBe("toolResult");
    } finally {
      stderrSpy.mockRestore();
      await runtime.shutdown(1_000);
    }
  });

  it("A2 review fix #3: strips all openai-completions forced-disable reasoning flags in auto mode and preserves them when flipped to off", () => {
    let liveEffort: ReasoningEffort | undefined = "auto";
    const onPayload = buildProviderOnPayload(
      { reasoningEffort: "auto" },
      { getEffectiveReasoningEffort: () => liveEffort },
    );
    const model = buildPiModel(
      {
        id: "p_compat",
        name: "Compat",
        kind: "openai-compatible",
        baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        apiKey: "sk-qwen",
        defaultModel: "qwen-max",
        useOutboundProxy: false,
        isBuiltin: false,
      },
      "qwen-max",
      { reasoningEffort: "auto" },
    );

    const autoPayload = {
      reasoning_effort: "none",
      enable_thinking: false,
      thinking: "none",
      reasoning: { enabled: false },
      chat_template_kwargs: { enable_thinking: false, preserve_thinking: true },
    };
    const stripped = onPayload(autoPayload, model) as Record<string, unknown>;
    expect(stripped["reasoning_effort"]).toBeUndefined();
    expect(stripped["enable_thinking"]).toBeUndefined();
    expect(stripped["thinking"]).toBeUndefined();
    expect(stripped["reasoning"]).toBeUndefined();
    expect(stripped["chat_template_kwargs"]).toEqual({ preserve_thinking: true });
    // Caller object must not be mutated in place
    expect(autoPayload.chat_template_kwargs.enable_thinking).toBe(false);

    // Solo enable_thinking: false removes chat_template_kwargs entirely
    const soloKwargs = onPayload(
      { chat_template_kwargs: { enable_thinking: false } },
      model,
    ) as Record<string, unknown>;
    expect("chat_template_kwargs" in soloKwargs).toBe(false);

    // Flipped to "off": preserves every forced-disable flag verbatim
    liveEffort = "off";
    expect(onPayload(autoPayload, model)).toBeUndefined();
  });

  it("retries once with thinkingLevel=off on thinking-only false-stop (stopReason='stop', 0 visible prose), skips retry on pure empty stop, and preserves original stopReason on Step-2 failure", async () => {
    const makeThinkingOnlyStopStream = (thinking: string): StreamFn => (model) => {
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: thinking ? [{ type: "thinking", thinking }] : [],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 120,
          output: thinking ? 500 : 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: thinking ? 620 : 120,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial: msg });
        if (thinking) {
          stream.push({ type: "thinking_start", contentIndex: 0, partial: msg });
          stream.push({
            type: "thinking_delta",
            contentIndex: 0,
            delta: thinking,
            partial: msg,
          });
          stream.push({
            type: "thinking_end",
            contentIndex: 0,
            content: thinking,
            partial: msg,
          });
        }
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      });
      return stream;
    };

    const makeTextStopStream = (text: string): StreamFn => (model) => {
      const stream = createAssistantMessageEventStream();
      const msg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 120,
          output: 40,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 160,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: Date.now(),
      };
      queueMicrotask(() => {
        stream.push({ type: "start", partial: msg });
        stream.push({ type: "text_start", contentIndex: 0, partial: msg });
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: text,
          partial: msg,
        });
        stream.push({
          type: "text_end",
          contentIndex: 0,
          content: text,
          partial: msg,
        });
        stream.push({ type: "done", reason: "stop", message: msg });
        stream.end();
      });
      return stream;
    };

    // Case A: Step 1 stop + thinking + 0 visible prose -> retries once with thinking disabled & recovers prose
    const fixA = createInMemoryStoreFixture();
    let stepA = 0;
    const seenReasoningA: Array<unknown> = [];
    const runnerA = new TurnRunner({
      store: fixA.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: (model, context, options) => {
        stepA += 1;
        seenReasoningA.push(options?.reasoning);
        return stepA === 1
          ? makeThinkingOnlyStopStream("Planning authentic dialogue without emitting prose.")(model, context, options)
          : makeTextStopStream("周明澈微微颔首，把热好的海盐卷推过吧台。")(model, context, options);
      },
    });
    const framesA: SseFrame[] = [];
    await runnerA.runTurn("sess_001", { content: "点头。" }, (f) => framesA.push(f));
    expect(stepA).toBe(2);
    expect(seenReasoningA[1]).toBeUndefined();
    const doneA = framesA.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(doneA?.finishReason).toBe("stop");
    expect(doneA?.emptyReason).toBeUndefined();
    expect(fixA.nodes.get(doneA!.assistantNodeId)?.content).toContain("周明澈微微颔首");

    // Case B: Pure empty stop (0 thinking + 0 visible prose) MUST NOT waste a retry
    const fixB = createInMemoryStoreFixture();
    let stepB = 0;
    const runnerB = new TurnRunner({
      store: fixB.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: (model, context, options) => {
        stepB += 1;
        return makeThinkingOnlyStopStream("")(model, context, options);
      },
    });
    const framesB: SseFrame[] = [];
    await runnerB.runTurn("sess_001", { content: "点头。" }, (f) => framesB.push(f));
    expect(stepB).toBe(1);
    const doneB = framesB.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(doneB?.emptyReason).toBe("empty_completion");

    // Case C: Step 1 thinking-only false-stop -> Step 2 upstream error -> falls back preserving stop/empty_completion & Step-1 thinking
    const fixC = createInMemoryStoreFixture();
    let stepC = 0;
    const runnerC = new TurnRunner({
      store: fixC.store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: (model, context, options) => {
        stepC += 1;
        if (stepC === 1) {
          return makeThinkingOnlyStopStream("Step-1 internal reasoning.")(model, context, options);
        }
        const stream = createAssistantMessageEventStream();
        const errMsg: AssistantMessage = {
          role: "assistant",
          content: [],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: createZeroUsage(),
          stopReason: "error",
          errorMessage: "upstream 502",
          timestamp: Date.now(),
        };
        queueMicrotask(() => {
          stream.push({ type: "error", reason: "error", error: errMsg });
          stream.end();
        });
        return stream;
      },
    });
    const framesC: SseFrame[] = [];
    await runnerC.runTurn("sess_001", { content: "点头。" }, (f) => framesC.push(f));
    expect(stepC).toBe(2);
    const doneC = framesC.find(
      (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
    );
    expect(doneC?.finishReason).toBe("stop");
    expect(doneC?.emptyReason).toBe("empty_completion");
    expect(fixC.nodes.get(doneC!.assistantNodeId)?.metadata.thinking).toContain(
      "Step-1 internal reasoning.",
    );
  });

  describe("sanitized structured error & abort logging on main turns", () => {
    const withDelete = (
      fix: ReturnType<typeof createInMemoryStoreFixture>,
    ): RuntimeSessionStore => ({
      ...fix.store,
      deleteMessageNode: (_sid, nodeId, opts) => {
        fix.nodes.delete(nodeId);
        if (opts?.restoreActiveLeafId !== undefined) {
          (fix.session as { activeLeafId: string | null }).activeLeafId =
            opts.restoreActiveLeafId;
        }
      },
    });

    it("emits redacted warning JSON on upstream stream errors without leaking API keys, Bearer tokens, or query keys", async () => {
      const fix = createInMemoryStoreFixture();
      const secretKey = "plx-demo-key-998877665544";
      const skSample = "sk-demo-123456";
      const stderrChunks: string[] = [];
      const writeSpy = vi
        .spyOn(process.stderr, "write")
        .mockImplementation(((chunk: string | Uint8Array) => {
          stderrChunks.push(
            typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
          );
          return true;
        }) as typeof process.stderr.write);

      try {
        const runner = new TurnRunner({
          store: withDelete(fix),
          resolveChatProvider: () => ({
            provider: {
              ...FAUX_PROVIDER_RECORD,
              id: "prov_g1_remote",
              kind: "openai-compatible",
              apiKey: secretKey,
              defaultModel: "gemini-4-flash",
            },
            modelId: "gemini-4-flash",
          }),
          streamFnOverride: (model) => {
            const stream = createAssistantMessageEventStream();
            const errMsg: AssistantMessage = {
              role: "assistant",
              content: [],
              api: model.api,
              provider: model.provider,
              model: model.id,
              usage: createZeroUsage(),
              stopReason: "error",
              errorMessage: `503 upstream failed for ${secretKey} ${skSample} Authorization: Bearer tok-abcdef123456 url=https://proxy.invalid/v1?key=demoQuerySecret12345`,
              timestamp: Date.now(),
            };
            queueMicrotask(() => {
              stream.push({ type: "error", reason: "error", error: errMsg });
              stream.end();
            });
            return stream;
          },
        });

        const frames: SseFrame[] = [];
        await runner.runTurn("sess_001", { content: "测试错误日志。" }, (f) =>
          frames.push(f),
        );
        expect(frames.some((f) => f.type === "error")).toBe(true);

        const joined = stderrChunks.join("");
        expect(joined).not.toContain(secretKey);
        expect(joined).not.toContain(skSample);
        expect(joined).not.toContain("tok-abcdef123456");
        expect(joined).not.toContain("demoQuerySecret12345");

        const line = stderrChunks.find(
          (c) => c.includes('"component":"turn-runner"') && c.includes('"operation":"stream_outcome"'),
        );
        expect(line).toBeDefined();
        const jsonPart = line!.slice(line!.indexOf("{"));
        const parsed = JSON.parse(jsonPart) as Record<string, unknown>;
        expect(parsed["outcome"]).toBe("upstream_error");
        expect(parsed["errorCode"]).toBe("UPSTREAM_STREAM_ERROR");
        expect(parsed["mode"]).toBe("turn");
        expect(parsed["modelId"]).toBe("gemini-4-flash");
        expect(parsed["userNodeRolledBack"]).toBe(true);
        expect(parsed["partialPersisted"]).toBe(false);
        expect(typeof parsed["elapsedMs"]).toBe("number");
      } finally {
        writeSpy.mockRestore();
      }
    });

    it("logs client aborts and compile errors with rollback status", async () => {
      const fixAbort = createInMemoryStoreFixture();
      const stderrChunks: string[] = [];
      const writeSpy = vi
        .spyOn(process.stderr, "write")
        .mockImplementation(((chunk: string | Uint8Array) => {
          stderrChunks.push(
            typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
          );
          return true;
        }) as typeof process.stderr.write);

      try {
        const abortController = new AbortController();
        const runnerAbort = new TurnRunner({
          store: withDelete(fixAbort),
          resolveChatProvider: () => ({
            provider: FAUX_PROVIDER_RECORD,
            modelId: FAUX_CHAT_MODEL,
          }),
          streamFnOverride: (model) => {
            const stream = createAssistantMessageEventStream();
            queueMicrotask(() => {
              abortController.abort();
              stream.push({
                type: "error",
                reason: "aborted",
                error: {
                  role: "assistant",
                  content: [],
                  api: model.api,
                  provider: model.provider,
                  model: model.id,
                  usage: createZeroUsage(),
                  stopReason: "aborted",
                  timestamp: Date.now(),
                },
              });
              stream.end();
            });
            return stream;
          },
        });
        await runnerAbort.runTurn(
          "sess_001",
          { content: "中途取消。" },
          () => undefined,
          abortController.signal,
        );

        const abortLine = stderrChunks.find((c) => c.includes('"outcome":"aborted"'));
        expect(abortLine).toBeDefined();
        const abortParsed = JSON.parse(abortLine!.slice(abortLine!.indexOf("{"))) as Record<string, unknown>;
        expect(abortParsed["abortedByClient"]).toBe(true);
        expect(abortParsed["userNodeRolledBack"]).toBe(true);

        stderrChunks.length = 0;
        const fixCompile = createInMemoryStoreFixture();
        const runnerCompile = new TurnRunner({
          store: withDelete(fixCompile),
          resolveChatProvider: () => ({
            provider: {
              ...FAUX_PROVIDER_RECORD,
              apiKey: "plx-compile-demo-112233",
            },
            modelId: FAUX_CHAT_MODEL,
          }),
          promptCompiler: () => {
            throw new Error("boom with plx-compile-demo-112233");
          },
        });
        await runnerCompile.runTurn(
          "sess_001",
          { content: "编译失败。" },
          () => undefined,
        );
        expect(stderrChunks.join("")).not.toContain("plx-compile-demo-112233");
        const compileLine = stderrChunks.find((c) =>
          c.includes('"outcome":"compile_error"'),
        );
        expect(compileLine).toBeDefined();
        const compileParsed = JSON.parse(
          compileLine!.slice(compileLine!.indexOf("{")),
        ) as Record<string, unknown>;
        expect(compileParsed["userNodeRolledBack"]).toBe(true);

        // Review #1 P1-#2: redacts proxy URL userinfo, Basic/Token auth, JSON-quoted keys, access_token & URL-encoded apiKey
        const specialApiKey = "plx+demo/key=42";
        const encodedApiKey = encodeURIComponent(specialApiKey);
        const secretPayloads = [
          "connect ECONNREFUSED http://alice:proxyPassDemo99@127.0.0.1:8080 Authorization: Basic dXNlcjpkZW1v Token tok_demo_987654",
          `{"x-goog-api-key":"goog_demo_123","apiKey":"other_demo_456"} ?access_token=tok_query_demo_789&raw=${encodedApiKey}`,
        ];
        for (const payload of secretPayloads) {
          stderrChunks.length = 0;
          const fixProxy = createInMemoryStoreFixture();
          const runnerProxy = new TurnRunner({
            store: withDelete(fixProxy),
            resolveChatProvider: () => ({
              provider: {
                ...FAUX_PROVIDER_RECORD,
                apiKey: specialApiKey,
              },
              modelId: FAUX_CHAT_MODEL,
            }),
            promptCompiler: () => {
              throw new Error(payload);
            },
          });
          await runnerProxy.runTurn(
            "sess_001",
            { content: "脱敏复测。" },
            () => undefined,
          );
          const proxyDump = stderrChunks.join("");
          expect(proxyDump).toContain('"outcome":"compile_error"');
          expect(proxyDump).toContain("[REDACTED]");
          for (const leaked of [
            "proxyPassDemo99",
            "dXNlcjpkZW1v",
            "tok_demo_987654",
            "goog_demo_123",
            "other_demo_456",
            "tok_query_demo_789",
            encodedApiKey,
            specialApiKey,
          ]) {
            expect(proxyDump).not.toContain(leaked);
          }
        }
      } finally {
        writeSpy.mockRestore();
      }
    });
  });

  describe("v0.2.5 P1: thinkingBudgetTokens schema, adapter mapping, Fail-Open downgrade & overhead telemetry", () => {
    it("P1: validates/clears thinkingBudgetTokens via session PATCH in real SQLite and maps budget & thinking overhead cleanly", async () => {
      expect(mapThinkingBudgetToReasoningEffort(0)).toBe("off");
      expect(mapThinkingBudgetToReasoningEffort(256)).toBe("minimal");
      expect(mapThinkingBudgetToReasoningEffort(1_024)).toBe("low");
      expect(mapThinkingBudgetToReasoningEffort(4_096)).toBe("medium");
      expect(mapThinkingBudgetToReasoningEffort(12_000)).toBe("high");
      expect(mapThinkingBudgetToReasoningEffort(24_000)).toBe("xhigh");

      expect(
        v.safeParse(SessionSamplingParamsSchema, { thinkingBudgetTokens: 1_024 })
          .success,
      ).toBe(true);
      expect(
        v.safeParse(SessionSamplingParamsSchema, { thinkingBudgetTokens: 0 })
          .success,
      ).toBe(true);
      expect(
        v.safeParse(SessionSamplingParamsSchema, { thinkingBudgetTokens: -1 })
          .success,
      ).toBe(false);
      expect(
        v.safeParse(SessionSamplingParamsSchema, { thinkingBudgetTokens: 65_537 })
          .success,
      ).toBe(false);
      expect(
        v.safeParse(SessionSamplingParamsPatchSchema, {
          thinkingBudgetTokens: null,
        }).success,
      ).toBe(true);

      const overheadHigh = summarizeThinkingOverhead([
        { visibleChars: 1_000, thinkingChars: 3_500 },
        { visibleChars: 900, thinkingChars: 3_100 },
        { visibleChars: 20, thinkingChars: 500 }, // ignored (< 80 visible chars)
      ]);
      expect(overheadHigh.sampledTurns).toBe(2);
      expect(overheadHigh.isSustainedHigh).toBe(true);
      expect(overheadHigh.ratio).toBeGreaterThan(3);

      const overheadNormal = summarizeThinkingOverhead([
        { visibleChars: 1_000, thinkingChars: 1_500 },
        { visibleChars: 1_000, thinkingChars: 2_000 },
      ]);
      expect(overheadNormal.isSustainedHigh).toBe(false);

      const runtime = createServerRuntime({ dbPath: ":memory:", devMode: true });
      try {
        const char = createCharacter(
          { db: runtime.db },
          v.parse(CreateCharacterInputSchema, {
            name: "预算测试角色",
            firstMes: "你好。",
          }),
        );
        const created = createSession(runtime.db, {
          characterId: char.id,
          title: "P1 SQLite 测试",
          greetingIndex: 0,
          samplingParams: {
            executionMode: "singularity",
            thinkingBudgetTokens: 1_536,
          },
        });
        expect(created.session.samplingParams.thinkingBudgetTokens).toBe(1_536);

        const patchRes = await runtime.app.request(
          `http://127.0.0.1:3001/api/sessions/${created.session.id}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              expectedVersion: created.session.version,
              samplingParams: { thinkingBudgetTokens: null },
            }),
          },
        );
        expect(patchRes.status).toBe(200);
        const patched = (await patchRes.json()) as SessionSummaryDto;
        expect(patched.samplingParams.thinkingBudgetTokens).toBeUndefined();
      } finally {
        await runtime.shutdown(1_000);
      }
    });

    it("P1: routes thinkingBudgetTokens safely per provider adapter (never sends thinkingBudget on Gemini 3/4 or pairs it with thinkingLevel)", () => {
      expect(isGoogleThinkingLevelModel("gemini-4-pro-preview")).toBe(true);
      expect(isGoogleThinkingLevelModel("gemini-3.1-pro-preview")).toBe(true);
      expect(isGoogleThinkingLevelModel("gemini-2.5-pro")).toBe(false);
      expect(buildPiThinkingBudgets(undefined)).toBeUndefined();
      expect(buildPiThinkingBudgets(0)).toBeUndefined();
      expect(buildPiThinkingBudgets(1_024)).toEqual({
        minimal: 1_024,
        low: 1_024,
        medium: 1_024,
        high: 1_024,
      });

      const googleProv: ProviderSecretRecord = {
        id: "prov_g",
        name: "Google",
        kind: "google",
        baseUrl: "https://generativelanguage.googleapis.com/v1beta",
        apiKey: "plx-demo-google-p1",
        defaultModel: "gemini-4-pro-preview",
        useOutboundProxy: false,
        isBuiltin: false,
      };
      // Gemini 4 (level-based): derives reasoning level "low" from 1024 and strips any thinkingBudget
      const gem4 = buildPiModel(googleProv, "gemini-4-pro-preview", {
        thinkingBudgetTokens: 1_024,
      });
      expect(resolvePiReasoningOption(gem4, undefined, 1_024)).toBe("low");
      expect(resolvePiReasoningOption(gem4, "off", 1_024)).toBeUndefined();
      expect(resolvePiReasoningOption(gem4, undefined, 0)).toBeUndefined();

      let gem4Applied = false;
      const gem4OnPayload = buildProviderOnPayload(
        { thinkingBudgetTokens: 1_024 },
        { onThinkingBudgetApplied: () => { gem4Applied = true; } },
      );
      const gem4Out = gem4OnPayload(
        { config: { thinkingConfig: { includeThoughts: true, thinkingLevel: "LOW", thinkingBudget: 1_024 } } },
        gem4,
      ) as { config?: { thinkingConfig?: Record<string, unknown> } } | undefined;
      expect(gem4Out?.config?.thinkingConfig).toEqual({
        includeThoughts: true,
        thinkingLevel: "LOW",
      });
      expect(gem4Applied).toBe(false);

      // Gemini 2.5 (budget-based): emits thinkingBudget and strips thinkingLevel
      const gem25 = buildPiModel(googleProv, "gemini-2.5-pro", {
        thinkingBudgetTokens: 2_048,
      });
      const appliedFields: string[] = [];
      const gem25OnPayload = buildProviderOnPayload(
        { thinkingBudgetTokens: 2_048 },
        { onThinkingBudgetApplied: (_b, field) => { appliedFields.push(field); } },
      );
      const gem25Out = gem25OnPayload(
        { config: { thinkingConfig: { includeThoughts: true, thinkingLevel: "LOW" } } },
        gem25,
      ) as { config?: { thinkingConfig?: Record<string, unknown> } };
      expect(gem25Out.config?.thinkingConfig).toEqual({
        includeThoughts: true,
        thinkingBudget: 2_048,
      });
      expect(appliedFields).toContain("thinkingConfig.thinkingBudget");

      // Gemini 2.5 with thinkingBudgetTokens: 0 preserves disabled thinkingConfig
      const gem25Zero = buildProviderOnPayload({ thinkingBudgetTokens: 0 });
      expect(
        gem25Zero({ config: { thinkingConfig: { thinkingBudget: 0 } } }, gem25),
      ).toBeUndefined();

      // OpenAI-compatible uncataloged relay: omits budget when unset, emits thinking_budget when explicit
      const oaiProv: ProviderSecretRecord = {
        id: "prov_oai",
        name: "Relay",
        kind: "openai-compatible",
        baseUrl: "https://relay.example.test/v1",
        apiKey: "plx-demo-oai-p1",
        defaultModel: "custom-reasoner-v1",
        useOutboundProxy: false,
        isBuiltin: false,
      };
      const oaiModel = buildPiModel(oaiProv, "custom-reasoner-v1", {
        thinkingBudgetTokens: 1_500,
        maxTokens: 8_192,
      });
      expect(oaiModel.reasoning).toBe(true);
      const oaiOnPayload = buildProviderOnPayload(
        { thinkingBudgetTokens: 1_500, maxTokens: 8_192 },
        { onThinkingBudgetApplied: (_b, field) => { appliedFields.push(field); } },
      );
      const oaiOut = oaiOnPayload(
        { model: "custom-reasoner-v1", max_completion_tokens: 8_192 },
        oaiModel,
      ) as Record<string, unknown>;
      expect(oaiOut["thinking_budget"]).toBe(1_500);
      expect(appliedFields).toContain("thinking_budget");

      // OpenRouter nested reasoning object uses reasoning.max_tokens
      const orOut = oaiOnPayload(
        { model: "custom-reasoner-v1", max_tokens: 4_096, reasoning: { effort: "low" } },
        oaiModel,
      ) as { reasoning?: Record<string, unknown>; thinking_budget?: unknown };
      expect(orOut.reasoning).toEqual({ effort: "low", max_tokens: 1_500 });
      expect(orOut.thinking_budget).toBeUndefined();

      // When unset, zero budget field injected
      const unsetOnPayload = buildProviderOnPayload({});
      expect(
        unsetOnPayload({ model: "custom-reasoner-v1", max_tokens: 4_096 }, oaiModel),
      ).toBeUndefined();

      // Rejection classifier isolates 400/422 budget/field errors from auth/quota/context errors
      expect(
        isThinkingBudgetRejectionError(400, "Unknown field: thinking_budget"),
      ).toBe(true);
      expect(
        isThinkingBudgetRejectionError(422, "extra_inputs are not permitted: thinking_budget"),
      ).toBe(true);
      expect(isThinkingBudgetRejectionError(401, "Invalid API key")).toBe(false);
      expect(isThinkingBudgetRejectionError(429, "Rate limit exceeded")).toBe(false);
      expect(
        isThinkingBudgetRejectionError(400, "Prompt exceeds context_length limit"),
      ).toBe(false);
    });

    it("P1: fails open once on HTTP 400 thinking_budget rejection on OpenAI-compatible relay and logs desensitized downgrade warning", async () => {
      const fix = createInMemoryStoreFixture();
      fix.session.samplingParams = {
        executionMode: "classic",
        thinkingBudgetTokens: 1_200,
        maxTokens: 4_096,
      };
      const seenPayloads: Array<Record<string, unknown>> = [];
      let callCount = 0;
      const customStreamFn: StreamFn = (model, _ctx, options) => {
        callCount += 1;
        const rawPayload: Record<string, unknown> = {
          model: model.id,
          max_completion_tokens: 4_096,
        };
        const mutated =
          (options?.onPayload?.(rawPayload, model) as Record<string, unknown> | undefined) ??
          rawPayload;
        seenPayloads.push(mutated);

        const stream = createAssistantMessageEventStream();
        queueMicrotask(() => {
          if (callCount === 1) {
            const errMsg: AssistantMessage = {
              role: "assistant",
              content: [],
              api: model.api,
              provider: model.provider,
              model: model.id,
              usage: {
                input: 0,
                output: 0,
                cacheRead: 0,
                cacheWrite: 0,
                totalTokens: 0,
                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
              },
              stopReason: "error",
              errorMessage: "400 Bad Request: Unknown parameter 'thinking_budget'",
              timestamp: Date.now(),
            };
            stream.push({ type: "error", reason: "error", error: errMsg });
            stream.end();
            return;
          }
          const okMsg: AssistantMessage = {
            role: "assistant",
            content: [{ type: "text", text: "降级后成功生成的正文回复。" }],
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: {
              input: 200,
              output: 30,
              cacheRead: 0,
              cacheWrite: 0,
              totalTokens: 230,
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
            },
            stopReason: "stop",
            timestamp: Date.now(),
          };
          stream.push({ type: "start", partial: okMsg });
          stream.push({
            type: "text_delta",
            contentIndex: 0,
            delta: "降级后成功生成的正文回复。",
            partial: okMsg,
          });
          stream.push({ type: "done", reason: "stop", message: okMsg });
          stream.end();
        });
        return stream;
      };

      const stderrChunks: string[] = [];
      const writeSpy = vi
        .spyOn(process.stderr, "write")
        .mockImplementation((chunk: string | Uint8Array) => {
          stderrChunks.push(
            typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
          );
          return true;
        });

      try {
        const runner = new TurnRunner({
          store: fix.store,
          resolveChatProvider: () => ({
            provider: {
              id: "prov_relay_p1",
              name: "Strict Relay",
              kind: "openai-compatible",
              baseUrl: "https://strict-relay.example.test/v1",
              apiKey: "plx-demo-secret-relay-p1",
              defaultModel: "custom-reasoner-v1",
              useOutboundProxy: false,
              isBuiltin: false,
            },
            modelId: "custom-reasoner-v1",
          }),
          promptCompiler: () => ({
            systemPrompt: "sys",
            staticSystemPrefix: "sys",
            dynamicContext: "",
            postHistoryTail: "",
            history: [{ role: "user", content: "测试降级。" }],
            estimatedPromptTokens: 60,
          }),
          streamFnOverride: customStreamFn,
        });

        const frames: SseFrame[] = [];
        await runner.runTurn("sess_001", { content: "测试降级。" }, (f) => {
          frames.push(f);
        });

        expect(callCount).toBe(2);
        expect(seenPayloads[0]?.["thinking_budget"]).toBe(1_200);
        expect(seenPayloads[1]?.["thinking_budget"]).toBeUndefined();
        const done = frames.find(
          (f): f is Extract<SseFrame, { type: "done" }> => f.type === "done",
        );
        expect(done).toBeDefined();
        expect(frames.some((f) => f.type === "error")).toBe(false);
        expect(fix.nodes.get(done!.assistantNodeId)?.content).toBe(
          "降级后成功生成的正文回复。",
        );

        const logs = stderrChunks.join("");
        expect(logs).toContain('"operation":"thinking_budget_downgrade"');
        expect(logs).toContain('"requestedBudgetTokens":1200');
        expect(logs).not.toContain("plx-demo-secret-relay-p1");
      } finally {
        writeSpy.mockRestore();
      }
    });
  });
});
