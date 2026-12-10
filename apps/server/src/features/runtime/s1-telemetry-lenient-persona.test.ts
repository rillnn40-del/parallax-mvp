import {
  type AssistantMessage,
  createAssistantMessageEventStream,
} from "@earendil-works/pi-ai";
import type { StreamFn } from "@earendil-works/pi-agent-core";
import {
  CreateCharacterInputSchema,
  CreatePersonaInputSchema,
  type MemoryHolder,
  type PromptInspectorPayload,
  type SseFrame,
  formatThinkingOverheadLabel,
  resolveThinkingOverhead,
  summarizeThinkingOverhead,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  createCharacter,
  createPersona,
  deletePersona,
  ensureDefaultPersona,
  getCharacterById,
  listPersonas,
} from "../characters/service.ts";
import {
  decodeLenientMemoryOps,
  extractMemoriesForConfirmedNode,
} from "../memory/extraction.ts";
import { listSessionMemories } from "../memory/service.ts";
import {
  normalizeMemoryHolders,
  parseMemoryHoldersJson,
  parseStrictMemoryHolders,
} from "../memory/vec-store.ts";
import {
  MAX_TRACKED_SESSIONS,
  createWirePrefixDiagnosticsStore,
} from "../prompts/prefix-diagnostics.ts";
import { ensureDefaultPromptPreset } from "../prompts/service.ts";
import {
  type ProviderSecretRecord,
  ensureProviderBaseline,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendToAssistantNode,
  appendUserNode,
  createSession,
  deleteMessageNode,
  getMessageNode,
  getSessionDetail,
} from "../sessions/service.ts";
import {
  type RuntimeSessionStore,
  TurnRunner,
  normalizeStepOutputTokens,
  readReasoningTokens,
} from "./turn-runner.ts";

const FAUX_PROVIDER_ID = "prov_faux_dev";
const FAUX_CHAT_MODEL = "parallax-faux-rp-1";
const SAFE_LOOKUP = async () => [
  { address: "93.184.216.34", family: 4 as const },
];

const openDbs: SqliteDb[] = [];
const runtimes: Array<ReturnType<typeof createServerRuntime>> = [];

afterEach(async () => {
  while (runtimes.length > 0) {
    const rt = runtimes.pop()!;
    await rt.shutdown(500);
  }
  while (openDbs.length > 0) {
    closeDatabase(openDbs.pop()!);
  }
});

const FAUX_PROVIDER_RECORD: ProviderSecretRecord = {
  id: FAUX_PROVIDER_ID,
  name: "Faux Dev",
  kind: "faux",
  baseUrl: "http://127.0.0.1:0",
  apiKey: "",
  defaultModel: FAUX_CHAT_MODEL,
  useOutboundProxy: false,
  isBuiltin: true,
};

function setupDb(): {
  readonly db: SqliteDb;
  readonly store: RuntimeSessionStore;
  readonly characterId: string;
} {
  const db = openDatabase(":memory:");
  openDbs.push(db);
  runMigrations(db);
  ensureProviderBaseline(db, true);
  ensureDefaultPersona(db);
  ensureDefaultPromptPreset(db);

  const character = createCharacter(
    { db },
    v.parse(CreateCharacterInputSchema, {
      name: "月见里灯",
      description: "在旧天文台值夜的记录员。",
      firstMes: "雨停之前，先收好你的手电筒。",
    }),
  );

  const store: RuntimeSessionStore = {
    getSessionDetail: (sessionId) => getSessionDetail(db, sessionId),
    getCharacterById: (id) => getCharacterById(db, id),
    getPersonaById: (personaId) =>
      personaId
        ? (listPersonas(db).find((item) => item.id === personaId) ?? null)
        : null,
    appendUserNode: (sessionId, parentId, content) =>
      appendUserNode(db, sessionId, parentId, content),
    appendAssistantNode: (sessionId, parentId, content, metadata, greetingIndex) =>
      appendAssistantNode(db, sessionId, parentId, content, metadata, greetingIndex),
    appendToAssistantNode: (sessionId, nodeId, deltaText, metadataPatch) =>
      appendToAssistantNode(db, sessionId, nodeId, deltaText, metadataPatch),
    getMessageNode: (sessionId, nodeId) => getMessageNode(db, sessionId, nodeId),
    deleteMessageNode: (sessionId, nodeId, options) => {
      deleteMessageNode(db, sessionId, nodeId, undefined, options);
    },
  };

  return { db, store, characterId: character.id };
}

function makeFakeStream(args: {
  readonly text?: string;
  readonly thinking?: string;
  readonly input: number;
  readonly output: number;
  readonly cacheRead?: number;
  readonly reasoning?: number;
  readonly totalTokens?: number;
  readonly stopReason?: AssistantMessage["stopReason"];
}): ReturnType<typeof createAssistantMessageEventStream> {
  const stream = createAssistantMessageEventStream();
  const content: AssistantMessage["content"] = [];
  if (args.thinking) {
    content.push({ type: "thinking", thinking: args.thinking });
  }
  if (args.text) {
    content.push({ type: "text", text: args.text });
  }
  const msg: AssistantMessage = {
    role: "assistant",
    content,
    api: "openai-completions",
    provider: "faux",
    model: FAUX_CHAT_MODEL,
    usage: {
      input: args.input,
      output: args.output,
      cacheRead: args.cacheRead ?? 0,
      cacheWrite: 0,
      ...(args.reasoning !== undefined ? { reasoning: args.reasoning } : {}),
      totalTokens: args.totalTokens ?? args.input + (args.cacheRead ?? 0) + args.output,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: args.stopReason ?? "stop",
    timestamp: Date.now(),
  };
  queueMicrotask(() => {
    stream.push({ type: "start", partial: msg });
    if (args.thinking) {
      stream.push({ type: "thinking_start", contentIndex: 0, partial: msg });
      stream.push({
        type: "thinking_delta",
        contentIndex: 0,
        delta: args.thinking,
        partial: msg,
      });
      stream.push({
        type: "thinking_end",
        contentIndex: 0,
        content: args.thinking,
        partial: msg,
      });
    }
    if (args.text) {
      const idx = args.thinking ? 1 : 0;
      stream.push({ type: "text_start", contentIndex: idx, partial: msg });
      stream.push({
        type: "text_delta",
        contentIndex: idx,
        delta: args.text,
        partial: msg,
      });
      stream.push({
        type: "text_end",
        contentIndex: idx,
        content: args.text,
        partial: msg,
      });
    }
    stream.push({
      type: "done",
      reason: args.stopReason === "length" ? "length" : "stop",
      message: msg,
    });
    stream.end();
  });
  return stream;
}

function makeOpenAiSse(content: string, finishReason = "stop"): Response {
  const payload = JSON.stringify({
    id: "chatcmpl_s1",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        delta: { role: "assistant", content },
        finish_reason: finishReason,
      },
    ],
  });
  const body = `data: ${payload}\n\ndata: [DONE]\n\n`;
  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream; charset=utf-8" },
  });
}

async function drainTurn(
  runner: TurnRunner,
  sessionId: string,
  content: string,
): Promise<SseFrame[]> {
  const frames: SseFrame[] = [];
  const handle = runner.prepareTurn(sessionId, { content });
  try {
    await handle.execute((frame) => {
      frames.push(frame);
    });
  } finally {
    handle.release();
  }
  return frames;
}

describe("reasoningTokens persistence and three-tier overhead calculation", () => {
  it("persists positive usage.reasoning, uses deducted output denominator for exact 4.0x ratio, and omits 0/missing reasoning", async () => {
    expect(readReasoningTokens({ reasoning: 2400 })).toBe(2400);
    expect(readReasoningTokens({ reasoning: 0 })).toBeNull();
    expect(readReasoningTokens({ reasoning: -5 })).toBeNull();
    expect(readReasoningTokens({})).toBeNull();

    const { db, store, characterId } = setupDb();
    const created = createSession(db, {
      characterId,
      title: "推理计量",
      greetingIndex: 0,
    });

    let callCount = 0;
    const streamFn: StreamFn = () => {
      callCount += 1;
      if (callCount === 1) {
        return makeFakeStream({
          text: "她推开铁门，沿着潮湿的螺旋阶梯向上走去，铜灯在风里轻轻摇晃。".repeat(3),
          input: 500,
          output: 3000,
          reasoning: 2400,
        });
      }
      return makeFakeStream({
        text: "窗外的云层慢慢散开，远处灯塔的白光第三次掠过玻璃窗沿。".repeat(3),
        input: 600,
        output: 100,
        reasoning: 0,
      });
    };

    const runner = new TurnRunner({
      store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: streamFn,
    });

    await drainTurn(runner, created.session.id, "推门上去看看。");
    const afterTurn1 = getSessionDetail(db, created.session.id).ancestry.at(-1)!;
    expect(afterTurn1.metadata.reasoningTokens).toBe(2400);
    expect(afterTurn1.metadata.completionTokens).toBe(3000);
    expect(afterTurn1.metadata.wirePrefixHash).toMatch(/^[0-9a-f]{64}$/);

    const exact = resolveThinkingOverhead({
      visibleChars: afterTurn1.content.length,
      thinkingChars: 0,
      reasoningTokens: afterTurn1.metadata.reasoningTokens,
      completionTokens: afterTurn1.metadata.completionTokens,
      visibleText: afterTurn1.content,
    });
    expect(exact).not.toBeNull();
    expect(exact?.tier).toBe("exact");
    expect(exact?.visibleAmount).toBe(600);
    expect(exact?.ratio).toBeCloseTo(4.0, 5);
    expect(formatThinkingOverheadLabel(exact!)).toBe("思考 4.0×");

    // Turn 2: openai-completions flattens absent reasoning_tokens to 0 -> must NOT persist reasoningTokens
    await drainTurn(runner, created.session.id, "继续观察灯塔。");
    const afterTurn2 = getSessionDetail(db, created.session.id).ancestry.at(-1)!;
    expect(afterTurn2.metadata.reasoningTokens).toBeUndefined();
    expect(afterTurn2.metadata.wirePrefixHash).toBe(afterTurn1.metadata.wirePrefixHash);

    // Tier 3 with small delta returns null (never 0.00x)
    const noHidden = resolveThinkingOverhead({
      visibleChars: afterTurn2.content.length,
      thinkingChars: 0,
      reasoningTokens: 0,
      completionTokens: 100,
      visibleText: afterTurn2.content,
    });
    expect(noHidden).toBeNull();

    // Tier 3 with reasoning = 0 and large unaccounted completionTokens enters estimated_hidden
    const estimatedHidden = resolveThinkingOverhead({
      visibleChars: afterTurn2.content.length,
      thinkingChars: 0,
      reasoningTokens: 0,
      completionTokens: 2_000,
      visibleText: afterTurn2.content,
    });
    expect(estimatedHidden).not.toBeNull();
    expect(estimatedHidden?.tier).toBe("estimated_hidden");
    expect(estimatedHidden!.ratio).toBeGreaterThan(3);
    expect(formatThinkingOverheadLabel(estimatedHidden!)).toMatch(/^思考约 ~\d+\.\d×$/);

    // Continue path preserves reasoningTokens and wirePrefixHash through mergeMessageNodeMetadata
    const continued = appendToAssistantNode(
      db,
      created.session.id,
      afterTurn1.id,
      "补充一句。",
      { reasoningTokens: 320, wirePrefixHash: "f".repeat(64) },
    );
    expect(continued.metadata.reasoningTokens).toBe(320);
    expect(continued.metadata.wirePrefixHash).toBe("f".repeat(64));

    // summarizeThinkingOverhead honors exact token ratio across multiple hidden-reasoning turns
    const summary = summarizeThinkingOverhead([
      { visibleChars: 120, thinkingChars: 0, reasoningTokens: 2400, completionTokens: 3000 },
      { visibleChars: 120, thinkingChars: 0, reasoningTokens: 1800, completionTokens: 2200 },
    ]);
    expect(summary.sampledTurns).toBe(2);
    expect(summary.tier).toBe("exact");
    expect(summary.ratio).toBeCloseTo(4.2, 5);
    expect(summary.isSustainedHigh).toBe(true);
  });

  it("resets reasoningTokens on empty-prose retry so failed attempt reasoning is never accumulated", async () => {
    const { db, store, characterId } = setupDb();
    const sessionA = createSession(db, {
      characterId,
      title: "空正文重试清零",
      greetingIndex: 0,
      samplingParams: { reasoningEffort: "high" },
    });

    let stepA = 0;
    const runnerA = new TurnRunner({
      store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: () => {
        stepA += 1;
        return stepA === 1
          ? makeFakeStream({
              thinking: "首步深度思考耗尽上限。",
              input: 200,
              output: 2400,
              reasoning: 2400,
              stopReason: "length",
            })
          : makeFakeStream({
              text: "关闭思考后的正常回复正文。",
              input: 210,
              output: 80,
              reasoning: 0,
              stopReason: "stop",
            });
      },
    });

    await drainTurn(runnerA, sessionA.session.id, "继续。");
    expect(stepA).toBe(2);
    const nodeA = getSessionDetail(db, sessionA.session.id).ancestry.at(-1)!;
    expect(nodeA.metadata.reasoningTokens).toBeUndefined();

    // If retry step itself reports reasoning > 0, keep only retry step's reasoning
    const sessionB = createSession(db, {
      characterId,
      title: "空正文重试仅保留次步",
      greetingIndex: 0,
      samplingParams: { reasoningEffort: "high" },
    });
    let stepB = 0;
    const runnerB = new TurnRunner({
      store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: () => {
        stepB += 1;
        return stepB === 1
          ? makeFakeStream({
              thinking: "首步思考。",
              input: 200,
              output: 2400,
              reasoning: 2400,
              stopReason: "length",
            })
          : makeFakeStream({
              text: "次步正常输出。",
              input: 210,
              output: 200,
              reasoning: 50,
              stopReason: "stop",
            });
      },
    });

    await drainTurn(runnerB, sessionB.session.id, "继续。");
    const nodeB = getSessionDetail(db, sessionB.session.id).ancestry.at(-1)!;
    expect(nodeB.metadata.reasoningTokens).toBe(50);
  });

  it("deduplicates relay double-counted reasoning inside usage.output via exact totalTokens identity without altering standard accounting", async () => {
    // Relay folded thoughts (1326) into candidatesTokenCount (1903), and pi-ai summed them to 3229 while totalTokens stayed 8159 + 1903 = 10062
    expect(
      normalizeStepOutputTokens({
        stepPromptTokens: 8159,
        rawOutputTokens: 3229,
        reasoningTokens: 1326,
        totalTokens: 10062,
      }),
    ).toBe(1903);

    // Official Gemini/OpenAI accounting where totalTokens already equals stepPromptTokens + rawOutputTokens stays untouched
    expect(
      normalizeStepOutputTokens({
        stepPromptTokens: 8159,
        rawOutputTokens: 1903,
        reasoningTokens: 1326,
        totalTokens: 10062,
      }),
    ).toBe(1903);

    // Missing totalTokens (0) never guesses
    expect(
      normalizeStepOutputTokens({
        stepPromptTokens: 8159,
        rawOutputTokens: 3229,
        reasoningTokens: 1326,
        totalTokens: 0,
      }),
    ).toBe(3229);

    const { db, store, characterId } = setupDb();
    const created = createSession(db, {
      characterId,
      title: "双计校正回归",
      greetingIndex: 0,
    });
    const runner = new TurnRunner({
      store,
      resolveChatProvider: () => ({
        provider: FAUX_PROVIDER_RECORD,
        modelId: FAUX_CHAT_MODEL,
      }),
      streamFnOverride: () =>
        makeFakeStream({
          text: "她合上笔记本，望向雨夜里微微发亮的屋顶。".repeat(4),
          input: 3517,
          cacheRead: 4642,
          output: 3229,
          reasoning: 1326,
          totalTokens: 10062,
        }),
    });

    await drainTurn(runner, created.session.id, "记下来了吗？");
    const node = getSessionDetail(db, created.session.id).ancestry.at(-1)!;
    expect(node.metadata.promptTokens).toBe(8159);
    expect(node.metadata.reasoningTokens).toBe(1326);
    expect(node.metadata.completionTokens).toBe(1903);
    const ratio = resolveThinkingOverhead({
      visibleChars: node.content.length,
      thinkingChars: 0,
      reasoningTokens: node.metadata.reasoningTokens,
      completionTokens: node.metadata.completionTokens,
      visibleText: node.content,
    });
    expect(ratio?.tier).toBe("exact");
    expect(ratio?.visibleAmount).toBe(577);
    expect(ratio?.ratio).toBeCloseTo(1326 / 577, 4);
  });
});

describe("S1: bounded wire prefix diagnostics ring buffer", () => {
  it("reports null offset on match, exact offset with redacted excerpts on 1-byte diff, and evicts LRU past 64 sessions", () => {
    const store = createWirePrefixDiagnosticsStore();
    expect(MAX_TRACKED_SESSIONS).toBe(64);

    const basePrefix = "SYSTEM_PREFIX_HEADER::stable-world-rules::token=sk-secret-value-123456::tail";
    const first = store.record("sess_alpha", {
      prefixText: basePrefix,
      mode: "turn",
      providerId: "prov_1",
      modelId: "model_1",
      recordedAtMs: 100,
    });
    expect(first.latest.hash).toMatch(/^[0-9a-f]{64}$/);
    expect(first.previous).toBeNull();
    expect(first.matched).toBeNull();
    expect(first.firstDiffOffset).toBeNull();

    const same = store.record("sess_alpha", {
      prefixText: basePrefix,
      mode: "turn",
      providerId: "prov_1",
      modelId: "model_1",
      recordedAtMs: 200,
    });
    expect(same.matched).toBe(true);
    expect(same.firstDiffOffset).toBeNull();
    expect(same.latest.hash).toBe(first.latest.hash);

    const mutated = basePrefix.replace("stable-world-rules", "stable-world-ruleX");
    const expectedOffset = basePrefix.indexOf("rules") + 4;
    const diff = store.record("sess_alpha", {
      prefixText: mutated,
      mode: "turn",
      providerId: "prov_1",
      modelId: "model_1",
      recordedAtMs: 300,
    });
    expect(diff.matched).toBe(false);
    expect(diff.firstDiffOffset).toBe(expectedOffset);
    expect(diff.latest.hash).not.toBe(first.latest.hash);
    expect(diff.previousExcerpt).not.toContain("sk-secret-value-123456");
    expect(diff.latestExcerpt).not.toContain("sk-secret-value-123456");

    // Fill 64 total sessions; refresh sess_alpha before adding the 65th so sess_1 is evicted instead
    for (let i = 1; i <= 63; i += 1) {
      store.record(`sess_${String(i)}`, {
        prefixText: `prefix-${String(i)}`,
        mode: "turn",
        providerId: "prov_1",
        modelId: "model_1",
        recordedAtMs: 1000 + i,
      });
    }
    store.record("sess_alpha", {
      prefixText: mutated,
      mode: "turn",
      providerId: "prov_1",
      modelId: "model_1",
      recordedAtMs: 2000,
    });
    store.record("sess_64", {
      prefixText: "prefix-64",
      mode: "turn",
      providerId: "prov_1",
      modelId: "model_1",
      recordedAtMs: 2001,
    });
    expect(store.size()).toBe(64);
    expect(store.inspect("sess_1")).toBeNull();
    expect(store.inspect("sess_alpha")).not.toBeNull();
    expect(store.inspect("sess_64")).not.toBeNull();
  });

  it("stores only wirePrefixHash in SQLite metadata_json and exposes prefixDiagnostics on prompt-inspector", async () => {
    const runtime = createServerRuntime({
      dbPath: ":memory:",
      devMode: true,
      fauxChunkDelayMs: 0,
    });
    runtimes.push(runtime);

    const uniqueSecretPrompt = "UNIQUE_STATIC_PREFIX_SENTINEL_99418";
    const character = createCharacter(
      { db: runtime.db },
      v.parse(CreateCharacterInputSchema, {
        name: "观测员",
        systemPrompt: uniqueSecretPrompt,
        firstMes: "准备就绪。",
      }),
    );
    const created = createSession(runtime.db, {
      characterId: character.id,
      title: "前缀诊断会话",
      greetingIndex: 0,
    });

    const postTurn = async (text: string) => {
      const res = await runtime.app.request(
        `http://127.0.0.1/api/sessions/${created.session.id}/turns`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ content: text }),
        },
      );
      expect(res.status).toBe(200);
      await res.text();
    };

    await postTurn("第一轮探询。");
    await postTurn("第二轮探询。");

    const rows = runtime.db
      .prepare(
        "SELECT metadata_json FROM message_nodes WHERE session_id = ? AND role = 'assistant' AND greeting_index IS NULL ORDER BY created_at_ms ASC",
      )
      .all(created.session.id) as Array<{ metadata_json: string }>;
    expect(rows).toHaveLength(2);
    expect(rows[0]!.metadata_json).not.toContain(uniqueSecretPrompt);
    expect(rows[1]!.metadata_json).not.toContain(uniqueSecretPrompt);
    const meta1 = JSON.parse(rows[0]!.metadata_json) as { wirePrefixHash?: string };
    const meta2 = JSON.parse(rows[1]!.metadata_json) as { wirePrefixHash?: string };
    expect(meta1.wirePrefixHash).toMatch(/^[0-9a-f]{64}$/);
    expect(meta2.wirePrefixHash).toBe(meta1.wirePrefixHash);

    const inspectorRes = await runtime.app.request(
      `http://127.0.0.1/api/sessions/${created.session.id}/prompt-inspector`,
    );
    expect(inspectorRes.status).toBe(200);
    const inspector = (await inspectorRes.json()) as PromptInspectorPayload;
    expect(inspector.prefixDiagnostics).toBeDefined();
    expect(inspector.prefixDiagnostics?.matched).toBe(true);
    expect(inspector.prefixDiagnostics?.firstDiffOffset).toBeNull();
    expect(inspector.prefixDiagnostics?.latest.hash).toBe(meta2.wirePrefixHash);
  });
});

describe("lenient memory op decoding with fail-closed holders", () => {
  it("normalizes unknown category, skips empty content, and fail-closes invalid holders without widening to ['*']", async () => {
    const unit = decodeLenientMemoryOps([
      {
        action: "add",
        content: "主人公收好了旧仓库的银钥匙准备明晚查看。",
        category: "plan",
        salience: 1.8,
        epistemicType: "rumor",
      },
      {
        action: "add",
        content: "   ",
        category: "fact",
      },
      {
        action: "add",
        content: "绝密内容绝不可扩权广播。",
        category: "fact",
        holders: ["secret_invalid"],
      },
      {
        action: "add",
        content: "非数组持有者也必须跳过。",
        holders: "user",
      },
      {
        action: "add",
        content: "空数组持有者也必须跳过。",
        holders: [],
      },
    ]);

    expect(unit.ops).toHaveLength(1);
    expect(unit.ops[0]).toMatchObject({
      action: "add",
      category: "fact",
      salience: 1,
      epistemicType: "fact",
      holders: ["*"],
    });
    expect(unit.normalizedCategoryCount).toBe(1);
    expect(unit.normalizedEpistemicCount).toBe(1);
    expect(unit.skippedMalformedCount).toBe(4);
    expect(unit.invalidHoldersCount).toBe(3);

    // Direct holder guards fail closed instead of widening to ["*"]
    expect(parseStrictMemoryHolders(undefined)).toEqual(["*"]);
    expect(parseStrictMemoryHolders(["secret_invalid"])).toBeNull();
    expect(parseStrictMemoryHolders([])).toBeNull();
    expect(parseStrictMemoryHolders("char")).toBeNull();
    expect(() =>
      normalizeMemoryHolders(["secret_invalid" as unknown as MemoryHolder]),
    ).toThrow();
    expect(parseMemoryHoldersJson('["secret_invalid"]')).toEqual(["user"]);
    expect(parseMemoryHoldersJson("{bad-json")).toEqual(["user"]);

    // End-to-end extraction with real :memory: SQLite and remote memory provider
    const { db, characterId } = setupDb();
    const remoteProvider: ProviderSecretRecord = {
      id: "prov_remote_s1",
      name: "Remote Test",
      kind: "openai-compatible",
      baseUrl: "https://api.example.test/v1",
      apiKey: "sk-test-memory-0001",
      defaultModel: "gpt-4o-mini",
      useOutboundProxy: false,
      isBuiltin: false,
    };
    const session = createSession(db, {
      characterId,
      title: "宽松容错测试",
      greetingIndex: 0,
    });
    const rootId = session.ancestry[0]!.id;
    const u1 = appendUserNode(db, session.session.id, rootId, "我收好银钥匙准备明晚去阁楼。");
    const a1 = appendAssistantNode(db, session.session.id, u1.id, "她点头记下这件事。");

    const stderrChunks: string[] = [];
    const stderrSpy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((chunk) => {
        stderrChunks.push(String(chunk));
        return true;
      });

    try {
      const payload = JSON.stringify({
        memories: [
          {
            action: "add",
            content: "两人决定明天午后再去旧阁楼整理旧箱子。",
            category: "plan",
            salience: 0.82,
          },
          {
            action: "add",
            content: "",
            category: "fact",
          },
          {
            action: "add",
            content: "玩家暗中藏起的非法持有者秘密。",
            category: "fact",
            holders: ["secret_invalid"],
          },
        ],
      });

      const res = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => ({
            provider: remoteProvider,
            modelId: "gpt-4o-mini",
          }),
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async () => makeOpenAiSse(payload),
        },
        session.session.id,
        a1.id,
      );
      expect(res.failed).toBe(false);
      expect(res.createdCount).toBe(1);
      const stored = listSessionMemories(db, session.session.id);
      expect(stored).toHaveLength(1);
      expect(stored[0]!.category).toBe("episodic");
      expect(stored[0]!.content).toContain("整理旧箱子");
      expect(stderrChunks.join("")).toContain('"invalidHoldersCount":1');
      expect(stderrChunks.join("")).toContain('"skippedMalformedCount":2');
      expect(stderrChunks.join("")).not.toContain("secret_invalid");

      // Unbalanced truncated JSON still rejects the entire batch and rolls back memory_extracted_at
      const u2 = appendUserNode(db, session.session.id, a1.id, "阁楼里还有一封旧信。");
      const a2 = appendAssistantNode(db, session.session.id, u2.id, "她递来拆信刀。");
      const truncated = await extractMemoriesForConfirmedNode(
        {
          db,
          forceDisableVec: true,
          resolveMemoryProvider: () => ({
            provider: remoteProvider,
            modelId: "gpt-4o-mini",
          }),
          lookupFn: SAFE_LOOKUP,
          fetchImpl: async () =>
            makeOpenAiSse('{"memories":[{"action":"add","content":"阁楼里有一封旧信'),
        },
        session.session.id,
        a2.id,
      );
      expect(truncated.failed).toBe(true);
      expect(truncated.createdCount).toBe(0);
      expect(getMessageNode(db, session.session.id, a2.id)?.memoryExtractedAt).toBeNull();
    } finally {
      stderrSpy.mockRestore();
    }
  });
});

describe("S1: createSession inherits character's most recent valid persona", () => {
  it("inherits the latest session persona for the same character and falls back to default after deletion", () => {
    const { db, characterId: charAId } = setupDb();
    const charB = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "另一位角色",
        firstMes: "你好。",
      }),
    );

    const defaultPersona = listPersonas(db).find((p) => p.isDefault)!;
    const personaForA = createPersona(
      db,
      v.parse(CreatePersonaInputSchema, { name: "何安宁", description: "吉他手" }),
    );
    const personaForB = createPersona(
      db,
      v.parse(CreatePersonaInputSchema, { name: "陆思遥", description: "贝斯手" }),
    );

    // First session with no prior history -> global default
    const initialA = createSession(db, {
      characterId: charAId,
      title: "A-1",
      greetingIndex: 0,
    });
    expect(initialA.session.personaId).toBe(defaultPersona.id);

    // Explicit persona on character A and another persona on character B
    createSession(db, {
      characterId: charAId,
      personaId: personaForA.id,
      title: "A-2",
      greetingIndex: 0,
    });
    createSession(db, {
      characterId: charB.id,
      personaId: personaForB.id,
      title: "B-1",
      greetingIndex: 0,
    });

    // Omitting personaId for character A inherits personaForA (not personaForB or default)
    const inheritedA = createSession(db, {
      characterId: charAId,
      title: "A-3",
      greetingIndex: 0,
    });
    expect(inheritedA.session.personaId).toBe(personaForA.id);

    // Deleting personaForA cleanly falls back to default persona
    deletePersona(db, personaForA.id);
    const fallbackA = createSession(db, {
      characterId: charAId,
      title: "A-4",
      greetingIndex: 0,
    });
    expect(fallbackA.session.personaId).toBe(defaultPersona.id);
  });

  it("redacts bare custom secrets and boundary-straddling Bearer/sk tokens before buffering so inspect() never leaks fragments (Review #1 #6)", () => {
    const store = createWirePrefixDiagnosticsStore();
    const customSecret = ["raw", "tenant", "fixture", "9f8e7d6c5b4a3210"].join("-");
    const bearerSecret = `Bearer ${["sk", "ant", "fixturevalue", "1234567890tail"].join("-")}`;
    const lead = "A".repeat(40);
    store.record("sess_redact", {
      prefixText: `${lead} ${bearerSecret} ${customSecret} TURN_ONE`,
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
      redactSecret: customSecret,
    });
    store.record("sess_redact", {
      prefixText: `${lead} ${bearerSecret} ${customSecret} TURN_TWO`,
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
      redactSecret: customSecret,
    });

    const inspected = store.inspect("sess_redact");
    expect(inspected?.matched).toBe(false);
    expect(inspected?.previousExcerpt ?? "").not.toContain(customSecret);
    expect(inspected?.latestExcerpt ?? "").not.toContain(customSecret);
    expect(inspected?.previousExcerpt ?? "").not.toContain("7d6c5b4a3210");
    expect(inspected?.latestExcerpt ?? "").not.toContain("7d6c5b4a3210");
    expect(inspected?.previousExcerpt ?? "").not.toContain("fixturevalue");
    expect(inspected?.latestExcerpt ?? "").not.toContain("fixturevalue");
    expect(inspected?.previousExcerpt ?? "").not.toContain("567890tail");

    // Also place Bearer secret right at the 24-char slice boundary so prefix would be severed if sliced before redacting.
    store.record("sess_bearer_edge", {
      prefixText: `${lead} ${bearerSecret} X1`,
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
    });
    store.record("sess_bearer_edge", {
      prefixText: `${lead} ${bearerSecret} X2`,
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
    });
    const edgeInspected = store.inspect("sess_bearer_edge");
    expect(edgeInspected?.previousExcerpt ?? "").not.toContain("567890tail");
    expect(edgeInspected?.latestExcerpt ?? "").not.toContain("567890tail");
    expect(edgeInspected?.previousExcerpt ?? "").toContain("[REDACTED]");

    // Preserve exact offsets across newline-only divergence that busts KV prefix caching.
    store.record("sess_nl", {
      prefixText: "line1\nline2",
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
    });
    store.record("sess_nl", {
      prefixText: "line1\n\nline2",
      mode: "turn",
      modelId: "m1",
      providerId: "p1",
    });
    const nlInspected = store.inspect("sess_nl");
    expect(nlInspected?.matched).toBe(false);
    expect(nlInspected?.firstDiffOffset).toBe(6);
  });
});
