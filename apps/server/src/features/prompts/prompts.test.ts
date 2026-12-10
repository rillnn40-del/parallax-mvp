import { randomUUID } from "node:crypto";
import {
  ApiErrorEnvelopeSchema,
  type CharacterDto,
  CreateCharacterInputSchema,
  type LorebookDto,
  type LorebookEntryDto,
  type MessageNodeDto,
  type PromptBlockDto,
  PromptInspectorPayloadSchema,
  PromptPresetDtoSchema,
  PromptPresetsResponseSchema,
  type SessionSummaryDto,
  type UserPersonaDto,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { AppError } from "../../lib/errors.ts";
import {
  createCharacter,
  ensureDefaultPersona,
  getDefaultPersona,
} from "../characters/service.ts";
import { evaluateLorebooks } from "../lorebooks/evaluator.ts";
import { createLorebook, createLorebookEntry } from "../lorebooks/service.ts";
import { createMemory } from "../memory/service.ts";
import {
  CONTINUE_DIRECTIVE_MARKER,
  IMPERSONATE_DIRECTIVE_MARKER,
} from "../runtime/faux-stream.ts";
import { resolveKnownModelContextWindow } from "../runtime/pi-client.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
} from "../sessions/service.ts";
import {
  type InjectedLoreSnippet,
  type InjectedMemorySnippet,
  compilePrompt,
} from "./compiler.ts";
import {
  HISTORY_HARD_CUT_MIN_RETAINED_MESSAGES,
  HISTORY_HARD_CUT_STRIDE_MESSAGES,
  HISTORY_HARD_CUT_STRIDE_TURNS,
  computeChunkedHistoryDropCount,
} from "./compiler-history.ts";
import {
  buildGoldenPrompt,
  inspectSessionPrompt,
} from "./golden-prompt.ts";
import { expandMacros } from "./macros.ts";
import { createPromptRoutes } from "./routes.ts";
import {
  BUILTIN_PRESET_TEMPLATES,
  createPromptPreset,
  ensureDefaultPromptPreset,
  getDefaultPromptPreset,
} from "./service.ts";
import {
  REPLAY_IDS,
  buildEnsembleReplayBook,
  buildEnsembleReplayCharacter,
  buildEnsembleReplayPersona,
  buildEnsembleReplaySession,
  buildEnsembleTurn5Ancestry,
} from "./__fixtures__/ensemble-band-replay.ts";
import {
  type LoreBlockRecord,
  type MemoryBlockRecord,
  allocateDualPoolTier2,
} from "./tier2-allocator.ts";
import {
  computeCalibrationFactor,
  estimateImageTokens,
  estimateTokens,
} from "./token-budget.ts";

function makeCharacter(overrides: Partial<CharacterDto> = {}): CharacterDto {
  const now = 1_700_000_000_000;
  return {
    id: "char_test_01",
    name: "星野琉璃",
    description:
      "{{char}} 是第七近地轨道观测台的首席星象官，负责记录极光异常与深空信号，并与 {{user}} 协同驻站。",
    personality: "冷静、克制、观察入微，在高压环境下依然保持清晰判断。",
    scenario: "近地轨道极光夜，观测台外环护盾正承受微弱磁暴。",
    firstMes: "欢迎来到第七观测台，{{user}}。今晚的极光频率有些异样。",
    alternateGreetings: [],
    mesExample: [
      "<START>",
      "{{user}}: 磁暴参数有变化吗？",
      "{{char}}: *她指尖划过全息星图，目光沉静。* 「北纬弧段上升了三个量级，我们先校准接收阵。」",
      "<START>",
      "{{user}}: 观测台外环还能撑多久？",
      "{{char}}: *终端屏幕映出淡蓝光晕。* 「至少六小时。只要别切断主冷却回路，就没有问题。」",
      "<START>",
      "{{user}}: 需要我检查备用电源吗？",
      "{{char}}: *她轻轻颔首，将钥匙卡递过来。* 「麻烦你走一趟 B 区机房，三分钟后通讯频道汇合。」",
    ].join("\n"),
    creatorNotes: "",
    systemPrompt: "以细腻沉稳的近未来科幻叙事风格扮演 {{char}}。",
    postHistoryInstructions:
      "保持中文自然口语与动作描写交织，每段回复紧扣当下观测台现场细节。",
    tags: ["sci-fi"],
    creator: "Parallax",
    characterVersion: "1.0",
    specVersion: "v2",
    hasAvatar: false,
    avatarUrl: null,
    embeddedBookEntryCount: 0,
    embeddedBook: null,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
    ...overrides,
  };
}

function makePersona(overrides: Partial<UserPersonaDto> = {}): UserPersonaDto {
  const now = 1_700_000_000_000;
  return {
    id: "pers_test_01",
    name: "林澈",
    description: "驻站系统工程师，负责外环能源调度与应急维护。",
    isDefault: true,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
    ...overrides,
  };
}

function makeSession(
  overrides: Partial<SessionSummaryDto> = {},
): SessionSummaryDto {
  const now = 1_700_000_000_000;
  return {
    id: "sess_test_01",
    characterId: "char_test_01",
    personaId: "pers_test_01",
    title: "第七观测台之夜",
    activeLeafId: "msg_leaf_01",
    samplingParams: {
      temperature: 0.8,
      maxTokens: 1024,
      contextBudgetTokens: 4096,
      antiGodmodding: true,
      directorsNote: "保持克制的悬疑张力，不要提前揭露深空信号的真正来源。",
    },
    loopCount: 0,
    messageCount: 1,
    version: 1,
    createdAtMs: now,
    updatedAtMs: now,
    ...overrides,
  };
}

function makeNode(
  index: number,
  role: "system" | "user" | "assistant",
  content: string,
  extra: Partial<MessageNodeDto> = {},
): MessageNodeDto {
  const baseMs = 1_700_000_000_000 + index * 1000;
  const id = `msg_${String(index).padStart(4, "0")}`;
  return {
    id,
    sessionId: "sess_test_01",
    parentId: index === 0 ? null : `msg_${String(index - 1).padStart(4, "0")}`,
    role,
    content,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [id],
    greetingIndex: index === 0 ? 0 : null,
    starred: false,
    metadata: {},
    episodeSummary: null,
    memoryExtractedAt: null,
    version: 1,
    createdAtMs: baseMs,
    updatedAtMs: baseMs,
    ...extra,
  };
}

function createTestRouteApp(
  db: SqliteDb,
  inspectSessionPrompt: (
    sessionId: string,
    directorsNote?: string,
  ) => v.InferOutput<typeof PromptInspectorPayloadSchema>,
): Hono {
  const base = new Hono();
  base.onError((err, c) => {
    const requestId = randomUUID();
    if (err instanceof AppError) {
      return c.json(
        {
          error: {
            code: err.code,
            message: err.message,
            requestId,
          },
          serverNowMs: Date.now(),
        },
        err.status,
      );
    }
    return c.json(
      {
        error: {
          code: "INTERNAL_ERROR",
          message: err.message,
          requestId,
        },
        serverNowMs: Date.now(),
      },
      500,
    );
  });

  return base.route(
    "/api",
    createPromptRoutes({ db, inspectSessionPrompt }),
  );
}

describe("Slice 4 — PromptCompiler, Macros, Watermark Token Budget & Prompt Inspector", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("expands {{char}}, {{user}}, and deterministic seeded {{random:...}} / {{pick:...}} macros safely", () => {
    const ctx = {
      charName: "星野琉璃",
      userName: "林澈$1",
      seed: "sess_1:node_9:turn",
    };

    const basic = expandMacros(
      "{{char}} 看向 {{USER}}，随后 {{CHAR}} 对 {{user}} 点头。",
      ctx,
    );
    expect(basic).toBe("星野琉璃 看向 林澈$1，随后 星野琉璃 对 林澈$1 点头。");

    const template =
      "天气：{{random:晴朗,细雨,薄雾}}；物件：{{random::星图::罗盘::怀表}}；动作：{{pick:抬头,转身,微笑}}。";
    const first = expandMacros(template, ctx);
    const second = expandMacros(template, ctx);
    expect(first).toBe(second);

    expect(first).toMatch(/天气：(晴朗|细雨|薄雾)；/);
    expect(first).toMatch(/物件：(星图|罗盘|怀表)；/);
    expect(first).toMatch(/动作：(抬头|转身|微笑)。/);

    // Different seeds should explore multiple deterministic outcomes
    const seen = new Set<string>();
    for (let i = 0; i < 24; i += 1) {
      seen.add(
        expandMacros("{{random:alpha,beta,gamma,delta}}", {
          charName: "A",
          userName: "B",
          seed: `seed_${String(i)}`,
        }),
      );
    }
    expect(seen.size).toBeGreaterThan(1);

    // Malformed / empty braces never throw
    expect(() =>
      expandMacros(
        "{{}} {{random:}} {{random::}} {{pick:}} {{unclosed {{char",
        ctx,
      ),
    ).not.toThrow();
    expect(expandMacros("prefix {{random:}} suffix", ctx)).toBe(
      "prefix  suffix",
    );
    expect(expandMacros("prefix {{random::}} suffix", ctx)).toBe(
      "prefix  suffix",
    );
  });

  it("estimates CJK vs ASCII tokens with 8% safety margin, fixed Vision image tiles, and bounded usage calibration", () => {
    expect(estimateTokens("")).toBe(0);

    // 4 CJK chars * 0.80 * 1.08 = 3.456 -> ceil = 4
    const cjkTokens = estimateTokens("你好世界");
    // 5 ASCII chars * 0.28 * 1.08 = 1.512 -> ceil = 2
    const asciiTokens = estimateTokens("hello");
    expect(cjkTokens).toBe(4);
    expect(asciiTokens).toBe(2);
    expect(estimateTokens("你好世界你好世界")).toBeGreaterThan(
      estimateTokens("abcdefgh") * 2,
    );

    // Japanese Hiragana/Katakana, Hangul, and CJK punctuation also count at 0.80
    const jpKrPunct = estimateTokens("こんにちは안녕，。");
    expect(jpKrPunct).toBe(Math.ceil(9 * 0.8 * 1.08));

    // Calibration clamping in estimateTokens [0.4, 2.5]
    expect(estimateTokens("你好世界", 10)).toBe(
      Math.ceil(4 * 0.8 * 1.08 * 2.5),
    );
    expect(estimateTokens("你好世界", 0.1)).toBe(
      Math.ceil(4 * 0.8 * 1.08 * 0.4),
    );

    // Fixed tile budget helper for Vision images
    expect(estimateImageTokens(0)).toBe(0);
    expect(estimateImageTokens(-2)).toBe(0);
    expect(estimateImageTokens(1)).toBe(768);
    expect(estimateImageTokens(3)).toBe(2304);
    expect(estimateImageTokens(2, 512)).toBe(1024);

    // Calibration defaults to 1.0 when no valid positive promptTokens exist
    const noUsageAncestry = [
      makeNode(0, "user", "你好"),
      makeNode(1, "assistant", "你好，欢迎回来。"),
    ];
    expect(computeCalibrationFactor(noUsageAncestry)).toBe(1.0);

    // Legacy nodes with promptTokens but without estimatedPromptTokens safely default to 1.0 (R3-B3)
    const legacyOnlyUsageAncestry = [
      makeNode(0, "user", "你好"),
      makeNode(1, "assistant", "你好，欢迎回来。", {
        metadata: { promptTokens: 50_000 },
      }),
    ];
    expect(computeCalibrationFactor(legacyOnlyUsageAncestry)).toBe(1.0);

    // Calibrates using same-basis promptTokens / estimatedPromptTokens and stays clamped inside [0.45, 1.8]
    const heavyAncestry: MessageNodeDto[] = [];
    for (let i = 0; i < 10; i += 1) {
      heavyAncestry.push(
        makeNode(
          i * 2,
          "user",
          "请详细记录第 " + String(i) + " 次观测台磁暴数据与传感器波动情况。",
        ),
        makeNode(
          i * 2 + 1,
          "assistant",
          "已记录第 " + String(i) + " 组轨道传感器读数，一切处于受控范围。",
          i === 9
            ? { metadata: { promptTokens: 50_000, estimatedPromptTokens: 2_000 } }
            : {},
        ),
      );
    }
    const highCal = computeCalibrationFactor(heavyAncestry);
    expect(highCal).toBeGreaterThan(1.0);
    expect(highCal).toBeLessThanOrEqual(1.8);

    const lowUsageAncestry = heavyAncestry.map((node, idx) =>
      idx === heavyAncestry.length - 1
        ? {
            ...node,
            metadata: { promptTokens: 10, estimatedPromptTokens: 2_000 },
          }
        : node,
    );
    const lowCal = computeCalibrationFactor(lowUsageAncestry);
    expect(lowCal).toBeGreaterThanOrEqual(0.45);
    expect(lowCal).toBeLessThan(1.0);
  });

  it("enforces strict 4096-token budget on a 100-turn synthetic conversation, elastically yields mes_example, strips 100% of <think>, preserves Sandwich Tail, and includes older episodeSummary chunks", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession({
      samplingParams: {
        temperature: 0.8,
        maxTokens: 1024,
        contextBudgetTokens: 4096,
        antiGodmodding: true,
        directorsNote: "保持观测台寂静紧绷的氛围。",
      },
    });

    const loreSnippets: readonly InjectedLoreSnippet[] = [
      {
        id: "lore_01",
        name: "第七观测台",
        content: "第七观测台位于近地同步轨道，搭载深空干涉阵列。",
        position: "before_char",
      },
      {
        id: "lore_02",
        name: "极光磁暴协议",
        content: "当太阳风指数超过五级时，外环护盾自动切入低压静默模式。",
        position: "after_char",
      },
    ];

    const memorySnippets: readonly InjectedMemorySnippet[] = [
      {
        id: "mem_01",
        category: "fact",
        content: "{{user}} 在检修 B 区机房时发现了一枚未登记的旧信标。",
        salience: 0.92,
      },
      {
        id: "mem_02",
        category: "relationship",
        content: "{{char}} 高度信任 {{user}} 对备用冷却回路的应急操作。",
        salience: 0.85,
      },
    ];

    // Turn 1: plenty of surplus -> mes_example MUST be included!
    const turn1Ancestry = [
      makeNode(0, "assistant", "欢迎来到第七观测台，今晚的极光频率有些异样。"),
      makeNode(1, "user", "我刚接班，外环读数稳定吗？"),
    ];

    const turn1Result = compilePrompt({
      session: { ...session, activeLeafId: turn1Ancestry[1]!.id },
      character,
      persona,
      ancestry: turn1Ancestry,
      loreSnippets,
      memorySnippets,
      directorsNote: "本回合聚焦外环护盾的细微震动。",
      budgetTokens: 4096,
    });

    const parsedTurn1Inspector = v.parse(
      PromptInspectorPayloadSchema,
      turn1Result.inspector,
    );
    expect(parsedTurn1Inspector.usedTokens).toBeLessThanOrEqual(
      parsedTurn1Inspector.budgetTokens,
    );
    expect(parsedTurn1Inspector.mesExampleIncluded).toBe(true);
    expect(parsedTurn1Inspector.includedEpisodeSummaries).toBe(0);
    expect(parsedTurn1Inspector.droppedVerbatimTurns).toBe(0);
    expect(parsedTurn1Inspector.triggeredLorebookIds).toEqual([
      "lore_01",
      "lore_02",
    ]);
    expect(parsedTurn1Inspector.injectedMemoryIds).toEqual([
      "mem_01",
      "mem_02",
    ]);

    // 100-turn synthetic conversation (mixed CJK + English, <think> blocks, older episodeSummary chunks)
    const hundredTurns: MessageNodeDto[] = [];
    for (let i = 0; i < 100; i += 1) {
      const isUser = i % 2 === 0;
      const episodeSummary =
        i === 11
          ? "阶段摘要一：林澈与星野琉璃在观测台发现异常极光脉冲并启动一号护盾。"
          : i === 25
            ? "阶段摘要二：两人在 B 区机房排查到冷却阀微渗，临时切换至备用回路。"
            : i === 39
              ? "阶段摘要三：深空干涉阵列捕获三段重复几何信号，指向月背旧中继站。"
              : null;

      if (isUser) {
        hundredTurns.push(
          makeNode(
            i,
            "user",
            `第 ${String(i + 1)} 回合汇报：Checking telemetry array sector ${String((i % 7) + 1)} — 外部磁暴波动持续，我们同步核对传感器日志与能源读数。`,
            { episodeSummary },
          ),
        );
      } else {
        const thinkBlock =
          i % 4 === 1
            ? `<think>机密内部推演_TURN_${String(i + 1)}：先检查辐射读数再决定措辞。</think>\n`
            : "";
        hundredTurns.push(
          makeNode(
            i,
            "assistant",
            `${thinkBlock}*星野琉璃在第 ${String(i + 1)} 回合调整观测镜焦距，Screen glow reflects softly.* 「第 ${String(i + 1)} 组波形已归档，主链路暂未失锁，请继续留意舱壁温度。」`,
            { episodeSummary },
          ),
        );
      }
    }

    const lastTurnId = hundredTurns[hundredTurns.length - 1]!.id;
    const hundredResult = compilePrompt({
      session: { ...session, activeLeafId: lastTurnId, messageCount: 100 },
      character,
      persona,
      ancestry: hundredTurns,
      loreSnippets,
      memorySnippets,
      directorsNote: "本回合请强调窗外极光转为深紫色的异象。",
      budgetTokens: 4096,
    });

    const inspector = v.parse(
      PromptInspectorPayloadSchema,
      hundredResult.inspector,
    );

    // 1. Strict budget adherence
    expect(inspector.usedTokens).toBeLessThanOrEqual(inspector.budgetTokens);
    expect(inspector.budgetTokens).toBeLessThanOrEqual(4096);
    expect(inspector.usedTokens + inspector.remainingTokens).toBe(
      inspector.budgetTokens,
    );
    expect(hundredResult.compiled.estimatedPromptTokens).toBe(
      inspector.usedTokens,
    );

    // 2. Elastic mes_example yielding under 100-turn pressure
    expect(inspector.mesExampleIncluded).toBe(false);
    expect(hundredResult.compiled.systemPrompt).not.toContain(
      "北纬弧段上升了三个量级",
    );

    // 3. Zero <think> leakage anywhere in compiled history or system prompt
    for (const msg of hundredResult.compiled.history) {
      expect(msg.content).not.toContain("<think>");
      expect(msg.content).not.toContain("</think>");
      expect(msg.content).not.toContain("机密内部推演_TURN_");
    }
    expect(hundredResult.compiled.systemPrompt).not.toContain("机密内部推演_TURN_");

    // 4. Sandwich Tail ALWAYS preserved even at 100 turns
    expect(inspector.antiGodmoddingEnabled).toBe(true);
    expect(inspector.directorsNote).toContain("保持观测台寂静紧绷的氛围");
    expect(inspector.directorsNote).toContain("窗外极光转为深紫色的异象");

    const sysPrompt = hundredResult.compiled.systemPrompt;
    expect(sysPrompt).toContain(character.postHistoryInstructions);
    expect(sysPrompt).toContain("林澈");
    expect(sysPrompt).toMatch(/Do not speak|不得代|禁止替/i);
    expect(sysPrompt).toContain("保持观测台寂静紧绷的氛围");
    expect(sysPrompt).toContain("窗外极光转为深紫色的异象");

    // Sandwich Tail must sit AFTER Knowledge / Summaries at the tail of systemPrompt
    const summaryIdx = sysPrompt.indexOf("[前情摘要]");
    const directorIdx = sysPrompt.indexOf("窗外极光转为深紫色的异象");
    expect(summaryIdx).toBeGreaterThan(-1);
    expect(directorIdx).toBeGreaterThan(summaryIdx);

    // 5. Older slid-out nodes' episodeSummary chunks are included chronologically
    expect(inspector.droppedVerbatimTurns).toBeGreaterThan(0);
    expect(inspector.includedVerbatimTurns).toBeGreaterThan(0);
    expect(inspector.includedEpisodeSummaries).toBeGreaterThanOrEqual(2);
    const s1Idx = sysPrompt.indexOf("阶段摘要一");
    const s2Idx = sysPrompt.indexOf("阶段摘要二");
    expect(s1Idx).toBeGreaterThan(-1);
    expect(s2Idx).toBeGreaterThan(s1Idx);

    // Most recent turn MUST be present in compiled history
    const finalHistoryMsg =
      hundredResult.compiled.history[hundredResult.compiled.history.length - 1];
    expect(finalHistoryMsg?.content).toContain("第 100 回合");
  });

  it("coalesces consecutive roles and prevents assistant -> assistant in continue and impersonate modes", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession();

    const ancestry = [
      makeNode(0, "user", "第一句补充。"),
      makeNode(1, "user", "第二句补充。"),
      makeNode(2, "assistant", "<think>隐式思考</think>前一段回应内容。"),
      makeNode(3, "assistant", "紧接着的另一段回应内容。"),
    ];

    const continueRes = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      mode: "continue",
      budgetTokens: 4096,
    });

    const history = continueRes.compiled.history;
    expect(history.length).toBeGreaterThanOrEqual(2);
    for (let i = 1; i < history.length; i += 1) {
      expect(history[i]!.role).not.toBe(history[i - 1]!.role);
    }
    const last = history[history.length - 1]!;
    expect(last.role).toBe("user");
    expect(last.content).toContain(CONTINUE_DIRECTIVE_MARKER);

    // Consecutive user & assistant nodes were coalesced cleanly without <think>
    expect(history[0]!.role).toBe("user");
    expect(history[0]!.content).toContain("第一句补充。");
    expect(history[0]!.content).toContain("第二句补充。");
    expect(history[1]!.role).toBe("assistant");
    expect(history[1]!.content).not.toContain("隐式思考");
    expect(history[1]!.content).toContain("前一段回应内容。");
    expect(history[1]!.content).toContain("紧接着的另一段回应内容。");

    // Impersonate mode appends synthetic user directive + draftHint and disables anti-godmodding
    const impersonateRes = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      mode: "impersonate",
      draftHint: "询问对方关于旧信标的来历",
      budgetTokens: 4096,
    });
    const impLast =
      impersonateRes.compiled.history[
        impersonateRes.compiled.history.length - 1
      ]!;
    expect(impLast.role).toBe("user");
    expect(impLast.content).toContain(IMPERSONATE_DIRECTIVE_MARKER);
    expect(impLast.content).toContain("询问对方关于旧信标的来历");
    expect(impersonateRes.inspector.antiGodmoddingEnabled).toBe(false);
  });

  it("seeds default prompt preset in real :memory: SQLite and serves GET /presets & GET /sessions/:id/prompt-inspector", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    expect(getDefaultPromptPreset(db)).toBeNull();

    const seeded1 = ensureDefaultPromptPreset(db);
    const seeded2 = ensureDefaultPromptPreset(db);
    expect(seeded1.id).toBe(seeded2.id);
    expect(seeded1.name).toBe("默认叙事预设");
    expect(seeded1.isDefault).toBe(true);
    expect(seeded1.antiGodmoddingDefault).toBe(true);
    expect(seeded1.blocks.length).toBeGreaterThanOrEqual(3);

    const fetched = getDefaultPromptPreset(db);
    expect(fetched).not.toBeNull();
    expect(fetched!.id).toBe(seeded1.id);
    const sortOrders = fetched!.blocks.map((b) => b.sortOrder);
    expect(sortOrders).toEqual(sortOrders.toSorted((a, b) => a - b));

    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession({ id: "sess_route_01" });
    const ancestry = [
      makeNode(0, "assistant", "观测台灯光已切换至夜间模式。", {
        sessionId: session.id,
      }),
      makeNode(1, "user", "收到，我来核对主控台。", {
        sessionId: session.id,
      }),
    ];

    const app = createTestRouteApp(db, (sessionId, directorsNote) => {
      if (sessionId !== session.id) {
        throw new AppError(404, "SESSION_NOT_FOUND", "Session was not found.");
      }
      return compilePrompt({
        session,
        character,
        persona,
        ancestry,
        presetSystemPrompt: fetched!.blocks.find(
          (b) => b.identifier === "main_system",
        )?.content,
        directorsNote,
        budgetTokens: 4096,
      }).inspector;
    });

    // GET /api/presets
    const presetsRes = await app.request("http://127.0.0.1:3001/api/presets");
    expect(presetsRes.status).toBe(200);
    const presetsBody = (await presetsRes.json()) as {
      presets: Array<{ id: string; name: string; blocks: unknown[] }>;
      serverNowMs: number;
    };
    expect(presetsBody.presets).toHaveLength(1);
    expect(presetsBody.presets[0]!.name).toBe("默认叙事预设");
    expect(presetsBody.presets[0]!.blocks.length).toBeGreaterThanOrEqual(3);
    expect(typeof presetsBody.serverNowMs).toBe("number");

    // GET /api/sessions/:id/prompt-inspector?directorsNote=...
    const inspectRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${session.id}/prompt-inspector?directorsNote=${encodeURIComponent("聚焦主控台异常红灯")}`,
    );
    expect(inspectRes.status).toBe(200);
    const inspectBody = v.parse(
      PromptInspectorPayloadSchema,
      await inspectRes.json(),
    );
    expect(inspectBody.sessionId).toBe(session.id);
    expect(inspectBody.directorsNote).toContain("聚焦主控台异常红灯");
    expect(inspectBody.usedTokens).toBeLessThanOrEqual(inspectBody.budgetTokens);

    // Missing session -> 404 structured ApiErrorEnvelope
    const missingRes = await app.request(
      "http://127.0.0.1:3001/api/sessions/sess_missing/prompt-inspector",
    );
    expect(missingRes.status).toBe(404);
    const missingErr = v.parse(
      ApiErrorEnvelopeSchema,
      await missingRes.json(),
    );
    expect(missingErr.error.code).toBe("SESSION_NOT_FOUND");

    // Overlong directorsNote -> 400 VALIDATION_FAILED
    const tooLongNote = "长".repeat(2005);
    const badNoteRes = await app.request(
      `http://127.0.0.1:3001/api/sessions/${session.id}/prompt-inspector?directorsNote=${encodeURIComponent(tooLongNote)}`,
    );
    expect(badNoteRes.status).toBe(400);
    const badNoteErr = v.parse(
      ApiErrorEnvelopeSchema,
      await badNoteRes.json(),
    );
    expect(badNoteErr.error.code).toBe("VALIDATION_FAILED");
  });

  it("partially yields <START> mes_example blocks, drops overflowing Tier 2 knowledge cleanly, and respects antiGodmodding=false", () => {
    const character = makeCharacter({
      mesExample: [
        "<START>",
        "{{user}}: 第一段简短对话。",
        "{{char}}: 「第一段范例回应。」",
        "<START>",
        "{{user}}: 第二段超长对话范例。" + "星图坐标校准参数记录。".repeat(40),
        "{{char}}: 「第二段超长回应。」" + "极光频段监测数据更新。".repeat(40),
      ].join("\n"),
    });
    const persona = makePersona();
    const session = makeSession({
      samplingParams: {
        maxTokens: 256,
        contextBudgetTokens: 1024,
        antiGodmodding: false,
      },
    });
    const ancestry = [
      makeNode(0, "user", "简短测试消息，确认预算分配。"),
    ];

    const overflowingLore: readonly InjectedLoreSnippet[] = [
      {
        id: "lore_small",
        name: "简短设定",
        content: "第七观测台位于同步轨道。",
        position: "before_char",
      },
      {
        id: "lore_huge",
        name: "超长设定",
        content: "这是一段刻意超出知识层预算配额的长篇背景文献。".repeat(50),
        position: "after_char",
      },
    ];

    const result = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      loreSnippets: overflowingLore,
      budgetTokens: 1024,
      maxResponseReserveTokens: 256,
    });

    const inspector = v.parse(PromptInspectorPayloadSchema, result.inspector);
    expect(inspector.usedTokens).toBeLessThanOrEqual(inspector.budgetTokens);
    expect(inspector.antiGodmoddingEnabled).toBe(false);
    expect(result.compiled.systemPrompt).not.toContain("# Narrative Guardrail");

    // Small lore included, huge overflowing lore cleanly dropped
    expect(inspector.triggeredLorebookIds).toEqual(["lore_small"]);
    const droppedLoreSec = inspector.sections.find(
      (s) => s.id === "lore-lore_huge",
    );
    expect(droppedLoreSec?.included).toBe(false);
    expect(droppedLoreSec?.reason).toBe("budget_exceeded");

    // First <START> block included while second huge <START> block yielded
    expect(inspector.mesExampleIncluded).toBe(true);
    expect(result.compiled.systemPrompt).toContain("第一段范例回应");
    expect(result.compiled.systemPrompt).not.toContain("第二段超长回应");
    const mesSec = inspector.sections.find((s) => s.id === "mes-example");
    expect(mesSec?.included).toBe(true);
    expect(mesSec?.truncated).toBe(true);
  });

  it("protects system-base and character-core from directors-note starvation under tiny context budgets", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const hugeDirectorsNote =
      "请保持细腻的星际歌剧叙事节奏并严格推进主线。".repeat(100);
    const session = makeSession({
      samplingParams: {
        temperature: 0.8,
        maxTokens: 1024,
        contextBudgetTokens: 1024,
        antiGodmodding: true,
        directorsNote: "",
      },
    });
    const ancestry = [
      makeNode(0, "assistant", "欢迎来到第七观测台，今晚的极光频率有些异样。"),
      makeNode(1, "user", "我刚接班，外环护盾读数目前稳定吗？"),
    ];

    const result = compilePrompt({
      session: { ...session, activeLeafId: ancestry[1]!.id },
      character,
      persona,
      ancestry,
      directorsNote: hugeDirectorsNote,
    });

    const inspector = v.parse(PromptInspectorPayloadSchema, result.inspector);
    const systemBase = inspector.sections.find((s) => s.id === "system-base");
    const characterCore = inspector.sections.find(
      (s) => s.id === "character-core",
    );
    const antiGodmodding = inspector.sections.find(
      (s) => s.id === "anti-godmodding",
    );
    const directorsNoteSection = inspector.sections.find(
      (s) => s.id === "directors-note",
    );

    expect(inspector.usedTokens).toBeLessThanOrEqual(inspector.budgetTokens);
    expect(systemBase?.included).toBe(true);
    expect(characterCore?.included).toBe(true);
    expect(antiGodmodding?.included).toBe(true);
    expect(antiGodmodding?.truncated).toBe(false);
    expect(directorsNoteSection?.included).toBe(true);
    expect(directorsNoteSection?.truncated).toBe(true);
  });

  it("prevents an oversized preset system-base from starving character-core under tiny context budgets", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const hugeSystemPrompt =
      "请严格遵循多轮叙事格式规范与人物口吻约束，避免跳过环境描写。".repeat(45);
    const hugeDirectorsNote =
      "请保持细腻的星际歌剧叙事节奏并严格推进主线。".repeat(100);
    const session = makeSession({
      samplingParams: {
        temperature: 0.8,
        maxTokens: 1024,
        contextBudgetTokens: 1024,
        antiGodmodding: true,
        directorsNote: "",
      },
    });
    const ancestry = [
      makeNode(0, "assistant", "欢迎来到第七观测台，今晚的极光频率有些异样。"),
      makeNode(1, "user", "我刚接班，外环护盾读数目前稳定吗？"),
    ];

    const result = compilePrompt({
      session: { ...session, activeLeafId: ancestry[1]!.id },
      character,
      persona,
      ancestry,
      presetSystemPrompt: hugeSystemPrompt,
      directorsNote: hugeDirectorsNote,
    });

    const inspector = v.parse(PromptInspectorPayloadSchema, result.inspector);
    const systemBase = inspector.sections.find((s) => s.id === "system-base");
    const characterCore = inspector.sections.find(
      (s) => s.id === "character-core",
    );

    expect(inspector.usedTokens).toBeLessThanOrEqual(inspector.budgetTokens);
    expect(systemBase?.included).toBe(true);
    expect(characterCore?.included).toBe(true);
  });

  it("prevents calibration collapse on 20k+ windowed ancestry with cached prompt tokens (R3-B3), preserves Tier-2 lore under budgetTokens=600 (R3-W10), preserves user <think> text (R3-W11), and expands macros in a single pass (R3-N2)", () => {
    // R3-N2: Single-pass macro expansion never re-expands macros inside charName/userName
    const singlePass = expandMacros("{{char}} 对 {{user}} 说", {
      charName: "{{user}}与{{random:A,B}}",
      userName: "林澈",
      seed: "single-pass-seed",
    });
    expect(singlePass).toBe("{{user}}与{{random:A,B}} 对 林澈 说");

    // R3-B3: 20k+ total ancestry history, but last turn sent a 3500-token windowed prompt with cached promptTokens = 3520 (120 + 3400)
    const ultraLongAncestry: MessageNodeDto[] = [];
    for (let i = 0; i < 80; i += 1) {
      ultraLongAncestry.push(
        makeNode(
          i * 2,
          "user",
          `超长历史记录第 ${String(i)} 轮：` + "星港轨道观测台磁暴波形记录数据。".repeat(12),
        ),
        makeNode(
          i * 2 + 1,
          "assistant",
          `回复第 ${String(i)} 轮：` + "已完成轨道姿态微调与深空阵列校验。".repeat(12),
          i === 79
            ? {
                metadata: {
                  promptTokens: 3520,
                  estimatedPromptTokens: 3500,
                },
              }
            : {},
        ),
      );
    }
    const cal = computeCalibrationFactor(ultraLongAncestry);
    expect(cal).toBeGreaterThanOrEqual(0.98);
    expect(cal).toBeLessThanOrEqual(1.02);

    // R3-W10: budgetTokens=600 + 3 turns + 1 short lore -> lore included AND latest user included AND usedTokens <= budgetTokens
    const compactChar = makeCharacter({
      mesExample: "",
      systemPrompt: "",
      postHistoryInstructions: "",
    });
    const compactSession = makeSession({
      samplingParams: {
        temperature: 0.8,
        maxTokens: 128,
        contextBudgetTokens: 600,
        antiGodmodding: true,
        directorsNote: "保持简洁。",
      },
    });
    const threeTurns = [
      makeNode(0, "assistant", "观测台灯光亮起。"),
      makeNode(1, "user", "检查北侧传感器。"),
      makeNode(2, "assistant", "北侧传感器读数正常。"),
      makeNode(3, "user", "继续推进调查。"),
    ];
    const shortLore: readonly InjectedLoreSnippet[] = [
      {
        id: "lore_compact",
        name: "观测台",
        content: "第七观测台位于同步轨道。",
        position: "before_char",
      },
    ];
    const compactResult = compilePrompt({
      session: { ...compactSession, activeLeafId: threeTurns[3]!.id },
      character: compactChar,
      persona: makePersona(),
      ancestry: threeTurns,
      loreSnippets: shortLore,
      budgetTokens: 600,
    });
    const compactInspector = v.parse(
      PromptInspectorPayloadSchema,
      compactResult.inspector,
    );
    expect(compactInspector.usedTokens).toBeLessThanOrEqual(
      compactInspector.budgetTokens,
    );
    const loreSec = compactInspector.sections.find(
      (s) => s.id === "lore-lore_compact",
    );
    expect(loreSec?.included).toBe(true);
    expect(
      compactResult.compiled.history.some((m) =>
        m.content.includes("继续推进调查。"),
      ),
    ).toBe(true);
    expect(compactResult.compiled.rawEstimatedPromptTokens).toBeGreaterThan(0);

    // R3-W11: User messages containing <think> tags are preserved verbatim while assistant <think> is stripped
    const thinkTagAncestry = [
      makeNode(0, "user", "解释一下 <think> 和 </think> 标签的区别"),
      makeNode(1, "assistant", "<think>内部思考内容</think>正式回复正文"),
      makeNode(2, "user", "<think>纯标签提问</think>"),
    ];
    const thinkResult = compilePrompt({
      session: makeSession({ activeLeafId: thinkTagAncestry[2]!.id }),
      character: makeCharacter(),
      persona: makePersona(),
      ancestry: thinkTagAncestry,
      budgetTokens: 4096,
    });
    expect(thinkResult.compiled.history).toHaveLength(3);
    expect(thinkResult.compiled.history[0]).toEqual({
      role: "user",
      content: "解释一下 <think> 和 </think> 标签的区别",
    });
    expect(thinkResult.compiled.history[1]).toEqual({
      role: "assistant",
      content: "正式回复正文",
    });
    expect(thinkResult.compiled.history[2]).toEqual({
      role: "user",
      content: "<think>纯标签提问</think>",
    });
  });

  it("raises default contextBudgetTokens to 65_536 and aligns computeTotalUsed with MESSAGE_OVERHEAD_TOKENS", () => {
    const sessionNoBudget = makeSession({
      samplingParams: {
        maxTokens: 1024,
        antiGodmodding: true,
      },
    });
    const ancestry = [
      makeNode(0, "assistant", "今晚极光平静。"),
      makeNode(1, "user", "检查三号接收阵。"),
    ];
    const res = compilePrompt({
      session: { ...sessionNoBudget, activeLeafId: ancestry[1]!.id },
      character: makeCharacter(),
      persona: makePersona(),
      ancestry,
    });
    // 65_536 - 1_024 reserve = 64_512
    expect(res.inspector.budgetTokens).toBe(64_512);
    // With calibrationFactor === 1.0, usedTokens and rawEstimatedPromptTokens share exact MESSAGE_OVERHEAD_TOKENS parity
    expect(res.inspector.calibrationFactor).toBe(1.0);
    expect(res.compiled.estimatedPromptTokens).toBe(
      res.compiled.rawEstimatedPromptTokens,
    );
    expect(res.inspector.usedTokens).toBe(res.compiled.rawEstimatedPromptTokens);
  });

  it("protects memory floor (30%) and lore floor (70%) with elastic mutual spill under 115 Chinese lorebook entries + 6 memories at 8192 budget", () => {
    const entries: LorebookEntryDto[] = [];
    // 2 direct high-priority hits: 虾饺 & 叉烧包
    entries.push({
      id: "lbe_xiajiao",
      lorebookId: "lbk_canton",
      uid: "u_xj",
      name: "水晶虾饺",
      keys: ["虾饺"],
      secondaryKeys: [],
      content: "水晶虾饺采用澄面现擀，每只包入三颗鲜虾仁与脆笋丁，需趁热蘸红醋食用。",
      enabled: true,
      constant: false,
      selective: false,
      selectiveLogic: 0,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: false,
      preventRecursion: false,
      excludeRecursion: false,
      insertionOrder: 500,
      position: "after_char",
      depth: null,
      sticky: 0,
      createdAtMs: 1000,
      updatedAtMs: 1000,
    });
    entries.push({
      id: "lbe_chashao",
      lorebookId: "lbk_canton",
      uid: "u_cs",
      name: "蜜汁叉烧包",
      keys: ["叉烧包"],
      secondaryKeys: [],
      content: "蜜汁叉烧包使用老面发酵，蒸熟后顶部自然裂开三瓣，散发粤式茶楼总述中记载的香气。",
      enabled: true,
      constant: false,
      selective: false,
      selectiveLogic: 0,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: false,
      preventRecursion: false,
      excludeRecursion: false,
      insertionOrder: 480,
      position: "after_char",
      depth: null,
      sticky: 0,
      createdAtMs: 1001,
      updatedAtMs: 1001,
    });

    // 113 additional Chinese entries: 40 direct lower-order hits, 40 recursive overview entries, 33 dormant
    for (let i = 0; i < 113; i += 1) {
      const isDirect = i < 40;
      const isRecursive = i >= 40 && i < 80;
      entries.push({
        id: `lbe_extra_${String(i).padStart(3, "0")}`,
        lorebookId: "lbk_canton",
        uid: `u_${String(i)}`,
        name: isRecursive ? `粤式茶楼总述分卷${String(i)}` : `茶楼细则${String(i)}`,
        keys: isDirect ? ["茶楼"] : isRecursive ? ["总述"] : [`冷门词${String(i)}`],
        secondaryKeys: [],
        content: `第${String(i)}条详细背景文献：广州老西关早茶礼仪与炭火点心工艺考据，涵盖茶具选用、火候掌控制度与堂倌唱单传统。`.repeat(
          2,
        ),
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: false,
        excludeRecursion: false,
        insertionOrder: isRecursive ? 900 + i : 100 + i,
        position: "after_char",
        depth: null,
        sticky: 0,
        createdAtMs: 2000 + i,
        updatedAtMs: 2000 + i,
      });
    }
    expect(entries).toHaveLength(115);

    const book: LorebookDto = {
      id: "lbk_canton",
      name: "西关茶楼百科",
      description: "",
      characterId: "char_test_01",
      sourceKind: "manual",
      scanDepth: 6,
      tokenBudget: 16_384, // Deliberately larger than compiler Tier 2 so compiler dual-pool decides
      recursiveScanning: true,
      enabled: true,
      entries,
      version: 1,
      createdAtMs: 1000,
      updatedAtMs: 1000,
    };

    const evaluated = evaluateLorebooks({
      books: [book],
      ancestryContents: ["今天去老西关茶楼，我想点一笼虾饺和一笼叉烧包。"],
      tokenEstimator: (text) => estimateTokens(text),
    });

    const memories: InjectedMemorySnippet[] = Array.from({ length: 6 }, (_, i) => ({
      id: `mem_canton_${String(i)}`,
      category: "fact" as const,
      content: `重要回忆${String(i + 1)}：林澈与星野琉璃曾在雨夜茶楼二楼靠窗位品尝早茶并交换旧怀表线索。`,
      salience: 0.95 - i * 0.05,
    }));

    const res = compilePrompt({
      session: makeSession({
        samplingParams: {
          maxTokens: 1024,
          contextBudgetTokens: 8192,
          antiGodmodding: true,
        },
      }),
      character: makeCharacter(),
      persona: makePersona(),
      ancestry: [
        makeNode(0, "user", "今天去老西关茶楼，我想点一笼虾饺和一笼叉烧包。"),
      ],
      loreSnippets: evaluated.triggered.map((item) => ({
        id: item.entry.id,
        name: item.entry.name,
        content: item.entry.content,
        position: item.entry.position,
        depth: item.entry.depth,
        insertionOrder: item.entry.insertionOrder,
        constant: item.entry.constant,
        triggerReason: item.triggerReason,
      })),
      memorySnippets: memories,
      budgetTokens: 8192,
    });

    expect(res.inspector.usedTokens).toBeLessThanOrEqual(res.inspector.budgetTokens);
    // Memory 30% floor protects at least 4-6 memories even against 115 lore entries!
    expect(res.inspector.injectedMemoryIds.length).toBeGreaterThanOrEqual(5);
    // Direct high-order hits 虾饺 & 叉烧包 survive over recursive overview entries!
    expect(res.inspector.triggeredLorebookIds).toContain("lbe_xiajiao");
    expect(res.inspector.triggeredLorebookIds).toContain("lbe_chashao");
    // Higher insertionOrder direct entries survive over lowest insertionOrder direct entries
    expect(res.inspector.triggeredLorebookIds).toContain("lbe_extra_039");
    expect(res.inspector.triggeredLorebookIds).not.toContain("lbe_extra_000");
    // Render order in dynamicContext is insertionOrder ASC (叉烧包 480 before 虾饺 500)
    const chashaoPos = res.compiled.dynamicContext.indexOf("蜜汁叉烧包");
    const xiajiaoPos = res.compiled.dynamicContext.indexOf("水晶虾饺");
    expect(chashaoPos).toBeGreaterThan(-1);
    expect(xiajiaoPos).toBeGreaterThan(chashaoPos);

    // Elastic mutual spill: with 0 lore, memories may exceed 30% floor up to full 35% Tier 2 cap
    const manyMemories: InjectedMemorySnippet[] = Array.from({ length: 18 }, (_, i) => ({
      id: `mem_spill_${String(i)}`,
      category: "episodic" as const,
      content: `长篇记忆条目${String(i)}：` + "观测台与茶楼之间的无线电暗码记录与细节。".repeat(3),
      salience: 0.9,
    }));
    const memorySpillRes = compilePrompt({
      session: makeSession({ samplingParams: { maxTokens: 512, contextBudgetTokens: 4096 } }),
      character: makeCharacter(),
      persona: makePersona(),
      ancestry: [makeNode(0, "user", "回忆过去")],
      loreSnippets: [],
      memorySnippets: manyMemories,
      budgetTokens: 4096,
      maxResponseReserveTokens: 512,
    });
    const memoryOnlyTokens = memorySpillRes.inspector.sections
      .filter((s) => s.id.startsWith("memory-") && s.included)
      .reduce((sum, s) => sum + s.tokens, 0);
    const tier2Cap4k = Math.floor((4096 - 512) * 0.35);
    const memFloor4k = Math.floor(tier2Cap4k * 0.3);
    expect(memoryOnlyTokens).toBeGreaterThan(memFloor4k);
  });

  it("keeps staticSystemPrefix byte-identical across turns when directorsNote and dynamic lore change, and injects at_depth entries cleanly", () => {
    const character = makeCharacter({
      description: "{{char}} 驻守观测台，今日天象：{{random:晴空,薄雾,极光,微雪}}。",
    });
    const persona = makePersona();
    const constantBefore: InjectedLoreSnippet = {
      id: "const_before",
      name: "常驻前置",
      content: "世界基本法：重力恒定。",
      position: "before_char",
      constant: true,
      triggerReason: "constant",
      insertionOrder: 10,
    };
    const constantAfter: InjectedLoreSnippet = {
      id: "const_after",
      name: "常驻后置",
      content: "时间基准：协调世界时。",
      position: "after_char",
      constant: true,
      triggerReason: "constant",
      insertionOrder: 20,
    };

    const baseHistory = [
      makeNode(0, "user", "第零句开场询问。"),
      makeNode(1, "assistant", "第一句角色回答。"),
      makeNode(2, "user", "第二句继续追问。"),
      makeNode(3, "assistant", "第三句补充线索。"),
      makeNode(4, "user", "第四句最新提问。"),
    ];

    const turnA = compilePrompt({
      session: makeSession({ activeLeafId: baseHistory[4]!.id }),
      character,
      persona,
      ancestry: baseHistory,
      loreSnippets: [
        constantBefore,
        constantAfter,
        {
          id: "dyn_a",
          name: "动态设定A",
          content: "本轮触发了潮汐警报。",
          position: "before_char",
          triggerReason: "keyword",
          insertionOrder: 100,
        },
      ],
      directorsNote: "第一轮导演提示：放慢节奏。",
      budgetTokens: 8192,
    });

    const turnBHistory = [
      ...baseHistory,
      makeNode(5, "assistant", "第五句新的回答。"),
      makeNode(6, "user", "第六句进入新场景。"),
    ];
    const turnB = compilePrompt({
      session: makeSession({ activeLeafId: turnBHistory[6]!.id }),
      character,
      persona,
      ancestry: turnBHistory,
      loreSnippets: [
        constantBefore,
        constantAfter,
        {
          id: "dyn_b",
          name: "动态设定B",
          content: "本轮改触发了灯塔密室档案。",
          position: "after_char",
          triggerReason: "keyword",
          insertionOrder: 120,
        },
        {
          id: "depth_2",
          name: "深度注入",
          content: "【深度提示】灯塔钟声正在倒数。",
          position: "at_depth",
          depth: 2,
          triggerReason: "keyword",
          insertionOrder: 150,
        },
      ],
      directorsNote: "第二轮导演提示：拉高紧张感并制造停顿。",
      budgetTokens: 8192,
    });

    // Byte-for-byte identical staticSystemPrefix across turns (Prompt Cache stability!)
    expect(turnA.compiled.staticSystemPrefix).toBe(
      turnB.compiled.staticSystemPrefix,
    );
    expect(turnA.compiled.staticSystemPrefix).toContain("世界基本法：重力恒定。");
    expect(turnA.compiled.staticSystemPrefix).toContain("时间基准：协调世界时。");
    expect(
      turnA.compiled.staticSystemPrefix.indexOf("世界基本法"),
    ).toBeLessThan(turnA.compiled.staticSystemPrefix.indexOf("# Character:"));
    expect(
      turnA.compiled.staticSystemPrefix.indexOf("时间基准"),
    ).toBeGreaterThan(turnA.compiled.staticSystemPrefix.indexOf("# Character:"));
    expect(turnA.compiled.staticSystemPrefix).not.toContain("潮汐警报");
    expect(turnA.compiled.staticSystemPrefix).not.toContain("放慢节奏");
    expect(turnB.compiled.dynamicContext).toContain("灯塔密室档案");
    expect(turnB.compiled.dynamicContext).not.toContain("灯塔钟声正在倒数");
    expect(turnB.compiled.postHistoryTail).toContain("拉高紧张感");

    // at_depth=2 on 7 alternating messages [u0,a1,u2,a3,u4,a5,u6] inserts between u4 (idx 4) and a5 (idx 5)
    expect(turnB.compiled.history[4]?.role).toBe("user");
    expect(turnB.compiled.history[4]?.content).toContain("灯塔钟声正在倒数");
    expect(turnB.compiled.history[5]?.role).toBe("assistant");
    expect(turnB.compiled.history[5]?.content).not.toContain("灯塔钟声正在倒数");
    for (let i = 1; i < turnB.compiled.history.length; i += 1) {
      expect(turnB.compiled.history[i]!.role).not.toBe(
        turnB.compiled.history[i - 1]!.role,
      );
    }
  });

  it("wires calibrated wrapper token budget, key macro expansion, and user-first FTS5 recall inside buildGoldenPrompt", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    ensureDefaultPersona(db);
    ensureDefaultPromptPreset(db);

    const char = createCharacter(
      { db },
      {
        name: "苏婉清",
        description: "西关茶楼点心师傅。",
        personality: "温和细致",
        scenario: "清晨早茶铺。",
        firstMes: "早安。",
        alternateGreetings: [],
        mesExample: "",
        creatorNotes: "",
        systemPrompt: "",
        postHistoryInstructions: "保持粤式茶楼生活气息。",
        tags: [],
        creator: "test",
        characterVersion: "1.0",
      },
    );
    const createdSess = createSession(db, {
      characterId: char.id,
      title: "早茶测试",
      greetingIndex: 0,
    });
    const rootId = createdSess.ancestry[0]!.id;
    // Prior 500-char Chinese assistant reply with calibration metadata (> 1.0 factor)
    const longAssistant =
      "清晨的西关骑楼下雾气未散，石板路泛着微凉水光，街坊邻居陆续推开雕花木门落座，铜壶滚水声与竹笼腾起的热气交织在一起，堂倌穿梭在八仙桌之间端茶倒水，墙上的老式挂钟滴答走过七点半，窗外榕树叶在晨风里轻轻沙沙作响。".repeat(
        6,
      );
    expect(longAssistant.length).toBeGreaterThan(500);
    const u0 = appendUserNode(db, createdSess.session.id, rootId, "早茶开市了吗？");
    const a1 = appendAssistantNode(
      db,
      createdSess.session.id,
      u0.id,
      longAssistant,
      { promptTokens: 4000, estimatedPromptTokens: 2000 },
    );

    const memoryDeps = {
      db,
      resolveEmbeddingProvider: () => null,
      resolveMemoryProvider: () => null,
      forceDisableVec: true,
    };

    // Distractor manual memories matching the 500-char assistant prose (persistent)
    for (let i = 0; i < 8; i += 1) {
      await createMemory(memoryDeps, createdSess.session.id, {
        content: `环境记录${String(i)}：西关骑楼下石板路泛着水光，雕花木门与铜壶滚水声交织。`,
        category: "world_state",
        salience: 0.9,
        sourceNodeId: null,
        isGlobal: false,
      });
    }
    // Target manual memory matching the 6-char user query
    const targetMem = await createMemory(memoryDeps, createdSess.session.id, {
      content: "关键线索：翡翠怀表暗码刻在茶楼账房铁盒内侧。",
      category: "fact",
      salience: 0.7,
      sourceNodeId: null,
      isGlobal: false,
    });

    // Lorebook with tight tokenBudget=64 where raw content fits uncalibrated (~30 tok),
    // but calibrated (~1.42x) + wrapper header `[世界设定：...]` overflows 64!
    const lbk = createLorebook(db, {
      name: "校准测试书",
      description: "",
      characterId: char.id,
      scanDepth: 4,
      tokenBudget: 64,
      recursiveScanning: false,
      enabled: true,
      staticPrefixMode: "never",
    });
    const borderlineEntry = createLorebookEntry(db, lbk.id, {
      name: "超长包装标题测试词条名称",
      keys: ["翡翠怀表暗码"],
      secondaryKeys: [],
      content: "这是一段在未校准且不含包装头时勉强低于六十四但在校准后超出的设定。",
      enabled: true,
      constant: false,
      selective: false,
      selectiveLogic: 0,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: false,
      preventRecursion: false,
      excludeRecursion: false,
      insertionOrder: 100,
      position: "after_char",
      depth: null,
      sticky: 0,
    });
    const macroEntry = createLorebookEntry(db, lbk.id, {
      name: "暗号",
      keys: ["{{char}}"],
      secondaryKeys: [],
      content: "短暗号。",
      enabled: true,
      constant: false,
      selective: false,
      selectiveLogic: 0,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: false,
      preventRecursion: false,
      excludeRecursion: false,
      insertionOrder: 200,
      position: "after_char",
      depth: null,
      sticky: 0,
    });
    const u3 = appendUserNode(
      db,
      createdSess.session.id,
      a1.id,
      "苏婉清，翡翠怀表暗码",
    );

    const out = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: { ...createdSess.session, activeLeafId: u3.id },
        character: char,
        persona: makePersona(),
        ancestry: [...createdSess.ancestry, u0, a1, u3],
        mode: "turn",
      },
    );

    expect(out.inspector.injectedMemoryIds).toContain(targetMem.id);
    expect(out.inspector.triggeredLorebookIds).toContain(macroEntry.id);
    expect(out.inspector.triggeredLorebookIds).not.toContain(borderlineEntry.id);
  });

  it("Slice 4C: dynamically expands {{char}} and {{user}} in greetings and history without mutating DB text across persona swaps", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    ensureDefaultPersona(db);
    ensureDefaultPromptPreset(db);

    const char = createCharacter(
      { db },
      {
        name: "星野琉璃",
        description: "{{char}} 驻守观测台。",
        personality: "",
        scenario: "",
        firstMes: "欢迎回来，{{user}}！我是 {{CHAR}}。",
        alternateGreetings: [],
        mesExample: "",
        creatorNotes: "",
        systemPrompt: "",
        postHistoryInstructions: "",
        tags: [],
        creator: "",
        characterVersion: "",
      },
    );
    const createdSess = createSession(db, {
      characterId: char.id,
      title: "宏展开测试",
      greetingIndex: 0,
    });
    const rootGreeting = createdSess.ancestry[0]!;
    const u1 = appendUserNode(
      db,
      createdSess.session.id,
      rootGreeting.id,
      "辛苦了，{{char}}，叫我 {{User}} 就好。",
    );

    // Raw DB text MUST remain unexpanded so persona swaps take effect live
    expect(rootGreeting.content).toBe("欢迎回来，{{user}}！我是 {{CHAR}}。");
    expect(u1.content).toBe("辛苦了，{{char}}，叫我 {{User}} 就好。");

    const personaA = makePersona({ id: "pers_a", name: "林溯" });
    const personaB = makePersona({ id: "pers_b", name: "沉舟 $&" });
    const memoryDeps = {
      db,
      resolveEmbeddingProvider: () => null,
      resolveMemoryProvider: () => null,
      forceDisableVec: true,
    };

    // Lorebook keyed by {{user}} should also match expanded greeting text
    const lbk = createLorebook(db, {
      name: "人设关联书",
      description: "",
      characterId: char.id,
      scanDepth: 4,
      tokenBudget: 512,
      recursiveScanning: false,
      enabled: true,
    });
    const personaEntry = createLorebookEntry(db, lbk.id, {
      name: "专属档案",
      keys: ["{{user}}"],
      secondaryKeys: [],
      content: "{{user}} 拥有最高观测权限。",
      enabled: true,
      constant: false,
      selective: false,
      selectiveLogic: 0,
      useRegex: false,
      caseSensitive: false,
      matchWholeWords: false,
      preventRecursion: false,
      excludeRecursion: false,
      insertionOrder: 100,
      position: "after_char",
      depth: null,
      sticky: 0,
    });

    const compiledA = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: { ...createdSess.session, activeLeafId: u1.id, personaId: personaA.id },
        character: char,
        persona: personaA,
        ancestry: [rootGreeting, u1],
        mode: "turn",
      },
    );
    expect(compiledA.compiled.history).toEqual([
      { role: "assistant", content: "欢迎回来，林溯！我是 星野琉璃。" },
      { role: "user", content: "辛苦了，星野琉璃，叫我 林溯 就好。" },
    ]);
    expect(compiledA.inspector.triggeredLorebookIds).toContain(personaEntry.id);

    // Swap persona without touching DB -> greeting & history re-expand dynamically
    const compiledB = compilePrompt({
      session: { ...createdSess.session, activeLeafId: u1.id, personaId: personaB.id },
      character: char,
      persona: personaB,
      ancestry: [rootGreeting, u1],
      mode: "turn",
    });
    expect(compiledB.compiled.history).toEqual([
      { role: "assistant", content: "欢迎回来，沉舟 $&！我是 星野琉璃。" },
      { role: "user", content: "辛苦了，星野琉璃，叫我 沉舟 $& 就好。" },
    ]);

    const rawDbRow = db
      .prepare("SELECT content FROM message_nodes WHERE id = ?")
      .get(rootGreeting.id) as { content: string };
    expect(rawDbRow.content).toBe("欢迎回来，{{user}}！我是 {{CHAR}}。");
  });

  it("supports full Prompt Preset CRUD API with 412 optimistic locking, default promotion, and last-preset protection (Slice 4D)", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    const seeded = ensureDefaultPromptPreset(db);

    const base = new Hono();
    base.onError((err, c) => {
      if (err instanceof AppError) {
        return c.json(
          {
            error: {
              code: err.code,
              message: err.message,
              requestId: randomUUID(),
            },
            serverNowMs: Date.now(),
          },
          err.status,
        );
      }
      return c.json(
        {
          error: {
            code: "INTERNAL_ERROR",
            message: err.message,
            requestId: randomUUID(),
          },
          serverNowMs: Date.now(),
        },
        500,
      );
    });
    const app = base.route(
      "/api",
      createPromptRoutes({
        db,
        inspectSessionPrompt: () => {
          throw new Error("not used");
        },
      }),
    );

    // Cannot delete the last remaining preset
    const delLastRes = await app.request(`/api/presets/${seeded.id}`, {
      method: "DELETE",
    });
    expect(delLastRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await delLastRes.json()).error.code,
    ).toBe("CANNOT_DELETE_LAST_PRESET");

    // POST /api/presets creates a new preset with default cloned blocks and sets default
    const createRes = await app.request("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "长篇文学预设",
        isDefault: true,
        antiGodmoddingDefault: false,
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(PromptPresetDtoSchema, await createRes.json());
    expect(created.name).toBe("长篇文学预设");
    expect(created.isDefault).toBe(true);
    expect(created.antiGodmoddingDefault).toBe(false);
    expect(created.blocks.length).toBeGreaterThanOrEqual(5);

    // Previous default is cleared
    const listRes = await app.request("/api/presets");
    const listed = v.parse(PromptPresetsResponseSchema, await listRes.json());
    expect(listed.presets.find((p) => p.id === seeded.id)?.isDefault).toBe(false);

    // GET /api/presets/:id
    const getRes = await app.request(`/api/presets/${created.id}`);
    expect(getRes.status).toBe(200);
    expect(v.parse(PromptPresetDtoSchema, await getRes.json()).id).toBe(created.id);
    expect((await app.request("/api/presets/preset_missing")).status).toBe(404);

    // PATCH /api/presets/:id bumps version and enforces 412 expectedVersion
    const patchRes = await app.request(`/api/presets/${created.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "长篇文学预设 v2",
        expectedVersion: created.version,
      }),
    });
    expect(patchRes.status).toBe(200);
    const patched = v.parse(PromptPresetDtoSchema, await patchRes.json());
    expect(patched.version).toBe(2);
    expect(patched.name).toBe("长篇文学预设 v2");

    const stalePatchRes = await app.request(`/api/presets/${created.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "过时写入",
        expectedVersion: 1,
      }),
    });
    expect(stalePatchRes.status).toBe(412);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await stalePatchRes.json()).error.code,
    ).toBe("CONFLICT_STALE_VERSION");

    // PUT /api/presets/:id/blocks replaces blocks atomically, preserves owned block ID, enforces 412 & unique identifier
    const mainBlock = patched.blocks.find((b) => b.identifier === "main_system")!;
    const dupRes = await app.request(`/api/presets/${created.id}/blocks`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        expectedVersion: patched.version,
        blocks: [
          { identifier: "dup", name: "A", role: "system", content: "a", enabled: true, sortOrder: 10 },
          { identifier: "dup", name: "B", role: "system", content: "b", enabled: true, sortOrder: 20 },
        ],
      }),
    });
    expect(dupRes.status).toBe(400);

    const stalePutRes = await app.request(`/api/presets/${created.id}/blocks`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        expectedVersion: 1,
        blocks: [
          {
            id: mainBlock.id,
            identifier: "main_system",
            name: "核心指令",
            role: "system",
            content: "新版指令",
            enabled: true,
            sortOrder: 10,
          },
        ],
      }),
    });
    expect(stalePutRes.status).toBe(412);

    const putRes = await app.request(`/api/presets/${created.id}/blocks`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        expectedVersion: patched.version,
        blocks: [
          {
            id: seeded.blocks[0]!.id, // foreign preset block ID must NOT be reused
            identifier: "custom_style",
            name: "文风约束",
            role: "system",
            content: "使用冷峻的电影镜头感描写 {{char}}。",
            enabled: true,
            sortOrder: 5,
          },
          {
            id: mainBlock.id,
            identifier: "main_system",
            name: "核心指令",
            role: "system",
            content: "自定义核心指令。",
            enabled: false,
            sortOrder: 20,
          },
        ],
      }),
    });
    expect(putRes.status).toBe(200);
    const updatedBlocksPreset = v.parse(PromptPresetDtoSchema, await putRes.json());
    expect(updatedBlocksPreset.version).toBe(3);
    expect(updatedBlocksPreset.blocks).toHaveLength(2);
    expect(updatedBlocksPreset.blocks[0]?.identifier).toBe("custom_style");
    expect(updatedBlocksPreset.blocks[0]?.id).not.toBe(seeded.blocks[0]!.id);
    expect(updatedBlocksPreset.blocks[1]?.id).toBe(mainBlock.id);
    expect(updatedBlocksPreset.blocks[1]?.enabled).toBe(false);

    // Deleting the active default preset returns 204 and promotes seeded preset back to default
    const delRes = await app.request(`/api/presets/${created.id}`, {
      method: "DELETE",
    });
    expect(delRes.status).toBe(204);
    expect((await delRes.arrayBuffer()).byteLength).toBe(0);
    expect(getDefaultPromptPreset(db)?.id).toBe(seeded.id);
    expect(getDefaultPromptPreset(db)?.isDefault).toBe(true);

    // End-to-end buildGoldenPrompt consumes active default preset's prompt_blocks from SQLite
    const goldenChar = createCharacter(
      { db },
      {
        name: "星野琉璃",
        description: "观测台星象官",
        personality: "",
        scenario: "",
        firstMes: "你好。",
        alternateGreetings: [],
        mesExample: "",
        creatorNotes: "",
        systemPrompt: "",
        postHistoryInstructions: "",
        tags: [],
        creator: "Parallax",
        characterVersion: "1.0",
      },
    );
    ensureDefaultPersona(db);
    const goldenSess = createSession(db, {
      characterId: goldenChar.id,
      title: "预设联动验证",
      greetingIndex: 0,
    });
    const activeSeeded = getDefaultPromptPreset(db)!;
    const putGoldenRes = await app.request(
      `/api/presets/${activeSeeded.id}/blocks`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          expectedVersion: activeSeeded.version,
          blocks: [
            ...activeSeeded.blocks.map((b) => ({
              id: b.id,
              identifier: b.identifier,
              name: b.name,
              role: b.role,
              content: b.content,
              enabled: b.enabled,
              sortOrder: b.sortOrder,
            })),
            {
              identifier: "golden_custom_tail",
              name: "黄金管道自定义尾部",
              role: "system",
              content: "【黄金管道验证】由默认预设实时注入 {{char}}。",
              enabled: true,
              sortOrder: 90,
            },
          ],
        }),
      },
    );
    expect(putGoldenRes.status).toBe(200);

    const goldenOut = await buildGoldenPrompt(
      { db, memoryDeps: { db, forceDisableVec: true } },
      {
        session: goldenSess.session,
        character: goldenChar,
        persona: null,
        ancestry: goldenSess.ancestry,
        mode: "turn",
      },
    );
    expect(goldenOut.compiled.postHistoryTail).toContain(
      "【黄金管道验证】由默认预设实时注入 星野琉璃。",
    );
  });

  it("compiles prompt directly from prompt_blocks honoring enabled toggles, sortOrder, roles, custom blocks, and antiGodmoddingDefault (Slice 4D)", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession({
      samplingParams: {
        contextBudgetTokens: 8192,
        maxTokens: 512,
        directorsNote: "保留悬疑气氛",
      },
    });
    const ancestry: MessageNodeDto[] = [
      {
        id: "m_u1",
        sessionId: session.id,
        parentId: null,
        role: "user",
        content: "你好，观测台现在情况如何？",
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["m_u1"],
        greetingIndex: null,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: 1000,
        updatedAtMs: 1000,
      },
    ];
    const lore: InjectedLoreSnippet[] = [
      {
        id: "lore_1",
        name: "极光阵",
        content: "外环天线每小时校准一次。",
        position: "after_char",
        insertionOrder: 100,
      },
    ];
    const memories: InjectedMemorySnippet[] = [
      {
        id: "mem_1",
        category: "fact",
        content: "林澈昨晚修好了冷却阀。",
        salience: 0.9,
      },
    ];

    const mkBlock = (
      overrides: Partial<PromptBlockDto> & {
        readonly identifier: string;
        readonly sortOrder: number;
      },
    ): PromptBlockDto => ({
      id: `blk_${overrides.identifier}`,
      presetId: "preset_1",
      name: overrides.identifier,
      role: "system",
      content: "",
      enabled: true,
      ...overrides,
    });

    // 1. Reorder character_core BEFORE main_system, inject custom static/dynamic/tail system blocks + custom user/assistant role blocks
    const customBlocks: PromptBlockDto[] = [
      mkBlock({ identifier: "character_core", sortOrder: 10 }),
      mkBlock({
        identifier: "custom_static",
        name: "静态文风",
        role: "system",
        content: "【静态前缀】仅用第三人称描写 {{char}}。",
        sortOrder: 15,
      }),
      mkBlock({
        identifier: "main_system",
        name: "核心指令",
        role: "system",
        content: "【核心指令】沉浸式科幻叙事。",
        sortOrder: 20,
      }),
      mkBlock({ identifier: "world_knowledge", sortOrder: 30 }),
      mkBlock({
        identifier: "custom_dynamic",
        name: "动态提示",
        role: "system",
        content: "【动态参考】注意结合 {{user}} 刚才的问题。",
        sortOrder: 35,
      }),
      mkBlock({
        identifier: "pre_user_cue",
        name: "开场示例问",
        role: "user",
        content: "【预设前导】准备进入观测台。",
        sortOrder: 36,
      }),
      mkBlock({
        identifier: "pre_assistant_cue",
        name: "开场示例答",
        role: "assistant",
        content: "【预设回应】收到，{{user}}。",
        sortOrder: 37,
      }),
      mkBlock({ identifier: "chat_history", role: "user", sortOrder: 40 }),
      mkBlock({
        identifier: "tail_before",
        name: "尾部前置",
        role: "system",
        content: "【尾部前置】控制字数在三段内。",
        sortOrder: 45,
      }),
      mkBlock({ identifier: "sandwich_tail", sortOrder: 50 }),
      mkBlock({
        identifier: "tail_after",
        name: "尾部后置",
        role: "system",
        content: "【尾部后置】以开放式细节收尾。",
        sortOrder: 60,
      }),
      mkBlock({
        identifier: "disabled_custom",
        name: "已关闭块",
        role: "system",
        content: "【绝不应出现】",
        enabled: false,
        sortOrder: 25,
      }),
    ];

    const out = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      loreSnippets: lore,
      memorySnippets: memories,
      presetBlocks: customBlocks,
      presetAntiGodmoddingDefault: false,
    });

    // Character core precedes custom_static which precedes main_system in staticSystemPrefix
    const charIdx = out.compiled.staticSystemPrefix.indexOf("# Character: 星野琉璃");
    const staticIdx = out.compiled.staticSystemPrefix.indexOf("【静态前缀】仅用第三人称描写 星野琉璃。");
    const mainIdx = out.compiled.staticSystemPrefix.indexOf("【核心指令】沉浸式科幻叙事。");
    expect(charIdx).toBeGreaterThanOrEqual(0);
    expect(staticIdx).toBeGreaterThan(charIdx);
    expect(mainIdx).toBeGreaterThan(staticIdx);
    expect(out.compiled.systemPrompt).not.toContain("【绝不应出现】");

    // Dynamic custom block appears in dynamicContext (not polluting staticSystemPrefix)
    expect(out.compiled.dynamicContext).toContain("【动态参考】注意结合 林澈 刚才的问题。");
    expect(out.compiled.staticSystemPrefix).not.toContain("【动态参考】");

    // Post-history custom blocks bracket sandwich_tail in exact sortOrder
    const tbIdx = out.compiled.postHistoryTail.indexOf("【尾部前置】");
    const noteIdx = out.compiled.postHistoryTail.indexOf("保留悬疑气氛");
    const taIdx = out.compiled.postHistoryTail.indexOf("【尾部后置】");
    expect(tbIdx).toBeGreaterThanOrEqual(0);
    expect(noteIdx).toBeGreaterThan(tbIdx);
    expect(taIdx).toBeGreaterThan(noteIdx);

    // Preset antiGodmoddingDefault=false respected when session did not override antiGodmodding
    expect(out.inspector.antiGodmoddingEnabled).toBe(false);
    expect(out.compiled.postHistoryTail).not.toContain("# Narrative Guardrail");

    // Custom user/assistant role blocks appear in compiled history preserving alternating roles
    expect(out.compiled.history).toEqual([
      { role: "user", content: "【预设前导】准备进入观测台。" },
      { role: "assistant", content: "【预设回应】收到，林澈。" },
      { role: "user", content: "你好，观测台现在情况如何？" },
    ]);
    expect(out.inspector.usedTokens).toBeLessThanOrEqual(out.inspector.budgetTokens);

    // 2. Disabling main_system, world_knowledge, and sandwich_tail omits those blocks cleanly
    const strippedOut = compilePrompt({
      session: makeSession({
        samplingParams: {
          contextBudgetTokens: 8192,
          antiGodmodding: true,
          directorsNote: "不应注入",
        },
      }),
      character,
      persona,
      ancestry,
      loreSnippets: lore,
      memorySnippets: memories,
      presetBlocks: [
        mkBlock({ identifier: "main_system", content: "主指令", enabled: false, sortOrder: 10 }),
        mkBlock({ identifier: "character_core", enabled: true, sortOrder: 20 }),
        mkBlock({ identifier: "world_knowledge", enabled: false, sortOrder: 30 }),
        mkBlock({ identifier: "chat_history", role: "user", enabled: true, sortOrder: 40 }),
        mkBlock({ identifier: "sandwich_tail", enabled: false, sortOrder: 50 }),
      ],
    });
    expect(strippedOut.compiled.systemPrompt).not.toContain("主指令");
    expect(strippedOut.compiled.systemPrompt).not.toContain("You are roleplaying as");
    expect(strippedOut.inspector.triggeredLorebookIds).toEqual([]);
    expect(strippedOut.inspector.injectedMemoryIds).toEqual([]);
    expect(strippedOut.compiled.postHistoryTail).toBe("");
    expect(strippedOut.inspector.antiGodmoddingEnabled).toBe(false);
    expect(strippedOut.compiled.systemPrompt).not.toContain("不应注入");
  });

  it("renders memories grouped under # Character Epistemic State and injects <scene_brief> into dynamicContext with byte-stable staticSystemPrefix", () => {
    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession({
      samplingParams: {
        contextBudgetTokens: 8192,
        executionMode: "singularity",
      },
    });
    const ancestry = [
      makeNode(0, "assistant", "今晚观测台格外安静。"),
      makeNode(1, "user", "主控室的备用钥匙还在你那里吗？"),
    ];
    const memorySnippets: InjectedMemorySnippet[] = [
      {
        id: "m_lie",
        category: "relationship",
        content: "对{{user}}谎称备用钥匙已经送去检修。",
        salience: 0.85,
        epistemicType: "lie",
      },
      {
        id: "m_fact",
        category: "fact",
        content: "备用钥匙其实锁在{{char}}制服左胸暗袋里。",
        salience: 0.9,
        epistemicType: "fact",
      },
      {
        id: "m_belief",
        category: "episodic",
        content: "深信磁暴将在两小时后切断B区通讯。",
        salience: 0.8,
        epistemicType: "belief",
      },
    ];

    const withoutBrief = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      memorySnippets,
    });
    const withBrief = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      memorySnippets,
      sceneBrief: "{{char}}注意到了{{user}}试探性的视线，气氛略微紧绷。",
    });

    // Prompt Cache prefix MUST stay 100% byte-identical
    expect(withBrief.compiled.staticSystemPrefix).toBe(
      withoutBrief.compiled.staticSystemPrefix,
    );
    expect(withBrief.compiled.staticSystemPrefix).not.toContain("<scene_brief>");
    expect(withBrief.compiled.dynamicContext).toContain("<scene_brief>");
    expect(withBrief.compiled.dynamicContext).toContain(
      "星野琉璃注意到了林澈试探性的视线，气氛略微紧绷。",
    );
    expect(withBrief.compiled.dynamicContext).toContain("</scene_brief>");

    // Epistemic 3-column grouping inside dynamicContext in fact -> belief -> lie order
    const dyn = withBrief.compiled.dynamicContext;
    const headerIdx = dyn.indexOf("# Character Epistemic State");
    const factIdx = dyn.indexOf("[你亲历或确信的事实]");
    const beliefIdx = dyn.indexOf("[你此刻深信的判断]");
    const lieIdx = dyn.indexOf("[你正刻意维持的谎言]");
    expect(headerIdx).toBeGreaterThanOrEqual(0);
    expect(factIdx).toBeGreaterThan(headerIdx);
    expect(beliefIdx).toBeGreaterThan(factIdx);
    expect(lieIdx).toBeGreaterThan(beliefIdx);
    expect(dyn.slice(factIdx, beliefIdx)).toContain("备用钥匙其实锁在星野琉璃制服左胸暗袋里");
    expect(dyn.slice(beliefIdx, lieIdx)).toContain("深信磁暴将在两小时后切断B区通讯");
    expect(dyn.slice(lieIdx)).toContain("对林澈谎称备用钥匙已经送去检修");
    expect(withBrief.inspector.usedTokens).toBeLessThanOrEqual(
      withBrief.inspector.budgetTokens,
    );
  });

  it("enables Actor epistemic firewall and PPR by default in buildGoldenPrompt for both singularity and classic modes (except impersonate)", async () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);
    ensureDefaultPersona(db);
    const persona = getDefaultPersona(db);
    ensureDefaultPromptPreset(db);

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "星野琉璃",
        description: "第七观测台首席星象官。",
        firstMes: "今晚一切正常。",
      }),
    );
    const detail = createSession(db, {
      characterId: character.id,
      personaId: persona?.id ?? null,
      greetingIndex: 0,
      samplingParams: { executionMode: "singularity" },
    });
    const sessionId = detail.session.id;
    const rootId = detail.ancestry[0]!.id;
    const u1 = appendUserNode(db, sessionId, rootId, "你还记得琥珀吊坠吗？");
    const ancestry = [...detail.ancestry, u1];
    const memoryDeps = {
      db,
      resolveMemoryProvider: () => null,
      resolveEmbeddingProvider: () => null,
      forceDisableVec: true,
    };

    const userSecret = await createMemory(memoryDeps, sessionId, {
      content: "琥珀吊坠里藏着仅玩家知道的密码9981。",
      category: "fact",
      salience: 0.99,
      sourceNodeId: null,
      holders: ["user"],
      epistemicType: "fact",
    });
    const memA = await createMemory(memoryDeps, sessionId, {
      content: "玄关捡到一枚裂开的琥珀吊坠。",
      category: "fact",
      salience: 0.6,
      sourceNodeId: null,
      holders: ["*"],
      epistemicType: "fact",
    });
    const memB = await createMemory(memoryDeps, sessionId, {
      content: "旧钟表匠修补过贵重首饰。",
      category: "episodic",
      salience: 0.35,
      sourceNodeId: null,
      holders: ["char"],
      epistemicType: "belief",
    });
    const memC = await createMemory(memoryDeps, sessionId, {
      content: "冷杉木屋地下埋着镀银匕首。",
      category: "fact",
      salience: 0.25,
      sourceNodeId: null,
      holders: ["char"],
      epistemicType: "lie",
    });
    // Add 5 high-salience distractors so memC only makes limit=6 via PPR
    for (let i = 0; i < 5; i += 1) {
      await createMemory(memoryDeps, sessionId, {
        content: `日常巡检记录第${String(i + 1)}号，走廊照明稳定。`,
        category: "world_state",
        salience: 0.95 - i * 0.01,
        sourceNodeId: null,
        holders: ["*"],
      });
    }
    const now = Date.now();
    db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES ('gp_e1', ?, ?, ?, 'related_to', 1.0, ?, ?),
              ('gp_e2', ?, ?, ?, 'shares_entity', 1.0, ?, ?)`,
    ).run(
      sessionId,
      memA.id,
      memB.id,
      rootId,
      now,
      sessionId,
      memB.id,
      memC.id,
      rootId,
      now + 1,
    );

    const actorOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: { ...detail.session, activeLeafId: u1.id },
        character,
        persona,
        ancestry,
        mode: "turn",
        sceneBrief: "压低声线试探对方来意。",
      },
    );

    expect(actorOut.inspector.injectedMemoryIds).not.toContain(userSecret.id);
    expect(actorOut.compiled.systemPrompt).not.toContain("9981");
    expect(actorOut.inspector.injectedMemoryIds).toContain(memA.id);
    expect(actorOut.compiled.dynamicContext).toContain("<scene_brief>");
    expect(actorOut.compiled.dynamicContext).toContain("压低声线试探对方来意。");

    // Impersonate mode disables Actor firewall so user's private memories remain available
    const impersonateOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: { ...detail.session, activeLeafId: u1.id },
        character,
        persona,
        ancestry,
        mode: "impersonate",
      },
    );
    expect(impersonateOut.inspector.injectedMemoryIds).toContain(userSecret.id);
    expect(impersonateOut.compiled.dynamicContext).toContain("9981");

    // Classic mode (and omitted executionMode) ALSO enforce Actor firewall and PPR by default
    const classicOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: {
          ...detail.session,
          activeLeafId: u1.id,
          samplingParams: { executionMode: "classic" },
        },
        character,
        persona,
        ancestry,
        mode: "turn",
      },
    );
    expect(classicOut.inspector.injectedMemoryIds).not.toContain(userSecret.id);
    expect(classicOut.compiled.systemPrompt).not.toContain("9981");
    expect(classicOut.inspector.injectedMemoryIds).toContain(memA.id);
    expect(classicOut.compiled.dynamicContext).not.toContain("<scene_brief>");

    const defaultModeOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: {
          ...detail.session,
          activeLeafId: u1.id,
          samplingParams: {},
        },
        character,
        persona,
        ancestry,
        mode: "swipe",
      },
    );
    expect(defaultModeOut.inspector.injectedMemoryIds).not.toContain(
      userSecret.id,
    );
    expect(defaultModeOut.compiled.systemPrompt).not.toContain("9981");
    expect(defaultModeOut.inspector.injectedMemoryIds).toContain(memA.id);

    // Continue mode and inspectSessionPrompt also enforce Actor firewall & PPR
    const continueOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: {
          ...detail.session,
          activeLeafId: u1.id,
          samplingParams: { executionMode: "classic" },
        },
        character,
        persona,
        ancestry,
        mode: "continue",
      },
    );
    expect(continueOut.inspector.injectedMemoryIds).not.toContain(userSecret.id);
    expect(continueOut.compiled.systemPrompt).not.toContain("9981");
    expect(continueOut.inspector.injectedMemoryIds).toContain(memA.id);

    const inspected = await inspectSessionPrompt({ db, memoryDeps }, sessionId);
    expect(inspected.injectedMemoryIds).not.toContain(userSecret.id);
    expect(inspected.compiledSystemPrompt).not.toContain("9981");
    expect(inspected.injectedMemoryIds).toContain(memA.id);

    // Impersonate in classic mode still sees user-only private memories
    const classicImpersonateOut = await buildGoldenPrompt(
      { db, memoryDeps },
      {
        session: {
          ...detail.session,
          activeLeafId: u1.id,
          samplingParams: { executionMode: "classic" },
        },
        character,
        persona,
        ancestry,
        mode: "impersonate",
      },
    );
    expect(classicImpersonateOut.inspector.injectedMemoryIds).toContain(
      userSecret.id,
    );
    expect(classicImpersonateOut.compiled.dynamicContext).toContain("9981");
  });

  it("S2: seeds enriched long-form default preset with deterministic staticSystemPrefix and preserves existing custom presets", () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    runMigrations(db);

    expect(BUILTIN_PRESET_TEMPLATES.length).toBeGreaterThanOrEqual(2);
    const seeded = ensureDefaultPromptPreset(db);
    expect(seeded.name).toBe("默认叙事预设");
    const mainSystem = seeded.blocks.find((b) => b.identifier === "main_system");
    expect(mainSystem).toBeDefined();
    expect(mainSystem!.content).toContain("{{char}}");
    expect(mainSystem!.content).toContain("{{user}}");
    expect(mainSystem!.content).toMatch(/5[–-]10/);
    expect(mainSystem!.content).toContain("2 个叙事节拍");
    expect(mainSystem!.content).toContain("沉默");
    expect(mainSystem!.content).toContain("装束");
    expect(mainSystem!.content).toContain("随身显性物品");
    expect(mainSystem!.content).toContain("所属机构");
    expect(mainSystem!.content).toContain("身份背景");
    expect(mainSystem!.content).toContain("私密来意");
    expect(mainSystem!.content.length).toBeGreaterThan(180);

    const character = makeCharacter();
    const persona = makePersona();
    const session = makeSession();
    const ancestry = [
      makeNode(0, "assistant", character.firstMes),
      makeNode(1, "user", "*沉默*"),
    ];

    const compiledA = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      presetBlocks: seeded.blocks,
      presetAntiGodmoddingDefault: seeded.antiGodmoddingDefault,
    });
    const compiledB = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      presetBlocks: seeded.blocks,
      presetAntiGodmoddingDefault: seeded.antiGodmoddingDefault,
    });

    expect(compiledA.compiled.staticSystemPrefix).toBe(
      compiledB.compiled.staticSystemPrefix,
    );
    expect(compiledA.compiled.staticSystemPrefix).toContain(character.name);
    expect(compiledA.compiled.staticSystemPrefix).toContain(persona.name);
    expect(compiledA.compiled.staticSystemPrefix).not.toContain("{{char}}");
    expect(compiledA.compiled.staticSystemPrefix).not.toContain("{{user}}");

    // Existing custom preset in an already-populated DB must NOT be overwritten
    const customDb = openDatabase(":memory:");
    openDbs.push(customDb);
    runMigrations(customDb);
    const custom = createPromptPreset(customDb, {
      name: "雾钟港 · 自定义预设",
      isDefault: true,
      antiGodmoddingDefault: true,
      blocks: [
        {
          identifier: "main_system",
          name: "核心",
          role: "system",
          content: "CUSTOM_PRESET_SENTINEL",
          enabled: true,
          sortOrder: 10,
        },
        {
          identifier: "character_core",
          name: "角色",
          role: "system",
          content: "",
          enabled: true,
          sortOrder: 20,
        },
        {
          identifier: "world_knowledge",
          name: "知识",
          role: "system",
          content: "",
          enabled: true,
          sortOrder: 30,
        },
        {
          identifier: "chat_history",
          name: "历史",
          role: "user",
          content: "",
          enabled: true,
          sortOrder: 40,
        },
        {
          identifier: "sandwich_tail",
          name: "尾注",
          role: "system",
          content: "",
          enabled: true,
          sortOrder: 50,
        },
      ],
    });
    const ensured = ensureDefaultPromptPreset(customDb);
    expect(ensured.id).toBe(custom.id);
    expect(
      ensured.blocks.find((b) => b.identifier === "main_system")?.content,
    ).toBe("CUSTOM_PRESET_SENTINEL");
  });

  it("M2: reservedDossierTokens expands outOfWindowNodeIds without changing staticSystemPrefix", () => {
    const n1 = makeNode(0, "user", `EARLIER_TURN ${"第一段长文本记录用于占据预算。".repeat(13)}`);
    const n2 = makeNode(1, "assistant", `MIDDLE_TURN ${"中间段角色回应内容用于占据预算。".repeat(13)}`);
    const n3 = makeNode(2, "user", `LATEST_TURN ${"最新一轮玩家提问内容。".repeat(9)}`);
    const full = compilePrompt({
      session: makeSession({
        activeLeafId: n3.id,
        samplingParams: { contextBudgetTokens: 1_024, maxTokens: 256 },
      }),
      character: makeCharacter({
        systemPrompt: "S",
        description: "D",
        personality: "",
        scenario: "",
        postHistoryInstructions: "",
        mesExample: "",
      }),
      persona: makePersona({ description: "" }),
      ancestry: [n1, n2, n3],
      budgetTokens: 1_024,
      maxResponseReserveTokens: 256,
    });
    const probed = compilePrompt({
      session: makeSession({
        activeLeafId: n3.id,
        samplingParams: { contextBudgetTokens: 1_024, maxTokens: 256 },
      }),
      character: makeCharacter({
        systemPrompt: "S",
        description: "D",
        personality: "",
        scenario: "",
        postHistoryInstructions: "",
        mesExample: "",
      }),
      persona: makePersona({ description: "" }),
      ancestry: [n1, n2, n3],
      budgetTokens: 1_024,
      maxResponseReserveTokens: 256,
      reservedDossierTokens: 320,
    });
    expect(full.outOfWindowNodeIds).toEqual([]);
    expect(probed.compiled.staticSystemPrefix).toBe(full.compiled.staticSystemPrefix);
    expect(probed.outOfWindowNodeIds).toContain(n1.id);
    expect(probed.outOfWindowNodeIds).not.toContain(n3.id);
  });
});

describe("Tier 2 dual-pool priority monotonicity & recency ranking", () => {
  function makeLoreCandidate(
    overrides: Partial<LoreBlockRecord> & {
      readonly rawId: string;
      readonly cost: number;
      readonly insertionOrder: number;
      readonly originalIndex: number;
    },
  ): LoreBlockRecord {
    const isConstant =
      overrides.isConstant ?? overrides.triggerReason === "constant";
    return {
      id: `lore-${overrides.rawId}`,
      label: `世界书：${overrides.rawId}`,
      tier: "knowledge",
      content: overrides.rawId,
      tokens: Math.max(0, overrides.cost - 1),
      position: "before_char",
      depth: 4,
      isConstant,
      triggerReason: isConstant ? "constant" : "keyword",
      included: false,
      truncated: false,
      reason: "budget_exceeded",
      ...overrides,
    };
  }

  function makeMemoryCandidate(
    rawId: string,
    tokens: number,
    originalIndex: number,
  ): MemoryBlockRecord {
    return {
      id: `memory-${rawId}`,
      rawId,
      label: "长期记忆（过往经历）",
      tier: "knowledge",
      content: rawId,
      epistemicType: "fact",
      tokens,
      originalIndex,
      included: false,
      truncated: false,
      reason: "budget_exceeded",
    };
  }

  it("Golden Replay Turn 5 (!memoryOverflowed): never lets order=2 districts starve order=6 protagonist across the 70% loreFloor seam", () => {
    const loreCandidates: LoreBlockRecord[] = [
      makeLoreCandidate({
        rawId: REPLAY_IDS.worldAtmosphere,
        cost: 2_740,
        insertionOrder: 1,
        triggerReason: "constant",
        originalIndex: 0,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.roleHeader,
        cost: 490,
        insertionOrder: 5,
        triggerReason: "constant",
        originalIndex: 1,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.roleFooter,
        cost: 8,
        insertionOrder: 29,
        triggerReason: "constant",
        originalIndex: 2,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.supportingCast,
        cost: 2_769,
        insertionOrder: 30,
        triggerReason: "keyword",
        originalIndex: 3,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.rival,
        cost: 2_201,
        insertionOrder: 7,
        triggerReason: "keyword",
        originalIndex: 4,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.protagonist,
        cost: 2_091,
        insertionOrder: 6,
        triggerReason: "keyword",
        originalIndex: 5,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.districtChiyoda,
        cost: 673,
        insertionOrder: 2,
        triggerReason: "keyword",
        originalIndex: 6,
      }),
      makeLoreCandidate({
        rawId: REPLAY_IDS.districtShinjuku,
        cost: 721,
        insertionOrder: 2,
        triggerReason: "keyword",
        originalIndex: 7,
      }),
    ];
    const memoryCandidates = [
      makeMemoryCandidate("mem_1", 189, 0),
      makeMemoryCandidate("mem_2", 189, 1),
    ];

    const result = allocateDualPoolTier2({
      tier2Available: 11_110,
      loreCandidates,
      memoryCandidates,
      memoryHeaderCost: 20,
      separatorOverheadTokens: 1,
    });

    const includedIds = new Set(
      result.loreBlocks.filter((b) => b.included).map((b) => b.rawId),
    );
    expect(result.memoryUsed).toBe(400);
    expect(includedIds.has(REPLAY_IDS.supportingCast)).toBe(true);
    expect(includedIds.has(REPLAY_IDS.rival)).toBe(true);
    expect(includedIds.has(REPLAY_IDS.protagonist)).toBe(true);
    expect(includedIds.has(REPLAY_IDS.districtChiyoda)).toBe(false);
    expect(includedIds.has(REPLAY_IDS.districtShinjuku)).toBe(false);
    expect(result.loreUsed).toBe(10_299);
    expect(result.totalUsed).toBeLessThanOrEqual(11_110);
    // Render order must remain strictly insertionOrder ASC
    expect(result.loreBlocks.map((b) => b.insertionOrder)).toEqual([
      1, 2, 2, 5, 6, 7, 29, 30,
    ]);
  });

  it("memoryOverflowed with unconsumable memory fragment re-runs lore monotonically over finalLoreEnvelope", () => {
    const result = allocateDualPoolTier2({
      tier2Available: 10_000,
      memoryHeaderCost: 0,
      separatorOverheadTokens: 0,
      memoryCandidates: [
        makeMemoryCandidate("m_fit", 2_000, 0),
        makeMemoryCandidate("m_huge", 2_500, 1),
      ],
      loreCandidates: [
        makeLoreCandidate({ rawId: "A", cost: 3_000, insertionOrder: 30, originalIndex: 0 }),
        makeLoreCandidate({ rawId: "B", cost: 3_000, insertionOrder: 20, originalIndex: 1 }),
        makeLoreCandidate({ rawId: "C", cost: 2_000, insertionOrder: 10, originalIndex: 2 }),
        makeLoreCandidate({ rawId: "D", cost: 700, insertionOrder: 2, originalIndex: 3 }),
      ],
    });

    const includedIds = result.loreBlocks
      .filter((b) => b.included)
      .map((b) => b.rawId);
    expect(result.memoryUsed).toBe(2_000);
    expect(includedIds).toEqual(["C", "B", "A"]);
    expect(result.loreUsed).toBe(8_000);
    expect(result.totalUsed).toBe(10_000);
  });

  it("negative boundary: protects 30% memory floor and 70% lore floor when memory can consume its budget and spill", () => {
    const saturated = allocateDualPoolTier2({
      tier2Available: 10_000,
      memoryHeaderCost: 0,
      separatorOverheadTokens: 0,
      memoryCandidates: [
        makeMemoryCandidate("m1", 1_000, 0),
        makeMemoryCandidate("m2", 1_000, 1),
        makeMemoryCandidate("m3", 1_000, 2),
        makeMemoryCandidate("m4", 1_000, 3),
      ],
      loreCandidates: [
        makeLoreCandidate({ rawId: "L1", cost: 3_500, insertionOrder: 30, originalIndex: 0 }),
        makeLoreCandidate({ rawId: "L2", cost: 3_500, insertionOrder: 20, originalIndex: 1 }),
        makeLoreCandidate({ rawId: "L3", cost: 2_000, insertionOrder: 10, originalIndex: 2 }),
      ],
    });
    expect(saturated.memoryUsed).toBe(3_000);
    expect(saturated.loreUsed).toBe(7_000);
    expect(saturated.totalUsed).toBe(10_000);

    const memSpillsIntoUnusedLore = allocateDualPoolTier2({
      tier2Available: 10_000,
      memoryHeaderCost: 0,
      separatorOverheadTokens: 0,
      memoryCandidates: [
        makeMemoryCandidate("m1", 1_000, 0),
        makeMemoryCandidate("m2", 1_000, 1),
        makeMemoryCandidate("m3", 1_000, 2),
        makeMemoryCandidate("m4", 1_000, 3),
        makeMemoryCandidate("m5", 1_000, 4),
      ],
      loreCandidates: [
        makeLoreCandidate({ rawId: "L1", cost: 4_000, insertionOrder: 30, originalIndex: 0 }),
        makeLoreCandidate({ rawId: "L2", cost: 4_000, insertionOrder: 20, originalIndex: 1 }),
      ],
    });
    expect(memSpillsIntoUnusedLore.memoryUsed).toBe(5_000);
    expect(memSpillsIntoUnusedLore.loreUsed).toBe(4_000);
    expect(memSpillsIntoUnusedLore.totalUsed).toBe(9_000);
  });

  it("Golden Replay Turn 5 end-to-end: latest user hit (protagonist, order=6) beats older order=30 mention under tight Tier 2 while preserving ASC render order", () => {
    const book = buildEnsembleReplayBook({ tokenBudget: 25_000 });
    const ancestry = buildEnsembleTurn5Ancestry();
    const character = buildEnsembleReplayCharacter();
    const persona = buildEnsembleReplayPersona();
    const session = buildEnsembleReplaySession();
    const calibrationFactor = computeCalibrationFactor(ancestry);

    const evaluated = evaluateLorebooks({
      books: [book],
      ancestryContents: ancestry.map((n) => n.content),
      latestUserIndex: ancestry.length - 1,
      charName: character.name,
      userName: persona.name,
      tokenEstimator: (text) => estimateTokens(text, calibrationFactor),
    });

    const loreSnippets: InjectedLoreSnippet[] = evaluated.triggered.map((item) => ({
      id: item.entry.id,
      name: item.entry.name,
      content: item.entry.content,
      position: item.entry.position,
      depth: item.entry.depth,
      insertionOrder: item.entry.insertionOrder,
      constant: item.entry.constant,
      ...(item.matchedInWindow ? { matchedInWindow: true } : {}),
      ...(item.hitRecencyTier !== undefined
        ? { hitRecencyTier: item.hitRecencyTier }
        : {}),
      triggerReason: item.triggerReason,
    }));

    // Tight budget (~4,121 Tier 2 cap under CJK token weights): fits constants (~2,023) + protagonist (~1,279), not supportingCast (~1,657)
    const tight = compilePrompt({
      session: {
        ...session,
        samplingParams: { ...session.samplingParams, contextBudgetTokens: 12_800 },
      },
      character,
      persona,
      ancestry,
      loreSnippets,
      budgetTokens: 12_800,
    });
    expect(tight.inspector.triggeredLorebookIds).toContain(REPLAY_IDS.protagonist);
    expect(tight.inspector.triggeredLorebookIds).not.toContain(
      REPLAY_IDS.supportingCast,
    );

    // Full Turn 5 session budget (32,768): protagonist, rival, and supportingCast all survive in insertionOrder ASC
    const full = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      loreSnippets,
      budgetTokens: 32_768,
    });
    expect(full.inspector.triggeredLorebookIds).toContain(REPLAY_IDS.protagonist);
    expect(full.inspector.triggeredLorebookIds).toContain(REPLAY_IDS.rival);
    expect(full.inspector.triggeredLorebookIds).toContain(REPLAY_IDS.supportingCast);
    const dynamicText = full.compiled.dynamicContext ?? "";
    const posProtagonist = dynamicText.indexOf("<白川凛音>");
    const posRival = dynamicText.indexOf("<黑崎绫>");
    const posOthers = dynamicText.indexOf("<other>");
    expect(posProtagonist).toBeGreaterThanOrEqual(0);
    expect(posRival).toBeGreaterThan(posProtagonist);
    expect(posOthers).toBeGreaterThan(posRival);
  });

  it("buildGoldenPrompt wires latestUserIndex & hitRecencyTier end-to-end on real :memory: SQLite", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      ensureDefaultPromptPreset(db);
      ensureDefaultPersona(db);
      const persona = getDefaultPersona(db);
      const char = createCharacter(
        { db },
        {
          name: "星尘乐队物语",
          description: "群像测试卡",
          personality: "",
          scenario: "",
          firstMes: "开场。",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "test",
          characterVersion: "1.0",
        },
      );
      const created = createSession(db, {
        characterId: char.id,
        title: "近期命中集成测试",
        greetingIndex: 0,
      });
      const rootId = created.ancestry[0]!.id;
      const u1 = appendUserNode(db, created.session.id, rootId, "聊聊旧事。");
      const a1 = appendAssistantNode(
        db,
        created.session.id,
        u1.id,
        "前尘往事提到过远古遗迹的传说。",
      );
      const u2 = appendUserNode(db, created.session.id, a1.id, "还有别的事吗？");
      const a2 = appendAssistantNode(
        db,
        created.session.id,
        u2.id,
        "街角路灯亮起来了，晚风很轻。",
      );
      const u3 = appendUserNode(
        db,
        created.session.id,
        a2.id,
        "*扑上去抱住她*「白川凛音！」",
      );

      const sharedBody = "设定正文用于稳定占据词元预算空间。".repeat(12);
      const singleEntryTokens = estimateTokens(`[世界设定：白川凛音]\n${sharedBody}`) + 1;
      const lbk = createLorebook(db, {
        name: "F1 Recency Book",
        description: "",
        characterId: char.id,
        scanDepth: 8,
        tokenBudget: singleEntryTokens + 10,
        recursiveScanning: false,
        enabled: true,
        staticPrefixMode: "never",
      });
      const olderHigh = createLorebookEntry(db, lbk.id, {
        name: "远古遗迹",
        keys: ["远古遗迹"],
        secondaryKeys: [],
        content: sharedBody,
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: true,
        excludeRecursion: true,
        insertionOrder: 30,
        position: "before_char",
        depth: 4,
        sticky: 0,
      });
      const latestLow = createLorebookEntry(db, lbk.id, {
        name: "白川凛音",
        keys: ["白川凛音"],
        secondaryKeys: [],
        content: sharedBody,
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: true,
        excludeRecursion: true,
        insertionOrder: 6,
        position: "before_char",
        depth: 4,
        sticky: 0,
      });

      const memoryDeps = {
        db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
      };
      const out = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: { ...created.session, activeLeafId: u3.id },
          character: char,
          persona,
          ancestry: [...created.ancestry, u1, a1, u2, a2, u3],
          mode: "turn",
        },
      );

      expect(out.inspector.triggeredLorebookIds).toContain(latestLow.id);
      expect(out.inspector.triggeredLorebookIds).not.toContain(olderHigh.id);
    } finally {
      closeDatabase(db);
    }
  });
});

describe("CJK token weight recalibration & 3-turn same-model EMA", () => {
  it("uses recalibrated CJK (0.80), OTHER_UNICODE (0.65), ASCII (0.28), and SAFETY_MARGIN (1.08) keeping first-turn CJK ratio inside [1.05, 1.25]", () => {
    expect(estimateTokens("你好世界")).toBe(Math.ceil(4 * 0.8 * 1.08)); // 4
    expect(estimateTokens("hello")).toBe(Math.ceil(5 * 0.28 * 1.08)); // 2
    expect(estimateTokens("こんにちは안녕，。")).toBe(Math.ceil(9 * 0.8 * 1.08)); // 8
    expect(estimateTokens("ééééé")).toBe(Math.ceil(5 * 0.65 * 1.08)); // 4

    // Large Chinese ensemble RP payload: empirical modern tokenizer averages ~0.78 tok/CJK char
    const book = buildEnsembleReplayBook({ tokenBudget: 12_288 });
    const turn5Ids = new Set<string>([
      REPLAY_IDS.worldAtmosphere,
      REPLAY_IDS.roleHeader,
      REPLAY_IDS.roleFooter,
      REPLAY_IDS.supportingCast,
      REPLAY_IDS.rival,
      REPLAY_IDS.protagonist,
      REPLAY_IDS.districtChiyoda,
      REPLAY_IDS.districtShinjuku,
      REPLAY_IDS.districtKita,
    ]);
    const turn5Entries = book.entries.filter((entry) => turn5Ids.has(entry.id));
    const totalRawEst = turn5Entries.reduce(
      (sum, entry) => sum + estimateTokens(entry.content),
      0,
    );
    const totalChars = turn5Entries.reduce((sum, entry) => sum + entry.content.length, 0);
    const empiricalActual = totalChars * 0.78;
    const rawRatio = totalRawEst / empiricalActual;
    expect(rawRatio).toBeGreaterThanOrEqual(1.05);
    expect(rawRatio).toBeLessThanOrEqual(1.25);
    // All 9 Turn-5 entries now fit comfortably inside ST book.tokenBudget = 12,288 without fake overflow
    expect(totalRawEst).toBeLessThanOrEqual(12_288);
  });

  it("computes 3-turn weighted EMA (0.55 / 0.30 / 0.15) with max confidence 0.85 and converges within +/-12%", () => {
    const fourSameModelTurns: MessageNodeDto[] = [
      makeNode(0, "user", "t0"),
      makeNode(1, "assistant", "a0", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 18_000,
          estimatedPromptTokens: 10_000, // ratio 1.80 — 4th oldest, must be ignored
        },
      }),
      makeNode(2, "user", "t1"),
      makeNode(3, "assistant", "a1", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 6_000,
          estimatedPromptTokens: 10_000, // ratio 0.60, weight 0.15
        },
      }),
      makeNode(4, "user", "t2"),
      makeNode(5, "assistant", "a2", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 7_000,
          estimatedPromptTokens: 10_000, // ratio 0.70, weight 0.30
        },
      }),
      makeNode(6, "user", "t3"),
      makeNode(7, "assistant", "a3", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 8_000,
          estimatedPromptTokens: 10_000, // ratio 0.80, weight 0.55
        },
      }),
    ];
    // weightedRatio = 0.55*0.8 + 0.30*0.7 + 0.15*0.6 = 0.74; confidence = 0.85 -> 1 + (0.74 - 1)*0.85 = 0.779
    expect(computeCalibrationFactor(fourSameModelTurns, "gemini-4-flash")).toBe(
      0.779,
    );

    // 2-turn weight renormalization: (0.55 * 0.8 + 0.30 * 0.6) / 0.85
    const twoTurns = [
      makeNode(0, "assistant", "a1", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 6_000,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(1, "assistant", "a2", {
        metadata: {
          modelId: "gemini-4-flash",
          promptTokens: 8_000,
          estimatedPromptTokens: 10_000,
        },
      }),
    ];
    const expectedTwoRatio = (0.55 * 0.8 + 0.3 * 0.6) / 0.85;
    const expectedTwoCal =
      Math.round((1 + (expectedTwoRatio - 1) * 0.85) * 1000) / 1000;
    expect(computeCalibrationFactor(twoTurns, "gemini-4-flash")).toBe(
      expectedTwoCal,
    );

    // Empirical Golden Replay Turn 5 converges within <= 12% of Turn 4 actual ratio
    const replayAncestry = buildEnsembleTurn5Ancestry();
    const replayCal = computeCalibrationFactor(replayAncestry, "gemini-4-flash");
    const turn4ActualRatio = 12_215 / 19_313;
    expect(Math.abs(replayCal / turn4ActualRatio - 1)).toBeLessThanOrEqual(0.12);
  });

  it("isolates calibration across different modelIds both explicitly and implicitly", () => {
    const mixed: MessageNodeDto[] = [
      makeNode(0, "assistant", "a1", {
        metadata: {
          modelId: "model-alpha",
          promptTokens: 6_500,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(1, "assistant", "a2", {
        metadata: {
          modelId: "model-beta",
          promptTokens: 16_000,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(2, "assistant", "a3", {
        metadata: {
          modelId: "model-alpha",
          promptTokens: 6_500,
          estimatedPromptTokens: 10_000,
        },
      }),
    ];

    const alphaCal = computeCalibrationFactor(mixed, "model-alpha");
    const betaCal = computeCalibrationFactor(mixed, "model-beta");
    const brandNewModelCal = computeCalibrationFactor(mixed, "model-gamma");
    const implicitCal = computeCalibrationFactor(mixed);

    expect(alphaCal).toBeLessThan(0.75);
    expect(betaCal).toBeGreaterThan(1.4);
    expect(brandNewModelCal).toBe(1.0);
    // Implicit mode anchors on newest valid assistant node (model-alpha) and skips model-beta
    expect(implicitCal).toBe(alphaCal);

    // Untagged legacy node is ignored when explicit targetModelId is requested, used when omitted
    const untagged = [
      makeNode(0, "assistant", "legacy", {
        metadata: { promptTokens: 7_000, estimatedPromptTokens: 10_000 },
      }),
    ];
    expect(computeCalibrationFactor(untagged, "model-alpha")).toBe(1.0);
    expect(computeCalibrationFactor(untagged)).toBeLessThan(0.8);
  });

  it("clamps estimateTokens to [0.4, 2.5], computeCalibrationFactor to [0.45, 1.8], and ignores NaN/Infinity/0/negative telemetry", () => {
    const base = 4 * 0.8 * 1.08;
    expect(estimateTokens("你好世界", 10)).toBe(Math.ceil(base * 2.5));
    expect(estimateTokens("你好世界", 0.1)).toBe(Math.ceil(base * 0.4));
    expect(estimateTokens("你好世界", 0)).toBe(Math.ceil(base * 0.4));
    expect(estimateTokens("你好世界", -5)).toBe(Math.ceil(base * 0.4));
    expect(estimateTokens("你好世界", Number.NaN)).toBe(Math.ceil(base));
    expect(estimateTokens("你好世界", Number.POSITIVE_INFINITY)).toBe(Math.ceil(base));
    expect(estimateTokens("你好世界", Number.NEGATIVE_INFINITY)).toBe(Math.ceil(base));

    const dirtyAncestry: MessageNodeDto[] = [
      makeNode(0, "assistant", "valid", {
        metadata: {
          modelId: "model-x",
          promptTokens: 7_000,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(1, "assistant", "nan", {
        metadata: {
          modelId: "model-x",
          promptTokens: Number.NaN,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(2, "assistant", "inf", {
        metadata: {
          modelId: "model-x",
          promptTokens: Number.POSITIVE_INFINITY,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(3, "assistant", "zero", {
        metadata: {
          modelId: "model-x",
          promptTokens: 0,
          estimatedPromptTokens: 10_000,
        },
      }),
      makeNode(4, "assistant", "neg", {
        metadata: {
          modelId: "model-x",
          promptTokens: -100,
          estimatedPromptTokens: 10_000,
        },
      }),
    ];
    expect(computeCalibrationFactor(dirtyAncestry, "model-x")).toBe(0.745);

    const extremeHigh = [
      makeNode(0, "assistant", "high", {
        metadata: {
          modelId: "model-x",
          promptTokens: 500_000,
          estimatedPromptTokens: 10_000,
        },
      }),
    ];
    expect(computeCalibrationFactor(extremeHigh, "model-x")).toBe(1.8);

    const extremeLow = [
      makeNode(0, "assistant", "low", {
        metadata: {
          modelId: "model-x",
          promptTokens: 10,
          estimatedPromptTokens: 50_000,
        },
      }),
    ];
    expect(computeCalibrationFactor(extremeLow, "model-x")).toBe(0.45);
  });

  it("wires optional targetModelId through compilePrompt and buildGoldenPrompt", async () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      ensureDefaultPromptPreset(db);
      ensureDefaultPersona(db);
      const persona = getDefaultPersona(db);
      const char = createCharacter(
        { db },
        {
          name: "校准测试角色",
          description: "简短描述。",
          personality: "",
          scenario: "",
          firstMes: "你好。",
          alternateGreetings: [],
          mesExample: "",
          creatorNotes: "",
          systemPrompt: "",
          postHistoryInstructions: "",
          tags: [],
          creator: "test",
          characterVersion: "1.0",
        },
      );
      const created = createSession(db, {
        characterId: char.id,
        title: "模型隔离测试",
        greetingIndex: 0,
      });
      const rootId = created.ancestry[0]!.id;
      const u1 = appendUserNode(db, created.session.id, rootId, "第一句");
      const a1 = appendAssistantNode(db, created.session.id, u1.id, "第一回复", {
        modelId: "model-a",
        promptTokens: 7_000,
        estimatedPromptTokens: 10_000,
      });
      const u2 = appendUserNode(db, created.session.id, a1.id, "第二句");
      const ancestry = [...created.ancestry, u1, a1, u2];

      const compiledSame = compilePrompt({
        session: { ...created.session, activeLeafId: u2.id },
        character: char,
        persona,
        ancestry,
        targetModelId: "model-a",
      });
      const compiledSwitched = compilePrompt({
        session: { ...created.session, activeLeafId: u2.id },
        character: char,
        persona,
        ancestry,
        targetModelId: "model-b",
      });
      expect(compiledSame.inspector.calibrationFactor).toBe(0.745);
      expect(compiledSwitched.inspector.calibrationFactor).toBe(1.0);

      const memoryDeps = {
        db,
        resolveEmbeddingProvider: () => null,
        resolveMemoryProvider: () => null,
        forceDisableVec: true,
      };
      const goldenSame = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: { ...created.session, activeLeafId: u2.id },
          character: char,
          persona,
          ancestry,
          mode: "turn",
          targetModelId: "model-a",
        },
      );
      const goldenSwitched = await buildGoldenPrompt(
        { db, memoryDeps },
        {
          session: { ...created.session, activeLeafId: u2.id },
          character: char,
          persona,
          ancestry,
          mode: "turn",
          targetModelId: "model-b",
        },
      );
      expect(goldenSame.inspector.calibrationFactor).toBe(0.745);
      expect(goldenSwitched.inspector.calibrationFactor).toBe(1.0);
    } finally {
      closeDatabase(db);
    }
  });
});

describe("angle-bracket macros & empty constant XML wrapper guard", () => {
  it("expands <user>/<User>/<char>/<CHAR> in a single pass without mangling <user_id>, </user>, attributes, or self-closing tags", () => {
    const out = expandMacros(
      "<user>与<User>遇见了<char>（<CHAR>），保留<user_id>、</user>、<user class=\"x\">、<user/>、<character>、<roles>。",
      { charName: "白川凛音", userName: "Mr. $&", seed: "f5_macro" },
    );
    expect(out).toBe(
      "Mr. $&与Mr. $&遇见了白川凛音（白川凛音），保留<user_id>、</user>、<user class=\"x\">、<user/>、<character>、<roles>。",
    );

    // Single-pass guarantee: userName containing `<char>` must not re-expand
    expect(
      expandMacros("你好 <user> 和 {{user}}", {
        charName: "白川凛音",
        userName: "<char>",
      }),
    ).toBe("你好 <char> 和 <char>");
  });

  it("strips orphaned adjacent empty <roles>...</roles> constant XML wrappers in staticSystemPrefix while keeping guide text, non-empty wrappers, and byte-stability across turns", () => {
    const book = buildEnsembleReplayBook({ tokenBudget: 25_000 });
    const character = buildEnsembleReplayCharacter();
    const persona = buildEnsembleReplayPersona();
    const session = buildEnsembleReplaySession();
    const ancestry = buildEnsembleTurn5Ancestry();

    const makeSnippets = (slice: readonly MessageNodeDto[]): InjectedLoreSnippet[] => {
      const evaluated = evaluateLorebooks({
        books: [book],
        ancestryContents: slice.map((n) => n.content),
        latestUserIndex: slice.length - 1,
        charName: character.name,
        userName: persona.name,
        tokenEstimator: (text) => estimateTokens(text),
      });
      return evaluated.triggered.map((item) => ({
        id: item.entry.id,
        name: item.entry.name,
        content: item.entry.content,
        position: item.entry.position,
        depth: item.entry.depth,
        insertionOrder: item.entry.insertionOrder,
        constant: item.entry.constant,
        triggerReason: item.triggerReason,
      }));
    };

    const turn1 = compilePrompt({
      session,
      character,
      persona,
      ancestry: ancestry.slice(0, 1),
      loreSnippets: makeSnippets(ancestry.slice(0, 1)),
      budgetTokens: 32_768,
    });
    const turn5 = compilePrompt({
      session,
      character,
      persona,
      ancestry,
      loreSnippets: makeSnippets(ancestry),
      budgetTokens: 32_768,
    });

    // Empty <roles> / </roles> shell stripped from staticSystemPrefix while <人物使用约定> stays intact
    expect(turn1.compiled.staticSystemPrefix).toContain("<人物使用约定>");
    expect(turn1.compiled.staticSystemPrefix).not.toContain("<roles>");
    expect(turn1.compiled.staticSystemPrefix).not.toContain("</roles>");
    expect(turn1.compiled.staticSystemPrefix).not.toContain("[世界设定：标签尾]");
    // Byte-stable across turns (I-5)
    expect(turn5.compiled.staticSystemPrefix).toBe(turn1.compiled.staticSystemPrefix);

    // Pure-tag wrapper header (only `<roles>`) is completely dropped along with `</roles>`
    const bareWrapper = compilePrompt({
      session,
      character,
      persona,
      ancestry: ancestry.slice(0, 1),
      loreSnippets: [
        {
          id: "open",
          name: "头",
          content: "<roles>",
          position: "before_char",
          insertionOrder: 5,
          constant: true,
          triggerReason: "constant",
        },
        {
          id: "close",
          name: "尾",
          content: "</roles>",
          position: "before_char",
          insertionOrder: 29,
          constant: true,
          triggerReason: "constant",
        },
      ],
      budgetTokens: 16_384,
    });
    expect(bareWrapper.compiled.staticSystemPrefix).not.toContain("[世界设定：头]");
    expect(bareWrapper.compiled.staticSystemPrefix).not.toContain("[世界设定：尾]");
    expect(bareWrapper.compiled.staticSystemPrefix).not.toContain("<roles>");
    expect(bareWrapper.compiled.staticSystemPrefix).not.toContain("</roles>");

    // Non-empty constant wrapper pair MUST be preserved intact
    const nonEmptyWrapper = compilePrompt({
      session,
      character,
      persona,
      ancestry: ancestry.slice(0, 1),
      loreSnippets: [
        {
          id: "open",
          name: "头",
          content: "<roles>",
          position: "before_char",
          insertionOrder: 5,
          constant: true,
          triggerReason: "constant",
        },
        {
          id: "mid",
          name: "常驻角色",
          content: "<npc>常驻正文</npc>",
          position: "before_char",
          insertionOrder: 10,
          constant: true,
          triggerReason: "constant",
        },
        {
          id: "close",
          name: "尾",
          content: "</roles>",
          position: "before_char",
          insertionOrder: 29,
          constant: true,
          triggerReason: "constant",
        },
      ],
      budgetTokens: 16_384,
    });
    expect(nonEmptyWrapper.compiled.staticSystemPrefix).toContain("<roles>");
    expect(nonEmptyWrapper.compiled.staticSystemPrefix).toContain("<npc>常驻正文</npc>");
    expect(nonEmptyWrapper.compiled.staticSystemPrefix).toContain("</roles>");
  });

  describe("65_536 default budget, modelContextWindow clamp & chunked history hard-cut", () => {
    it("locks stride/floor constants and enforces pure computeChunkedHistoryDropCount boundaries", () => {
      expect(HISTORY_HARD_CUT_STRIDE_TURNS).toBe(4);
      expect(HISTORY_HARD_CUT_STRIDE_MESSAGES).toBe(8);
      expect(HISTORY_HARD_CUT_MIN_RETAINED_MESSAGES).toBe(6);

      expect(
        computeChunkedHistoryDropCount({ totalMessages: 20, minDropToFit: 0 }),
      ).toBe(0);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 20, minDropToFit: 1 }),
      ).toBe(8);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 22, minDropToFit: 3 }),
      ).toBe(8);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 26, minDropToFit: 7 }),
      ).toBe(8);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 28, minDropToFit: 9 }),
      ).toBe(16);
      // When rounding up to full stride would leave < 6 messages, fall back to exact minDropToFit
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 10, minDropToFit: 1 }),
      ).toBe(1);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 14, minDropToFit: 1 }),
      ).toBe(8);
      // NEVER drop the trailing latest message even when minDropToFit >= totalMessages
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 5, minDropToFit: 99 }),
      ).toBe(4);
      expect(
        computeChunkedHistoryDropCount({ totalMessages: 1, minDropToFit: 1 }),
      ).toBe(0);
    });

    it("clamps default 65_536 budget to modelContextWindow while preserving explicit saved session budgets", () => {
      const ancestry = [
        makeNode(0, "assistant", "开场白。"),
        makeNode(1, "user", "继续。"),
      ];
      const defaultSession = makeSession({
        activeLeafId: ancestry[1]!.id,
        samplingParams: { maxTokens: 1_024, antiGodmodding: true },
      });
      const clamped = compilePrompt({
        session: defaultSession,
        character: makeCharacter(),
        persona: makePersona(),
        ancestry,
        modelContextWindow: 32_768,
      });
      // min(65_536, 32_768) - 1_024 = 31_744
      expect(clamped.inspector.budgetTokens).toBe(31_744);

      const savedLegacySession = makeSession({
        activeLeafId: ancestry[1]!.id,
        samplingParams: {
          maxTokens: 1_024,
          contextBudgetTokens: 16_384,
          antiGodmodding: true,
        },
      });
      const preserved = compilePrompt({
        session: savedLegacySession,
        character: makeCharacter(),
        persona: makePersona(),
        ancestry,
        modelContextWindow: 128_000,
      });
      // Explicit saved 16_384 stays untouched when below modelContextWindow
      expect(preserved.inspector.budgetTokens).toBe(15_360);

      // pi-ai catalog helper returns undefined for faux/uncataloged models and positive window for cataloged ones
      expect(
        resolveKnownModelContextWindow(
          {
            id: "p_faux",
            name: "Faux",
            kind: "faux",
            baseUrl: "faux://local",
            apiKey: "",
            defaultModel: "parallax-faux-v1",
            useOutboundProxy: false,
            isBuiltin: true,
          },
          "parallax-faux-v1",
        ),
      ).toBeUndefined();
      expect(
        resolveKnownModelContextWindow(
          {
            id: "p_custom",
            name: "Local",
            kind: "openai-compatible",
            baseUrl: "http://127.0.0.1:11434/v1",
            apiKey: "",
            defaultModel: "my-local-rp-99b",
            useOutboundProxy: false,
            isBuiltin: false,
          },
          "my-local-rp-99b",
        ),
      ).toBeUndefined();
      expect(
        resolveKnownModelContextWindow(
          {
            id: "p_google",
            name: "Google",
            kind: "google",
            baseUrl: "https://generativelanguage.googleapis.com/v1beta",
            apiKey: "plx-demo-key-g3",
            defaultModel: "gemini-2.5-flash",
            useOutboundProxy: false,
            isBuiltin: false,
          },
          "gemini-2.5-flash",
        ),
      ).toBeGreaterThanOrEqual(1_000_000);
    });

    it("keeps compiledMessages head byte-identical across consecutive non-hard-cut turns, aligns episode_summary on chunk boundary, and conserves dialog node IDs (I-13)", () => {
      const filler = "舞台灯光映照着琴弦与排练室木地板，众人核对节拍器速度与和声。".repeat(7);
      const makeDialogTurn = (idx: number, summary: string | null = null): MessageNodeDto => {
        const role = idx % 2 === 0 ? "user" : "assistant";
        return makeNode(
          idx,
          role,
          `[MSG_${String(idx).padStart(2, "0")}] ${filler}`,
          { episodeSummary: summary },
        );
      };

      // Build 28 alternating messages (14 turns); attach episode_summary on chunk-0 boundary idx=7
      const allNodes: MessageNodeDto[] = [];
      for (let i = 0; i < 28; i += 1) {
        allNodes.push(
          makeDialogTurn(
            i,
            i === 7 ? "第一阶段排练摘要：众人完成第一首曲目编排。" : null,
          ),
        );
      }

      // Pick a budget where 18 messages fit with margin, and 20 messages overflow by 1..2 messages
      const baseSession = makeSession({
        samplingParams: {
          maxTokens: 512,
          contextBudgetTokens: 3_600,
          antiGodmodding: true,
        },
      });
      const character = makeCharacter({ mesExample: "" });
      const persona = makePersona();

      const compilePrefix = (count: number) => {
        const slice = allNodes.slice(0, count);
        const out = compilePrompt({
          session: { ...baseSession, activeLeafId: slice[slice.length - 1]!.id },
          character,
          persona,
          ancestry: slice,
        });
        // Set conservation: surviving ∪ outOfWindow === allDialogNodeIds (and disjoint)
        const outSet = new Set(out.outOfWindowNodeIds);
        const survivingIds = slice
          .filter((n) =>
            out.compiled.history.some((m) =>
              m.content.includes(`[MSG_${String(allNodes.indexOf(n)).padStart(2, "0")}]`),
            ),
          )
          .map((n) => n.id);
        expect(survivingIds.length + outSet.size).toBe(slice.length);
        for (const id of survivingIds) {
          expect(outSet.has(id)).toBe(false);
        }
        return out;
      };

      // Find the exact first even length where overflow occurs
      let firstOverflowLen = -1;
      for (let len = 14; len <= 24; len += 2) {
        const probe = compilePrefix(len);
        if (probe.outOfWindowNodeIds.length > 0) {
          firstOverflowLen = len;
          break;
        }
      }
      expect(firstOverflowLen).toBeGreaterThanOrEqual(14);
      expect(firstOverflowLen).toBeLessThanOrEqual(22);

      const cutTurn = compilePrefix(firstOverflowLen);
      const nextTurn1 = compilePrefix(firstOverflowLen + 2);
      const nextTurn2 = compilePrefix(firstOverflowLen + 4);

      // Hard-cut dropped an exact multiple of 8 messages (`m0..m7`) and immediately picked up idx=7 summary
      expect(cutTurn.outOfWindowNodeIds.length).toBe(8);
      expect(cutTurn.inspector.includedEpisodeSummaries).toBe(1);
      expect(cutTurn.compiled.dynamicContext).toContain("第一阶段排练摘要");

      // Adjacent non-hard-cut turns share a 100% byte-identical compiledMessages head
      expect(nextTurn1.outOfWindowNodeIds).toEqual(cutTurn.outOfWindowNodeIds);
      expect(nextTurn2.outOfWindowNodeIds).toEqual(cutTurn.outOfWindowNodeIds);
      expect(nextTurn1.compiled.history.slice(0, cutTurn.compiled.history.length)).toEqual(
        cutTurn.compiled.history,
      );
      expect(nextTurn2.compiled.history.slice(0, nextTurn1.compiled.history.length)).toEqual(
        nextTurn1.compiled.history,
      );
    });

    it("never drops the trailing user message on a tight 2_048-token window", () => {
      const longTurn = "长篇现场描写与心理独白测试文本。".repeat(35);
      const nodes: MessageNodeDto[] = [];
      for (let i = 0; i < 12; i += 1) {
        nodes.push(
          makeNode(
            i,
            i % 2 === 0 ? "user" : "assistant",
            i === 12 - 1 ? "FINAL_USER_SENTINEL" : `TURN_${String(i)} ${longTurn}`,
          ),
        );
      }
      nodes.push(makeNode(12, "user", "TRAILING_USER_MUST_SURVIVE 请回答这个问题。"));
      const tight = compilePrompt({
        session: makeSession({
          activeLeafId: nodes[nodes.length - 1]!.id,
          samplingParams: {
            maxTokens: 512,
            contextBudgetTokens: 2_048,
            antiGodmodding: true,
          },
        }),
        character: makeCharacter({ mesExample: "" }),
        persona: makePersona(),
        ancestry: nodes,
      });
      expect(tight.compiled.history.length).toBeGreaterThanOrEqual(1);
      const lastMsg = tight.compiled.history.at(-1);
      expect(lastMsg?.role).toBe("user");
      expect(lastMsg?.content).toContain("TRAILING_USER_MUST_SURVIVE");
      expect(tight.outOfWindowNodeIds).not.toContain(nodes[nodes.length - 1]!.id);
    });
  });
});
