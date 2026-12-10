import {
  type AgentContext,
  type AgentEvent,
  type AgentLoopConfig,
  type AgentMessage,
  type AgentTool,
  type AgentTurnContext,
  type StreamFn,
  runAgentLoop,
} from "@earendil-works/pi-agent-core";
import {
  type Api,
  type AssistantMessage,
  type Model,
  type SystemMessage,
  type ToolResultMessage,
  type UserMessage,
  contentText,
} from "@earendil-works/pi-ai";
import {
  type CharacterDto,
  type ContinueTurnInput,
  type EmptyCompletionReason,
  type ImpersonateInput,
  type MessageNodeDto,
  type MessageNodeMetadata,
  type PersistedToolExchange,
  type ArchivistDiag,
  type RetrievedTraceItem,
  type SendTurnInput,
  type SessionDetailDto,
  type SessionSamplingParams,
  type SseFrame,
  type SwipeTurnInput,
  type UserPersonaDto,
  expandNameMacros,
} from "@parallax/shared";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  type WirePrefixDiagnosticsStore,
  computeWirePrefixHash,
  extractWireStaticPrefix,
} from "../prompts/prefix-diagnostics.ts";
import { estimateTokens } from "../prompts/token-budget.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";
import {
  CONTINUE_DIRECTIVE_MARKER,
  IMPERSONATE_DIRECTIVE_MARKER,
  createFauxStreamFn,
} from "./faux-stream.ts";
import {
  buildPiModel,
  buildPiThinkingBudgets,
  buildProviderOnPayload,
  buildSamplingOverrides,
  createSafePiFetch,
  isThinkingBudgetRejectionError,
  normalizeStepOutputTokens,
  readReasoningTokens,
  resolveKnownModelContextWindow,
  resolvePiApiKey,
  resolvePiReasoningOption,
  resolvePiStreamSimple,
} from "./pi-client.ts";
import {
  type ThinkSplitChunk,
  ThinkStreamSplitter,
  stripThinkTags,
} from "./think-splitter.ts";
import {
  type HistoricalToolResultMeta,
  type TurnRetrievalRuntime,
  buildPersistedToolArtifacts,
  createRetrievalConvertToLlm,
  createRetrievalTransformContext,
  createToolBudgetGuards,
  expandHistoryWithNativeToolExchanges,
  isToolsUnsupportedError,
  wrapStreamFnForToolBudget,
} from "./tool-retrieval.ts";

export { buildPiModel, normalizeStepOutputTokens, readReasoningTokens };

export interface RuntimeSessionStore {
  getSessionDetail(sessionId: string): SessionDetailDto;
  getCharacterById(characterId: string): CharacterDto | null;
  getPersonaById(personaId: string | null): UserPersonaDto | null;
  appendUserNode(
    sessionId: string,
    parentId: string | null,
    content: string,
  ): MessageNodeDto;
  appendAssistantNode(
    sessionId: string,
    parentId: string | null,
    content: string,
    metadata?: MessageNodeMetadata,
    greetingIndex?: number | null,
  ): MessageNodeDto;
  appendToAssistantNode(
    sessionId: string,
    nodeId: string,
    deltaText: string,
    metadataPatch?: Partial<MessageNodeMetadata>,
  ): MessageNodeDto;
  getMessageNode?(sessionId: string, nodeId: string): MessageNodeDto | null;
  deleteMessageNode?(
    sessionId: string,
    nodeId: string,
    options?: { readonly restoreActiveLeafId?: string | null },
  ): void;
}

export interface CompiledTurnPrompt {
  readonly systemPrompt: string;
  readonly staticSystemPrefix?: string;
  readonly dynamicContext?: string;
  readonly postHistoryTail?: string;
  readonly history: ReadonlyArray<{
    readonly role: "user" | "assistant";
    readonly content: string;
    readonly sourceNodeIds?: readonly string[];
  }>;
  readonly historySourceNodeIds?: ReadonlyArray<readonly string[]>;
  readonly outOfWindowNodeIds?: readonly string[];
  readonly injectedLoreIds?: readonly string[];
  readonly injectedMemoryIds?: readonly string[];
  readonly estimatedPromptTokens?: number;
  readonly rawEstimatedPromptTokens?: number;
  readonly retrievedTrace?: readonly RetrievedTraceItem[];
  readonly archivistDiag?: ArchivistDiag;
}

export type PromptCompilerFn = (args: {
  readonly session: SessionDetailDto["session"];
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly ancestry: readonly MessageNodeDto[];
  readonly directorsNote?: string;
  readonly sceneBrief?: string;
  readonly mode: "turn" | "swipe" | "continue" | "impersonate";
  readonly draftHint?: string;
  readonly targetModelId?: string;
  readonly modelContextWindow?: number;
  readonly emit?: (frame: SseFrame) => void;
  readonly signal?: AbortSignal;
}) => CompiledTurnPrompt | Promise<CompiledTurnPrompt>;

export interface ResolvedChatProvider {
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
}

export interface TurnRunnerDeps {
  readonly store: RuntimeSessionStore;
  readonly resolveChatProvider: () => ResolvedChatProvider | null;
  readonly promptCompiler?: PromptCompilerFn;
  readonly streamFnOverride?: StreamFn;
  readonly fauxChunkDelayMs?: number;
  readonly tools?: AgentTool<any>[];
  readonly resolveRetrievalRuntime?: (args: {
    readonly session: SessionDetailDto["session"];
    readonly character: CharacterDto;
    readonly persona: UserPersonaDto | null;
    readonly ancestry: readonly MessageNodeDto[];
    readonly compiled: CompiledTurnPrompt;
    readonly mode: "turn" | "swipe";
    readonly targetModelId: string;
    readonly modelContextWindow?: number;
    readonly directorsNote?: string;
  }) => TurnRetrievalRuntime<CompiledTurnPrompt> | null;
  readonly onTurnConfirmed?: (
    sessionId: string,
    confirmedAssistantNodeId: string,
  ) => void;
  readonly outboundFetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly connectTimeoutMs?: number;
  readonly streamIdleTimeoutMs?: number;
  readonly maxTurnDurationMs?: number;
  readonly abortForceDetachMs?: number;
  readonly prefixDiagnostics?: WirePrefixDiagnosticsStore;
}

const DEFAULT_CONNECT_TIMEOUT_MS = 60_000;
const DEFAULT_STREAM_IDLE_TIMEOUT_MS = 90_000;
const DEFAULT_MAX_TURN_DURATION_MS = 10 * 60_000;
const DEFAULT_ABORT_FORCE_DETACH_MS = 5_000;
const MESSAGE_OVERHEAD_TOKENS = 4;

export interface PreparedStreamHandle {
  readonly turnId: string;
  readonly execute: (
    emit: (frame: SseFrame) => void,
    signal?: AbortSignal,
    requestId?: string,
  ) => Promise<void>;
  readonly release: () => void;
}

interface ActiveSessionStream {
  readonly turnId: string;
  readonly controller: AbortController;
}

function expandBasicMacros(
  text: string,
  charName: string,
  userName: string,
): string {
  return expandNameMacros(text, charName, userName);
}

function coalesceHistory(
  entries: ReadonlyArray<{ readonly role: "user" | "assistant"; readonly content: string }>,
): Array<{ role: "user" | "assistant"; content: string }> {
  const coalesced: Array<{ role: "user" | "assistant"; content: string }> = [];
  for (const entry of entries) {
    const trimmed = entry.content.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const previous = coalesced.at(-1);
    if (previous && previous.role === entry.role) {
      previous.content = `${previous.content}\n\n${trimmed}`;
    } else {
      coalesced.push({ role: entry.role, content: trimmed });
    }
  }
  return coalesced;
}

function appendUserDirective(
  history: Array<{ role: "user" | "assistant"; content: string }>,
  directive: string,
): void {
  const previous = history.at(-1);
  if (previous && previous.role === "user") {
    previous.content = `${previous.content}\n\n${directive}`;
  } else {
    history.push({ role: "user", content: directive });
  }
}

export const defaultPromptCompiler: PromptCompilerFn = ({
  session,
  character,
  persona,
  ancestry,
  directorsNote,
  sceneBrief,
  mode,
  draftHint,
}) => {
  const charName = character.name.trim() || "Assistant";
  const userName = persona?.name.trim() || "User";
  const expand = (text: string) => expandBasicMacros(text, charName, userName);

  const systemParts: string[] = [];
  if (character.systemPrompt.trim()) {
    systemParts.push(expand(character.systemPrompt.trim()));
  } else {
    systemParts.push(
      `You are roleplaying as ${charName}. Stay strictly in character and write vivid, immersive narrative prose in the language used by ${userName}.`,
    );
  }

  if (character.description.trim()) {
    systemParts.push(`# Character: ${charName}\n${expand(character.description.trim())}`);
  }
  if (character.personality.trim()) {
    systemParts.push(`# Personality\n${expand(character.personality.trim())}`);
  }
  if (character.scenario.trim()) {
    systemParts.push(`# Scenario\n${expand(character.scenario.trim())}`);
  }
  if (persona && (persona.name.trim() || persona.description.trim())) {
    const personaBody = persona.description.trim()
      ? `${userName}: ${expand(persona.description.trim())}`
      : userName;
    systemParts.push(`# User Persona\n${personaBody}`);
  }
  if (character.mesExample.trim()) {
    systemParts.push(`# Example Dialogue\n${expand(character.mesExample.trim())}`);
  }

  // Fold any explicit system nodes from ancestry into the system prompt
  for (const node of ancestry) {
    if (node.role === "system") {
      const cleaned = stripThinkTags(node.content);
      if (cleaned.length > 0) {
        systemParts.push(expand(cleaned));
      }
    }
  }

  if (character.postHistoryInstructions.trim()) {
    systemParts.push(expand(character.postHistoryInstructions.trim()));
  }

  if (session.samplingParams.antiGodmodding !== false && mode !== "impersonate") {
    systemParts.push(
      `Do not speak, decide actions, or narrate internal thoughts for ${userName}; only control ${charName} and the surrounding environment.`,
    );
  }

  const effectiveSceneBrief = sceneBrief?.trim() ?? "";
  if (effectiveSceneBrief.length > 0) {
    systemParts.push(`<scene_brief>\n${expand(effectiveSceneBrief)}\n</scene_brief>`);
  }

  const effectiveDirectorsNote =
    directorsNote?.trim() || session.samplingParams.directorsNote?.trim() || "";
  if (effectiveDirectorsNote.length > 0) {
    systemParts.push(`# Director's Note\n${expand(effectiveDirectorsNote)}`);
  }

  // Strip 100% of <think> blocks from prior assistant turns (never strip user messages)
  const rawHistory: Array<{ role: "user" | "assistant"; content: string }> = [];
  for (const node of ancestry) {
    if (node.role === "user" || node.role === "assistant") {
      const cleaned =
        node.role === "assistant"
          ? stripThinkTags(node.content)
          : node.content.trim();
      if (cleaned.length > 0) {
        rawHistory.push({ role: node.role, content: expand(cleaned) });
      }
    }
  }

  const history = coalesceHistory(rawHistory);

  if (mode === "continue") {
    // Guarantee zero consecutive assistant -> assistant messages by appending
    // a synthetic user continuation directive as the final message.
    appendUserDirective(
      history,
      `${CONTINUE_DIRECTIVE_MARKER}\n请紧接上一条回复末尾自然续写，保持相同视角与节奏，不要重复已有句子。`,
    );
  } else if (mode === "impersonate") {
    const hintSuffix = draftHint?.trim()
      ? `\n补充方向：${draftHint.trim()}`
      : "";
    appendUserDirective(
      history,
      `${IMPERSONATE_DIRECTIVE_MARKER}\n请以「${userName}」的第一人称视角起草下一条回复草稿，自然承接当前剧情，不要替「${charName}」行动。${hintSuffix}`,
    );
  } else if (history.length === 0 || history.at(-1)?.role !== "user") {
    appendUserDirective(
      history,
      `请以「${charName}」的身份开启或继续当前场景。`,
    );
  }

  const systemPrompt = systemParts.join("\n\n");
  const rawEstimatedPromptTokens =
    estimateTokens(systemPrompt, 1.0) +
    history.reduce(
      (sum, item) =>
        sum + estimateTokens(item.content, 1.0) + MESSAGE_OVERHEAD_TOKENS,
      0,
    );

  return {
    systemPrompt,
    history,
    estimatedPromptTokens: rawEstimatedPromptTokens,
    rawEstimatedPromptTokens,
  };
};

function createEmptyUsage() {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

function classifyEmptyCompletionReason(
  summary: LoopExecutionSummary,
): EmptyCompletionReason | undefined {
  if (summary.aborted || summary.errorMessage !== null) {
    return undefined;
  }
  if (summary.visibleText.trim().length > 0) {
    return undefined;
  }
  return summary.finishReason === "length"
    ? "reasoning_exhausted"
    : "empty_completion";
}

const LOG_ERROR_MESSAGE_MAX_CHARS = 240;

type MainTurnDiagnosticOutcome =
  | "compile_error"
  | "compile_aborted"
  | "upstream_error"
  | "timeout"
  | "aborted"
  | "superseded";

function sanitizeLogErrorText(
  raw: string | null | undefined,
  apiKey?: string,
): string | null {
  if (!raw) {
    return null;
  }
  let text = raw.replace(/[\r\n\t]+/g, " ").trim();
  if (text.length === 0) {
    return null;
  }
  const trimmedKey = apiKey?.trim() ?? "";
  if (trimmedKey.length >= 4) {
    text = text.split(trimmedKey).join("[REDACTED]");
    const encodedKey = encodeURIComponent(trimmedKey);
    if (encodedKey !== trimmedKey) {
      text = text.split(encodedKey).join("[REDACTED]");
    }
  }
  text = text
    .replace(/(https?:\/\/)[^/\s@]+:[^/\s@]+@/gi, "$1[REDACTED]@")
    .replace(
      /\b((?:Proxy-)?Authorization)\s*[:=]\s*(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]+/gi,
      "$1: $2 [REDACTED]",
    )
    .replace(/\b(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{8,}/gi, "$1 [REDACTED]")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]")
    .replace(/\bAIza[A-Za-z0-9_-]{12,}\b/g, "[REDACTED]")
    .replace(
      /([?&](?:api[_-]?key|key|access[_-]?token|token|client[_-]?secret|secret)=)[^&\s]+/gi,
      "$1[REDACTED]",
    )
    .replace(
      /(["']?(?:x-(?:goog-)?api-key|api[_-]?key|apikey|(?:proxy-)?authorization|access[_-]?token|client[_-]?secret)["']?\s*[:=]\s*["']?)[^\s,;}"']+/gi,
      "$1[REDACTED]",
    );
  if (text.length > LOG_ERROR_MESSAGE_MAX_CHARS) {
    return `${text.slice(0, LOG_ERROR_MESSAGE_MAX_CHARS - 1)}…`;
  }
  return text;
}

function createMainTurnOutcomeLogger(ctx: {
  readonly sessionId: string;
  readonly turnId: string;
  readonly mode: "turn" | "swipe" | "continue" | "impersonate";
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
  readonly startedAtMs: number;
}) {
  return (details: {
    readonly outcome: MainTurnDiagnosticOutcome;
    readonly errorCode?: string | null;
    readonly httpStatus?: number | null;
    readonly timeoutKind?: "connect" | "idle" | "deadline" | null;
    readonly abortedByClient?: boolean;
    readonly partialPersisted?: boolean;
    readonly userNodeRolledBack?: boolean;
    readonly visibleChars?: number;
    readonly thinkingChars?: number;
    readonly message?: string | null;
  }): void => {
    const record = JSON.stringify({
      component: "turn-runner",
      operation: "stream_outcome",
      sessionId: ctx.sessionId,
      turnId: ctx.turnId,
      mode: ctx.mode,
      providerId: ctx.provider.id,
      providerKind: ctx.provider.kind,
      modelId: ctx.modelId.trim() || ctx.provider.defaultModel.trim(),
      outcome: details.outcome,
      errorCode: details.errorCode ?? null,
      httpStatus: details.httpStatus ?? null,
      timeoutKind: details.timeoutKind ?? null,
      elapsedMs: Math.max(0, Math.round(Date.now() - ctx.startedAtMs)),
      abortedByClient: details.abortedByClient ?? false,
      partialPersisted: details.partialPersisted ?? false,
      userNodeRolledBack: details.userNodeRolledBack ?? false,
      visibleChars: details.visibleChars ?? 0,
      thinkingChars: details.thinkingChars ?? 0,
      message: sanitizeLogErrorText(details.message, ctx.provider.apiKey),
    });
    process.stderr.write(`[parallax-server] warning: ${record}\n`);
  };
}

function logEmptyProseRetryFallback(
  provider: ProviderSecretRecord,
  modelId: string,
  reason: "timeout" | "upstream_error",
): void {
  const record = JSON.stringify({
    component: "turn-runner",
    operation: "empty_prose_retry",
    providerId: provider.id,
    providerKind: provider.kind,
    modelId: modelId.trim() || provider.defaultModel.trim(),
    reason,
  });
  process.stderr.write(`[parallax-server] warning: ${record}\n`);
}

function logThinkingBudgetDowngrade(args: {
  readonly sessionId: string;
  readonly mode: "turn" | "swipe" | "continue" | "impersonate";
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
  readonly httpStatus: number | null;
  readonly requestedBudgetTokens: number;
  readonly appliedField: string;
  readonly fallbackEffort: string;
  readonly message: string | null;
}): void {
  const record = JSON.stringify({
    component: "turn-runner",
    operation: "thinking_budget_downgrade",
    sessionId: args.sessionId,
    mode: args.mode,
    providerId: args.provider.id,
    providerKind: args.provider.kind,
    modelId: args.modelId.trim() || args.provider.defaultModel.trim(),
    httpStatus: args.httpStatus,
    requestedBudgetTokens: args.requestedBudgetTokens,
    appliedField: args.appliedField,
    fallbackEffort: args.fallbackEffort,
    reason: "unsupported_thinking_budget",
    message: sanitizeLogErrorText(args.message, args.provider.apiKey),
  });
  process.stderr.write(`[parallax-server] warning: ${record}\n`);
}

function safeSerializeArgs(args: unknown): string {
  try {
    return JSON.stringify(args ?? {});
  } catch {
    return "{}";
  }
}

function summarizeToolResult(result: unknown): string {
  if (result && typeof result === "object" && "content" in result) {
    const maybeContent = (result as { content?: unknown }).content;
    if (Array.isArray(maybeContent)) {
      const text = contentText(
        maybeContent as Array<{ type: "text"; text: string }>,
      ).trim();
      if (text.length > 0) {
        return text.length > 400 ? `${text.slice(0, 400)}…` : text;
      }
    }
  }
  try {
    const serialized = JSON.stringify(result);
    if (serialized) {
      return serialized.length > 400 ? `${serialized.slice(0, 400)}…` : serialized;
    }
  } catch {
    // Fallback below
  }
  return "completed";
}

/**
 * Converts a `CompiledTurnPrompt` into `pi-agent-core` `AgentContext` + trigger prompt.
 *
 * When split Prompt Cache fields (`staticSystemPrefix` / `dynamicContext` /
 * `postHistoryTail`) are provided, emits strictly ONE leading `SystemMessage`
 * carrying only `staticSystemPrefix` (byte-stable across turns and immune to
 * `pi-ai`'s `collapseSystemMessages` across OpenAI, Anthropic, and Google),
 * preserves prior history messages verbatim for prefix caching, and brackets the
 * final user trigger message with `dynamicContext` before and `postHistoryTail`
 * strictly after the conversation history.
 */
export function buildAgentInput(
  compiled: CompiledTurnPrompt,
  model: Model<Api>,
  tools: AgentTool<any>[] | undefined,
): { readonly context: AgentContext; readonly prompts: AgentMessage[] } {
  const now = Date.now();
  const initialMessages: AgentMessage[] = [];

  const usesCacheStableSplit =
    compiled.staticSystemPrefix !== undefined ||
    compiled.dynamicContext !== undefined ||
    compiled.postHistoryTail !== undefined;

  const leadingSystemText = usesCacheStableSplit
    ? (compiled.staticSystemPrefix ?? "").trim()
    : compiled.systemPrompt.trim();

  if (leadingSystemText.length > 0) {
    const systemMessage: SystemMessage = {
      role: "system",
      content: leadingSystemText,
      timestamp: now,
    };
    initialMessages.push(systemMessage);
  }

  const normalizedHistory = [...compiled.history];
  if (normalizedHistory.length === 0) {
    normalizedHistory.push({ role: "user", content: "继续当前对话。" });
  } else if (normalizedHistory.at(-1)?.role !== "user") {
    normalizedHistory.push({ role: "user", content: "请继续回应。" });
  }

  const lastEntry = normalizedHistory.pop()!;
  for (const entry of normalizedHistory) {
    if (entry.role === "user") {
      const userMsg: UserMessage = {
        role: "user",
        content: entry.content,
        timestamp: now,
      };
      initialMessages.push(userMsg);
    } else {
      const assistantMsg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text: entry.content }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: createEmptyUsage(),
        stopReason: "stop",
        timestamp: now,
      };
      initialMessages.push(assistantMsg);
    }
  }

  let triggerContent = lastEntry.content;
  if (usesCacheStableSplit) {
    const dynamicText = (compiled.dynamicContext ?? "").trim();
    const tailText = (compiled.postHistoryTail ?? "").trim();
    const parts: string[] = [];
    if (dynamicText.length > 0) {
      parts.push(`<context_reference>\n${dynamicText}\n</context_reference>`);
    }
    parts.push(lastEntry.content);
    if (tailText.length > 0) {
      parts.push(
        `<post_history_directives>\n${tailText}\n</post_history_directives>`,
      );
    }
    triggerContent = parts.join("\n\n");
  }

  const triggerPrompt: UserMessage = {
    role: "user",
    content: triggerContent,
    timestamp: now,
  };

  return {
    context: {
      messages: initialMessages,
      tools,
    },
    prompts: [triggerPrompt],
  };
}

interface LoopExecutionSummary {
  readonly visibleText: string;
  readonly thinkingText: string;
  readonly promptTokens: number | null;
  readonly cacheReadTokens: number | null;
  readonly cacheWriteTokens: number | null;
  readonly reasoningTokens: number | null;
  readonly wirePrefixHash: string | null;
  readonly firstStepPromptTokens: number | null;
  readonly llmStepCount: number;
  readonly completionTokens: number | null;
  readonly finishReason: string;
  readonly aborted: boolean;
  readonly errorMessage: string | null;
  readonly httpStatus: number | null;
  readonly timeoutKind: "connect" | "idle" | "deadline" | null;
  readonly toolExchanges?: readonly PersistedToolExchange[];
  readonly retrievedTrace?: readonly RetrievedTraceItem[];
}

function buildCacheUsageMetadata(
  summary: Pick<
    LoopExecutionSummary,
    "cacheReadTokens" | "cacheWriteTokens" | "reasoningTokens" | "wirePrefixHash"
  >,
): Partial<MessageNodeMetadata> {
  return {
    ...(summary.cacheReadTokens !== null
      ? { cacheReadTokens: summary.cacheReadTokens }
      : {}),
    ...(summary.cacheWriteTokens !== null
      ? { cacheWriteTokens: summary.cacheWriteTokens }
      : {}),
    ...(summary.reasoningTokens !== null
      ? { reasoningTokens: summary.reasoningTokens }
      : {}),
    ...(summary.wirePrefixHash !== null
      ? { wirePrefixHash: summary.wirePrefixHash }
      : {}),
  };
}

export class TurnRunner {
  private readonly deps: TurnRunnerDeps;
  private readonly compilePrompt: PromptCompilerFn;
  private readonly activeStreams = new Map<string, ActiveSessionStream>();

  constructor(deps: TurnRunnerDeps) {
    this.deps = deps;
    this.compilePrompt = deps.promptCompiler ?? defaultPromptCompiler;
  }

  isSessionActive(sessionId: string): boolean {
    return this.activeStreams.has(sessionId);
  }

  abortSession(sessionId: string, expectedTurnId?: string): boolean {
    const active = this.activeStreams.get(sessionId);
    if (!active) {
      return false;
    }
    if (expectedTurnId !== undefined && active.turnId !== expectedTurnId) {
      return false;
    }
    active.controller.abort(new Error("Session generation stopped by user."));
    return true;
  }

  abortAll(): void {
    for (const active of this.activeStreams.values()) {
      active.controller.abort(new Error("Server shutting down."));
    }
  }

  private isCurrentGeneration(
    sessionId: string,
    active: ActiveSessionStream,
  ): boolean {
    return this.activeStreams.get(sessionId) === active;
  }

  private acquireSessionLock(
    sessionId: string,
    options: { readonly replaceExisting?: boolean } = {},
  ): {
    readonly active: ActiveSessionStream;
    readonly release: () => void;
  } {
    const existing = this.activeStreams.get(sessionId);
    if (existing) {
      if (!options.replaceExisting) {
        throw new AppError(
          409,
          "SESSION_STREAM_ACTIVE",
          "A generation stream is already active for this session.",
        );
      }
      existing.controller.abort(
        new Error("Session generation superseded by swipe."),
      );
    }
    const active: ActiveSessionStream = {
      turnId: createId("turn"),
      controller: new AbortController(),
    };
    this.activeStreams.set(sessionId, active);
    let released = false;
    const release = () => {
      if (released) {
        return;
      }
      released = true;
      if (this.activeStreams.get(sessionId) === active) {
        this.activeStreams.delete(sessionId);
      }
    };
    return { active, release };
  }

  private resolveTurnResources(sessionId: string): {
    readonly detail: SessionDetailDto;
    readonly character: CharacterDto;
    readonly persona: UserPersonaDto | null;
    readonly resolvedProvider: ResolvedChatProvider;
  } {
    const detail = this.deps.store.getSessionDetail(sessionId);
    const character = this.deps.store.getCharacterById(detail.session.characterId);
    if (!character) {
      throw new AppError(
        404,
        "CHARACTER_NOT_FOUND",
        "Character for this session was not found.",
      );
    }
    const persona = this.deps.store.getPersonaById(detail.session.personaId);
    const resolvedProvider = this.deps.resolveChatProvider();
    if (!resolvedProvider) {
      throw new AppError(
        400,
        "PROVIDER_NOT_CONFIGURED",
        "No chat model provider is bound to the chat slot.",
      );
    }
    return { detail, character, persona, resolvedProvider };
  }

  private resolveStreamFn(
    provider: ProviderSecretRecord,
    model: Model<Api>,
  ): StreamFn {
    if (this.deps.streamFnOverride) {
      return this.deps.streamFnOverride;
    }
    if (provider.kind === "faux") {
      return createFauxStreamFn({
        chunkDelayMs: this.deps.fauxChunkDelayMs,
      });
    }
    return resolvePiStreamSimple(model);
  }

  private async runPiAgentStream(args: {
    readonly sessionId: string;
    readonly mode: "turn" | "swipe" | "continue" | "impersonate";
    readonly compiled: CompiledTurnPrompt;
    readonly ancestry?: readonly MessageNodeDto[];
    readonly retrievalRuntime?: TurnRetrievalRuntime<CompiledTurnPrompt> | null;
    readonly resolvedProvider: ResolvedChatProvider;
    readonly samplingParams: SessionSamplingParams;
    readonly disableTools?: boolean;
    readonly emit: (frame: SseFrame) => void;
    readonly signal: AbortSignal;
  }): Promise<LoopExecutionSummary> {
    const {
      sessionId,
      mode,
      compiled,
      ancestry,
      retrievalRuntime = null,
      resolvedProvider,
      samplingParams,
      disableTools,
      emit,
      signal,
    } = args;
    const { provider, modelId } = resolvedProvider;
    const model = buildPiModel(provider, modelId, samplingParams);
    const streamFn = this.resolveStreamFn(provider, model);
    const connectTimeoutMs = Math.max(
      1,
      Math.floor(this.deps.connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS),
    );
    const streamIdleTimeoutMs = Math.max(
      1,
      Math.floor(
        this.deps.streamIdleTimeoutMs ?? DEFAULT_STREAM_IDLE_TIMEOUT_MS,
      ),
    );
    const maxTurnDurationMs = Math.max(
      1,
      Math.floor(
        this.deps.maxTurnDurationMs ?? DEFAULT_MAX_TURN_DURATION_MS,
      ),
    );
    const abortForceDetachMs = Math.max(
      1,
      Math.floor(
        this.deps.abortForceDetachMs ?? DEFAULT_ABORT_FORCE_DETACH_MS,
      ),
    );

    let timeoutKind: "connect" | "idle" | "deadline" | null = null;
    let lastHttpStatus: number | null = null;
    const watchdogController = new AbortController();
    const onExternalAbort = () => {
      watchdogController.abort(signal.reason);
    };
    if (signal.aborted) {
      onExternalAbort();
    } else {
      signal.addEventListener("abort", onExternalAbort, { once: true });
    }

    let idleTimer: ReturnType<typeof setTimeout> | undefined;
    let activeToolCount = 0;
    let awaitingHeaders = false;
    let settled = false;

    const clearIdleTimer = () => {
      if (idleTimer !== undefined) {
        clearTimeout(idleTimer);
        idleTimer = undefined;
      }
    };

    const armIdleTimer = () => {
      clearIdleTimer();
      if (
        settled ||
        activeToolCount > 0 ||
        awaitingHeaders ||
        watchdogController.signal.aborted
      ) {
        return;
      }
      idleTimer = setTimeout(() => {
        if (!signal.aborted && timeoutKind === null) {
          timeoutKind = "idle";
        }
        watchdogController.abort(
          new Error(
            `Upstream model stream timed out after ${String(streamIdleTimeoutMs)}ms of inactivity.`,
          ),
        );
      }, streamIdleTimeoutMs);
      idleTimer.unref();
    };

    const safeFetch = createSafePiFetch({
      fetchImpl: this.deps.outboundFetchImpl,
      lookupFn: this.deps.lookupFn,
      useOutboundProxy: provider.useOutboundProxy,
      connectTimeoutMs,
      onFetchStart: () => {
        awaitingHeaders = true;
        clearIdleTimer();
      },
      onFetchHeaders: () => {
        awaitingHeaders = false;
        armIdleTimer();
      },
      onConnectTimeout: () => {
        if (!signal.aborted && timeoutKind === null) {
          timeoutKind = "connect";
        }
      },
    });

    const apiKey = resolvePiApiKey(provider);

    let splitter = new ThinkStreamSplitter();
    let activeCompiled = compiled;
    let budgetDowngradeUsed = false;
    let toolsDowngradeUsed = false;
    let flattenTools = false;
    let activeToolResultMeta = new Map<string, HistoricalToolResultMeta>();
    const hasHistoricalToolExchanges = Boolean(
      ancestry?.some((node) => (node.metadata.toolExchanges?.length ?? 0) > 0),
    );
    const mutedLoreIds = new Set(samplingParams.mutedLoreEntryIds ?? []);
    const toolBudgetGuards = retrievalRuntime ? createToolBudgetGuards() : null;
    let capturedExchanges: Array<{
      readonly assistantMessage: AssistantMessage;
      readonly toolResults: readonly ToolResultMessage[];
    }> = [];
    let emptyProseRetryUsed = false;
    let emptyProseRetryInitialStopReason: "length" | "stop" = "length";
    let pendingEmptyProseRetry = false;
    let liveReasoningEffort = samplingParams.reasoningEffort;
    let liveThinkingBudgetTokens = samplingParams.thinkingBudgetTokens;
    let thinkingBudgetAppliedField: string | null = null;
    let anyToolCallEmitted = false;
    let visibleText = "";
    let thinkingText = "";
    let promptTokens: number | null = null;
    let cacheReadTokens: number | null = null;
    let cacheWriteTokens: number | null = null;
    let reasoningTokens: number | null = null;
    let wirePrefixHash: string | null = null;
    let firstStepPromptTokens: number | null = null;
    let llmStepCount = 0;
    let completionTokens: number | null = null;
    let finishReason = "stop";
    let errorMessage: string | null = null;

    const shouldRetryEmptyProse = (turn: AgentTurnContext): boolean =>
      (mode === "turn" || mode === "swipe") &&
      !emptyProseRetryUsed &&
      !watchdogController.signal.aborted &&
      (turn.message.stopReason === "length" ||
        (turn.message.stopReason === "stop" &&
          thinkingText.trim().length > 0)) &&
      turn.toolResults.length === 0 &&
      visibleText.length === 0 &&
      liveReasoningEffort !== "off";

    const observedSafeFetch: typeof fetch = async (fetchInput, fetchInit) => {
      lastHttpStatus = null;
      const response = await safeFetch(fetchInput, fetchInit);
      lastHttpStatus = response.status;
      return response;
    };

    const createAttemptConfig = (): AgentLoopConfig => ({
      model,
      apiKey,
      sessionId,
      cacheRetention: "short",
      fetch: observedSafeFetch,
      temperature: samplingParams.temperature,
      maxTokens: samplingParams.maxTokens,
      reasoning: resolvePiReasoningOption(
        model,
        liveReasoningEffort,
        liveThinkingBudgetTokens,
      ),
      thinkingBudgets: buildPiThinkingBudgets(liveThinkingBudgetTokens),
      samplingParams: buildSamplingOverrides(samplingParams),
      onPayload: buildProviderOnPayload(samplingParams, {
        getEffectiveReasoningEffort: () => liveReasoningEffort,
        getEffectiveThinkingBudgetTokens: () => liveThinkingBudgetTokens,
        onThinkingBudgetApplied: (_appliedBudget, field) => {
          thinkingBudgetAppliedField = field;
        },
      }),
      maxRetries: 0,
      ...(activeToolResultMeta.size > 0
        ? {
            transformContext: createRetrievalTransformContext({
              mutedLoreIds,
              toolResultMeta: activeToolResultMeta,
            }),
          }
        : {}),
      ...(retrievalRuntime && !toolsDowngradeUsed && toolBudgetGuards
        ? { beforeToolCall: toolBudgetGuards.beforeToolCall }
        : {}),
      finishTurn: (turn) => {
        if (
          retrievalRuntime &&
          !toolsDowngradeUsed &&
          turn.toolResults.length > 0
        ) {
          capturedExchanges.push({
            assistantMessage: turn.message,
            toolResults: [...turn.toolResults],
          });
          if (toolBudgetGuards?.onTurnComplete(true)) {
            return { action: "end" };
          }
        }
        if (shouldRetryEmptyProse(turn)) {
          emptyProseRetryUsed = true;
          emptyProseRetryInitialStopReason =
            turn.message.stopReason === "stop" ? "stop" : "length";
          pendingEmptyProseRetry = true;
          return { action: "continue" };
        }
        return undefined;
      },
      prepareNextTurn: (turn) => {
        if (!pendingEmptyProseRetry) {
          if (
            retrievalRuntime &&
            !toolsDowngradeUsed &&
            toolBudgetGuards?.shouldStripTools() &&
            (turn.context.tools?.length ?? 0) > 0
          ) {
            return {
              context: {
                ...turn.context,
                tools: [],
              },
            };
          }
          return undefined;
        }
        pendingEmptyProseRetry = false;
        liveReasoningEffort = "off";
        liveThinkingBudgetTokens = undefined;
        reasoningTokens = null;
        splitter = new ThinkStreamSplitter();
        const lastMsg = turn.context.messages.at(-1);
        const trimmedMessages =
          lastMsg === turn.message || lastMsg?.role === "assistant"
            ? turn.context.messages.slice(0, -1)
            : [...turn.context.messages];
        return {
          context: {
            ...turn.context,
            messages: trimmedMessages,
          },
          thinkingLevel: "off",
        };
      },
      convertToLlm: createRetrievalConvertToLlm({
        shouldFlattenTools: () => flattenTools,
      }),
    });

    const safeEmit = (frame: SseFrame) => {
      if (settled) {
        return;
      }
      emit(frame);
    };

    const emitSplitChunks = (chunks: readonly ThinkSplitChunk[]) => {
      for (const chunk of chunks) {
        if (chunk.delta.length === 0) {
          continue;
        }
        if (chunk.kind === "thinking") {
          thinkingText += chunk.delta;
          safeEmit({ type: "thinking_delta", delta: chunk.delta });
        } else {
          visibleText += chunk.delta;
          safeEmit({ type: "delta", delta: chunk.delta });
        }
      }
    };

    const handleEvent = (event: AgentEvent) => {
      if (settled) {
        return;
      }
      if (event.type === "tool_execution_start") {
        anyToolCallEmitted = true;
        activeToolCount += 1;
        clearIdleTimer();
        safeEmit({
          type: "tool_call",
          callId: event.toolCallId,
          toolName: event.toolName,
          argsJson: safeSerializeArgs(event.args),
        });
        return;
      }

      if (event.type === "tool_execution_end") {
        activeToolCount = Math.max(0, activeToolCount - 1);
        armIdleTimer();
        safeEmit({
          type: "tool_result",
          callId: event.toolCallId,
          toolName: event.toolName,
          summary: summarizeToolResult(event.result),
        });
        return;
      }

      armIdleTimer();

      if (event.type === "message_update") {
        const sub = event.assistantMessageEvent;
        if (sub.type === "thinking_delta" && sub.delta.length > 0) {
          thinkingText += sub.delta;
          safeEmit({ type: "thinking_delta", delta: sub.delta });
        } else if (sub.type === "text_delta" && sub.delta.length > 0) {
          emitSplitChunks(splitter.push(sub.delta));
        } else if (sub.type === "text_end") {
          emitSplitChunks(splitter.flush());
        }
        return;
      }

      if (event.type === "message_end" && event.message.role === "assistant") {
        emitSplitChunks(splitter.flush());
        const assistantMsg = event.message;
        const { usage } = assistantMsg;
        const stepPromptTokens =
          usage.input + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
        const stepReasoningTokens = readReasoningTokens(usage);
        if (
          stepPromptTokens > 0 ||
          usage.output > 0 ||
          usage.totalTokens > 0 ||
          stepReasoningTokens !== null
        ) {
          llmStepCount += 1;
          if (firstStepPromptTokens === null && stepPromptTokens > 0) {
            firstStepPromptTokens = stepPromptTokens;
          }
          promptTokens = (promptTokens ?? 0) + stepPromptTokens;
          if (
            typeof usage.cacheRead === "number" &&
            Number.isFinite(usage.cacheRead)
          ) {
            cacheReadTokens = (cacheReadTokens ?? 0) + usage.cacheRead;
          }
          if (
            typeof usage.cacheWrite === "number" &&
            Number.isFinite(usage.cacheWrite)
          ) {
            cacheWriteTokens = (cacheWriteTokens ?? 0) + usage.cacheWrite;
          }
          if (stepReasoningTokens !== null) {
            reasoningTokens = (reasoningTokens ?? 0) + stepReasoningTokens;
          }
          const stepOutputTokens = normalizeStepOutputTokens({
            stepPromptTokens,
            rawOutputTokens: usage.output,
            reasoningTokens: stepReasoningTokens,
            totalTokens: usage.totalTokens,
          });
          if (
            model.api.startsWith("google-") &&
            stepReasoningTokens !== null &&
            stepOutputTokens === usage.output &&
            usage.output > stepReasoningTokens * 2 &&
            visibleText.trim().length > 0
          ) {
            const estVis = estimateTokens(visibleText.trim(), 1.0);
            if (
              usage.output - stepReasoningTokens > Math.max(120, Math.round(estVis * 1.8)) &&
              usage.output - stepReasoningTokens * 2 >= Math.round(estVis * 0.5)
            ) {
              const record = JSON.stringify({
                component: "turn-runner",
                operation: "usage_reasoning_accounting",
                sessionId,
                modelId: modelId.trim() || provider.defaultModel.trim(),
                stepPromptTokens,
                rawOutputTokens: usage.output,
                reasoningTokens: stepReasoningTokens,
                totalTokens: usage.totalTokens,
                estVisibleTokens: estVis,
              });
              process.stderr.write(`[parallax-server] info: ${record}\n`);
            }
          }
          completionTokens = (completionTokens ?? 0) + stepOutputTokens;
        }
        finishReason = assistantMsg.stopReason;
        if (assistantMsg.stopReason === "error") {
          errorMessage =
            assistantMsg.errorMessage || "Upstream model stream failed.";
        }
      }
    };

    const hardDeadlineTimer = setTimeout(() => {
      if (!signal.aborted && timeoutKind === null) {
        timeoutKind = "deadline";
      }
      watchdogController.abort(
        new Error(
          `Turn execution exceeded maximum duration of ${String(maxTurnDurationMs)}ms.`,
        ),
      );
    }, maxTurnDurationMs);
    hardDeadlineTimer.unref();

    let abortForceDetachTimer: ReturnType<typeof setTimeout> | undefined;
    let forceDetached = false;
    let onWatchdogAbort: (() => void) | undefined;

    const detachPromise = new Promise<"detached">((resolve) => {
      const scheduleForceDetach = () => {
        if (abortForceDetachTimer !== undefined) {
          return;
        }
        abortForceDetachTimer = setTimeout(() => {
          forceDetached = true;
          settled = true;
          resolve("detached");
        }, abortForceDetachMs);
        abortForceDetachTimer.unref();
      };
      onWatchdogAbort = scheduleForceDetach;
      if (watchdogController.signal.aborted) {
        scheduleForceDetach();
      } else {
        watchdogController.signal.addEventListener("abort", scheduleForceDetach, {
          once: true,
        });
      }
    });

    const resetAttemptState = () => {
      awaitingHeaders = false;
      activeToolCount = 0;
      lastHttpStatus = null;
      errorMessage = null;
      finishReason = "stop";
      splitter = new ThinkStreamSplitter();
      capturedExchanges = [];
      toolBudgetGuards?.reset();
      retrievalRuntime?.resetRecorded();
      llmStepCount = 0;
      firstStepPromptTokens = null;
      promptTokens = null;
      cacheReadTokens = null;
      cacheWriteTokens = null;
      reasoningTokens = null;
      completionTokens = null;
      clearIdleTimer();
    };

    try {
      for (let attempt = 0; attempt < 3; attempt += 1) {
        const activeTools =
          retrievalRuntime && !toolsDowngradeUsed
            ? retrievalRuntime.tools
            : disableTools
              ? undefined
              : this.deps.tools;
        flattenTools =
          toolsDowngradeUsed || !(activeTools && activeTools.length > 0);
        const built = buildAgentInput(activeCompiled, model, activeTools);
        let context = built.context;
        const prompts = built.prompts;
        activeToolResultMeta = new Map();
        if (ancestry && hasHistoricalToolExchanges) {
          const endsWithUser =
            activeCompiled.history.length > 0 &&
            activeCompiled.history.at(-1)?.role === "user";
          const priorHistory = (
            endsWithUser
              ? activeCompiled.history.slice(0, -1)
              : activeCompiled.history
          ).map((entry, idx) => ({
            role: entry.role,
            content: entry.content,
            sourceNodeIds:
              entry.sourceNodeIds ?? activeCompiled.historySourceNodeIds?.[idx],
          }));
          const expanded = expandHistoryWithNativeToolExchanges({
            history: priorHistory,
            ancestry,
            currentModel: model,
          });
          activeToolResultMeta = expanded.toolResultMeta;
          const leadingSystem =
            context.messages[0]?.role === "system" ? [context.messages[0]] : [];
          context = {
            ...context,
            messages: [...leadingSystem, ...expanded.messages],
          };
        }
        if (attempt === 0) {
          const wirePrefixText = extractWireStaticPrefix(context.messages);
          if (mode !== "impersonate" && this.deps.prefixDiagnostics) {
            const diag = this.deps.prefixDiagnostics.record(sessionId, {
              prefixText: wirePrefixText,
              mode,
              providerId: provider.id,
              modelId: modelId.trim() || provider.defaultModel.trim(),
              redactSecret: provider.apiKey,
            });
            wirePrefixHash = diag.latest.hash;
            if (diag.matched === false) {
              const record = JSON.stringify({
                component: "turn-runner",
                operation: "wire_prefix_diverged",
                sessionId,
                mode,
                providerId: provider.id,
                modelId: modelId.trim() || provider.defaultModel.trim(),
                previousHash: diag.previous?.hash ?? null,
                latestHash: diag.latest.hash,
                firstDiffOffset: diag.firstDiffOffset,
                charLength: diag.latest.charLength,
                comparisonTruncated: diag.comparisonTruncated,
              });
              process.stderr.write(`[parallax-server] info: ${record}\n`);
            }
          } else {
            wirePrefixHash = computeWirePrefixHash(wirePrefixText);
          }
        }
        const config = createAttemptConfig();
        armIdleTimer();
        const loopPromise = runAgentLoop(
          prompts,
          context,
          config,
          handleEvent,
          watchdogController.signal,
          retrievalRuntime && !toolsDowngradeUsed
            ? wrapStreamFnForToolBudget(streamFn, toolBudgetGuards)
            : streamFn,
        );
        // Prevent unhandled rejection if a hung provider rejects after force-detach
        loopPromise.catch(() => undefined);

        await Promise.race([loopPromise, detachPromise]);
        if (!forceDetached) {
          emitSplitChunks(splitter.flush());
        }

        const canFailOpenRetry =
          !forceDetached &&
          !signal.aborted &&
          !watchdogController.signal.aborted &&
          timeoutKind === null &&
          !emptyProseRetryUsed &&
          !anyToolCallEmitted &&
          visibleText.length === 0 &&
          thinkingText.length === 0 &&
          finishReason === "error";

        const shouldFailOpenTools =
          canFailOpenRetry &&
          retrievalRuntime !== null &&
          !toolsDowngradeUsed &&
          isToolsUnsupportedError(lastHttpStatus, errorMessage);

        if (shouldFailOpenTools && retrievalRuntime !== null) {
          toolsDowngradeUsed = true;
          const rawMsg = (errorMessage ?? "").slice(0, 240);
          const safeMsg =
            provider.apiKey.length > 0
              ? rawMsg.split(provider.apiKey).join("[REDACTED]")
              : rawMsg;
          const record = JSON.stringify({
            component: "turn-runner",
            operation: "tools_unsupported_downgrade",
            sessionId,
            mode,
            providerId: provider.id,
            modelId: modelId.trim() || provider.defaultModel.trim(),
            httpStatus: lastHttpStatus,
            message: safeMsg,
          });
          process.stderr.write(`[parallax-server] warn: ${record}\n`);
          activeCompiled = await retrievalRuntime.compileFallbackPrompt(
            watchdogController.signal,
          );
          resetAttemptState();
          continue;
        }

        const appliedField = thinkingBudgetAppliedField;
        const requestedBudget = liveThinkingBudgetTokens;
        const shouldFailOpenBudget =
          canFailOpenRetry &&
          !budgetDowngradeUsed &&
          appliedField !== null &&
          requestedBudget !== undefined &&
          isThinkingBudgetRejectionError(lastHttpStatus, errorMessage);

        if (
          !shouldFailOpenBudget ||
          appliedField === null ||
          requestedBudget === undefined
        ) {
          break;
        }

        budgetDowngradeUsed = true;
        logThinkingBudgetDowngrade({
          sessionId,
          mode,
          provider,
          modelId,
          httpStatus: lastHttpStatus,
          requestedBudgetTokens: requestedBudget,
          appliedField,
          fallbackEffort: liveReasoningEffort ?? "auto",
          message: errorMessage,
        });

        liveThinkingBudgetTokens = undefined;
        thinkingBudgetAppliedField = null;
        resetAttemptState();
      }
    } catch (err) {
      if (timeoutKind === null || signal.aborted) {
        throw err;
      }
    } finally {
      settled = true;
      clearIdleTimer();
      clearTimeout(hardDeadlineTimer);
      if (abortForceDetachTimer !== undefined) {
        clearTimeout(abortForceDetachTimer);
        abortForceDetachTimer = undefined;
      }
      if (onWatchdogAbort) {
        watchdogController.signal.removeEventListener("abort", onWatchdogAbort);
      }
      signal.removeEventListener("abort", onExternalAbort);
    }

    if (timeoutKind !== null && !signal.aborted) {
      if (emptyProseRetryUsed && visibleText.length === 0) {
        logEmptyProseRetryFallback(provider, modelId, "timeout");
        return {
          visibleText,
          thinkingText,
          promptTokens,
          cacheReadTokens,
          cacheWriteTokens,
          reasoningTokens,
          wirePrefixHash,
          firstStepPromptTokens,
          llmStepCount,
          completionTokens,
          finishReason: emptyProseRetryInitialStopReason,
          aborted: false,
          errorMessage: null,
          httpStatus: lastHttpStatus,
          timeoutKind,
        };
      }
      const timeoutMessage =
        timeoutKind === "connect"
          ? `Upstream model provider timed out after ${String(connectTimeoutMs)}ms before returning response headers.`
          : timeoutKind === "deadline"
            ? `Turn execution exceeded maximum duration of ${String(maxTurnDurationMs)}ms.`
            : `Upstream model stream timed out after ${String(streamIdleTimeoutMs)}ms of inactivity.`;
      return {
        visibleText,
        thinkingText,
        promptTokens,
        cacheReadTokens,
        cacheWriteTokens,
        reasoningTokens,
        wirePrefixHash,
        firstStepPromptTokens,
        llmStepCount,
        completionTokens,
        finishReason: "error",
        aborted: false,
        errorMessage: timeoutMessage,
        httpStatus: lastHttpStatus,
        timeoutKind,
      };
    }

    const aborted = signal.aborted || finishReason === "aborted";
    if (!aborted && emptyProseRetryUsed && visibleText.length === 0 && errorMessage !== null) {
      logEmptyProseRetryFallback(provider, modelId, "upstream_error");
      return {
        visibleText,
        thinkingText,
        promptTokens,
        cacheReadTokens,
        cacheWriteTokens,
        reasoningTokens,
        wirePrefixHash,
        firstStepPromptTokens,
        llmStepCount,
        completionTokens,
        finishReason: emptyProseRetryInitialStopReason,
        aborted: false,
        errorMessage: null,
        httpStatus: lastHttpStatus,
        timeoutKind: null,
      };
    }
    const toolArtifacts =
      retrievalRuntime && !toolsDowngradeUsed && capturedExchanges.length > 0
        ? buildPersistedToolArtifacts({
            exchanges: capturedExchanges,
            recordedByCallId: retrievalRuntime.getRecordedByCallId(),
          })
        : null;
    return {
      visibleText,
      thinkingText,
      promptTokens,
      cacheReadTokens,
      cacheWriteTokens,
      reasoningTokens,
      wirePrefixHash,
      firstStepPromptTokens,
      llmStepCount,
      completionTokens,
      finishReason: aborted ? "aborted" : finishReason,
      aborted,
      errorMessage: aborted ? null : errorMessage,
      httpStatus: lastHttpStatus,
      timeoutKind: null,
      ...(toolArtifacts && toolArtifacts.toolExchanges.length > 0
        ? { toolExchanges: toolArtifacts.toolExchanges }
        : {}),
      ...(toolArtifacts && toolArtifacts.retrievedTrace.length > 0
        ? { retrievedTrace: toolArtifacts.retrievedTrace }
        : {}),
    };
  }

  private wrapWithClientAbort(
    active: ActiveSessionStream,
    release: () => void,
    work: (
      emit: (frame: SseFrame) => void,
      signal: AbortSignal,
    ) => Promise<void>,
  ): PreparedStreamHandle {
    return {
      turnId: active.turnId,
      release,
      execute: async (emit, clientSignal, requestId) => {
        const emitWithRequestId =
          requestId !== undefined
            ? (frame: SseFrame) =>
                emit(frame.type === "error" ? { ...frame, requestId } : frame)
            : emit;
        const onClientAbort = () => {
          active.controller.abort(clientSignal?.reason);
        };
        if (clientSignal) {
          if (clientSignal.aborted) {
            onClientAbort();
          } else {
            clientSignal.addEventListener("abort", onClientAbort, {
              once: true,
            });
          }
        }
        try {
          await work(emitWithRequestId, active.controller.signal);
        } finally {
          clientSignal?.removeEventListener("abort", onClientAbort);
          release();
        }
      },
    };
  }

  prepareTurn(sessionId: string, input: SendTurnInput): PreparedStreamHandle {
    const resources = this.resolveTurnResources(sessionId);
    const previousActiveLeafId = resources.detail.session.activeLeafId;
    const parentId =
      input.parentNodeId !== undefined
        ? input.parentNodeId
        : previousActiveLeafId;

    const parentIndex =
      parentId !== null
        ? resources.detail.ancestry.findIndex((node) => node.id === parentId)
        : -1;
    let parentNode =
      parentIndex >= 0 ? resources.detail.ancestry[parentIndex] : undefined;
    if (parentId !== null && parentIndex < 0 && this.deps.store.getMessageNode) {
      const lookup = this.deps.store.getMessageNode(sessionId, parentId);
      if (!lookup) {
        throw new AppError(
          404,
          "MESSAGE_NODE_NOT_FOUND",
          "Parent message node not found in this session.",
        );
      }
      parentNode = lookup;
    }
    const confirmedAssistantNodeId =
      parentNode?.role === "assistant" ? parentNode.id : null;
    const baseAncestry =
      parentId === null
        ? []
        : parentIndex >= 0
          ? resources.detail.ancestry.slice(0, parentIndex + 1)
          : resources.detail.ancestry;
    const shouldRollbackOnPreChunkFailure =
      input.rollbackOnPreChunkFailure !== false;

    const { active, release } = this.acquireSessionLock(sessionId);

    return this.wrapWithClientAbort(active, release, async (emit, signal) => {
      if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: null,
          completionTokens: null,
          finishReason: "aborted",
          serverNowMs: Date.now(),
        });
        return;
      }

      const userNode = this.deps.store.appendUserNode(
        sessionId,
        parentId,
        input.content,
      );

      let confirmedEmitted = false;
      const emitTurnConfirmedOnce = () => {
        if (
          confirmedEmitted ||
          confirmedAssistantNodeId === null ||
          !this.isCurrentGeneration(sessionId, active)
        ) {
          return;
        }
        confirmedEmitted = true;
        this.deps.onTurnConfirmed?.(sessionId, confirmedAssistantNodeId);
      };

      let userNodeRolledBack = false;
      const tryRollbackOrphanUserNode = (): boolean => {
        if (userNodeRolledBack) {
          return true;
        }
        if (
          !shouldRollbackOnPreChunkFailure ||
          !this.isCurrentGeneration(sessionId, active) ||
          !this.deps.store.deleteMessageNode
        ) {
          return false;
        }
        try {
          this.deps.store.deleteMessageNode(sessionId, userNode.id, {
            restoreActiveLeafId: previousActiveLeafId,
          });
          userNodeRolledBack = true;
          return true;
        } catch {
          return false;
        }
      };

      const refreshed = this.deps.store.getSessionDetail(sessionId);
      const ancestryForPrompt =
        refreshed.ancestry.at(-1)?.id === userNode.id
          ? refreshed.ancestry
          : [...baseAncestry, userNode];

      emit({
        type: "meta",
        turnId: active.turnId,
        userNodeId: userNode.id,
        assistantNodeId: `pending_${active.turnId}`,
        serverNowMs: Date.now(),
      });

      const logOutcome = createMainTurnOutcomeLogger({
        sessionId,
        turnId: active.turnId,
        mode: "turn",
        provider: resources.resolvedProvider.provider,
        modelId: resources.resolvedProvider.modelId,
        startedAtMs: Date.now(),
      });
      const isSingularity =
        refreshed.session.samplingParams.executionMode === "singularity";

      let compiled: CompiledTurnPrompt;
      try {
        compiled = await this.compilePrompt({
          session: refreshed.session,
          character: resources.character,
          persona: resources.persona,
          ancestry: ancestryForPrompt,
          directorsNote: input.directorsNote,
          mode: "turn",
          targetModelId: resources.resolvedProvider.modelId,
          modelContextWindow: resolveKnownModelContextWindow(
            resources.resolvedProvider.provider,
            resources.resolvedProvider.modelId,
          ),
          emit,
          signal,
        });
      } catch (err) {
        if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
          const rolledBack = tryRollbackOrphanUserNode();
          logOutcome({
            outcome: this.isCurrentGeneration(sessionId, active) ? "compile_aborted" : "superseded",
            abortedByClient: signal.aborted,
            userNodeRolledBack: rolledBack,
          });
          emit({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            finishReason: "aborted",
            ...(rolledBack ? { userNodeRolledBack: true } : {}),
            serverNowMs: Date.now(),
          });
          return;
        }
        const rolledBack = tryRollbackOrphanUserNode();
        const code =
          err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR";
        const message =
          err instanceof Error ? err.message : "Prompt compilation failed.";
        logOutcome({
          outcome: "compile_error",
          errorCode: code,
          httpStatus: err instanceof AppError ? err.status : null,
          userNodeRolledBack: rolledBack,
          message,
        });
        emit({
          type: "error",
          code,
          message,
          requestId: active.turnId,
          ...(rolledBack ? { userNodeRolledBack: true } : {}),
        });
        return;
      }
      if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
        const rolledBack = tryRollbackOrphanUserNode();
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active) ? "compile_aborted" : "superseded",
          abortedByClient: signal.aborted,
          userNodeRolledBack: rolledBack,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: null,
          completionTokens: null,
          finishReason: "aborted",
          ...(rolledBack ? { userNodeRolledBack: true } : {}),
          serverNowMs: Date.now(),
        });
        return;
      }

      let streamedAnyChunk = false;
      let streamedVisibleChunk = false;
      const emitWithConfirm = (frame: SseFrame) => {
        if (
          (frame.type === "delta" || frame.type === "thinking_delta") &&
          frame.delta.length > 0
        ) {
          streamedAnyChunk = true;
          if (frame.type === "delta") {
            streamedVisibleChunk = true;
          }
          emitTurnConfirmedOnce();
        }
        emit(frame);
      };

      let summary: LoopExecutionSummary;
      try {
        const retrievalRuntime =
          this.deps.resolveRetrievalRuntime?.({
            session: refreshed.session,
            character: resources.character,
            persona: resources.persona,
            ancestry: ancestryForPrompt,
            compiled,
            mode: "turn",
            targetModelId: resources.resolvedProvider.modelId,
            modelContextWindow: resolveKnownModelContextWindow(
              resources.resolvedProvider.provider,
              resources.resolvedProvider.modelId,
            ),
            directorsNote: input.directorsNote,
          }) ?? null;

        summary = await this.runPiAgentStream({
          sessionId,
          mode: "turn",
          compiled,
          ancestry: ancestryForPrompt,
          retrievalRuntime,
          resolvedProvider: resources.resolvedProvider,
          samplingParams: refreshed.session.samplingParams,
          disableTools: isSingularity,
          emit: emitWithConfirm,
          signal,
        });
      } catch (err) {
        if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
          const rolledBack = !streamedVisibleChunk
            ? tryRollbackOrphanUserNode()
            : false;
          logOutcome({
            outcome: this.isCurrentGeneration(sessionId, active)
              ? "aborted"
              : "superseded",
            abortedByClient: signal.aborted,
            userNodeRolledBack: rolledBack,
          });
          emit({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            finishReason: "aborted",
            ...(rolledBack ? { userNodeRolledBack: true } : {}),
            serverNowMs: Date.now(),
          });
          return;
        }
        const rolledBack = !streamedAnyChunk ? tryRollbackOrphanUserNode() : false;
        const code =
          err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR";
        const message =
          err instanceof Error ? err.message : "Stream execution failed.";
        logOutcome({
          outcome: "upstream_error",
          errorCode: code,
          httpStatus: err instanceof AppError ? err.status : null,
          abortedByClient: signal.aborted,
          userNodeRolledBack: rolledBack,
          message,
        });
        emit({
          type: "error",
          code,
          message,
          requestId: active.turnId,
          ...(rolledBack ? { userNodeRolledBack: true } : {}),
        });
        return;
      }

      // Generation fence: superseded streams must perform zero DB writes.
      if (!this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: "superseded",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens,
          finishReason: "aborted",
          serverNowMs: Date.now(),
        });
        return;
      }

      const estimatedPromptTokens =
        summary.llmStepCount === 1
          ? (compiled.rawEstimatedPromptTokens ?? null)
          : null;
      const persistedPromptTokens =
        summary.llmStepCount === 1
          ? (summary.firstStepPromptTokens ?? summary.promptTokens)
          : summary.promptTokens;

      const noChunksArrived =
        summary.visibleText.length === 0 && summary.thinkingText.length === 0;

      const rawTrace =
        summary.retrievedTrace && summary.retrievedTrace.length > 0
          ? summary.retrievedTrace
          : compiled.retrievedTrace;
      const persistedTrace =
        rawTrace && rawTrace.length > 0 ? rawTrace.slice(0, 10) : undefined;
      const persistedToolExchanges =
        summary.toolExchanges && summary.toolExchanges.length > 0
          ? [...summary.toolExchanges].slice(0, 4)
          : undefined;

      const singularityMetadata: Partial<MessageNodeMetadata> = {
        ...(isSingularity ? { executionMode: "singularity" as const } : {}),
        ...(persistedTrace ? { retrievedTrace: persistedTrace } : {}),
        ...(persistedToolExchanges
          ? { toolExchanges: persistedToolExchanges }
          : {}),
        ...(compiled.archivistDiag
          ? { archivistDiag: compiled.archivistDiag }
          : {}),
      };

      if (summary.errorMessage && !summary.aborted) {
        let rolledBack = false;
        let partialPersisted = false;
        if (summary.visibleText.trim().length > 0) {
          emitTurnConfirmedOnce();
          const errorMetadata: MessageNodeMetadata = {
            ...(summary.thinkingText.length > 0
              ? { thinking: summary.thinkingText }
              : {}),
            modelId: resources.resolvedProvider.modelId,
            providerId: resources.resolvedProvider.provider.id,
            promptTokens: persistedPromptTokens,
            ...buildCacheUsageMetadata(summary),
            estimatedPromptTokens,
            completionTokens: summary.completionTokens,
            finishReason: "error",
            ...singularityMetadata,
          };
          this.deps.store.appendAssistantNode(
            sessionId,
            userNode.id,
            summary.visibleText,
            errorMetadata,
          );
          partialPersisted = true;
        } else if (noChunksArrived) {
          rolledBack = tryRollbackOrphanUserNode();
        }
        logOutcome({
          outcome: summary.timeoutKind !== null ? "timeout" : "upstream_error",
          errorCode: "UPSTREAM_STREAM_ERROR",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          partialPersisted,
          userNodeRolledBack: rolledBack,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
          message: summary.errorMessage,
        });
        emit({
          type: "error",
          code: "UPSTREAM_STREAM_ERROR",
          message: summary.errorMessage,
          requestId: active.turnId,
          ...(rolledBack ? { userNodeRolledBack: true } : {}),
        });
        return;
      }

      const emptyReason = classifyEmptyCompletionReason(summary);
      const metadata: MessageNodeMetadata = {
        ...(summary.thinkingText.length > 0
          ? { thinking: summary.thinkingText }
          : {}),
        modelId: resources.resolvedProvider.modelId,
        providerId: resources.resolvedProvider.provider.id,
        promptTokens: persistedPromptTokens,
        ...buildCacheUsageMetadata(summary),
        estimatedPromptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        ...(emptyReason ? { emptyReason } : {}),
        ...singularityMetadata,
      };

      if (summary.aborted) {
        let persistedId = "";
        let rolledBack = false;
        if (summary.visibleText.trim().length > 0) {
          emitTurnConfirmedOnce();
          const partialNode = this.deps.store.appendAssistantNode(
            sessionId,
            userNode.id,
            summary.visibleText,
            metadata,
          );
          persistedId = partialNode.id;
        } else {
          // Option A: roll back orphan user node on abort whenever zero visible prose arrived
          // (including mid-thinking cancellations where `thinking_delta` already streamed).
          rolledBack = tryRollbackOrphanUserNode();
        }
        logOutcome({
          outcome: "aborted",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          partialPersisted: persistedId.length > 0,
          userNodeRolledBack: rolledBack,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
        emit({
          type: "done",
          assistantNodeId: persistedId,
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens,
          finishReason: summary.finishReason,
          ...(rolledBack ? { userNodeRolledBack: true } : {}),
          serverNowMs: Date.now(),
        });
        return;
      }

      emitTurnConfirmedOnce();
      const assistantNode = this.deps.store.appendAssistantNode(
        sessionId,
        userNode.id,
        summary.visibleText,
        metadata,
      );
      release();

      emit({
        type: "done",
        assistantNodeId: assistantNode.id,
        promptTokens: summary.promptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        ...(emptyReason ? { emptyReason } : {}),
        serverNowMs: Date.now(),
      });
    });
  }

  prepareSwipe(sessionId: string, input: SwipeTurnInput): PreparedStreamHandle {
    const resources = this.resolveTurnResources(sessionId);
    const targetId = input.targetNodeId ?? resources.detail.session.activeLeafId;
    const targetIndex = targetId
      ? resources.detail.ancestry.findIndex((node) => node.id === targetId)
      : -1;
    if (targetIndex < 0) {
      throw new AppError(
        404,
        "MESSAGE_NODE_NOT_FOUND",
        "Target message node was not found in the active branch.",
      );
    }
    const targetNode = resources.detail.ancestry[targetIndex]!;
    if (targetNode.role !== "assistant" && targetNode.role !== "user") {
      throw new AppError(
        400,
        "VALIDATION_FAILED",
        "Swipe target must be an assistant or user message node.",
      );
    }

    const isUserTarget = targetNode.role === "user";
    const generationParentId = isUserTarget ? targetNode.id : targetNode.parentId;
    const ancestryForPrompt = isUserTarget
      ? resources.detail.ancestry.slice(0, targetIndex + 1)
      : resources.detail.ancestry.slice(0, targetIndex);
    const metaUserNodeId = isUserTarget
      ? targetNode.id
      : (() => {
          const parentNode = ancestryForPrompt.at(-1);
          return parentNode?.role === "user" ? parentNode.id : null;
        })();

    // Auto-abort any prior active stream on this session and advance the generation fence.
    const { active, release } = this.acquireSessionLock(sessionId, {
      replaceExisting: true,
    });

    return this.wrapWithClientAbort(active, release, async (emit, signal) => {
      emit({
        type: "meta",
        turnId: active.turnId,
        userNodeId: metaUserNodeId,
        assistantNodeId: `pending_${active.turnId}`,
        serverNowMs: Date.now(),
      });

      const logOutcome = createMainTurnOutcomeLogger({
        sessionId,
        turnId: active.turnId,
        mode: "swipe",
        provider: resources.resolvedProvider.provider,
        modelId: resources.resolvedProvider.modelId,
        startedAtMs: Date.now(),
      });
      const isSingularity =
        resources.detail.session.samplingParams.executionMode === "singularity";

      let compiled: CompiledTurnPrompt;
      try {
        compiled = await this.compilePrompt({
          session: resources.detail.session,
          character: resources.character,
          persona: resources.persona,
          ancestry: ancestryForPrompt,
          directorsNote: input.directorsNote,
          mode: "swipe",
          targetModelId: resources.resolvedProvider.modelId,
          modelContextWindow: resolveKnownModelContextWindow(
            resources.resolvedProvider.provider,
            resources.resolvedProvider.modelId,
          ),
          emit,
          signal,
        });
      } catch (err) {
        if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
          logOutcome({
            outcome: this.isCurrentGeneration(sessionId, active) ? "compile_aborted" : "superseded",
            abortedByClient: signal.aborted,
          });
          emit({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            finishReason: "aborted",
            serverNowMs: Date.now(),
          });
          return;
        }
        logOutcome({
          outcome: "compile_error",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          message: err instanceof Error ? err.message : "Prompt compilation failed.",
        });
        throw err;
      }
      if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active) ? "compile_aborted" : "superseded",
          abortedByClient: signal.aborted,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: null,
          completionTokens: null,
          finishReason: "aborted",
          serverNowMs: Date.now(),
        });
        return;
      }

      const retrievalRuntime =
        this.deps.resolveRetrievalRuntime?.({
          session: resources.detail.session,
          character: resources.character,
          persona: resources.persona,
          ancestry: ancestryForPrompt,
          compiled,
          mode: "swipe",
          targetModelId: resources.resolvedProvider.modelId,
          modelContextWindow: resolveKnownModelContextWindow(
            resources.resolvedProvider.provider,
            resources.resolvedProvider.modelId,
          ),
          directorsNote: input.directorsNote,
        }) ?? null;

      let summary: LoopExecutionSummary;
      try {
        summary = await this.runPiAgentStream({
          sessionId,
          mode: "swipe",
          compiled,
          ancestry: ancestryForPrompt,
          retrievalRuntime,
          resolvedProvider: resources.resolvedProvider,
          samplingParams: resources.detail.session.samplingParams,
          disableTools: isSingularity,
          emit,
          signal,
        });
      } catch (err) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "upstream_error"
            : "superseded",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          abortedByClient: signal.aborted,
          message: err instanceof Error ? err.message : "Stream execution failed.",
        });
        throw err;
      }

      // Generation fence: superseded streams must perform zero DB writes.
      if (!this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: "superseded",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens,
          finishReason: "aborted",
          serverNowMs: Date.now(),
        });
        return;
      }

      const estimatedPromptTokens =
        summary.llmStepCount === 1
          ? (compiled.rawEstimatedPromptTokens ?? null)
          : null;
      const persistedPromptTokens =
        summary.llmStepCount === 1
          ? (summary.firstStepPromptTokens ?? summary.promptTokens)
          : summary.promptTokens;

      const rawTrace =
        summary.retrievedTrace && summary.retrievedTrace.length > 0
          ? summary.retrievedTrace
          : compiled.retrievedTrace;
      const persistedTrace =
        rawTrace && rawTrace.length > 0 ? rawTrace.slice(0, 10) : undefined;
      const persistedToolExchanges =
        summary.toolExchanges && summary.toolExchanges.length > 0
          ? [...summary.toolExchanges].slice(0, 4)
          : undefined;

      const singularityMetadata: Partial<MessageNodeMetadata> = {
        ...(isSingularity ? { executionMode: "singularity" as const } : {}),
        ...(persistedTrace ? { retrievedTrace: persistedTrace } : {}),
        ...(persistedToolExchanges
          ? { toolExchanges: persistedToolExchanges }
          : {}),
        ...(compiled.archivistDiag
          ? { archivistDiag: compiled.archivistDiag }
          : {}),
      };

      if (summary.errorMessage && !summary.aborted) {
        let partialPersisted = false;
        if (summary.visibleText.trim().length > 0) {
          const errorMetadata: MessageNodeMetadata = {
            ...(summary.thinkingText.length > 0
              ? { thinking: summary.thinkingText }
              : {}),
            modelId: resources.resolvedProvider.modelId,
            providerId: resources.resolvedProvider.provider.id,
            promptTokens: persistedPromptTokens,
            ...buildCacheUsageMetadata(summary),
            estimatedPromptTokens,
            completionTokens: summary.completionTokens,
            finishReason: "error",
            ...singularityMetadata,
          };
          this.deps.store.appendAssistantNode(
            sessionId,
            generationParentId,
            summary.visibleText,
            errorMetadata,
          );
          partialPersisted = true;
        }
        logOutcome({
          outcome: summary.timeoutKind !== null ? "timeout" : "upstream_error",
          errorCode: "UPSTREAM_STREAM_ERROR",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          partialPersisted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
          message: summary.errorMessage,
        });
        emit({
          type: "error",
          code: "UPSTREAM_STREAM_ERROR",
          message: summary.errorMessage,
          requestId: active.turnId,
        });
        return;
      }

      const emptyReason = classifyEmptyCompletionReason(summary);
      const metadata: MessageNodeMetadata = {
        ...(summary.thinkingText.length > 0
          ? { thinking: summary.thinkingText }
          : {}),
        modelId: resources.resolvedProvider.modelId,
        providerId: resources.resolvedProvider.provider.id,
        promptTokens: persistedPromptTokens,
        ...buildCacheUsageMetadata(summary),
        estimatedPromptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        ...(emptyReason ? { emptyReason } : {}),
        ...singularityMetadata,
      };

      if (summary.aborted) {
        let persistedId = "";
        if (summary.visibleText.trim().length > 0) {
          const siblingNode = this.deps.store.appendAssistantNode(
            sessionId,
            generationParentId,
            summary.visibleText,
            metadata,
          );
          persistedId = siblingNode.id;
        }
        logOutcome({
          outcome: "aborted",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          partialPersisted: persistedId.length > 0,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
        emit({
          type: "done",
          assistantNodeId: persistedId,
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens,
          finishReason: summary.finishReason,
          serverNowMs: Date.now(),
        });
        return;
      }

      const siblingNode = this.deps.store.appendAssistantNode(
        sessionId,
        generationParentId,
        summary.visibleText,
        metadata,
      );
      release();

      emit({
        type: "done",
        assistantNodeId: siblingNode.id,
        promptTokens: summary.promptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        ...(emptyReason ? { emptyReason } : {}),
        serverNowMs: Date.now(),
      });
    });
  }

  prepareContinue(
    sessionId: string,
    input: ContinueTurnInput,
  ): PreparedStreamHandle {
    const resources = this.resolveTurnResources(sessionId);
    const targetId = input.targetNodeId ?? resources.detail.session.activeLeafId;
    const targetIndex = targetId
      ? resources.detail.ancestry.findIndex((node) => node.id === targetId)
      : -1;
    if (targetIndex < 0) {
      throw new AppError(
        404,
        "MESSAGE_NODE_NOT_FOUND",
        "Target assistant message node was not found in the active branch.",
      );
    }
    const targetNode = resources.detail.ancestry[targetIndex]!;
    if (targetNode.role !== "assistant") {
      throw new AppError(
        400,
        "VALIDATION_FAILED",
        "Continue target must be an assistant message node.",
      );
    }

    const ancestryForPrompt = resources.detail.ancestry.slice(0, targetIndex + 1);
    const { active, release } = this.acquireSessionLock(sessionId);

    return this.wrapWithClientAbort(active, release, async (emit, signal) => {
      emit({
        type: "meta",
        turnId: active.turnId,
        userNodeId: null,
        assistantNodeId: targetNode.id,
        serverNowMs: Date.now(),
      });

      const logOutcome = createMainTurnOutcomeLogger({
        sessionId,
        turnId: active.turnId,
        mode: "continue",
        provider: resources.resolvedProvider.provider,
        modelId: resources.resolvedProvider.modelId,
        startedAtMs: Date.now(),
      });
      let compiled: CompiledTurnPrompt;
      try {
        compiled = await this.compilePrompt({
          session: resources.detail.session,
          character: resources.character,
          persona: resources.persona,
          ancestry: ancestryForPrompt,
          directorsNote: input.directorsNote,
          mode: "continue",
          targetModelId: resources.resolvedProvider.modelId,
          modelContextWindow: resolveKnownModelContextWindow(
            resources.resolvedProvider.provider,
            resources.resolvedProvider.modelId,
          ),
          signal,
        });
      } catch (err) {
        if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
          logOutcome({
            outcome: this.isCurrentGeneration(sessionId, active)
              ? "compile_aborted"
              : "superseded",
            abortedByClient: signal.aborted,
          });
          emit({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            serverNowMs: Date.now(),
          });
          return;
        }
        logOutcome({
          outcome: "compile_error",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          message: err instanceof Error ? err.message : "Prompt compilation failed.",
        });
        throw err;
      }
      if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "compile_aborted"
            : "superseded",
          abortedByClient: signal.aborted,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: null,
          completionTokens: null,
          serverNowMs: Date.now(),
        });
        return;
      }

      let summary: LoopExecutionSummary;
      try {
        summary = await this.runPiAgentStream({
          sessionId,
          mode: "continue",
          compiled,
          resolvedProvider: resources.resolvedProvider,
          samplingParams: resources.detail.session.samplingParams,
          emit,
          signal,
        });
      } catch (err) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "upstream_error"
            : "superseded",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          abortedByClient: signal.aborted,
          message: err instanceof Error ? err.message : "Stream execution failed.",
        });
        throw err;
      }

      // Generation fence: superseded streams must perform zero DB writes.
      if (!this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: "superseded",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens,
          finishReason: "aborted",
          serverNowMs: Date.now(),
        });
        return;
      }

      const estimatedPromptTokens =
        summary.llmStepCount === 1
          ? (compiled.rawEstimatedPromptTokens ?? null)
          : null;
      const persistedPromptTokens =
        summary.llmStepCount === 1
          ? (summary.firstStepPromptTokens ?? summary.promptTokens)
          : summary.promptTokens;

      if (summary.errorMessage && !summary.aborted) {
        let partialPersisted = false;
        if (summary.visibleText.trim().length > 0) {
          const mergedThinking = [
            targetNode.metadata.thinking,
            summary.thinkingText,
          ]
            .filter((part): part is string => Boolean(part && part.length > 0))
            .join("\n\n");
          const errorMetadataPatch: Partial<MessageNodeMetadata> = {
            ...(mergedThinking.length > 0 ? { thinking: mergedThinking } : {}),
            modelId: resources.resolvedProvider.modelId,
            providerId: resources.resolvedProvider.provider.id,
            promptTokens: persistedPromptTokens,
            ...buildCacheUsageMetadata(summary),
            estimatedPromptTokens,
            completionTokens: summary.completionTokens,
            finishReason: "error",
          };
          this.deps.store.appendToAssistantNode(
            sessionId,
            targetNode.id,
            summary.visibleText,
            errorMetadataPatch,
          );
          partialPersisted = true;
        }
        logOutcome({
          outcome: summary.timeoutKind !== null ? "timeout" : "upstream_error",
          errorCode: "UPSTREAM_STREAM_ERROR",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          partialPersisted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
          message: summary.errorMessage,
        });
        emit({
          type: "error",
          code: "UPSTREAM_STREAM_ERROR",
          message: summary.errorMessage,
          requestId: active.turnId,
        });
        return;
      }

      if (summary.aborted) {
        logOutcome({
          outcome: "aborted",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          partialPersisted: summary.visibleText.trim().length > 0,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
      }

      const emptyReason = classifyEmptyCompletionReason(summary);
      if (summary.visibleText.trim().length > 0) {
        const mergedThinking = [
          targetNode.metadata.thinking,
          summary.thinkingText,
        ]
          .filter((part): part is string => Boolean(part && part.length > 0))
          .join("\n\n");

        const metadataPatch: Partial<MessageNodeMetadata> = {
          ...(mergedThinking.length > 0 ? { thinking: mergedThinking } : {}),
          modelId: resources.resolvedProvider.modelId,
          providerId: resources.resolvedProvider.provider.id,
          promptTokens: persistedPromptTokens,
          ...buildCacheUsageMetadata(summary),
          estimatedPromptTokens,
          completionTokens: summary.completionTokens,
          finishReason: summary.finishReason,
          emptyReason: undefined,
        };

        this.deps.store.appendToAssistantNode(
          sessionId,
          targetNode.id,
          summary.visibleText,
          metadataPatch,
        );
      }

      emit({
        type: "done",
        assistantNodeId: targetNode.id,
        promptTokens: summary.promptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        ...(emptyReason ? { emptyReason } : {}),
        serverNowMs: Date.now(),
      });
    });
  }

  prepareImpersonate(
    sessionId: string,
    input: ImpersonateInput,
  ): PreparedStreamHandle {
    const resources = this.resolveTurnResources(sessionId);
    const { active, release } = this.acquireSessionLock(sessionId);

    return this.wrapWithClientAbort(active, release, async (emit, signal) => {
      // Strictly read-only: NEVER mutates message_nodes or sessions.
      emit({
        type: "meta",
        turnId: active.turnId,
        userNodeId: null,
        assistantNodeId: "draft",
        serverNowMs: Date.now(),
      });

      const logOutcome = createMainTurnOutcomeLogger({
        sessionId,
        turnId: active.turnId,
        mode: "impersonate",
        provider: resources.resolvedProvider.provider,
        modelId: resources.resolvedProvider.modelId,
        startedAtMs: Date.now(),
      });
      let compiled: CompiledTurnPrompt;
      try {
        compiled = await this.compilePrompt({
          session: resources.detail.session,
          character: resources.character,
          persona: resources.persona,
          ancestry: resources.detail.ancestry,
          mode: "impersonate",
          draftHint: input.draftHint,
          targetModelId: resources.resolvedProvider.modelId,
          modelContextWindow: resolveKnownModelContextWindow(
            resources.resolvedProvider.provider,
            resources.resolvedProvider.modelId,
          ),
          signal,
        });
      } catch (err) {
        if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
          logOutcome({
            outcome: this.isCurrentGeneration(sessionId, active)
              ? "compile_aborted"
              : "superseded",
            abortedByClient: signal.aborted,
          });
          emit({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            serverNowMs: Date.now(),
          });
          return;
        }
        logOutcome({
          outcome: "compile_error",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          message: err instanceof Error ? err.message : "Prompt compilation failed.",
        });
        throw err;
      }
      if (signal.aborted || !this.isCurrentGeneration(sessionId, active)) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "compile_aborted"
            : "superseded",
          abortedByClient: signal.aborted,
        });
        emit({
          type: "done",
          assistantNodeId: "",
          promptTokens: null,
          completionTokens: null,
          serverNowMs: Date.now(),
        });
        return;
      }

      let summary: LoopExecutionSummary;
      try {
        summary = await this.runPiAgentStream({
          sessionId,
          mode: "impersonate",
          compiled,
          resolvedProvider: resources.resolvedProvider,
          samplingParams: resources.detail.session.samplingParams,
          emit,
          signal,
        });
      } catch (err) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "upstream_error"
            : "superseded",
          errorCode: err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR",
          httpStatus: err instanceof AppError ? err.status : null,
          abortedByClient: signal.aborted,
          message: err instanceof Error ? err.message : "Stream execution failed.",
        });
        throw err;
      }

      if (summary.errorMessage && !summary.aborted) {
        logOutcome({
          outcome: summary.timeoutKind !== null ? "timeout" : "upstream_error",
          errorCode: "UPSTREAM_STREAM_ERROR",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
          message: summary.errorMessage,
        });
        emit({
          type: "error",
          code: "UPSTREAM_STREAM_ERROR",
          message: summary.errorMessage,
          requestId: active.turnId,
        });
        return;
      }

      if (summary.aborted) {
        logOutcome({
          outcome: this.isCurrentGeneration(sessionId, active)
            ? "aborted"
            : "superseded",
          httpStatus: summary.httpStatus,
          timeoutKind: summary.timeoutKind,
          abortedByClient: signal.aborted,
          visibleChars: summary.visibleText.length,
          thinkingChars: summary.thinkingText.length,
        });
      }

      const emptyReason = classifyEmptyCompletionReason(summary);
      if (emptyReason !== undefined) {
        emit({
          type: "error",
          code:
            emptyReason === "reasoning_exhausted"
              ? "REASONING_EXHAUSTED"
              : "EMPTY_COMPLETION",
          message:
            emptyReason === "reasoning_exhausted"
              ? "思考过程已耗尽单次回复上限，未能生成代写草稿。请适当调大 Max Tokens 或降低推理强度后重试。"
              : "模型未返回任何可见草稿内容，请稍后重试或调整采样设置。",
          requestId: active.turnId,
        });
        return;
      }

      emit({
        type: "done",
        assistantNodeId: "draft",
        promptTokens: summary.promptTokens,
        completionTokens: summary.completionTokens,
        finishReason: summary.finishReason,
        serverNowMs: Date.now(),
      });
    });
  }

  async runTurn(
    sessionId: string,
    input: SendTurnInput,
    emit: (frame: SseFrame) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const prepared = this.prepareTurn(sessionId, input);
    await prepared.execute(emit, signal);
  }

  async runSwipe(
    sessionId: string,
    input: SwipeTurnInput,
    emit: (frame: SseFrame) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const prepared = this.prepareSwipe(sessionId, input);
    await prepared.execute(emit, signal);
  }

  async runContinue(
    sessionId: string,
    input: ContinueTurnInput,
    emit: (frame: SseFrame) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const prepared = this.prepareContinue(sessionId, input);
    await prepared.execute(emit, signal);
  }

  async runImpersonate(
    sessionId: string,
    input: ImpersonateInput,
    emit: (frame: SseFrame) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const prepared = this.prepareImpersonate(sessionId, input);
    await prepared.execute(emit, signal);
  }
}
