import {
  type Api,
  type AssistantMessage,
  type FetchFunction,
  type Model,
  type SimpleStreamOptions,
  type ThinkingBudgets,
  type ThinkingLevel,
  clampThinkingLevel,
  lazyApi,
  normalizeContext,
} from "@earendil-works/pi-ai";
import {
  type BuiltinProvider,
  getBuiltinModels,
} from "@earendil-works/pi-ai/providers/all";
import {
  DEFAULT_MAX_TOKENS,
  type ReasoningEffort,
  type SessionSamplingParams,
  mapThinkingBudgetToReasoningEffort,
} from "@parallax/shared";
import {
  type FetchImpl,
  type LookupFn,
  assertSafeOutboundUrl,
  dispatchOutboundHttpRequest,
} from "../../lib/outbound.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";

export { DEFAULT_MAX_TOKENS };

/**
 * Extracts a positive reported `Usage.reasoning` token count from a `pi-ai`
 * usage object. Returns `null` when absent, non-finite, or `<= 0` (some
 * adapters such as `openai-completions` flatten absent `reasoning_tokens` to `0`).
 */
export function readReasoningTokens(usage: unknown): number | null {
  if (!usage || typeof usage !== "object") {
    return null;
  }
  const value = (usage as { reasoning?: unknown }).reasoning;
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return null;
  }
  const rounded = Math.round(value);
  return rounded > 0 ? rounded : null;
}

/**
 * Corrects single-step `usage.output` when an upstream Google relay folds
 * `thoughtsTokenCount` into `candidatesTokenCount` and `pi-ai` subsequently
 * adds `thoughtsTokenCount` a second time. Applies strictly when the exact
 * arithmetic identity `stepPromptTokens + rawOutputTokens - reasoningTokens === totalTokens`
 * holds so standard Gemini, OpenAI, and Anthropic accounting is never altered.
 */
export function normalizeStepOutputTokens(args: {
  readonly stepPromptTokens: number;
  readonly rawOutputTokens: number;
  readonly reasoningTokens: number | null;
  readonly totalTokens: number;
}): number {
  const { stepPromptTokens, rawOutputTokens, reasoningTokens, totalTokens } =
    args;
  if (
    reasoningTokens !== null &&
    reasoningTokens > 0 &&
    Number.isFinite(stepPromptTokens) &&
    stepPromptTokens > 0 &&
    Number.isFinite(rawOutputTokens) &&
    rawOutputTokens > reasoningTokens &&
    Number.isFinite(totalTokens) &&
    totalTokens > 0 &&
    stepPromptTokens + rawOutputTokens - reasoningTokens === totalTokens
  ) {
    return rawOutputTokens - reasoningTokens;
  }
  return rawOutputTokens;
}

const MIN_PHYSICAL_CONTEXT_WINDOW = 128_000;
const PI_CONTEXT_SAFETY_RESERVE = 4_096;
const DEFAULT_SINGLE_TURN_MAX_TOKENS = 2_048;
const DEFAULT_SINGLE_TURN_TIMEOUT_MS = 30_000;

export const openaiCompletionsApi = lazyApi(
  () => import("@earendil-works/pi-ai/api/openai-completions"),
);
export const anthropicMessagesApi = lazyApi(
  () => import("@earendil-works/pi-ai/api/anthropic-messages"),
);
export const googleGenerativeAiApi = lazyApi(
  () => import("@earendil-works/pi-ai/api/google-generative-ai"),
);

const OPENAI_COMPAT_FALLBACK_PROVIDERS: readonly BuiltinProvider[] = [
  "openai",
  "deepseek",
  "openrouter",
  "xai",
  "groq",
  "mistral",
  "together",
  "fireworks",
  "cloudflare-workers-ai",
  "moonshotai",
  "moonshotai-cn",
  "minimax",
  "minimax-cn",
  "zai",
  "zai-coding-cn",
  "qwen-token-plan",
  "qwen-token-plan-cn",
];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function inferOpenAiCatalogProviders(baseUrl: string): BuiltinProvider[] {
  const lower = baseUrl.toLowerCase();
  const prioritized: BuiltinProvider[] = [];
  const push = (...ids: BuiltinProvider[]) => {
    for (const id of ids) {
      if (!prioritized.includes(id)) {
        prioritized.push(id);
      }
    }
  };

  if (lower.includes("deepseek")) {
    push("deepseek");
  }
  if (lower.includes("openrouter.ai")) {
    push("openrouter");
  }
  if (lower.includes("api.openai.com")) {
    push("openai");
  }
  if (lower.includes("x.ai")) {
    push("xai");
  }
  if (lower.includes("groq.com")) {
    push("groq");
  }
  if (lower.includes("mistral.ai")) {
    push("mistral");
  }
  if (lower.includes("together.xyz")) {
    push("together");
  }
  if (lower.includes("fireworks.ai")) {
    push("fireworks");
  }
  if (lower.includes("cloudflare.com")) {
    push("cloudflare-workers-ai");
  }
  if (lower.includes("moonshot.cn")) {
    push("moonshotai-cn", "moonshotai");
  } else if (lower.includes("moonshot.ai")) {
    push("moonshotai", "moonshotai-cn");
  }
  if (lower.includes("minimaxi.com") || lower.includes("minimax.chat")) {
    push("minimax-cn", "minimax");
  } else if (lower.includes("minimax")) {
    push("minimax", "minimax-cn");
  }
  if (lower.includes("bigmodel.cn")) {
    push("zai-coding-cn", "zai");
  } else if (lower.includes("z.ai")) {
    push("zai", "zai-coding-cn");
  }
  if (lower.includes("dashscope")) {
    push("qwen-token-plan-cn", "qwen-token-plan");
  }

  push(...OPENAI_COMPAT_FALLBACK_PROVIDERS);
  return prioritized;
}

function findMatchingCatalogModel(
  models: readonly Model<Api>[],
  lookupId: string,
  targetApi: Api,
): Model<Api> | null {
  const lowerLookup = lookupId.toLowerCase();
  const exactSameApi = models.find(
    (m) => m.api === targetApi && m.id === lookupId,
  );
  if (exactSameApi) {
    return exactSameApi;
  }
  const ciSameApi = models.find(
    (m) => m.api === targetApi && m.id.toLowerCase() === lowerLookup,
  );
  if (ciSameApi) {
    return ciSameApi;
  }
  const exactAnyApi = models.find((m) => m.id === lookupId);
  if (exactAnyApi) {
    return exactAnyApi;
  }
  return models.find((m) => m.id.toLowerCase() === lowerLookup) ?? null;
}

function lookupPiCatalogModel(
  provider: ProviderSecretRecord,
  normalizedModelId: string,
  targetApi: Api,
): Model<Api> | null {
  if (provider.kind === "faux") {
    return null;
  }

  if (provider.kind === "google") {
    const models = getBuiltinModels("google");
    const direct = findMatchingCatalogModel(models, normalizedModelId, targetApi);
    if (direct) {
      return direct;
    }
    const slashIdx = normalizedModelId.lastIndexOf("/");
    if (slashIdx >= 0 && slashIdx + 1 < normalizedModelId.length) {
      return findMatchingCatalogModel(
        models,
        normalizedModelId.slice(slashIdx + 1),
        targetApi,
      );
    }
    return null;
  }

  if (provider.kind === "anthropic") {
    const models = getBuiltinModels("anthropic");
    const direct = findMatchingCatalogModel(models, normalizedModelId, targetApi);
    if (direct) {
      return direct;
    }
    const slashIdx = normalizedModelId.lastIndexOf("/");
    if (slashIdx >= 0 && slashIdx + 1 < normalizedModelId.length) {
      return findMatchingCatalogModel(
        models,
        normalizedModelId.slice(slashIdx + 1),
        targetApi,
      );
    }
    return null;
  }

  const candidateProviders = inferOpenAiCatalogProviders(provider.baseUrl);
  let crossApiMatch: Model<Api> | null = null;
  for (const builtinProvider of candidateProviders) {
    const found = findMatchingCatalogModel(
      getBuiltinModels(builtinProvider),
      normalizedModelId,
      targetApi,
    );
    if (!found) {
      continue;
    }
    if (found.api === targetApi) {
      return found;
    }
    crossApiMatch ??= found;
  }
  return crossApiMatch;
}

function isExplicitActiveReasoning(
  effort: ReasoningEffort | undefined,
): effort is Exclude<ReasoningEffort, "auto" | "off"> {
  return effort !== undefined && effort !== "auto" && effort !== "off";
}

function normalizeThinkingBudgetTokens(
  raw: number | undefined,
): number | undefined {
  if (typeof raw !== "number" || !Number.isFinite(raw)) {
    return undefined;
  }
  return Math.max(0, Math.floor(raw));
}

function getGeminiMajorVersion(modelId: string): number | undefined {
  const match = modelId.toLowerCase().match(/gemini(?:-live)?-(\d+)/);
  if (!match?.[1]) {
    return undefined;
  }
  const parsed = Number.parseInt(match[1], 10);
  return Number.isFinite(parsed) ? parsed : undefined;
}

/**
 * Mirrors `@earendil-works/pi-ai`'s `usesGoogleThinkingLevel`:
 * Gemini 3+, Gemini 4+, `gemini-flash*-latest`, and Gemma 4
 * use discrete `thinkingLevel` enums and reject `thinkingBudget` (HTTP 400).
 */
export function isGoogleThinkingLevelModel(modelId: string): boolean {
  const id = modelId.trim().toLowerCase();
  if (id.length === 0) {
    return false;
  }
  return (
    /gemini-3(?:\.\d+)?-(?:pro|flash)/.test(id) ||
    (getGeminiMajorVersion(id) ?? 0) >= 4 ||
    id === "gemini-flash-latest" ||
    id === "gemini-flash-lite-latest" ||
    /gemma-?4/.test(id)
  );
}

/**
 * Builds a uniform `pi-ai` `ThinkingBudgets` table when a positive explicit numeric
 * `thinkingBudgetTokens` is configured (`0` / `undefined` returns `undefined`).
 */
export function buildPiThinkingBudgets(
  budgetTokens: number | undefined,
): ThinkingBudgets | undefined {
  const normalized = normalizeThinkingBudgetTokens(budgetTokens);
  if (normalized === undefined || normalized <= 0) {
    return undefined;
  }
  return {
    minimal: normalized,
    low: normalized,
    medium: normalized,
    high: normalized,
  };
}

const THINKING_BUDGET_REJECTION_RE =
  /thinking[_-]?budget|thinking_token_budget|budget_tokens|thinkingconfig|thinking_level|reasoning\.max_tokens|unknown\s+(?:field|param(?:eter)?|property|argument)|unrecognized\s+(?:field|param(?:eter)?|request\s+argument)|extra[_ ]inputs|additional\s+properties|not\s+supported/i;
const NON_BUDGET_ERROR_RE =
  /api[_ ]?key|unauthorized|permission|forbidden|quota|rate[_ ]?limit|billing|balance|insufficient|safety|blocked|context[_ ]?(?:length|window)|maximum\s+context|too\s+long/i;

/**
 * Isolates HTTP 400/422 upstream payload rejections caused by unsupported explicit
 * `thinkingBudgetTokens` fields so `TurnRunner` can safely fail open once without
 * masking auth, quota, billing, safety, or context-length errors (`v0.2.5 P1`).
 */
export function isThinkingBudgetRejectionError(
  httpStatus: number | null,
  errorMessage: string | null,
): boolean {
  if (!errorMessage || errorMessage.trim().length === 0) {
    return false;
  }
  const has400Or422 =
    httpStatus === 400 ||
    httpStatus === 422 ||
    (httpStatus === null && /\b(?:400|422)\b/.test(errorMessage));
  if (!has400Or422) {
    return false;
  }
  if (NON_BUDGET_ERROR_RE.test(errorMessage)) {
    return false;
  }
  return THINKING_BUDGET_REJECTION_RE.test(errorMessage);
}

function normalizeCatalogLookupInput(
  provider: ProviderSecretRecord,
  modelId: string,
): { readonly effectiveModelId: string; readonly targetApi: Api } {
  const rawModelId =
    modelId.trim() || provider.defaultModel.trim() || "default";
  const effectiveModelId =
    provider.kind === "google"
      ? rawModelId.replace(/^models\//, "") || "default"
      : rawModelId;
  const targetApi: Api =
    provider.kind === "anthropic"
      ? "anthropic-messages"
      : provider.kind === "google"
        ? "google-generative-ai"
        : "openai-completions";
  return { effectiveModelId, targetApi };
}

/**
 * Returns the physical `contextWindow` from `pi-ai`'s builtin catalog when the
 * model is known (`> 0`), or `undefined` for `faux` / custom uncataloged models.
 * Used to clamp soft `contextBudgetTokens` without reducing custom endpoints.
 */
export function resolveKnownModelContextWindow(
  provider: ProviderSecretRecord,
  modelId: string,
): number | undefined {
  const { effectiveModelId, targetApi } = normalizeCatalogLookupInput(
    provider,
    modelId,
  );
  const catalogWindow = lookupPiCatalogModel(
    provider,
    effectiveModelId,
    targetApi,
  )?.contextWindow;
  if (
    typeof catalogWindow === "number" &&
    Number.isFinite(catalogWindow) &&
    catalogWindow > 0
  ) {
    return Math.floor(catalogWindow);
  }
  return undefined;
}

/**
 * Builds a `pi-ai` `Model<Api>` definition for a user provider profile.
 * - Reuses `pi-ai`'s built-in catalog metadata (`reasoning`, `thinkingLevelMap`, `compat`,
 *   real `contextWindow`, `maxTokens`) when available while keeping the user's `baseUrl`.
 * - Strictly decouples soft `contextBudgetTokens` from physical `model.contextWindow`
 *   so `pi-ai`'s `clampMaxTokensToContext` safety reserve (4,096) never crushes `maxTokens` to 1.
 */
export function buildPiModel(
  provider: ProviderSecretRecord,
  modelId: string,
  samplingParams: SessionSamplingParams,
): Model<Api> {
  const { effectiveModelId, targetApi } = normalizeCatalogLookupInput(
    provider,
    modelId,
  );

  const catalogModel = lookupPiCatalogModel(
    provider,
    effectiveModelId,
    targetApi,
  );
  const catalogWindow = catalogModel?.contextWindow ?? 0;
  const softBudget = samplingParams.contextBudgetTokens ?? 0;
  const effectiveMaxTokens =
    samplingParams.maxTokens ?? catalogModel?.maxTokens ?? DEFAULT_MAX_TOKENS;
  const contextWindow = Math.max(
    catalogWindow,
    MIN_PHYSICAL_CONTEXT_WINDOW,
    softBudget + effectiveMaxTokens + PI_CONTEXT_SAFETY_RESERVE,
  );

  const zeroCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  const normalizedBudget = normalizeThinkingBudgetTokens(
    samplingParams.thinkingBudgetTokens,
  );
  const hasExplicitPositiveBudget =
    normalizedBudget !== undefined &&
    normalizedBudget > 0 &&
    samplingParams.reasoningEffort !== "off";
  const resolvedReasoning =
    catalogModel?.reasoning ??
    (isExplicitActiveReasoning(samplingParams.reasoningEffort) ||
    hasExplicitPositiveBudget
      ? true
      : provider.kind === "google" &&
          /gemini-(?:2\.5|[3-9])|gemma-?4/i.test(effectiveModelId));

  const providerName =
    provider.kind === "anthropic"
      ? "anthropic"
      : provider.kind === "google"
        ? "google"
        : provider.kind === "faux"
          ? "faux"
          : (catalogModel?.provider ?? "openai");

  const baseModel: Model<Api> = {
    id: effectiveModelId,
    name: catalogModel?.name ?? effectiveModelId,
    api: targetApi,
    provider: providerName,
    baseUrl: provider.baseUrl,
    reasoning: resolvedReasoning,
    input: catalogModel?.input ? [...catalogModel.input] : ["text"],
    cost: catalogModel?.cost ?? zeroCost,
    contextWindow,
    maxTokens: effectiveMaxTokens,
    ...(catalogModel?.thinkingLevelMap
      ? { thinkingLevelMap: catalogModel.thinkingLevelMap }
      : {}),
    ...(catalogModel?.promptCache
      ? { promptCache: catalogModel.promptCache }
      : {}),
    ...(catalogModel?.inputLimits
      ? { inputLimits: catalogModel.inputLimits }
      : {}),
    ...(catalogModel?.samplingParams
      ? { samplingParams: catalogModel.samplingParams }
      : {}),
    ...(catalogModel?.samplingParamsByThinkingLevel
      ? {
          samplingParamsByThinkingLevel:
            catalogModel.samplingParamsByThinkingLevel,
        }
      : {}),
  };

  if (targetApi === "anthropic-messages") {
    const existingCompat =
      catalogModel && catalogModel.api === targetApi && catalogModel.compat
        ? catalogModel.compat
        : {};
    // Disable Anthropic's experimental message-threads beta: pi-ai@1.8.0's HTTP 400
    // fallback strips `thread` from the body but retains `message-threads-2026-08-12`
    // in `anthropic-beta`, causing hard 400s on keys/gateways without beta access.
    // Prompt caching (`cache_control: { type: "ephemeral" }`) still works via `cacheRetention`.
    return {
      ...baseModel,
      compat: {
        ...existingCompat,
        supportsMessageThreads: false,
      },
    } as Model<Api>;
  }

  if (catalogModel && catalogModel.api === targetApi && catalogModel.compat) {
    return {
      ...baseModel,
      compat: catalogModel.compat,
    } as Model<Api>;
  }

  return baseModel;
}

export function resolvePiApiKey(
  provider: ProviderSecretRecord,
): string | undefined {
  const trimmed = provider.apiKey.trim();
  if (trimmed.length > 0) {
    return trimmed;
  }
  return provider.kind === "openai-compatible"
    ? "parallax-local-no-key"
    : undefined;
}

export function resolvePiStreamSimple(model: Model<Api>) {
  if (model.api === "anthropic-messages") {
    return anthropicMessagesApi.streamSimple;
  }
  if (model.api === "google-generative-ai") {
    return googleGenerativeAiApi.streamSimple;
  }
  return openaiCompletionsApi.streamSimple;
}

/**
 * Maps `SessionSamplingParams.reasoningEffort` (and optional explicit `thinkingBudgetTokens`)
 * to `pi-ai` `SimpleStreamOptions.reasoning`.
 * - Explicit `"off"` always disables thinking (`undefined`).
 * - When `effort` is unset / `"auto"` and `thinkingBudgetTokens === 0`, returns `undefined` (disabled).
 * - When `effort` is unset / `"auto"` and `thinkingBudgetTokens > 0`, derives the matching
 *   discrete level so level-only models (Gemini 3/4, Anthropic adaptive) and budget adapters
 *   both enter active thinking cleanly.
 */
export function resolvePiReasoningOption(
  model: Model<Api>,
  effort: ReasoningEffort | undefined,
  thinkingBudgetTokens?: number,
): ThinkingLevel | undefined {
  if (effort === "off") {
    return undefined;
  }
  if (!model.reasoning) {
    return undefined;
  }
  const normalizedBudget = normalizeThinkingBudgetTokens(thinkingBudgetTokens);
  let targetEffort: Exclude<ReasoningEffort, "auto" | "off"> | undefined;
  if (isExplicitActiveReasoning(effort)) {
    targetEffort = effort;
  } else if (normalizedBudget !== undefined) {
    if (normalizedBudget <= 0) {
      return undefined;
    }
    const derived = mapThinkingBudgetToReasoningEffort(normalizedBudget);
    targetEffort = derived === "off" ? undefined : derived;
  }
  if (!targetEffort) {
    return undefined;
  }
  const clamped = clampThinkingLevel(model, targetEffort);
  return clamped === "off" ? undefined : clamped;
}

export function buildSamplingOverrides(
  params: SessionSamplingParams,
): Record<string, unknown> | undefined {
  const extra: Record<string, unknown> = {};
  if (params.topP !== undefined) {
    extra["top_p"] = params.topP;
  }
  if (params.presencePenalty !== undefined) {
    extra["presence_penalty"] = params.presencePenalty;
  }
  if (params.frequencyPenalty !== undefined) {
    extra["frequency_penalty"] = params.frequencyPenalty;
  }
  return Object.keys(extra).length > 0 ? extra : undefined;
}

export type SingleTurnResponseFormat = "text" | "json_object";

export interface ProviderPayloadOptions {
  readonly responseFormat?: SingleTurnResponseFormat;
  readonly onResponseFormatApplied?: () => void;
  readonly getEffectiveReasoningEffort?: () => ReasoningEffort | undefined;
  readonly getEffectiveThinkingBudgetTokens?: () => number | undefined;
  readonly onThinkingBudgetApplied?: (
    appliedBudgetTokens: number,
    field: string,
  ) => void;
}

function hasDeclaredTools(
  payload: Record<string, unknown>,
  config?: Record<string, unknown>,
): boolean {
  const topTools = payload["tools"];
  if (Array.isArray(topTools) && topTools.length > 0) {
    return true;
  }
  const configTools = config?.["tools"];
  return Array.isArray(configTools) && configTools.length > 0;
}

/**
 * Builds an `onPayload` callback that:
 * - Maps `topP`, `presencePenalty`, and `frequencyPenalty` onto Google Gemini `config`.
 * - Maps `topP` onto Anthropic `top_p` (omitting unsupported `presence_penalty` / `frequency_penalty`,
 *   and respecting Anthropic's `top_p >= 0.95` constraint when extended thinking is active).
 * - Leaves explicit `"off"` disabled-thinking payloads intact, while removing forced-disable
 *   markers when `reasoningEffort` is `"auto"` or unset so the provider's own default applies.
 * - Safely injects `json_object` / `application/json` structured-output mode ONLY when no `tools`
 *   are attached to the payload (never emits `json_schema` `strict: true`).
 */
export function buildProviderOnPayload(
  samplingParams: SessionSamplingParams,
  payloadOptions?: ProviderPayloadOptions,
): NonNullable<SimpleStreamOptions["onPayload"]> {
  const wantsJsonObject = payloadOptions?.responseFormat === "json_object";

  return (payload, model) => {
    if (!isPlainRecord(payload)) {
      return undefined;
    }

    const effectiveReasoningEffort = payloadOptions?.getEffectiveReasoningEffort
      ? payloadOptions.getEffectiveReasoningEffort()
      : samplingParams.reasoningEffort;
    const rawEffectiveBudget = payloadOptions?.getEffectiveThinkingBudgetTokens
      ? payloadOptions.getEffectiveThinkingBudgetTokens()
      : samplingParams.thinkingBudgetTokens;
    const effectiveBudget = normalizeThinkingBudgetTokens(rawEffectiveBudget);
    const hasPositiveBudget =
      effectiveBudget !== undefined &&
      effectiveBudget > 0 &&
      effectiveReasoningEffort !== "off";
    const isExplicitBudgetDisable =
      effectiveBudget === 0 && !isExplicitActiveReasoning(effectiveReasoningEffort);
    const isAutoReasoning =
      (effectiveReasoningEffort === undefined ||
        effectiveReasoningEffort === "auto") &&
      effectiveBudget === undefined;

    if (model.api === "google-generative-ai") {
      const existingConfig = isPlainRecord(payload["config"])
        ? { ...payload["config"] }
        : {};
      let mutated = false;
      if (samplingParams.topP !== undefined) {
        existingConfig["topP"] = samplingParams.topP;
        mutated = true;
      }
      if (samplingParams.presencePenalty !== undefined) {
        existingConfig["presencePenalty"] = samplingParams.presencePenalty;
        mutated = true;
      }
      if (samplingParams.frequencyPenalty !== undefined) {
        existingConfig["frequencyPenalty"] = samplingParams.frequencyPenalty;
        mutated = true;
      }
      if (isAutoReasoning && "thinkingConfig" in existingConfig) {
        delete existingConfig["thinkingConfig"];
        mutated = true;
      } else if (!isExplicitBudgetDisable && hasPositiveBudget) {
        const existingThinking = isPlainRecord(existingConfig["thinkingConfig"])
          ? { ...existingConfig["thinkingConfig"] }
          : {};
        if (isGoogleThinkingLevelModel(model.id)) {
          // Gemini 3/4 strictly accept `thinkingLevel` and reject `thinkingBudget` (HTTP 400).
          if ("thinkingBudget" in existingThinking) {
            delete existingThinking["thinkingBudget"];
            existingConfig["thinkingConfig"] = existingThinking;
            mutated = true;
          }
        } else {
          // Gemini 2.5 uses numeric `thinkingBudget`; never emit both `thinkingLevel` and `thinkingBudget`.
          delete existingThinking["thinkingLevel"];
          existingThinking["includeThoughts"] = true;
          existingThinking["thinkingBudget"] = effectiveBudget;
          existingConfig["thinkingConfig"] = existingThinking;
          mutated = true;
          payloadOptions?.onThinkingBudgetApplied?.(
            effectiveBudget,
            "thinkingConfig.thinkingBudget",
          );
        }
      }
      if (wantsJsonObject && !hasDeclaredTools(payload, existingConfig)) {
        existingConfig["responseMimeType"] = "application/json";
        mutated = true;
        payloadOptions?.onResponseFormatApplied?.();
      }
      return mutated ? { ...payload, config: existingConfig } : undefined;
    }

    if (model.api === "anthropic-messages") {
      const next: Record<string, unknown> = { ...payload };
      let mutated = false;
      const thinkingBlock = isPlainRecord(next["thinking"])
        ? { ...next["thinking"] }
        : null;
      const thinkingType = thinkingBlock?.["type"];
      const thinkingActive =
        thinkingType === "enabled" || thinkingType === "adaptive";

      if (hasPositiveBudget && thinkingType === "enabled" && thinkingBlock) {
        const rawMaxTokens =
          typeof next["max_tokens"] === "number" &&
          Number.isFinite(next["max_tokens"])
            ? Math.floor(next["max_tokens"])
            : model.maxTokens;
        const clampedBudget =
          rawMaxTokens > 1_024
            ? Math.max(1_024, Math.min(effectiveBudget, rawMaxTokens - 1_024))
            : Math.max(1_024, effectiveBudget);
        if (thinkingBlock["budget_tokens"] !== clampedBudget) {
          thinkingBlock["budget_tokens"] = clampedBudget;
          next["thinking"] = thinkingBlock;
          mutated = true;
        }
        payloadOptions?.onThinkingBudgetApplied?.(
          clampedBudget,
          "thinking.budget_tokens",
        );
      }

      if (samplingParams.topP !== undefined) {
        // Anthropic rejects top_p < 0.95 when extended thinking is active, and
        // never accepts presence_penalty / frequency_penalty on Messages API.
        if (!thinkingActive || samplingParams.topP >= 0.95) {
          next["top_p"] = samplingParams.topP;
          mutated = true;
        }
      }
      if (isAutoReasoning && thinkingType === "disabled") {
        delete next["thinking"];
        mutated = true;
      }
      return mutated ? next : undefined;
    }

    if (model.api === "openai-completions") {
      const next: Record<string, unknown> = { ...payload };
      let mutated = false;
      if (isAutoReasoning) {
        const thinkingBlock = isPlainRecord(next["thinking"])
          ? next["thinking"]
          : null;
        if (
          thinkingBlock?.["type"] === "disabled" ||
          next["thinking"] === "none"
        ) {
          delete next["thinking"];
          mutated = true;
        }
        const reasoningBlock = isPlainRecord(next["reasoning"])
          ? next["reasoning"]
          : null;
        if (
          reasoningBlock?.["effort"] === "none" ||
          reasoningBlock?.["enabled"] === false
        ) {
          delete next["reasoning"];
          mutated = true;
        }
        if (next["reasoning_effort"] === "none") {
          delete next["reasoning_effort"];
          mutated = true;
        }
        if (next["enable_thinking"] === false) {
          delete next["enable_thinking"];
          mutated = true;
        }
        const chatTemplateKwargs = isPlainRecord(next["chat_template_kwargs"])
          ? next["chat_template_kwargs"]
          : null;
        if (chatTemplateKwargs?.["enable_thinking"] === false) {
          const restKwargs = { ...chatTemplateKwargs };
          delete restKwargs["enable_thinking"];
          if (Object.keys(restKwargs).length === 0) {
            delete next["chat_template_kwargs"];
          } else {
            next["chat_template_kwargs"] = restKwargs;
          }
          mutated = true;
        }
      } else if (!isExplicitBudgetDisable && hasPositiveBudget) {
        const ceilingCandidate =
          typeof next["max_completion_tokens"] === "number"
            ? next["max_completion_tokens"]
            : typeof next["max_tokens"] === "number"
              ? next["max_tokens"]
              : model.maxTokens;
        const clampedBudget =
          Number.isFinite(ceilingCandidate) && ceilingCandidate > 1
            ? Math.max(1, Math.min(effectiveBudget, Math.floor(ceilingCandidate) - 1))
            : effectiveBudget;
        if (typeof next["thinking_token_budget"] === "number") {
          payloadOptions?.onThinkingBudgetApplied?.(
            next["thinking_token_budget"],
            "thinking_token_budget",
          );
        } else if (typeof next["thinking_budget"] === "number") {
          payloadOptions?.onThinkingBudgetApplied?.(
            next["thinking_budget"],
            "thinking_budget",
          );
        } else if (isPlainRecord(next["reasoning"])) {
          const reasoningObj = { ...next["reasoning"] };
          if (reasoningObj["max_tokens"] !== clampedBudget) {
            reasoningObj["max_tokens"] = clampedBudget;
            next["reasoning"] = reasoningObj;
            mutated = true;
          }
          payloadOptions?.onThinkingBudgetApplied?.(
            clampedBudget,
            "reasoning.max_tokens",
          );
        } else {
          next["thinking_budget"] = clampedBudget;
          mutated = true;
          payloadOptions?.onThinkingBudgetApplied?.(
            clampedBudget,
            "thinking_budget",
          );
        }
      }
      if (wantsJsonObject && !hasDeclaredTools(next)) {
        next["response_format"] = { type: "json_object" };
        mutated = true;
        payloadOptions?.onResponseFormatApplied?.();
      }
      return mutated ? next : undefined;
    }

    return undefined;
  };
}

export interface SafePiFetchOptions {
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly useOutboundProxy?: boolean;
  readonly connectTimeoutMs: number;
  readonly onFetchStart?: () => void;
  readonly onFetchHeaders?: () => void;
  readonly onConnectTimeout?: () => void;
}

export function createSafePiFetch(options: SafePiFetchOptions): FetchFunction {
  const safeFetch = async (
    input: string | URL | Request,
    init?: RequestInit,
  ): Promise<Response> => {
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;

    const headerTimeoutController = new AbortController();
    const upstreamSignal =
      init?.signal ?? (input instanceof Request ? input.signal : undefined);
    const combinedSignal = upstreamSignal
      ? AbortSignal.any([upstreamSignal, headerTimeoutController.signal])
      : headerTimeoutController.signal;

    options.onFetchStart?.();
    const headerTimer = setTimeout(() => {
      options.onConnectTimeout?.();
      headerTimeoutController.abort(
        new Error(
          `Upstream model provider timed out after ${String(options.connectTimeoutMs)}ms before returning response headers.`,
        ),
      );
    }, Math.max(1, options.connectTimeoutMs));
    headerTimer.unref();

    try {
      await assertSafeOutboundUrl(rawUrl, {
        lookupFn: options.lookupFn,
        signal: combinedSignal,
      });

      const response = await dispatchOutboundHttpRequest({
        input,
        init: {
          ...init,
          signal: combinedSignal,
        },
        fetchImpl: options.fetchImpl,
        useOutboundProxy: options.useOutboundProxy,
      });
      options.onFetchHeaders?.();
      return response;
    } finally {
      clearTimeout(headerTimer);
    }
  };

  return safeFetch as FetchFunction;
}

export interface SingleTurnTextUsage {
  readonly inputTokens?: number;
  readonly outputTokens?: number;
}

export interface SingleTurnTextRequest {
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
  readonly systemPrompt: string;
  readonly userPrompt: string;
  readonly maxTokens?: number;
  readonly temperature?: number;
  readonly timeoutMs?: number;
  readonly reasoningEffort?: ReasoningEffort;
  readonly responseFormat?: SingleTurnResponseFormat;
  readonly signal?: AbortSignal;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export type SingleTurnTextResult =
  | {
      readonly text: string;
      readonly stopReason: string;
      readonly usage?: SingleTurnTextUsage;
      readonly responseFormat: SingleTurnResponseFormat;
      readonly downgradedResponseFormat?: boolean;
      readonly aborted: false;
    }
  | {
      readonly text: null;
      readonly reason: string;
      readonly stopReason?: string;
      readonly usage?: SingleTurnTextUsage;
      readonly responseFormat?: SingleTurnResponseFormat;
      readonly downgradedResponseFormat?: boolean;
      readonly aborted: boolean;
    };

const NON_FORMAT_CLIENT_ERROR_RE =
  /api[_\s-]?key|invalid[_\s-]?key|unauthorized|authentication|context[_\s-]?length|maximum[_\s-]?context|too[_\s-]?many[_\s-]?tokens|token[_\s-]?limit|model[_\s-]?not[_\s-]?found|unknown[_\s-]?model|content[_\s-]?filter|safety|blocked|insufficient[_\s-]?quota|billing|rate[_\s-]?limit/i;

function extractSingleTurnUsage(
  usage: AssistantMessage["usage"] | undefined,
): SingleTurnTextUsage | undefined {
  if (!usage) {
    return undefined;
  }
  const uncachedInput = Number.isFinite(usage.input) ? usage.input : 0;
  const cacheRead = Number.isFinite(usage.cacheRead) ? usage.cacheRead : 0;
  const cacheWrite = Number.isFinite(usage.cacheWrite) ? usage.cacheWrite : 0;
  const hasAnyInput =
    Number.isFinite(usage.input) ||
    Number.isFinite(usage.cacheRead) ||
    Number.isFinite(usage.cacheWrite);
  const totalInput = uncachedInput + cacheRead + cacheWrite;
  const hasOutput = Number.isFinite(usage.output);
  if (!hasAnyInput && !hasOutput) {
    return undefined;
  }
  if (
    totalInput === 0 &&
    (!hasOutput || usage.output === 0) &&
    usage.totalTokens === 0
  ) {
    return undefined;
  }
  return {
    ...(hasAnyInput ? { inputTokens: totalInput } : {}),
    ...(hasOutput ? { outputTokens: usage.output } : {}),
  };
}

/**
 * Shared single-turn auxiliary text completion via `pi-ai` `streamSimple`.
 * Used by memory extraction and episode summary distillation so
 * OpenAI-compatible, Anthropic, and Google Gemini share identical
 * catalog/reasoning/responseFormat/SSRF/proxy semantics.
 */
export async function completeSingleTurnText(
  req: SingleTurnTextRequest,
): Promise<SingleTurnTextResult> {
  if (req.provider.kind === "faux") {
    return { text: null, reason: "faux_provider_skipped", aborted: false };
  }

  const cleanBase = req.provider.baseUrl.trim();
  const rawModel = req.modelId.trim() || req.provider.defaultModel.trim();
  if (!cleanBase || !rawModel) {
    return {
      text: null,
      reason: "missing_base_url_or_model",
      aborted: false,
    };
  }

  const maxTokens = req.maxTokens ?? DEFAULT_SINGLE_TURN_MAX_TOKENS;
  const rawTimeoutMs = req.timeoutMs ?? DEFAULT_SINGLE_TURN_TIMEOUT_MS;
  const timeoutMs = Number.isFinite(rawTimeoutMs)
    ? Math.max(1, Math.floor(rawTimeoutMs))
    : DEFAULT_SINGLE_TURN_TIMEOUT_MS;
  const reasoningEffort: ReasoningEffort = req.reasoningEffort ?? "off";
  const requestedFormat: SingleTurnResponseFormat = req.responseFormat ?? "text";
  const samplingParams: SessionSamplingParams = {
    maxTokens,
    reasoningEffort,
    ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
  };

  const model = buildPiModel(req.provider, rawModel, samplingParams);
  const apiKey = resolvePiApiKey(req.provider);
  if (!apiKey) {
    return { text: null, reason: "missing_api_key", aborted: false };
  }

  const deadlineMs = Date.now() + timeoutMs;
  const timeoutController = new AbortController();
  const timeoutTimer = setTimeout(() => {
    timeoutController.abort(
      new Error(`Auxiliary model request timed out after ${String(timeoutMs)}ms.`),
    );
  }, timeoutMs);
  timeoutTimer.unref();

  const combinedSignal = req.signal
    ? AbortSignal.any([req.signal, timeoutController.signal])
    : timeoutController.signal;

  const now = Date.now();
  const transcript = normalizeContext({
    systemPrompt: req.systemPrompt,
    messages: [{ role: "user", content: req.userPrompt, timestamp: now }],
  });

  const streamSimple = resolvePiStreamSimple(model);

  const runAttempt = async (
    activeFormat: SingleTurnResponseFormat,
    downgraded: boolean,
  ): Promise<SingleTurnTextResult> => {
    let lastHttpStatus: number | null = null;
    let responseFormatApplied = false;
    const remainingMs = Math.max(1, deadlineMs - Date.now());

    const baseSafeFetch = createSafePiFetch({
      fetchImpl: req.fetchImpl,
      lookupFn: req.lookupFn,
      useOutboundProxy: req.provider.useOutboundProxy,
      connectTimeoutMs: remainingMs,
    });
    const observedFetch: FetchFunction = async (input, init) => {
      const response = await baseSafeFetch(input, init);
      lastHttpStatus = response.status;
      return response;
    };

    const canDowngrade = (errorReason: string): boolean =>
      activeFormat === "json_object" &&
      !downgraded &&
      responseFormatApplied &&
      !req.signal?.aborted &&
      !timeoutController.signal.aborted &&
      deadlineMs - Date.now() > 0 &&
      (lastHttpStatus === 400 || lastHttpStatus === 422) &&
      !NON_FORMAT_CLIENT_ERROR_RE.test(errorReason);

    const options: SimpleStreamOptions = {
      apiKey,
      fetch: observedFetch,
      signal: combinedSignal,
      timeoutMs: remainingMs,
      maxTokens,
      maxRetries: 0,
      ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
      reasoning: resolvePiReasoningOption(model, reasoningEffort),
      onPayload: buildProviderOnPayload(samplingParams, {
        responseFormat: activeFormat,
        onResponseFormatApplied: () => {
          responseFormatApplied = true;
        },
      }),
    };

    const getFormatMeta = () => ({
      responseFormat: (activeFormat === "json_object" && responseFormatApplied
        ? "json_object"
        : "text") as SingleTurnResponseFormat,
      ...(downgraded ? { downgradedResponseFormat: true as const } : {}),
    });

    try {
      const eventStream = streamSimple(model, transcript, options);
      const finalMessage = await eventStream.result();
      const usage = extractSingleTurnUsage(finalMessage.usage);
      const formatMeta = getFormatMeta();

      if (req.signal?.aborted) {
        return { text: null, reason: "aborted", ...formatMeta, aborted: true };
      }
      if (timeoutController.signal.aborted) {
        return {
          text: null,
          reason: `timeout_after_${String(timeoutMs)}ms`,
          ...formatMeta,
          aborted: false,
        };
      }
      if (finalMessage.stopReason === "aborted") {
        return {
          text: null,
          reason: "aborted",
          stopReason: finalMessage.stopReason,
          ...formatMeta,
          aborted: true,
        };
      }
      if (finalMessage.stopReason === "error") {
        const reason = finalMessage.errorMessage || "upstream_stream_error";
        if (canDowngrade(reason)) {
          return await runAttempt("text", true);
        }
        return {
          text: null,
          reason,
          stopReason: finalMessage.stopReason,
          ...(usage ? { usage } : {}),
          ...formatMeta,
          aborted: false,
        };
      }

      const parts: string[] = [];
      for (const block of finalMessage.content) {
        if (block.type === "text" && block.text.length > 0) {
          parts.push(block.text);
        }
      }
      const joined = parts.join("").trim();
      if (joined.length === 0) {
        return {
          text: null,
          reason: `empty_output_${finalMessage.stopReason}`,
          stopReason: finalMessage.stopReason,
          ...(usage ? { usage } : {}),
          ...formatMeta,
          aborted: false,
        };
      }

      return {
        text: joined,
        stopReason: finalMessage.stopReason,
        ...(usage ? { usage } : {}),
        ...formatMeta,
        aborted: false,
      };
    } catch (err) {
      const formatMeta = getFormatMeta();
      if (req.signal?.aborted) {
        return { text: null, reason: "aborted", ...formatMeta, aborted: true };
      }
      if (timeoutController.signal.aborted) {
        return {
          text: null,
          reason: `timeout_after_${String(timeoutMs)}ms`,
          ...formatMeta,
          aborted: false,
        };
      }
      const reason = err instanceof Error ? err.message : "unknown_error";
      if (canDowngrade(reason)) {
        return await runAttempt("text", true);
      }
      return { text: null, reason, ...formatMeta, aborted: false };
    }
  };

  try {
    return await runAttempt(requestedFormat, false);
  } finally {
    clearTimeout(timeoutTimer);
  }
}
