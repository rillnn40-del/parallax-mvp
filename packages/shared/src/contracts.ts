import * as v from "valibot";
import { estimateTokens } from "./tokens.ts";

const FiniteCoordSchema = v.pipe(
  v.number(),
  v.finite("3D coordinate must be a finite number"),
  v.minValue(-1),
  v.maxValue(1),
);

export const Position3dSchema = v.tuple([
  FiniteCoordSchema,
  FiniteCoordSchema,
  FiniteCoordSchema,
]);

export const ApiErrorEnvelopeSchema = v.object({
  error: v.object({
    code: v.string(),
    message: v.string(),
    requestId: v.string(),
  }),
  serverNowMs: v.number(),
});

export const HealthResponseSchema = v.object({
  status: v.literal("ok"),
  version: v.string(),
  devMode: v.boolean(),
  serverNowMs: v.number(),
});

export const ModelSlotSchema = v.picklist([
  "chat",
  "director",
  "memory",
  "embedding",
  "rerank",
  "image",
]);

export const ProviderKindSchema = v.picklist([
  "openai-compatible",
  "anthropic",
  "google",
  "faux",
]);

export const ProbeKindSchema = v.picklist(["auto", "chat", "embedding"]);

export const PROVIDER_SLOT_CAPABILITIES: Readonly<
  Record<ProviderKind, readonly ModelSlot[]>
> = {
  "openai-compatible": ["chat", "director", "memory", "embedding", "rerank", "image"],
  anthropic: ["chat", "director", "memory"],
  google: ["chat", "director", "memory", "embedding", "image"],
  faux: ["chat", "director", "memory", "embedding", "rerank", "image"],
};

export function isProviderKindSupportedForSlot(
  kind: ProviderKind,
  slot: ModelSlot,
): boolean {
  return PROVIDER_SLOT_CAPABILITIES[kind].includes(slot);
}

export function getSlotUnsupportedReason(
  kind: ProviderKind,
  slot: ModelSlot,
): string | null {
  if (isProviderKindSupportedForSlot(kind, slot)) {
    return null;
  }
  if (kind === "anthropic" && slot === "embedding") {
    return "Anthropic 协议暂不支持语义向量接口";
  }
  if (kind === "anthropic" && slot === "image") {
    return "Anthropic 协议暂不支持场景插画生成接口";
  }
  if (slot === "rerank") {
    return "仅 OpenAI 兼容或本地调试端点支持重排接口";
  }
  return "当前协议暂不支持该功能槽位";
}

export const ProviderProfileDtoSchema = v.object({
  id: v.string(),
  name: v.string(),
  kind: ProviderKindSchema,
  baseUrl: v.string(),
  apiKeyMask: v.string(),
  hasApiKey: v.boolean(),
  defaultModel: v.string(),
  useOutboundProxy: v.boolean(),
  isBuiltin: v.boolean(),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const CreateProviderInputSchema = v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
  kind: ProviderKindSchema,
  baseUrl: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(512)),
  apiKey: v.optional(v.pipe(v.string(), v.maxLength(4096)), ""),
  defaultModel: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160)), ""),
  useOutboundProxy: v.optional(v.boolean(), false),
});

export const UpdateProviderInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
    ),
    kind: v.optional(ProviderKindSchema),
    baseUrl: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(512)),
    ),
    apiKey: v.optional(v.pipe(v.string(), v.maxLength(4096))),
    defaultModel: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160))),
    useOutboundProxy: v.optional(v.boolean()),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const ArchivistSourceSlotSchema = v.picklist([
  "director",
  "memory",
  "chat",
]);

export const EffectiveArchivistSlotSchema = v.object({
  sourceSlot: ArchivistSourceSlotSchema,
  providerId: v.string(),
  modelId: v.string(),
  isFallback: v.boolean(),
});

export const ModelSlotBindingDtoSchema = v.object({
  slot: ModelSlotSchema,
  providerId: v.nullable(v.string()),
  modelId: v.string(),
  updatedAtMs: v.number(),
  effectiveArchivistSlot: v.optional(v.nullable(EffectiveArchivistSlotSchema)),
});

export const UpdateModelSlotInputSchema = v.strictObject({
  providerId: v.nullable(v.string()),
  modelId: v.pipe(v.string(), v.trim(), v.maxLength(160)),
});

export const ProbeProviderInputSchema = v.object({
  providerId: v.optional(v.string()),
  kind: v.optional(ProviderKindSchema),
  baseUrl: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(512))),
  apiKey: v.optional(v.pipe(v.string(), v.maxLength(4096))),
  modelId: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160))),
  probeKind: v.optional(ProbeKindSchema),
  useOutboundProxy: v.optional(v.boolean()),
});

export const ProbeProviderResponseSchema = v.object({
  ok: v.boolean(),
  latencyMs: v.number(),
  statusCode: v.nullable(v.number()),
  models: v.array(v.string()),
  detail: v.string(),
  serverNowMs: v.number(),
});

export const DEFAULT_CONTEXT_BUDGET_TOKENS = 65_536;
export const DEFAULT_MAX_TOKENS = 12_288;

export function expandNameMacros(
  text: string,
  charName: string,
  userName: string,
): string {
  if (text.length === 0 || (!text.includes("{{") && !text.includes("<"))) {
    return text;
  }
  return text.replace(
    /\{\{(char|user)\}\}|<(char|user)>/gi,
    (
      _match,
      braceToken: string | undefined,
      angleToken: string | undefined,
    ) => {
      const token = (braceToken ?? angleToken ?? "").toLowerCase();
      return token === "char" ? charName : userName;
    },
  );
}

export const SelectiveLogicSchema = v.picklist([0, 1, 2, 3]);

export const LorebookEntryDepthSchema = v.pipe(
  v.number(),
  v.integer(),
  v.minValue(0),
  v.maxValue(999),
);

export const EmbeddedBookEntrySchema = v.object({
  uid: v.string(),
  name: v.string(),
  keys: v.array(v.string()),
  secondaryKeys: v.array(v.string()),
  content: v.string(),
  enabled: v.boolean(),
  constant: v.boolean(),
  selective: v.boolean(),
  selectiveLogic: v.optional(SelectiveLogicSchema, 0),
  useRegex: v.boolean(),
  caseSensitive: v.boolean(),
  matchWholeWords: v.optional(v.boolean(), false),
  preventRecursion: v.optional(v.boolean(), false),
  excludeRecursion: v.optional(v.boolean(), false),
  insertionOrder: v.number(),
  position: v.string(),
  depth: v.optional(v.nullable(LorebookEntryDepthSchema), null),
  sticky: v.number(),
});

export const EmbeddedCharacterBookSchema = v.object({
  name: v.string(),
  description: v.string(),
  scanDepth: v.nullable(v.number()),
  tokenBudget: v.nullable(v.number()),
  recursiveScanning: v.boolean(),
  entries: v.array(EmbeddedBookEntrySchema),
});

export const CharacterSpecVersionSchema = v.picklist(["v1", "v2", "v3"]);

export const CharacterDtoSchema = v.object({
  id: v.string(),
  name: v.string(),
  description: v.string(),
  personality: v.string(),
  scenario: v.string(),
  firstMes: v.string(),
  alternateGreetings: v.array(v.string()),
  mesExample: v.string(),
  creatorNotes: v.string(),
  systemPrompt: v.string(),
  postHistoryInstructions: v.string(),
  tags: v.array(v.string()),
  creator: v.string(),
  characterVersion: v.string(),
  specVersion: CharacterSpecVersionSchema,
  hasAvatar: v.boolean(),
  avatarUrl: v.nullable(v.string()),
  embeddedBookEntryCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  embeddedBook: v.nullable(EmbeddedCharacterBookSchema),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const CreateCharacterInputSchema = v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  description: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  personality: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  scenario: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  firstMes: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  alternateGreetings: v.optional(
    v.pipe(v.array(v.pipe(v.string(), v.maxLength(100_000))), v.maxLength(50)),
    [],
  ),
  mesExample: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  creatorNotes: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  systemPrompt: v.optional(v.pipe(v.string(), v.maxLength(200_000)), ""),
  postHistoryInstructions: v.optional(
    v.pipe(v.string(), v.maxLength(200_000)),
    "",
  ),
  tags: v.optional(
    v.pipe(v.array(v.pipe(v.string(), v.maxLength(120))), v.maxLength(100)),
    [],
  ),
  creator: v.optional(v.string(), ""),
  characterVersion: v.optional(v.string(), ""),
});

export const UpdateCharacterInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
    ),
    description: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    personality: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    scenario: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    firstMes: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    alternateGreetings: v.optional(
      v.pipe(v.array(v.pipe(v.string(), v.maxLength(100_000))), v.maxLength(50)),
    ),
    mesExample: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    creatorNotes: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    systemPrompt: v.optional(v.pipe(v.string(), v.maxLength(200_000))),
    postHistoryInstructions: v.optional(
      v.pipe(v.string(), v.maxLength(200_000)),
    ),
    tags: v.optional(
      v.pipe(v.array(v.pipe(v.string(), v.maxLength(120))), v.maxLength(100)),
    ),
    creator: v.optional(v.string()),
    characterVersion: v.optional(v.string()),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const UserPersonaDtoSchema = v.object({
  id: v.string(),
  name: v.string(),
  description: v.string(),
  isDefault: v.boolean(),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const CreatePersonaInputSchema = v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
  description: v.optional(v.pipe(v.string(), v.maxLength(16_000)), ""),
  isDefault: v.optional(v.boolean(), false),
});

export const UpdatePersonaInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
    ),
    description: v.optional(v.pipe(v.string(), v.maxLength(16_000))),
    isDefault: v.optional(v.boolean()),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const ExecutionModeSchema = v.picklist(["classic", "singularity"]);

export const ReasoningEffortSchema = v.picklist([
  "auto",
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
]);

export const EmptyCompletionReasonSchema = v.picklist([
  "reasoning_exhausted",
  "empty_completion",
]);

const SamplingTemperatureSchema = v.pipe(
  v.number(),
  v.finite(),
  v.minValue(0),
  v.maxValue(2),
);
const SamplingTopPSchema = v.pipe(
  v.number(),
  v.finite(),
  v.minValue(0),
  v.maxValue(1),
);
const SamplingMaxTokensSchema = v.pipe(
  v.number(),
  v.integer(),
  v.minValue(64),
  v.maxValue(32_768),
);
const SamplingPenaltySchema = v.pipe(
  v.number(),
  v.finite(),
  v.minValue(-2),
  v.maxValue(2),
);
export const MAX_THINKING_BUDGET_TOKENS = 65_536;
export const HIGH_THINKING_RATIO_THRESHOLD = 3;
export const MIN_VISIBLE_CHARS_FOR_THINKING_RATIO = 80;
export const MIN_ESTIMATED_HIDDEN_REASONING_TOKENS = 200;
export const MIN_ESTIMATED_HIDDEN_REASONING_RATIO = 1.0;

const SamplingContextBudgetTokensSchema = v.pipe(
  v.number(),
  v.integer(),
  v.minValue(1024),
  v.maxValue(131_072),
);
const SamplingThinkingBudgetTokensSchema = v.pipe(
  v.number(),
  v.integer(),
  v.minValue(0),
  v.maxValue(MAX_THINKING_BUDGET_TOKENS),
);

/**
 * Maps an explicit numeric thinking token budget to the closest discrete
 * `ReasoningEffort` tier for level-only models (e.g. Google Gemini 3/4,
 * Anthropic adaptive thinking, or relays lacking a numeric budget field).
 */
export function mapThinkingBudgetToReasoningEffort(
  budgetTokens: number,
): Exclude<ReasoningEffort, "auto"> {
  if (!Number.isFinite(budgetTokens) || budgetTokens <= 0) {
    return "off";
  }
  if (budgetTokens <= 512) {
    return "minimal";
  }
  if (budgetTokens <= 2_048) {
    return "low";
  }
  if (budgetTokens <= 8_192) {
    return "medium";
  }
  if (budgetTokens <= 16_384) {
    return "high";
  }
  return "xhigh";
}

export type ThinkingOverheadTier =
  | "exact"
  | "visible_chars"
  | "estimated_hidden";

export interface ThinkingOverheadSample {
  readonly visibleChars: number;
  readonly thinkingChars: number;
  readonly reasoningTokens?: number | null;
  readonly completionTokens?: number | null;
  readonly visibleText?: string;
  readonly estimatedVisibleTokens?: number | null;
}

export interface ThinkingOverheadEstimate {
  readonly tier: ThinkingOverheadTier;
  readonly ratio: number;
  readonly thinkingAmount: number;
  readonly visibleAmount: number;
  readonly unit: "tokens" | "chars";
}

export interface ResolveThinkingOverheadOptions {
  readonly minVisibleChars?: number;
  readonly minEstimatedReasoningTokens?: number;
  readonly minEstimatedReasoningRatio?: number;
}

/**
 * Resolves single-turn thinking-to-prose overhead using a 3-tier fallback:
 * 1. `exact`: upstream reported `reasoningTokens > 0` (deducted from `completionTokens`
 *    because `pi-ai`'s `Usage.output` already includes `Usage.reasoning`).
 * 2. `visible_chars`: visible reasoning characters divided by visible prose characters.
 * 3. `estimated_hidden`: when `reasoningTokens` is missing or `0` and no visible thought
 *    text exists, infers `max(0, completionTokens - estimateTokens(visibleText))` and
 *    reports a ratio only when the unaccounted gap is significant (never `0.00×`).
 */
export function resolveThinkingOverhead(
  sample: ThinkingOverheadSample,
  options?: ResolveThinkingOverheadOptions,
): ThinkingOverheadEstimate | null {
  if (!Number.isFinite(sample.visibleChars) || sample.visibleChars <= 0) {
    return null;
  }
  const minVisible =
    options?.minVisibleChars ?? MIN_VISIBLE_CHARS_FOR_THINKING_RATIO;
  const reasoningTokens =
    typeof sample.reasoningTokens === "number" &&
    Number.isFinite(sample.reasoningTokens)
      ? sample.reasoningTokens
      : null;
  const completionTokens =
    typeof sample.completionTokens === "number" &&
    Number.isFinite(sample.completionTokens)
      ? sample.completionTokens
      : null;

  if (
    reasoningTokens !== null &&
    reasoningTokens > 0 &&
    completionTokens !== null &&
    completionTokens > 0
  ) {
    const visibleTokens = Math.max(1, completionTokens - reasoningTokens);
    return {
      tier: "exact",
      ratio: reasoningTokens / visibleTokens,
      thinkingAmount: reasoningTokens,
      visibleAmount: visibleTokens,
      unit: "tokens",
    };
  }

  const thinkingChars = Number.isFinite(sample.thinkingChars)
    ? sample.thinkingChars
    : 0;
  if (thinkingChars > 0) {
    if (sample.visibleChars < minVisible) {
      return null;
    }
    return {
      tier: "visible_chars",
      ratio: thinkingChars / sample.visibleChars,
      thinkingAmount: thinkingChars,
      visibleAmount: sample.visibleChars,
      unit: "chars",
    };
  }

  if (completionTokens === null || completionTokens <= 0) {
    return null;
  }
  if (sample.visibleChars < minVisible) {
    return null;
  }

  const rawEstimated =
    typeof sample.estimatedVisibleTokens === "number" &&
    Number.isFinite(sample.estimatedVisibleTokens) &&
    sample.estimatedVisibleTokens > 0
      ? sample.estimatedVisibleTokens
      : typeof sample.visibleText === "string" &&
          sample.visibleText.trim().length > 0
        ? estimateTokens(sample.visibleText.trim(), 1.0)
        : null;
  if (rawEstimated === null) {
    return null;
  }
  const estimatedVisible = Math.max(1, rawEstimated);
  const inferredReasoning = Math.max(0, completionTokens - estimatedVisible);
  const minEstimatedTokens =
    options?.minEstimatedReasoningTokens ??
    MIN_ESTIMATED_HIDDEN_REASONING_TOKENS;
  const minEstimatedRatio =
    options?.minEstimatedReasoningRatio ?? MIN_ESTIMATED_HIDDEN_REASONING_RATIO;
  const ratio = inferredReasoning / estimatedVisible;
  if (inferredReasoning < minEstimatedTokens || ratio < minEstimatedRatio) {
    return null;
  }
  return {
    tier: "estimated_hidden",
    ratio,
    thinkingAmount: inferredReasoning,
    visibleAmount: estimatedVisible,
    unit: "tokens",
  };
}

export function formatThinkingOverheadLabel(
  estimate: Pick<ThinkingOverheadEstimate, "tier" | "ratio">,
): string {
  const formatted = estimate.ratio.toFixed(1);
  if (estimate.tier === "exact") {
    return `思考 ${formatted}×`;
  }
  if (estimate.tier === "visible_chars") {
    return `思考约 ${formatted}×`;
  }
  return `思考约 ~${formatted}×`;
}

export interface ThinkingOverheadSummary {
  readonly sampledTurns: number;
  readonly highRatioTurns: number;
  readonly ratio: number | null;
  readonly tier: ThinkingOverheadTier | null;
  readonly isSustainedHigh: boolean;
}

/**
 * Summarizes recent assistant thinking-to-prose overhead across completed turns
 * using `resolveThinkingOverhead`. Flags sustained high overhead when
 * at least 2 recent qualifying turns average `> 3x` thinking relative to visible prose.
 */
export function summarizeThinkingOverhead(
  turns: readonly ThinkingOverheadSample[],
  options?: {
    readonly ratioThreshold?: number;
    readonly minVisibleChars?: number;
    readonly maxRecentTurns?: number;
  },
): ThinkingOverheadSummary {
  const threshold = options?.ratioThreshold ?? HIGH_THINKING_RATIO_THRESHOLD;
  const minVisible =
    options?.minVisibleChars ?? MIN_VISIBLE_CHARS_FOR_THINKING_RATIO;
  const maxRecent = Math.max(1, Math.floor(options?.maxRecentTurns ?? 8));

  const qualifying: ThinkingOverheadEstimate[] = [];
  for (let i = turns.length - 1; i >= 0 && qualifying.length < maxRecent; i -= 1) {
    const item = turns[i];
    if (!item) {
      continue;
    }
    const resolved = resolveThinkingOverhead(item, {
      minVisibleChars: minVisible,
    });
    if (resolved !== null) {
      qualifying.push(resolved);
    }
  }
  if (qualifying.length === 0) {
    return {
      sampledTurns: 0,
      highRatioTurns: 0,
      ratio: null,
      tier: null,
      isSustainedHigh: false,
    };
  }

  let highRatioTurns = 0;
  let allSameUnit = true;
  const firstUnit = qualifying[0]!.unit;
  let totalVisible = 0;
  let totalThinking = 0;
  let ratioSum = 0;
  let hasVisibleChars = false;
  let hasEstimatedHidden = false;

  for (const item of qualifying) {
    if (item.unit !== firstUnit) {
      allSameUnit = false;
    }
    if (item.tier === "visible_chars") {
      hasVisibleChars = true;
    } else if (item.tier === "estimated_hidden") {
      hasEstimatedHidden = true;
    }
    totalVisible += item.visibleAmount;
    totalThinking += item.thinkingAmount;
    ratioSum += item.ratio;
    if (item.ratio > threshold) {
      highRatioTurns += 1;
    }
  }

  const ratio = allSameUnit
    ? totalVisible > 0
      ? totalThinking / totalVisible
      : null
    : ratioSum / qualifying.length;
  const tier: ThinkingOverheadTier = hasEstimatedHidden
    ? "estimated_hidden"
    : hasVisibleChars
      ? "visible_chars"
      : "exact";

  return {
    sampledTurns: qualifying.length,
    highRatioTurns,
    ratio,
    tier,
    isSustainedHigh:
      qualifying.length >= 2 && ratio !== null && ratio > threshold,
  };
}

const LoreEntryIdSchema = v.pipe(
  v.string(),
  v.trim(),
  v.minLength(1),
  v.maxLength(120),
);
const LoreEntryIdListSchema = v.pipe(
  v.array(LoreEntryIdSchema),
  v.maxLength(24),
  v.transform((items): string[] => Array.from(new Set(items))),
);

export const ToolRetrievalArmSchema = v.picklist([
  "st_keyword",
  "catalog_read",
  "rewritten_hybrid",
  "catalog_plus_search",
]);

export const SessionSamplingParamsSchema = v.strictObject({
  temperature: v.optional(SamplingTemperatureSchema),
  topP: v.optional(SamplingTopPSchema),
  maxTokens: v.optional(SamplingMaxTokensSchema),
  presencePenalty: v.optional(SamplingPenaltySchema),
  frequencyPenalty: v.optional(SamplingPenaltySchema),
  contextBudgetTokens: v.optional(SamplingContextBudgetTokensSchema),
  reasoningEffort: v.optional(ReasoningEffortSchema),
  thinkingBudgetTokens: v.optional(SamplingThinkingBudgetTokensSchema),
  executionMode: v.optional(ExecutionModeSchema),
  /** Experimental lorebook/memory retrieval arm (`st_keyword` default). */
  toolRetrievalArm: v.optional(ToolRetrievalArmSchema),
  /** Orthogonal flag keeping deterministic ST dynamic keyword injection active during tool arms. */
  toolIncludeStKeywords: v.optional(v.boolean()),
  /** Set `false` to skip automatic post-turn background memory extraction & summary distillation. */
  memoryExtractionEnabled: v.optional(v.boolean()),
  /** Legacy read-only compatibility fields kept so stored DB rows still parse cleanly. */
  semanticLoreEnabled: v.optional(v.boolean()),
  disableSemanticLore: v.optional(v.boolean()),
  antiGodmodding: v.optional(v.boolean()),
  directorsNote: v.optional(v.pipe(v.string(), v.maxLength(2000))),
  pinnedLoreEntryIds: v.optional(LoreEntryIdListSchema),
  mutedLoreEntryIds: v.optional(LoreEntryIdListSchema),
});

export const SessionSamplingParamsPatchSchema = v.strictObject({
  temperature: v.optional(v.nullable(SamplingTemperatureSchema)),
  topP: v.optional(v.nullable(SamplingTopPSchema)),
  maxTokens: v.optional(v.nullable(SamplingMaxTokensSchema)),
  presencePenalty: v.optional(v.nullable(SamplingPenaltySchema)),
  frequencyPenalty: v.optional(v.nullable(SamplingPenaltySchema)),
  contextBudgetTokens: v.optional(
    v.nullable(SamplingContextBudgetTokensSchema),
  ),
  reasoningEffort: v.optional(v.nullable(ReasoningEffortSchema)),
  thinkingBudgetTokens: v.optional(
    v.nullable(SamplingThinkingBudgetTokensSchema),
  ),
  executionMode: v.optional(v.nullable(ExecutionModeSchema)),
  toolRetrievalArm: v.optional(v.nullable(ToolRetrievalArmSchema)),
  toolIncludeStKeywords: v.optional(v.nullable(v.boolean())),
  memoryExtractionEnabled: v.optional(v.boolean()),
  antiGodmodding: v.optional(v.boolean()),
  directorsNote: v.optional(v.pipe(v.string(), v.maxLength(2000))),
  pinnedLoreEntryIds: v.optional(v.nullable(LoreEntryIdListSchema)),
  mutedLoreEntryIds: v.optional(v.nullable(LoreEntryIdListSchema)),
});

/** Internal derived session-level lock stored inside `sessions.sampling_params_json`. */
export const StaticLoreLockSchema = v.strictObject({
  autoEligible: v.boolean(),
  autoLockedBookIds: v.array(
    v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  ),
  thresholdTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  rawTotalTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  modeSignature: v.pipe(v.string(), v.maxLength(2_048)),
  lockedAtMs: v.number(),
});

export const MessageRoleSchema = v.picklist(["system", "user", "assistant"]);

export const EpistemicTypeSchema = v.picklist(["fact", "belief", "lie"]);

export const RetrievedTraceRefKindSchema = v.picklist([
  "lorebook",
  "memory",
  "past_turn",
]);

export const RetrievedTraceRefSchema = v.object({
  kind: RetrievedTraceRefKindSchema,
  id: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  title: v.pipe(v.string(), v.maxLength(160)),
  snippet: v.optional(v.pipe(v.string(), v.maxLength(240))),
  sourceNodeId: v.optional(v.nullable(v.string())),
  epistemicType: v.optional(EpistemicTypeSchema),
  lorebookId: v.optional(v.string()),
});

export const RetrievedNestedToolSchema = v.object({
  toolName: v.pipe(v.string(), v.minLength(1), v.maxLength(64)),
  query: v.pipe(v.string(), v.maxLength(240)),
  hitCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
});

export const RetrievedTraceItemSchema = v.object({
  toolName: v.pipe(v.string(), v.minLength(1), v.maxLength(64)),
  query: v.pipe(v.string(), v.maxLength(240)),
  hitCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  round: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(10)),
  nestedTools: v.optional(
    v.pipe(v.array(RetrievedNestedToolSchema), v.maxLength(8)),
  ),
  refs: v.pipe(v.array(RetrievedTraceRefSchema), v.maxLength(16)),
});

export const ArchivistLookupReasonSchema = v.picklist([
  "ok",
  "skipped_gate",
  "partial_round1",
  "truncated_length",
  "tools_unsupported",
  "timeout",
  "upstream_error",
  "aborted",
]);

export const ArchivistSkipCodeSchema = v.picklist([
  "mode_not_singularity",
  "unsupported_turn_mode",
  "no_remote_provider",
  "no_incremental_assets",
  "short_cold_start",
  "short_reaction_turn",
  "continuation_micro_action",
]);

export const ArchivistDiagSchema = v.object({
  reason: ArchivistLookupReasonSchema,
  skipCode: v.optional(ArchivistSkipCodeSchema),
  sourceSlot: v.optional(ArchivistSourceSlotSchema),
  rounds: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(10)),
  toolCalls: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(64)),
  dossierTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  latencyMs: v.pipe(v.number(), v.integer(), v.minValue(0)),
  cacheHit: v.optional(v.boolean()),
});

const Sha256HexSchema = v.pipe(v.string(), v.regex(/^[0-9a-f]{64}$/));

export const PersistedToolCallSchema = v.object({
  id: v.pipe(v.string(), v.minLength(1), v.maxLength(512)),
  name: v.pipe(v.string(), v.minLength(1), v.maxLength(128)),
  arguments: v.record(v.string(), v.unknown()),
  thoughtSignature: v.optional(v.string()),
});

export const PersistedToolResultSchema = v.object({
  toolCallId: v.pipe(v.string(), v.minLength(1), v.maxLength(512)),
  toolName: v.pipe(v.string(), v.minLength(1), v.maxLength(128)),
  text: v.string(),
  isError: v.optional(v.boolean()),
  entryIds: v.optional(v.array(v.string())),
  timestamp: v.number(),
});

export const PersistedToolExchangeSchema = v.object({
  api: v.string(),
  provider: v.string(),
  model: v.string(),
  timestamp: v.number(),
  toolCalls: v.pipe(v.array(PersistedToolCallSchema), v.maxLength(16)),
  toolResults: v.pipe(v.array(PersistedToolResultSchema), v.maxLength(16)),
});

export const MessageNodeMetadataSchema = v.object({
  thinking: v.optional(v.string()),
  modelId: v.optional(v.string()),
  providerId: v.optional(v.string()),
  promptTokens: v.optional(v.nullable(v.number())),
  cacheReadTokens: v.optional(v.nullable(v.number())),
  cacheWriteTokens: v.optional(v.nullable(v.number())),
  reasoningTokens: v.optional(
    v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0))),
  ),
  wirePrefixHash: v.optional(Sha256HexSchema),
  estimatedPromptTokens: v.optional(v.nullable(v.number())),
  completionTokens: v.optional(v.nullable(v.number())),
  finishReason: v.optional(v.string()),
  emptyReason: v.optional(EmptyCompletionReasonSchema),
  executionMode: v.optional(ExecutionModeSchema),
  sceneBrief: v.optional(v.string()),
  usedPrewarmedBrief: v.optional(v.boolean()),
  retrievedTrace: v.optional(
    v.pipe(v.array(RetrievedTraceItemSchema), v.maxLength(10)),
  ),
  toolExchanges: v.optional(
    v.pipe(v.array(PersistedToolExchangeSchema), v.maxLength(4)),
  ),
  archivistDiag: v.optional(ArchivistDiagSchema),
});

export const MessageNodeDtoSchema = v.object({
  id: v.string(),
  sessionId: v.string(),
  parentId: v.nullable(v.string()),
  role: MessageRoleSchema,
  content: v.string(),
  siblingIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
  siblingCount: v.pipe(v.number(), v.integer(), v.minValue(1)),
  siblingIds: v.array(v.string()),
  greetingIndex: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0))),
  starred: v.boolean(),
  metadata: MessageNodeMetadataSchema,
  episodeSummary: v.nullable(v.string()),
  memoryExtractedAt: v.nullable(v.number()),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const ChekhovStageSchema = v.picklist([
  "planted",
  "simmering",
  "primed",
  "fired",
]);

export const ChekhovGunSchema = v.object({
  id: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
  title: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(160)),
  description: v.optional(v.pipe(v.string(), v.maxLength(500)), ""),
  stage: ChekhovStageSchema,
  plantedAtNodeId: v.optional(v.nullable(v.string()), null),
  updatedAtMs: v.optional(v.pipe(v.number(), v.finite())),
});

export const WorldStateSnapshotSchema = v.object({
  worldTick: v.pipe(v.string(), v.maxLength(1000)),
  tension: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  chekhovGuns: v.pipe(v.array(ChekhovGunSchema), v.maxLength(8)),
  prewarmedBrief: v.nullable(v.pipe(v.string(), v.maxLength(8000))),
  updatedAtMs: v.pipe(v.number(), v.finite()),
});

export const SessionSummaryDtoSchema = v.object({
  id: v.string(),
  characterId: v.string(),
  personaId: v.nullable(v.string()),
  title: v.string(),
  activeLeafId: v.nullable(v.string()),
  samplingParams: SessionSamplingParamsSchema,
  loopCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  messageCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const SessionDetailDtoSchema = v.object({
  session: SessionSummaryDtoSchema,
  ancestry: v.array(MessageNodeDtoSchema),
  activeWorldSnapshot: v.nullable(WorldStateSnapshotSchema),
  sleepPending: v.boolean(),
  serverNowMs: v.number(),
});

export const DeleteMessageNodeResponseSchema = v.object({
  session: SessionSummaryDtoSchema,
  ancestry: v.array(MessageNodeDtoSchema),
  deletedNodeIds: v.array(v.string()),
  serverNowMs: v.number(),
});

export const CreateSessionInputSchema = v.object({
  characterId: v.pipe(v.string(), v.minLength(1)),
  personaId: v.optional(v.nullable(v.string())),
  title: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160))),
  greetingIndex: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)), 0),
  samplingParams: v.optional(SessionSamplingParamsSchema),
});

export const UpdateSessionInputSchema = v.pipe(
  v.strictObject({
    title: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(160)),
    ),
    personaId: v.optional(v.nullable(v.string())),
    samplingParams: v.optional(SessionSamplingParamsPatchSchema),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const SelectBranchInputSchema = v.object({
  nodeId: v.pipe(v.string(), v.minLength(1)),
});

export const SwitchGreetingInputSchema = v.object({
  greetingIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
});

export const EditMessageNodeInputSchema = v.object({
  content: v.pipe(v.string(), v.minLength(1), v.maxLength(100_000)),
  expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
});

export const StarMessageNodeInputSchema = v.object({
  starred: v.boolean(),
});

export const ForkSessionInputSchema = v.object({
  fromNodeId: v.pipe(v.string(), v.minLength(1)),
  title: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160))),
});

export const LoopForkSessionInputSchema = v.object({
  fromNodeId: v.pipe(v.string(), v.minLength(1)),
  title: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(160))),
});

export const SendTurnInputSchema = v.object({
  content: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(100_000)),
  parentNodeId: v.optional(v.nullable(v.string())),
  directorsNote: v.optional(v.pipe(v.string(), v.maxLength(2000))),
  rollbackOnPreChunkFailure: v.optional(v.boolean()),
});

export const SwipeTurnInputSchema = v.object({
  targetNodeId: v.optional(v.string()),
  directorsNote: v.optional(v.pipe(v.string(), v.maxLength(2000))),
});

export const ContinueTurnInputSchema = v.object({
  targetNodeId: v.optional(v.string()),
  directorsNote: v.optional(v.pipe(v.string(), v.maxLength(2000))),
});

export const ImpersonateInputSchema = v.object({
  draftHint: v.optional(v.pipe(v.string(), v.maxLength(1000)), ""),
});

export const StopTurnInputSchema = v.strictObject({
  turnId: v.optional(
    v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(128)),
  ),
});

export const LorebookEntryDtoSchema = v.object({
  id: v.string(),
  lorebookId: v.string(),
  uid: v.string(),
  name: v.string(),
  keys: v.array(v.string()),
  secondaryKeys: v.array(v.string()),
  content: v.string(),
  enabled: v.boolean(),
  constant: v.boolean(),
  selective: v.boolean(),
  selectiveLogic: SelectiveLogicSchema,
  useRegex: v.boolean(),
  caseSensitive: v.boolean(),
  matchWholeWords: v.boolean(),
  preventRecursion: v.boolean(),
  excludeRecursion: v.boolean(),
  insertionOrder: v.number(),
  position: v.string(),
  depth: v.nullable(LorebookEntryDepthSchema),
  sticky: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const LorebookSourceKindSchema = v.picklist([
  "manual",
  "embedded",
  "imported",
]);

export const LorebookStaticPrefixModeSchema = v.picklist([
  "auto",
  "always",
  "never",
]);

export const LorebookReindexResponseSchema = v.object({
  total: v.pipe(v.number(), v.integer(), v.minValue(0)),
  embedded: v.pipe(v.number(), v.integer(), v.minValue(0)),
  skipped: v.pipe(v.number(), v.integer(), v.minValue(0)),
  failed: v.pipe(v.number(), v.integer(), v.minValue(0)),
  model: v.nullable(v.string()),
  serverNowMs: v.number(),
});

export const LorebookIndexJobKindSchema = v.picklist(["vector", "enrich"]);
export const LorebookIndexJobTriggerSchema = v.picklist([
  "manual",
  "import",
  "background",
]);
export const LorebookIndexJobPhaseSchema = v.picklist([
  "queued",
  "enriching",
  "embedding",
  "completed",
  "failed",
]);

export const LorebookIndexJobStatusSchema = v.object({
  jobId: v.pipe(v.number(), v.integer(), v.minValue(1)),
  lorebookId: v.string(),
  bookName: v.string(),
  kind: LorebookIndexJobKindSchema,
  trigger: LorebookIndexJobTriggerSchema,
  phase: LorebookIndexJobPhaseSchema,
  done: v.pipe(v.number(), v.integer(), v.minValue(0)),
  total: v.pipe(v.number(), v.integer(), v.minValue(0)),
  currentTitle: v.nullable(v.string()),
  enriched: v.pipe(v.number(), v.integer(), v.minValue(0)),
  embedded: v.pipe(v.number(), v.integer(), v.minValue(0)),
  reused: v.pipe(v.number(), v.integer(), v.minValue(0)),
  failed: v.pipe(v.number(), v.integer(), v.minValue(0)),
  hasEmbeddingModel: v.boolean(),
  errorCode: v.nullable(v.string()),
  startedAtMs: v.number(),
  updatedAtMs: v.number(),
  finishedAtMs: v.nullable(v.number()),
});

export const LorebookIndexStatusResponseSchema = v.object({
  jobs: v.array(LorebookIndexJobStatusSchema),
  serverNowMs: v.number(),
});

export const LorebookDtoSchema = v.object({
  id: v.string(),
  name: v.string(),
  description: v.string(),
  characterId: v.nullable(v.string()),
  sourceKind: LorebookSourceKindSchema,
  scanDepth: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
  tokenBudget: v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(32_768)),
  recursiveScanning: v.boolean(),
  enabled: v.boolean(),
  staticPrefixMode: v.optional(LorebookStaticPrefixModeSchema),
  entries: v.array(LorebookEntryDtoSchema),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const CreateLorebookInputSchema = v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  description: v.optional(v.string(), ""),
  characterId: v.optional(v.nullable(v.string()), null),
  scanDepth: v.optional(
    v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
    8,
  ),
  tokenBudget: v.optional(
    v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(32_768)),
    1024,
  ),
  recursiveScanning: v.optional(v.boolean(), true),
  enabled: v.optional(v.boolean(), true),
  staticPrefixMode: v.optional(LorebookStaticPrefixModeSchema),
});

export const UpdateLorebookInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
    ),
    description: v.optional(v.string()),
    characterId: v.optional(
      v.nullable(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120))),
    ),
    scanDepth: v.optional(
      v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
    ),
    tokenBudget: v.optional(
      v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(32_768)),
    ),
    recursiveScanning: v.optional(v.boolean()),
    enabled: v.optional(v.boolean()),
    staticPrefixMode: v.optional(LorebookStaticPrefixModeSchema),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const CreateLorebookEntryInputSchema = v.object({
  name: v.optional(v.pipe(v.string(), v.maxLength(200)), ""),
  keys: v.optional(
    v.pipe(v.array(v.pipe(v.string(), v.maxLength(500))), v.maxLength(100)),
    [],
  ),
  secondaryKeys: v.optional(
    v.pipe(v.array(v.pipe(v.string(), v.maxLength(500))), v.maxLength(100)),
    [],
  ),
  content: v.pipe(v.string(), v.minLength(1), v.maxLength(100_000)),
  enabled: v.optional(v.boolean(), true),
  constant: v.optional(v.boolean(), false),
  selective: v.optional(v.boolean(), false),
  selectiveLogic: v.optional(SelectiveLogicSchema, 0),
  useRegex: v.optional(v.boolean(), false),
  caseSensitive: v.optional(v.boolean(), false),
  matchWholeWords: v.optional(v.boolean(), false),
  preventRecursion: v.optional(v.boolean(), false),
  excludeRecursion: v.optional(v.boolean(), false),
  insertionOrder: v.optional(v.number(), 100),
  position: v.optional(v.string(), "before_char"),
  depth: v.optional(v.nullable(LorebookEntryDepthSchema), null),
  sticky: v.optional(
    v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100)),
    0,
  ),
});

export const UpdateLorebookEntryInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(v.pipe(v.string(), v.maxLength(200))),
    keys: v.optional(
      v.pipe(v.array(v.pipe(v.string(), v.maxLength(500))), v.maxLength(100)),
    ),
    secondaryKeys: v.optional(
      v.pipe(v.array(v.pipe(v.string(), v.maxLength(500))), v.maxLength(100)),
    ),
    content: v.optional(
      v.pipe(v.string(), v.minLength(1), v.maxLength(100_000)),
    ),
    enabled: v.optional(v.boolean()),
    constant: v.optional(v.boolean()),
    selective: v.optional(v.boolean()),
    selectiveLogic: v.optional(SelectiveLogicSchema),
    useRegex: v.optional(v.boolean()),
    caseSensitive: v.optional(v.boolean()),
    matchWholeWords: v.optional(v.boolean()),
    preventRecursion: v.optional(v.boolean()),
    excludeRecursion: v.optional(v.boolean()),
    insertionOrder: v.optional(v.number()),
    position: v.optional(v.string()),
    depth: v.optional(v.nullable(LorebookEntryDepthSchema)),
    sticky: v.optional(
      v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100)),
    ),
  }),
  v.check(
    (val) => Object.values(val).some((value) => value !== undefined),
    "At least one updatable field must be provided.",
  ),
);

export const MemoryCategorySchema = v.picklist([
  "episodic",
  "fact",
  "relationship",
  "world_state",
]);

export const MemoryHolderSchema = v.picklist(["*", "user", "char"]);

export const MemoryHoldersSchema = v.pipe(
  v.array(MemoryHolderSchema),
  v.minLength(1),
  v.maxLength(3),
  v.transform(
    (items): Array<v.InferOutput<typeof MemoryHolderSchema>> =>
      Array.from(new Set(items)),
  ),
);

function createDefaultMemoryHolders(): Array<
  v.InferOutput<typeof MemoryHolderSchema>
> {
  return ["*"];
}

export const MemoryItemDtoSchema = v.object({
  id: v.string(),
  sessionId: v.nullable(v.string()),
  characterId: v.string(),
  sourceNodeId: v.nullable(v.string()),
  isGlobal: v.boolean(),
  category: MemoryCategorySchema,
  content: v.string(),
  salience: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  epistemicType: v.optional(EpistemicTypeSchema, "fact"),
  holders: v.optional(MemoryHoldersSchema, createDefaultMemoryHolders),
  isLoopCarryover: v.optional(v.boolean(), false),
  isSuperseded: v.optional(v.boolean()),
  embeddingModel: v.nullable(v.string()),
  embeddingDim: v.nullable(v.number()),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
});

export const CreateMemoryInputSchema = v.object({
  content: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(2000)),
  category: v.optional(MemoryCategorySchema, "fact"),
  salience: v.optional(
    v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    0.7,
  ),
  sourceNodeId: v.optional(v.nullable(v.string())),
  isGlobal: v.optional(v.boolean(), false),
  epistemicType: v.optional(EpistemicTypeSchema, "fact"),
  holders: v.optional(MemoryHoldersSchema, createDefaultMemoryHolders),
  isLoopCarryover: v.optional(v.boolean(), false),
});

export const UpdateMemoryInputSchema = v.pipe(
  v.strictObject({
    content: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(2000)),
    ),
    category: v.optional(MemoryCategorySchema),
    salience: v.optional(
      v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    ),
    isGlobal: v.optional(v.boolean()),
    epistemicType: v.optional(EpistemicTypeSchema),
    holders: v.optional(MemoryHoldersSchema),
    isLoopCarryover: v.optional(v.boolean()),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const SessionMemoriesResponseSchema = v.object({
  memories: v.array(MemoryItemDtoSchema),
  pendingExtractionCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  serverNowMs: v.number(),
});

export const MemoryReindexResponseSchema = v.object({
  reindexedCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  totalCount: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  batchCount: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  retriedBatches: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  embeddingModel: v.nullable(v.string()),
  embeddingDim: v.nullable(v.number()),
  vectorBackend: v.picklist(["sqlite-vec", "fts5-fallback"]),
  serverNowMs: v.number(),
});

function hasUniqueBlockIdentifiers(
  blocks: ReadonlyArray<{ readonly identifier: string }>,
): boolean {
  const seen = new Set<string>();
  for (const block of blocks) {
    if (seen.has(block.identifier)) {
      return false;
    }
    seen.add(block.identifier);
  }
  return true;
}

export const PromptBlockDtoSchema = v.object({
  id: v.string(),
  presetId: v.string(),
  identifier: v.string(),
  name: v.string(),
  role: MessageRoleSchema,
  content: v.string(),
  enabled: v.boolean(),
  sortOrder: v.pipe(v.number(), v.integer()),
});

export const PromptPresetDtoSchema = v.object({
  id: v.string(),
  name: v.string(),
  isDefault: v.boolean(),
  antiGodmoddingDefault: v.boolean(),
  version: v.pipe(v.number(), v.integer(), v.minValue(1)),
  createdAtMs: v.number(),
  updatedAtMs: v.number(),
  blocks: v.array(PromptBlockDtoSchema),
});

export const PromptPresetsResponseSchema = v.object({
  presets: v.array(PromptPresetDtoSchema),
  serverNowMs: v.number(),
});

export const PromptBlockInputSchema = v.strictObject({
  id: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80))),
  identifier: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  role: v.optional(MessageRoleSchema, "system"),
  content: v.optional(v.pipe(v.string(), v.maxLength(100_000)), ""),
  enabled: v.optional(v.boolean(), true),
  sortOrder: v.pipe(
    v.number(),
    v.integer(),
    v.minValue(-10_000),
    v.maxValue(100_000),
  ),
});

export const CreatePromptPresetInputSchema = v.object({
  name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  isDefault: v.optional(v.boolean(), false),
  antiGodmoddingDefault: v.optional(v.boolean(), true),
  blocks: v.optional(
    v.pipe(
      v.array(PromptBlockInputSchema),
      v.minLength(1),
      v.maxLength(64),
      v.check(
        (blocks) => hasUniqueBlockIdentifiers(blocks),
        "Prompt block identifiers must be unique within a preset.",
      ),
    ),
  ),
});

export const UpdatePromptPresetInputSchema = v.pipe(
  v.strictObject({
    name: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
    ),
    isDefault: v.optional(v.boolean()),
    antiGodmoddingDefault: v.optional(v.boolean()),
    expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  }),
  v.check(
    (val) =>
      Object.entries(val).some(
        ([k, value]) => k !== "expectedVersion" && value !== undefined,
      ),
    "At least one updatable field must be provided.",
  ),
);

export const ReplacePromptBlocksInputSchema = v.strictObject({
  blocks: v.pipe(
    v.array(PromptBlockInputSchema),
    v.minLength(1),
    v.maxLength(64),
    v.check(
      (blocks) => hasUniqueBlockIdentifiers(blocks),
      "Prompt block identifiers must be unique within a preset.",
    ),
  ),
  expectedVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
});

export const SessionExportFormatSchema = v.picklist(["json", "jsonl"]);

export const SessionExportJsonSchema = v.object({
  format: v.literal("parallax-session-tree-v1"),
  exportedAtMs: v.number(),
  session: SessionSummaryDtoSchema,
  character: v.nullable(
    v.object({
      id: v.string(),
      name: v.string(),
    }),
  ),
  persona: v.nullable(
    v.object({
      id: v.string(),
      name: v.string(),
    }),
  ),
  activeAncestryIds: v.array(v.string()),
  nodes: v.array(MessageNodeDtoSchema),
});

export const SessionExportJsonlMetaSchema = v.object({
  type: v.literal("meta"),
  format: v.literal("parallax-session-branch-v1"),
  exportedAtMs: v.number(),
  sessionId: v.string(),
  title: v.string(),
  character_name: v.string(),
  user_name: v.string(),
  activeLeafId: v.nullable(v.string()),
  messageCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
});

export const SessionExportJsonlMessageSchema = v.object({
  type: v.literal("message"),
  id: v.string(),
  parentId: v.nullable(v.string()),
  role: MessageRoleSchema,
  name: v.string(),
  is_user: v.boolean(),
  is_system: v.boolean(),
  mes: v.string(),
  content: v.string(),
  send_date: v.number(),
  greetingIndex: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0))),
  starred: v.boolean(),
  metadata: MessageNodeMetadataSchema,
  episodeSummary: v.nullable(v.string()),
});

export const PromptInspectorSectionSchema = v.object({
  id: v.string(),
  label: v.string(),
  tier: v.picklist(["core", "knowledge", "history", "tail"]),
  role: v.picklist(["system", "user", "assistant"]),
  tokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  included: v.boolean(),
  truncated: v.boolean(),
  reason: v.nullable(v.string()),
  preview: v.string(),
});

export const WirePrefixSnapshotSummarySchema = v.object({
  hash: Sha256HexSchema,
  charLength: v.pipe(v.number(), v.integer(), v.minValue(0)),
  truncated: v.boolean(),
  recordedAtMs: v.number(),
  mode: v.picklist(["turn", "swipe", "continue", "impersonate"]),
  modelId: v.string(),
  providerId: v.string(),
});

export const WirePrefixDiagnosticsSchema = v.object({
  latest: WirePrefixSnapshotSummarySchema,
  previous: v.nullable(WirePrefixSnapshotSummarySchema),
  matched: v.nullable(v.boolean()),
  firstDiffOffset: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0))),
  previousExcerpt: v.nullable(v.string()),
  latestExcerpt: v.nullable(v.string()),
  comparisonTruncated: v.boolean(),
});

export const PromptInspectorPayloadSchema = v.object({
  sessionId: v.string(),
  activeLeafId: v.nullable(v.string()),
  budgetTokens: v.pipe(v.number(), v.integer(), v.minValue(1)),
  usedTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  remainingTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  calibrationFactor: v.pipe(v.number(), v.finite(), v.minValue(0.1)),
  antiGodmoddingEnabled: v.boolean(),
  directorsNote: v.string(),
  triggeredLorebookIds: v.array(v.string()),
  injectedMemoryIds: v.array(v.string()),
  pinnedLorebookIds: v.optional(v.array(v.string())),
  mutedLorebookIds: v.optional(v.array(v.string())),
  dossierTokens: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  dossierRefs: v.optional(v.array(RetrievedTraceRefSchema)),
  includedEpisodeSummaries: v.pipe(v.number(), v.integer(), v.minValue(0)),
  includedVerbatimTurns: v.pipe(v.number(), v.integer(), v.minValue(0)),
  droppedVerbatimTurns: v.pipe(v.number(), v.integer(), v.minValue(0)),
  mesExampleIncluded: v.boolean(),
  sections: v.array(PromptInspectorSectionSchema),
  compiledSystemPrompt: v.string(),
  staticSystemPrefix: v.optional(v.string()),
  dynamicContext: v.optional(v.string()),
  postHistoryTail: v.optional(v.string()),
  compiledMessages: v.array(
    v.object({
      role: v.picklist(["user", "assistant"]),
      content: v.string(),
      tokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
    }),
  ),
  prefixDiagnostics: v.optional(v.nullable(WirePrefixDiagnosticsSchema)),
  serverNowMs: v.number(),
});

export const BootstrapResponseSchema = v.object({
  version: v.string(),
  devMode: v.boolean(),
  outboundProxyConfigured: v.boolean(),
  providers: v.array(ProviderProfileDtoSchema),
  slots: v.array(ModelSlotBindingDtoSchema),
  effectiveArchivistSlot: v.optional(v.nullable(EffectiveArchivistSlotSchema)),
  characters: v.array(CharacterDtoSchema),
  personas: v.array(UserPersonaDtoSchema),
  sessions: v.array(SessionSummaryDtoSchema),
  serverNowMs: v.number(),
});

export const MediaKindSchema = v.picklist(["image", "video", "audio"]);

export const SseFrameSchema = v.variant("type", [
  v.object({
    type: v.literal("meta"),
    turnId: v.string(),
    userNodeId: v.nullable(v.string()),
    assistantNodeId: v.string(),
    serverNowMs: v.number(),
  }),
  v.object({
    type: v.literal("scene_brief"),
    brief: v.string(),
    prewarmed: v.boolean(),
  }),
  v.object({
    type: v.literal("thinking_delta"),
    delta: v.string(),
  }),
  v.object({
    type: v.literal("delta"),
    delta: v.string(),
  }),
  v.object({
    type: v.literal("tool_call"),
    callId: v.string(),
    toolName: v.string(),
    argsJson: v.string(),
  }),
  v.object({
    type: v.literal("tool_result"),
    callId: v.string(),
    toolName: v.string(),
    summary: v.string(),
  }),
  v.object({
    type: v.literal("done"),
    assistantNodeId: v.string(),
    promptTokens: v.nullable(v.number()),
    completionTokens: v.nullable(v.number()),
    finishReason: v.optional(v.string()),
    emptyReason: v.optional(EmptyCompletionReasonSchema),
    userNodeRolledBack: v.optional(v.boolean()),
    serverNowMs: v.number(),
  }),
  v.object({
    type: v.literal("error"),
    code: v.string(),
    message: v.string(),
    requestId: v.string(),
    userNodeRolledBack: v.optional(v.boolean()),
  }),
]);

export const MemoryGraphNodeSchema = v.object({
  id: v.string(),
  content: v.string(),
  category: MemoryCategorySchema,
  salience: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  sourceNodeId: v.nullable(v.string()),
  isGlobal: v.boolean(),
  createdAtMs: v.number(),
  position3d: Position3dSchema,
});

export const MemoryGraphEdgeSchema = v.object({
  id: v.string(),
  sourceMemoryId: v.string(),
  targetMemoryId: v.string(),
  relation: v.string(),
  weight: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
});

export const MemoryProjectionModeSchema = v.picklist([
  "semantic-pca-3d",
  "topology-3d",
]);

export const MemoryGraphPayloadSchema = v.object({
  sessionId: v.string(),
  projectionMode: MemoryProjectionModeSchema,
  nodes: v.pipe(v.array(MemoryGraphNodeSchema), v.maxLength(300)),
  edges: v.array(MemoryGraphEdgeSchema),
  serverNowMs: v.number(),
});

export type Position3d = v.InferOutput<typeof Position3dSchema>;
export type ApiErrorEnvelope = v.InferOutput<typeof ApiErrorEnvelopeSchema>;
export type HealthResponse = v.InferOutput<typeof HealthResponseSchema>;
export type ModelSlot = v.InferOutput<typeof ModelSlotSchema>;
export type ToolRetrievalArm = v.InferOutput<typeof ToolRetrievalArmSchema>;
export type PersistedToolCall = v.InferOutput<typeof PersistedToolCallSchema>;
export type PersistedToolResult = v.InferOutput<typeof PersistedToolResultSchema>;
export type PersistedToolExchange = v.InferOutput<
  typeof PersistedToolExchangeSchema
>;
export type ArchivistSourceSlot = v.InferOutput<
  typeof ArchivistSourceSlotSchema
>;
export type ArchivistLookupReason = v.InferOutput<
  typeof ArchivistLookupReasonSchema
>;
export type ArchivistSkipCode = v.InferOutput<typeof ArchivistSkipCodeSchema>;
export type ArchivistDiag = v.InferOutput<typeof ArchivistDiagSchema>;
export type EffectiveArchivistSlot = v.InferOutput<
  typeof EffectiveArchivistSlotSchema
>;
export type ProviderKind = v.InferOutput<typeof ProviderKindSchema>;
export type ProbeKind = v.InferOutput<typeof ProbeKindSchema>;
export type ExecutionMode = v.InferOutput<typeof ExecutionModeSchema>;
export type ReasoningEffort = v.InferOutput<typeof ReasoningEffortSchema>;
export type EmptyCompletionReason = v.InferOutput<
  typeof EmptyCompletionReasonSchema
>;
export type ProviderProfileDto = v.InferOutput<typeof ProviderProfileDtoSchema>;
export type CreateProviderInput = v.InferOutput<
  typeof CreateProviderInputSchema
>;
export type UpdateProviderInput = v.InferOutput<
  typeof UpdateProviderInputSchema
>;
export type ModelSlotBindingDto = v.InferOutput<
  typeof ModelSlotBindingDtoSchema
>;
export type UpdateModelSlotInput = v.InferOutput<
  typeof UpdateModelSlotInputSchema
>;
export type ProbeProviderInput = v.InferOutput<typeof ProbeProviderInputSchema>;
export type ProbeProviderResponse = v.InferOutput<
  typeof ProbeProviderResponseSchema
>;
export type SelectiveLogic = v.InferOutput<typeof SelectiveLogicSchema>;
export type EmbeddedBookEntry = v.InferOutput<typeof EmbeddedBookEntrySchema>;
export type EmbeddedCharacterBook = v.InferOutput<
  typeof EmbeddedCharacterBookSchema
>;
export type CharacterSpecVersion = v.InferOutput<
  typeof CharacterSpecVersionSchema
>;
export type CharacterDto = v.InferOutput<typeof CharacterDtoSchema>;
export type CreateCharacterInput = v.InferOutput<
  typeof CreateCharacterInputSchema
>;
export type UpdateCharacterInput = v.InferOutput<
  typeof UpdateCharacterInputSchema
>;
export type UserPersonaDto = v.InferOutput<typeof UserPersonaDtoSchema>;
export type CreatePersonaInput = v.InferOutput<typeof CreatePersonaInputSchema>;
export type UpdatePersonaInput = v.InferOutput<typeof UpdatePersonaInputSchema>;
export type SessionSamplingParams = v.InferOutput<
  typeof SessionSamplingParamsSchema
>;
export type SessionSamplingParamsPatch = v.InferOutput<
  typeof SessionSamplingParamsPatchSchema
>;
export type StaticLoreLock = v.InferOutput<typeof StaticLoreLockSchema>;
export type MessageRole = v.InferOutput<typeof MessageRoleSchema>;
export type RetrievedTraceRefKind = v.InferOutput<
  typeof RetrievedTraceRefKindSchema
>;
export type RetrievedTraceRef = v.InferOutput<typeof RetrievedTraceRefSchema>;
export type RetrievedNestedTool = v.InferOutput<
  typeof RetrievedNestedToolSchema
>;
export type RetrievedTraceItem = v.InferOutput<typeof RetrievedTraceItemSchema>;
export type MessageNodeMetadata = v.InferOutput<
  typeof MessageNodeMetadataSchema
>;
export type MessageNodeDto = v.InferOutput<typeof MessageNodeDtoSchema>;
export type ChekhovStage = v.InferOutput<typeof ChekhovStageSchema>;
export type ChekhovGun = v.InferOutput<typeof ChekhovGunSchema>;
export type WorldStateSnapshot = v.InferOutput<typeof WorldStateSnapshotSchema>;
export type SessionSummaryDto = v.InferOutput<typeof SessionSummaryDtoSchema>;
export type SessionDetailDto = v.InferOutput<typeof SessionDetailDtoSchema>;
export type DeleteMessageNodeResponse = v.InferOutput<
  typeof DeleteMessageNodeResponseSchema
>;
export type CreateSessionInput = v.InferOutput<typeof CreateSessionInputSchema>;
export type UpdateSessionInput = v.InferOutput<typeof UpdateSessionInputSchema>;
export type SelectBranchInput = v.InferOutput<typeof SelectBranchInputSchema>;
export type SwitchGreetingInput = v.InferOutput<
  typeof SwitchGreetingInputSchema
>;
export type EditMessageNodeInput = v.InferOutput<
  typeof EditMessageNodeInputSchema
>;
export type StarMessageNodeInput = v.InferOutput<
  typeof StarMessageNodeInputSchema
>;
export type ForkSessionInput = v.InferOutput<typeof ForkSessionInputSchema>;
export type LoopForkSessionInput = v.InferOutput<
  typeof LoopForkSessionInputSchema
>;
export type SendTurnInput = v.InferOutput<typeof SendTurnInputSchema>;
export type SwipeTurnInput = v.InferOutput<typeof SwipeTurnInputSchema>;
export type ContinueTurnInput = v.InferOutput<typeof ContinueTurnInputSchema>;
export type ImpersonateInput = v.InferOutput<typeof ImpersonateInputSchema>;
export type StopTurnInput = v.InferOutput<typeof StopTurnInputSchema>;
export type LorebookSourceKind = v.InferOutput<typeof LorebookSourceKindSchema>;
export type LorebookStaticPrefixMode = v.InferOutput<
  typeof LorebookStaticPrefixModeSchema
>;
export type LorebookReindexResponse = v.InferOutput<
  typeof LorebookReindexResponseSchema
>;
export type LorebookIndexJobKind = v.InferOutput<
  typeof LorebookIndexJobKindSchema
>;
export type LorebookIndexJobTrigger = v.InferOutput<
  typeof LorebookIndexJobTriggerSchema
>;
export type LorebookIndexJobPhase = v.InferOutput<
  typeof LorebookIndexJobPhaseSchema
>;
export type LorebookIndexJobStatus = v.InferOutput<
  typeof LorebookIndexJobStatusSchema
>;
export type LorebookIndexStatusResponse = v.InferOutput<
  typeof LorebookIndexStatusResponseSchema
>;
export type LorebookEntryDto = v.InferOutput<typeof LorebookEntryDtoSchema>;
export type LorebookDto = v.InferOutput<typeof LorebookDtoSchema>;
export type CreateLorebookInput = v.InferOutput<
  typeof CreateLorebookInputSchema
>;
export type UpdateLorebookInput = v.InferOutput<
  typeof UpdateLorebookInputSchema
>;
export type CreateLorebookEntryInput = v.InferOutput<
  typeof CreateLorebookEntryInputSchema
>;
export type UpdateLorebookEntryInput = v.InferOutput<
  typeof UpdateLorebookEntryInputSchema
>;
export type EpistemicType = v.InferOutput<typeof EpistemicTypeSchema>;
export type MemoryHolder = v.InferOutput<typeof MemoryHolderSchema>;
export type MemoryItemDto = v.InferOutput<typeof MemoryItemDtoSchema>;
export type CreateMemoryInput = v.InferOutput<typeof CreateMemoryInputSchema>;
export type CreateMemoryRawInput = v.InferInput<typeof CreateMemoryInputSchema>;
export type UpdateMemoryInput = v.InferOutput<typeof UpdateMemoryInputSchema>;
export type SessionMemoriesResponse = v.InferOutput<
  typeof SessionMemoriesResponseSchema
>;
export type MemoryReindexResponse = v.InferOutput<
  typeof MemoryReindexResponseSchema
>;
export type PromptBlockDto = v.InferOutput<typeof PromptBlockDtoSchema>;
export type PromptPresetDto = v.InferOutput<typeof PromptPresetDtoSchema>;
export type PromptPresetsResponse = v.InferOutput<
  typeof PromptPresetsResponseSchema
>;
export type PromptBlockInput = v.InferOutput<typeof PromptBlockInputSchema>;
export type CreatePromptPresetInput = v.InferOutput<
  typeof CreatePromptPresetInputSchema
>;
export type UpdatePromptPresetInput = v.InferOutput<
  typeof UpdatePromptPresetInputSchema
>;
export type ReplacePromptBlocksInput = v.InferOutput<
  typeof ReplacePromptBlocksInputSchema
>;
export type SessionExportFormat = v.InferOutput<
  typeof SessionExportFormatSchema
>;
export type SessionExportJson = v.InferOutput<typeof SessionExportJsonSchema>;
export type SessionExportJsonlMeta = v.InferOutput<
  typeof SessionExportJsonlMetaSchema
>;
export type SessionExportJsonlMessage = v.InferOutput<
  typeof SessionExportJsonlMessageSchema
>;
export type PromptInspectorSection = v.InferOutput<
  typeof PromptInspectorSectionSchema
>;
export type WirePrefixSnapshotSummary = v.InferOutput<
  typeof WirePrefixSnapshotSummarySchema
>;
export type WirePrefixDiagnostics = v.InferOutput<
  typeof WirePrefixDiagnosticsSchema
>;
export type PromptInspectorPayload = v.InferOutput<
  typeof PromptInspectorPayloadSchema
>;
export type BootstrapResponse = v.InferOutput<typeof BootstrapResponseSchema>;
export type MediaKind = v.InferOutput<typeof MediaKindSchema>;
export type SseFrame = v.InferOutput<typeof SseFrameSchema>;
export type MemoryCategory = v.InferOutput<typeof MemoryCategorySchema>;
export type MemoryGraphNode = v.InferOutput<typeof MemoryGraphNodeSchema>;
export type MemoryGraphEdge = v.InferOutput<typeof MemoryGraphEdgeSchema>;
export type MemoryProjectionMode = v.InferOutput<
  typeof MemoryProjectionModeSchema
>;
export type MemoryGraphPayload = v.InferOutput<typeof MemoryGraphPayloadSchema>;
