import type {
  CharacterDto,
  MessageNodeDto,
  PromptBlockDto,
  PromptInspectorPayload,
  RetrievedTraceRef,
  SessionSummaryDto,
  UserPersonaDto,
} from "@parallax/shared";
import {
  SEPARATOR_OVERHEAD_TOKENS,
  allocateTier1Blocks,
  collectTier1Candidates,
  computePromptBudget,
  resolvePresetTopology,
} from "./compiler-core-tail.ts";
import {
  allocateHistoryAndExamples,
  buildModeDirective,
  buildPromptInspectorPayload,
  enforceBudgetWithShedding,
  extractAncestryDialogAndSummaries,
} from "./compiler-history.ts";
import {
  type InjectedLoreSnippet,
  type InjectedMemorySnippet,
  allocateKnowledgeTier2,
} from "./compiler-knowledge.ts";
import { expandMacros } from "./macros.ts";
import {
  LORE_SEPARATOR_OVERHEAD_TOKENS,
  formatLoreSnippet,
} from "./tier2-allocator.ts";
import {
  computeCalibrationFactor,
  estimateTokens,
  truncateTextToTokenBudget,
} from "./token-budget.ts";

export { LORE_SEPARATOR_OVERHEAD_TOKENS, formatLoreSnippet };
export type {
  InjectedLoreSnippet,
  InjectedMemorySnippet,
};

export interface PromptCompilerInput {
  readonly session: SessionSummaryDto;
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly ancestry: readonly MessageNodeDto[];
  readonly presetSystemPrompt?: string;
  readonly presetBlocks?: readonly PromptBlockDto[];
  readonly presetAntiGodmoddingDefault?: boolean;
  readonly loreSnippets?: readonly InjectedLoreSnippet[];
  readonly memorySnippets?: readonly InjectedMemorySnippet[];
  readonly directorsNote?: string;
  readonly sceneBrief?: string;
  readonly staticRetrievalBlock?: string;
  readonly objectiveDossier?: string;
  readonly objectiveDossierRefs?: readonly RetrievedTraceRef[];
  readonly reservedDossierTokens?: number;
  readonly mode?: "turn" | "swipe" | "continue" | "impersonate";
  readonly draftHint?: string;
  readonly budgetTokens?: number;
  readonly maxResponseReserveTokens?: number;
  /** Optional known physical `contextWindow` from model catalog used to clamp soft budget. */
  readonly modelContextWindow?: number;
  readonly targetModelId?: string;
}

export interface CompilePromptOutput {
  readonly compiled: {
    readonly systemPrompt: string;
    readonly staticSystemPrefix: string;
    readonly dynamicContext: string;
    readonly postHistoryTail: string;
    readonly history: ReadonlyArray<{
      readonly role: "user" | "assistant";
      readonly content: string;
    }>;
    readonly historySourceNodeIds?: ReadonlyArray<readonly string[]>;
    readonly estimatedPromptTokens: number;
    readonly rawEstimatedPromptTokens: number;
  };
  readonly inspector: PromptInspectorPayload;
  readonly outOfWindowNodeIds: readonly string[];
}

/**
 * Deterministic 3-tier watermark prompt compiler:
 * - Tier 1: System base + Character core + Persona + Plugin system hooks + Sandwich Tail
 *   (Post-History Instructions, Anti-Godmodding guard, Director's Note, Plugin tail hooks)
 * - Tier 2: Triggered Lorebooks + Ancestry-filtered Memories (capped at <= 35% budget)
 * - Tier 3: Leaf-to-root verbatim history (100% `<think>` stripped) + immutable older
 *   Episode Chunk Summaries (`[前情摘要]`) + elastic `mes_example` `<START>` blocks.
 */
export function compilePrompt(input: PromptCompilerInput): CompilePromptOutput {
  const mode = input.mode ?? "turn";
  const charName = input.character.name.trim() || "Assistant";
  const userName = input.persona?.name.trim() || "User";
  const activeLeafId =
    input.session.activeLeafId ?? input.ancestry.at(-1)?.id ?? null;
  const turnSeed = `${input.session.id}:${activeLeafId ?? "root"}:${mode}`;
  const staticSeed = `${input.session.id}:static`;

  const expand = (text: string, subSeed: string): string =>
    expandMacros(text, {
      charName,
      userName,
      seed: `${turnSeed}:${subSeed}`,
    });

  const expandStatic = (text: string, subSeed: string): string =>
    expandMacros(text, {
      charName,
      userName,
      seed: `${staticSeed}:${subSeed}`,
    });

  // 1. Compute effective prompt input budget (default soft budget: 65,536, clamped by known model window)
  const { effectiveBudget } = computePromptBudget({
    budgetTokens: input.budgetTokens,
    maxResponseReserveTokens: input.maxResponseReserveTokens,
    modelContextWindow: input.modelContextWindow,
    samplingParams: input.session.samplingParams,
  });

  // 2. Resolve active preset block topology (`prompt_blocks`) & collect Tier 1 candidates
  const topology = resolvePresetTopology(input.presetBlocks);
  const tier1Candidates = collectTier1Candidates({
    topology,
    session: input.session,
    character: input.character,
    persona: input.persona,
    ancestry: input.ancestry,
    presetSystemPrompt: input.presetSystemPrompt,
    presetAntiGodmoddingDefault: input.presetAntiGodmoddingDefault,
    directorsNote: input.directorsNote,
    sceneBrief: input.sceneBrief,
    staticRetrievalBlock: input.staticRetrievalBlock,
    mode,
    charName,
    userName,
    expand,
    expandStatic,
  });

  // 3. Calibration factor, synthetic mode directive, and pre-extracted ancestry turns & summaries
  const calibrationFactor = computeCalibrationFactor(
    input.ancestry,
    input.targetModelId,
  );
  const { modeDirective, modeDirectiveCost } = buildModeDirective({
    mode,
    draftHint: input.draftHint,
    charName,
    userName,
    expand,
    calibrationFactor,
  });
  const { dialogTurns, allSummaries, minLatestTurnReserve } =
    extractAncestryDialogAndSummaries({
      ancestry: input.ancestry,
      chatHistoryEnabled: topology.chatHistoryEnabled,
      effectiveBudget,
      charName,
      userName,
      expand,
      calibrationFactor,
    });

  // 4. Tier 1 allocation: protect Sandwich Tail first, then Core and custom role blocks
  const tier1 = allocateTier1Blocks({
    candidates: tier1Candidates,
    effectiveBudget,
    initialRemainingBudget: Math.max(0, effectiveBudget - modeDirectiveCost),
    minLatestTurnReserve,
    calibrationFactor,
  });

  // 5. Tier 2 allocation: dual-pool Lorebooks (70% floor) & epistemic Memories (30% floor)
  const tier2 = allocateKnowledgeTier2({
    worldKnowledgeEnabled: topology.worldKnowledgeEnabled,
    effectiveBudget,
    remainingBudget: tier1.remainingBudget,
    minLatestTurnReserve,
    loreSnippets: input.loreSnippets,
    memorySnippets: input.memorySnippets,
    expand,
    expandStatic,
    calibrationFactor,
  });

  // 5b. Objective reference dossier (`dynamicContext` only — never mutates `staticSystemPrefix`)
  const rawObjectiveDossierText = input.objectiveDossier?.trim() ?? "";
  let objectiveDossierText = "";
  let objectiveDossierTokens = 0;
  let objectiveDossierTruncated = false;
  let dossierReservedCost = 0;
  let probeReservedDossierCost = 0;

  if (rawObjectiveDossierText.length > 0) {
    const dossierAllowance = Math.max(
      0,
      tier2.remainingBudget - minLatestTurnReserve - SEPARATOR_OVERHEAD_TOKENS,
    );
    const fullDossierTokens = estimateTokens(
      rawObjectiveDossierText,
      calibrationFactor,
    );
    if (fullDossierTokens <= dossierAllowance) {
      objectiveDossierText = rawObjectiveDossierText;
      objectiveDossierTokens = fullDossierTokens;
      dossierReservedCost = objectiveDossierTokens + SEPARATOR_OVERHEAD_TOKENS;
    } else if (dossierAllowance >= 32) {
      const fitted = truncateTextToTokenBudget(
        rawObjectiveDossierText,
        dossierAllowance,
        calibrationFactor,
      );
      if (fitted.text.length > 0) {
        objectiveDossierText = fitted.text;
        objectiveDossierTokens = fitted.tokens;
        objectiveDossierTruncated = true;
        dossierReservedCost = objectiveDossierTokens + SEPARATOR_OVERHEAD_TOKENS;
      }
    } else {
      objectiveDossierTruncated = true;
    }
  } else if (
    typeof input.reservedDossierTokens === "number" &&
    Number.isFinite(input.reservedDossierTokens) &&
    input.reservedDossierTokens > 0
  ) {
    const dossierAllowance = Math.max(
      0,
      tier2.remainingBudget - minLatestTurnReserve - SEPARATOR_OVERHEAD_TOKENS,
    );
    const requested = Math.floor(input.reservedDossierTokens);
    if (requested <= dossierAllowance) {
      dossierReservedCost = requested + SEPARATOR_OVERHEAD_TOKENS;
      probeReservedDossierCost = dossierReservedCost;
    } else if (dossierAllowance >= 32) {
      dossierReservedCost = dossierAllowance + SEPARATOR_OVERHEAD_TOKENS;
      probeReservedDossierCost = dossierReservedCost;
    }
  }

  // 6. Tier 3 allocation: verbatim history + episode summaries + elastic `mes_example`
  const tier3 = allocateHistoryAndExamples({
    dialogTurns,
    allSummaries,
    presetRoleBlocks: tier1.presetRoleBlocks,
    mesExample: input.character.mesExample,
    modeDirective,
    historyBudget: Math.max(0, tier2.remainingBudget - dossierReservedCost),
    expand,
    calibrationFactor,
  });

  // 7. Assemble cache-stable static/dynamic/tail prompt parts & enforce effective budget
  const finalState = enforceBudgetWithShedding({
    topology,
    coreBlocks: tier1.coreBlocks,
    tailBlocks: tier1.tailBlocks,
    loreBlocks: tier2.loreBlocks,
    memorySections: tier2.memoryBlocks,
    loreFloor: tier2.loreFloor,
    memoryFloor: tier2.memoryFloor,
    memoryHeaderCost: tier2.memoryHeaderCost,
    baseMessages: tier3.baseMessages,
    includedExampleBlocks: tier3.includedExampleBlocks,
    includedSummaries: tier3.includedSummaries,
    summaryBlockText: tier3.summaryBlockText,
    summaryBlockTokens: tier3.summaryBlockTokens,
    objectiveDossierText,
    objectiveDossierTokens,
    objectiveDossierTruncated,
    reservedDossierCost: probeReservedDossierCost,
    includedVerbatimTurns: tier3.includedVerbatimTurns,
    droppedVerbatimTurns: tier3.droppedVerbatimTurns,
    effectiveBudget,
    calibrationFactor,
  });

  // 8. Build structured Prompt Inspector telemetry & compile output
  const { inspector, rawEstimatedPromptTokens } = buildPromptInspectorPayload({
    sessionId: input.session.id,
    activeLeafId,
    effectiveBudget,
    usedTokens: finalState.usedTokens,
    calibrationFactor,
    antiGodmoddingEnabled: tier1Candidates.antiGodmoddingEnabled,
    effectiveDirectorsNote: tier1Candidates.effectiveDirectorsNote,
    coreBlocks: tier1.coreBlocks,
    tailBlocks: tier1.tailBlocks,
    presetRoleBlocks: tier1.presetRoleBlocks,
    loreBlocks: tier2.loreBlocks,
    memorySections: tier2.memoryBlocks,
    rawExampleBlocks: tier3.rawExampleBlocks,
    includedExampleBlocks: tier3.includedExampleBlocks,
    includedSummaries: finalState.includedSummaries,
    summaryBlockText: finalState.summaryBlockText,
    summaryBlockTokens: finalState.summaryBlockTokens,
    rawObjectiveDossierText,
    objectiveDossierText: finalState.objectiveDossierText,
    objectiveDossierTokens: finalState.objectiveDossierTokens,
    objectiveDossierTruncated: finalState.objectiveDossierTruncated,
    objectiveDossierRefs: input.objectiveDossierRefs,
    pinnedLorebookIds: input.session.samplingParams.pinnedLoreEntryIds,
    mutedLorebookIds: input.session.samplingParams.mutedLoreEntryIds,
    includedVerbatimTurns: finalState.includedVerbatimTurns,
    droppedVerbatimTurns: finalState.droppedVerbatimTurns,
    assembled: finalState.assembled,
  });

  const outOfWindowNodeIds = dialogTurns
    .filter((turn) => !finalState.survivingNodeIds.has(turn.id))
    .map((turn) => turn.id);

  const {
    staticSystemPrefix,
    dynamicContext,
    postHistoryTail,
    compiledSystemPrompt,
    compiledMessages,
  } = finalState.assembled;

  return {
    compiled: {
      systemPrompt: compiledSystemPrompt,
      staticSystemPrefix,
      dynamicContext,
      postHistoryTail,
      history: compiledMessages.map(({ role, content }) => ({ role, content })),
      historySourceNodeIds: compiledMessages.map(
        ({ sourceNodeIds }) => sourceNodeIds ?? [],
      ),
      estimatedPromptTokens: finalState.usedTokens,
      rawEstimatedPromptTokens,
    },
    inspector,
    outOfWindowNodeIds,
  };
}
