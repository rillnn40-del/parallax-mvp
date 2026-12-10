import {
  type CharacterDto,
  DEFAULT_CONTEXT_BUDGET_TOKENS,
  type MessageNodeDto,
  type MessageRole,
  type PromptBlockDto,
  type SessionSummaryDto,
  type UserPersonaDto,
} from "@parallax/shared";
import { stripThinkTags } from "../runtime/think-splitter.ts";
import { LORE_SEPARATOR_OVERHEAD_TOKENS } from "./tier2-allocator.ts";
import {
  estimateTokens,
  truncateTextToTokenBudget,
} from "./token-budget.ts";

export const SEPARATOR_OVERHEAD_TOKENS = LORE_SEPARATOR_OVERHEAD_TOKENS;
export const MESSAGE_OVERHEAD_TOKENS = 4;

export type MacroExpander = (text: string, subSeed: string) => string;

export interface SystemBlock {
  readonly id: string;
  readonly label: string;
  readonly tier: "core" | "knowledge" | "history" | "tail";
  readonly role?: MessageRole;
  readonly isStatic?: boolean;
  readonly presetIdentifier?: string;
  content: string;
  tokens: number;
  included: boolean;
  truncated: boolean;
  reason: string | null;
}

export interface PresetRoleMessageBlock {
  readonly id: string;
  readonly label: string;
  readonly tier: "core" | "tail";
  readonly role: "user" | "assistant";
  readonly placement: "pre" | "post";
  content: string;
  tokens: number;
  included: boolean;
  truncated: boolean;
  reason: string | null;
}

export interface CoreCandidate {
  readonly id: string;
  readonly label: string;
  readonly content: string;
  readonly isStatic: boolean;
  readonly presetIdentifier?: string;
}

export interface RoleCandidate {
  readonly id: string;
  readonly label: string;
  readonly role: "user" | "assistant";
  readonly content: string;
}

export interface TailCandidate {
  readonly id: string;
  readonly label: string;
  readonly content: string;
  readonly protectedGuard: boolean;
  readonly presetIdentifier?: string;
}

export interface PromptBudgetSpec {
  readonly totalBudget: number;
  readonly responseReserve: number;
  readonly effectiveBudget: number;
}

export interface PresetTopology {
  readonly hasExplicitPresetBlocks: boolean;
  readonly orderedPresetBlocks: readonly PromptBlockDto[];
  readonly mainSystemBlock: PromptBlockDto | undefined;
  readonly charCoreBlock: PromptBlockDto | undefined;
  readonly sandwichTailBlock: PromptBlockDto | undefined;
  readonly mainSystemEnabled: boolean;
  readonly charCoreEnabled: boolean;
  readonly worldKnowledgeEnabled: boolean;
  readonly chatHistoryEnabled: boolean;
  readonly sandwichTailEnabled: boolean;
  readonly historyIdx: number;
  readonly worldIsPostHistory: boolean;
  readonly staticBoundaryIdx: number;
  readonly effectivePreIdentifiers: readonly string[];
  readonly effectivePostIdentifiers: readonly string[];
}

export interface Tier1Candidates {
  readonly coreCandidates: readonly CoreCandidate[];
  readonly preRoleCandidates: readonly RoleCandidate[];
  readonly postRoleCandidates: readonly RoleCandidate[];
  readonly tailCandidates: readonly TailCandidate[];
  readonly antiGodmoddingEnabled: boolean;
  readonly effectiveDirectorsNote: string;
}

export interface Tier1AllocationResult {
  readonly coreBlocks: SystemBlock[];
  readonly tailBlocks: SystemBlock[];
  readonly presetRoleBlocks: PresetRoleMessageBlock[];
  readonly remainingBudget: number;
}

const BUILTIN_PRESET_IDENTIFIERS = new Set([
  "main_system",
  "character_core",
  "world_knowledge",
  "chat_history",
  "sandwich_tail",
]);

const DEFAULT_FALLBACK_ORDER: readonly string[] = [
  "main_system",
  "character_core",
  "world_knowledge",
  "chat_history",
  "sandwich_tail",
];

function combineDirectorsNotes(
  sessionNote: string | undefined,
  turnNote: string | undefined,
): string {
  const s = sessionNote?.trim() ?? "";
  const t = turnNote?.trim() ?? "";
  if (s.length > 0 && t.length > 0) {
    return s === t ? s : `${s}\n${t}`;
  }
  return s || t;
}

function fitSystemBlock(args: {
  readonly id: string;
  readonly label: string;
  readonly tier: "core" | "tail";
  readonly content: string;
  readonly isStatic?: boolean;
  readonly presetIdentifier?: string;
  readonly blockAllowance: number;
  readonly calibrationFactor: number;
}): { readonly block: SystemBlock; readonly cost: number } {
  const fullTokens = estimateTokens(args.content, args.calibrationFactor);
  const maxForBlock = Math.max(
    0,
    args.blockAllowance - SEPARATOR_OVERHEAD_TOKENS,
  );
  const fitted = truncateTextToTokenBudget(
    args.content,
    maxForBlock,
    args.calibrationFactor,
  );
  const included = fitted.text.length > 0;
  const cost = included ? fitted.tokens + SEPARATOR_OVERHEAD_TOKENS : 0;
  return {
    cost,
    block: {
      id: args.id,
      label: args.label,
      tier: args.tier,
      ...(args.isStatic !== undefined ? { isStatic: args.isStatic } : {}),
      presetIdentifier: args.presetIdentifier,
      content: included ? fitted.text : args.content,
      tokens: included ? fitted.tokens : fullTokens,
      included,
      truncated: fitted.truncated,
      reason: included
        ? fitted.truncated
          ? "truncated_to_budget"
          : null
        : "budget_exceeded",
    },
  };
}

export function computePromptBudget(args: {
  readonly budgetTokens?: number;
  readonly maxResponseReserveTokens?: number;
  readonly modelContextWindow?: number;
  readonly samplingParams: SessionSummaryDto["samplingParams"];
}): PromptBudgetSpec {
  const rawTotalBudget =
    args.budgetTokens ??
    args.samplingParams.contextBudgetTokens ??
    DEFAULT_CONTEXT_BUDGET_TOKENS;
  const clampedTotalBudget =
    args.modelContextWindow !== undefined &&
    Number.isFinite(args.modelContextWindow) &&
    args.modelContextWindow > 0
      ? Math.min(rawTotalBudget, Math.floor(args.modelContextWindow))
      : rawTotalBudget;
  const totalBudget = Math.max(512, Math.floor(clampedTotalBudget));
  const defaultReserve = Math.min(
    args.samplingParams.maxTokens ?? 1024,
    Math.floor(totalBudget * 0.3),
  );
  const responseReserve =
    args.maxResponseReserveTokens !== undefined
      ? Math.max(
          0,
          Math.min(
            Math.floor(args.maxResponseReserveTokens),
            totalBudget - 512,
          ),
        )
      : defaultReserve;
  const effectiveBudget = Math.max(512, totalBudget - responseReserve);
  return { totalBudget, responseReserve, effectiveBudget };
}

export function resolvePresetTopology(
  presetBlocks: readonly PromptBlockDto[] | undefined,
): PresetTopology {
  const hasExplicitPresetBlocks = presetBlocks !== undefined;
  const orderedPresetBlocks: readonly PromptBlockDto[] = hasExplicitPresetBlocks
    ? [...presetBlocks].sort(
        (a, b) => a.sortOrder - b.sortOrder || a.id.localeCompare(b.id),
      )
    : [];
  const blockByIdentifier = new Map<string, PromptBlockDto>();
  for (const block of orderedPresetBlocks) {
    if (!blockByIdentifier.has(block.identifier)) {
      blockByIdentifier.set(block.identifier, block);
    }
  }

  const mainSystemBlock = blockByIdentifier.get("main_system");
  const charCoreBlock = blockByIdentifier.get("character_core");
  const worldKnowledgeBlock = blockByIdentifier.get("world_knowledge");
  const chatHistoryBlock = blockByIdentifier.get("chat_history");
  const sandwichTailBlock = blockByIdentifier.get("sandwich_tail");

  const rawHistoryIdx = orderedPresetBlocks.findIndex(
    (b) => b.identifier === "chat_history",
  );
  const rawSandwichIdx = orderedPresetBlocks.findIndex(
    (b) => b.identifier === "sandwich_tail",
  );
  const historyIdx =
    rawHistoryIdx >= 0
      ? rawHistoryIdx
      : rawSandwichIdx >= 0
        ? rawSandwichIdx
        : orderedPresetBlocks.length;

  const rawWorldIdx = orderedPresetBlocks.findIndex(
    (b) => b.identifier === "world_knowledge",
  );
  const worldIsPostHistory =
    hasExplicitPresetBlocks && rawWorldIdx > historyIdx;
  const staticBoundaryIdx =
    rawWorldIdx >= 0 && rawWorldIdx < historyIdx ? rawWorldIdx : historyIdx;

  const effectivePreIdentifiers = hasExplicitPresetBlocks
    ? orderedPresetBlocks
        .slice(0, historyIdx)
        .filter((b) => b.enabled)
        .map((b) => b.identifier)
    : DEFAULT_FALLBACK_ORDER.slice(0, 3);
  const effectivePostIdentifiers = hasExplicitPresetBlocks
    ? orderedPresetBlocks
        .slice(historyIdx + 1)
        .filter((b) => b.enabled)
        .map((b) => b.identifier)
    : DEFAULT_FALLBACK_ORDER.slice(4);

  return {
    hasExplicitPresetBlocks,
    orderedPresetBlocks,
    mainSystemBlock,
    charCoreBlock,
    sandwichTailBlock,
    mainSystemEnabled: hasExplicitPresetBlocks
      ? Boolean(mainSystemBlock?.enabled)
      : true,
    charCoreEnabled: hasExplicitPresetBlocks
      ? Boolean(charCoreBlock?.enabled)
      : true,
    worldKnowledgeEnabled: hasExplicitPresetBlocks
      ? Boolean(worldKnowledgeBlock?.enabled)
      : true,
    chatHistoryEnabled: hasExplicitPresetBlocks
      ? Boolean(chatHistoryBlock?.enabled)
      : true,
    sandwichTailEnabled: hasExplicitPresetBlocks
      ? Boolean(sandwichTailBlock?.enabled)
      : true,
    historyIdx,
    worldIsPostHistory,
    staticBoundaryIdx,
    effectivePreIdentifiers,
    effectivePostIdentifiers,
  };
}

function appendCharacterCoreCandidates(args: {
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly ancestry: readonly MessageNodeDto[];
  readonly charCoreBlock: PromptBlockDto | undefined;
  readonly charName: string;
  readonly userName: string;
  readonly expandStatic: MacroExpander;
  readonly coreCandidates: CoreCandidate[];
}): void {
  const charParts: string[] = [];
  const desc = args.character.description.trim();
  charParts.push(
    desc.length > 0
      ? `# Character: ${args.charName}\n${args.expandStatic(desc, "char-desc")}`
      : `# Character: ${args.charName}`,
  );
  if (args.character.personality.trim().length > 0) {
    charParts.push(
      `# Personality\n${args.expandStatic(args.character.personality.trim(), "char-personality")}`,
    );
  }
  if (args.character.scenario.trim().length > 0) {
    charParts.push(
      `# Scenario\n${args.expandStatic(args.character.scenario.trim(), "char-scenario")}`,
    );
  }
  if (args.character.systemPrompt.trim().length > 0) {
    charParts.push(
      `# Character Instructions\n${args.expandStatic(args.character.systemPrompt.trim(), "char-sys")}`,
    );
  }
  const charExtra = args.charCoreBlock?.content.trim() ?? "";
  if (charExtra.length > 0 && args.charCoreBlock?.role === "system") {
    charParts.push(args.expandStatic(charExtra, "char-block-extra"));
  }
  args.coreCandidates.push({
    id: "character-core",
    label: "角色设定",
    content: charParts.join("\n\n"),
    isStatic: true,
    presetIdentifier: "character_core",
  });

  if (
    args.persona &&
    (args.persona.name.trim().length > 0 ||
      args.persona.description.trim().length > 0)
  ) {
    const personaDesc = args.persona.description.trim();
    const personaBody =
      personaDesc.length > 0
        ? `${args.userName}: ${args.expandStatic(personaDesc, "persona-desc")}`
        : args.userName;
    args.coreCandidates.push({
      id: "user-persona",
      label: "用户人设",
      content: `# User Persona\n${personaBody}`,
      isStatic: true,
      presetIdentifier: "character_core",
    });
  }

  const ancestrySystemTexts: string[] = [];
  for (const node of args.ancestry) {
    if (node.role === "system") {
      const cleaned = stripThinkTags(node.content);
      if (cleaned.length > 0) {
        ancestrySystemTexts.push(
          args.expandStatic(cleaned, `sys-node:${node.id}`),
        );
      }
    }
  }
  if (ancestrySystemTexts.length > 0) {
    args.coreCandidates.push({
      id: "ancestry-system",
      label: "系统补充",
      content: ancestrySystemTexts.join("\n\n"),
      isStatic: true,
      presetIdentifier: "character_core",
    });
  }
}

function appendCustomPresetBlockCandidates(args: {
  readonly topology: PresetTopology;
  readonly expand: MacroExpander;
  readonly expandStatic: MacroExpander;
  readonly coreCandidates: CoreCandidate[];
  readonly tailCandidates: TailCandidate[];
  readonly preRoleCandidates: RoleCandidate[];
  readonly postRoleCandidates: RoleCandidate[];
}): void {
  const {
    orderedPresetBlocks,
    historyIdx,
    worldIsPostHistory,
    staticBoundaryIdx,
  } = args.topology;

  for (let idx = 0; idx < orderedPresetBlocks.length; idx += 1) {
    const block = orderedPresetBlocks[idx]!;
    if (!block.enabled) {
      continue;
    }
    if (BUILTIN_PRESET_IDENTIFIERS.has(block.identifier)) {
      if (
        block.identifier === "world_knowledge" &&
        block.content.trim().length > 0 &&
        block.role === "system"
      ) {
        const expandedExtra = args.expand(
          block.content.trim(),
          `preset:${block.identifier}`,
        );
        if (expandedExtra.length > 0) {
          if (worldIsPostHistory) {
            args.tailCandidates.push({
              id: "preset-block-world_knowledge",
              label: block.name || "世界书补充指令",
              content: expandedExtra,
              protectedGuard: false,
              presetIdentifier: "world_knowledge",
            });
          } else {
            args.coreCandidates.push({
              id: "preset-block-world_knowledge",
              label: block.name || "世界书补充指令",
              content: expandedExtra,
              isStatic: false,
              presetIdentifier: "world_knowledge",
            });
          }
        }
      }
      continue;
    }

    const rawBody = block.content.trim();
    if (rawBody.length === 0) {
      continue;
    }
    const isPostHistory = idx > historyIdx;
    const isStaticBlock = !isPostHistory && idx < staticBoundaryIdx;

    if (block.role === "system") {
      const expandedBody = isStaticBlock
        ? args.expandStatic(rawBody, `preset:${block.identifier}`)
        : args.expand(rawBody, `preset:${block.identifier}`);
      if (expandedBody.length === 0) {
        continue;
      }
      if (isPostHistory) {
        args.tailCandidates.push({
          id: `preset-block-${block.identifier}`,
          label: block.name || block.identifier,
          content: expandedBody,
          protectedGuard: false,
          presetIdentifier: block.identifier,
        });
      } else {
        args.coreCandidates.push({
          id: `preset-block-${block.identifier}`,
          label: block.name || block.identifier,
          content: expandedBody,
          isStatic: isStaticBlock,
          presetIdentifier: block.identifier,
        });
      }
    } else {
      const expandedBody = args.expand(rawBody, `preset:${block.identifier}`);
      if (expandedBody.length === 0) {
        continue;
      }
      const target = isPostHistory
        ? args.postRoleCandidates
        : args.preRoleCandidates;
      target.push({
        id: `preset-block-${block.identifier}`,
        label: block.name || block.identifier,
        role: block.role,
        content: expandedBody,
      });
    }
  }
}

function appendSandwichTailCandidates(args: {
  readonly character: CharacterDto;
  readonly sandwichTailBlock: PromptBlockDto | undefined;
  readonly charName: string;
  readonly userName: string;
  readonly antiGodmoddingEnabled: boolean;
  readonly effectiveDirectorsNote: string;
  readonly expand: MacroExpander;
  readonly tailCandidates: TailCandidate[];
  readonly postRoleCandidates: RoleCandidate[];
}): void {
  if (args.character.postHistoryInstructions.trim().length > 0) {
    args.tailCandidates.push({
      id: "post-history-instructions",
      label: "后置角色指令",
      content: args.expand(
        args.character.postHistoryInstructions.trim(),
        "post-history",
      ),
      protectedGuard: false,
      presetIdentifier: "sandwich_tail",
    });
  }

  if (args.antiGodmoddingEnabled) {
    args.tailCandidates.push({
      id: "anti-godmodding",
      label: "防代控守卫",
      content: `# Narrative Guardrail\nDo not speak, decide actions, or narrate internal thoughts on behalf of ${args.userName}. Only portray ${args.charName} and the surrounding world.`,
      protectedGuard: true,
      presetIdentifier: "sandwich_tail",
    });
  }

  if (args.effectiveDirectorsNote.length > 0) {
    args.tailCandidates.push({
      id: "directors-note",
      label: "导演指令",
      content: `# Director's Note\n${args.effectiveDirectorsNote}`,
      protectedGuard: true,
      presetIdentifier: "sandwich_tail",
    });
  }

  const tailExtra = args.sandwichTailBlock?.content.trim() ?? "";
  if (tailExtra.length > 0 && args.sandwichTailBlock) {
    const expandedExtra = args.expand(tailExtra, "preset:sandwich_tail");
    if (expandedExtra.length > 0) {
      if (args.sandwichTailBlock.role === "system") {
        args.tailCandidates.push({
          id: "preset-block-sandwich_tail",
          label: args.sandwichTailBlock.name || "尾部补充指令",
          content: expandedExtra,
          protectedGuard: false,
          presetIdentifier: "sandwich_tail",
        });
      } else {
        args.postRoleCandidates.push({
          id: "preset-block-sandwich_tail",
          label: args.sandwichTailBlock.name || "尾部补充指令",
          role: args.sandwichTailBlock.role,
          content: expandedExtra,
        });
      }
    }
  }
}

export function collectTier1Candidates(args: {
  readonly topology: PresetTopology;
  readonly session: SessionSummaryDto;
  readonly character: CharacterDto;
  readonly persona: UserPersonaDto | null;
  readonly ancestry: readonly MessageNodeDto[];
  readonly presetSystemPrompt?: string;
  readonly presetAntiGodmoddingDefault?: boolean;
  readonly directorsNote?: string;
  readonly sceneBrief?: string;
  readonly staticRetrievalBlock?: string;
  readonly mode: "turn" | "swipe" | "continue" | "impersonate";
  readonly charName: string;
  readonly userName: string;
  readonly expand: MacroExpander;
  readonly expandStatic: MacroExpander;
}): Tier1Candidates {
  const { topology } = args;
  const coreCandidates: CoreCandidate[] = [];
  const preRoleCandidates: RoleCandidate[] = [];
  const postRoleCandidates: RoleCandidate[] = [];
  const tailCandidates: TailCandidate[] = [];

  if (topology.mainSystemEnabled) {
    if (topology.hasExplicitPresetBlocks && topology.mainSystemBlock) {
      const explicitText =
        topology.mainSystemBlock.content.trim() ||
        args.presetSystemPrompt?.trim() ||
        "";
      if (explicitText.length > 0) {
        const mainIdx = topology.orderedPresetBlocks.indexOf(
          topology.mainSystemBlock,
        );
        const isPost = mainIdx > topology.historyIdx;
        if (topology.mainSystemBlock.role === "system") {
          if (isPost) {
            tailCandidates.push({
              id: "system-base",
              label: topology.mainSystemBlock.name || "系统基础指令",
              content: args.expand(explicitText, "system-base"),
              protectedGuard: false,
              presetIdentifier: "main_system",
            });
          } else {
            coreCandidates.push({
              id: "system-base",
              label: topology.mainSystemBlock.name || "系统基础指令",
              content: args.expandStatic(explicitText, "system-base"),
              isStatic: true,
              presetIdentifier: "main_system",
            });
          }
        } else {
          const target = isPost ? postRoleCandidates : preRoleCandidates;
          target.push({
            id: "preset-block-main_system",
            label: topology.mainSystemBlock.name || "系统基础指令",
            role: topology.mainSystemBlock.role,
            content: args.expand(explicitText, "system-base"),
          });
        }
      }
    } else {
      const presetBase = args.presetSystemPrompt?.trim() ?? "";
      const systemBaseText =
        presetBase.length > 0
          ? args.expandStatic(presetBase, "system-base")
          : `You are roleplaying as ${args.charName}. Stay strictly in character and write vivid, immersive narrative prose in the language used by ${args.userName}.`;
      coreCandidates.push({
        id: "system-base",
        label: "系统基础指令",
        content: systemBaseText,
        isStatic: true,
        presetIdentifier: "main_system",
      });
    }
  }

  if (topology.charCoreEnabled) {
    appendCharacterCoreCandidates({
      character: args.character,
      persona: args.persona,
      ancestry: args.ancestry,
      charCoreBlock: topology.charCoreBlock,
      charName: args.charName,
      userName: args.userName,
      expandStatic: args.expandStatic,
      coreCandidates,
    });
  }

  appendCustomPresetBlockCandidates({
    topology,
    expand: args.expand,
    expandStatic: args.expandStatic,
    coreCandidates,
    tailCandidates,
    preRoleCandidates,
    postRoleCandidates,
  });

  const rawStaticRetrieval = args.staticRetrievalBlock?.trim() ?? "";
  if (rawStaticRetrieval.length > 0) {
    coreCandidates.push({
      id: "static-retrieval-policy",
      label: "档案检索目录",
      content: rawStaticRetrieval,
      isStatic: true,
    });
  }

  const rawSceneBrief = args.sceneBrief?.trim() ?? "";
  if (rawSceneBrief.length > 0) {
    const expandedSceneBrief = args.expand(rawSceneBrief, "scene-brief");
    if (expandedSceneBrief.length > 0) {
      coreCandidates.push({
        id: "scene-brief",
        label: "场景简报",
        content: `<scene_brief>\n${expandedSceneBrief}\n</scene_brief>`,
        isStatic: false,
      });
    }
  }

  const effectiveAntiGodmoddingPref =
    args.session.samplingParams.antiGodmodding !== undefined
      ? args.session.samplingParams.antiGodmodding
      : (args.presetAntiGodmoddingDefault ?? true);
  const antiGodmoddingEnabled =
    topology.sandwichTailEnabled &&
    effectiveAntiGodmoddingPref &&
    args.mode !== "impersonate";

  const combinedDirectorsRaw = topology.sandwichTailEnabled
    ? combineDirectorsNotes(
        args.session.samplingParams.directorsNote,
        args.directorsNote,
      )
    : "";
  const effectiveDirectorsNote =
    combinedDirectorsRaw.length > 0
      ? args.expand(combinedDirectorsRaw, "directors-note")
      : "";

  if (topology.sandwichTailEnabled) {
    appendSandwichTailCandidates({
      character: args.character,
      sandwichTailBlock: topology.sandwichTailBlock,
      charName: args.charName,
      userName: args.userName,
      antiGodmoddingEnabled,
      effectiveDirectorsNote,
      expand: args.expand,
      tailCandidates,
      postRoleCandidates,
    });
  }

  return {
    coreCandidates,
    preRoleCandidates,
    postRoleCandidates,
    tailCandidates,
    antiGodmoddingEnabled,
    effectiveDirectorsNote,
  };
}

export function allocateTier1Blocks(args: {
  readonly candidates: Tier1Candidates;
  readonly effectiveBudget: number;
  readonly initialRemainingBudget: number;
  readonly minLatestTurnReserve: number;
  readonly calibrationFactor: number;
}): Tier1AllocationResult {
  const {
    candidates,
    effectiveBudget,
    minLatestTurnReserve,
    calibrationFactor,
  } = args;
  let remainingBudget = args.initialRemainingBudget;

  // Reserve a floor for essential core identity (system-base + character-core)
  // so Sandwich Tail cannot starve them under tiny context budgets.
  let essentialCoreNeed = 0;
  let characterCoreNeed = 0;
  for (const candidate of candidates.coreCandidates) {
    if (candidate.id === "system-base" || candidate.id === "character-core") {
      const candidateNeed =
        estimateTokens(candidate.content, calibrationFactor) +
        SEPARATOR_OVERHEAD_TOKENS;
      essentialCoreNeed += candidateNeed;
      if (candidate.id === "character-core") {
        characterCoreNeed = candidateNeed;
      }
    }
  }
  const minCoreReserve = Math.min(
    essentialCoreNeed,
    Math.floor(effectiveBudget * 0.35),
  );
  const minCharacterCoreFloor = Math.min(
    characterCoreNeed,
    Math.floor(minCoreReserve * 0.5),
  );

  // Allocate Sandwich Tail (always protected!)
  const tailBlocks: SystemBlock[] = [];
  let tailAllowance = Math.max(
    0,
    remainingBudget - minLatestTurnReserve - minCoreReserve,
  );
  const directorsNoteCap = Math.max(64, Math.floor(effectiveBudget * 0.25));

  // Reserve space for protected guards (Anti-Godmodding + Director's Note) first
  let protectedGuardNeed = 0;
  for (const candidate of candidates.tailCandidates) {
    if (candidate.protectedGuard) {
      const candidateNeed =
        estimateTokens(candidate.content, calibrationFactor) +
        SEPARATOR_OVERHEAD_TOKENS;
      protectedGuardNeed +=
        candidate.id === "directors-note"
          ? Math.min(candidateNeed, directorsNoteCap)
          : candidateNeed;
    }
  }

  let nonProtectedTailAllowance = Math.max(
    0,
    tailAllowance - protectedGuardNeed,
  );

  for (const candidate of candidates.tailCandidates) {
    const blockAllowance = candidate.protectedGuard
      ? candidate.id === "directors-note"
        ? Math.min(tailAllowance, directorsNoteCap)
        : tailAllowance
      : Math.min(nonProtectedTailAllowance, tailAllowance);
    const { block, cost } = fitSystemBlock({
      id: candidate.id,
      label: candidate.label,
      tier: "tail",
      content: candidate.content,
      presetIdentifier: candidate.presetIdentifier,
      blockAllowance,
      calibrationFactor,
    });
    if (!candidate.protectedGuard) {
      nonProtectedTailAllowance = Math.max(0, nonProtectedTailAllowance - cost);
    }
    tailAllowance = Math.max(0, tailAllowance - cost);
    remainingBudget = Math.max(0, remainingBudget - cost);
    tailBlocks.push(block);
  }

  // Allocate Core blocks
  const coreBlocks: SystemBlock[] = [];
  let coreAllowance = Math.max(0, remainingBudget - minLatestTurnReserve);
  const sceneBriefCap = Math.max(128, Math.floor(effectiveBudget * 0.25));

  for (const candidate of candidates.coreCandidates) {
    const blockAllowance =
      candidate.id === "system-base"
        ? Math.max(0, coreAllowance - minCharacterCoreFloor)
        : candidate.id === "scene-brief"
          ? Math.min(coreAllowance, sceneBriefCap)
          : coreAllowance;
    const { block, cost } = fitSystemBlock({
      id: candidate.id,
      label: candidate.label,
      tier: "core",
      content: candidate.content,
      isStatic: candidate.isStatic,
      presetIdentifier: candidate.presetIdentifier,
      blockAllowance,
      calibrationFactor,
    });
    coreAllowance = Math.max(0, coreAllowance - cost);
    remainingBudget = Math.max(0, remainingBudget - cost);
    coreBlocks.push(block);
  }

  // Allocate custom user/assistant role preset blocks inside remaining Tier 1 allowance
  const presetRoleBlocks: PresetRoleMessageBlock[] = [];
  let roleBlockAllowance = Math.max(0, remainingBudget - minLatestTurnReserve);
  const allocateRoleBlocks = (
    roleCandidates: readonly RoleCandidate[],
    placement: "pre" | "post",
  ) => {
    for (const candidate of roleCandidates) {
      const fullTokens = estimateTokens(candidate.content, calibrationFactor);
      const maxForBlock = Math.max(
        0,
        roleBlockAllowance - MESSAGE_OVERHEAD_TOKENS,
      );
      const fitted = truncateTextToTokenBudget(
        candidate.content,
        maxForBlock,
        calibrationFactor,
      );
      const included = fitted.text.length > 0;
      const cost = included ? fitted.tokens + MESSAGE_OVERHEAD_TOKENS : 0;
      roleBlockAllowance = Math.max(0, roleBlockAllowance - cost);
      remainingBudget = Math.max(0, remainingBudget - cost);
      presetRoleBlocks.push({
        id: candidate.id,
        label: candidate.label,
        tier: placement === "pre" ? "core" : "tail",
        role: candidate.role,
        placement,
        content: included ? fitted.text : candidate.content,
        tokens: included ? fitted.tokens : fullTokens,
        included,
        truncated: fitted.truncated,
        reason: included
          ? fitted.truncated
            ? "truncated_to_budget"
            : null
          : "budget_exceeded",
      });
    }
  };
  allocateRoleBlocks(candidates.preRoleCandidates, "pre");
  allocateRoleBlocks(candidates.postRoleCandidates, "post");

  return {
    coreBlocks,
    tailBlocks,
    presetRoleBlocks,
    remainingBudget,
  };
}
