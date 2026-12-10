import {
  type MessageNodeDto,
  type PromptInspectorPayload,
  PromptInspectorPayloadSchema,
  type PromptInspectorSection,
  type RetrievedTraceRef,
  expandNameMacros,
} from "@parallax/shared";
import * as v from "valibot";
import {
  CONTINUE_DIRECTIVE_MARKER,
  IMPERSONATE_DIRECTIVE_MARKER,
} from "../runtime/faux-stream.ts";
import { stripThinkTags } from "../runtime/think-splitter.ts";
import {
  MESSAGE_OVERHEAD_TOKENS,
  type MacroExpander,
  type PresetRoleMessageBlock,
  type PresetTopology,
  SEPARATOR_OVERHEAD_TOKENS,
  type SystemBlock,
} from "./compiler-core-tail.ts";
import {
  computeCurrentLoreCost,
  computeCurrentMemoryCost,
  findLastIncludedMemory,
  findLowestPriorityIncludedLore,
  pushDynamicKnowledgeParts,
} from "./compiler-knowledge.ts";
import {
  type LoreBlockRecord,
  type MemoryBlockRecord,
  injectAtDepthLoreBlocks,
} from "./tier2-allocator.ts";
import {
  estimateTokens,
  truncateTextToTokenBudget,
} from "./token-budget.ts";

export interface DialogTurn {
  readonly ancestryIndex: number;
  readonly id: string;
  readonly role: "user" | "assistant";
  readonly content: string;
  readonly tokens: number;
}

export interface SummaryCandidate {
  readonly ancestryIndex: number;
  readonly nodeId: string;
  readonly summary: string;
}

export interface CompiledHistoryMessage {
  role: "user" | "assistant";
  content: string;
  tokens: number;
  sourceNodeIds?: string[];
}

export interface HistoryAllocationResult {
  readonly baseMessages: CompiledHistoryMessage[];
  readonly includedSummaries: SummaryCandidate[];
  readonly summaryBlockText: string;
  readonly summaryBlockTokens: number;
  readonly includedVerbatimTurns: number;
  readonly droppedVerbatimTurns: number;
  readonly rawExampleBlocks: readonly string[];
  readonly includedExampleBlocks: string[];
  readonly remainingBudget: number;
}

export interface AssembledPromptParts {
  readonly staticSystemPrefix: string;
  readonly dynamicContext: string;
  readonly postHistoryTail: string;
  readonly compiledSystemPrompt: string;
  readonly compiledMessages: CompiledHistoryMessage[];
}

export interface BudgetSheddingResult {
  readonly assembled: AssembledPromptParts;
  readonly usedTokens: number;
  readonly includedVerbatimTurns: number;
  readonly droppedVerbatimTurns: number;
  readonly includedSummaries: readonly SummaryCandidate[];
  readonly summaryBlockText: string;
  readonly summaryBlockTokens: number;
  readonly objectiveDossierText: string;
  readonly objectiveDossierTokens: number;
  readonly objectiveDossierTruncated: boolean;
  readonly survivingNodeIds: ReadonlySet<string>;
}

const EXAMPLE_HEADER = "# Example Dialogue";
const MAX_SAFETY_ITERATIONS = 512;

/** Periodic hard-cut stride in turns (aligned with `episode_summary` `chunkSize = 8` messages). */
export const HISTORY_HARD_CUT_STRIDE_TURNS = 4;
/** Periodic hard-cut stride in dialog messages (`4` turns × `2` messages). */
export const HISTORY_HARD_CUT_STRIDE_MESSAGES =
  HISTORY_HARD_CUT_STRIDE_TURNS * 2;
/** Minimum recent dialog messages retained whenever extra chunk-aligned shedding runs. */
export const HISTORY_HARD_CUT_MIN_RETAINED_MESSAGES = 6;

/**
 * Pure root-anchored periodic hard-cut helper.
 * When verbatim history overflows (`minDropToFit > 0`), rounds the drop count UP
 * to a whole multiple of `strideMessages` (default `8`) so adjacent non-cut turns
 * keep a byte-identical `compiledMessages` prefix for implicit KV caching and swap
 * out in lockstep with `episode_summary` chunks. Falls back to exact `minDropToFit`
 * when rounding up would leave fewer than `minRetainedMessages` (default `6`), and
 * NEVER drops the trailing latest message (`dropCount <= totalMessages - 1`).
 */
export function computeChunkedHistoryDropCount(params: {
  readonly totalMessages: number;
  readonly minDropToFit: number;
  readonly strideMessages?: number;
  readonly minRetainedMessages?: number;
}): number {
  const total = Number.isFinite(params.totalMessages)
    ? Math.max(0, Math.floor(params.totalMessages))
    : 0;
  if (total <= 1) {
    return 0;
  }
  const maxSafeDrop = total - 1;
  const requiredDrop = Number.isFinite(params.minDropToFit)
    ? Math.max(0, Math.min(maxSafeDrop, Math.floor(params.minDropToFit)))
    : 0;
  if (requiredDrop === 0) {
    return 0;
  }
  const stride =
    params.strideMessages !== undefined && Number.isFinite(params.strideMessages)
      ? Math.max(1, Math.floor(params.strideMessages))
      : HISTORY_HARD_CUT_STRIDE_MESSAGES;
  const minRetained =
    params.minRetainedMessages !== undefined &&
    Number.isFinite(params.minRetainedMessages)
      ? Math.max(1, Math.floor(params.minRetainedMessages))
      : HISTORY_HARD_CUT_MIN_RETAINED_MESSAGES;
  const chunkedDrop = Math.ceil(requiredDrop / stride) * stride;
  const maxChunkedDrop = Math.max(0, total - minRetained);
  if (chunkedDrop <= maxChunkedDrop) {
    return Math.min(maxSafeDrop, chunkedDrop);
  }
  return requiredDrop;
}

function makePreview(text: string, maxChars = 160): string {
  const compact = text.replace(/\s+/g, " ").trim();
  if (compact.length <= maxChars) {
    return compact;
  }
  return `${compact.slice(0, maxChars - 1)}…`;
}

function toSection(block: SystemBlock): PromptInspectorSection {
  return {
    id: block.id,
    label: block.label,
    tier: block.tier,
    role: block.role ?? "system",
    tokens: block.tokens,
    included: block.included,
    truncated: block.truncated,
    reason: block.reason,
    preview: makePreview(block.content),
  };
}

function toRoleSection(
  roleBlock: PresetRoleMessageBlock,
): PromptInspectorSection {
  return {
    id: roleBlock.id,
    label: roleBlock.label,
    tier: roleBlock.tier,
    role: roleBlock.role,
    tokens: roleBlock.tokens,
    included: roleBlock.included,
    truncated: roleBlock.truncated,
    reason: roleBlock.reason,
    preview: makePreview(roleBlock.content),
  };
}

function splitMesExamples(raw: string): string[] {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return [];
  }
  return trimmed
    .split(/<START>/i)
    .map((chunk) => chunk.trim())
    .filter((chunk) => chunk.length > 0);
}

function coalesceMessages(
  turns: ReadonlyArray<{
    readonly role: "user" | "assistant";
    readonly content: string;
    readonly nodeId?: string;
  }>,
  calibrationFactor: number,
): CompiledHistoryMessage[] {
  const out: CompiledHistoryMessage[] = [];
  for (const turn of turns) {
    const trimmed = turn.content.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const prev = out.at(-1);
    if (prev && prev.role === turn.role) {
      prev.content = `${prev.content}\n\n${trimmed}`;
      prev.tokens = estimateTokens(prev.content, calibrationFactor);
      if (turn.nodeId !== undefined) {
        if (prev.sourceNodeIds) {
          prev.sourceNodeIds.push(turn.nodeId);
        } else {
          prev.sourceNodeIds = [turn.nodeId];
        }
      }
    } else {
      out.push({
        role: turn.role,
        content: trimmed,
        tokens: estimateTokens(trimmed, calibrationFactor),
        ...(turn.nodeId !== undefined ? { sourceNodeIds: [turn.nodeId] } : {}),
      });
    }
  }
  return out;
}

function appendSyntheticUserDirective(
  messages: CompiledHistoryMessage[],
  directive: string,
  calibrationFactor: number,
): void {
  const prev = messages.at(-1);
  if (prev && prev.role === "user") {
    prev.content = `${prev.content}\n\n${directive}`;
    prev.tokens = estimateTokens(prev.content, calibrationFactor);
  } else {
    messages.push({
      role: "user",
      content: directive,
      tokens: estimateTokens(directive, calibrationFactor),
    });
  }
}

export function buildModeDirective(args: {
  readonly mode: "turn" | "swipe" | "continue" | "impersonate";
  readonly draftHint?: string;
  readonly charName: string;
  readonly userName: string;
  readonly expand: MacroExpander;
  readonly calibrationFactor: number;
}): { readonly modeDirective: string | null; readonly modeDirectiveCost: number } {
  let modeDirective: string | null = null;
  if (args.mode === "continue") {
    modeDirective = `${CONTINUE_DIRECTIVE_MARKER}\n请紧接上一条回复末尾自然续写，保持相同视角与节奏，不要重复已有句子。`;
  } else if (args.mode === "impersonate") {
    const hintSuffix = args.draftHint?.trim()
      ? `\n补充方向：${args.expand(args.draftHint.trim(), "draft-hint")}`
      : "";
    modeDirective = `${IMPERSONATE_DIRECTIVE_MARKER}\n请以「${args.userName}」的第一人称视角起草下一条回复草稿，自然承接当前剧情，不要替「${args.charName}」行动。${hintSuffix}`;
  }
  const modeDirectiveCost = modeDirective
    ? estimateTokens(modeDirective, args.calibrationFactor) +
      MESSAGE_OVERHEAD_TOKENS
    : 0;
  return { modeDirective, modeDirectiveCost };
}

export function extractAncestryDialogAndSummaries(args: {
  readonly ancestry: readonly MessageNodeDto[];
  readonly chatHistoryEnabled: boolean;
  readonly effectiveBudget: number;
  readonly charName: string;
  readonly userName: string;
  readonly expand: MacroExpander;
  readonly calibrationFactor: number;
}): {
  readonly dialogTurns: readonly DialogTurn[];
  readonly allSummaries: readonly SummaryCandidate[];
  readonly minLatestTurnReserve: number;
} {
  const dialogTurns: DialogTurn[] = [];
  const allSummaries: SummaryCandidate[] = [];

  if (args.chatHistoryEnabled) {
    for (let idx = 0; idx < args.ancestry.length; idx += 1) {
      const node = args.ancestry[idx];
      if (!node) {
        continue;
      }
      const rawSummary = node.episodeSummary?.trim() ?? "";
      if (rawSummary.length > 0) {
        const cleanedSummary = stripThinkTags(rawSummary);
        if (cleanedSummary.length > 0) {
          allSummaries.push({
            ancestryIndex: idx,
            nodeId: node.id,
            summary: args.expand(cleanedSummary, `summary:${node.id}`),
          });
        }
      }

      if (node.role === "user" || node.role === "assistant") {
        const cleaned =
          node.role === "assistant"
            ? stripThinkTags(node.content)
            : node.content.trim();
        if (cleaned.length > 0) {
          const expanded = expandNameMacros(
            cleaned,
            args.charName,
            args.userName,
          );
          dialogTurns.push({
            ancestryIndex: idx,
            id: node.id,
            role: node.role,
            content: expanded,
            tokens: estimateTokens(expanded, args.calibrationFactor),
          });
        }
      }
    }
  }

  const minLatestTurnReserve =
    dialogTurns.length > 0
      ? Math.min(
          dialogTurns[dialogTurns.length - 1]!.tokens + MESSAGE_OVERHEAD_TOKENS,
          Math.min(128, Math.floor(args.effectiveBudget * 0.15)),
        )
      : 0;

  return { dialogTurns, allSummaries, minLatestTurnReserve };
}

function fitEpisodeSummaries(
  eligibleSummaries: readonly SummaryCandidate[],
  maxSummaryBudget: number,
  calibrationFactor: number,
): {
  readonly includedSummaries: SummaryCandidate[];
  readonly summaryBlockText: string;
  readonly summaryBlockTokens: number;
} {
  if (eligibleSummaries.length === 0 || maxSummaryBudget <= 0) {
    return {
      includedSummaries: [],
      summaryBlockText: "",
      summaryBlockTokens: 0,
    };
  }

  const header = "[前情摘要]";
  const headerTokens =
    estimateTokens(header, calibrationFactor) + SEPARATOR_OVERHEAD_TOKENS;
  const selected: SummaryCandidate[] = [];
  let sumUsed = headerTokens;

  const allLinesCost = eligibleSummaries.reduce(
    (acc, s) => acc + estimateTokens(`- ${s.summary}`, calibrationFactor) + 1,
    headerTokens,
  );

  if (allLinesCost <= maxSummaryBudget) {
    selected.push(...eligibleSummaries);
    sumUsed = allLinesCost;
  } else {
    for (let i = eligibleSummaries.length - 1; i >= 0; i -= 1) {
      const item = eligibleSummaries[i]!;
      const cost = estimateTokens(`- ${item.summary}`, calibrationFactor) + 1;
      if (sumUsed + cost <= maxSummaryBudget) {
        selected.push(item);
        sumUsed += cost;
      } else {
        break;
      }
    }
    selected.reverse();
  }

  if (selected.length === 0) {
    return {
      includedSummaries: [],
      summaryBlockText: "",
      summaryBlockTokens: 0,
    };
  }

  const summaryBlockText = `${header}\n${selected
    .map((item) => `- ${item.summary}`)
    .join("\n")}`;
  return {
    includedSummaries: selected,
    summaryBlockText,
    summaryBlockTokens: estimateTokens(summaryBlockText, calibrationFactor),
  };
}

function fillVerbatimWindow(args: {
  readonly dialogTurns: readonly DialogTurn[];
  readonly verbatimBudget: number;
  readonly lastSummarizedAncestryIdx: number;
  readonly calibrationFactor: number;
}): { readonly keptTurns: DialogTurn[]; readonly verbatimUsed: number } {
  const { dialogTurns, verbatimBudget, lastSummarizedAncestryIdx } = args;
  if (dialogTurns.length === 0) {
    return { keptTurns: [], verbatimUsed: 0 };
  }
  let verbatimUsed = 0;
  let firstFittingIdx = dialogTurns.length - 1;
  let fittedTailTurn: DialogTurn | null = null;

  for (let i = dialogTurns.length - 1; i >= 0; i -= 1) {
    const turn = dialogTurns[i]!;
    const cost = turn.tokens + MESSAGE_OVERHEAD_TOKENS;
    if (i === dialogTurns.length - 1) {
      if (cost <= verbatimBudget) {
        fittedTailTurn = turn;
        verbatimUsed += cost;
      } else {
        const fitted = truncateTextToTokenBudget(
          turn.content,
          Math.max(0, verbatimBudget - MESSAGE_OVERHEAD_TOKENS),
          args.calibrationFactor,
        );
        if (fitted.text.length > 0) {
          fittedTailTurn = {
            ...turn,
            content: fitted.text,
            tokens: fitted.tokens,
          };
          verbatimUsed += fitted.tokens + MESSAGE_OVERHEAD_TOKENS;
        }
      }
      firstFittingIdx = i;
      continue;
    }

    if (turn.ancestryIndex <= lastSummarizedAncestryIdx) {
      break;
    }

    if (verbatimUsed + cost <= verbatimBudget) {
      verbatimUsed += cost;
      firstFittingIdx = i;
    } else {
      break;
    }
  }

  const dropCount = computeChunkedHistoryDropCount({
    totalMessages: dialogTurns.length,
    minDropToFit: firstFittingIdx,
  });
  const keptTurns: DialogTurn[] = [];
  let actualUsed = 0;
  for (let i = dropCount; i < dialogTurns.length; i += 1) {
    const turn =
      i === dialogTurns.length - 1 ? fittedTailTurn : dialogTurns[i]!;
    if (!turn) {
      continue;
    }
    keptTurns.push(turn);
    actualUsed += turn.tokens + MESSAGE_OVERHEAD_TOKENS;
  }
  return { keptTurns, verbatimUsed: actualUsed };
}

export function allocateHistoryAndExamples(args: {
  readonly dialogTurns: readonly DialogTurn[];
  readonly allSummaries: readonly SummaryCandidate[];
  readonly presetRoleBlocks: readonly PresetRoleMessageBlock[];
  readonly mesExample: string;
  readonly modeDirective: string | null;
  readonly historyBudget: number;
  readonly expand: MacroExpander;
  readonly calibrationFactor: number;
}): HistoryAllocationResult {
  const { dialogTurns, allSummaries, historyBudget, calibrationFactor } = args;
  const turnCost = (t: DialogTurn): number => t.tokens + MESSAGE_OVERHEAD_TOKENS;
  const totalDialogTokens = dialogTurns.reduce((sum, t) => sum + turnCost(t), 0);

  let remainingBudget = historyBudget;
  let keptTurns: DialogTurn[] = [];
  let includedSummaries: SummaryCandidate[] = [];
  let summaryBlockText = "";
  let summaryBlockTokens = 0;

  if (dialogTurns.length > 0 && totalDialogTokens <= historyBudget) {
    keptTurns = [...dialogTurns];
    remainingBudget = Math.max(0, historyBudget - totalDialogTokens);
  } else if (dialogTurns.length > 0) {
    const maxSummaryBudget =
      allSummaries.length > 0 ? Math.floor(historyBudget * 0.22) : 0;
    const provisionalVerbatimBudget = Math.max(
      0,
      historyBudget - maxSummaryBudget,
    );

    // Pass 1: find provisional oldest verbatim turn boundary
    let provUsed = 0;
    let provFirstKeptIdx = dialogTurns.length - 1;
    for (let i = dialogTurns.length - 1; i >= 0; i -= 1) {
      const turn = dialogTurns[i]!;
      const cost = turnCost(turn);
      if (i === dialogTurns.length - 1) {
        provUsed += Math.min(cost, provisionalVerbatimBudget);
        provFirstKeptIdx = i;
        continue;
      }
      if (provUsed + cost <= provisionalVerbatimBudget) {
        provUsed += cost;
        provFirstKeptIdx = i;
      } else {
        break;
      }
    }

    const provDropCount = computeChunkedHistoryDropCount({
      totalMessages: dialogTurns.length,
      minDropToFit: provFirstKeptIdx,
    });
    const provisionalAncestryCutoff =
      dialogTurns[provDropCount]!.ancestryIndex;
    const eligibleSummaries = allSummaries.filter(
      (entry) => entry.ancestryIndex < provisionalAncestryCutoff,
    );

    const summaryFit = fitEpisodeSummaries(
      eligibleSummaries,
      maxSummaryBudget,
      calibrationFactor,
    );
    includedSummaries = summaryFit.includedSummaries;
    summaryBlockText = summaryFit.summaryBlockText;
    summaryBlockTokens = summaryFit.summaryBlockTokens;

    const summaryReservedCost =
      summaryBlockTokens > 0
        ? summaryBlockTokens + SEPARATOR_OVERHEAD_TOKENS
        : 0;
    const lastSummarizedAncestryIdx =
      includedSummaries.length > 0
        ? includedSummaries[includedSummaries.length - 1]!.ancestryIndex
        : -1;

    // Pass 2: fill verbatim turns leaf-to-root within exact remaining history budget
    const verbatim = fillVerbatimWindow({
      dialogTurns,
      verbatimBudget: Math.max(0, historyBudget - summaryReservedCost),
      lastSummarizedAncestryIdx,
      calibrationFactor,
    });
    keptTurns = verbatim.keptTurns;
    remainingBudget = Math.max(
      0,
      historyBudget - summaryReservedCost - verbatim.verbatimUsed,
    );
  }

  const includedVerbatimTurns = keptTurns.length;
  const droppedVerbatimTurns = Math.max(
    0,
    dialogTurns.length - includedVerbatimTurns,
  );

  // Elastic `mes_example` yielding: ONLY inject `<START>` blocks if there is surplus
  // budget AND zero verbatim history turns were dropped.
  const rawExampleBlocks = splitMesExamples(args.mesExample).map((block, idx) =>
    args.expand(block, `mes-example:${String(idx)}`),
  );
  const includedExampleBlocks: string[] = [];
  const exampleHeaderCost =
    estimateTokens(EXAMPLE_HEADER, calibrationFactor) +
    SEPARATOR_OVERHEAD_TOKENS;

  if (rawExampleBlocks.length > 0 && droppedVerbatimTurns === 0) {
    let surplus = remainingBudget;
    for (const block of rawExampleBlocks) {
      const blockTokens = estimateTokens(block, calibrationFactor);
      const needed =
        includedExampleBlocks.length === 0
          ? exampleHeaderCost + blockTokens + SEPARATOR_OVERHEAD_TOKENS
          : blockTokens + SEPARATOR_OVERHEAD_TOKENS;
      if (needed <= surplus) {
        includedExampleBlocks.push(block);
        surplus -= needed;
      } else {
        break;
      }
    }
    remainingBudget = surplus;
  }

  const preRoleTurns = args.presetRoleBlocks
    .filter((b) => b.included && b.placement === "pre")
    .map((b) => ({ role: b.role, content: b.content }));
  const postRoleTurns = args.presetRoleBlocks
    .filter((b) => b.included && b.placement === "post")
    .map((b) => ({ role: b.role, content: b.content }));
  const baseMessages = coalesceMessages(
    [
      ...preRoleTurns,
      ...keptTurns.map((t) => ({ role: t.role, content: t.content, nodeId: t.id })),
      ...postRoleTurns,
    ],
    calibrationFactor,
  );
  if (args.modeDirective !== null) {
    appendSyntheticUserDirective(
      baseMessages,
      args.modeDirective,
      calibrationFactor,
    );
  }

  return {
    baseMessages,
    includedSummaries,
    summaryBlockText,
    summaryBlockTokens,
    includedVerbatimTurns,
    droppedVerbatimTurns,
    rawExampleBlocks,
    includedExampleBlocks,
    remainingBudget,
  };
}

const BARE_CLOSING_XML_BLOCK_RE =
  /^(?:\[世界设定：[^\n]*\]\n)?[ \t]*<\/([A-Za-z][A-Za-z0-9_-]*)>\s*$/;
const TRAILING_OPEN_XML_LINE_RE =
  /(?:^|\n)[ \t]*<([A-Za-z][A-Za-z0-9_-]*)>[ \t]*$/;
const LORE_HEADER_ONLY_RE = /^\[世界设定：[^\n]*\]\s*$/;

/**
 * Collapses adjacent orphaned empty XML wrapper pairs split across constant lorebook
 * entries (e.g. SillyTavern `order=5` ending with `<roles>` followed immediately by
 * `order=29` `</roles>` once dynamic entries move into `dynamicContext`), preserving
 * any surrounding guide text, non-empty wrappers, and cross-turn `staticSystemPrefix`
 * byte-stability (`I-5`).
 */
function appendConstantLoreBlocks(
  target: string[],
  contents: readonly string[],
): void {
  const out: string[] = [];
  for (const content of contents) {
    const closeMatch = BARE_CLOSING_XML_BLOCK_RE.exec(content);
    if (closeMatch && out.length > 0) {
      const prev = out[out.length - 1]!;
      const openMatch = TRAILING_OPEN_XML_LINE_RE.exec(prev);
      if (
        openMatch &&
        openMatch[1]!.toLowerCase() === closeMatch[1]!.toLowerCase()
      ) {
        const stripped = prev
          .slice(0, prev.length - openMatch[0].length)
          .trimEnd();
        if (stripped.length === 0 || LORE_HEADER_ONLY_RE.test(stripped)) {
          out.pop();
        } else {
          out[out.length - 1] = stripped;
        }
        continue;
      }
    }
    out.push(content);
  }
  for (const item of out) {
    target.push(item);
  }
}

function appendCharacterCoreWithConstantLore(
  target: string[],
  coreBlocks: readonly SystemBlock[],
  loreBlocks: readonly LoreBlockRecord[],
  worldKnowledgeEnabled: boolean,
  constantLoreEmitted: boolean,
): boolean {
  if (worldKnowledgeEnabled && !constantLoreEmitted) {
    const beforeCharConstants: string[] = [];
    for (const block of loreBlocks) {
      if (
        block.included &&
        block.isConstant &&
        block.position === "before_char"
      ) {
        beforeCharConstants.push(block.content);
      }
    }
    appendConstantLoreBlocks(target, beforeCharConstants);
  }
  for (const block of coreBlocks) {
    if (
      block.presetIdentifier === "character_core" &&
      block.isStatic &&
      block.included
    ) {
      target.push(block.content);
    }
  }
  if (worldKnowledgeEnabled && !constantLoreEmitted) {
    const afterCharConstants: string[] = [];
    for (const block of loreBlocks) {
      if (
        block.included &&
        block.isConstant &&
        block.position === "after_char"
      ) {
        afterCharConstants.push(block.content);
      }
    }
    appendConstantLoreBlocks(target, afterCharConstants);
    return true;
  }
  return constantLoreEmitted;
}

function appendStandaloneConstantLore(
  target: string[],
  loreBlocks: readonly LoreBlockRecord[],
): void {
  const standaloneConstants: string[] = [];
  for (const block of loreBlocks) {
    if (
      block.included &&
      block.isConstant &&
      (block.position === "before_char" || block.position === "after_char")
    ) {
      standaloneConstants.push(block.content);
    }
  }
  appendConstantLoreBlocks(target, standaloneConstants);
}

export function assemblePromptParts(args: {
  readonly topology: PresetTopology;
  readonly coreBlocks: readonly SystemBlock[];
  readonly tailBlocks: readonly SystemBlock[];
  readonly loreBlocks: readonly LoreBlockRecord[];
  readonly atDepthLoreBlocks: readonly LoreBlockRecord[];
  readonly memorySections: readonly MemoryBlockRecord[];
  readonly baseMessages: readonly CompiledHistoryMessage[];
  readonly includedExampleBlocks: readonly string[];
  readonly summaryBlockText: string;
  readonly objectiveDossierText?: string;
  readonly calibrationFactor: number;
}): AssembledPromptParts {
  const { topology, coreBlocks, tailBlocks, loreBlocks, memorySections } = args;
  const atDepthResult = injectAtDepthLoreBlocks(
    args.baseMessages,
    args.atDepthLoreBlocks,
    args.calibrationFactor,
  );

  const staticParts: string[] = [];
  const dynamicParts: string[] = [];
  let constantLoreEmitted = false;
  let worldDynamicEmitted = false;

  for (const identifier of topology.effectivePreIdentifiers) {
    if (identifier === "main_system") {
      const sysBase = coreBlocks.find((b) => b.id === "system-base");
      if (sysBase?.included) {
        staticParts.push(sysBase.content);
      }
      continue;
    }

    if (identifier === "character_core") {
      constantLoreEmitted = appendCharacterCoreWithConstantLore(
        staticParts,
        coreBlocks,
        loreBlocks,
        topology.worldKnowledgeEnabled,
        constantLoreEmitted,
      );
      continue;
    }

    if (identifier === "world_knowledge") {
      if (
        topology.worldKnowledgeEnabled &&
        !topology.charCoreEnabled &&
        !constantLoreEmitted
      ) {
        appendStandaloneConstantLore(staticParts, loreBlocks);
        constantLoreEmitted = true;
      }
      if (topology.worldKnowledgeEnabled && !topology.worldIsPostHistory) {
        pushDynamicKnowledgeParts(
          dynamicParts,
          loreBlocks,
          memorySections,
          atDepthResult.fallbackDynamic,
        );
        const worldExtra = coreBlocks.find(
          (b) => b.id === "preset-block-world_knowledge",
        );
        if (worldExtra?.included) {
          dynamicParts.push(worldExtra.content);
        }
        worldDynamicEmitted = true;
      }
      continue;
    }

    // Custom pre-history system block
    const customCore = coreBlocks.find(
      (b) => b.presetIdentifier === identifier,
    );
    if (customCore?.included) {
      if (customCore.isStatic) {
        staticParts.push(customCore.content);
      } else {
        dynamicParts.push(customCore.content);
      }
    }
  }

  for (const block of coreBlocks) {
    if (
      block.presetIdentifier === undefined &&
      block.isStatic &&
      block.included
    ) {
      staticParts.push(block.content);
    }
  }

  if (args.objectiveDossierText && args.objectiveDossierText.length > 0) {
    dynamicParts.push(args.objectiveDossierText);
  }

  if (args.includedExampleBlocks.length > 0) {
    dynamicParts.push(
      `${EXAMPLE_HEADER}\n${args.includedExampleBlocks.join("\n\n")}`,
    );
  }

  if (args.summaryBlockText.length > 0) {
    dynamicParts.push(args.summaryBlockText);
  }

  for (const block of coreBlocks) {
    if (
      block.presetIdentifier === undefined &&
      !block.isStatic &&
      block.included
    ) {
      dynamicParts.push(block.content);
    }
  }

  const tailParts: string[] = [...atDepthResult.fallbackTail];
  for (const identifier of topology.effectivePostIdentifiers) {
    if (identifier === "character_core") {
      constantLoreEmitted = appendCharacterCoreWithConstantLore(
        tailParts,
        coreBlocks,
        loreBlocks,
        topology.worldKnowledgeEnabled,
        constantLoreEmitted,
      );
      continue;
    }

    if (identifier === "world_knowledge") {
      if (
        topology.worldKnowledgeEnabled &&
        !topology.charCoreEnabled &&
        !constantLoreEmitted
      ) {
        appendStandaloneConstantLore(tailParts, loreBlocks);
        constantLoreEmitted = true;
      }
      if (topology.worldKnowledgeEnabled && !worldDynamicEmitted) {
        pushDynamicKnowledgeParts(
          tailParts,
          loreBlocks,
          memorySections,
          atDepthResult.fallbackDynamic,
        );
        const worldExtra = tailBlocks.find(
          (b) => b.id === "preset-block-world_knowledge",
        );
        if (worldExtra?.included) {
          tailParts.push(worldExtra.content);
        }
        worldDynamicEmitted = true;
      }
      continue;
    }

    for (const block of tailBlocks) {
      if (block.presetIdentifier === identifier && block.included) {
        tailParts.push(block.content);
      }
    }
  }

  const staticSystemPrefix = staticParts.join("\n\n");
  const dynamicContext = dynamicParts.join("\n\n");
  const postHistoryTail = tailParts.join("\n\n");
  const compiledSystemPrompt = [
    staticSystemPrefix,
    dynamicContext,
    postHistoryTail,
  ]
    .filter((part) => part.length > 0)
    .join("\n\n");

  return {
    staticSystemPrefix,
    dynamicContext,
    postHistoryTail,
    compiledSystemPrompt,
    compiledMessages: atDepthResult.messages,
  };
}

function computeTotalUsedTokens(
  assembled: AssembledPromptParts,
  calibrationFactor: number,
): number {
  const sysTokens = estimateTokens(
    assembled.compiledSystemPrompt,
    calibrationFactor,
  );
  const histTokens = assembled.compiledMessages.reduce(
    (sum, msg) => sum + msg.tokens + MESSAGE_OVERHEAD_TOKENS,
    0,
  );
  return sysTokens + histTokens;
}

export function enforceBudgetWithShedding(args: {
  readonly topology: PresetTopology;
  readonly coreBlocks: SystemBlock[];
  readonly tailBlocks: readonly SystemBlock[];
  readonly loreBlocks: LoreBlockRecord[];
  readonly memorySections: MemoryBlockRecord[];
  readonly loreFloor: number;
  readonly memoryFloor: number;
  readonly memoryHeaderCost: number;
  readonly baseMessages: CompiledHistoryMessage[];
  readonly includedExampleBlocks: string[];
  readonly includedSummaries: SummaryCandidate[];
  readonly summaryBlockText: string;
  readonly summaryBlockTokens: number;
  readonly objectiveDossierText?: string;
  readonly objectiveDossierTokens?: number;
  readonly objectiveDossierTruncated?: boolean;
  readonly reservedDossierCost?: number;
  readonly includedVerbatimTurns: number;
  readonly droppedVerbatimTurns: number;
  readonly effectiveBudget: number;
  readonly calibrationFactor: number;
}): BudgetSheddingResult {
  const {
    coreBlocks,
    loreBlocks,
    memorySections,
    baseMessages,
    includedExampleBlocks,
    effectiveBudget,
    calibrationFactor,
  } = args;
  const atDepthLoreBlocks = loreBlocks.filter((b) => b.position === "at_depth");

  let includedSummaries = args.includedSummaries;
  let summaryBlockText = args.summaryBlockText;
  let summaryBlockTokens = args.summaryBlockTokens;
  let objectiveDossierText = args.objectiveDossierText ?? "";
  let objectiveDossierTokens = args.objectiveDossierTokens ?? 0;
  let objectiveDossierTruncated = args.objectiveDossierTruncated ?? false;
  let effectiveReservedDossierCost =
    objectiveDossierText.length === 0
      ? Math.max(0, Math.floor(args.reservedDossierCost ?? 0))
      : 0;
  let includedVerbatimTurns = args.includedVerbatimTurns;
  let droppedVerbatimTurns = args.droppedVerbatimTurns;

  const reassemble = (): AssembledPromptParts =>
    assemblePromptParts({
      topology: args.topology,
      coreBlocks,
      tailBlocks: args.tailBlocks,
      loreBlocks,
      atDepthLoreBlocks,
      memorySections,
      baseMessages,
      includedExampleBlocks,
      summaryBlockText,
      objectiveDossierText,
      calibrationFactor,
    });

  let assembled = reassemble();
  let usedTokens = computeTotalUsedTokens(assembled, calibrationFactor);
  let safetyIterations = 0;

  while (
    usedTokens + effectiveReservedDossierCost > effectiveBudget &&
    safetyIterations < MAX_SAFETY_ITERATIONS
  ) {
    safetyIterations += 1;

    if (includedExampleBlocks.length > 0) {
      includedExampleBlocks.pop();
    } else if (baseMessages.length > 1) {
      const removed = baseMessages.shift();
      const removedTurnCount = removed?.sourceNodeIds?.length ?? 1;
      if (includedVerbatimTurns > 0) {
        const delta = Math.min(includedVerbatimTurns, removedTurnCount);
        includedVerbatimTurns -= delta;
        droppedVerbatimTurns += delta;
      }
    } else if (objectiveDossierText.length > 0) {
      objectiveDossierText = "";
      objectiveDossierTokens = 0;
      objectiveDossierTruncated = true;
    } else if (effectiveReservedDossierCost > 0) {
      effectiveReservedDossierCost = 0;
    } else {
      // Fair dual-pool shedding: trim whichever pool spilled above its floor first,
      // then lowest-priority dynamic lore, then memories, then constant lore.
      const currentLoreCost = computeCurrentLoreCost(loreBlocks);
      const currentMemoryCost = computeCurrentMemoryCost(
        memorySections,
        args.memoryHeaderCost,
      );
      const lowestDynamicLore = findLowestPriorityIncludedLore(
        loreBlocks,
        false,
      );
      const lastMemory = findLastIncludedMemory(memorySections);

      if (currentLoreCost > args.loreFloor && lowestDynamicLore) {
        lowestDynamicLore.included = false;
        lowestDynamicLore.reason = "budget_exceeded";
      } else if (currentMemoryCost > args.memoryFloor && lastMemory) {
        lastMemory.included = false;
        lastMemory.reason = "budget_exceeded";
      } else if (lowestDynamicLore) {
        lowestDynamicLore.included = false;
        lowestDynamicLore.reason = "budget_exceeded";
      } else if (lastMemory) {
        lastMemory.included = false;
        lastMemory.reason = "budget_exceeded";
      } else {
        const lowestConstantLore = findLowestPriorityIncludedLore(
          loreBlocks,
          true,
        );
        if (lowestConstantLore) {
          lowestConstantLore.included = false;
          lowestConstantLore.reason = "budget_exceeded";
        } else if (summaryBlockText.length > 0) {
          summaryBlockText = "";
          summaryBlockTokens = 0;
          includedSummaries = [];
        } else if (
          trimSingleBaseMessageIfNeeded(
            baseMessages,
            assembled.compiledSystemPrompt,
            effectiveBudget,
            calibrationFactor,
            () => {
              if (includedVerbatimTurns > 0) {
                includedVerbatimTurns -= 1;
                droppedVerbatimTurns += 1;
              }
            },
          )
        ) {
          // Single message truncated or dropped; fall through to reassemble.
        } else if (
          !shrinkFallbackCoreBlock(
            coreBlocks,
            usedTokens - effectiveBudget,
            calibrationFactor,
          )
        ) {
          break;
        }
      }
    }

    assembled = reassemble();
    usedTokens = computeTotalUsedTokens(assembled, calibrationFactor);
  }

  const survivingNodeIds = new Set<string>();
  for (const msg of baseMessages) {
    if (msg.sourceNodeIds) {
      for (const id of msg.sourceNodeIds) {
        survivingNodeIds.add(id);
      }
    }
  }

  return {
    assembled,
    usedTokens,
    includedVerbatimTurns,
    droppedVerbatimTurns,
    includedSummaries,
    summaryBlockText,
    summaryBlockTokens,
    objectiveDossierText,
    objectiveDossierTokens,
    objectiveDossierTruncated,
    survivingNodeIds,
  };
}

function trimSingleBaseMessageIfNeeded(
  baseMessages: CompiledHistoryMessage[],
  compiledSystemPrompt: string,
  effectiveBudget: number,
  calibrationFactor: number,
  onDrop: () => void,
): boolean {
  if (baseMessages.length !== 1) {
    return false;
  }
  const sysTokens = estimateTokens(compiledSystemPrompt, calibrationFactor);
  const allowedForMsg = Math.max(
    0,
    effectiveBudget - sysTokens - MESSAGE_OVERHEAD_TOKENS,
  );
  const onlyMsg = baseMessages[0]!;
  if (onlyMsg.tokens <= allowedForMsg && allowedForMsg !== 0) {
    return false;
  }
  const fitted = truncateTextToTokenBudget(
    onlyMsg.content,
    allowedForMsg,
    calibrationFactor,
  );
  if (fitted.text.length > 0 && allowedForMsg > 0) {
    onlyMsg.content = fitted.text;
    onlyMsg.tokens = fitted.tokens;
    if (onlyMsg.sourceNodeIds && onlyMsg.sourceNodeIds.length > 1) {
      const latestId = onlyMsg.sourceNodeIds[onlyMsg.sourceNodeIds.length - 1];
      onlyMsg.sourceNodeIds = latestId !== undefined ? [latestId] : [];
    }
  } else {
    baseMessages.pop();
    onDrop();
  }
  return true;
}

function shrinkFallbackCoreBlock(
  coreBlocks: SystemBlock[],
  overflow: number,
  calibrationFactor: number,
): boolean {
  const shrinkableCore = [...coreBlocks]
    .reverse()
    .find((b) => b.included && b.tokens > 8);
  if (!shrinkableCore) {
    return false;
  }
  const targetTokens = Math.max(0, shrinkableCore.tokens - overflow - 2);
  const fitted = truncateTextToTokenBudget(
    shrinkableCore.content,
    targetTokens,
    calibrationFactor,
  );
  shrinkableCore.content = fitted.text;
  shrinkableCore.tokens = fitted.tokens;
  shrinkableCore.truncated = true;
  shrinkableCore.included = fitted.text.length > 0;
  shrinkableCore.reason = shrinkableCore.included
    ? "truncated_to_budget"
    : "budget_exceeded";
  return true;
}

export function buildPromptInspectorPayload(args: {
  readonly sessionId: string;
  readonly activeLeafId: string | null;
  readonly effectiveBudget: number;
  readonly usedTokens: number;
  readonly calibrationFactor: number;
  readonly antiGodmoddingEnabled: boolean;
  readonly effectiveDirectorsNote: string;
  readonly coreBlocks: readonly SystemBlock[];
  readonly tailBlocks: readonly SystemBlock[];
  readonly presetRoleBlocks: readonly PresetRoleMessageBlock[];
  readonly loreBlocks: readonly LoreBlockRecord[];
  readonly memorySections: readonly MemoryBlockRecord[];
  readonly rawExampleBlocks: readonly string[];
  readonly includedExampleBlocks: readonly string[];
  readonly includedSummaries: readonly SummaryCandidate[];
  readonly summaryBlockText: string;
  readonly summaryBlockTokens: number;
  readonly rawObjectiveDossierText?: string;
  readonly objectiveDossierText?: string;
  readonly objectiveDossierTokens?: number;
  readonly objectiveDossierTruncated?: boolean;
  readonly objectiveDossierRefs?: readonly RetrievedTraceRef[];
  readonly pinnedLorebookIds?: readonly string[];
  readonly mutedLorebookIds?: readonly string[];
  readonly includedVerbatimTurns: number;
  readonly droppedVerbatimTurns: number;
  readonly assembled: AssembledPromptParts;
}): {
  readonly inspector: PromptInspectorPayload;
  readonly rawEstimatedPromptTokens: number;
} {
  const {
    staticSystemPrefix,
    dynamicContext,
    postHistoryTail,
    compiledSystemPrompt,
    compiledMessages,
  } = args.assembled;
  const triggeredLorebookIds = args.loreBlocks
    .filter((b) => b.included)
    .map((b) => b.rawId);
  const injectedMemoryIds = args.memorySections
    .filter((m) => m.included)
    .map((m) => m.rawId);
  const remainingTokens = Math.max(0, args.effectiveBudget - args.usedTokens);
  const mesExampleIncluded = args.includedExampleBlocks.length > 0;

  const sections: PromptInspectorSection[] = [];
  for (const block of args.coreBlocks) {
    sections.push(toSection(block));
  }
  for (const roleBlock of args.presetRoleBlocks) {
    if (roleBlock.placement === "pre") {
      sections.push(toRoleSection(roleBlock));
    }
  }
  for (const block of args.loreBlocks) {
    sections.push(toSection(block));
  }
  for (const block of args.memorySections) {
    sections.push(toSection(block));
  }

  const rawDossier = args.rawObjectiveDossierText?.trim() ?? "";
  const effectiveDossier = args.objectiveDossierText?.trim() ?? "";
  const effectiveDossierTokens =
    effectiveDossier.length > 0 ? (args.objectiveDossierTokens ?? 0) : 0;
  if (rawDossier.length > 0) {
    const included = effectiveDossier.length > 0;
    const truncated = Boolean(args.objectiveDossierTruncated);
    sections.push({
      id: "reference-dossier",
      label: "按需查档资料",
      tier: "knowledge",
      role: "system",
      tokens: included
        ? effectiveDossierTokens
        : estimateTokens(rawDossier, args.calibrationFactor),
      included,
      truncated,
      reason: included
        ? truncated
          ? "truncated_to_budget"
          : null
        : "budget_exceeded",
      preview: makePreview(included ? effectiveDossier : rawDossier),
    });
  }

  if (args.rawExampleBlocks.length > 0) {
    const exampleContent = mesExampleIncluded
      ? `${EXAMPLE_HEADER}\n${args.includedExampleBlocks.join("\n\n")}`
      : `${EXAMPLE_HEADER}\n${args.rawExampleBlocks.join("\n\n")}`;
    const exampleTruncated =
      mesExampleIncluded &&
      args.includedExampleBlocks.length < args.rawExampleBlocks.length;
    sections.push({
      id: "mes-example",
      label: "对话范例",
      tier: "history",
      role: "system",
      tokens: estimateTokens(exampleContent, args.calibrationFactor),
      included: mesExampleIncluded,
      truncated: exampleTruncated,
      reason: mesExampleIncluded
        ? exampleTruncated
          ? "partially_yielded_to_history"
          : null
        : "yielded_to_history",
      preview: makePreview(exampleContent),
    });
  }

  if (args.includedSummaries.length > 0) {
    sections.push({
      id: "episode-summaries",
      label: `前情摘要（${String(args.includedSummaries.length)} 段）`,
      tier: "history",
      role: "system",
      tokens: args.summaryBlockTokens,
      included: true,
      truncated: false,
      reason: null,
      preview: makePreview(args.summaryBlockText),
    });
  }

  if (compiledMessages.length > 0) {
    const histTokens = compiledMessages.reduce((s, m) => s + m.tokens, 0);
    const latestMsg = compiledMessages[compiledMessages.length - 1]!;
    sections.push({
      id: "verbatim-history",
      label: `对话历史（${String(compiledMessages.length)} 条）`,
      tier: "history",
      role: latestMsg.role,
      tokens: histTokens,
      included: true,
      truncated: args.droppedVerbatimTurns > 0,
      reason: args.droppedVerbatimTurns > 0 ? "windowed_to_budget" : null,
      preview: makePreview(latestMsg.content),
    });
  }

  if (args.droppedVerbatimTurns > 0) {
    sections.push({
      id: "dropped-history",
      label: `已滑出窗口的历史消息（${String(args.droppedVerbatimTurns)} 条）`,
      tier: "history",
      role: "user",
      tokens: 0,
      included: false,
      truncated: false,
      reason: "slid_out_of_window",
      preview: `已滑出近期原文窗口，共 ${String(args.droppedVerbatimTurns)} 条较早消息。`,
    });
  }

  for (const block of args.tailBlocks) {
    sections.push(toSection(block));
  }
  for (const roleBlock of args.presetRoleBlocks) {
    if (roleBlock.placement === "post") {
      sections.push(toRoleSection(roleBlock));
    }
  }

  const inspector = v.parse(PromptInspectorPayloadSchema, {
    sessionId: args.sessionId,
    activeLeafId: args.activeLeafId,
    budgetTokens: args.effectiveBudget,
    usedTokens: args.usedTokens,
    remainingTokens,
    calibrationFactor: args.calibrationFactor,
    antiGodmoddingEnabled: args.antiGodmoddingEnabled,
    directorsNote: args.effectiveDirectorsNote,
    triggeredLorebookIds,
    injectedMemoryIds,
    pinnedLorebookIds: [...(args.pinnedLorebookIds ?? [])],
    mutedLorebookIds: [...(args.mutedLorebookIds ?? [])],
    dossierTokens: effectiveDossierTokens,
    dossierRefs:
      effectiveDossierTokens > 0 ? [...(args.objectiveDossierRefs ?? [])] : [],
    includedEpisodeSummaries: args.includedSummaries.length,
    includedVerbatimTurns: args.includedVerbatimTurns,
    droppedVerbatimTurns: args.droppedVerbatimTurns,
    mesExampleIncluded,
    sections,
    compiledSystemPrompt,
    staticSystemPrefix,
    dynamicContext,
    postHistoryTail,
    compiledMessages: compiledMessages.map(({ role, content, tokens }) => ({
      role,
      content,
      tokens,
    })),
    serverNowMs: Date.now(),
  });

  const rawEstimatedPromptTokens =
    estimateTokens(compiledSystemPrompt, 1.0) +
    compiledMessages.reduce(
      (sum, msg) =>
        sum + estimateTokens(msg.content, 1.0) + MESSAGE_OVERHEAD_TOKENS,
      0,
    );

  return { inspector, rawEstimatedPromptTokens };
}
