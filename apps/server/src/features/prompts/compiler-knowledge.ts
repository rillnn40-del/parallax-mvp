import type { EpistemicType, MemoryCategory } from "@parallax/shared";
import type {
  LoreHitRecencyTier,
  LorebookTriggerReason,
} from "../lorebooks/evaluator.ts";
import {
  type MacroExpander,
  SEPARATOR_OVERHEAD_TOKENS,
} from "./compiler-core-tail.ts";
import type { MemoryTimelineStage } from "../memory/retrieval.ts";
import {
  type LoreBlockRecord,
  MEMORY_CATEGORY_LABELS,
  type MemoryBlockRecord,
  allocateDualPoolTier2,
  compareLoreForRender,
  compareLoreForSelection,
  formatLoreSnippet,
  normalizeAtDepth,
  normalizeLorePosition,
} from "./tier2-allocator.ts";
import { estimateTokens } from "./token-budget.ts";

export interface InjectedLoreSnippet {
  readonly id: string;
  readonly name: string;
  readonly content: string;
  readonly position: string;
  readonly depth?: number | null;
  readonly insertionOrder?: number;
  readonly constant?: boolean;
  readonly staticLocked?: boolean;
  readonly matchedInWindow?: boolean;
  readonly hitRecencyTier?: LoreHitRecencyTier;
  readonly triggerReason?: LorebookTriggerReason;
}

export interface InjectedMemorySnippet {
  readonly id: string;
  readonly category: MemoryCategory;
  readonly content: string;
  readonly salience: number;
  readonly epistemicType?: EpistemicType;
  readonly timelineStage?: MemoryTimelineStage;
  readonly narrativeOrder?: number;
}

export interface KnowledgeTier2Allocation {
  readonly loreBlocks: LoreBlockRecord[];
  readonly memoryBlocks: MemoryBlockRecord[];
  readonly loreFloor: number;
  readonly memoryFloor: number;
  readonly memoryHeaderCost: number;
  readonly totalUsed: number;
  readonly remainingBudget: number;
}

const EPISTEMIC_MEMORY_HEADER = "# Character Epistemic State";
const EPISTEMIC_GROUP_ORDER: readonly EpistemicType[] = [
  "fact",
  "belief",
  "lie",
];
const EPISTEMIC_GROUP_LABELS: Readonly<Record<EpistemicType, string>> = {
  fact: "[你亲历或确信的事实]",
  belief: "[你此刻深信的判断]",
  lie: "[你正刻意维持的谎言]",
};

export function formatEpistemicMemoriesBlock(
  blocks: readonly MemoryBlockRecord[],
): string {
  const grouped: Record<EpistemicType, MemoryBlockRecord[]> = {
    fact: [],
    belief: [],
    lie: [],
  };
  let count = 0;
  for (const block of blocks) {
    if (!block.included) {
      continue;
    }
    const bucket = block.epistemicType ?? "fact";
    grouped[bucket].push(block);
    count += 1;
  }
  if (count === 0) {
    return "";
  }
  const parts: string[] = [EPISTEMIC_MEMORY_HEADER];
  for (const kind of EPISTEMIC_GROUP_ORDER) {
    const items = grouped[kind];
    if (items.length > 0) {
      const hasTimelineOrder = items.some((b) => b.narrativeOrder !== undefined);
      const ordered = hasTimelineOrder
        ? [...items].sort((a, b) => {
            const ordA = a.narrativeOrder ?? Number.MAX_SAFE_INTEGER;
            const ordB = b.narrativeOrder ?? Number.MAX_SAFE_INTEGER;
            if (ordA !== ordB) {
              return ordA - ordB;
            }
            return a.originalIndex - b.originalIndex;
          })
        : items;
      parts.push(
        `${EPISTEMIC_GROUP_LABELS[kind]}\n${ordered.map((b) => b.content).join("\n")}`,
      );
    }
  }
  return parts.join("\n");
}

function buildLoreCandidates(args: {
  readonly loreSnippets: readonly InjectedLoreSnippet[];
  readonly expand: MacroExpander;
  readonly expandStatic: MacroExpander;
  readonly calibrationFactor: number;
}): LoreBlockRecord[] {
  const loreCandidates: LoreBlockRecord[] = [];
  for (let i = 0; i < args.loreSnippets.length; i += 1) {
    const snippet = args.loreSnippets[i];
    if (!snippet) {
      continue;
    }
    const isConstant =
      snippet.constant === true || snippet.triggerReason === "constant";
    const expandLore = isConstant ? args.expandStatic : args.expand;
    const expandedBody = expandLore(
      snippet.content.trim(),
      `lore:${snippet.id}:body`,
    );
    if (expandedBody.length === 0) {
      continue;
    }
    const expandedTitle = snippet.name.trim()
      ? expandLore(snippet.name.trim(), `lore:${snippet.id}:name`)
      : "";
    const formatted = formatLoreSnippet(expandedTitle, expandedBody);
    const tokens = estimateTokens(formatted, args.calibrationFactor);
    const position = normalizeLorePosition(snippet.position);
    const depth = normalizeAtDepth(snippet.depth);
    const insertionOrder =
      typeof snippet.insertionOrder === "number" &&
      Number.isFinite(snippet.insertionOrder)
        ? snippet.insertionOrder
        : 100;
    const triggerReason: LorebookTriggerReason =
      snippet.triggerReason ?? (isConstant ? "constant" : "keyword");

    loreCandidates.push({
      id: `lore-${snippet.id}`,
      rawId: snippet.id,
      label:
        expandedTitle.length > 0 ? `世界书：${expandedTitle}` : "世界书条目",
      tier: "knowledge",
      content: formatted,
      tokens,
      cost: tokens + SEPARATOR_OVERHEAD_TOKENS,
      position,
      depth,
      insertionOrder,
      isConstant,
      ...(snippet.staticLocked ? { staticLocked: true } : {}),
      ...(snippet.matchedInWindow ? { matchedInWindow: true } : {}),
      ...(snippet.hitRecencyTier !== undefined
        ? { hitRecencyTier: snippet.hitRecencyTier }
        : {}),
      triggerReason,
      originalIndex: i,
      included: false,
      truncated: false,
      reason: "budget_exceeded",
    });
  }
  return loreCandidates;
}

function buildMemoryCandidates(args: {
  readonly memorySnippets: readonly InjectedMemorySnippet[];
  readonly expand: MacroExpander;
  readonly calibrationFactor: number;
}): {
  readonly memoryCandidates: MemoryBlockRecord[];
  readonly memoryHeaderCost: number;
} {
  const memoryCandidates: MemoryBlockRecord[] = [];
  const presentEpistemicGroups = new Set<EpistemicType>();
  for (let i = 0; i < args.memorySnippets.length; i += 1) {
    const memory = args.memorySnippets[i];
    if (!memory) {
      continue;
    }
    const expandedContent = args.expand(
      memory.content.trim(),
      `memory:${memory.id}`,
    );
    if (expandedContent.length === 0) {
      continue;
    }
    const epistemicType: EpistemicType = memory.epistemicType ?? "fact";
    presentEpistemicGroups.add(epistemicType);
    const categoryLabel = MEMORY_CATEGORY_LABELS[memory.category];
    const tag = memory.timelineStage
      ? `${categoryLabel}·${memory.timelineStage}`
      : categoryLabel;
    const line = `- [${tag}] ${expandedContent}`;
    const lineTokens = estimateTokens(line, args.calibrationFactor);
    memoryCandidates.push({
      id: `memory-${memory.id}`,
      rawId: memory.id,
      label: `长期记忆（${categoryLabel}）`,
      tier: "knowledge",
      content: line,
      epistemicType,
      tokens: lineTokens,
      originalIndex: i,
      ...(memory.narrativeOrder !== undefined
        ? { narrativeOrder: memory.narrativeOrder }
        : {}),
      included: false,
      truncated: false,
      reason: "budget_exceeded",
    });
  }

  let groupHeadersOverhead = 0;
  for (const kind of presentEpistemicGroups) {
    groupHeadersOverhead +=
      estimateTokens(EPISTEMIC_GROUP_LABELS[kind], args.calibrationFactor) + 1;
  }
  const memoryHeaderCost =
    estimateTokens(EPISTEMIC_MEMORY_HEADER, args.calibrationFactor) +
    groupHeadersOverhead +
    SEPARATOR_OVERHEAD_TOKENS;

  return { memoryCandidates, memoryHeaderCost };
}

/**
 * Dual-pool Tier 2 allocation: Lorebooks (70% floor) & Memories (30% floor)
 * with elastic mutual spill, capped at <= 35% of `effectiveBudget`.
 */
export function allocateKnowledgeTier2(args: {
  readonly worldKnowledgeEnabled: boolean;
  readonly effectiveBudget: number;
  readonly remainingBudget: number;
  readonly minLatestTurnReserve: number;
  readonly loreSnippets?: readonly InjectedLoreSnippet[];
  readonly memorySnippets?: readonly InjectedMemorySnippet[];
  readonly expand: MacroExpander;
  readonly expandStatic: MacroExpander;
  readonly calibrationFactor: number;
}): KnowledgeTier2Allocation {
  const tier2HardCap = Math.floor(args.effectiveBudget * 0.35);
  const tier2Available = Math.max(
    0,
    Math.min(tier2HardCap, args.remainingBudget - args.minLatestTurnReserve),
  );

  const loreCandidates = buildLoreCandidates({
    loreSnippets: args.loreSnippets ?? [],
    expand: args.expand,
    expandStatic: args.expandStatic,
    calibrationFactor: args.calibrationFactor,
  });
  const { memoryCandidates, memoryHeaderCost } = buildMemoryCandidates({
    memorySnippets: args.memorySnippets ?? [],
    expand: args.expand,
    calibrationFactor: args.calibrationFactor,
  });

  if (!args.worldKnowledgeEnabled) {
    return {
      loreBlocks: loreCandidates.map((item) => ({
        ...item,
        included: false,
        reason: "preset_block_disabled" as string | null,
      })),
      memoryBlocks: memoryCandidates.map((item) => ({
        ...item,
        included: false,
        reason: "preset_block_disabled" as string | null,
      })),
      loreFloor: 0,
      memoryFloor: 0,
      memoryHeaderCost,
      totalUsed: 0,
      remainingBudget: Math.max(0, args.remainingBudget),
    };
  }

  // Session-locked static lore entries were already capped using uncalibrated
  // raw tokens in `resolveStaticLoreSelection`; lock them ahead of calibrated Tier 2 dual-pool
  // contention so EMA drift, passive RAG arrival, and sibling matched constants cannot evict them.
  const staticLockedLore: LoreBlockRecord[] = [];
  const dynamicLoreCandidates: LoreBlockRecord[] = [];
  let staticLockedUsed = 0;
  for (const candidate of loreCandidates) {
    if (candidate.staticLocked) {
      candidate.included = true;
      candidate.reason = null;
      staticLockedLore.push(candidate);
      staticLockedUsed += candidate.cost;
    } else {
      dynamicLoreCandidates.push(candidate);
    }
  }

  const dynamicTier2Available = Math.max(
    0,
    Math.min(
      Math.max(0, tier2HardCap - staticLockedUsed),
      args.remainingBudget - staticLockedUsed - args.minLatestTurnReserve,
    ),
  );
  const tier2 = allocateDualPoolTier2({
    tier2Available:
      staticLockedLore.length > 0 ? dynamicTier2Available : tier2Available,
    loreCandidates: dynamicLoreCandidates,
    memoryCandidates,
    memoryHeaderCost,
    separatorOverheadTokens: SEPARATOR_OVERHEAD_TOKENS,
  });
  const mergedLoreBlocks =
    staticLockedLore.length > 0
      ? [...staticLockedLore, ...tier2.loreBlocks].sort(compareLoreForRender)
      : tier2.loreBlocks;
  const totalUsed = staticLockedUsed + tier2.totalUsed;

  return {
    loreBlocks: mergedLoreBlocks,
    memoryBlocks: tier2.memoryBlocks,
    loreFloor: tier2.loreFloor,
    memoryFloor: tier2.memoryFloor,
    memoryHeaderCost,
    totalUsed,
    remainingBudget: Math.max(0, args.remainingBudget - totalUsed),
  };
}

export function pushDynamicKnowledgeParts(
  target: string[],
  loreBlocks: readonly LoreBlockRecord[],
  memorySections: readonly MemoryBlockRecord[],
  fallbackDynamic: readonly string[],
): void {
  for (const block of loreBlocks) {
    if (
      block.included &&
      !block.isConstant &&
      block.position === "before_char"
    ) {
      target.push(block.content);
    }
  }
  for (const block of loreBlocks) {
    if (
      block.included &&
      !block.isConstant &&
      block.position === "after_char"
    ) {
      target.push(block.content);
    }
  }
  for (const fallback of fallbackDynamic) {
    target.push(fallback);
  }
  const formattedMemories = formatEpistemicMemoriesBlock(memorySections);
  if (formattedMemories.length > 0) {
    target.push(formattedMemories);
  }
}

export function computeCurrentMemoryCost(
  memorySections: readonly MemoryBlockRecord[],
  memoryHeaderCost: number,
): number {
  let count = 0;
  let total = 0;
  for (const m of memorySections) {
    if (!m.included) {
      continue;
    }
    total +=
      count === 0
        ? memoryHeaderCost + m.tokens + SEPARATOR_OVERHEAD_TOKENS
        : m.tokens + SEPARATOR_OVERHEAD_TOKENS;
    count += 1;
  }
  return total;
}

export function computeCurrentLoreCost(
  loreBlocks: readonly LoreBlockRecord[],
): number {
  return loreBlocks.reduce((sum, b) => (b.included ? sum + b.cost : sum), 0);
}

export function findLowestPriorityIncludedLore(
  loreBlocks: readonly LoreBlockRecord[],
  allowConstant: boolean,
): LoreBlockRecord | undefined {
  const candidates = loreBlocks
    .filter((b) => b.included && (allowConstant || !b.isConstant))
    .sort(compareLoreForSelection);
  return candidates.at(-1);
}

export function findLastIncludedMemory(
  memorySections: readonly MemoryBlockRecord[],
): MemoryBlockRecord | undefined {
  for (let i = memorySections.length - 1; i >= 0; i -= 1) {
    if (memorySections[i]?.included) {
      return memorySections[i];
    }
  }
  return undefined;
}
