import type { EpistemicType, MemoryCategory } from "@parallax/shared";
import {
  type LoreHitRecencyTier,
  type LorebookTriggerReason,
  selectionTierRank,
} from "../lorebooks/evaluator.ts";
import { estimateTokens } from "./token-budget.ts";

export type NormalizedLorePosition = "before_char" | "after_char" | "at_depth";

export interface LoreBlockRecord {
  readonly id: string;
  readonly rawId: string;
  readonly label: string;
  readonly tier: "knowledge";
  readonly content: string;
  readonly tokens: number;
  readonly cost: number;
  readonly position: NormalizedLorePosition;
  readonly depth: number;
  readonly insertionOrder: number;
  readonly isConstant: boolean;
  /** Session-locked whole-book promotion, shielded from calibrated Tier 2 contention. */
  readonly staticLocked?: boolean;
  readonly matchedInWindow?: boolean;
  readonly hitRecencyTier?: LoreHitRecencyTier;
  readonly triggerReason: LorebookTriggerReason;
  readonly originalIndex: number;
  included: boolean;
  readonly truncated: boolean;
  reason: string | null;
}

export interface MemoryBlockRecord {
  readonly id: string;
  readonly rawId: string;
  readonly label: string;
  readonly tier: "knowledge";
  readonly content: string;
  readonly epistemicType?: EpistemicType;
  readonly tokens: number;
  readonly originalIndex: number;
  /** Optional chronological sort key along `ancestryNodeIds` (`-1` for persistent baseline). */
  readonly narrativeOrder?: number;
  included: boolean;
  readonly truncated: boolean;
  reason: string | null;
}

export interface DualPoolTier2Input {
  readonly tier2Available: number;
  readonly loreCandidates: readonly LoreBlockRecord[];
  readonly memoryCandidates: readonly MemoryBlockRecord[];
  readonly memoryHeaderCost: number;
  readonly separatorOverheadTokens: number;
}

export interface DualPoolTier2Result {
  readonly loreBlocks: LoreBlockRecord[];
  readonly memoryBlocks: MemoryBlockRecord[];
  readonly loreFloor: number;
  readonly memoryFloor: number;
  readonly loreUsed: number;
  readonly memoryUsed: number;
  readonly totalUsed: number;
}

export const DEFAULT_AT_DEPTH = 4;
export const TIER2_MEMORY_FLOOR_RATIO = 0.3;
export const TIER2_RECURSIVE_LORE_CAP_RATIO = 0.35;
export const LORE_SEPARATOR_OVERHEAD_TOKENS = 1;

export const MEMORY_CATEGORY_LABELS: Readonly<Record<MemoryCategory, string>> = {
  episodic: "过往经历",
  fact: "设定事实",
  relationship: "人物关系",
  world_state: "世界状态",
};

export function formatLoreSnippet(name: string, content: string): string {
  const trimmedBody = content.trim();
  if (trimmedBody.length === 0) {
    return "";
  }
  const trimmedTitle = name.trim();
  return trimmedTitle.length > 0
    ? `[世界设定：${trimmedTitle}]\n${trimmedBody}`
    : trimmedBody;
}

export function normalizeLorePosition(raw: string): NormalizedLorePosition {
  const normalized = raw.trim().toLowerCase();
  if (normalized === "before_char" || normalized === "0") {
    return "before_char";
  }
  if (
    normalized === "at_depth" ||
    normalized === "in_chat" ||
    normalized === "4"
  ) {
    return "at_depth";
  }
  return "after_char";
}

export function normalizeAtDepth(depth: number | null | undefined): number {
  if (typeof depth !== "number" || !Number.isFinite(depth)) {
    return DEFAULT_AT_DEPTH;
  }
  return Math.max(0, Math.min(999, Math.round(depth)));
}

export function compareLoreForSelection(
  a: LoreBlockRecord,
  b: LoreBlockRecord,
): number {
  const tierDiff =
    selectionTierRank(a.triggerReason) - selectionTierRank(b.triggerReason);
  if (tierDiff !== 0) {
    return tierDiff;
  }
  if (
    a.triggerReason === "constant" &&
    b.triggerReason === "constant" &&
    Boolean(a.matchedInWindow) !== Boolean(b.matchedInWindow)
  ) {
    return a.matchedInWindow ? -1 : 1;
  }
  if (
    (a.triggerReason === "keyword" || a.triggerReason === "regex") &&
    (b.triggerReason === "keyword" || b.triggerReason === "regex")
  ) {
    const recencyDiff = (a.hitRecencyTier ?? 2) - (b.hitRecencyTier ?? 2);
    if (recencyDiff !== 0) {
      return recencyDiff;
    }
  }
  if (a.insertionOrder !== b.insertionOrder) {
    return b.insertionOrder - a.insertionOrder;
  }
  return a.originalIndex - b.originalIndex;
}

export function compareLoreForRender(
  a: LoreBlockRecord,
  b: LoreBlockRecord,
): number {
  if (a.insertionOrder !== b.insertionOrder) {
    return a.insertionOrder - b.insertionOrder;
  }
  return a.originalIndex - b.originalIndex;
}

/**
 * Dual-pool Tier 2 allocator:
 * - Splits `tier2Available` (<= 35% effective budget) into a guaranteed `30%` memory
 *   floor and `70%` lorebook floor.
 * - Pass 1A fills memory up to `memoryFloor`. When memory does not overflow, lore is
 *   selected in a single monotonic pass over `available - memoryUsed` so unused memory
 *   headroom never creates a cross-seam priority inversion (`I-1`).
 * - When memory overflows, lore runs provisionally within `loreFloor`, overflowing
 *   memories may consume remaining headroom, and if unconsumable memory fragments leave
 *   `finalLoreEnvelope = available - memoryUsed > loreFloor` while lore overflowed,
 *   lore is re-selected monotonically from scratch over `finalLoreEnvelope`.
 * - Returns `loreBlocks` sorted in render order (`insertionOrder` ASC).
 */
export function allocateDualPoolTier2(
  input: DualPoolTier2Input,
): DualPoolTier2Result {
  const available = Math.max(0, Math.floor(input.tier2Available));
  const memoryFloor = Math.floor(available * TIER2_MEMORY_FLOOR_RATIO);
  const loreFloor = available - memoryFloor;

  const memoryBlocks = input.memoryCandidates.map((item) => ({
    ...item,
    included: false,
    reason: "budget_exceeded" as string | null,
  }));
  const loreBySelection = input.loreCandidates
    .map((item) => ({
      ...item,
      included: false,
      reason: "budget_exceeded" as string | null,
    }))
    .sort(compareLoreForSelection);

  let memoryUsed = 0;
  let memoryIncludedCount = 0;
  let memoryOverflowed = false;

  const tryAddMemory = (block: MemoryBlockRecord, limit: number): boolean => {
    const extraCost =
      memoryIncludedCount === 0
        ? input.memoryHeaderCost + block.tokens + input.separatorOverheadTokens
        : block.tokens + input.separatorOverheadTokens;
    if (extraCost <= limit) {
      block.included = true;
      block.reason = null;
      memoryUsed += extraCost;
      memoryIncludedCount += 1;
      return true;
    }
    return false;
  };

  // Pass 1A: fill memory floor (30%)
  for (const block of memoryBlocks) {
    if (!tryAddMemory(block, memoryFloor - memoryUsed)) {
      memoryOverflowed = true;
    }
  }

  let loreUsed = 0;
  let loreRecursiveUsed = 0;
  let loreOverflowed = false;

  const runMonotonicLorePass = (envelope: number): void => {
    const boundedEnvelope = Math.max(0, envelope);
    const recursiveCap = Math.floor(
      boundedEnvelope * TIER2_RECURSIVE_LORE_CAP_RATIO,
    );
    loreUsed = 0;
    loreRecursiveUsed = 0;
    loreOverflowed = false;

    for (const block of loreBySelection) {
      block.included = false;
      block.reason = "budget_exceeded";
      if (block.cost > boundedEnvelope - loreUsed) {
        loreOverflowed = true;
        continue;
      }
      if (
        block.triggerReason === "recursive" &&
        loreRecursiveUsed + block.cost > recursiveCap
      ) {
        loreOverflowed = true;
        continue;
      }
      block.included = true;
      block.reason = null;
      loreUsed += block.cost;
      if (block.triggerReason === "recursive") {
        loreRecursiveUsed += block.cost;
      }
    }
  };

  if (!memoryOverflowed) {
    runMonotonicLorePass(available - memoryUsed);
  } else {
    // Pass 1B: provisional lore selection within its guaranteed 70% floor
    runMonotonicLorePass(loreFloor);

    // Pass 2A: allow overflowing memory candidates to consume unused headroom
    const spillPool = Math.max(0, available - memoryUsed - loreUsed);
    if (spillPool > 0) {
      let memSpillUsed = 0;
      for (const block of memoryBlocks) {
        if (block.included) {
          continue;
        }
        const before = memoryUsed;
        if (tryAddMemory(block, spillPool - memSpillUsed)) {
          memSpillUsed += memoryUsed - before;
        }
      }
    }

    // Pass 2B: re-run lore monotonically over the true remaining envelope if
    // unconsumable memory fragments expanded lore beyond its 70% floor
    const finalLoreEnvelope = Math.max(0, available - memoryUsed);
    if (loreOverflowed && finalLoreEnvelope > loreFloor) {
      runMonotonicLorePass(finalLoreEnvelope);
    }
  }

  const loreBlocks = [...loreBySelection].sort(compareLoreForRender);

  return {
    loreBlocks,
    memoryBlocks,
    loreFloor,
    memoryFloor,
    loreUsed,
    memoryUsed,
    totalUsed: memoryUsed + loreUsed,
  };
}

export interface HistoryMessageLike {
  role: "user" | "assistant";
  content: string;
  tokens: number;
}

export interface InjectAtDepthResult {
  readonly messages: HistoryMessageLike[];
  readonly fallbackDynamic: string[];
  readonly fallbackTail: string[];
}

/**
 * Injects included `at_depth` lorebook blocks into already-coalesced alternating
 * `user`/`assistant` history at boundary `max(0, M - depth)` without breaking
 * role alternation or mutating `assistant` bubbles.
 */
export function injectAtDepthLoreBlocks(
  baseMessages: readonly HistoryMessageLike[],
  atDepthBlocks: readonly LoreBlockRecord[],
  calibrationFactor: number,
): InjectAtDepthResult {
  const messages: HistoryMessageLike[] = baseMessages.map((m) => ({ ...m }));
  const fallbackDynamic: string[] = [];
  const fallbackTail: string[] = [];

  const active = atDepthBlocks.filter((b) => b.included);
  if (active.length === 0) {
    return { messages, fallbackDynamic, fallbackTail };
  }

  // Group by effective boundary index (preserving insertionOrder ASC within each boundary)
  const prependByMsgIdx = new Map<number, string[]>();
  const appendByMsgIdx = new Map<number, string[]>();

  const pushMap = (map: Map<number, string[]>, idx: number, text: string) => {
    const list = map.get(idx);
    if (list) {
      list.push(text);
    } else {
      map.set(idx, [text]);
    }
  };

  for (const block of active) {
    if (messages.length === 0) {
      if (block.depth === 0) {
        fallbackTail.push(block.content);
      } else {
        fallbackDynamic.push(block.content);
      }
      continue;
    }

    const insertIdx = Math.max(0, messages.length - block.depth);
    if (insertIdx === messages.length) {
      const lastIdx = messages.length - 1;
      if (messages[lastIdx]!.role === "user") {
        pushMap(appendByMsgIdx, lastIdx, block.content);
      } else {
        fallbackTail.push(block.content);
      }
      continue;
    }

    if (messages[insertIdx]!.role === "user") {
      pushMap(prependByMsgIdx, insertIdx, block.content);
    } else if (insertIdx > 0 && messages[insertIdx - 1]!.role === "user") {
      pushMap(appendByMsgIdx, insertIdx - 1, block.content);
    } else {
      // insertIdx === 0 && messages[0].role === "assistant": sit right before history
      fallbackDynamic.push(block.content);
    }
  }

  for (let i = 0; i < messages.length; i += 1) {
    const pre = prependByMsgIdx.get(i);
    const app = appendByMsgIdx.get(i);
    if (!pre && !app) {
      continue;
    }
    const msg = messages[i]!;
    const parts: string[] = [];
    if (pre && pre.length > 0) {
      parts.push(...pre);
    }
    parts.push(msg.content);
    if (app && app.length > 0) {
      parts.push(...app);
    }
    msg.content = parts.join("\n\n");
    msg.tokens = estimateTokens(msg.content, calibrationFactor);
  }

  return { messages, fallbackDynamic, fallbackTail };
}
