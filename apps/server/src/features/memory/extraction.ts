import {
  EpistemicTypeSchema,
  type MemoryCategory,
  MemoryCategorySchema,
  type MemoryHolder,
  MemoryHoldersSchema,
  type MemoryItemDto,
  type MessageNodeDto,
  expandNameMacros,
} from "@parallax/shared";
import * as v from "valibot";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import { getCharacterById, listPersonas } from "../characters/service.ts";
import { decodeStructuredJsonObject } from "../runtime/json-guard.ts";
import {
  type SingleTurnResponseFormat,
  type SingleTurnTextRequest,
  type SingleTurnTextResult,
  completeSingleTurnText,
} from "../runtime/pi-client.ts";
import { stripThinkTags } from "../runtime/think-splitter.ts";
import {
  clearNodeMemoryExtracted,
  getMessageNode,
  getSessionSummary,
  markNodeMemoryExtracted,
  resolveAncestry,
  updateNodeEpisodeSummary,
} from "../sessions/service.ts";
import {
  type ActiveMemoryComparable,
  DEFAULT_RECONCILIATION_LIMIT,
  MAX_CONSOLIDATION_OPS_PER_TURN,
  MAX_EXTRA_SUPERSEDE_TARGETS,
  type MemoryStewardFailureReason,
  type MemoryStewardInput,
  type MemoryStewardOutcome,
  type MemoryStewardRunner,
  type PreparedStagedOp,
  type SemanticMemoryComparable,
  type StagedMemoryOp,
  applyStagedMemoryOpsInTx,
  findReconciliationCandidates,
  findSemanticDuplicateInPool,
  holdersSignature,
  normalizeAndFoldDuplicateCandidate,
  normalizeForSimilarity,
  sortStagedMemoryOpsForConsolidation,
} from "./consolidation.ts";
import { queryActorRestrictedTurnNodeIds } from "./epistemic-ppr.ts";
import {
  type ResolvedSlotProvider,
  bufferToFloat32,
  requestEmbedding,
} from "./embeddings.ts";
import { querySupersededMemoryIds } from "./epistemic-ppr.ts";
import {
  extractKeywordTokens,
  queryAncestryMemoryRows,
} from "./retrieval.ts";
import {
  type MemoryServiceDeps,
  clampUnit,
  nextWriteTimestampMs,
  normalizeMemoryHolders,
  parseEpistemicType,
  parseMemoryHoldersJson,
  parseStrictMemoryHolders,
  resolveEmbeddingSlot,
  resolveMemorySlot,
} from "./vec-store.ts";

export interface MemoryExtractionResult {
  readonly skipped: boolean;
  readonly failed?: boolean;
  readonly createdCount: number;
  readonly edgeCount: number;
  readonly memories: MemoryItemDto[];
  readonly supersededCount?: number;
  readonly skippedOpsCount?: number;
}

export interface ExtractMemoriesOptions {
  readonly steward?: MemoryStewardRunner;
  readonly remoteTimeoutMs?: number;
}

export interface DistillEpisodeSummaryOptions {
  readonly nearHorizonTurns?: number;
  readonly chunkSize?: number;
  readonly signal?: AbortSignal;
}

export interface DistillEpisodeSummaryResult {
  readonly distilled: boolean;
  readonly boundaryNodeId: string | null;
  readonly summary: string | null;
}

interface ExtractedCandidate {
  readonly content: string;
  readonly category: MemoryCategory;
  readonly salience: number;
  readonly fromUser: boolean;
}

function createDefaultHolders(): MemoryHolder[] {
  return ["*"];
}

const MemoryActionSchema = v.picklist(["add", "update", "supersede", "skip"]);

const ExtractedMemoryOpItemSchema = v.pipe(
  v.object({
    action: v.optional(MemoryActionSchema, "add"),
    targetMemoryId: v.optional(
      v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(128)),
    ),
    extraTargetMemoryIds: v.optional(
      v.pipe(
        v.array(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(128))),
        v.maxLength(16),
      ),
    ),
    content: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(400)), ""),
    category: v.optional(MemoryCategorySchema, "episodic"),
    salience: v.optional(
      v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
      0.65,
    ),
    epistemicType: v.optional(EpistemicTypeSchema, "fact"),
    holders: v.optional(MemoryHoldersSchema, createDefaultHolders),
  }),
  v.check(
    (item) =>
      item.action === "skip" || stripThinkTags(item.content).trim().length >= 2,
    "Non-skip memory operations require content of at least 2 characters.",
  ),
);

export const ExtractedMemoriesPayloadSchema = v.object({
  memories: v.array(ExtractedMemoryOpItemSchema),
});

const RawMemoriesEnvelopeSchema = v.object({
  memories: v.array(v.unknown()),
});

const MEMORY_CONTENT_MAX_CHARS = 400;
const MEMORY_TARGET_ID_MAX_CHARS = 128;
const MAX_RAW_MEMORY_ITEMS_SCANNED_MULTIPLIER = 4;

export interface LenientMemoryDecodeResult {
  readonly ops: StagedMemoryOp[];
  readonly skippedMalformedCount: number;
  readonly invalidHoldersCount: number;
  readonly normalizedCategoryCount: number;
  readonly normalizedEpistemicCount: number;
}

function readOptionalMemoryId(raw: unknown): string | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0 || trimmed.length > MEMORY_TARGET_ID_MAX_CHARS) {
    return undefined;
  }
  return trimmed;
}

/**
 * Element-by-element lenient decoder for remote consolidation ops.
 * - Unknown `category` falls back to `classifyMemoryCategory(content)` (default `"episodic"`).
 * - Unknown `epistemicType` falls back to `"fact"`.
 * - Out-of-range `salience` is clamped to `[0, 1]`.
 * - Missing/short content or invalid `action` skips only that entry.
 * - `holders` is strictly **fail-closed**: any present invalid value skips the entry
 *   without ever widening visibility to `["*"]`.
 */
export function decodeLenientMemoryOps(
  rawItems: readonly unknown[],
  maxOps = MAX_CONSOLIDATION_OPS_PER_TURN,
): LenientMemoryDecodeResult {
  const safeMaxOps = Math.max(0, Math.floor(maxOps));
  const scanCap = safeMaxOps * MAX_RAW_MEMORY_ITEMS_SCANNED_MULTIPLIER;
  const ops: StagedMemoryOp[] = [];
  let skippedMalformedCount = 0;
  let invalidHoldersCount = 0;
  let normalizedCategoryCount = 0;
  let normalizedEpistemicCount = 0;

  for (const raw of rawItems.slice(0, scanCap)) {
    if (ops.length >= safeMaxOps) {
      break;
    }
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
      skippedMalformedCount += 1;
      continue;
    }
    const record = raw as Record<string, unknown>;
    let action: "add" | "update" | "supersede" | "skip" = "add";
    if (record.action !== undefined) {
      const parsedAction = v.safeParse(MemoryActionSchema, record.action);
      if (!parsedAction.success) {
        skippedMalformedCount += 1;
        continue;
      }
      action = parsedAction.output;
    }

    const rawSalience =
      typeof record.salience === "number" ? record.salience : 0.65;
    const salience = clampUnit(rawSalience, 0.65);
    const targetMemoryId = readOptionalMemoryId(record.targetMemoryId);

    if (action === "skip") {
      ops.push({
        action: "skip",
        ...(targetMemoryId ? { targetMemoryId } : {}),
        salience,
      });
      continue;
    }

    if (typeof record.content !== "string") {
      skippedMalformedCount += 1;
      continue;
    }
    const content = stripThinkTags(record.content)
      .trim()
      .slice(0, MEMORY_CONTENT_MAX_CHARS)
      .trim();
    if (content.length < 2) {
      skippedMalformedCount += 1;
      continue;
    }

    const holders = parseStrictMemoryHolders(record.holders);
    if (holders === null) {
      skippedMalformedCount += 1;
      invalidHoldersCount += 1;
      continue;
    }

    let category: MemoryCategory = "episodic";
    if (record.category !== undefined) {
      const parsedCategory = v.safeParse(MemoryCategorySchema, record.category);
      if (parsedCategory.success) {
        category = parsedCategory.output;
      } else {
        category = classifyMemoryCategory(content);
        normalizedCategoryCount += 1;
      }
    }

    let epistemicType: "fact" | "belief" | "lie" = "fact";
    if (record.epistemicType !== undefined) {
      const parsedEpistemic = v.safeParse(
        EpistemicTypeSchema,
        record.epistemicType,
      );
      if (parsedEpistemic.success) {
        epistemicType = parsedEpistemic.output;
      } else {
        epistemicType = "fact";
        normalizedEpistemicCount += 1;
      }
    }

    if (action === "update" || action === "supersede") {
      const primaryTarget = targetMemoryId ?? "";
      const extraTargets: string[] = [];
      const seenExtra = new Set<string>(primaryTarget ? [primaryTarget] : []);
      if (Array.isArray(record.extraTargetMemoryIds)) {
        for (const rawId of record.extraTargetMemoryIds.slice(0, 16)) {
          const cleanId = readOptionalMemoryId(rawId);
          if (!cleanId || seenExtra.has(cleanId)) {
            continue;
          }
          seenExtra.add(cleanId);
          extraTargets.push(cleanId);
          if (extraTargets.length >= MAX_EXTRA_SUPERSEDE_TARGETS) {
            break;
          }
        }
      }
      ops.push({
        action,
        targetMemoryId: primaryTarget,
        ...(extraTargets.length > 0 ? { extraTargetMemoryIds: extraTargets } : {}),
        content,
        category,
        salience,
        epistemicType,
        holders,
      });
    } else {
      ops.push({
        action: "add",
        content,
        category,
        salience,
        epistemicType,
        holders,
      });
    }
  }

  return {
    ops,
    skippedMalformedCount,
    invalidHoldersCount,
    normalizedCategoryCount,
    normalizedEpistemicCount,
  };
}

const inFlightExtractionNodes = new WeakMap<SqliteDb, Map<string, number>>();
const inFlightExtractionSessions = new WeakMap<SqliteDb, Map<string, number>>();

function incrementCounter(
  store: WeakMap<SqliteDb, Map<string, number>>,
  db: SqliteDb,
  key: string,
): void {
  let counts = store.get(db);
  if (!counts) {
    counts = new Map<string, number>();
    store.set(db, counts);
  }
  counts.set(key, (counts.get(key) ?? 0) + 1);
}

function decrementCounter(
  store: WeakMap<SqliteDb, Map<string, number>>,
  db: SqliteDb,
  key: string,
): void {
  const counts = store.get(db);
  if (!counts) {
    return;
  }
  const prev = counts.get(key) ?? 0;
  if (prev <= 1) {
    counts.delete(key);
  } else {
    counts.set(key, prev - 1);
  }
}

function trackInFlightExtractionNode(
  db: SqliteDb,
  sessionId: string,
  nodeId: string,
): void {
  incrementCounter(inFlightExtractionNodes, db, nodeId);
  incrementCounter(inFlightExtractionSessions, db, sessionId);
}

function untrackInFlightExtractionNode(
  db: SqliteDb,
  sessionId: string,
  nodeId: string,
): void {
  decrementCounter(inFlightExtractionNodes, db, nodeId);
  decrementCounter(inFlightExtractionSessions, db, sessionId);
}

export function isNodeMemoryExtracting(db: SqliteDb, nodeId: string): boolean {
  return (inFlightExtractionNodes.get(db)?.get(nodeId) ?? 0) > 0;
}

export function getInFlightExtractionCount(
  db: SqliteDb,
  sessionId: string,
): number {
  return inFlightExtractionSessions.get(db)?.get(sessionId) ?? 0;
}

export function getPendingExtractionCount(
  deps: MemoryServiceDeps,
  sessionId: string,
): number {
  const inFlight = getInFlightExtractionCount(deps.db, sessionId);
  const queued = deps.getQueuedExtractionCount?.(sessionId) ?? 0;
  return Math.max(0, inFlight + queued);
}

function classifyMemoryCategory(text: string): MemoryCategory {
  if (
    /(信任|好感|约定|承诺|答应|朋友|同伴|恋人|背叛|仇敌|感谢|关系|凭证|trust|promise|ally|bond|friend|betray|love)/i.test(
      text,
    )
  ) {
    return "relationship";
  }
  if (
    /(星门|观测台|地点|进入|来到|解锁|开启|关闭|警报|天气|子夜|夜晚|风暴|舱室|航道|局势|location|entered|opened|gate|storm|station|unlocked)/i.test(
      text,
    )
  ) {
    return "world_state";
  }
  if (
    /(钥匙|胸针|怀表|密码|暗码|秘密|日志|身份|名字|物品|规则|发现|得知|携带|拥有|key|secret|password|name|brooch|artifact|fact)/i.test(
      text,
    )
  ) {
    return "fact";
  }
  return "episodic";
}

const MEMORY_REMOTE_MAX_TOKENS = 2_048;
const MEMORY_REMOTE_TIMEOUT_MS = 30_000;
const EPISODE_NODE_CHAR_LIMIT = 900;
const EPISODE_SUMMARY_CHAR_LIMIT = 900;

const QUOTE_OPEN_TO_CLOSE: Readonly<Record<string, string>> = {
  "“": "”",
  "‘": "’",
  "「": "」",
  "『": "』",
  "《": "》",
  "（": "）",
  "(": ")",
};
const SENTENCE_DELIMITERS = new Set(["。", "！", "？", "!", "?"]);
const DIALOGUE_OPEN_QUOTES = new Set(["“", "「", "『", '"']);

function splitQuoteAwareSentences(raw: string): string[] {
  const results: string[] = [];
  let current = "";
  const quoteStack: string[] = [];

  const flushCurrent = () => {
    const normalized = current.replace(/\s+/g, " ").trim();
    if (normalized.length >= 6) {
      results.push(normalized);
    }
    current = "";
  };

  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i]!;
    if (ch === "\n" || ch === "\r") {
      quoteStack.length = 0;
      flushCurrent();
      continue;
    }

    const topExpectedClose = quoteStack.at(-1);
    if (ch === '"') {
      current += ch;
      if (topExpectedClose === '"') {
        quoteStack.pop();
        const prevChar = i > 0 ? raw[i - 1]! : "";
        const nextChar = raw.slice(i + 1).trimStart()[0] ?? "";
        if (
          quoteStack.length === 0 &&
          SENTENCE_DELIMITERS.has(prevChar) &&
          (nextChar.length === 0 || DIALOGUE_OPEN_QUOTES.has(nextChar))
        ) {
          flushCurrent();
        }
      } else {
        quoteStack.push('"');
      }
      continue;
    }

    const pairedClose = QUOTE_OPEN_TO_CLOSE[ch];
    if (pairedClose !== undefined) {
      quoteStack.push(pairedClose);
      current += ch;
      continue;
    }

    if (topExpectedClose !== undefined && ch === topExpectedClose) {
      quoteStack.pop();
      current += ch;
      const prevChar = i > 0 ? raw[i - 1]! : "";
      if (quoteStack.length === 0 && SENTENCE_DELIMITERS.has(prevChar)) {
        const nextChar = raw.slice(i + 1).trimStart()[0] ?? "";
        if (nextChar.length === 0 || DIALOGUE_OPEN_QUOTES.has(nextChar)) {
          flushCurrent();
        }
      }
      continue;
    }

    if (quoteStack.length === 0 && SENTENCE_DELIMITERS.has(ch)) {
      current += ch;
      flushCurrent();
      continue;
    }

    current += ch;
  }

  flushCurrent();
  return results;
}

function buildHeuristicCandidate(
  text: string,
  fromUser: boolean,
  starred: boolean,
): ExtractedCandidate {
  const truncated = text.slice(0, 240);
  const category = classifyMemoryCategory(truncated);
  let salience = 0.64;
  if (category === "relationship" || category === "fact") {
    salience += 0.1;
  }
  if (starred) {
    salience += 0.12;
  }
  if (!fromUser) {
    salience += 0.04;
  }
  return {
    content: truncated,
    category,
    salience: clampUnit(salience, 0.7),
    fromUser,
  };
}

function extractHeuristicMemories(
  parentUserNode: MessageNodeDto | null,
  confirmedNode: MessageNodeDto,
): ExtractedCandidate[] {
  const cleanAssistant = stripThinkTags(confirmedNode.content).trim();
  const cleanUser = parentUserNode
    ? stripThinkTags(parentUserNode.content).trim()
    : "";

  const assistantSegments = splitQuoteAwareSentences(cleanAssistant);
  const userSegments = splitQuoteAwareSentences(cleanUser);

  const results: ExtractedCandidate[] = [];
  const seenNormalized = new Set<string>();

  const tryPush = (text: string, fromUser: boolean): boolean => {
    const truncated = text.slice(0, 240);
    const dedupeKey = truncated.normalize("NFKC").toLowerCase();
    if (seenNormalized.has(dedupeKey)) {
      return false;
    }
    seenNormalized.add(dedupeKey);
    results.push(
      buildHeuristicCandidate(truncated, fromUser, confirmedNode.starred),
    );
    return true;
  };

  // Reserve at least 1 of the 3 candidate slots for the user turn when present
  const initialAssistantCap = userSegments.length > 0 ? 2 : 3;
  let assistantAdded = 0;
  for (const seg of assistantSegments) {
    if (assistantAdded >= initialAssistantCap) {
      break;
    }
    if (tryPush(seg, false)) {
      assistantAdded += 1;
    }
  }

  for (const seg of userSegments) {
    if (results.length >= 3) {
      break;
    }
    tryPush(seg, true);
  }

  // Fill any remaining headroom from assistant segments
  for (const seg of assistantSegments) {
    if (results.length >= 3) {
      break;
    }
    tryPush(seg, false);
  }

  if (results.length === 0) {
    const fallback = (cleanAssistant || cleanUser).replace(/\s+/g, " ").trim();
    if (fallback.length >= 2) {
      results.push({
        content: fallback.slice(0, 240),
        category: classifyMemoryCategory(fallback),
        salience: confirmedNode.starred ? 0.8 : 0.6,
        fromUser: cleanAssistant.length === 0 && cleanUser.length > 0,
      });
    }
  }

  return results;
}

const MEMORY_TURN_SNIPPET_MAX_CHARS = 3_200;
const MEMORY_TURN_SNIPPET_HEAD_CHARS = 2_000;
const MEMORY_TURN_SNIPPET_TAIL_CHARS = 1_200;

const KNOWN_MEMORY_REASONS = new Set<string>([
  "ok",
  "json_repaired",
  "lenient_ops_adjusted",
  "invalid_target_memory_id",
  "truncated_length",
  "unbalanced_json",
  "empty_output",
  "missing_json_object",
  "invalid_json",
  "schema_mismatch",
  "timeout",
  "upstream_error",
  "aborted",
  "summary_too_short",
]);

function isHighSurrogate(code: number): boolean {
  return code >= 0xd800 && code <= 0xdbff;
}

function isLowSurrogate(code: number): boolean {
  return code >= 0xdc00 && code <= 0xdfff;
}

function truncateTurnSnippetSafe(raw: string): string {
  if (raw.length <= MEMORY_TURN_SNIPPET_MAX_CHARS) {
    return raw;
  }
  let headEnd = Math.min(raw.length, MEMORY_TURN_SNIPPET_HEAD_CHARS);
  if (
    headEnd > 0 &&
    headEnd < raw.length &&
    isHighSurrogate(raw.charCodeAt(headEnd - 1)) &&
    isLowSurrogate(raw.charCodeAt(headEnd))
  ) {
    headEnd -= 1;
  }
  let tailStart = Math.max(0, raw.length - MEMORY_TURN_SNIPPET_TAIL_CHARS);
  if (
    tailStart > 0 &&
    tailStart < raw.length &&
    isHighSurrogate(raw.charCodeAt(tailStart - 1)) &&
    isLowSurrogate(raw.charCodeAt(tailStart))
  ) {
    tailStart += 1;
  }
  return `${raw.slice(0, headEnd)}\n…[中段省略]…\n${raw.slice(tailStart)}`;
}

function sanitizeMemoryFailureReason(raw: string): MemoryStewardFailureReason {
  const trimmed = raw.trim();
  switch (trimmed) {
    case "truncated_length":
    case "unbalanced_json":
    case "empty_output":
    case "missing_json_object":
    case "invalid_json":
    case "schema_mismatch":
    case "timeout":
    case "upstream_error":
    case "aborted":
      return trimmed;
    default:
      if (/^empty_output(?:_|$)/.test(trimmed)) {
        return "empty_output";
      }
      if (/timed?\s*out|timeout/i.test(trimmed)) {
        return "timeout";
      }
      return "upstream_error";
  }
}

function sanitizeMemoryLogReason(raw: string): string {
  const trimmed = raw.trim();
  if (KNOWN_MEMORY_REASONS.has(trimmed)) {
    return trimmed;
  }
  return sanitizeMemoryFailureReason(trimmed);
}

interface MemoryLogMeta {
  readonly level?: "info" | "warning";
  readonly sessionId?: string;
  readonly nodeId?: string;
  readonly stopReason?: string;
  readonly inputTokens?: number;
  readonly outputTokens?: number;
  readonly latencyMs?: number;
  readonly repaired?: boolean;
  readonly downgradedFrom?: SingleTurnResponseFormat | null;
  readonly validationPath?: string | null;
  readonly action?: "update" | "supersede";
  readonly opsCount?: number;
  readonly createdCount?: number;
  readonly supersededCount?: number;
  readonly skippedOpsCount?: number;
  readonly skippedMalformedCount?: number;
  readonly invalidHoldersCount?: number;
  readonly normalizedCategoryCount?: number;
  readonly normalizedEpistemicCount?: number;
  readonly wrote?: boolean;
}

function logMemoryDiagnostic(
  operation: "extract" | "episode_summary",
  resolved: ResolvedSlotProvider | null,
  reason: string,
  meta: MemoryLogMeta = {},
): void {
  const modelId = resolved
    ? resolved.modelId.trim() || resolved.provider.defaultModel.trim()
    : undefined;
  const record = JSON.stringify({
    component: "memory-extraction",
    operation,
    ...(meta.sessionId !== undefined ? { sessionId: meta.sessionId } : {}),
    ...(meta.nodeId !== undefined ? { nodeId: meta.nodeId } : {}),
    ...(resolved ? { providerId: resolved.provider.id } : {}),
    sourceSlot: "memory",
    ...(resolved ? { providerKind: resolved.provider.kind } : {}),
    ...(modelId !== undefined ? { modelId } : {}),
    reason: sanitizeMemoryLogReason(reason),
    ...(meta.stopReason !== undefined ? { stopReason: meta.stopReason } : {}),
    ...(meta.inputTokens !== undefined ? { inputTokens: meta.inputTokens } : {}),
    ...(meta.outputTokens !== undefined
      ? { outputTokens: meta.outputTokens }
      : {}),
    ...(meta.latencyMs !== undefined ? { latencyMs: meta.latencyMs } : {}),
    ...(meta.repaired !== undefined ? { repaired: meta.repaired } : {}),
    ...(meta.downgradedFrom !== undefined
      ? { downgradedFrom: meta.downgradedFrom }
      : {}),
    ...(meta.validationPath !== undefined
      ? { validationPath: meta.validationPath }
      : {}),
    ...(meta.action !== undefined ? { action: meta.action } : {}),
    ...(meta.opsCount !== undefined ? { opsCount: meta.opsCount } : {}),
    ...(meta.createdCount !== undefined
      ? { createdCount: meta.createdCount }
      : {}),
    ...(meta.supersededCount !== undefined
      ? { supersededCount: meta.supersededCount }
      : {}),
    ...(meta.skippedOpsCount !== undefined
      ? { skippedOpsCount: meta.skippedOpsCount }
      : {}),
    ...(meta.skippedMalformedCount !== undefined
      ? { skippedMalformedCount: meta.skippedMalformedCount }
      : {}),
    ...(meta.invalidHoldersCount !== undefined
      ? { invalidHoldersCount: meta.invalidHoldersCount }
      : {}),
    ...(meta.normalizedCategoryCount !== undefined
      ? { normalizedCategoryCount: meta.normalizedCategoryCount }
      : {}),
    ...(meta.normalizedEpistemicCount !== undefined
      ? { normalizedEpistemicCount: meta.normalizedEpistemicCount }
      : {}),
    ...(meta.wrote !== undefined ? { wrote: meta.wrote } : {}),
  });
  const level = meta.level ?? "warning";
  process.stderr.write(`[parallax-server] ${level}: ${record}\n`);
}

async function completeSingleTurnTextBounded(
  req: SingleTurnTextRequest & { readonly timeoutMs: number },
): Promise<SingleTurnTextResult> {
  const timeoutMs = Math.max(1, Math.floor(req.timeoutMs));
  const timeoutController = new AbortController();
  const timer = setTimeout(() => {
    timeoutController.abort(
      new Error(`Memory request timed out after ${String(timeoutMs)}ms.`),
    );
  }, timeoutMs);
  timer.unref();

  const combinedSignal = req.signal
    ? AbortSignal.any([req.signal, timeoutController.signal])
    : timeoutController.signal;

  const buildAbortResult = (): SingleTurnTextResult =>
    req.signal?.aborted
      ? { text: null, reason: "aborted", aborted: true }
      : { text: null, reason: "timeout", aborted: false };

  if (combinedSignal.aborted) {
    clearTimeout(timer);
    return buildAbortResult();
  }

  const workPromise = completeSingleTurnText({
    ...req,
    timeoutMs,
    signal: combinedSignal,
  });
  workPromise.catch(() => undefined);

  let onAbort: (() => void) | undefined;
  const abortPromise = new Promise<SingleTurnTextResult>((resolve) => {
    onAbort = () => {
      resolve(buildAbortResult());
    };
    combinedSignal.addEventListener("abort", onAbort, { once: true });
  });

  try {
    return await Promise.race([workPromise, abortPromise]);
  } finally {
    clearTimeout(timer);
    if (onAbort) {
      combinedSignal.removeEventListener("abort", onAbort);
    }
  }
}

const MEMORY_CONSOLIDATION_SYSTEM_PROMPT = [
  "You are the objective long-term memory archivist for an interactive roleplay engine.",
  'Compare the latest confirmed turn against the provided Active Memories (Top-12) and output a SINGLE strict JSON object with 0 to 5 atomic durable memory operations (no Markdown fences, no commentary). Returning {"memories":[]} is the expected default whenever a turn contains no lasting state change.',
  'Example JSON output: {"memories":[{"action":"skip","targetMemoryId":"mem_existing_id"},{"action":"add","content":"New NPC A-Tai handed over a waxed-paper box sealed in faded red wax.","category":"episodic","salience":0.88,"epistemicType":"fact","holders":["*"]},{"action":"supersede","targetMemoryId":"mem_old_belief_2","extraTargetMemoryIds":["mem_old_belief_1"],"content":"The character confirmed the brass key is now held by A-Tai rather than lost or stolen.","category":"fact","salience":0.9,"epistemicType":"fact","holders":["*"]},{"action":"add","content":"Player hid brass key #407 inside their coat lining.","category":"fact","salience":0.95,"epistemicType":"fact","holders":["user"]}]}',
  "Hard rules:",
  "1. If an existing identity, occupation, or background fact in Active Memories has NOT changed, either omit it or emit action=\"skip\" with its targetMemoryId. When an existing epistemicType=\"fact\" row OR an ongoing episodic scene/item transfer gains a new detail in this turn (e.g. explaining how to prepare a gift just handed over last turn), PREFER action=\"update\" on that single existing row instead of adding a second competing paraphrase. NEVER re-add duplicate paraphrases in the same turn or across turns.",
  "2. Apply the 10-turns-later durability bar: only add a memory if forgetting it 10+ turns later in a DIFFERENT scene would cause a factual contradiction, broken promise, misplaced key item, forgotten secret/lie/misbelief, or wrong relationship baseline. Skip static lorebook background already fixed before the turn, ordinary scene flow already covered by episode summaries (everyday meals or ordering food, walking/entering a venue, routine transit, casual banter), and fleeting micro-actions, gestures, or emotional reactions (blushing, briefly crying, tugging a sleeve, looking away, pushing a menu card, picking up a check folder before paying). Prioritize newly introduced NPCs, key item transfers or locations, promises/appointments/debts, newly revealed clues, meaningful relationship shifts, genuinely unspoken subjective beliefs (epistemicType=\"belief\"), deliberate deceptions/cover stories (epistemicType=\"lie\"), and player-only secrets (holders=[\"user\"]).",
  "3. MANDATORY DUAL BELIEF & FACT MIRROR CONSOLIDATION + NO SAME-TURN MIRROR: Whenever this turn reverses, retracts, resolves, confirms, narrows, or contradicts a prior claim — OR when a previously unspoken belief (holders=[\"char\"]) is spoken aloud or confessed to the player — emit action=\"supersede\" pointing targetMemoryId at the newest replaced row and list ALL other invalidated/promoted IDs (BOTH stale epistemicType=\"belief\" rows AND any contradicting/mirror epistemicType=\"fact\" or \"lie\" rows, up to 4 IDs) in extraTargetMemoryIds. NO SAME-TURN MIRROR: when a character voices a feeling, guess, or confession aloud in this turn, record it ONCE as holders=[\"*\"] (epistemicType=\"fact\") — do NOT emit a second mirror belief (holders=[\"char\"]) in the same batch paraphrasing the same spoken confession; reserve belief strictly for unspoken inner thoughts still hidden from dialogue.",
  "4. Only use action=\"update\" or \"supersede\" (and extraTargetMemoryIds) with exact memory IDs listed in Active Memories.",
  '5. STRICT HOLDERS EPISTEMIC BOUNDARY: Allowed categories: "episodic" | "fact" | "relationship" | "world_state". Allowed epistemicType: "fact" | "belief" | "lie". Use holders=["*"] ONLY for events explicitly spoken aloud or mutually observable in person by both parties. NEVER label the character\'s unspoken internal monologue, private phone/message notifications unseen by the player, or the character\'s clothing/headset/appearance during a voice-only phone call as ["*"] — mark those ["char"]. NEVER bundle unseen solo or off-screen actions (e.g. logging out, changing clothes, commuting alone) together with phone dialogue or text messages inside one holders=["*"] row: omit transient solo prep or split it into a separate holders=["char"] row. Mark facts known ONLY to the player as ["user"].',
  "6. Stay strictly faithful to the exact scope of what the player actually stated (never over-generalize e.g. 'asked my mother' into 'the whole family knows'). Always refer to the player consistently using the canonical Player name given in the prompt rather than mixing nicknames.",
  '7. DEFAULT to {"memories":[]} for routine RP turns (typically half or more of all turns): do NOT log every turn as an episodic diary entry, and do NOT fill slots just because dialogue happened. When a turn only adds detail to an ongoing scene already present in Active Memories (e.g. continuing the same meal or apology), prefer action="update" on that single row or return {"memories":[]}. Aim for 0 or 1 op on normal transitions (0–2 ops even on active turns), emitting a new "add" only for a genuinely durable state change, and reserve 3–5 ops strictly for dense multi-event turning points.',
  "8. Write each content string concisely in the primary language of the roleplay transcript. Do not invent facts absent from the turn. Output valid JSON only.",
].join("\n");

/**
 * Default MVP `MemoryStewardRunner` implementation: single-shot
 * structured `json_object` consolidation over Top-12 active memories, decoded
 * strictly through `decodeStructuredJsonObject` (`jsonrepair` behind closed
 * structural delimiter guard).
 */
export class SingleShotJsonMemorySteward implements MemoryStewardRunner {
  private readonly deps: MemoryServiceDeps;
  private readonly timeoutMs: number;

  constructor(deps: MemoryServiceDeps, timeoutMs = MEMORY_REMOTE_TIMEOUT_MS) {
    this.deps = deps;
    this.timeoutMs =
      Number.isFinite(timeoutMs) && timeoutMs > 0
        ? Math.floor(timeoutMs)
        : MEMORY_REMOTE_TIMEOUT_MS;
  }

  async planOps(
    input: MemoryStewardInput,
    signal?: AbortSignal,
  ): Promise<MemoryStewardOutcome> {
    const cleanUser = input.parentUserNode
      ? stripThinkTags(input.parentUserNode.content).trim()
      : "";
    const cleanAssistant = stripThinkTags(input.confirmedNode.content).trim();
    const candidatesBlock =
      input.candidates.length > 0
        ? input.candidates
            .map(
              (mem) =>
                `- [${mem.id}] (${mem.category}, ${mem.epistemicType}, holders=${JSON.stringify(mem.holders)}): ${mem.content}`,
            )
            .join("\n")
        : "(none)";

    const userPrompt = [
      `Character / Stage: ${input.charName} | Player: ${input.userName}`,
      `Active Memories (Top-${String(DEFAULT_RECONCILIATION_LIMIT)}):\n${candidatesBlock}`,
      cleanUser.length > 0
        ? `Latest Player Turn:\n${truncateTurnSnippetSafe(cleanUser)}`
        : "",
      `Latest Character Turn:\n${truncateTurnSnippetSafe(cleanAssistant)}`,
    ]
      .filter((part) => part.length > 0)
      .join("\n\n");

    const startedAtMs = Date.now();
    const completion = await completeSingleTurnTextBounded({
      provider: input.resolvedProvider.provider,
      modelId: input.resolvedProvider.modelId,
      systemPrompt: MEMORY_CONSOLIDATION_SYSTEM_PROMPT,
      userPrompt,
      maxTokens: MEMORY_REMOTE_MAX_TOKENS,
      temperature: 0.2,
      timeoutMs: this.timeoutMs,
      reasoningEffort: "off",
      responseFormat: "json_object",
      signal,
      fetchImpl: this.deps.fetchImpl,
      lookupFn: this.deps.lookupFn,
    });
    const latencyMs = Math.max(0, Date.now() - startedAtMs);
    const downgradedFrom: SingleTurnResponseFormat | null =
      completion.downgradedResponseFormat ? "json_object" : null;

    if (completion.aborted || signal?.aborted) {
      return {
        ok: false,
        reason: "aborted",
        aborted: true,
        repaired: false,
        stopReason: completion.stopReason,
        latencyMs,
        inputTokens: completion.usage?.inputTokens,
        outputTokens: completion.usage?.outputTokens,
        downgradedFrom,
      };
    }

    if (completion.text === null) {
      const reason: MemoryStewardFailureReason =
        completion.stopReason === "length"
          ? "truncated_length"
          : sanitizeMemoryFailureReason(completion.reason);
      return {
        ok: false,
        reason,
        aborted: false,
        repaired: false,
        stopReason: completion.stopReason,
        latencyMs,
        inputTokens: completion.usage?.inputTokens,
        outputTokens: completion.usage?.outputTokens,
        downgradedFrom,
      };
    }

    const decoded = decodeStructuredJsonObject({
      raw: completion.text,
      stopReason: completion.stopReason,
      schema: RawMemoriesEnvelopeSchema,
    });
    if (!decoded.ok) {
      return {
        ok: false,
        reason: decoded.reason,
        aborted: false,
        repaired: decoded.repaired,
        stopReason: completion.stopReason,
        latencyMs,
        inputTokens: completion.usage?.inputTokens,
        outputTokens: completion.usage?.outputTokens,
        downgradedFrom,
        validationPath: decoded.validationPath,
      };
    }

    const lenient = decodeLenientMemoryOps(
      decoded.value.memories,
      MAX_CONSOLIDATION_OPS_PER_TURN,
    );
    const hadLenientAdjustments =
      lenient.skippedMalformedCount > 0 ||
      lenient.invalidHoldersCount > 0 ||
      lenient.normalizedCategoryCount > 0 ||
      lenient.normalizedEpistemicCount > 0;
    if (decoded.value.memories.length > 0 && lenient.ops.length === 0) {
      if (hadLenientAdjustments) {
        logMemoryDiagnostic("extract", input.resolvedProvider, "lenient_ops_adjusted", {
          sessionId: input.sessionId,
          nodeId: input.targetNodeId,
          stopReason: completion.stopReason,
          skippedMalformedCount: lenient.skippedMalformedCount,
          invalidHoldersCount: lenient.invalidHoldersCount,
          normalizedCategoryCount: lenient.normalizedCategoryCount,
          normalizedEpistemicCount: lenient.normalizedEpistemicCount,
        });
      }
      return {
        ok: false,
        reason: "schema_mismatch",
        aborted: false,
        repaired: decoded.repaired,
        stopReason: completion.stopReason,
        latencyMs,
        inputTokens: completion.usage?.inputTokens,
        outputTokens: completion.usage?.outputTokens,
        downgradedFrom,
        validationPath: "memories",
      };
    }

    return {
      ok: true,
      ops: lenient.ops,
      repaired: decoded.repaired,
      stopReason: completion.stopReason,
      latencyMs,
      inputTokens: completion.usage?.inputTokens,
      outputTokens: completion.usage?.outputTokens,
      downgradedFrom,
      ...(hadLenientAdjustments
        ? {
            skippedMalformedCount: lenient.skippedMalformedCount,
            invalidHoldersCount: lenient.invalidHoldersCount,
            normalizedCategoryCount: lenient.normalizedCategoryCount,
            normalizedEpistemicCount: lenient.normalizedEpistemicCount,
          }
        : {}),
    };
  }
}

interface RemoteEpisodeSummaryOutcome {
  readonly text: string;
  readonly stopReason?: string;
  readonly inputTokens?: number;
  readonly outputTokens?: number;
  readonly latencyMs: number;
}

async function callRemoteEpisodeSummaryCompletion(
  resolved: ResolvedSlotProvider,
  systemPrompt: string,
  userPrompt: string,
  deps: MemoryServiceDeps,
  signal?: AbortSignal,
  logContext?: { readonly sessionId: string; readonly nodeId: string },
): Promise<RemoteEpisodeSummaryOutcome | null> {
  const startedAtMs = Date.now();
  const result = await completeSingleTurnTextBounded({
    provider: resolved.provider,
    modelId: resolved.modelId,
    systemPrompt,
    userPrompt,
    maxTokens: MEMORY_REMOTE_MAX_TOKENS,
    temperature: 0.2,
    timeoutMs: MEMORY_REMOTE_TIMEOUT_MS,
    reasoningEffort: "off",
    signal,
    fetchImpl: deps.fetchImpl,
    lookupFn: deps.lookupFn,
  });
  const latencyMs = Math.max(0, Date.now() - startedAtMs);
  if (result.text !== null) {
    return {
      text: result.text,
      stopReason: result.stopReason,
      inputTokens: result.usage?.inputTokens,
      outputTokens: result.usage?.outputTokens,
      latencyMs,
    };
  }
  if (!result.aborted) {
    logMemoryDiagnostic("episode_summary", resolved, result.reason, {
      sessionId: logContext?.sessionId,
      nodeId: logContext?.nodeId,
      stopReason: result.stopReason,
      inputTokens: result.usage?.inputTokens,
      outputTokens: result.usage?.outputTokens,
      latencyMs,
    });
  }
  return null;
}

function buildHeuristicOps(
  parentUserNode: MessageNodeDto | null,
  confirmedNode: MessageNodeDto,
): StagedMemoryOp[] {
  return extractHeuristicMemories(parentUserNode, confirmedNode).map(
    (candidate) => ({
      action: "add",
      content: candidate.content,
      category: candidate.category,
      salience: candidate.salience,
      epistemicType: "fact",
      holders: candidate.fromUser ? ["user"] : ["*"],
    }),
  );
}

function resolveSessionMacroNames(
  db: SqliteDb,
  characterId: string,
  personaId: string | null,
): { readonly charName: string; readonly userName: string } {
  const charName = getCharacterById(db, characterId)?.name.trim() || "Assistant";
  const persona = personaId
    ? (listPersonas(db).find((item) => item.id === personaId) ?? null)
    : null;
  const userName = persona?.name.trim() || "User";
  return { charName, userName };
}

function withExpandedNodeMacros(
  node: MessageNodeDto,
  charName: string,
  userName: string,
): MessageNodeDto {
  const expanded = expandNameMacros(node.content, charName, userName);
  return expanded === node.content ? node : { ...node, content: expanded };
}

/**
 * Single-channel Commit-on-Next-Turn memory consolidation,
 * guarded atomically by `message_nodes.memory_extracted_at`.
 * - Remote providers (`kind !== "faux"`): runs `MemoryStewardRunner` against
 *   Top-12 active ancestry memories; transient/parse/schema failures roll back
 *   `memory_extracted_at = NULL` with 0 heuristic rows written (`#5b`).
 * - Valid `{"memories":[]}` remains authoritative empty (`memory_extracted_at` kept).
 * - Unconfigured or `faux` slots keep deterministic quote-aware heuristic fallback.
 * All remote LLM / embedding I/O executes outside SQLite transactions; DB writes commit in <5ms.
 */
export async function extractMemoriesForConfirmedNode(
  deps: MemoryServiceDeps,
  sessionId: string,
  confirmedNodeId: string,
  signal?: AbortSignal,
  options: ExtractMemoriesOptions = {},
): Promise<MemoryExtractionResult> {
  const session = getSessionSummary(deps.db, sessionId);
  if (!session) {
    throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
  }

  const confirmedNode = getMessageNode(deps.db, sessionId, confirmedNodeId);
  if (!confirmedNode) {
    throw new AppError(
      404,
      "MESSAGE_NODE_NOT_FOUND",
      "Confirmed message node not found in this session.",
    );
  }

  // Single-writer atomic idempotency guard on sessions/message_nodes
  const claimTimestampMs = nextWriteTimestampMs();
  const claimed = markNodeMemoryExtracted(
    deps.db,
    confirmedNodeId,
    claimTimestampMs,
  );
  if (!claimed) {
    return {
      skipped: true,
      failed: false,
      createdCount: 0,
      edgeCount: 0,
      memories: [],
    };
  }

  trackInFlightExtractionNode(deps.db, sessionId, confirmedNodeId);
  try {
    const ancestry = resolveAncestry(deps.db, sessionId, confirmedNodeId);
    const ancestryIds = ancestry.map((node) => node.id);
    const parentNode =
      confirmedNode.parentId !== null
        ? (ancestry.find((node) => node.id === confirmedNode.parentId) ?? null)
        : null;

    const { charName, userName } = resolveSessionMacroNames(
      deps.db,
      session.characterId,
      session.personaId,
    );
    const expandedParentNode = parentNode
      ? withExpandedNodeMacros(parentNode, charName, userName)
      : null;
    const expandedConfirmedNode = withExpandedNodeMacros(
      confirmedNode,
      charName,
      userName,
    );

    const resolved = resolveMemorySlot(deps);
    const isRemoteProvider =
      resolved !== null && resolved.provider.kind !== "faux";

    let stagedOps: readonly StagedMemoryOp[];
    let remoteExtractTelemetry: {
      readonly stopReason?: string;
      readonly inputTokens?: number;
      readonly outputTokens?: number;
      readonly latencyMs?: number;
      readonly repaired?: boolean;
      readonly downgradedFrom?: SingleTurnResponseFormat | null;
      readonly opsCount: number;
    } | null = null;
    if (isRemoteProvider) {
      const cleanUser = expandedParentNode
        ? stripThinkTags(expandedParentNode.content).trim()
        : "";
      const cleanAssistant = stripThinkTags(expandedConfirmedNode.content).trim();
      const reconciliationCandidates = await findReconciliationCandidates(
        deps.db,
        deps,
        {
          sessionId,
          characterId: session.characterId,
          ancestryNodeIds: ancestryIds,
          queryText: cleanUser || cleanAssistant || charName,
          contextQueryText: cleanUser ? cleanAssistant : undefined,
          limit: DEFAULT_RECONCILIATION_LIMIT,
          signal,
        },
      );
      if (signal?.aborted) {
        clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
        return {
          skipped: true,
          createdCount: 0,
          edgeCount: 0,
          memories: [],
        };
      }

      const steward =
        options.steward ??
        new SingleShotJsonMemorySteward(deps, options.remoteTimeoutMs);
      const outcome = await steward.planOps(
        {
          sessionId,
          characterId: session.characterId,
          targetNodeId: confirmedNodeId,
          charName,
          userName,
          parentUserNode: expandedParentNode,
          confirmedNode: expandedConfirmedNode,
          candidates: reconciliationCandidates,
          resolvedProvider: resolved,
        },
        signal,
      );

      if (!outcome.ok) {
        if (!outcome.aborted) {
          logMemoryDiagnostic("extract", resolved, outcome.reason, {
            sessionId,
            nodeId: confirmedNodeId,
            stopReason: outcome.stopReason,
            inputTokens: outcome.inputTokens,
            outputTokens: outcome.outputTokens,
            latencyMs: outcome.latencyMs,
            repaired: outcome.repaired,
            downgradedFrom: outcome.downgradedFrom ?? null,
            validationPath: outcome.validationPath ?? null,
          });
        }
        // Roll back claim on remote failure so subsequent turns retry cleanly.
        clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
        return {
          skipped: outcome.aborted,
          failed: !outcome.aborted,
          createdCount: 0,
          edgeCount: 0,
          memories: [],
        };
      }

      if (outcome.repaired) {
        logMemoryDiagnostic("extract", resolved, "json_repaired", {
          sessionId,
          nodeId: confirmedNodeId,
          stopReason: outcome.stopReason,
          inputTokens: outcome.inputTokens,
          outputTokens: outcome.outputTokens,
          latencyMs: outcome.latencyMs,
          repaired: true,
          downgradedFrom: outcome.downgradedFrom ?? null,
          validationPath: null,
        });
      }
      if (
        (outcome.skippedMalformedCount ?? 0) > 0 ||
        (outcome.invalidHoldersCount ?? 0) > 0 ||
        (outcome.normalizedCategoryCount ?? 0) > 0 ||
        (outcome.normalizedEpistemicCount ?? 0) > 0
      ) {
        logMemoryDiagnostic("extract", resolved, "lenient_ops_adjusted", {
          sessionId,
          nodeId: confirmedNodeId,
          stopReason: outcome.stopReason,
          skippedMalformedCount: outcome.skippedMalformedCount,
          invalidHoldersCount: outcome.invalidHoldersCount,
          normalizedCategoryCount: outcome.normalizedCategoryCount,
          normalizedEpistemicCount: outcome.normalizedEpistemicCount,
        });
      }
      remoteExtractTelemetry = {
        stopReason: outcome.stopReason,
        inputTokens: outcome.inputTokens,
        outputTokens: outcome.outputTokens,
        latencyMs: outcome.latencyMs,
        repaired: outcome.repaired,
        downgradedFrom: outcome.downgradedFrom ?? null,
        opsCount: outcome.ops.length,
      };
      stagedOps = outcome.ops;
    } else {
      stagedOps = buildHeuristicOps(expandedParentNode, expandedConfirmedNode);
    }

    if (signal?.aborted) {
      clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
      return {
        skipped: true,
        failed: false,
        createdCount: 0,
        edgeCount: 0,
        memories: [],
      };
    }

    if (stagedOps.length === 0) {
      // Valid authoritative empty {"memories":[]} keeps memory_extracted_at stamped.
      if (remoteExtractTelemetry !== null) {
        logMemoryDiagnostic("extract", resolved, "ok", {
          level: "info",
          sessionId,
          nodeId: confirmedNodeId,
          stopReason: remoteExtractTelemetry.stopReason,
          inputTokens: remoteExtractTelemetry.inputTokens,
          outputTokens: remoteExtractTelemetry.outputTokens,
          latencyMs: remoteExtractTelemetry.latencyMs,
          repaired: remoteExtractTelemetry.repaired,
          downgradedFrom: remoteExtractTelemetry.downgradedFrom,
          opsCount: 0,
          createdCount: 0,
          supersededCount: 0,
          skippedOpsCount: 0,
        });
      }
      return {
        skipped: false,
        failed: false,
        createdCount: 0,
        edgeCount: 0,
        memories: [],
        supersededCount: 0,
        skippedOpsCount: 0,
      };
    }

    // Load active ancestry memories outside tx to skip embedding duplicate/skip ops before entering BEGIN IMMEDIATE.
    const rawAncestryRows = queryAncestryMemoryRows(
      deps.db,
      sessionId,
      session.characterId,
      ancestryIds,
    );
    const supersededIds = querySupersededMemoryIds(
      deps.db,
      sessionId,
      rawAncestryRows.map((row) => row.id),
      ancestryIds,
    );
    const activeRows = rawAncestryRows.filter((row) => !supersededIds.has(row.id));
    const activeRowById = new Map(activeRows.map((row) => [row.id, row]));
    const preFoldPool: ActiveMemoryComparable[] = activeRows.map((row) => ({
      id: row.id,
      content: row.content,
      epistemicType: parseEpistemicType(row.epistemic_type),
      holders: parseMemoryHoldersJson(row.holders_json),
    }));
    const semanticPool: SemanticMemoryComparable[] = [];
    for (const row of activeRows) {
      const vec = bufferToFloat32(row.embedding_blob);
      if (!vec || vec.length === 0) {
        continue;
      }
      semanticPool.push({
        id: row.id,
        epistemicType: parseEpistemicType(row.epistemic_type),
        holders: parseMemoryHoldersJson(row.holders_json),
        category: row.category as MemoryCategory,
        vector: vec,
        sameBatch: false,
      });
    }
    const preSuperseded = new Set<string>();
    const removeFromPrePools = (id: string) => {
      const fIdx = preFoldPool.findIndex((entry) => entry.id === id);
      if (fIdx !== -1) {
        preFoldPool.splice(fIdx, 1);
      }
      const sIdx = semanticPool.findIndex((entry) => entry.id === id);
      if (sIdx !== -1) {
        semanticPool.splice(sIdx, 1);
      }
    };

    const embeddingSlot = resolveEmbeddingSlot(deps);
    const preparedOps: PreparedStagedOp[] = [];
    const invalidTargetWarnings: Array<{
      readonly action: "update" | "supersede";
      readonly reason: string;
    }> = [];

    // Stable-sort valid update/supersede before invalid-target fallbacks,
    // add, and skip so `[add, supersede]` twin pairs fold the redundant `add` cleanly.
    const activeIdSet = new Set(activeRowById.keys());
    const orderedStagedOps = sortStagedMemoryOpsForConsolidation(
      stagedOps,
      activeIdSet,
    );

    for (const op of orderedStagedOps) {
      if (op.action === "skip") {
        preparedOps.push({ op });
        continue;
      }
      const cleanContent = stripThinkTags(op.content).trim();
      if (cleanContent.length < 2) {
        preparedOps.push({ op });
        continue;
      }
      const holders = normalizeMemoryHolders(op.holders);
      const epistemicType = parseEpistemicType(op.epistemicType);

      let isValidSupersedeOrUpdate = false;
      let validPrimaryTargetId: string | null = null;
      const validExtraTargetIds: string[] = [];

      if (op.action === "update" || op.action === "supersede") {
        const targetId = op.targetMemoryId.trim();
        const target =
          targetId.length > 0 && !preSuperseded.has(targetId)
            ? activeRowById.get(targetId)
            : undefined;
        if (target) {
          const seenExtra = new Set<string>([target.id]);
          let extraChecked = 0;
          for (const rawExtra of op.extraTargetMemoryIds ?? []) {
            const extraId = rawExtra.trim();
            if (extraId.length === 0 || seenExtra.has(extraId)) {
              continue;
            }
            seenExtra.add(extraId);
            extraChecked += 1;
            if (!preSuperseded.has(extraId) && activeRowById.has(extraId)) {
              validExtraTargetIds.push(extraId);
            }
            if (extraChecked >= MAX_EXTRA_SUPERSEDE_TARGETS) {
              break;
            }
          }
          const sameNoOp =
            validExtraTargetIds.length === 0 &&
            normalizeForSimilarity(cleanContent) ===
              normalizeForSimilarity(target.content) &&
            epistemicType === parseEpistemicType(target.epistemic_type) &&
            holdersSignature(holders) ===
              holdersSignature(parseMemoryHoldersJson(target.holders_json));
          if (sameNoOp) {
            preparedOps.push({ op });
            continue;
          }
          isValidSupersedeOrUpdate = true;
          validPrimaryTargetId = target.id;
        }
      }

      if (!isValidSupersedeOrUpdate) {
        const jaccardFolded = normalizeAndFoldDuplicateCandidate(
          {
            action: "add",
            content: cleanContent,
            category: op.category,
            salience: op.salience,
            epistemicType,
            holders,
          },
          preFoldPool,
        );
        if (jaccardFolded.action === "skip") {
          preparedOps.push({ op });
          continue;
        }
      }

      // Remote embedding strictly OUTSIDE `BEGIN IMMEDIATE` (`I-6`).
      const embedding = await requestEmbedding(cleanContent, embeddingSlot, {
        fetchImpl: deps.fetchImpl,
        lookupFn: deps.lookupFn,
        signal,
        taskType: "RETRIEVAL_DOCUMENT",
      });
      if (signal?.aborted) {
        clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
        return {
          skipped: true,
          createdCount: 0,
          edgeCount: 0,
          memories: [],
        };
      }

      // Out-of-transaction vector cosine fast-fold for `add` (and degraded invalid-target ops).
      if (!isValidSupersedeOrUpdate && embedding !== null) {
        const semanticDup = findSemanticDuplicateInPool(
          {
            category: op.category,
            epistemicType,
            holders,
            vector: embedding.vector,
          },
          semanticPool,
        );
        if (semanticDup !== null) {
          if (op.action === "update" || op.action === "supersede") {
            invalidTargetWarnings.push({
              action: op.action,
              reason: "invalid_target_memory_id",
            });
          }
          preparedOps.push({
            op: {
              action: "skip",
              targetMemoryId: semanticDup.targetMemoryId,
              salience: op.salience,
            },
          });
          continue;
        }
      }

      const memoryId = createId("mem");
      if (isValidSupersedeOrUpdate && validPrimaryTargetId !== null) {
        for (const oldId of [validPrimaryTargetId, ...validExtraTargetIds]) {
          preSuperseded.add(oldId);
          removeFromPrePools(oldId);
        }
      }
      preFoldPool.push({
        id: memoryId,
        content: cleanContent,
        epistemicType,
        holders,
      });
      if (embedding !== null && embedding.vector.length > 0) {
        semanticPool.push({
          id: memoryId,
          epistemicType,
          holders,
          category: op.category,
          vector: embedding.vector,
          sameBatch: true,
        });
      }
      preparedOps.push({
        op,
        memoryId,
        embedding,
        tokens: extractKeywordTokens(cleanContent),
      });
    }

    if (signal?.aborted) {
      clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
      return {
        skipped: true,
        createdCount: 0,
        edgeCount: 0,
        memories: [],
      };
    }

    const txResult = runImmediateTransaction(deps.db, (conn) => {
      const currentNode = conn
        .prepare(
          `SELECT memory_extracted_at, content
           FROM message_nodes
           WHERE id = ? AND session_id = ?`,
        )
        .get(confirmedNodeId, sessionId) as
        | { memory_extracted_at: number | null; content: string }
        | undefined;
      if (
        !currentNode ||
        currentNode.memory_extracted_at !== claimTimestampMs ||
        currentNode.content !== confirmedNode.content
      ) {
        return null;
      }

      return applyStagedMemoryOpsInTx(conn, {
        sessionId,
        characterId: session.characterId,
        targetNodeId: confirmedNodeId,
        ancestryNodeIds: ancestryIds,
        ops: preparedOps,
        forceDisableVec: deps.forceDisableVec,
        onInvalidTargetMemoryId: ({ action, reason }) => {
          invalidTargetWarnings.push({ action, reason });
        },
      });
    });

    if (txResult === null) {
      return {
        skipped: true,
        failed: false,
        createdCount: 0,
        edgeCount: 0,
        memories: [],
      };
    }

    for (const warning of invalidTargetWarnings) {
      logMemoryDiagnostic("extract", resolved, warning.reason, {
        sessionId,
        nodeId: confirmedNodeId,
        action: warning.action,
      });
    }

    if (remoteExtractTelemetry !== null) {
      logMemoryDiagnostic("extract", resolved, "ok", {
        level: "info",
        sessionId,
        nodeId: confirmedNodeId,
        stopReason: remoteExtractTelemetry.stopReason,
        inputTokens: remoteExtractTelemetry.inputTokens,
        outputTokens: remoteExtractTelemetry.outputTokens,
        latencyMs: remoteExtractTelemetry.latencyMs,
        repaired: remoteExtractTelemetry.repaired,
        downgradedFrom: remoteExtractTelemetry.downgradedFrom,
        opsCount: remoteExtractTelemetry.opsCount,
        createdCount: txResult.createdCount,
        supersededCount: txResult.supersededCount,
        skippedOpsCount: txResult.skippedCount,
      });
    }

    return {
      skipped: false,
      failed: false,
      createdCount: txResult.createdCount,
      edgeCount: txResult.edgeCount,
      memories: txResult.memories,
      supersededCount: txResult.supersededCount,
      skippedOpsCount: txResult.skippedCount,
    };
  } catch (err) {
    try {
      clearNodeMemoryExtracted(deps.db, confirmedNodeId, claimTimestampMs);
    } catch {
      // Ignore rollback error if DB is already closing or node was deleted
    }
    throw err;
  } finally {
    untrackInFlightExtractionNode(deps.db, sessionId, confirmedNodeId);
  }
}

function sanitizeInlineSpeakerLabel(raw: string, fallback: string): string {
  const clean = raw.replace(/\s+/g, " ").trim();
  return clean.length > 0 ? clean : fallback;
}

function formatExpandedVisibleNodeContent(
  node: MessageNodeDto,
  charName: string,
  userName: string,
): string {
  // Strip assistant `<think>` BEFORE expanding macros (mirrors compiler-history.ts).
  const visible =
    node.role === "assistant"
      ? stripThinkTags(node.content).trim()
      : node.content.trim();
  return expandNameMacros(visible, charName, userName).trim();
}

function buildDeterministicEpisodeSummary(
  chunk: readonly MessageNodeDto[],
  userName = "玩家",
  charName = "角色",
): string {
  const safeUser = sanitizeInlineSpeakerLabel(userName, "玩家");
  const safeChar = sanitizeInlineSpeakerLabel(charName, "角色");
  const highlights: string[] = [];
  for (const node of chunk) {
    const clean = formatExpandedVisibleNodeContent(node, charName, userName)
      .replace(/\s+/g, " ")
      .trim();
    if (clean.length === 0) {
      continue;
    }
    const snippet = clean.length > 48 ? `${clean.slice(0, 48)}…` : clean;
    const roleLabel = node.role === "user" ? safeUser : safeChar;
    highlights.push(`${roleLabel}：${snippet}`);
    if (highlights.length >= 4) {
      break;
    }
  }
  const joined = highlights.join("；");
  return joined.length > 0
    ? joined.slice(0, 360)
    : "本阶段剧情已推进并完成节点归档。";
}

export function buildEpisodeSummarySystemPrompt(
  safeCharLabel: string,
  safeUserLabel: string,
): string {
  const charJson = JSON.stringify(safeCharLabel);
  const userJson = JSON.stringify(safeUserLabel);
  return [
    `Summarize this roleplay segment as a cohesive narrative checkpoint strictly from ${charJson}'s epistemic perspective (~200–350 Chinese characters if the transcript is Chinese, or ~140–240 English words if English) in the transcript's primary language.`,
    `Include ONLY events ${charJson} directly witnessed, heard, participated in, or privately did/thought.`,
    `Cover: (1) stated time/location and who is present or departing, (2) key plot beats, decisions, and causal sequence known to ${charJson}, (3) concrete items, clues, numbers, promises, or unresolved hooks known to ${charJson} (if ${charJson} lied or kept a secret from ${userJson}, briefly distinguish ${charJson}'s private truth from the spoken cover story), and (4) meaningful emotional or relationship shifts (briefly noting any key spoken revelation).`,
    `Epistemic privacy rule: STRICTLY OMIT any solo actions, inner thoughts, concealed items, document/receipt/code numbers, names, or off-screen scenes of ${userJson} (or other absent parties) that occurred while ${charJson} was absent, asleep, looking away, or otherwise unable to perceive them—do NOT hint that ${userJson} hid something or kept a secret.`,
    `Always preserve the exact player name ${userJson} and named characters (including ${charJson}) instead of replacing them with anonymous labels like "对方" or "熟人".`,
    `Stay strictly grounded in locations and facts stated in the transcript—do not invent or swap locations, fabricate facts, or add meta commentary. Output plain text only.`,
  ].join(" ");
}

/**
 * Distills an immutable Episode Chunk Summary for the latest un-summarized older chunk
 * outside the near-horizon window, anchoring it directly onto the chunk's boundary message_node.
 */
export async function maybeDistillEpisodeSummary(
  deps: MemoryServiceDeps,
  sessionId: string,
  options: DistillEpisodeSummaryOptions = {},
): Promise<DistillEpisodeSummaryResult> {
  const session = getSessionSummary(deps.db, sessionId);
  if (!session) {
    throw new AppError(404, "SESSION_NOT_FOUND", "Session not found.");
  }

  const nearHorizonTurns = Math.max(
    1,
    Math.floor(options.nearHorizonTurns ?? 12),
  );
  const chunkSize = Math.max(2, Math.floor(options.chunkSize ?? 8));

  const ancestry = resolveAncestry(deps.db, sessionId);
  // Align chunk boundaries with compiler-history.ts non-empty dialog turn counting.
  const dialogEntries: Array<{
    readonly ancestryIndex: number;
    readonly node: MessageNodeDto;
  }> = [];
  for (let i = 0; i < ancestry.length; i += 1) {
    const node = ancestry[i];
    if (!node || (node.role !== "user" && node.role !== "assistant")) {
      continue;
    }
    const visible =
      node.role === "assistant"
        ? stripThinkTags(node.content).trim()
        : node.content.trim();
    if (visible.length > 0) {
      dialogEntries.push({ ancestryIndex: i, node });
    }
  }

  const horizonCutoff = dialogEntries.length - nearHorizonTurns;
  if (horizonCutoff < chunkSize) {
    return {
      distilled: false,
      boundaryNodeId: null,
      summary: null,
    };
  }

  let targetBoundaryIdx = -1;
  for (let idx = chunkSize - 1; idx < horizonCutoff; idx += chunkSize) {
    const boundaryNode = dialogEntries[idx]?.node;
    if (
      boundaryNode &&
      (boundaryNode.episodeSummary === null ||
        boundaryNode.episodeSummary.trim().length === 0)
    ) {
      targetBoundaryIdx = idx;
    }
  }

  if (targetBoundaryIdx === -1) {
    return {
      distilled: false,
      boundaryNodeId: null,
      summary: null,
    };
  }

  const chunkEntries = dialogEntries.slice(
    targetBoundaryIdx - chunkSize + 1,
    targetBoundaryIdx + 1,
  );
  const rawChunk = chunkEntries.map((entry) => entry.node);
  const boundaryEntry = dialogEntries[targetBoundaryIdx]!;
  const boundaryNode = boundaryEntry.node;
  // Guard all ancestry nodes from root through boundary so editing an earlier empty/system
  // node into a dialog turn while the remote call is in flight rejects the shifted write.
  const expectedChunkVersions = ancestry
    .slice(0, boundaryEntry.ancestryIndex + 1)
    .map((node) => ({
      id: node.id,
      version: node.version,
    }));
  const prevBoundaryAncestryIndex =
    targetBoundaryIdx >= chunkSize
      ? dialogEntries[targetBoundaryIdx - chunkSize]!.ancestryIndex
      : -1;
  const legacyInteriorSummaryNodeIds = ancestry
    .slice(prevBoundaryAncestryIndex + 1, boundaryEntry.ancestryIndex)
    .filter(
      (node) =>
        node.episodeSummary !== null && node.episodeSummary.trim().length > 0,
    )
    .map((node) => node.id);

  const { charName, userName } = resolveSessionMacroNames(
    deps.db,
    session.characterId,
    session.personaId,
  );
  const safeUserLabel = sanitizeInlineSpeakerLabel(userName, "User");
  const safeCharLabel = sanitizeInlineSpeakerLabel(charName, "Assistant");

  let summary: string | null = null;
  let remoteSummaryMeta: RemoteEpisodeSummaryOutcome | null = null;
  const resolved = resolveMemorySlot(deps);
  const isRemoteProvider = resolved !== null && resolved.provider.kind !== "faux";
  if (isRemoteProvider) {
    const transcript = rawChunk
      .map((node) => {
        const clean = formatExpandedVisibleNodeContent(node, charName, userName);
        const speaker =
          node.role === "user"
            ? `user (${safeUserLabel})`
            : `assistant (${safeCharLabel})`;
        return `${speaker}: ${clean.slice(0, EPISODE_NODE_CHAR_LIMIT)}`;
      })
      .join("\n");
    const remote = await callRemoteEpisodeSummaryCompletion(
      resolved,
      buildEpisodeSummarySystemPrompt(safeCharLabel, safeUserLabel),
      transcript,
      deps,
      options.signal,
      { sessionId, nodeId: boundaryNode.id },
    );
    if (options.signal?.aborted) {
      return {
        distilled: false,
        boundaryNodeId: null,
        summary: null,
      };
    }
    if (remote !== null) {
      const cleanedRemote = stripThinkTags(remote.text).trim();
      if (cleanedRemote.length >= 4) {
        summary = cleanedRemote.slice(0, EPISODE_SUMMARY_CHAR_LIMIT);
        remoteSummaryMeta = remote;
      } else {
        logMemoryDiagnostic("episode_summary", resolved, "summary_too_short", {
          sessionId,
          nodeId: boundaryNode.id,
          stopReason: remote.stopReason,
          inputTokens: remote.inputTokens,
          outputTokens: remote.outputTokens,
          latencyMs: remote.latencyMs,
        });
      }
    }
    // Transient remote provider failures must leave episode_summary = NULL
    // for automatic next-turn retry instead of permanently locking a truncated fallback.
    if (summary === null) {
      return {
        distilled: false,
        boundaryNodeId: null,
        summary: null,
      };
    }
  }

  if (options.signal?.aborted) {
    return {
      distilled: false,
      boundaryNodeId: null,
      summary: null,
    };
  }

  let finalSummary = summary;
  if (finalSummary === null) {
    const restrictedTurnIds = queryActorRestrictedTurnNodeIds(
      deps.db,
      sessionId,
      ancestry.map((node) => node.id),
    );
    const visibleChunk =
      restrictedTurnIds.size > 0
        ? rawChunk.filter((node) => !restrictedTurnIds.has(node.id))
        : rawChunk;
    finalSummary = buildDeterministicEpisodeSummary(
      visibleChunk,
      userName,
      charName,
    );
  }
  // Single-writer boundary: update message_nodes.episode_summary via sessions service
  const wrote = updateNodeEpisodeSummary(
    deps.db,
    boundaryNode.id,
    finalSummary,
    {
      onlyIfEmpty: true,
      expectedChunkVersions,
      ...(legacyInteriorSummaryNodeIds.length > 0
        ? { clearSupersededSummaryNodeIds: legacyInteriorSummaryNodeIds }
        : {}),
    },
  );

  if (remoteSummaryMeta !== null) {
    logMemoryDiagnostic("episode_summary", resolved, "ok", {
      level: "info",
      sessionId,
      nodeId: boundaryNode.id,
      stopReason: remoteSummaryMeta.stopReason,
      inputTokens: remoteSummaryMeta.inputTokens,
      outputTokens: remoteSummaryMeta.outputTokens,
      latencyMs: remoteSummaryMeta.latencyMs,
      wrote,
    });
  }

  return {
    distilled: wrote,
    boundaryNodeId: wrote ? boundaryNode.id : null,
    summary: wrote ? finalSummary : null,
  };
}
