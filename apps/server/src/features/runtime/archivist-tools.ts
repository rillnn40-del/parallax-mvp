import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import {
  type EpistemicType,
  type LorebookDto,
  type MemoryCategory,
  type RetrievedTraceRef,
  expandNameMacros,
} from "@parallax/shared";
import * as v from "valibot";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import {
  MAX_MUST_INCLUDE_TERMS,
  MAX_MUST_INCLUDE_TERM_CHARS,
  type MustIncludeStatus,
  normalizeMustIncludeTerms,
} from "../lorebooks/bm25f-retriever.ts";
import {
  DEFAULT_LORE_MIN_COSINE,
  LORE_QUERY_EMBED_TIMEOUT_MS,
  hybridSearchLorebooks,
  shouldSkipRemoteLoreEmbedding,
} from "../lorebooks/hybrid-search.ts";
import {
  hasIndexedLorebookEntryEmbeddings,
  resolveEffectiveEmbeddingModelId,
} from "../lorebooks/index-store.ts";
import {
  LOREBOOK_SNIPPET_MAX_CHARS,
  MAX_LOREBOOK_ENTRY_TOKENS,
  MAX_LOREBOOK_FULL_ENTRY_TOKENS,
  expandLorebookEntryDetail,
  getLorebookEntryById,
  scorePlainTextRelevance,
  truncateCodePoints,
} from "../lorebooks/search.ts";
import {
  RERANK_MAX_DOCUMENTS,
  formatLorebookRerankDocument,
  rerankCandidates,
} from "../lorebooks/reranker.ts";
import { type EmbeddingResult, type ResolvedSlotProvider, requestEmbedding } from "../memory/embeddings.ts";
import { resolveSlotProvider } from "../providers/service.ts";
import {
  type MemoryServiceDeps,
  isMemoryVisibleToActor,
  queryActorRestrictedTurnNodeIds,
  retrieveAncestryMemories,
} from "../memory/service.ts";
import { resolveEmbeddingSlot } from "../memory/vec-store.ts";
import { stripThinkTags } from "./think-splitter.ts";

/** Frozen read-only tool contract in canonical `name ASC` order. */
type ArchivistToolSchema = AgentTool["parameters"];

export const ARCHIVIST_TOOL_NAMES = Object.freeze([
  "read_entry",
  "search_archive",
] as const);

export type ArchivistToolName = (typeof ARCHIVIST_TOOL_NAMES)[number];
export type ArchiveSearchScope = "all" | "lorebook" | "memory" | "past_turns";

/** Decoupled query embedding timeout before lexical/FTS5 fallback. */
export const ARCHIVIST_QUERY_EMBED_TIMEOUT_MS = LORE_QUERY_EMBED_TIMEOUT_MS;

const PAST_TURN_MAX_CHARS = 400;
const MAX_QUERY_CHARS = 160;
const MAX_ID_CHARS = 120;
const MAX_CHAR_OFFSET = 200_000;
export const DEFAULT_SEARCH_LIMIT = 10;
export const MAX_SEARCH_LIMIT = 15;
export const MAX_SECONDARY_SCOPE_LIMIT = 6;
const DEFAULT_PAST_TURN_RADIUS = 2;
const MAX_PAST_TURN_RADIUS = 4;

const WRAP_QUOTE_PAIRS: ReadonlyArray<readonly [string, string]> = [
  ['"', '"'],
  ["'", "'"],
  ["`", "`"],
  ["“", "”"],
  ["‘", "’"],
  ["「", "」"],
  ["『", "』"],
  ["《", "》"],
  ["【", "】"],
];

export interface OutOfWindowTurnRecord {
  readonly nodeId: string;
  readonly turnIndex: number;
  readonly role: "user" | "assistant";
  readonly rawContent: string;
}

export interface ArchivistToolContext {
  readonly sessionId: string;
  readonly books: readonly LorebookDto[];
  readonly memoryDeps: MemoryServiceDeps;
  readonly ancestryNodeIds: readonly string[];
  readonly outOfWindowTurns: readonly OutOfWindowTurnRecord[];
  /** Verbatim near-window node IDs excluded from non-persistent memory search. */
  readonly excludeInWindowNodeIds?: ReadonlySet<string> | readonly string[];
  /** Authoritative count of durable/out-of-window actor-visible memories; `0` triggers zero-HTTP short-circuit. */
  readonly persistentOrOutOfWindowMemoryCount?: number;
  readonly alreadyInjectedLoreIds: ReadonlySet<string>;
  readonly alreadyInjectedMemoryIds?: ReadonlySet<string>;
  readonly mutedLoreIds: ReadonlySet<string>;
  readonly catalogEntryIds?: ReadonlySet<string>;
  readonly charName: string;
  readonly userName: string;
  readonly turnSeed: string;
  readonly calibrationFactor: number;
  readonly queryEmbeddingTimeoutMs?: number;
  readonly getPrecomputedQueryEmbedding?: (
    toolCallId: string,
  ) =>
    | {
        readonly embedding: EmbeddingResult | null;
        readonly timedOut: boolean;
      }
    | undefined;
  readonly resolveRerankSlot?: () => ResolvedSlotProvider | null;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export type StructuredLoreEntryPayload = {
  id: string;
  lorebookId: string;
  bookName: string;
  title: string;
  keys: string[];
  content: string;
  snippet120: string;
  truncated: boolean;
  tokens: number;
  totalChars?: number;
  sliceStart?: number;
  sliceEnd?: number;
  nextCharOffset?: number | null;
  kwicSnippet?: string;
};

export type StructuredMemoryHit = {
  id: string;
  category: MemoryCategory;
  epistemicType: EpistemicType;
  salience: number;
  sourceNodeId: string | null;
  isOutsideNearWindow: boolean;
  content: string;
  snippet120: string;
};

export type StructuredPastTurnHit = {
  nodeId: string;
  turnIndex: number;
  role: "user" | "assistant";
  content: string;
  snippet120: string;
};

export type SearchArchiveStructuredContent = {
  kind: "search_archive";
  query: string;
  scope: ArchiveSearchScope;
  lorebookHits: StructuredLoreEntryPayload[];
  memoryHits: StructuredMemoryHit[];
  pastTurnHits: StructuredPastTurnHit[];
  memoryShortCircuited?: boolean;
  mustIncludeTerms?: string[];
  mustIncludeStatus?: MustIncludeStatus;
};

export type ReadEntryStructuredContent =
  | {
      kind: "read_entry";
      entryKind: "lorebook";
      id: string;
      found: boolean;
      entry: StructuredLoreEntryPayload | null;
    }
  | {
      kind: "read_entry";
      entryKind: "past_turn";
      id: string;
      windowRadius: number;
      turns: StructuredPastTurnHit[];
    };

export type ArchivistToolStructuredContent =
  | SearchArchiveStructuredContent
  | ReadEntryStructuredContent;

export interface ArchivistToolDetails {
  readonly query: string;
  readonly hitCount: number;
  readonly refs: readonly RetrievedTraceRef[];
}

export type ArchivistToolResultWithStructured =
  AgentToolResult<ArchivistToolDetails> & {
    readonly structuredContent?: ArchivistToolStructuredContent;
    readonly isError?: boolean;
  };

const ReadEntryArgsSchema = v.strictObject({
  kind: v.picklist(["lorebook", "past_turn"]),
  id: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(MAX_ID_CHARS)),
  windowRadius: v.optional(
    v.pipe(
      v.number(),
      v.integer(),
      v.minValue(0),
      v.maxValue(MAX_PAST_TURN_RADIUS),
    ),
    DEFAULT_PAST_TURN_RADIUS,
  ),
  charOffset: v.optional(
    v.pipe(
      v.number(),
      v.integer(),
      v.minValue(0),
      v.maxValue(MAX_CHAR_OFFSET),
    ),
    0,
  ),
});

const SearchArchiveArgsSchema = v.strictObject({
  query: v.pipe(
    v.string(),
    v.trim(),
    v.minLength(1),
    v.maxLength(MAX_QUERY_CHARS),
  ),
  scope: v.optional(
    v.picklist(["all", "lorebook", "memory", "past_turns"]),
    "all",
  ),
  limit: v.optional(
    v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(MAX_SEARCH_LIMIT)),
    DEFAULT_SEARCH_LIMIT,
  ),
  mustInclude: v.optional(
    v.pipe(
      v.array(
        v.pipe(
          v.string(),
          v.trim(),
          v.minLength(1),
          v.maxLength(MAX_MUST_INCLUDE_TERM_CHARS),
        ),
      ),
      v.maxLength(MAX_MUST_INCLUDE_TERMS),
    ),
  ),
});

function toIdSet(
  input: ReadonlySet<string> | readonly string[] | undefined,
): Set<string> {
  if (!input) {
    return new Set();
  }
  return input instanceof Set ? new Set(input) : new Set(input);
}

function toRawRecord(rawArgs: unknown): Record<string, unknown> {
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (trimmed.startsWith("{")) {
      try {
        const parsed: unknown = JSON.parse(trimmed);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          return parsed as Record<string, unknown>;
        }
      } catch {
        return {};
      }
    }
    return {};
  }
  if (rawArgs && typeof rawArgs === "object" && !Array.isArray(rawArgs)) {
    return rawArgs as Record<string, unknown>;
  }
  return {};
}

function stripWrappingQuotes(value: string): string {
  let current = value.trim();
  for (let i = 0; i < 3; i += 1) {
    const pair = WRAP_QUOTE_PAIRS.find(
      ([open, close]) =>
        current.length >= open.length + close.length + 1 &&
        current.startsWith(open) &&
        current.endsWith(close),
    );
    if (!pair) {
      break;
    }
    current = current.slice(pair[0].length, current.length - pair[1].length).trim();
  }
  return current;
}

function sanitizeStringArg(raw: unknown, maxChars: number): string | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  const stripped = stripWrappingQuotes(raw);
  if (stripped.length === 0) {
    return undefined;
  }
  const chars = Array.from(stripped);
  return chars.length <= maxChars
    ? stripped
    : chars.slice(0, maxChars).join("").trim();
}

function clampIntArg(raw: unknown, min: number, max: number): number | undefined {
  const num =
    typeof raw === "number"
      ? raw
      : typeof raw === "string" && raw.trim().length > 0
        ? Number(raw.trim())
        : Number.NaN;
  if (!Number.isFinite(num)) {
    return undefined;
  }
  return Math.max(min, Math.min(max, Math.round(num)));
}

function formatPastTurnRecord(
  turn: OutOfWindowTurnRecord,
  charName: string,
  userName: string,
): StructuredPastTurnHit {
  const visible =
    turn.role === "assistant"
      ? stripThinkTags(turn.rawContent)
      : turn.rawContent.trim();
  const expanded = expandNameMacros(visible, charName, userName).trim();
  const content = truncateCodePoints(expanded, PAST_TURN_MAX_CHARS);
  return {
    nodeId: turn.nodeId,
    turnIndex: turn.turnIndex,
    role: turn.role,
    content,
    snippet120: truncateCodePoints(
      content.replace(/\s+/g, " "),
      LOREBOOK_SNIPPET_MAX_CHARS,
    ),
  };
}

function makeErrorResult(
  message: string,
  query: string,
): ArchivistToolResultWithStructured {
  return {
    isError: true,
    content: [{ type: "text", text: message }],
    details: { query, hitCount: 0, refs: [] },
  };
}

/** Formats a single user-visible line announcing soft fallback when `mustInclude` yields zero exact matches. */
export function formatMustIncludeRelaxedNotice(
  terms: readonly string[],
): string {
  const quoted = terms.map((term) => `「${term}」`).join("");
  return `[提示：未找到同时包含${quoted}的设定条目，以下为放宽条件后的最相近候选]`;
}

/** Formats compact model-visible lines for a `search_archive` payload. */
export function formatSearchArchiveText(
  payload: SearchArchiveStructuredContent,
  extraNote?: string,
): string {
  const lines: string[] = [];
  if (
    payload.mustIncludeStatus === "relaxed" &&
    payload.mustIncludeTerms &&
    payload.mustIncludeTerms.length > 0 &&
    payload.lorebookHits.length > 0
  ) {
    lines.push(formatMustIncludeRelaxedNotice(payload.mustIncludeTerms));
  }
  for (const lore of payload.lorebookHits) {
    const excerpt = lore.kwicSnippet || lore.snippet120;
    lines.push(`- [lorebook] ${lore.id} | ${lore.title} — ${excerpt}`);
  }
  for (const mem of payload.memoryHits) {
    const src = mem.sourceNodeId ? ` (src:${mem.sourceNodeId})` : "";
    lines.push(
      `- [memory/${mem.epistemicType}] ${mem.id}${src} — ${mem.snippet120}`,
    );
  }
  for (const turn of payload.pastTurnHits) {
    const who = turn.role === "user" ? "玩家" : "角色";
    lines.push(
      `- [past_turn] ${turn.nodeId} | 第${String(turn.turnIndex)}条·${who} — ${turn.snippet120}`,
    );
  }
  if (payload.memoryShortCircuited && payload.scope === "memory") {
    lines.push("当前无窗外或持久待查记忆（已跳过记忆检索）。");
  } else if (lines.length === 0) {
    lines.push(`未命中与「${payload.query}」相关的档案记录。`);
  }
  if (extraNote) {
    lines.push(extraNote);
  }
  return lines.join("\n");
}

function collectEligibleLoreIds(ctx: ArchivistToolContext): string[] {
  const ids: string[] = [];
  for (const book of ctx.books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        entry.enabled &&
        entry.content.trim().length > 0 &&
        !ctx.alreadyInjectedLoreIds.has(entry.id) &&
        !ctx.mutedLoreIds.has(entry.id)
      ) {
        ids.push(entry.id);
      }
    }
  }
  return ids;
}

export function extractArchivistStructuredContent(
  result: unknown,
): ArchivistToolStructuredContent | undefined {
  if (!result || typeof result !== "object") {
    return undefined;
  }
  const candidate = (result as { structuredContent?: unknown }).structuredContent;
  if (!candidate || typeof candidate !== "object") {
    return undefined;
  }
  const kind = (candidate as { kind?: unknown }).kind;
  if (kind === "read_entry" || kind === "search_archive") {
    return candidate as ArchivistToolStructuredContent;
  }
  return undefined;
}

export function extractArchivistToolDetails(
  result: unknown,
): ArchivistToolDetails | undefined {
  if (!result || typeof result !== "object") {
    return undefined;
  }
  const details = (result as { details?: unknown }).details;
  if (!details || typeof details !== "object") {
    return undefined;
  }
  const record = details as Partial<ArchivistToolDetails>;
  if (
    typeof record.query !== "string" ||
    typeof record.hitCount !== "number" ||
    !Array.isArray(record.refs)
  ) {
    return undefined;
  }
  return record as ArchivistToolDetails;
}

const READ_ENTRY_SCHEMA = {
  type: "object",
  additionalProperties: false,
  properties: {
    kind: {
      type: "string",
      enum: ["lorebook", "past_turn"],
      description: "Target record category to read verbatim.",
    },
    id: {
      type: "string",
      description: "Exact lorebook entry ID or out-of-window message nodeId.",
    },
    windowRadius: {
      type: "integer",
      minimum: 0,
      maximum: MAX_PAST_TURN_RADIUS,
      description:
        "For kind='past_turn', turns before and after the target node (default 2, clamped 0..4).",
    },
    charOffset: {
      type: "integer",
      minimum: 0,
      maximum: MAX_CHAR_OFFSET,
      description:
        "For kind='lorebook', optional 0-based character offset to continue reading a truncated entry.",
    },
  },
  required: ["kind", "id"],
} as unknown as ArchivistToolSchema;

const SEARCH_ARCHIVE_SCHEMA = {
  type: "object",
  additionalProperties: false,
  properties: {
    query: {
      type: "string",
      description: "Focused entity name, alias, or fact phrase to search.",
    },
    scope: {
      type: "string",
      enum: ["all", "lorebook", "memory", "past_turns"],
      description: "Archive source filter (default 'all').",
    },
    limit: {
      type: "integer",
      minimum: 1,
      maximum: MAX_SEARCH_LIMIT,
      description:
        "Maximum lorebook hits (1..15, default 10). Memories and past turns stay capped at 6 when scope='all'.",
    },
    mustInclude: {
      type: "array",
      maxItems: MAX_MUST_INCLUDE_TERMS,
      items: {
        type: "string",
      },
      description:
        "Optional list of up to 4 required keywords for strict multi-condition intersection across lorebook entries (falls back softly if none match all terms).",
    },
  },
  required: ["query"],
} as unknown as ArchivistToolSchema;

/** Creates the frozen 2-tool read-only Archivist toolkit (`read_entry`, `search_archive`). */
export function createArchivistTools(
  ctx: ArchivistToolContext,
): readonly AgentTool<ArchivistToolSchema, ArchivistToolDetails>[] {
  const embeddingTimeoutMs =
    ctx.queryEmbeddingTimeoutMs !== undefined &&
    Number.isFinite(ctx.queryEmbeddingTimeoutMs) &&
    ctx.queryEmbeddingTimeoutMs > 0
      ? Math.max(1, Math.floor(ctx.queryEmbeddingTimeoutMs))
      : ARCHIVIST_QUERY_EMBED_TIMEOUT_MS;
  const outOfWindowIdSet = new Set(ctx.outOfWindowTurns.map((t) => t.nodeId));
  const restrictedTurnIds = queryActorRestrictedTurnNodeIds(
    ctx.memoryDeps.db,
    ctx.sessionId,
    ctx.ancestryNodeIds,
  );
  const visibleOutOfWindowTurns =
    restrictedTurnIds.size > 0
      ? ctx.outOfWindowTurns.filter((t) => !restrictedTurnIds.has(t.nodeId))
      : ctx.outOfWindowTurns;
  const inWindowNodeIdSet =
    ctx.excludeInWindowNodeIds !== undefined
      ? toIdSet(ctx.excludeInWindowNodeIds)
      : new Set(ctx.ancestryNodeIds.filter((id) => !outOfWindowIdSet.has(id)));
  const fetchImpl = ctx.fetchImpl ?? ctx.memoryDeps.fetchImpl;
  const lookupFn = ctx.lookupFn ?? ctx.memoryDeps.lookupFn;

  const readEntryTool: AgentTool<ArchivistToolSchema, ArchivistToolDetails> = {
    name: "read_entry",
    label: "精读条目",
    description:
      "Read a single enabled, unmuted lorebook entry in full or slice ±windowRadius (0..4, default 2) out-of-window turns around a nodeId.",
    executionMode: "parallel",
    replay: "safe",
    parameters: READ_ENTRY_SCHEMA,
    prepareArguments: (rawArgs) => {
      const record = toRawRecord(rawArgs);
      const kind =
        record["kind"] === "lorebook" || record["kind"] === "past_turn"
          ? record["kind"]
          : undefined;
      const id = sanitizeStringArg(record["id"], MAX_ID_CHARS);
      const windowRadius = clampIntArg(
        record["windowRadius"],
        0,
        MAX_PAST_TURN_RADIUS,
      );
      const charOffset = clampIntArg(record["charOffset"], 0, MAX_CHAR_OFFSET);
      return {
        ...(kind !== undefined ? { kind } : {}),
        ...(id !== undefined ? { id } : {}),
        ...(windowRadius !== undefined ? { windowRadius } : {}),
        ...(charOffset !== undefined ? { charOffset } : {}),
      };
    },
    execute: async (_toolCallId, rawParams): Promise<ArchivistToolResultWithStructured> => {
      const parsed = v.safeParse(ReadEntryArgsSchema, rawParams);
      if (!parsed.success) {
        return makeErrorResult("Invalid read_entry arguments.", "");
      }
      const { kind, id, windowRadius, charOffset } = parsed.output;
      if (kind === "lorebook") {
        const entry = getLorebookEntryById(ctx.books, id, {
          mutedIds: ctx.mutedLoreIds,
          maxEntryTokens: MAX_LOREBOOK_FULL_ENTRY_TOKENS,
          charOffset,
          charName: ctx.charName,
          userName: ctx.userName,
          seedPrefix: ctx.turnSeed,
          calibrationFactor: ctx.calibrationFactor,
        });
        if (!entry) {
          return makeErrorResult(
            "Lorebook entry not found, disabled, or muted.",
            id,
          );
        }
        const payload: StructuredLoreEntryPayload = {
          ...entry,
          keys: [...entry.keys],
        };
        const ref: RetrievedTraceRef = {
          kind: "lorebook",
          id: entry.id,
          lorebookId: entry.lorebookId,
          title: entry.title,
          snippet: entry.snippet120,
        };
        return {
          content: [
            {
              type: "text",
              text: `[lorebook] ${entry.id} | ${entry.title} — ${entry.snippet120}`,
            },
          ],
          details: { query: id, hitCount: 1, refs: [ref] },
          structuredContent: {
            kind: "read_entry",
            entryKind: "lorebook",
            id,
            found: true,
            entry: payload,
          },
        };
      }

      const idx = restrictedTurnIds.has(id)
        ? -1
        : ctx.outOfWindowTurns.findIndex((turn) => turn.nodeId === id);
      if (idx < 0) {
        return makeErrorResult(
          "Past turn node is not in the searchable out-of-window archive.",
          id,
        );
      }
      const radius = Math.max(0, Math.min(MAX_PAST_TURN_RADIUS, windowRadius));
      const start = Math.max(0, idx - radius);
      const end = Math.min(ctx.outOfWindowTurns.length, idx + radius + 1);
      const turns = ctx.outOfWindowTurns
        .slice(start, end)
        .filter((turn) => !restrictedTurnIds.has(turn.nodeId))
        .map((turn) => formatPastTurnRecord(turn, ctx.charName, ctx.userName));
      const refs: RetrievedTraceRef[] = turns.map((turn) => ({
        kind: "past_turn",
        id: turn.nodeId,
        sourceNodeId: turn.nodeId,
        title: `第 ${String(turn.turnIndex)} 条 · ${turn.role === "user" ? "玩家" : "角色"}`,
        snippet: turn.snippet120,
      }));
      const lines = turns.map((turn) => {
        const who = turn.role === "user" ? "玩家" : "角色";
        return `- [past_turn] ${turn.nodeId} | 第${String(turn.turnIndex)}条·${who} — ${turn.snippet120}`;
      });
      return {
        content: [{ type: "text", text: lines.join("\n") }],
        details: { query: id, hitCount: turns.length, refs },
        structuredContent: {
          kind: "read_entry",
          entryKind: "past_turn",
          id,
          windowRadius: radius,
          turns,
        },
      };
    },
  };

  const searchArchiveTool: AgentTool<ArchivistToolSchema, ArchivistToolDetails> = {
    name: "search_archive",
    label: "检索档案",
    description:
      "Search unshown lorebook entries (hybrid semantic + lexical), actor-visible memories, and out-of-window dialogue turns. Separate multiple keywords (especially Chinese terms) with spaces. Returns compact summaries and IDs for read_entry.",
    executionMode: "parallel",
    replay: "safe",
    parameters: SEARCH_ARCHIVE_SCHEMA,
    prepareArguments: (rawArgs) => {
      // Strictly whitelist schema keys so forged fields (e.g. forActorFirewall) are stripped.
      const record = toRawRecord(rawArgs);
      const query = sanitizeStringArg(record["query"], MAX_QUERY_CHARS);
      const rawScope = record["scope"];
      const scope =
        rawScope === "all" ||
        rawScope === "lorebook" ||
        rawScope === "memory" ||
        rawScope === "past_turns"
          ? rawScope
          : undefined;
      const limit = clampIntArg(record["limit"], 1, MAX_SEARCH_LIMIT);
      const rawMust = record["mustInclude"];
      const sanitizedMust = Array.isArray(rawMust)
        ? normalizeMustIncludeTerms(
            rawMust
              .map((item) => sanitizeStringArg(item, MAX_MUST_INCLUDE_TERM_CHARS))
              .filter((item): item is string => item !== undefined),
          )
        : [];
      return {
        ...(query !== undefined ? { query } : {}),
        ...(scope !== undefined ? { scope } : {}),
        ...(limit !== undefined ? { limit } : {}),
        ...(sanitizedMust.length > 0 ? { mustInclude: sanitizedMust } : {}),
      };
    },
    execute: async (
      _toolCallId,
      rawParams,
      signal,
    ): Promise<ArchivistToolResultWithStructured> => {
      const parsed = v.safeParse(SearchArchiveArgsSchema, rawParams);
      if (!parsed.success) {
        return makeErrorResult("Invalid search_archive arguments.", "");
      }
      const { query, scope, limit, mustInclude } = parsed.output;
      const secondaryLimit =
        scope === "all" ? Math.min(limit, MAX_SECONDARY_SCOPE_LIMIT) : limit;
      const wantLore = scope === "all" || scope === "lorebook";
      const wantMemory = scope === "all" || scope === "memory";
      const wantPastTurns = scope === "all" || scope === "past_turns";
      const memoryShortCircuited =
        wantMemory &&
        ctx.persistentOrOutOfWindowMemoryCount !== undefined &&
        ctx.persistentOrOutOfWindowMemoryCount <= 0;

      const eligibleLoreIds = wantLore ? collectEligibleLoreIds(ctx) : [];
      const precomputed = ctx.getPrecomputedQueryEmbedding?.(_toolCallId);
      let sharedEmbedding: EmbeddingResult | null | undefined =
        precomputed?.embedding;
      let sharedTimedOut = precomputed?.timedOut ?? false;
      if (
        sharedEmbedding === undefined &&
        wantLore &&
        wantMemory &&
        !memoryShortCircuited &&
        eligibleLoreIds.length > 0 &&
        !shouldSkipRemoteLoreEmbedding(query, "turn")
      ) {
        const slot = resolveEmbeddingSlot(ctx.memoryDeps);
        const activeModel = resolveEffectiveEmbeddingModelId(slot);
        if (
          slot &&
          activeModel &&
          hasIndexedLorebookEntryEmbeddings(
            ctx.memoryDeps.db,
            eligibleLoreIds,
            activeModel,
          )
        ) {
          sharedEmbedding = await requestEmbedding(query, slot, {
            fetchImpl,
            lookupFn,
            signal,
            taskType: "RETRIEVAL_QUERY",
            timeoutMs: embeddingTimeoutMs,
            onTimeout: () => {
              sharedTimedOut = true;
            },
          });
        }
      }

      const lorebookHits: StructuredLoreEntryPayload[] = [];
      let mustIncludeTerms: string[] | undefined;
      let mustIncludeStatus: MustIncludeStatus | undefined;
      if (wantLore && eligibleLoreIds.length > 0 && !signal?.aborted) {
        const rerankSlot = (
          ctx.resolveRerankSlot ??
          (() => resolveSlotProvider(ctx.memoryDeps.db, "rerank"))
        )();
        const loreCandidateLimit = rerankSlot
          ? Math.max(limit, RERANK_MAX_DOCUMENTS)
          : limit;
        const hybrid = await hybridSearchLorebooks(
          {
            db: ctx.memoryDeps.db,
            resolveEmbeddingProvider: () => resolveEmbeddingSlot(ctx.memoryDeps),
            fetchImpl,
            lookupFn,
          },
          {
            books: ctx.books,
            queryText: query,
            mustInclude,
            mode: "turn",
            excludeIds: ctx.alreadyInjectedLoreIds,
            mutedIds: ctx.mutedLoreIds,
            maxItems: loreCandidateLimit,
            minCosine: DEFAULT_LORE_MIN_COSINE,
            embeddingTimeoutMs,
            ...(sharedEmbedding !== undefined
              ? {
                  precomputedQueryEmbedding: sharedEmbedding,
                  precomputedEmbeddingTimedOut: sharedTimedOut,
                }
              : {}),
            charName: ctx.charName,
            userName: ctx.userName,
            seedPrefix: ctx.turnSeed,
            calibrationFactor: ctx.calibrationFactor,
            signal,
          },
        );
        mustIncludeTerms = hybrid.mustIncludeTerms
          ? [...hybrid.mustIncludeTerms]
          : undefined;
        mustIncludeStatus = hybrid.mustIncludeStatus;
        const bookMap = new Map(ctx.books.map((book) => [book.id, book]));
        const expandedHits: StructuredLoreEntryPayload[] = [];
        for (const hit of hybrid.hits) {
          const book = bookMap.get(hit.lorebookId);
          if (!book) {
            continue;
          }
          const detail = expandLorebookEntryDetail(book, hit.entry, {
            maxEntryTokens: MAX_LOREBOOK_ENTRY_TOKENS,
            charName: ctx.charName,
            userName: ctx.userName,
            seedPrefix: ctx.turnSeed,
            calibrationFactor: ctx.calibrationFactor,
          });
          expandedHits.push({
            ...detail,
            keys: [...detail.keys],
            ...(hit.kwicSnippet ? { kwicSnippet: hit.kwicSnippet } : {}),
          });
        }
        const isSingleVectorOnlyHit =
          expandedHits.length === 1 &&
          hybrid.hits[0] !== undefined &&
          hybrid.hits[0].lexicalStrong !== true &&
          mustIncludeStatus !== "matched";
        if (
          rerankSlot &&
          (expandedHits.length >= 2 || isSingleVectorOnlyHit) &&
          !signal?.aborted
        ) {
          const reranked = await rerankCandidates({
            query,
            candidates: expandedHits.map((item) => ({
              id: item.id,
              text: formatLorebookRerankDocument({
                title: item.title,
                aliases: item.keys,
                summary: item.kwicSnippet ? item.snippet120 : "",
                kwicSnippet: item.kwicSnippet,
                fallbackContent: item.content,
              }),
            })),
            topN: limit,
            slot: rerankSlot,
            verifySingleCandidate: isSingleVectorOnlyHit,
            ...(mustIncludeStatus === "matched" ? { relativeMinRatio: 0 } : {}),
            signal,
            fetchImpl,
            lookupFn,
          });
          for (const ordered of reranked.items) {
            const matched = expandedHits[ordered.index];
            if (matched) {
              lorebookHits.push(matched);
            }
          }
        } else {
          lorebookHits.push(...expandedHits.slice(0, limit));
        }
      }

      const memoryHits: StructuredMemoryHit[] = [];
      if (wantMemory && !memoryShortCircuited && !signal?.aborted) {
        const retrievalLimit = Math.min(
          24,
          secondaryLimit + (ctx.alreadyInjectedMemoryIds?.size ?? 0),
        );
        const retrieval = await retrieveAncestryMemories(ctx.memoryDeps, {
          sessionId: ctx.sessionId,
          queryText: query,
          limit: retrievalLimit,
          ancestryNodeIds: ctx.ancestryNodeIds,
          forActorFirewall: true,
          includeSuperseded: false,
          excludeInWindowNodeIds: inWindowNodeIdSet,
          embeddingTimeoutMs,
          ...(sharedEmbedding !== undefined
            ? {
                precomputedQueryEmbedding: sharedEmbedding,
                precomputedEmbeddingTimedOut: sharedTimedOut,
              }
            : {}),
          signal,
        });
        for (const mem of retrieval.memories) {
          if (
            !isMemoryVisibleToActor(mem.holders) ||
            ctx.alreadyInjectedMemoryIds?.has(mem.id)
          ) {
            continue;
          }
          const clean = mem.content.trim();
          memoryHits.push({
            id: mem.id,
            category: mem.category,
            epistemicType: mem.epistemicType,
            salience: mem.salience,
            sourceNodeId: mem.sourceNodeId,
            isOutsideNearWindow: Boolean(
              mem.sourceNodeId &&
                !inWindowNodeIdSet.has(mem.sourceNodeId) &&
                outOfWindowIdSet.has(mem.sourceNodeId),
            ),
            content: clean,
            snippet120: truncateCodePoints(
              clean.replace(/\s+/g, " "),
              LOREBOOK_SNIPPET_MAX_CHARS,
            ),
          });
          if (memoryHits.length >= secondaryLimit) {
            break;
          }
        }
      }

      const pastTurnHits: StructuredPastTurnHit[] = [];
      if (wantPastTurns && visibleOutOfWindowTurns.length > 0) {
        const scored: Array<{
          readonly hit: StructuredPastTurnHit;
          readonly score: number;
        }> = [];
        for (const turn of visibleOutOfWindowTurns) {
          const formatted = formatPastTurnRecord(turn, ctx.charName, ctx.userName);
          const score = scorePlainTextRelevance(formatted.content, query);
          if (score > 0) {
            scored.push({ hit: formatted, score });
          }
        }
        scored.sort((a, b) =>
          b.score !== a.score
            ? b.score - a.score
            : b.hit.turnIndex - a.hit.turnIndex,
        );
        for (const item of scored.slice(0, secondaryLimit)) {
          pastTurnHits.push(item.hit);
        }
      }

      const structured: SearchArchiveStructuredContent = {
        kind: "search_archive",
        query,
        scope,
        lorebookHits,
        memoryHits,
        pastTurnHits,
        ...(memoryShortCircuited ? { memoryShortCircuited: true } : {}),
        ...(mustIncludeTerms ? { mustIncludeTerms } : {}),
        ...(mustIncludeStatus ? { mustIncludeStatus } : {}),
      };
      const refs: RetrievedTraceRef[] = [
        ...lorebookHits.map(
          (entry): RetrievedTraceRef => ({
            kind: "lorebook",
            id: entry.id,
            lorebookId: entry.lorebookId,
            title: entry.title,
            snippet: entry.snippet120,
          }),
        ),
        ...memoryHits.map(
          (mem): RetrievedTraceRef => ({
            kind: "memory",
            id: mem.id,
            sourceNodeId: mem.sourceNodeId,
            epistemicType: mem.epistemicType,
            title: mem.snippet120,
            snippet: mem.snippet120,
          }),
        ),
        ...pastTurnHits.map(
          (turn): RetrievedTraceRef => ({
            kind: "past_turn",
            id: turn.nodeId,
            sourceNodeId: turn.nodeId,
            title: `第 ${String(turn.turnIndex)} 条 · ${turn.role === "user" ? "玩家" : "角色"}`,
            snippet: turn.snippet120,
          }),
        ),
      ].slice(0, 16);

      return {
        content: [{ type: "text", text: formatSearchArchiveText(structured) }],
        details: {
          query,
          hitCount: lorebookHits.length + memoryHits.length + pastTurnHits.length,
          refs,
        },
        structuredContent: structured,
      };
    },
  };

  return [readEntryTool, searchArchiveTool];
}
