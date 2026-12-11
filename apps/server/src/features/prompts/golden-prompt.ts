import { expandNameMacros } from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import type { FetchImpl, LookupFn } from "../../lib/outbound.ts";
import { getCharacterById, listPersonas } from "../characters/service.ts";
import { evaluateLorebooks } from "../lorebooks/evaluator.ts";
import { listLorebooks } from "../lorebooks/service.ts";
import {
  type MemoryServiceDeps,
  buildUserFirstRetrievalQuery,
  hasPersistentActiveMemories,
  retrieveAncestryMemories,
} from "../memory/service.ts";
import { stripThinkTags } from "../runtime/think-splitter.ts";
import type { PromptCompilerFn } from "../runtime/turn-runner.ts";
import {
  getSessionDetail,
  getSessionStaticLoreLock,
  saveSessionStaticLoreLock,
} from "../sessions/service.ts";
import {
  type CompilePromptOutput,
  LORE_SEPARATOR_OVERHEAD_TOKENS,
  compilePrompt,
  formatLoreSnippet,
} from "./compiler.ts";
import { computePromptBudget } from "./compiler-core-tail.ts";
import { expandMacros } from "./macros.ts";
import { getDefaultPromptPreset } from "./service.ts";
import { resolveStaticLoreSelection } from "./static-lore.ts";
import { computeCalibrationFactor, estimateTokens } from "./token-budget.ts";

export interface GoldenPromptDeps {
  readonly db: SqliteDb;
  readonly memoryDeps: MemoryServiceDeps;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export type BuildGoldenPromptArgs = Parameters<PromptCompilerFn>[0] & {
  /** Set `false` for read-only inspection (`GET /prompt-inspector`) so no SQLite write occurs. */
  readonly persistStaticLoreLock?: boolean;
  /** When `true`, suppress dynamic keyword/regex/sticky lorebook triggers while retaining constant/pinned entries. */
  readonly skipDynamicStLore?: boolean;
  /** Optional non-constant, non-pinned lorebook entry IDs already live inside recent unfolded tool results. */
  readonly excludeDynamicLoreIds?: ReadonlySet<string>;
  /** Optional byte-stable retrieval policy & catalog appended to `staticSystemPrefix`. */
  readonly staticRetrievalBlock?: string;
  /** Optional `auto` books promoted statically when catalog compression is too low. */
  readonly extraStaticBookIds?: ReadonlySet<string>;
};

export type GoldenPromptOutput = CompilePromptOutput;

export async function buildGoldenPrompt(
  deps: GoldenPromptDeps,
  args: BuildGoldenPromptArgs,
): Promise<GoldenPromptOutput> {
  const books = listLorebooks(deps.db, args.character.id);
  const charName = args.character.name.trim() || "Assistant";
  const userName = args.persona?.name.trim() || "User";
  const { effectiveBudget } = computePromptBudget({
    modelContextWindow: args.modelContextWindow,
    samplingParams: args.session.samplingParams,
  });
  const calibrationFactor = computeCalibrationFactor(
    args.ancestry,
    args.targetModelId,
  );
  const activeLeafId =
    args.session.activeLeafId ?? args.ancestry.at(-1)?.id ?? null;
  const turnSeed = `${args.session.id}:${activeLeafId ?? "root"}:${args.mode}`;
  const staticSeed = `${args.session.id}:static`;
  const pinnedLoreIds = args.session.samplingParams.pinnedLoreEntryIds ?? [];
  const mutedLoreIds = args.session.samplingParams.mutedLoreEntryIds ?? [];

  const staticLore = resolveStaticLoreSelection({
    books,
    effectiveBudget,
    existingLock: getSessionStaticLoreLock(deps.db, args.session.id),
    mutedEntryIds: mutedLoreIds,
    charName,
    userName,
    staticSeed,
    extraStaticBookIds: args.extraStaticBookIds,
  });
  if (staticLore.shouldPersist && args.persistStaticLoreLock !== false) {
    saveSessionStaticLoreLock(deps.db, args.session.id, staticLore.lock);
  }
  const pinnedLoreIdSet = new Set(pinnedLoreIds);
  const evalMutedIds =
    staticLore.promotedEntryIds.size > 0
      ? [...mutedLoreIds, ...staticLore.promotedEntryIds]
      : [...mutedLoreIds];
  if (args.excludeDynamicLoreIds && args.excludeDynamicLoreIds.size > 0) {
    for (const book of books) {
      for (const entry of book.entries) {
        if (
          !entry.constant &&
          !pinnedLoreIdSet.has(entry.id) &&
          args.excludeDynamicLoreIds.has(entry.id)
        ) {
          evalMutedIds.push(entry.id);
        }
      }
    }
  }

  const ancestryContents = args.ancestry.map((node) => {
    const cleaned =
      node.role === "assistant" ? stripThinkTags(node.content) : node.content;
    return expandNameMacros(cleaned, charName, userName);
  });
  let latestUserIndex: number | undefined;
  for (let i = args.ancestry.length - 1; i >= 0; i -= 1) {
    if (args.ancestry[i]?.role === "user") {
      latestUserIndex = i;
      break;
    }
  }
  const loreResult = evaluateLorebooks({
    books,
    ancestryContents,
    latestUserIndex,
    pinnedEntryIds: pinnedLoreIds,
    mutedEntryIds: evalMutedIds,
    charName,
    userName,
    tokenEstimator: (text) => estimateTokens(text, calibrationFactor),
    entryTokenEstimator: (entry) => {
      const seedPrefix = entry.constant ? staticSeed : turnSeed;
      const rawTitle = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
      const expandedTitle = expandMacros(rawTitle, {
        charName,
        userName,
        seed: `${seedPrefix}:lore:${entry.id}:name`,
      });
      const expandedBody = expandMacros(entry.content.trim(), {
        charName,
        userName,
        seed: `${seedPrefix}:lore:${entry.id}:body`,
      });
      const formatted = formatLoreSnippet(expandedTitle, expandedBody);
      if (formatted.length === 0) {
        return 0;
      }
      return (
        estimateTokens(formatted, calibrationFactor) +
        LORE_SEPARATOR_OVERHEAD_TOKENS
      );
    },
  });

  const ancestryIds = args.ancestry.map((node) => node.id);
  const isActorMode = args.mode !== "impersonate";
  const preset = getDefaultPromptPreset(deps.db);
  const effectiveTriggeredLore = args.skipDynamicStLore
    ? loreResult.triggered.filter(
        (item) => item.entry.constant || pinnedLoreIdSet.has(item.entry.id),
      )
    : loreResult.triggered;
  const loreSnippets = [
    ...staticLore.promotedEntries.map(({ entry }) => ({
      id: entry.id,
      name: entry.name || entry.keys[0] || entry.id,
      content: entry.content,
      position: entry.position,
      depth: entry.depth,
      insertionOrder: entry.insertionOrder,
      constant: true,
      staticLocked: true,
      triggerReason: "constant" as const,
    })),
    ...effectiveTriggeredLore.map((item) => ({
      id: item.entry.id,
      name: item.entry.name || item.entry.keys[0] || item.entry.id,
      content: item.entry.content,
      position: item.entry.position,
      depth: item.entry.depth,
      insertionOrder: item.entry.insertionOrder,
      constant: item.entry.constant,
      ...(item.matchedInWindow ? { matchedInWindow: true } : {}),
      ...(item.hitRecencyTier !== undefined
        ? { hitRecencyTier: item.hitRecencyTier }
        : {}),
      triggerReason: item.triggerReason,
    })),
  ];

  // Probe verbatim window synchronously before issuing any remote embedding HTTP.
  // Skip passive memory RAG when every ancestry turn fits verbatim AND no persistent
  // (`is_global`, `is_loop_carryover`, or manual `source_node_id IS NULL`) memory exists.
  const windowProbe = compilePrompt({
    session: args.session,
    character: args.character,
    persona: args.persona,
    ancestry: args.ancestry,
    presetBlocks: preset?.blocks,
    presetAntiGodmoddingDefault: preset?.antiGodmoddingDefault,
    loreSnippets,
    memorySnippets: [],
    directorsNote: args.directorsNote,
    sceneBrief: args.sceneBrief,
    staticRetrievalBlock: args.staticRetrievalBlock,
    mode: args.mode,
    draftHint: args.draftHint,
    targetModelId: args.targetModelId,
    modelContextWindow: args.modelContextWindow,
  });

  const hasWindowOverflow = windowProbe.outOfWindowNodeIds.length > 0;
  const shouldRunPassiveRag =
    hasWindowOverflow ||
    hasPersistentActiveMemories(
      deps.db,
      args.session.id,
      args.character.id,
      ancestryIds,
      isActorMode,
    );

  if (!shouldRunPassiveRag) {
    return windowProbe;
  }

  const userFirstQuery = buildUserFirstRetrievalQuery(
    args.ancestry,
    args.character.name,
  );
  const retrieval = await retrieveAncestryMemories(deps.memoryDeps, {
    sessionId: args.session.id,
    queryText: userFirstQuery.queryText || args.character.name,
    contextQueryText: userFirstQuery.contextQueryText || undefined,
    limit: 6,
    ancestryNodeIds: ancestryIds,
    forActorFirewall: isActorMode,
    ...(hasWindowOverflow ? {} : { excludeInWindowNodeIds: ancestryIds }),
    signal: args.signal,
  });
  let memorySnippets = retrieval.items.map((item) => ({
    id: item.memory.id,
    category: item.memory.category,
    content: item.memory.content,
    salience: item.memory.salience,
    epistemicType: item.memory.epistemicType,
    ...(item.timelineStage !== undefined
      ? {
          timelineStage: item.timelineStage,
          narrativeOrder: item.narrativeTurnIndex ?? -1,
        }
      : {}),
  }));

  if (memorySnippets.length === 0) {
    return windowProbe;
  }

  const pass1 = compilePrompt({
    session: args.session,
    character: args.character,
    persona: args.persona,
    ancestry: args.ancestry,
    presetBlocks: preset?.blocks,
    presetAntiGodmoddingDefault: preset?.antiGodmoddingDefault,
    loreSnippets,
    memorySnippets,
    directorsNote: args.directorsNote,
    sceneBrief: args.sceneBrief,
    staticRetrievalBlock: args.staticRetrievalBlock,
    mode: args.mode,
    draftHint: args.draftHint,
    targetModelId: args.targetModelId,
    modelContextWindow: args.modelContextWindow,
  });

  // Borderline overflow guard: if injecting persistent memories pushed an older
  // verbatim turn out of `pass1`, re-run passive RAG against full ancestry.
  if (!hasWindowOverflow && pass1.outOfWindowNodeIds.length > 0) {
    const fullRetrieval = await retrieveAncestryMemories(deps.memoryDeps, {
      sessionId: args.session.id,
      queryText: userFirstQuery.queryText || args.character.name,
      contextQueryText: userFirstQuery.contextQueryText || undefined,
      limit: 6,
      ancestryNodeIds: ancestryIds,
      forActorFirewall: isActorMode,
      signal: args.signal,
    });
    memorySnippets = fullRetrieval.items.map((item) => ({
      id: item.memory.id,
      category: item.memory.category,
      content: item.memory.content,
      salience: item.memory.salience,
      epistemicType: item.memory.epistemicType,
      ...(item.timelineStage !== undefined
        ? {
            timelineStage: item.timelineStage,
            narrativeOrder: item.narrativeTurnIndex ?? -1,
          }
        : {}),
    }));
    return compilePrompt({
      session: args.session,
      character: args.character,
      persona: args.persona,
      ancestry: args.ancestry,
      presetBlocks: preset?.blocks,
      presetAntiGodmoddingDefault: preset?.antiGodmoddingDefault,
      loreSnippets,
      memorySnippets,
      directorsNote: args.directorsNote,
      sceneBrief: args.sceneBrief,
      mode: args.mode,
      draftHint: args.draftHint,
      targetModelId: args.targetModelId,
      modelContextWindow: args.modelContextWindow,
    });
  }

  return pass1;
}

export async function inspectSessionPrompt(
  deps: GoldenPromptDeps,
  sessionId: string,
  directorsNote?: string,
  targetModelId?: string,
  modelContextWindow?: number,
  options?: {
    readonly skipDynamicStLore?: boolean;
    readonly excludeDynamicLoreIds?: ReadonlySet<string>;
    readonly staticRetrievalBlock?: string;
    readonly extraStaticBookIds?: ReadonlySet<string>;
  },
): Promise<CompilePromptOutput["inspector"]> {
  const detail = getSessionDetail(deps.db, sessionId);
  const character = getCharacterById(deps.db, detail.session.characterId);
  if (!character) {
    throw new AppError(
      404,
      "CHARACTER_NOT_FOUND",
      "Character associated with this session was not found.",
    );
  }
  const persona = detail.session.personaId
    ? (listPersonas(deps.db).find((p) => p.id === detail.session.personaId) ??
      null)
    : null;

  const out = await buildGoldenPrompt(deps, {
    session: detail.session,
    character,
    persona,
    ancestry: detail.ancestry,
    directorsNote,
    mode: "turn",
    targetModelId,
    modelContextWindow,
    persistStaticLoreLock: false,
    skipDynamicStLore: options?.skipDynamicStLore,
    excludeDynamicLoreIds: options?.excludeDynamicLoreIds,
    staticRetrievalBlock: options?.staticRetrievalBlock,
    extraStaticBookIds: options?.extraStaticBookIds,
  });
  return out.inspector;
}
