import { dirname, join } from "node:path";
import { BootstrapResponseSchema, HealthResponseSchema } from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { type SqliteDb, closeDatabase, openDatabase } from "./db/database.ts";
import { runMigrations } from "./db/migrations.ts";
import {
  createCharacterRoutes,
  createPersonaRoutes,
} from "./features/characters/routes.ts";
import {
  ensureDefaultPersona,
  getCharacterById,
  listCharacters,
  listPersonas,
} from "./features/characters/service.ts";
import {
  type LorebookIndexDeps,
  createLorebookIndexWarmer,
} from "./features/lorebooks/index-store.ts";
import { createLorebookRoutes } from "./features/lorebooks/routes.ts";
import {
  getPrimaryCharacterLorebook,
  invalidateCharacterLorebookEmbeddingsInTx,
  listLorebooks,
  syncEmbeddedCharacterBookInTx,
} from "./features/lorebooks/service.ts";
import { createMemoryRoutes } from "./features/memory/routes.ts";
import {
  type MemoryServiceDeps,
  cloneLoopForkMemoriesInTx,
  cloneSessionAncestryMemoriesInTx,
  extractMemoriesForConfirmedNode,
  isNodeMemoryExtracting,
  maybeDistillEpisodeSummary,
  purgeCharacterMemoryVecInTx,
  purgeNodeNonGlobalMemoriesInTx,
  purgeSessionMemoryVecInTx,
} from "./features/memory/service.ts";
import {
  type GoldenPromptDeps,
  buildGoldenPrompt,
  inspectSessionPrompt,
} from "./features/prompts/golden-prompt.ts";
import { createWirePrefixDiagnosticsStore } from "./features/prompts/prefix-diagnostics.ts";
import { createPromptRoutes } from "./features/prompts/routes.ts";
import { ensureDefaultPromptPreset } from "./features/prompts/service.ts";
import { createProviderRoutes } from "./features/providers/routes.ts";
import {
  ensureProviderBaseline,
  getEffectiveArchivistSlot,
  listProviders,
  listSlots,
  resolveArchivistProvider,
  resolveSlotProvider,
} from "./features/providers/service.ts";
import { resolveKnownModelContextWindow } from "./features/runtime/pi-client.ts";
import { createRuntimeRoutes } from "./features/runtime/routes.ts";
import {
  enrichLorebookIndexInDb,
  importLegacyEnrichedLoreIndexIfPresent,
} from "./features/lorebooks/enriched-store.ts";
import {
  buildStaticRetrievalContextForSession,
  collectActiveToolReadLoreIds,
  createTurnRetrievalSession,
} from "./features/runtime/tool-retrieval.ts";
import {
  type PromptCompilerFn,
  type RuntimeSessionStore,
  TurnRunner,
} from "./features/runtime/turn-runner.ts";
import { createSessionRoutes } from "./features/sessions/routes.ts";
import {
  appendAssistantNode,
  appendToAssistantNode,
  appendUserNode,
  deleteMessageNode,
  getMessageNode,
  getSessionDetail,
  getSessionSummary,
  listSessions,
  resolveAncestry,
} from "./features/sessions/service.ts";
import {
  type FetchImpl,
  type LookupFn,
  closeOutboundProxyAgents,
  isOutboundProxyConfigured,
} from "./lib/outbound.ts";
import {
  type AppEnv,
  buildAllowedHostnames,
  createApiBodyLimitMiddleware,
  createAppErrorResponse,
  createNotFoundResponse,
  createRequestSecurityMiddleware,
} from "./lib/security-middleware.ts";
import { registerStaticHosting } from "./lib/static-hosting.ts";
import { TaskTracker } from "./lib/task-tracker.ts";

export interface ServerAppOptions {
  readonly devMode?: boolean;
  readonly dbPath?: string;
  readonly db?: SqliteDb;
  readonly enrichedLoreIndexPath?: string;
  readonly taskTracker?: TaskTracker;
  readonly outboundFetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly promptCompiler?: PromptCompilerFn;
  readonly fauxChunkDelayMs?: number;
  readonly forceDisableVec?: boolean;
  readonly allowedHosts?: readonly string[];
  readonly requireHostHeader?: boolean;
  readonly staticDistDir?: string;
}

const APP_VERSION = "0.1.0";

export function createServerRuntime(options: ServerAppOptions = {}) {
  const devMode = options.devMode ?? false;
  const taskTracker = options.taskTracker ?? new TaskTracker();
  const allowedHostnames = buildAllowedHostnames(options.allowedHosts);
  const requireHostHeader = options.requireHostHeader ?? false;
  const ownsDb = !options.db;
  const db = options.db ?? openDatabase(options.dbPath ?? ":memory:");
  const legacyEnrichedIndexPath =
    options.enrichedLoreIndexPath ??
    (options.dbPath && options.dbPath !== ":memory:"
      ? join(dirname(options.dbPath), "lore-enriched-index.json")
      : undefined);

  runMigrations(db);
  if (legacyEnrichedIndexPath) {
    importLegacyEnrichedLoreIndexIfPresent(db, legacyEnrichedIndexPath);
  }
  ensureProviderBaseline(db, devMode);
  ensureDefaultPersona(db);
  ensureDefaultPromptPreset(db);

  let isDraining = false;

  const base = new Hono<AppEnv>();

  base.use(
    "*",
    createRequestSecurityMiddleware({
      allowedHostnames,
      requireHostHeader,
      isDraining: () => isDraining,
    }),
  );

  base.use("/api/*", createApiBodyLimitMiddleware());

  base.notFound((c) => createNotFoundResponse(c));
  base.onError((err, c) => createAppErrorResponse(err, c, devMode));

  const providerDeps = {
    db,
    fetchImpl: options.outboundFetchImpl,
    lookupFn: options.lookupFn,
  };

  const shutdownAbortController = new AbortController();

  const memoryQueueBySession = new Map<string, Promise<void>>();
  const queuedMemoryTasksBySession = new Map<string, number>();
  const MAX_TRACKED_FAILED_NODES_PER_SESSION = 8;
  const MAX_AUTO_RETRY_ATTEMPTS_PER_NODE = 3;
  // Tracks `sessionId -> (nodeId -> autoRetryAttemptsUsed)` for transient #5b rollbacks.
  const retryableFailedNodesBySession = new Map<string, Map<string, number>>();

  const recordFailedMemoryNode = (
    sessionId: string,
    nodeId: string,
    isAutoRetry: boolean,
  ): void => {
    let sessionFailures = retryableFailedNodesBySession.get(sessionId);
    if (!sessionFailures) {
      sessionFailures = new Map<string, number>();
      retryableFailedNodesBySession.set(sessionId, sessionFailures);
    }
    const prevAttempts = sessionFailures.get(nodeId);
    const nextAttempts = isAutoRetry ? (prevAttempts ?? 0) + 1 : 0;
    // Refresh insertion order for bounded FIFO eviction
    sessionFailures.delete(nodeId);
    sessionFailures.set(nodeId, nextAttempts);
    while (sessionFailures.size > MAX_TRACKED_FAILED_NODES_PER_SESSION) {
      const oldestKey = sessionFailures.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      sessionFailures.delete(oldestKey);
    }
  };

  const clearFailedMemoryNodes = (
    sessionId: string,
    nodeIds?: readonly string[],
  ): void => {
    if (!nodeIds) {
      retryableFailedNodesBySession.delete(sessionId);
      return;
    }
    const sessionFailures = retryableFailedNodesBySession.get(sessionId);
    if (!sessionFailures) {
      return;
    }
    for (const id of nodeIds) {
      sessionFailures.delete(id);
    }
    if (sessionFailures.size === 0) {
      retryableFailedNodesBySession.delete(sessionId);
    }
  };

  const pickNextRetryableFailedNode = (
    sessionId: string,
    excludeNodeId: string,
  ): string | null => {
    const sessionFailures = retryableFailedNodesBySession.get(sessionId);
    if (!sessionFailures || sessionFailures.size === 0) {
      return null;
    }
    const ancestry = resolveAncestry(db, sessionId, excludeNodeId);
    for (let i = ancestry.length - 1; i >= 0; i -= 1) {
      const node = ancestry[i];
      if (!node || node.id === excludeNodeId || node.role !== "assistant") {
        continue;
      }
      const attempts = sessionFailures.get(node.id);
      if (attempts === undefined) {
        continue;
      }
      if (node.memoryExtractedAt !== null) {
        sessionFailures.delete(node.id);
        continue;
      }
      if (attempts < MAX_AUTO_RETRY_ATTEMPTS_PER_NODE) {
        return node.id;
      }
    }
    if (sessionFailures.size === 0) {
      retryableFailedNodesBySession.delete(sessionId);
    }
    return null;
  };

  const decrementQueuedMemoryTask = (sessionId: string): void => {
    const prev = queuedMemoryTasksBySession.get(sessionId) ?? 0;
    if (prev <= 1) {
      queuedMemoryTasksBySession.delete(sessionId);
    } else {
      queuedMemoryTasksBySession.set(sessionId, prev - 1);
    }
  };

  const memoryDeps: MemoryServiceDeps = {
    db,
    resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
    resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    fetchImpl: options.outboundFetchImpl,
    lookupFn: options.lookupFn,
    forceDisableVec: options.forceDisableVec,
    taskTracker,
    shutdownSignal: shutdownAbortController.signal,
    getQueuedExtractionCount: (sessionId) =>
      queuedMemoryTasksBySession.get(sessionId) ?? 0,
  };

  const scheduleMemoryMaintenance = (
    sessionId: string,
    confirmedNodeId: string,
    options?: { readonly allowCompensatingRetry?: boolean },
  ): void => {
    const allowCompensatingRetry = options?.allowCompensatingRetry === true;
    queuedMemoryTasksBySession.set(
      sessionId,
      (queuedMemoryTasksBySession.get(sessionId) ?? 0) + 1,
    );
    let dequeued = false;
    const markDequeued = () => {
      if (dequeued) {
        return;
      }
      dequeued = true;
      decrementQueuedMemoryTask(sessionId);
    };

    const previous = memoryQueueBySession.get(sessionId) ?? Promise.resolve();
    let queued!: Promise<void>;
    queued = previous
      .catch(() => undefined)
      .then(async () => {
        if (shutdownAbortController.signal.aborted) {
          markDequeued();
          return;
        }
        // Start synchronously so in-flight counter increments before dequeuing (zero blip / double-count).
        const extractPromise = extractMemoriesForConfirmedNode(
          memoryDeps,
          sessionId,
          confirmedNodeId,
          shutdownAbortController.signal,
        );
        markDequeued();
        let primaryFailed = false;
        try {
          const result = await extractPromise;
          if (result.failed === true) {
            primaryFailed = true;
            recordFailedMemoryNode(sessionId, confirmedNodeId, false);
          } else if (!result.skipped) {
            clearFailedMemoryNodes(sessionId, [confirmedNodeId]);
          }
        } catch (err) {
          if (!shutdownAbortController.signal.aborted) {
            primaryFailed = true;
            recordFailedMemoryNode(sessionId, confirmedNodeId, false);
          }
          throw err;
        }
        if (shutdownAbortController.signal.aborted) {
          return;
        }
        if (allowCompensatingRetry && !primaryFailed) {
          const retryNodeId = pickNextRetryableFailedNode(
            sessionId,
            confirmedNodeId,
          );
          if (retryNodeId !== null) {
            try {
              const retryResult = await extractMemoriesForConfirmedNode(
                memoryDeps,
                sessionId,
                retryNodeId,
                shutdownAbortController.signal,
              );
              if (retryResult.failed === true) {
                recordFailedMemoryNode(sessionId, retryNodeId, true);
              } else if (!retryResult.skipped) {
                clearFailedMemoryNodes(sessionId, [retryNodeId]);
              }
            } catch {
              if (!shutdownAbortController.signal.aborted) {
                recordFailedMemoryNode(sessionId, retryNodeId, true);
              }
            }
          }
        }
        if (shutdownAbortController.signal.aborted) {
          return;
        }
        await maybeDistillEpisodeSummary(memoryDeps, sessionId, {
          signal: shutdownAbortController.signal,
        });
      })
      .finally(() => {
        markDequeued();
        if (memoryQueueBySession.get(sessionId) === queued) {
          memoryQueueBySession.delete(sessionId);
        }
      });
    memoryQueueBySession.set(sessionId, queued);
    void taskTracker.track(`memory:${sessionId}:${confirmedNodeId}`, queued);
  };

  const loreIndexDeps: LorebookIndexDeps = {
    db,
    resolveEmbeddingProvider: () => resolveSlotProvider(db, "embedding"),
    fetchImpl: options.outboundFetchImpl,
    lookupFn: options.lookupFn,
    taskTracker,
    shutdownSignal: shutdownAbortController.signal,
  };
  const lorebookIndexWarmer = createLorebookIndexWarmer(loreIndexDeps);

  const characterDeps = {
    db,
    onCharacterBookExtractedInTx: (
      conn: SqliteDb,
      characterId: string,
      book: Parameters<typeof syncEmbeddedCharacterBookInTx>[2],
    ) => {
      syncEmbeddedCharacterBookInTx(conn, characterId, book);
    },
    onCharacterBookExtracted: (characterId: string) => {
      const primary = getPrimaryCharacterLorebook(db, characterId);
      if (primary) {
        lorebookIndexWarmer.enqueue(primary.id, "import");
      }
    },
    onCharacterRenamedInTx: (conn: SqliteDb, characterId: string) => {
      invalidateCharacterLorebookEmbeddingsInTx(conn, characterId);
    },
    onCharacterRenamed: (characterId: string) => {
      for (const book of listLorebooks(db, characterId)) {
        if (book.characterId === characterId && book.enabled) {
          lorebookIndexWarmer.enqueue(book.id);
        }
      }
    },
    onBeforeDeleteCharacterInTx: (conn: SqliteDb, characterId: string) => {
      purgeCharacterMemoryVecInTx(
        conn,
        characterId,
        options.forceDisableVec ?? false,
      );
    },
    getCharacterExportBook: (conn: SqliteDb, characterId: string) =>
      getPrimaryCharacterLorebook(conn, characterId),
    isCharacterStreaming: (characterId: string) =>
      listSessions(db, characterId).some((session) =>
        turnRunner.isSessionActive(session.id),
      ),
  };

  const sessionDeps = {
    db,
    onNodeStarred: (sessionId: string, nodeId: string) => {
      clearFailedMemoryNodes(sessionId, [nodeId]);
      scheduleMemoryMaintenance(sessionId, nodeId);
    },
    onBeforeDeleteSessionInTx: (conn: SqliteDb, sessionId: string) => {
      clearFailedMemoryNodes(sessionId);
      wirePrefixDiagnostics.delete(sessionId);
      purgeSessionMemoryVecInTx(
        conn,
        sessionId,
        options.forceDisableVec ?? false,
      );
    },
    onBeforeInvalidateNodeMemoriesInTx: (
      conn: SqliteDb,
      sessionId: string,
      nodeIds: readonly string[],
    ) => {
      clearFailedMemoryNodes(sessionId, nodeIds);
      purgeNodeNonGlobalMemoriesInTx(
        conn,
        sessionId,
        nodeIds,
        options.forceDisableVec ?? false,
      );
    },
    shouldRetryFailedNodeExtraction: (sessionId: string, nodeId: string) =>
      retryableFailedNodesBySession.get(sessionId)?.has(nodeId) ?? false,
    onNodeMemoryInvalidated: (sessionId: string, nodeId: string) => {
      scheduleMemoryMaintenance(sessionId, nodeId);
    },
    isNodeExtracting: (nodeId: string) => isNodeMemoryExtracting(db, nodeId),
    onAfterForkInTx: (
      conn: SqliteDb,
      args: {
        readonly sourceSessionId: string;
        readonly targetSessionId: string;
        readonly nodeIdMap: ReadonlyMap<string, string>;
      },
    ) => {
      cloneSessionAncestryMemoriesInTx(conn, {
        ...args,
        forceDisableVec: options.forceDisableVec ?? false,
      });
    },
    onAfterLoopForkInTx: (
      conn: SqliteDb,
      args: {
        readonly sourceSessionId: string;
        readonly targetSessionId: string;
        readonly fromNodeId: string;
        readonly nodeIdMap: ReadonlyMap<string, string>;
        readonly activeAncestryNodeIds: readonly string[];
      },
    ) => {
      cloneLoopForkMemoriesInTx(conn, {
        ...args,
        forceDisableVec: options.forceDisableVec ?? false,
      });
    },
    isSessionStreaming: (sessionId: string) =>
      turnRunner.isSessionActive(sessionId),
    abortSessionStream: (sessionId: string) =>
      turnRunner.abortSession(sessionId),
    isSleepPending: () => false,
  };

  const runtimeStore: RuntimeSessionStore = {
    getSessionDetail: (sessionId) =>
      getSessionDetail(db, sessionId, {
        sleepPending: false,
      }),
    getCharacterById: (characterId) => getCharacterById(db, characterId),
    getPersonaById: (personaId) => {
      if (!personaId) {
        return null;
      }
      return listPersonas(db).find((p) => p.id === personaId) ?? null;
    },
    appendUserNode: (sessionId, parentId, content) =>
      appendUserNode(db, sessionId, parentId, content),
    appendAssistantNode: (
      sessionId,
      parentId,
      content,
      metadata,
      greetingIndex,
    ) =>
      appendAssistantNode(
        db,
        sessionId,
        parentId,
        content,
        metadata,
        greetingIndex,
      ),
    appendToAssistantNode: (sessionId, nodeId, deltaText, metadataPatch) =>
      appendToAssistantNode(
        db,
        sessionId,
        nodeId,
        deltaText,
        metadataPatch,
        sessionDeps,
      ),
    getMessageNode: (sessionId, nodeId) => getMessageNode(db, sessionId, nodeId),
    deleteMessageNode: (sessionId, nodeId, deleteOptions) => {
      deleteMessageNode(db, sessionId, nodeId, sessionDeps, deleteOptions);
    },
  };

  const wirePrefixDiagnostics = createWirePrefixDiagnosticsStore();

  const goldenPromptDeps: GoldenPromptDeps = {
    db,
    memoryDeps,
    fetchImpl: options.outboundFetchImpl,
    lookupFn: options.lookupFn,
  };

  const defaultGoldenCompiler: PromptCompilerFn = async (args) => {
    const retrievalCtx =
      args.mode === "turn" || args.mode === "swipe"
        ? buildStaticRetrievalContextForSession({
            db,
            session: args.session,
            character: args.character,
            persona: args.persona,
            modelContextWindow: args.modelContextWindow,
          })
        : null;
    const out = await buildGoldenPrompt(goldenPromptDeps, {
      ...args,
      skipDynamicStLore: retrievalCtx
        ? !retrievalCtx.config.includeStKeywords
        : false,
      excludeDynamicLoreIds:
        retrievalCtx && retrievalCtx.config.includeStKeywords
          ? collectActiveToolReadLoreIds(args.ancestry)
          : undefined,
      staticRetrievalBlock: retrievalCtx?.staticRetrievalBlock,
      extraStaticBookIds: retrievalCtx?.extraStaticBookIds,
    });
    return {
      ...out.compiled,
      outOfWindowNodeIds: out.outOfWindowNodeIds,
      injectedLoreIds: out.inspector.triggeredLorebookIds,
      injectedMemoryIds: out.inspector.injectedMemoryIds,
    };
  };

  const turnRunner = new TurnRunner({
    store: runtimeStore,
    resolveChatProvider: () => resolveSlotProvider(db, "chat"),
    promptCompiler: options.promptCompiler ?? defaultGoldenCompiler,
    resolveRetrievalRuntime: options.promptCompiler
      ? undefined
      : (args) =>
          createTurnRetrievalSession({
            db,
            memoryDeps,
            session: args.session,
            character: args.character,
            persona: args.persona,
            ancestry: args.ancestry,
            outOfWindowNodeIds: args.compiled.outOfWindowNodeIds ?? [],
            alreadyInjectedLoreIds: args.compiled.injectedLoreIds ?? [],
            alreadyInjectedMemoryIds: args.compiled.injectedMemoryIds ?? [],
            mode: args.mode,
            targetModelId: args.targetModelId,
            modelContextWindow: args.modelContextWindow,
            fetchImpl: options.outboundFetchImpl,
            lookupFn: options.lookupFn,
            compileFallbackPrompt: async (signal) => {
              const fallback = await buildGoldenPrompt(goldenPromptDeps, {
                session: args.session,
                character: args.character,
                persona: args.persona,
                ancestry: args.ancestry,
                directorsNote: args.directorsNote,
                mode: args.mode,
                targetModelId: args.targetModelId,
                modelContextWindow: args.modelContextWindow,
                skipDynamicStLore: false,
                staticRetrievalBlock: undefined,
                signal,
              });
              return {
                ...fallback.compiled,
                outOfWindowNodeIds: fallback.outOfWindowNodeIds,
                injectedLoreIds: fallback.inspector.triggeredLorebookIds,
                injectedMemoryIds: fallback.inspector.injectedMemoryIds,
              };
            },
          }),
    fauxChunkDelayMs: options.fauxChunkDelayMs,
    onTurnConfirmed: (sessionId, confirmedAssistantNodeId) => {
      if (
        getSessionSummary(db, sessionId)?.samplingParams
          .memoryExtractionEnabled === false
      ) {
        return;
      }
      scheduleMemoryMaintenance(sessionId, confirmedAssistantNodeId, {
        allowCompensatingRetry: true,
      });
    },
    outboundFetchImpl: options.outboundFetchImpl,
    lookupFn: options.lookupFn,
    prefixDiagnostics: wirePrefixDiagnostics,
  });

  const apiApp = base
    .get("/api/healthz", (c) => {
      const payload = v.parse(HealthResponseSchema, {
        status: "ok",
        version: APP_VERSION,
        devMode,
        serverNowMs: Date.now(),
      });
      return c.json(payload, 200);
    })
    .get("/api/bootstrap", (c) => {
      const payload = v.parse(BootstrapResponseSchema, {
        version: APP_VERSION,
        devMode,
        outboundProxyConfigured: isOutboundProxyConfigured(),
        providers: listProviders(db),
        slots: listSlots(db),
        effectiveArchivistSlot: getEffectiveArchivistSlot(db),
        characters: listCharacters(db),
        personas: listPersonas(db),
        sessions: listSessions(db),
        serverNowMs: Date.now(),
      });
      return c.json(payload, 200);
    })
    .route("/api/providers", createProviderRoutes(providerDeps))
    .route("/api/characters", createCharacterRoutes(characterDeps))
    .route("/api/personas", createPersonaRoutes(characterDeps))
    .route(
      "/api/lorebooks",
      createLorebookRoutes({
        db,
        indexDeps: loreIndexDeps,
        reindexLorebook: (lorebookId, signal) =>
          lorebookIndexWarmer.runSerializedReindex(lorebookId, signal, "manual"),
        enrichLorebookIndex: (lorebookId, enrichOpts, requestSignal) =>
          lorebookIndexWarmer.runExclusive(
            lorebookId,
            "lore-enrich",
            async (linkedSignal, report) => {
              const result = await enrichLorebookIndexInDb({
                db,
                lorebookId,
                textProvider: resolveArchivistProvider(db),
                embeddingProvider:
                  enrichOpts.includeEmbeddings === false
                    ? null
                    : resolveSlotProvider(db, "embedding"),
                resolveCurrentEmbeddingProvider:
                  enrichOpts.includeEmbeddings === false
                    ? undefined
                    : () => resolveSlotProvider(db, "embedding"),
                force: enrichOpts.force === true,
                signal: linkedSignal,
                onProgress: (done, total, title) => {
                  report.update({
                    phase: "enriching",
                    done,
                    total,
                    currentTitle: title,
                  });
                },
                onEmbeddingProgress: (done, total) => {
                  report.update({
                    phase: "embedding",
                    done,
                    total,
                    currentTitle: null,
                  });
                },
                fetchImpl: options.outboundFetchImpl,
                lookupFn: options.lookupFn,
              });
              if (!linkedSignal?.aborted) {
                report.complete({
                  total: result.total,
                  enriched: result.enriched,
                  embedded: result.embedded,
                  reused: result.reused,
                  failed: result.failed,
                  hasEmbeddingModel: result.embeddingModel !== null,
                });
              }
              return result;
            },
            requestSignal,
            { kind: "enrich", trigger: "manual" },
          ),
        onLorebookChanged: (lorebookId, trigger) => {
          lorebookIndexWarmer.enqueue(lorebookId, trigger ?? "background");
        },
        onLorebookDeleted: (lorebookId) => {
          lorebookIndexWarmer.clearLorebook(lorebookId);
        },
        getIndexStatus: () => lorebookIndexWarmer.getIndexStatus(),
      }),
    )
    .route("/api/sessions", createSessionRoutes(sessionDeps))
    .route("/api/sessions", createRuntimeRoutes(turnRunner, { taskTracker }))
    .route(
      "/api",
      createPromptRoutes({
        db,
        getPrefixDiagnostics: (sessionId) =>
          wirePrefixDiagnostics.inspect(sessionId),
        inspectSessionPrompt: (sessionId, directorsNote) => {
          const chatSlot = resolveSlotProvider(db, "chat");
          const modelContextWindow = chatSlot
            ? resolveKnownModelContextWindow(chatSlot.provider, chatSlot.modelId)
            : undefined;
          const session = getSessionSummary(db, sessionId);
          const character = session
            ? getCharacterById(db, session.characterId)
            : null;
          const persona = session?.personaId
            ? (listPersonas(db).find((p) => p.id === session.personaId) ?? null)
            : null;
          const retrievalCtx =
            session && character
              ? buildStaticRetrievalContextForSession({
                  db,
                  session,
                  character,
                  persona,
                  modelContextWindow,
                })
              : null;
          return inspectSessionPrompt(
            goldenPromptDeps,
            sessionId,
            directorsNote,
            chatSlot?.modelId,
            modelContextWindow,
            retrievalCtx
              ? {
                  skipDynamicStLore: !retrievalCtx.config.includeStKeywords,
                  excludeDynamicLoreIds: retrievalCtx.config.includeStKeywords
                    ? collectActiveToolReadLoreIds(resolveAncestry(db, sessionId))
                    : undefined,
                  staticRetrievalBlock: retrievalCtx.staticRetrievalBlock,
                  extraStaticBookIds: retrievalCtx.extraStaticBookIds,
                }
              : undefined,
          );
        },
      }),
    )
    .route("/api", createMemoryRoutes(memoryDeps));

  if (options.staticDistDir) {
    registerStaticHosting(apiApp, options.staticDistDir);
  }

  async function shutdown(drainTimeoutMs = 8_000): Promise<void> {
    isDraining = true;
    turnRunner.abortAll();
    const naturalBudgetMs = Math.max(100, Math.floor(drainTimeoutMs * 0.75));
    let drained = await taskTracker.drain(naturalBudgetMs);
    if (drained.remaining > 0) {
      shutdownAbortController.abort(new Error("Server shutting down"));
      const abortBudgetMs = Math.max(50, drainTimeoutMs - naturalBudgetMs);
      drained = await taskTracker.drain(abortBudgetMs);
    }
    if (ownsDb) {
      if (drained.remaining === 0) {
        closeDatabase(db);
      } else {
        process.stderr.write(
          `[parallax-server] shutdown drain timed out with ${String(drained.remaining)} active task(s); skipping hard DB close.\n`,
        );
      }
    }
    await closeOutboundProxyAgents();
  }

  return {
    app: apiApp,
    db,
    taskTracker,
    turnRunner,
    setDraining: (value: boolean) => {
      isDraining = value;
    },
    shutdown,
  };
}

export function createApp(options: ServerAppOptions = {}) {
  return createServerRuntime(options).app;
}

export type AppType = ReturnType<typeof createApp>;
