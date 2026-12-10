import {
  CreateMemoryInputSchema,
  UpdateMemoryInputSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import { jsonValidator } from "../../lib/validate.ts";
import {
  type MemoryServiceDeps,
  buildMemoryGraphPayload,
  createMemory,
  deleteMemory,
  getPendingExtractionCount,
  listSessionMemories,
  reindexMemories,
  updateMemory,
} from "./service.ts";

function combineAbortSignals(
  a?: AbortSignal,
  b?: AbortSignal,
): AbortSignal | undefined {
  if (a && b) {
    return AbortSignal.any([a, b]);
  }
  return a ?? b;
}

function trackRouteTask<T>(
  deps: MemoryServiceDeps,
  label: string,
  promise: Promise<T>,
): Promise<T> {
  return deps.taskTracker ? deps.taskTracker.track(label, promise) : promise;
}

export function createMemoryRoutes(deps: MemoryServiceDeps) {
  return new Hono()
    .get("/sessions/:id/memories", (c) => {
      const sessionId = c.req.param("id");
      const includeAllBranches = c.req.query("includeAllBranches") === "true";
      const memories = listSessionMemories(deps.db, sessionId, {
        includeAllBranches,
      });
      const pendingExtractionCount = getPendingExtractionCount(deps, sessionId);
      return c.json(
        {
          memories,
          pendingExtractionCount,
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post(
      "/sessions/:id/memories",
      jsonValidator(CreateMemoryInputSchema),
      async (c) => {
        const input = c.req.valid("json");
        const sessionId = c.req.param("id");
        const signal = combineAbortSignals(
          c.req.raw.signal,
          deps.shutdownSignal,
        );
        const created = await trackRouteTask(
          deps,
          `memory:create:${sessionId}`,
          createMemory(deps, sessionId, input, signal),
        );
        return c.json(created, 201);
      },
    )
    .get("/sessions/:id/memory-graph", (c) => {
      const payload = buildMemoryGraphPayload(deps.db, c.req.param("id"));
      return c.json(payload, 200);
    })
    .patch(
      "/memories/:id",
      jsonValidator(UpdateMemoryInputSchema),
      async (c) => {
        const input = c.req.valid("json");
        const memoryId = c.req.param("id");
        const signal = combineAbortSignals(
          c.req.raw.signal,
          deps.shutdownSignal,
        );
        const updated = await trackRouteTask(
          deps,
          `memory:update:${memoryId}`,
          updateMemory(deps, memoryId, input, signal),
        );
        return c.json(updated, 200);
      },
    )
    .delete("/memories/:id", (c) => {
      deleteMemory(deps.db, c.req.param("id"), deps.forceDisableVec ?? false);
      return c.body(null, 204);
    })
    .post("/memory/reindex", async (c) => {
      const signal = combineAbortSignals(c.req.raw.signal, deps.shutdownSignal);
      const result = await trackRouteTask(
        deps,
        "memory:reindex",
        reindexMemories(deps, signal),
      );
      return c.json(result, 200);
    });
}
