import {
  CreateSessionInputSchema,
  EditMessageNodeInputSchema,
  ForkSessionInputSchema,
  LoopForkSessionInputSchema,
  SelectBranchInputSchema,
  StarMessageNodeInputSchema,
  SwitchGreetingInputSchema,
  UpdateSessionInputSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import { AppError } from "../../lib/errors.ts";
import { buildContentDisposition } from "../../lib/http-transfer.ts";
import { jsonValidator } from "../../lib/validate.ts";
import { loopForkSessionFromNode } from "./loop-fork.ts";
import {
  type SessionServiceDeps,
  createSession,
  deleteMessageNode,
  deleteSession,
  editMessageNode,
  exportSessionJson,
  exportSessionJsonl,
  forkSessionFromNode,
  getSessionDetail,
  listSessions,
  selectBranch,
  starMessageNode,
  switchGreeting,
  updateSession,
} from "./service.ts";

function assertSessionNotStreaming(
  deps: SessionServiceDeps,
  sessionId: string,
): void {
  if (deps.isSessionStreaming?.(sessionId)) {
    throw new AppError(
      409,
      "SESSION_STREAM_ACTIVE",
      "Cannot modify or delete a session while a response is streaming.",
    );
  }
}

export function createSessionRoutes(deps: SessionServiceDeps) {
  return new Hono()
    .get("/", (c) => {
      const rawCharacterId = c.req.query("characterId")?.trim();
      const characterId =
        rawCharacterId && rawCharacterId.length > 0
          ? rawCharacterId
          : undefined;
      return c.json(
        {
          sessions: listSessions(deps.db, characterId),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/", jsonValidator(CreateSessionInputSchema), (c) => {
      const input = c.req.valid("json");
      const detail = createSession(deps.db, input);
      return c.json(detail, 201);
    })
    .get("/:id", (c) => {
      const sessionId = c.req.param("id");
      const detail = getSessionDetail(deps.db, sessionId, {
        sleepPending: deps.isSleepPending?.(sessionId) ?? false,
      });
      return c.json(detail, 200);
    })
    .get("/:id/export", (c) => {
      const id = c.req.param("id");
      const format = (c.req.query("format") ?? "json").trim().toLowerCase();
      if (format !== "json" && format !== "jsonl") {
        throw new AppError(
          400,
          "VALIDATION_FAILED",
          "Export format must be 'json' or 'jsonl'.",
        );
      }
      const exported =
        format === "jsonl"
          ? exportSessionJsonl(deps.db, id)
          : exportSessionJson(deps.db, id);
      c.header("Content-Type", exported.contentType);
      c.header(
        "Content-Disposition",
        buildContentDisposition(exported.filename, "session"),
      );
      c.header("X-Content-Type-Options", "nosniff");
      return c.body(exported.body, 200);
    })
    .patch("/:id", jsonValidator(UpdateSessionInputSchema), (c) => {
      const sessionId = c.req.param("id");
      const input = c.req.valid("json");
      if (
        input.samplingParams?.executionMode === "classic" ||
        input.samplingParams?.executionMode === null
      ) {
        deps.preemptSleep?.(sessionId);
      }
      const updated = updateSession(deps.db, sessionId, input);
      return c.json(updated, 200);
    })
    .delete("/:id", (c) => {
      const sessionId = c.req.param("id");
      deps.preemptSleep?.(sessionId);
      assertSessionNotStreaming(deps, sessionId);
      deleteSession(deps.db, sessionId, deps);
      return c.body(null, 204);
    })
    .post("/:id/select-branch", jsonValidator(SelectBranchInputSchema), (c) => {
      const sessionId = c.req.param("id");
      deps.preemptSleep?.(sessionId);
      assertSessionNotStreaming(deps, sessionId);
      const input = c.req.valid("json");
      const detail = selectBranch(deps.db, sessionId, input.nodeId);
      return c.json(detail, 200);
    })
    .post(
      "/:id/switch-greeting",
      jsonValidator(SwitchGreetingInputSchema),
      (c) => {
        const sessionId = c.req.param("id");
        deps.preemptSleep?.(sessionId);
        assertSessionNotStreaming(deps, sessionId);
        const input = c.req.valid("json");
        const detail = switchGreeting(
          deps.db,
          sessionId,
          input.greetingIndex,
        );
        return c.json(detail, 200);
      },
    )
    .post("/:id/fork", jsonValidator(ForkSessionInputSchema), (c) => {
      const input = c.req.valid("json");
      const detail = forkSessionFromNode(deps.db, c.req.param("id"), input, deps);
      return c.json(detail, 201);
    })
    .post("/:id/loop-fork", jsonValidator(LoopForkSessionInputSchema), (c) => {
      const input = c.req.valid("json");
      const detail = loopForkSessionFromNode(
        deps.db,
        c.req.param("id"),
        input,
        deps,
      );
      return c.json(detail, 201);
    })
    .patch(
      "/:id/messages/:nodeId",
      jsonValidator(EditMessageNodeInputSchema),
      (c) => {
        const sessionId = c.req.param("id");
        deps.preemptSleep?.(sessionId);
        assertSessionNotStreaming(deps, sessionId);
        const input = c.req.valid("json");
        const updated = editMessageNode(
          deps.db,
          sessionId,
          c.req.param("nodeId"),
          input,
          deps,
        );
        return c.json(updated, 200);
      },
    )
    .patch(
      "/:id/messages/:nodeId/star",
      jsonValidator(StarMessageNodeInputSchema),
      (c) => {
        const input = c.req.valid("json");
        const updated = starMessageNode(
          deps,
          c.req.param("id"),
          c.req.param("nodeId"),
          input.starred,
        );
        return c.json(updated, 200);
      },
    )
    .delete("/:id/messages/:nodeId", (c) => {
      const sessionId = c.req.param("id");
      deps.preemptSleep?.(sessionId);
      assertSessionNotStreaming(deps, sessionId);
      const result = deleteMessageNode(
        deps.db,
        sessionId,
        c.req.param("nodeId"),
        deps,
      );
      return c.json(result, 200);
    });
}
