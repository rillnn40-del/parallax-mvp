import { randomUUID } from "node:crypto";
import {
  ContinueTurnInputSchema,
  ImpersonateInputSchema,
  SendTurnInputSchema,
  type SseFrame,
  StopTurnInputSchema,
  SwipeTurnInputSchema,
} from "@parallax/shared";
import { type Context, Hono } from "hono";
import * as v from "valibot";
import { AppError } from "../../lib/errors.ts";
import type { TaskTracker } from "../../lib/task-tracker.ts";
import { jsonValidator } from "../../lib/validate.ts";
import type { PreparedStreamHandle, TurnRunner } from "./turn-runner.ts";

export interface RuntimeRoutesOptions {
  readonly heartbeatIntervalMs?: number;
  readonly taskTracker?: TaskTracker;
}

const DEFAULT_HEARTBEAT_INTERVAL_MS = 15_000;
const encoder = new TextEncoder();

function formatSseFrame(frame: SseFrame): string {
  return `event: ${frame.type}\ndata: ${JSON.stringify(frame)}\n\n`;
}

function createSseResponse(
  c: Context,
  prepared: PreparedStreamHandle,
  heartbeatIntervalMs: number,
  taskTracker?: TaskTracker,
): Response {
  const requestId =
    c.res.headers.get("X-Request-Id") ??
    c.req.header("x-request-id") ??
    randomUUID();
  // Keep the raw Request reachable for the lifetime of the SSE stream so Node 22 /
  // undici cannot GC the Request and detach `req.signal` abort forwarding mid-stream.
  let retainedRequest: Request | null = c.req.raw;
  const reqSignal = retainedRequest.signal;
  const streamAbortController = new AbortController();

  let closed = false;
  let heartbeatTimer: ReturnType<typeof setInterval> | null = null;

  const stopHeartbeat = () => {
    if (heartbeatTimer !== null) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
  };

  const onReqAbort = () => {
    retainedRequest = null;
    streamAbortController.abort(reqSignal.reason);
  };
  const detachReqAbort = () => {
    if (retainedRequest !== null) {
      retainedRequest.signal.removeEventListener("abort", onReqAbort);
      retainedRequest = null;
    }
  };
  if (reqSignal.aborted) {
    onReqAbort();
    retainedRequest = null;
  } else {
    reqSignal.addEventListener("abort", onReqAbort, { once: true });
  }

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const safeEnqueue = (payload: string) => {
        if (closed) {
          return;
        }
        try {
          controller.enqueue(encoder.encode(payload));
        } catch {
          closed = true;
          stopHeartbeat();
          streamAbortController.abort();
        }
      };

      const safeClose = () => {
        if (closed) {
          return;
        }
        closed = true;
        stopHeartbeat();
        try {
          controller.close();
        } catch {
          // Stream already closed or errored by consumer
        }
      };

      const emit = (frame: SseFrame) => {
        safeEnqueue(formatSseFrame(frame));
      };

      heartbeatTimer = setInterval(() => {
        safeEnqueue(": ping\n\n");
      }, heartbeatIntervalMs);

      const execPromise = (async () => {
        try {
          await prepared.execute(emit, streamAbortController.signal, requestId);
        } catch (err) {
          if (!streamAbortController.signal.aborted) {
            const code =
              err instanceof AppError ? err.code : "STREAM_EXECUTION_ERROR";
            const message =
              err instanceof Error ? err.message : "Unexpected stream error.";
            emit({
              type: "error",
              code,
              message,
              requestId,
            });
          }
        } finally {
          detachReqAbort();
          prepared.release();
          safeClose();
        }
      })();
      if (taskTracker) {
        void taskTracker.track(`turn:${prepared.turnId}`, execPromise);
      } else {
        void execPromise;
      }
    },
    cancel() {
      closed = true;
      stopHeartbeat();
      detachReqAbort();
      streamAbortController.abort(new Error("SSE client disconnected."));
    },
  });

  const headers = new Headers({
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
  const existingRequestId = c.res.headers.get("X-Request-Id");
  if (existingRequestId) {
    headers.set("X-Request-Id", existingRequestId);
  }
  const existingNoSniff = c.res.headers.get("X-Content-Type-Options");
  if (existingNoSniff) {
    headers.set("X-Content-Type-Options", existingNoSniff);
  }

  return new Response(stream, {
    status: 200,
    headers,
  });
}

export function createRuntimeRoutes(
  runner: TurnRunner,
  options: RuntimeRoutesOptions = {},
) {
  const heartbeatIntervalMs =
    options.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS;

  return new Hono()
    .post("/:id/turns", jsonValidator(SendTurnInputSchema), (c) => {
      const sessionId = c.req.param("id");
      const input = c.req.valid("json");
      const prepared = runner.prepareTurn(sessionId, input);
      return createSseResponse(
        c,
        prepared,
        heartbeatIntervalMs,
        options.taskTracker,
      );
    })
    .post("/:id/swipe", jsonValidator(SwipeTurnInputSchema), (c) => {
      const sessionId = c.req.param("id");
      const input = c.req.valid("json");
      const prepared = runner.prepareSwipe(sessionId, input);
      return createSseResponse(
        c,
        prepared,
        heartbeatIntervalMs,
        options.taskTracker,
      );
    })
    .post("/:id/continue", jsonValidator(ContinueTurnInputSchema), (c) => {
      const sessionId = c.req.param("id");
      const input = c.req.valid("json");
      const prepared = runner.prepareContinue(sessionId, input);
      return createSseResponse(
        c,
        prepared,
        heartbeatIntervalMs,
        options.taskTracker,
      );
    })
    .post("/:id/impersonate", jsonValidator(ImpersonateInputSchema), (c) => {
      const sessionId = c.req.param("id");
      const input = c.req.valid("json");
      const prepared = runner.prepareImpersonate(sessionId, input);
      return createSseResponse(
        c,
        prepared,
        heartbeatIntervalMs,
        options.taskTracker,
      );
    })
    .post("/:id/stop", async (c) => {
      const sessionId = c.req.param("id");
      let expectedTurnId: string | undefined;
      const rawBody = await c.req.text();
      if (rawBody.trim().length > 0) {
        let parsedJson: unknown;
        try {
          parsedJson = JSON.parse(rawBody);
        } catch {
          throw new AppError(400, "VALIDATION_FAILED", "Invalid JSON payload.");
        }
        const parsed = v.safeParse(StopTurnInputSchema, parsedJson);
        if (!parsed.success) {
          const firstIssue = parsed.issues[0];
          const dotPath = firstIssue ? v.getDotPath(firstIssue) : null;
          const rawMessage = firstIssue?.message ?? "Invalid stop payload.";
          throw new AppError(
            400,
            "VALIDATION_FAILED",
            dotPath && dotPath.length > 0
              ? `${dotPath}: ${rawMessage}`
              : rawMessage,
          );
        }
        expectedTurnId = parsed.output.turnId;
      }
      const stopped = runner.abortSession(sessionId, expectedTurnId);
      return c.json(
        {
          stopped,
          serverNowMs: Date.now(),
        },
        200,
      );
    });
}
