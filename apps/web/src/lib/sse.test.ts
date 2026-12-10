import type { SseFrame } from "@parallax/shared";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SseStreamError, consumeSseStream } from "./sse.ts";

function makeChunkedStream(chunks: readonly Uint8Array[]): ReadableStream<Uint8Array> {
  let idx = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      const next = chunks[idx];
      idx += 1;
      if (next !== undefined) {
        controller.enqueue(next);
      } else {
        controller.close();
      }
    },
  });
}

describe("consumeSseStream", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("reassembles SSE frames split across arbitrary byte & UTF-8 chunk boundaries", async () => {
    const encoder = new TextEncoder();
    const rawSse = [
      `data: ${JSON.stringify({ type: "meta", turnId: "t1", userNodeId: "u1", assistantNodeId: "a1", serverNowMs: 1000 })}\r\n\r\n`,
      `data: ${JSON.stringify({ type: "thinking_delta", delta: "先整理情绪" })}\n\n`,
      `data: ${JSON.stringify({ type: "delta", delta: "“欢迎回来，旅人。”" })}\r\n\r\n`,
      `data: ${JSON.stringify({ type: "done", assistantNodeId: "a1", promptTokens: 120, completionTokens: 48, serverNowMs: 2000 })}\n\n`,
    ].join("");

    const fullBytes = encoder.encode(rawSse);
    // Slice into tiny 5-byte chunks to split multi-byte CJK UTF-8 sequences, JSON, and CRLF pairs.
    const chunks: Uint8Array[] = [];
    for (let offset = 0; offset < fullBytes.byteLength; offset += 5) {
      chunks.push(fullBytes.subarray(offset, offset + 5));
    }

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(makeChunkedStream(chunks), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const frames: SseFrame[] = [];
    await consumeSseStream(
      "/api/sessions/s1/turns",
      { method: "POST", body: { content: "你好" } },
      (frame) => {
        frames.push(frame);
      },
    );

    expect(frames).toHaveLength(4);
    expect(frames[0]?.type).toBe("meta");
    expect(frames[1]).toEqual({ type: "thinking_delta", delta: "先整理情绪" });
    expect(frames[2]).toEqual({ type: "delta", delta: "“欢迎回来，旅人。”" });
    expect(frames[3]?.type).toBe("done");
  });

  it("ignores : ping comment lines and resets the watchdog timer on heartbeat bytes", async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const send = (text: string, delayMs: number) =>
          setTimeout(() => {
            controller.enqueue(encoder.encode(text));
          }, delayMs);

        // Watchdog is 60ms; pings arrive every 25ms over 100ms total.
        send(": ping\n\n", 20);
        send(": ping\n\n", 45);
        send(
          `data: ${JSON.stringify({ type: "delta", delta: "保活成功" })}\n\n`,
          70,
        );
        send(": ping\n\n", 95);
        setTimeout(() => {
          controller.enqueue(
            encoder.encode(
              `data: ${JSON.stringify({ type: "done", assistantNodeId: "a1", promptTokens: null, completionTokens: null, serverNowMs: 3000 })}\n\n`,
            ),
          );
          controller.close();
        }, 120);
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const frames: SseFrame[] = [];
    await consumeSseStream(
      "/api/sessions/s1/turns",
      { method: "POST", body: { content: "hi" }, watchdogMs: 65 },
      (frame) => {
        frames.push(frame);
      },
    );

    expect(frames).toEqual([
      { type: "delta", delta: "保活成功" },
      {
        type: "done",
        assistantNodeId: "a1",
        promptTokens: null,
        completionTokens: null,
        serverNowMs: 3000,
      },
    ]);
  });

  it("throws a clear error when TCP stream closes unexpectedly without done or error frame", async () => {
    const encoder = new TextEncoder();
    const partial = encoder.encode(
      `data: ${JSON.stringify({ type: "delta", delta: "半截输出" })}\n\n`,
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(makeChunkedStream([partial]), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const frames: SseFrame[] = [];
    await expect(
      consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" } },
        (frame) => frames.push(frame),
      ),
    ).rejects.toThrow("流式连接意外中断");

    expect(frames).toEqual([{ type: "delta", delta: "半截输出" }]);
  });

  it("accepts a terminal error frame without throwing unexpected close", async () => {
    const encoder = new TextEncoder();
    const payload = encoder.encode(
      `data: ${JSON.stringify({ type: "error", code: "UPSTREAM_UNAVAILABLE", message: "上游模型暂时不可用", requestId: "req-1" })}\n\n`,
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(makeChunkedStream([payload]), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const frames: SseFrame[] = [];
    await consumeSseStream(
      "/api/sessions/s1/turns",
      { method: "POST", body: { content: "hi" } },
      (frame) => frames.push(frame),
    );

    expect(frames).toHaveLength(1);
    expect(frames[0]?.type).toBe("error");
  });

  it("throws structured SseStreamError preserving code and status on non-OK HTTP responses", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          error: {
            code: "SESSION_STREAM_ACTIVE",
            message: "当前会话已有进行中的生成任务",
            requestId: "req-409",
          },
          serverNowMs: 4000,
        }),
        {
          status: 409,
          headers: { "Content-Type": "application/json" },
        },
      ),
    );

    let caught: unknown;
    try {
      await consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" } },
        () => undefined,
      );
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(SseStreamError);
    expect((caught as SseStreamError).code).toBe("SESSION_STREAM_ACTIVE");
    expect((caught as SseStreamError).status).toBe(409);
    expect((caught as SseStreamError).message).toBe(
      "当前会话已有进行中的生成任务",
    );
  });

  it("aborts cleanly when stream stalls past watchdogMs", async () => {
    const stalledStream = new ReadableStream<Uint8Array>({
      start() {
        // Intentionally never emits or closes.
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(stalledStream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    let caught: unknown;
    try {
      await consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" }, watchdogMs: 35 },
        () => undefined,
      );
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(SseStreamError);
    expect((caught as SseStreamError).code).toBe("SSE_WATCHDOG_TIMEOUT");
  });

  it("does not throw unexpected close when caller aborts an in-flight stream", async () => {
    const encoder = new TextEncoder();
    const ac = new AbortController();

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            `data: ${JSON.stringify({ type: "delta", delta: "片段" })}\n\n`,
          ),
        );
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const frames: SseFrame[] = [];
    await consumeSseStream(
      "/api/sessions/s1/turns",
      { method: "POST", body: { content: "hi" }, signal: ac.signal },
      (frame) => {
        frames.push(frame);
        ac.abort();
      },
    );

    expect(frames).toEqual([{ type: "delta", delta: "片段" }]);
  });

  it("rejects malformed SSE frames that fail SseFrameSchema validation", async () => {
    const encoder = new TextEncoder();
    const badFrame = encoder.encode(
      `data: ${JSON.stringify({ type: "unknown_event", foo: 1 })}\n\n`,
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(makeChunkedStream([badFrame]), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    let caught: unknown;
    try {
      await consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" } },
        () => undefined,
      );
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(SseStreamError);
    expect((caught as SseStreamError).code).toBe("SSE_INVALID_FRAME");
  });

  it("clears watchdog and settles immediately after terminal done or error frame even if EOF stalls", async () => {
    vi.useFakeTimers();
    try {
      const encoder = new TextEncoder();
      const cancelDoneSpy = vi.fn(async () => undefined);
      const hangingDoneStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              `data: ${JSON.stringify({ type: "delta", delta: "尾段正文" })}\n\n` +
                `data: ${JSON.stringify({
                  type: "done",
                  assistantNodeId: "a_1",
                  promptTokens: 10,
                  completionTokens: 4,
                  finishReason: "stop",
                  serverNowMs: 1234,
                })}\n\n`,
            ),
          );
          // Intentionally leave open to simulate stalled EOF behind a proxy.
        },
        cancel: cancelDoneSpy,
      });

      vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
        new Response(hangingDoneStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      );

      const doneFrames: SseFrame[] = [];
      let doneSettled = false;
      const donePromise = consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" }, watchdogMs: 500 },
        (frame) => doneFrames.push(frame),
      ).then(() => {
        doneSettled = true;
      });

      await vi.advanceTimersByTimeAsync(1_000);
      await expect(donePromise).resolves.toBeUndefined();
      expect(doneSettled).toBe(true);
      expect(doneFrames.map((f) => f.type)).toEqual(["delta", "done"]);
      expect(cancelDoneSpy).toHaveBeenCalledTimes(1);

      const hangingErrorStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              `data: ${JSON.stringify({
                type: "error",
                code: "UPSTREAM_STREAM_ERROR",
                message: "上游中断",
                requestId: "req-err",
              })}\n\n`,
            ),
          );
        },
      });
      vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
        new Response(hangingErrorStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
      );

      const errFrames: SseFrame[] = [];
      const errPromise = consumeSseStream(
        "/api/sessions/s1/turns",
        { method: "POST", body: { content: "hi" }, watchdogMs: 500 },
        (frame) => errFrames.push(frame),
      );
      await vi.advanceTimersByTimeAsync(1_000);
      await expect(errPromise).resolves.toBeUndefined();
      expect(errFrames).toHaveLength(1);
      expect(errFrames[0]?.type).toBe("error");
    } finally {
      vi.useRealTimers();
    }
  });
});
