import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useSessionPolling } from "../hooks/useSessionPolling.ts";
import { useSessionStreamMap } from "../hooks/useSessionStreamMap.ts";

const encoder = new TextEncoder();

function createControlledSseResponse() {
  let ctrl!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      ctrl = controller;
    },
  });
  return {
    response: new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream; charset=utf-8" },
    }),
    pushFrame(frame: unknown) {
      ctrl.enqueue(encoder.encode(`data: ${JSON.stringify(frame)}\n\n`));
    },
    close() {
      try {
        ctrl.close();
      } catch {
        // Already closed on abort.
      }
    },
  };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("useSessionStreamMap isolation, rAF batching & 409 lock", () => {
  it("isolates concurrent streams by sessionId and retains aborted partial text independently", async () => {
    const streamA = createControlledSseResponse();
    const streamB = createControlledSseResponse();

    const rafQueue: FrameRequestCallback[] = [];
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    const flushRaf = () => {
      while (rafQueue.length > 0) {
        const cb = rafQueue.shift();
        cb?.(performance.now());
      }
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/sessions/sess_a/turns")) {
        return streamA.response;
      }
      if (url.includes("/sessions/sess_b/turns")) {
        return streamB.response;
      }
      if (url.endsWith("/stop")) {
        return Response.json({ stopped: true, serverNowMs: Date.now() });
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useSessionStreamMap());

    let promiseA!: ReturnType<typeof result.current.startStream>;
    let promiseB!: ReturnType<typeof result.current.startStream>;

    await act(async () => {
      promiseA = result.current.startStream({
        sessionId: "sess_a",
        kind: "turn",
        url: "/api/sessions/sess_a/turns",
        body: { content: "A问" },
      });
      promiseB = result.current.startStream({
        sessionId: "sess_b",
        kind: "turn",
        url: "/api/sessions/sess_b/turns",
        body: { content: "B问" },
      });
      await Promise.resolve();
    });

    // Push multiple deltas within one animation frame (coalesced via rAF).
    await act(async () => {
      streamA.pushFrame({ type: "delta", delta: "甲第一段" });
      streamA.pushFrame({ type: "delta", delta: "·第二段" });
      streamB.pushFrame({ type: "delta", delta: "乙回复" });
      await new Promise((r) => setTimeout(r, 10));
    });

    // Pending deltas coalesce into a single scheduled rAF commit.
    expect(rafQueue.length).toBe(1);

    act(() => {
      flushRaf();
    });

    expect(result.current.streamMap.get("sess_a")?.content).toBe(
      "甲第一段·第二段",
    );
    expect(result.current.streamMap.get("sess_b")?.content).toBe("乙回复");

    // Abort sess_a — keeps partial content with status="aborted"; sess_b stays streaming.
    await act(async () => {
      result.current.stopStream("sess_a", true);
      const resA = await promiseA;
      expect(resA.ok).toBe(true);
      if (resA.ok) {
        expect(resA.aborted).toBe(true);
      }
    });

    expect(result.current.streamMap.get("sess_a")?.status).toBe("aborted");
    expect(result.current.streamMap.get("sess_a")?.content).toBe(
      "甲第一段·第二段",
    );
    expect(result.current.streamMap.get("sess_b")?.status).toBe("streaming");

    // Finish sess_b cleanly.
    await act(async () => {
      streamB.pushFrame({
        type: "done",
        assistantNodeId: "b_node",
        promptTokens: 10,
        completionTokens: 5,
        serverNowMs: Date.now(),
      });
      streamB.close();
      const resB = await promiseB;
      expect(resB.ok).toBe(true);
      if (resB.ok) {
        expect(resB.aborted).toBe(false);
      }
    });

    expect(result.current.streamMap.has("sess_b")).toBe(false);
    expect(result.current.streamMap.get("sess_a")?.status).toBe("aborted");
  });

  it("maps HTTP 409 SESSION_STREAM_ACTIVE to friendly lock message without conflating with 412", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      Response.json(
        {
          error: {
            code: "SESSION_STREAM_ACTIVE",
            message: "Stream busy",
            requestId: "req_1",
          },
          serverNowMs: Date.now(),
        },
        { status: 409 },
      ),
    );

    const { result } = renderHook(() => useSessionStreamMap());
    let outcome!: Awaited<ReturnType<typeof result.current.startStream>>;

    await act(async () => {
      outcome = await result.current.startStream({
        sessionId: "sess_lock",
        kind: "turn",
        url: "/api/sessions/sess_lock/turns",
        body: { content: "并发" },
      });
    });

    expect(outcome.ok).toBe(false);
    if (!outcome.ok) {
      expect(outcome.status).toBe(409);
      expect(outcome.code).toBe("SESSION_STREAM_ACTIVE");
      expect(outcome.message).toContain("正在生成中");
    }
  });

  it("M6-web: clears lingering activeToolLabel and settles pending liveLookupSteps when first delta arrives without tool_result", async () => {
    const controlled = createControlledSseResponse();
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      cb(performance.now());
      return 1;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);
    vi.spyOn(globalThis, "fetch").mockResolvedValue(controlled.response);

    const { result } = renderHook(() => useSessionStreamMap());

    let streamPromise!: ReturnType<typeof result.current.startStream>;
    await act(async () => {
      streamPromise = result.current.startStream({
        sessionId: "sess_m6",
        kind: "turn",
        url: "/api/sessions/sess_m6/turns",
        body: { content: "翻阅灯塔旧档" },
      });
      await Promise.resolve();
    });

    await act(async () => {
      controlled.pushFrame({
        type: "meta",
        turnId: "t_m6",
        userNodeId: "u_m6",
        assistantNodeId: "pending_t_m6",
        serverNowMs: Date.now(),
      });
      controlled.pushFrame({
        type: "tool_call",
        callId: "call_timed_out_1",
        toolName: "search_lorebook",
        argsJson: JSON.stringify({ query: "灯塔" }),
      });
      await new Promise((r) => setTimeout(r, 15));
    });

    expect(result.current.streamMap.get("sess_m6")?.activeToolLabel).toBe(
      "正在翻阅世界书…",
    );
    expect(
      result.current.streamMap.get("sess_m6")?.liveLookupSteps?.[0]?.done,
    ).toBe(false);

    // Timeout occurs before tool_result -> actor begins streaming prose directly
    await act(async () => {
      controlled.pushFrame({ type: "delta", delta: "海雾漫过青石台阶。" });
      await new Promise((r) => setTimeout(r, 15));
    });

    const entry = result.current.streamMap.get("sess_m6");
    expect(entry?.activeToolLabel).toBeNull();
    expect(entry?.liveLookupSteps?.[0]?.done).toBe(true);
    expect(entry?.liveLookupSteps?.[0]?.summary).toBe("查阅已中断");

    await act(async () => {
      controlled.pushFrame({
        type: "done",
        assistantNodeId: "a_m6",
        promptTokens: 100,
        completionTokens: 10,
        finishReason: "stop",
        serverNowMs: Date.now(),
      });
      controlled.close();
      await streamPromise;
    });
  });

  it("sends turnId on POST /:id/stop after meta arrives and skips untargeted stop before meta", async () => {
    const preMetaStream = createControlledSseResponse();
    const withMetaStream = createControlledSseResponse();
    const stopCalls: Array<{ readonly url: string; readonly body: string | null }> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/sessions/sess_pre/turns")) {
        return preMetaStream.response;
      }
      if (url.includes("/sessions/sess_meta/turns")) {
        return withMetaStream.response;
      }
      if (url.endsWith("/stop")) {
        stopCalls.push({
          url,
          body: typeof init?.body === "string" ? init.body : null,
        });
        return Response.json({ stopped: true, serverNowMs: Date.now() });
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useSessionStreamMap());

    let prePromise!: ReturnType<typeof result.current.startStream>;
    await act(async () => {
      prePromise = result.current.startStream({
        sessionId: "sess_pre",
        kind: "turn",
        url: "/api/sessions/sess_pre/turns",
        body: { content: "尚未收到 meta" },
      });
      await Promise.resolve();
    });

    await act(async () => {
      result.current.stopStream("sess_pre", true);
      const res = await prePromise;
      expect(res.ok).toBe(true);
    });
    expect(stopCalls).toHaveLength(0);

    let metaPromise!: ReturnType<typeof result.current.startStream>;
    await act(async () => {
      metaPromise = result.current.startStream({
        sessionId: "sess_meta",
        kind: "turn",
        url: "/api/sessions/sess_meta/turns",
        body: { content: "已收到 meta" },
      });
      await Promise.resolve();
    });

    await act(async () => {
      withMetaStream.pushFrame({
        type: "meta",
        turnId: "turn_target_42",
        userNodeId: "u_42",
        assistantNodeId: "a_42",
        serverNowMs: Date.now(),
      });
      await new Promise((r) => setTimeout(r, 15));
    });

    await act(async () => {
      result.current.stopStream("sess_meta", true);
      const res = await metaPromise;
      expect(res.ok).toBe(true);
    });
    expect(stopCalls).toHaveLength(1);
    expect(stopCalls[0]?.url).toContain("/sessions/sess_meta/stop");
    expect(JSON.parse(stopCalls[0]?.body ?? "null")).toEqual({
      turnId: "turn_target_42",
    });
  });

  it("waits briefly for server aborted done frame with userNodeRolledBack, clears thinking-only overlay, and always fires onAborted", async () => {
    const controlled = createControlledSseResponse();
    const onAborted = vi.fn();
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      cb(performance.now());
      return 1;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : String(input);
      if (url.includes("/turns")) {
        return controlled.response;
      }
      if (url.endsWith("/stop")) {
        queueMicrotask(() => {
          controlled.pushFrame({
            type: "done",
            assistantNodeId: "",
            promptTokens: null,
            completionTokens: null,
            finishReason: "aborted",
            userNodeRolledBack: true,
            serverNowMs: Date.now(),
          });
          controlled.close();
        });
        return Response.json({ stopped: true, serverNowMs: Date.now() });
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useSessionStreamMap());
    let streamPromise!: ReturnType<typeof result.current.startStream>;
    await act(async () => {
      streamPromise = result.current.startStream({
        sessionId: "sess_think_abort",
        kind: "turn",
        url: "/api/sessions/sess_think_abort/turns",
        body: { content: "试探台词" },
        onAborted,
      });
      await Promise.resolve();
    });

    await act(async () => {
      controlled.pushFrame({
        type: "meta",
        turnId: "turn_think_1",
        userNodeId: "u_think_1",
        assistantNodeId: "pending_1",
        serverNowMs: Date.now(),
      });
      controlled.pushFrame({ type: "thinking_delta", delta: "正在思考…" });
      await new Promise((r) => setTimeout(r, 15));
    });

    let outcome!: Awaited<ReturnType<typeof result.current.startStream>>;
    await act(async () => {
      result.current.stopStream("sess_think_abort", true);
      outcome = await streamPromise;
    });

    expect(outcome.ok).toBe(true);
    if (outcome.ok && outcome.aborted) {
      expect(outcome.userNodeRolledBack).toBe(true);
    }
    expect(onAborted).toHaveBeenCalledTimes(1);
    expect(onAborted.mock.calls[0]?.[1]).toEqual({ userNodeRolledBack: true });
    // Thinking-only overlay is cleared once rollback is confirmed.
    expect(result.current.streamMap.has("sess_think_abort")).toBe(false);
  });

  it("still invokes onAborted when stopping a 0-chunk stream before meta arrives", async () => {
    const controlled = createControlledSseResponse();
    const onAborted = vi.fn();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(controlled.response);

    const { result } = renderHook(() => useSessionStreamMap());
    let streamPromise!: ReturnType<typeof result.current.startStream>;
    await act(async () => {
      streamPromise = result.current.startStream({
        sessionId: "sess_empty_abort",
        kind: "turn",
        url: "/api/sessions/sess_empty_abort/turns",
        body: { content: "秒停" },
        onAborted,
      });
      await Promise.resolve();
    });

    await act(async () => {
      result.current.stopStream("sess_empty_abort", true);
      const outcome = await streamPromise;
      expect(outcome.ok).toBe(true);
      if (outcome.ok) {
        expect(outcome.aborted).toBe(true);
      }
    });

    expect(onAborted).toHaveBeenCalledTimes(1);
    expect(result.current.streamMap.has("sess_empty_abort")).toBe(false);
  });
});

describe("useSessionPolling conditional visibility & pending guard", () => {
  it("polls every 2s strictly when visible and pendingExtractionCount > 0 or sleepPending", () => {
    vi.useFakeTimers();
    let visState: DocumentVisibilityState = "visible";
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => visState,
    });

    const onPollMemories = vi.fn();
    const onPollSession = vi.fn();

    const { result, rerender } = renderHook(
      (props: { pending: number; sleep: boolean }) =>
        useSessionPolling({
          sessionId: "s_1",
          pendingExtractionCount: props.pending,
          sleepPending: props.sleep,
          intervalMs: 2000,
          onPollMemories,
          onPollSession,
        }),
      { initialProps: { pending: 0, sleep: false } },
    );

    expect(result.current.isPolling).toBe(false);
    vi.advanceTimersByTime(6000);
    expect(onPollMemories).not.toHaveBeenCalled();
    expect(onPollSession).not.toHaveBeenCalled();

    // Activate memory extraction polling.
    rerender({ pending: 2, sleep: false });
    expect(result.current.isPolling).toBe(true);
    vi.advanceTimersByTime(4000);
    expect(onPollMemories).toHaveBeenCalledTimes(2);
    expect(onPollSession).not.toHaveBeenCalled();

    // Hide document -> polling stops immediately.
    act(() => {
      visState = "hidden";
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(result.current.isPolling).toBe(false);
    vi.advanceTimersByTime(6000);
    expect(onPollMemories).toHaveBeenCalledTimes(2);

    // Return visible + sleepPending active -> polls both until cleared.
    act(() => {
      visState = "visible";
      document.dispatchEvent(new Event("visibilitychange"));
    });
    rerender({ pending: 1, sleep: true });
    vi.advanceTimersByTime(2000);
    expect(onPollMemories).toHaveBeenCalledTimes(3);
    expect(onPollSession).toHaveBeenCalledTimes(1);

    // Count drops to 0 -> stops cleanly.
    rerender({ pending: 0, sleep: false });
    expect(result.current.isPolling).toBe(false);
    vi.advanceTimersByTime(6000);
    expect(onPollMemories).toHaveBeenCalledTimes(3);
    expect(onPollSession).toHaveBeenCalledTimes(1);
  });

  it("pauses polling while paused=true (active stream) and resumes afterward", () => {
    vi.useFakeTimers();
    const onPollMemories = vi.fn();
    const onPollSession = vi.fn();
    const { result, rerender } = renderHook(
      ({ paused }: { paused: boolean }) =>
        useSessionPolling({
          sessionId: "sess_1",
          pendingExtractionCount: 2,
          sleepPending: true,
          paused,
          onPollMemories,
          onPollSession,
        }),
      { initialProps: { paused: true } },
    );

    expect(result.current.isPolling).toBe(false);
    vi.advanceTimersByTime(6000);
    expect(onPollMemories).not.toHaveBeenCalled();
    expect(onPollSession).not.toHaveBeenCalled();

    rerender({ paused: false });
    expect(result.current.isPolling).toBe(true);
    vi.advanceTimersByTime(2000);
    expect(onPollMemories).toHaveBeenCalledTimes(1);
    expect(onPollSession).toHaveBeenCalledTimes(1);
  });
});
