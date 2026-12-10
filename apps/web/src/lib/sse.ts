import { type SseFrame, SseFrameSchema } from "@parallax/shared";
import { readApiError } from "./api.ts";

export const DEFAULT_SSE_WATCHDOG_MS = 37_500;

export interface ConsumeSseInit {
  readonly method?: string;
  readonly body?: unknown;
  readonly signal?: AbortSignal;
  readonly watchdogMs?: number;
}

export class SseStreamError extends Error {
  readonly code: string;
  readonly status: number | undefined;

  constructor(message: string, code: string, status?: number) {
    super(message);
    this.name = "SseStreamError";
    this.code = code;
    this.status = status;
  }
}

function createAbortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) {
    return signal.reason;
  }
  const err = new Error("流式请求已取消");
  err.name = "AbortError";
  return err;
}

function validateSseFrame(payload: unknown): SseFrame {
  const result = SseFrameSchema["~standard"].validate(payload);
  if (result instanceof Promise) {
    throw new SseStreamError("流式数据帧校验不支持异步模式", "SSE_INVALID_FRAME");
  }
  if ("issues" in result && result.issues) {
    const detail = result.issues[0]?.message ?? "数据结构不符合预期";
    throw new SseStreamError(
      `流式数据帧格式无效（${detail}）`,
      "SSE_INVALID_FRAME",
    );
  }
  return result.value;
}

function extractLines(
  input: string,
  flushAll: boolean,
): { readonly lines: readonly string[]; readonly rest: string } {
  const lines: string[] = [];
  let lineStart = 0;
  let i = 0;

  while (i < input.length) {
    const ch = input[i];
    if (ch === "\n") {
      lines.push(input.slice(lineStart, i));
      i += 1;
      lineStart = i;
      continue;
    }
    if (ch === "\r") {
      if (i + 1 < input.length) {
        lines.push(input.slice(lineStart, i));
        i += input[i + 1] === "\n" ? 2 : 1;
        lineStart = i;
        continue;
      }
      if (flushAll) {
        lines.push(input.slice(lineStart, i));
        i += 1;
        lineStart = i;
        continue;
      }
      // Hold trailing CR until next chunk so CRLF across chunk boundary stays intact.
      break;
    }
    i += 1;
  }

  const rest = input.slice(lineStart);
  if (flushAll && rest.length > 0) {
    lines.push(rest);
    return { lines, rest: "" };
  }
  return { lines, rest };
}

export async function consumeSseStream(
  url: string,
  init: ConsumeSseInit,
  onFrame: (frame: SseFrame) => void,
): Promise<void> {
  const watchdogMs = init.watchdogMs ?? DEFAULT_SSE_WATCHDOG_MS;
  const controller = new AbortController();
  let timedOut = false;
  let watchdogTimer: ReturnType<typeof setTimeout> | null = null;
  let activeReader: ReadableStreamDefaultReader<Uint8Array> | null = null;

  const clearWatchdog = () => {
    if (watchdogTimer !== null) {
      clearTimeout(watchdogTimer);
      watchdogTimer = null;
    }
  };

  const resetWatchdog = () => {
    clearWatchdog();
    if (!Number.isFinite(watchdogMs) || watchdogMs <= 0) {
      return;
    }
    watchdogTimer = setTimeout(() => {
      timedOut = true;
      controller.abort(
        new SseStreamError("流式响应超时，连接已自动断开", "SSE_WATCHDOG_TIMEOUT"),
      );
      if (activeReader) {
        void activeReader.cancel().catch(() => undefined);
      }
    }, watchdogMs);
  };

  const handleCallerAbort = () => {
    controller.abort(init.signal?.reason);
    if (activeReader) {
      void activeReader.cancel().catch(() => undefined);
    }
  };

  if (init.signal) {
    if (init.signal.aborted) {
      throw createAbortError(init.signal);
    }
    init.signal.addEventListener("abort", handleCallerAbort, { once: true });
  }

  let receivedTerminalFrame = false;

  try {
    resetWatchdog();

    const headers: Record<string, string> = {
      Accept: "text/event-stream",
    };
    const hasBody = init.body !== undefined;
    if (hasBody) {
      headers["Content-Type"] = "application/json";
    }

    const res = await fetch(url, {
      method: init.method ?? (hasBody ? "POST" : "GET"),
      credentials: "same-origin",
      headers,
      body: hasBody ? JSON.stringify(init.body) : undefined,
      signal: controller.signal,
    });

    resetWatchdog();

    if (!res.ok) {
      const err = await readApiError(res);
      throw new SseStreamError(err.message, err.code, res.status);
    }

    if (!res.body) {
      if (init.signal?.aborted) {
        throw createAbortError(init.signal);
      }
      throw new SseStreamError("流式连接意外中断", "SSE_UNEXPECTED_CLOSE");
    }

    const reader = res.body.getReader();
    activeReader = reader;
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let dataLines: string[] = [];

    const dispatchDataLines = () => {
      if (dataLines.length === 0) {
        return;
      }
      const rawJson = dataLines.join("\n").trim();
      dataLines = [];
      if (rawJson.length === 0) {
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(rawJson);
      } catch {
        throw new SseStreamError("流式数据解析失败", "SSE_INVALID_JSON");
      }
      const frame = validateSseFrame(parsed);
      if (frame.type === "done" || frame.type === "error") {
        receivedTerminalFrame = true;
        clearWatchdog();
      }
      onFrame(frame);
    };

    const processLine = (line: string) => {
      if (line.length === 0) {
        dispatchDataLines();
        return;
      }
      // SSE comments (e.g. ": ping") are ignored; watchdog already reset on chunk receipt.
      if (line.startsWith(":")) {
        return;
      }
      const colonIdx = line.indexOf(":");
      const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
      let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
      if (field === "data") {
        dataLines.push(value);
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        if (value && value.byteLength > 0) {
          // Reset watchdog on ANY incoming bytes, including ": ping" heartbeat comments.
          resetWatchdog();
          buffer += decoder.decode(value, { stream: true });
          const extracted = extractLines(buffer, false);
          buffer = extracted.rest;
          for (const line of extracted.lines) {
            processLine(line);
            if (receivedTerminalFrame) {
              break;
            }
          }
          if (receivedTerminalFrame) {
            break;
          }
        }
      }

      if (!receivedTerminalFrame) {
        buffer += decoder.decode();
        const tail = extractLines(buffer, true);
        buffer = tail.rest;
        for (const line of tail.lines) {
          processLine(line);
          if (receivedTerminalFrame) {
            break;
          }
        }
        if (!receivedTerminalFrame) {
          dispatchDataLines();
        }
      }
    } finally {
      activeReader = null;
      if (receivedTerminalFrame) {
        void reader.cancel().catch(() => undefined);
      }
      reader.releaseLock();
    }

    if (timedOut && !receivedTerminalFrame) {
      throw new SseStreamError(
        "流式响应超时，连接已自动断开",
        "SSE_WATCHDOG_TIMEOUT",
      );
    }

    if (!receivedTerminalFrame && !init.signal?.aborted) {
      throw new SseStreamError("流式连接意外中断", "SSE_UNEXPECTED_CLOSE");
    }
  } catch (caught) {
    if (timedOut && !receivedTerminalFrame) {
      throw new SseStreamError(
        "流式响应超时，连接已自动断开",
        "SSE_WATCHDOG_TIMEOUT",
      );
    }
    if (init.signal?.aborted) {
      throw createAbortError(init.signal);
    }
    throw caught;
  } finally {
    clearWatchdog();
    if (init.signal) {
      init.signal.removeEventListener("abort", handleCallerAbort);
    }
  }
}
