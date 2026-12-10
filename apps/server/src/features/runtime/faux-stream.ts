import type { StreamFn } from "@earendil-works/pi-agent-core";
import {
  type Api,
  type AssistantMessage,
  type Model,
  type SimpleStreamOptions,
  type TextContent,
  type TranscriptContext,
  contentText,
  createAssistantMessageEventStream,
} from "@earendil-works/pi-ai";

export const CONTINUE_DIRECTIVE_MARKER = "[PARALLAX_CONTINUE_DIRECTIVE]";
export const IMPERSONATE_DIRECTIVE_MARKER = "[PARALLAX_IMPERSONATE_DIRECTIVE]";

export interface FauxStreamOptions {
  /** Micro-delay in ms between emitted chunks (default: 8ms). */
  readonly chunkDelayMs?: number;
}

function extractLastUserText(context: TranscriptContext): string {
  for (let i = context.messages.length - 1; i >= 0; i -= 1) {
    const msg = context.messages[i];
    if (msg?.role === "user") {
      return contentText(msg.content).trim();
    }
  }
  return "";
}

function sanitizeSnippet(raw: string): string {
  const cleaned = raw
    .replace(/<context_reference>[\s\S]*?<\/context_reference>/g, "")
    .replace(/<post_history_directives>[\s\S]*?<\/post_history_directives>/g, "")
    .replace(CONTINUE_DIRECTIVE_MARKER, "")
    .replace(IMPERSONATE_DIRECTIVE_MARKER, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length === 0) {
    return "这一刻";
  }
  return cleaned.length > 24 ? `${cleaned.slice(0, 24)}…` : cleaned;
}

function buildFauxChunks(lastUserText: string): readonly string[] {
  if (
    lastUserText.includes(IMPERSONATE_DIRECTIVE_MARKER) ||
    lastUserText.includes("第一人称视角起草下一条回复草稿")
  ) {
    return [
      "*我微微侧身，指尖轻叩桌面，",
      "目光穿过灯光落在对方身上。* ",
      '"Hold on — ',
      '刚才那句话，你不妨再说清楚些。"',
    ];
  }

  if (
    lastUserText.includes(CONTINUE_DIRECTIVE_MARKER) ||
    lastUserText.includes("自然续写")
  ) {
    return [
      "\n\n*夜风从半掩的窗隙掠过，",
      "暖黄的灯影在木纹桌面上轻轻晃动了一瞬。* ",
      '"既然你还没有转身离开，',
      '那接下来的细节，',
      '我们不妨把每一步都核对清楚。"',
    ];
  }

  const snippet = sanitizeSnippet(lastUserText);
  // Intentionally split `<think>` and `</think>` across chunk boundaries
  // so `--dev` mode continuously exercises `ThinkStreamSplitter`.
  return [
    "<th",
    "ink>",
    `捕捉到对方提到的关键线索（「${snippet}」），保持角色克制的叙事节奏，先以场景与动作落笔，再用贴合人设的对白回应。`,
    "</thi",
    "nk>",
    "*A soft draft shifts the lantern glow as she leans slightly forward.* ",
    "*她轻轻收拢袖口，目光在窗外雨幕与桌面微光之间停顿了一瞬。*\n\n",
    `"${snippet}——你比我想象中更沉得住气。" `,
    "*指尖在茶杯边缘短暂停留，热气在微凉的空气中散开。* ",
    '"Tell me what caught your eye first, ',
    '剩下的事，我们一步步拆开来看。"',
  ];
}

function waitWithAbort(ms: number, signal?: AbortSignal): Promise<boolean> {
  if (signal?.aborted) {
    return Promise.resolve(false);
  }
  if (ms <= 0) {
    return Promise.resolve(true);
  }
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function createZeroCost() {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    total: 0,
  };
}

/**
 * Deterministic `--dev` Faux `StreamFn` compatible with `@earendil-works/pi-agent-core`'s
 * `runAgentLoop`. Streams realistic CJK + English RP prose, exercises `<think>` tag
 * boundary splitting, handles Continue & Impersonate directives, and honors `AbortSignal`.
 */
export function createFauxStreamFn(fauxOptions: FauxStreamOptions = {}): StreamFn {
  const chunkDelayMs = fauxOptions.chunkDelayMs ?? 8;

  return (
    model: Model<Api>,
    context: TranscriptContext,
    options?: SimpleStreamOptions,
  ) => {
    const stream = createAssistantMessageEventStream();
    const signal = options?.signal;
    const lastUserText = extractLastUserText(context);
    const chunks = buildFauxChunks(lastUserText);

    const textBlock: TextContent = { type: "text", text: "" };
    const output: AssistantMessage = {
      role: "assistant",
      content: [textBlock],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: createZeroCost(),
      },
      stopReason: "pending",
      timestamp: Date.now(),
    };

    const emitAborted = () => {
      output.stopReason = "aborted";
      output.errorMessage = "Request was aborted";
      stream.push({ type: "error", reason: "aborted", error: output });
      stream.end();
    };

    void (async () => {
      if (signal?.aborted) {
        emitAborted();
        return;
      }

      stream.push({ type: "start", partial: output });
      stream.push({ type: "text_start", contentIndex: 0, partial: output });

      for (const chunk of chunks) {
        const shouldContinue = await waitWithAbort(chunkDelayMs, signal);
        if (!shouldContinue || signal?.aborted) {
          emitAborted();
          return;
        }
        textBlock.text += chunk;
        stream.push({
          type: "text_delta",
          contentIndex: 0,
          delta: chunk,
          partial: output,
        });
      }

      if (signal?.aborted) {
        emitAborted();
        return;
      }

      stream.push({
        type: "text_end",
        contentIndex: 0,
        content: textBlock.text,
        partial: output,
      });

      const inputTokens = Math.max(
        16,
        Math.ceil(
          context.messages.reduce(
            (sum, msg) =>
              sum +
              (typeof msg.content === "string"
                ? msg.content.length
                : contentText(msg.content).length),
            0,
          ) / 2,
        ),
      );
      const outputTokens = Math.max(12, Math.ceil(textBlock.text.length / 2));
      output.usage = {
        input: inputTokens,
        output: outputTokens,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: inputTokens + outputTokens,
        cost: createZeroCost(),
      };
      output.stopReason = "stop";

      stream.push({ type: "done", reason: "stop", message: output });
      stream.end();
    })();

    return stream;
  };
}
