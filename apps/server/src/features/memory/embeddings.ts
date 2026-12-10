import {
  type FetchImpl,
  type LookupFn,
  isClientPayloadError,
  outboundFetch,
} from "../../lib/outbound.ts";
import {
  FAUX_EMBED_MODEL,
  type ProviderSecretRecord,
} from "../providers/service.ts";

export const EMBEDDING_FAUX_DIM = 16;
export const EMBEDDING_BATCH_SIZE = 16;
export const DEFAULT_EMBEDDING_REQUEST_TIMEOUT_MS = 10_000;
export const DEFAULT_EMBEDDING_BATCH_RETRIES = 1;
export const DEFAULT_EMBEDDING_RETRY_DELAY_MS = 150;

export interface ResolvedSlotProvider {
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
}

export interface EmbeddingResult {
  readonly vector: Float32Array;
  readonly model: string;
  readonly dim: number;
}

export type EmbeddingTaskType = "RETRIEVAL_QUERY" | "RETRIEVAL_DOCUMENT";

export const DEFAULT_QUERY_EMBED_INSTRUCTION =
  "Given a search query about characters, lore, locations, items, or plot rules, retrieve the most relevant encyclopedia entries.";

const OPENAI_PREFIX_INSTRUCTION_MODEL_RE = /(?:^|\/)qwen3-(?:vl-)?embedding-/i;
const EXISTING_INSTRUCT_PREFIX_RE = /^\s*Instruct\s*:/i;

/**
 * Wraps OpenAI-compatible embedding inputs with `Instruct: ...\nQuery: ...` only
 * for `RETRIEVAL_QUERY` calls targeting known prefix-instruction text models
 * (or when an explicit override instruction is provided). Document embeddings
 * are always returned verbatim.
 */
export function formatOpenAiEmbeddingInput(
  text: string,
  modelId: string,
  taskType: EmbeddingTaskType,
  queryInstructionOverride?: string,
): string {
  if (taskType !== "RETRIEVAL_QUERY") {
    return text;
  }
  if (EXISTING_INSTRUCT_PREFIX_RE.test(text)) {
    return text;
  }
  const override = queryInstructionOverride?.trim();
  const instruction =
    override && override.length > 0
      ? override
      : OPENAI_PREFIX_INSTRUCTION_MODEL_RE.test(modelId.trim())
        ? DEFAULT_QUERY_EMBED_INSTRUCTION
        : "";
  if (instruction.length === 0) {
    return text;
  }
  return `Instruct: ${instruction}\nQuery: ${text}`;
}

export interface RequestEmbeddingDeps {
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
  readonly signal?: AbortSignal;
  readonly taskType?: EmbeddingTaskType;
  /** Optional explicit query instruction override for OpenAI-compatible `RETRIEVAL_QUERY` calls. */
  readonly queryInstruction?: string;
  /** Per-request deadline in ms (default `10_000`); decoupled from caller's outer budget. */
  readonly timeoutMs?: number;
  /** Invoked once when the local `timeoutMs` fires while `signal` is not aborted. */
  readonly onTimeout?: () => void;
}

export interface RequestEmbeddingsBatchDeps extends RequestEmbeddingDeps {
  readonly maxRetries?: number;
  readonly retryDelayMs?: number;
}

export interface BatchEmbeddingResponse {
  readonly results: Array<EmbeddingResult | null>;
  readonly attempts: number;
  readonly aborted: boolean;
}

function fnv1a32(input: string, seed = 0x811c9dc5): number {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  return hash >>> 0;
}

function accumulateFeature(
  vec: Float32Array,
  feature: string,
  weight: number,
): void {
  const dim = vec.length;
  const h1 = fnv1a32(feature, 0x811c9dc5);
  const idx1 = h1 % dim;
  const sign1 = ((h1 >>> 16) & 1) === 0 ? 1 : -1;
  vec[idx1] = (vec[idx1] ?? 0) + sign1 * weight;

  const h2 = fnv1a32(feature, 0x9e3779b1);
  const idx2 = h2 % dim;
  const sign2 = ((h2 >>> 16) & 1) === 0 ? 1 : -1;
  vec[idx2] = (vec[idx2] ?? 0) + sign2 * weight * 0.5;
}

/**
 * Deterministic count-sketch bag-of-character-ngrams + token hashed unit vector.
 * Yields stable, meaningful semantic similarity for both CJK and Latin text in Faux/offline mode.
 */
export function computeDeterministicFauxEmbedding(
  text: string,
  dim = EMBEDDING_FAUX_DIM,
): Float32Array {
  const safeDim = Math.max(3, Math.floor(dim));
  const vec = new Float32Array(safeDim);
  const normalized = text.normalize("NFKC").toLowerCase().trim();

  if (normalized.length > 0) {
    // Word / phrase tokens (Latin words, numbers, and contiguous CJK runs)
    const tokens = normalized.match(/[\p{L}\p{N}]+/gu) ?? [];
    for (const token of tokens) {
      if (token.length >= 2) {
        accumulateFeature(vec, `tok:${token}`, 1.6);
      }
      // Character unigrams, bigrams, and trigrams for CJK & morphological overlap
      const chars = Array.from(token);
      for (let i = 0; i < chars.length; i += 1) {
        const c0 = chars[i]!;
        if (/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(c0)) {
          accumulateFeature(vec, `u:${c0}`, 0.55);
        }
        if (i + 1 < chars.length) {
          accumulateFeature(vec, `b:${c0}${chars[i + 1]!}`, 1.0);
        }
        if (i + 2 < chars.length) {
          accumulateFeature(vec, `t:${c0}${chars[i + 1]!}${chars[i + 2]!}`, 1.5);
        }
      }
    }

    // Fallback sliding character trigrams over compact non-whitespace stream
    const compact = normalized.replace(/\s+/g, "");
    const compactChars = Array.from(compact);
    if (compactChars.length >= 3) {
      const cap = Math.min(compactChars.length - 2, 160);
      for (let i = 0; i < cap; i += 1) {
        const tri = `${compactChars[i]!}${compactChars[i + 1]!}${compactChars[i + 2]!}`;
        accumulateFeature(vec, `g3:${tri}`, 0.75);
      }
    } else if (compactChars.length > 0) {
      accumulateFeature(vec, `raw:${compact}`, 1.0);
    }
  }

  let normSq = 0;
  for (let i = 0; i < safeDim; i += 1) {
    const val = vec[i] ?? 0;
    normSq += val * val;
  }

  if (Number.isFinite(normSq) && normSq > 1e-12) {
    const invNorm = 1 / Math.sqrt(normSq);
    for (let i = 0; i < safeDim; i += 1) {
      vec[i] = (vec[i] ?? 0) * invNorm;
    }
  } else {
    vec[0] = 1;
  }

  return vec;
}

export function float32ToBuffer(vec: Float32Array): Buffer {
  const bytes = new Uint8Array(vec.byteLength);
  bytes.set(new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength));
  return Buffer.from(bytes.buffer);
}

export function bufferToFloat32(
  buf: Buffer | Uint8Array | null,
): Float32Array | null {
  if (buf === null || buf.byteLength === 0 || buf.byteLength % 4 !== 0) {
    return null;
  }
  const alignedCopy = new Uint8Array(buf.byteLength);
  alignedCopy.set(buf);
  const vec = new Float32Array(alignedCopy.buffer);
  for (let i = 0; i < vec.length; i += 1) {
    if (!Number.isFinite(vec[i] ?? Number.NaN)) {
      return null;
    }
  }
  return vec;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length === 0 || a.length !== b.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA <= 1e-12 || normB <= 1e-12) {
    return 0;
  }
  const similarity = dot / Math.sqrt(normA * normB);
  if (!Number.isFinite(similarity)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, similarity));
}

function parseFiniteVector(raw: unknown): Float32Array | null {
  if (!Array.isArray(raw) || raw.length === 0) {
    return null;
  }

  const vec = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i += 1) {
    const val = raw[i];
    if (typeof val !== "number" || !Number.isFinite(val)) {
      return null;
    }
    vec[i] = val;
  }
  return vec;
}

function parseOpenAiEmbeddingVector(payload: unknown): Float32Array | null {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const data = (payload as Record<string, unknown>)["data"];
  if (!Array.isArray(data) || data.length === 0) {
    return null;
  }
  const first = data[0];
  if (!first || typeof first !== "object") {
    return null;
  }
  return parseFiniteVector((first as Record<string, unknown>)["embedding"]);
}

function parseGoogleEmbeddingVector(payload: unknown): Float32Array | null {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const embedding = (payload as Record<string, unknown>)["embedding"];
  if (!embedding || typeof embedding !== "object") {
    return null;
  }
  return parseFiniteVector((embedding as Record<string, unknown>)["values"]);
}

function parseOpenAiBatchEmbeddingVectors(
  payload: unknown,
  expectedCount: number,
): Array<Float32Array | null> | null {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const data = (payload as Record<string, unknown>)["data"];
  if (!Array.isArray(data) || data.length !== expectedCount) {
    return null;
  }

  const out: Array<Float32Array | null> = Array.from(
    { length: expectedCount },
    () => null,
  );
  let hasAnyIndex = false;
  let allHaveValidIndex = true;
  const seenIndices = new Set<number>();

  for (const item of data) {
    if (!item || typeof item !== "object") {
      return null;
    }
    const idx = (item as Record<string, unknown>)["index"];
    if (idx !== undefined) {
      hasAnyIndex = true;
      if (
        typeof idx !== "number" ||
        !Number.isInteger(idx) ||
        idx < 0 ||
        idx >= expectedCount ||
        seenIndices.has(idx)
      ) {
        allHaveValidIndex = false;
      } else {
        seenIndices.add(idx);
      }
    } else {
      allHaveValidIndex = false;
    }
  }

  if (hasAnyIndex && !allHaveValidIndex) {
    return null;
  }

  for (let i = 0; i < data.length; i += 1) {
    const item = data[i] as Record<string, unknown>;
    const targetIdx = allHaveValidIndex ? (item["index"] as number) : i;
    const vec = parseFiniteVector(item["embedding"]);
    if (!vec) {
      return null;
    }
    out[targetIdx] = vec;
  }

  return out;
}

/**
 * Detects OpenAI-compatible gateways that internally shard multi-item embedding
 * requests into smaller batches and concatenate `data` without offsetting each
 * shard's `index` (e.g. `[0..7, 0..7]` for a 16-item request). Returns the first
 * shard's length so callers can fail-closed against cross-shard reordering by
 * re-requesting each shard independently.
 */
function findResettingOpenAiShardSize(
  payload: unknown,
  expectedCount: number,
): number | null {
  if (expectedCount <= 1 || !payload || typeof payload !== "object") {
    return null;
  }
  const data = (payload as Record<string, unknown>)["data"];
  if (!Array.isArray(data) || data.length !== expectedCount) {
    return null;
  }
  let expectedIdx = 0;
  let firstShardSize: number | null = null;
  for (let i = 0; i < data.length; i += 1) {
    const item = data[i];
    if (!item || typeof item !== "object") {
      return null;
    }
    const idx = (item as Record<string, unknown>)["index"];
    if (typeof idx !== "number" || !Number.isInteger(idx)) {
      return null;
    }
    if (idx === expectedIdx) {
      expectedIdx += 1;
      continue;
    }
    if (idx === 0 && expectedIdx > 0) {
      if (firstShardSize === null) {
        firstShardSize = expectedIdx;
      }
      expectedIdx = 1;
      continue;
    }
    return null;
  }
  return firstShardSize !== null && firstShardSize < expectedCount
    ? firstShardSize
    : null;
}

function parseGoogleBatchEmbeddingVectors(
  payload: unknown,
  expectedCount: number,
): Array<Float32Array | null> | null {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const embeddings = (payload as Record<string, unknown>)["embeddings"];
  if (!Array.isArray(embeddings) || embeddings.length !== expectedCount) {
    return null;
  }

  const out: Array<Float32Array | null> = [];
  for (const entry of embeddings) {
    if (!entry || typeof entry !== "object") {
      return null;
    }
    const vec = parseFiniteVector((entry as Record<string, unknown>)["values"]);
    if (!vec) {
      return null;
    }
    out.push(vec);
  }
  return out;
}

function isRetryableEmbeddingStatus(status: number): boolean {
  if (
    isClientPayloadError(status) ||
    status === 401 ||
    status === 403 ||
    status === 404
  ) {
    return false;
  }
  return status === 408 || status === 429 || status >= 500;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<boolean> {
  if (signal?.aborted) {
    return Promise.resolve(false);
  }
  const delay = Math.max(0, Math.floor(ms));
  if (delay === 0) {
    return Promise.resolve(true);
  }
  return new Promise<boolean>((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve(true);
    }, delay);
    if (typeof timer.unref === "function") {
      timer.unref();
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function fetchJsonWithAbortTimeout(
  url: string,
  init: {
    readonly headers: Record<string, string>;
    readonly body: string;
    readonly timeoutMs: number;
    readonly signal?: AbortSignal;
    readonly fetchImpl?: FetchImpl;
    readonly lookupFn?: LookupFn;
    readonly useOutboundProxy: boolean;
    readonly onTimeout?: () => void;
  },
): Promise<unknown> {
  if (init.signal?.aborted) {
    return null;
  }
  const controller = new AbortController();
  let settled = false;
  let timeoutNotified = false;
  let resolveAbort!: (value: null) => void;
  const abortPromise = new Promise<null>((resolve) => {
    resolveAbort = resolve;
  });
  const notifyTimeoutOnce = () => {
    if (!timeoutNotified && !init.signal?.aborted) {
      timeoutNotified = true;
      init.onTimeout?.();
    }
  };
  const triggerAbort = (reason: unknown, isTimeout: boolean) => {
    const shouldNotify = isTimeout && !settled;
    if (!settled) {
      settled = true;
      resolveAbort(null);
    }
    if (!controller.signal.aborted) {
      controller.abort(reason);
    }
    if (shouldNotify) {
      try {
        notifyTimeoutOnce();
      } catch {
        // Never allow diagnostic timeout callbacks to break fail-open abort handling.
      }
    }
  };
  const onExternalAbort = () => {
    triggerAbort(
      init.signal?.reason ?? new Error("Embedding request aborted."),
      false,
    );
  };
  const timer = setTimeout(() => {
    triggerAbort(
      new Error(
        `Embedding request timed out after ${String(init.timeoutMs)}ms.`,
      ),
      true,
    );
  }, init.timeoutMs);
  if (typeof timer.unref === "function") {
    timer.unref();
  }
  init.signal?.addEventListener("abort", onExternalAbort, { once: true });

  const workPromise = (async (): Promise<unknown> => {
    let res: Response | null = null;
    try {
      res = await outboundFetch(url, {
        method: "POST",
        headers: init.headers,
        body: init.body,
        signal: controller.signal,
        timeoutMs: init.timeoutMs,
        fetchImpl: init.fetchImpl,
        lookupFn: init.lookupFn,
        useOutboundProxy: init.useOutboundProxy,
      });
      if (settled || controller.signal.aborted || !res.ok) {
        settled = true;
        await res.body?.cancel().catch(() => undefined);
        return null;
      }
      const json: unknown = await res.json();
      if (settled || controller.signal.aborted) {
        return null;
      }
      settled = true;
      return json;
    } catch (err) {
      const wasUnsettled = !settled;
      settled = true;
      if (wasUnsettled && err instanceof Error && err.name === "TimeoutError") {
        try {
          notifyTimeoutOnce();
        } catch {
          // Ignore callback errors on fail-open embedding timeout.
        }
      }
      if (res) {
        await res.body?.cancel().catch(() => undefined);
      }
      return null;
    }
  })();

  try {
    return await Promise.race([workPromise, abortPromise]);
  } finally {
    clearTimeout(timer);
    init.signal?.removeEventListener("abort", onExternalAbort);
  }
}

/**
 * Generates an embedding vector for text using the bound embedding slot provider.
 * Returns null gracefully when unbound, aborted, timed out, or on upstream failure so chat turns never crash.
 */
export async function requestEmbedding(
  text: string,
  resolved: ResolvedSlotProvider | null,
  deps?: RequestEmbeddingDeps,
): Promise<EmbeddingResult | null> {
  if (resolved === null || deps?.signal?.aborted) {
    return null;
  }

  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return null;
  }

  if (resolved.provider.kind === "faux") {
    const vector = computeDeterministicFauxEmbedding(trimmed, EMBEDDING_FAUX_DIM);
    return {
      vector,
      model: resolved.modelId.trim() || FAUX_EMBED_MODEL,
      dim: EMBEDDING_FAUX_DIM,
    };
  }

  const cleanBase = resolved.provider.baseUrl.trim().replace(/\/+$/, "");
  const rawModel =
    resolved.modelId.trim() || resolved.provider.defaultModel.trim();
  if (!cleanBase || !rawModel) {
    return null;
  }

  const timeoutMs =
    deps?.timeoutMs !== undefined &&
    Number.isFinite(deps.timeoutMs) &&
    deps.timeoutMs > 0
      ? Math.max(1, Math.floor(deps.timeoutMs))
      : DEFAULT_EMBEDDING_REQUEST_TIMEOUT_MS;
  const apiKey = resolved.provider.apiKey.trim();

  if (resolved.provider.kind === "google") {
    const normalizedModel = rawModel.replace(/^models\//, "");
    if (!normalizedModel) {
      return null;
    }
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (apiKey.length > 0) {
      headers["x-goog-api-key"] = apiKey;
    }
    const taskType: EmbeddingTaskType = deps?.taskType ?? "RETRIEVAL_DOCUMENT";

    const json = await fetchJsonWithAbortTimeout(
      `${cleanBase}/models/${encodeURIComponent(normalizedModel)}:embedContent`,
      {
        headers,
        body: JSON.stringify({
          model: `models/${normalizedModel}`,
          content: { parts: [{ text: trimmed }] },
          taskType,
        }),
        timeoutMs,
        signal: deps?.signal,
        fetchImpl: deps?.fetchImpl,
        lookupFn: deps?.lookupFn,
        useOutboundProxy: resolved.provider.useOutboundProxy,
        onTimeout: deps?.onTimeout,
      },
    );
    const vector = parseGoogleEmbeddingVector(json);
    if (!vector) {
      return null;
    }

    return {
      vector,
      model: normalizedModel,
      dim: vector.length,
    };
  }

  if (resolved.provider.kind !== "openai-compatible") {
    return null;
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  if (apiKey.length > 0) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }

  const openAiTaskType: EmbeddingTaskType = deps?.taskType ?? "RETRIEVAL_DOCUMENT";
  const openAiInput = formatOpenAiEmbeddingInput(
    trimmed,
    rawModel,
    openAiTaskType,
    deps?.queryInstruction,
  );
  const json = await fetchJsonWithAbortTimeout(`${cleanBase}/embeddings`, {
    headers,
    body: JSON.stringify({
      model: rawModel,
      input: openAiInput,
    }),
    timeoutMs,
    signal: deps?.signal,
    fetchImpl: deps?.fetchImpl,
    lookupFn: deps?.lookupFn,
    useOutboundProxy: resolved.provider.useOutboundProxy,
    onTimeout: deps?.onTimeout,
  });
  const vector = parseOpenAiEmbeddingVector(json);
  if (!vector) {
    return null;
  }

  return {
    vector,
    model: rawModel,
    dim: vector.length,
  };
}

const BATCH_LIMIT_ERROR_RE =
  /batch|too\s+many|(?:at\s+most|more\s+than|less\s+than\s+or\s+equal\s+to)\s+\d+|max(?:imum)?\s*(?:size|items?|inputs?|length|batch|count|tokens)|(?:input|inputs|batch|request|payload|tokens?)\s*(?:size|length|count)?\s*(?:exceed|limit|too\s+large|must\s+be\s*<=?|cannot\s+exceed)|exceeds?\s+(?:the\s+)?(?:max|limit|allowed)|payload\s+too\s+large|批量|批次|数量超限|超过最大|最多支持/i;

async function readBoundedErrorSnippet(res: Response, maxBytes = 2048): Promise<string> {
  if (!res.body) {
    return (await res.text().catch(() => "")).slice(0, maxBytes);
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (total < maxBytes) {
      const { done, value } = await reader.read();
      if (done || !value) {
        break;
      }
      const remaining = maxBytes - total;
      chunks.push(value.byteLength > remaining ? value.subarray(0, remaining) : value);
      total += Math.min(value.byteLength, remaining);
    }
  } catch {
    return "";
  } finally {
    await reader.cancel().catch(() => undefined);
  }
  return Buffer.concat(chunks, total).toString("utf8");
}

function sanitizeErrorDetail(raw: string, apiKey: string): string {
  let out = raw.replace(/\s+/g, " ").trim();
  if (apiKey.length >= 6) {
    out = out.split(apiKey).join("[REDACTED]");
  }
  out = out.replace(/\b(Bearer\s+)[A-Za-z0-9._\-~+/]+=*/gi, "$1[REDACTED]");
  out = out.replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]");
  return out.slice(0, 240);
}

async function splitAndRequestEmbeddingsBatch(
  totalLength: number,
  nonEmptyEntries: ReadonlyArray<{ readonly index: number; readonly text: string }>,
  splitAt: number,
  priorAttempts: number,
  resolved: ResolvedSlotProvider,
  deps?: RequestEmbeddingsBatchDeps,
): Promise<BatchEmbeddingResponse> {
  const safeSplit = Math.max(1, Math.min(nonEmptyEntries.length - 1, splitAt));
  const leftEntries = nonEmptyEntries.slice(0, safeSplit);
  const rightEntries = nonEmptyEntries.slice(safeSplit);
  const leftRes = await requestEmbeddingsBatch(
    leftEntries.map((entry) => entry.text),
    resolved,
    { ...deps, maxRetries: 0 },
  );
  if (leftRes.aborted || leftRes.results.every((item) => item === null)) {
    return {
      results: Array.from({ length: totalLength }, () => null),
      attempts: priorAttempts + leftRes.attempts,
      aborted: leftRes.aborted,
    };
  }
  const rightRes = await requestEmbeddingsBatch(
    rightEntries.map((entry) => entry.text),
    resolved,
    { ...deps, maxRetries: 0 },
  );
  const merged: Array<EmbeddingResult | null> = Array.from(
    { length: totalLength },
    () => null,
  );
  for (let i = 0; i < leftEntries.length; i += 1) {
    merged[leftEntries[i]!.index] = leftRes.results[i] ?? null;
  }
  for (let i = 0; i < rightEntries.length; i += 1) {
    merged[rightEntries[i]!.index] = rightRes.results[i] ?? null;
  }
  return {
    results: merged,
    attempts: priorAttempts + leftRes.attempts + rightRes.attempts,
    aborted: rightRes.aborted,
  };
}

/**
 * Generates embeddings for a batch of texts in a single upstream call:
 * - `openai-compatible`: `POST /embeddings` with `{ model, input: string[] }`
 * - `google`: `POST /models/<model>:batchEmbedContents` with `x-goog-api-key`
 * - `faux`: deterministic local unit vectors
 *
 * Retries transient failures (`408`/`429`/`5xx`/network errors) up to `maxRetries`
 * times per batch with `AbortSignal`-aware backoff. Never retries generic client-payload
 * or authentication errors (`400`/`401`/`403`/`404`/`405`/`422`/`451`), except recursively
 * halving multi-item batches rejected for batch/payload size limits (`413`, or `400`/`422`
 * whose error body matches a size/count limit message).
 */
export async function requestEmbeddingsBatch(
  texts: readonly string[],
  resolved: ResolvedSlotProvider | null,
  deps?: RequestEmbeddingsBatchDeps,
): Promise<BatchEmbeddingResponse> {
  if (texts.length === 0) {
    return { results: [], attempts: 0, aborted: false };
  }
  const signal = deps?.signal;
  if (signal?.aborted) {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: true,
    };
  }
  if (resolved === null) {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: false,
    };
  }

  const nonEmptyEntries: Array<{ readonly index: number; readonly text: string }> =
    [];
  for (let i = 0; i < texts.length; i += 1) {
    const trimmed = (texts[i] ?? "").trim();
    if (trimmed.length > 0) {
      nonEmptyEntries.push({ index: i, text: trimmed });
    }
  }
  if (nonEmptyEntries.length === 0) {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: false,
    };
  }

  if (resolved.provider.kind === "faux") {
    const model = resolved.modelId.trim() || FAUX_EMBED_MODEL;
    const results: Array<EmbeddingResult | null> = texts.map(() => null);
    for (const entry of nonEmptyEntries) {
      const vector = computeDeterministicFauxEmbedding(
        entry.text,
        EMBEDDING_FAUX_DIM,
      );
      results[entry.index] = {
        vector,
        model,
        dim: EMBEDDING_FAUX_DIM,
      };
    }
    return { results, attempts: 1, aborted: false };
  }

  const cleanBase = resolved.provider.baseUrl.trim().replace(/\/+$/, "");
  const rawModel =
    resolved.modelId.trim() || resolved.provider.defaultModel.trim();
  if (!cleanBase || !rawModel) {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: false,
    };
  }

  const kind = resolved.provider.kind;
  if (kind !== "google" && kind !== "openai-compatible") {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: false,
    };
  }

  const normalizedModel =
    kind === "google" ? rawModel.replace(/^models\//, "") : rawModel;
  if (!normalizedModel) {
    return {
      results: texts.map(() => null),
      attempts: 0,
      aborted: false,
    };
  }

  const apiKey = resolved.provider.apiKey.trim();
  const taskType: EmbeddingTaskType = deps?.taskType ?? "RETRIEVAL_DOCUMENT";
  const maxRetries = Math.max(
    0,
    Math.floor(deps?.maxRetries ?? DEFAULT_EMBEDDING_BATCH_RETRIES),
  );
  const retryDelayMs = Math.max(
    0,
    Math.floor(deps?.retryDelayMs ?? DEFAULT_EMBEDDING_RETRY_DELAY_MS),
  );

  const url =
    kind === "google"
      ? `${cleanBase}/models/${encodeURIComponent(normalizedModel)}:batchEmbedContents`
      : `${cleanBase}/embeddings`;

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  if (apiKey.length > 0) {
    if (kind === "google") {
      headers["x-goog-api-key"] = apiKey;
    } else {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }
  }

  const body =
    kind === "google"
      ? JSON.stringify({
          requests: nonEmptyEntries.map((entry) => ({
            model: `models/${normalizedModel}`,
            content: { parts: [{ text: entry.text }] },
            taskType,
          })),
        })
      : JSON.stringify({
          model: normalizedModel,
          input: nonEmptyEntries.map((entry) =>
            formatOpenAiEmbeddingInput(
              entry.text,
              normalizedModel,
              taskType,
              deps?.queryInstruction,
            ),
          ),
        });

  let attempts = 0;
  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    if (signal?.aborted) {
      return {
        results: texts.map(() => null),
        attempts,
        aborted: true,
      };
    }

    attempts += 1;
    let shouldRetry = false;

    try {
      const res = await outboundFetch(url, {
        method: "POST",
        headers,
        body,
        signal,
        timeoutMs: 20_000,
        fetchImpl: deps?.fetchImpl,
        lookupFn: deps?.lookupFn,
        useOutboundProxy: resolved.provider.useOutboundProxy,
      });

      if (signal?.aborted) {
        await res.body?.cancel().catch(() => undefined);
        return {
          results: texts.map(() => null),
          attempts,
          aborted: true,
        };
      }

      if (!res.ok) {
        let shouldSplitBatch = false;
        let snippet = "";
        if (nonEmptyEntries.length > 1 && res.status === 413) {
          await res.body?.cancel().catch(() => undefined);
          shouldSplitBatch = true;
        } else if (
          !deps?.fetchImpl ||
          (nonEmptyEntries.length > 1 && (res.status === 400 || res.status === 422))
        ) {
          snippet = await readBoundedErrorSnippet(res);
          shouldSplitBatch =
            nonEmptyEntries.length > 1 &&
            (res.status === 400 || res.status === 422) &&
            BATCH_LIMIT_ERROR_RE.test(snippet);
        } else {
          await res.body?.cancel().catch(() => undefined);
        }
        if (!deps?.fetchImpl) {
          console.warn(
            "[parallax-server] warning:",
            JSON.stringify({
              component: "embeddings",
              operation: "batch",
              providerKind: kind,
              modelId: normalizedModel,
              batchSize: nonEmptyEntries.length,
              attempt: attempts,
              status: res.status,
              shouldSplitBatch,
              detail: sanitizeErrorDetail(snippet, apiKey),
            }),
          );
        }
        if (shouldSplitBatch) {
          return await splitAndRequestEmbeddingsBatch(
            texts.length,
            nonEmptyEntries,
            Math.ceil(nonEmptyEntries.length / 2),
            attempts,
            resolved,
            deps,
          );
        }
        shouldRetry = isRetryableEmbeddingStatus(res.status);
      } else {
        const json: unknown = await res.json();
        const vectors =
          kind === "google"
            ? parseGoogleBatchEmbeddingVectors(json, nonEmptyEntries.length)
            : parseOpenAiBatchEmbeddingVectors(json, nonEmptyEntries.length);

        if (vectors) {
          const results: Array<EmbeddingResult | null> = texts.map(() => null);
          for (let i = 0; i < nonEmptyEntries.length; i += 1) {
            const entry = nonEmptyEntries[i]!;
            const vec = vectors[i];
            if (vec) {
              results[entry.index] = {
                vector: vec,
                model: normalizedModel,
                dim: vec.length,
              };
            }
          }
          return { results, attempts, aborted: false };
        }
        const resetShardSize =
          kind === "openai-compatible"
            ? findResettingOpenAiShardSize(json, nonEmptyEntries.length)
            : null;
        if (resetShardSize !== null) {
          return await splitAndRequestEmbeddingsBatch(
            texts.length,
            nonEmptyEntries,
            resetShardSize,
            attempts,
            resolved,
            deps,
          );
        }
        // Fail-closed on structurally malformed / mismatched-length batch body
        if (!deps?.fetchImpl) {
          const rec =
            json && typeof json === "object"
              ? (json as Record<string, unknown>)
              : null;
          const dataVal = rec?.["data"];
          const rawMsg =
            typeof rec?.["message"] === "string"
              ? rec["message"]
              : typeof rec?.["error"] === "string"
                ? rec["error"]
                : "";
          console.warn(
            "[parallax-server] warning:",
            JSON.stringify({
              component: "embeddings",
              operation: "batch",
              providerKind: kind,
              modelId: normalizedModel,
              batchSize: nonEmptyEntries.length,
              attempt: attempts,
              reason: "malformed_batch_body",
              topKeys: rec ? Object.keys(rec).slice(0, 8) : [],
              dataLen: Array.isArray(dataVal) ? dataVal.length : null,
              indicesSample: Array.isArray(dataVal)
                ? dataVal.slice(0, 32).map((item) =>
                    item && typeof item === "object"
                      ? (item as Record<string, unknown>)["index"]
                      : null,
                  )
                : null,
              code:
                typeof rec?.["code"] === "number" || typeof rec?.["code"] === "string"
                  ? rec["code"]
                  : null,
              detail: sanitizeErrorDetail(rawMsg, apiKey),
            }),
          );
        }
        shouldRetry = false;
      }
    } catch (err) {
      if (signal?.aborted) {
        return {
          results: texts.map(() => null),
          attempts,
          aborted: true,
        };
      }
      if (!deps?.fetchImpl) {
        console.warn(
          "[parallax-server] warning:",
          JSON.stringify({
            component: "embeddings",
            operation: "batch",
            providerKind: kind,
            modelId: normalizedModel,
            batchSize: nonEmptyEntries.length,
            attempt: attempts,
            reason: err instanceof Error ? err.name : "network_error",
          }),
        );
      }
      shouldRetry = true;
    }

    if (!shouldRetry || attempt >= maxRetries) {
      break;
    }

    const slept = await sleepWithAbort(retryDelayMs * (attempt + 1), signal);
    if (!slept) {
      return {
        results: texts.map(() => null),
        attempts,
        aborted: true,
      };
    }
  }

  return {
    results: texts.map(() => null),
    attempts,
    aborted: Boolean(signal?.aborted),
  };
}
