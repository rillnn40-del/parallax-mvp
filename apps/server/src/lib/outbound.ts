import { lookup } from "node:dns/promises";
import { isIP } from "node:net";
import {
  ProxyAgent,
  type BodyInit as UndiciBodyInit,
  type RequestInit as UndiciRequestInit,
  type Response as UndiciResponse,
  fetch as undiciFetch,
} from "undici";
import { AppError } from "./errors.ts";

export interface DnsLookupEntry {
  readonly address: string;
  readonly family: number;
}

export type LookupFn = (hostname: string) => Promise<readonly DnsLookupEntry[]>;
export type FetchImpl = (
  input: string | URL,
  init?: RequestInit,
) => Promise<Response>;

export interface OutboundGuardOptions {
  readonly lookupFn?: LookupFn;
  readonly allowFauxScheme?: boolean;
  readonly signal?: AbortSignal;
}

export interface OutboundFetchOptions extends OutboundGuardOptions {
  readonly method?: string;
  readonly headers?: Record<string, string>;
  readonly body?: string;
  readonly signal?: AbortSignal;
  readonly timeoutMs?: number;
  readonly fetchImpl?: FetchImpl;
  readonly useOutboundProxy?: boolean;
}

const BLOCKED_METADATA_HOSTS = new Set([
  "169.254.169.254",
  "169.254.170.2",
  "metadata.google.internal",
  "metadata.goog",
  "metadata",
  "fd00:ec2::254",
]);

const CLIENT_PAYLOAD_ERROR_STATUSES = new Set([400, 405, 413, 422, 451]);
const NULL_BODY_STATUSES = new Set([101, 204, 205, 304]);
const MAX_PROXY_AGENTS = 8;
const PROXY_AGENTS = new Map<string, ProxyAgent>();
const WARNED_INVALID_PROXY_VALUES = new Set<string>();

function warnInvalidOutboundProxyOnce(rawValue: string, reason: string): void {
  if (WARNED_INVALID_PROXY_VALUES.has(rawValue)) {
    return;
  }
  WARNED_INVALID_PROXY_VALUES.add(rawValue);
  process.stderr.write(
    `[parallax-server] warning: ignoring invalid PARALLAX_OUTBOUND_PROXY (${reason})\n`,
  );
}

export function isClientPayloadError(status: number): boolean {
  return CLIENT_PAYLOAD_ERROR_STATUSES.has(status);
}

export function getConfiguredOutboundProxyUrl(): string | null {
  const raw = process.env["PARALLAX_OUTBOUND_PROXY"]?.trim();
  if (!raw) {
    return null;
  }
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      warnInvalidOutboundProxyOnce(
        raw,
        "only http: and https: protocols are supported",
      );
      return null;
    }
    const host = normalizeIpLiteral(parsed.hostname);
    if (!host || BLOCKED_METADATA_HOSTS.has(host) || isBlockedMetadataIp(host)) {
      warnInvalidOutboundProxyOnce(raw, "blocked cloud metadata host");
      return null;
    }
    return parsed.toString();
  } catch {
    warnInvalidOutboundProxyOnce(raw, "malformed URL");
    return null;
  }
}

export function isOutboundProxyConfigured(): boolean {
  return getConfiguredOutboundProxyUrl() !== null;
}

function getOrCreateProxyAgent(proxyUrl: string): ProxyAgent {
  const existing = PROXY_AGENTS.get(proxyUrl);
  if (existing) {
    return existing;
  }
  if (PROXY_AGENTS.size >= MAX_PROXY_AGENTS) {
    const oldestKey = PROXY_AGENTS.keys().next().value;
    if (oldestKey !== undefined) {
      const oldest = PROXY_AGENTS.get(oldestKey);
      PROXY_AGENTS.delete(oldestKey);
      if (oldest) {
        void oldest.close().catch(() => undefined);
      }
    }
  }
  const agent = new ProxyAgent(proxyUrl);
  PROXY_AGENTS.set(proxyUrl, agent);
  return agent;
}

export async function closeOutboundProxyAgents(): Promise<void> {
  const agents = Array.from(PROXY_AGENTS.values());
  PROXY_AGENTS.clear();
  if (agents.length === 0) {
    return;
  }
  await Promise.allSettled(agents.map((agent) => agent.close()));
}

function decodeIpv4MappedHex(tail: string): string | null {
  const match = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(tail);
  if (!match || !match[1] || !match[2]) {
    return null;
  }
  const hi = Number.parseInt(match[1], 16);
  const lo = Number.parseInt(match[2], 16);
  return `${String((hi >> 8) & 0xff)}.${String(hi & 0xff)}.${String((lo >> 8) & 0xff)}.${String(lo & 0xff)}`;
}

function normalizeIpLiteral(host: string): string {
  const stripped = host
    .replace(/^\[/, "")
    .replace(/\]$/, "")
    .split("%")[0]!
    .toLowerCase();
  const mappedPrefix = stripped.startsWith("::ffff:")
    ? stripped.slice("::ffff:".length)
    : stripped.startsWith("0:0:0:0:0:ffff:")
      ? stripped.slice("0:0:0:0:0:ffff:".length)
      : null;
  if (mappedPrefix !== null) {
    return decodeIpv4MappedHex(mappedPrefix) ?? mappedPrefix;
  }
  return stripped;
}

function isIpv6LinkLocal(ip: string): boolean {
  const firstGroup = ip.split(":")[0];
  if (!firstGroup || !/^[0-9a-f]{1,4}$/.test(firstGroup)) {
    return false;
  }
  const value = Number.parseInt(firstGroup, 16);
  // fe80::/10 spans 0xfe80 through 0xfebf
  return value >= 0xfe80 && value <= 0xfebf;
}

function isBlockedMetadataIp(rawIp: string): boolean {
  const ip = normalizeIpLiteral(rawIp);
  if (BLOCKED_METADATA_HOSTS.has(ip)) {
    return true;
  }
  // Block entire IPv4 link-local / cloud metadata block 169.254.0.0/16
  if (ip.startsWith("169.254.")) {
    return true;
  }
  // Block IPv6 link-local fe80::/10 (used by local metadata & host interfaces)
  if (ip.includes(":") && isIpv6LinkLocal(ip)) {
    return true;
  }
  // Block AWS IPv6 metadata prefix fd00:ec2::/32 (compressed and zero-padded forms)
  if (
    ip === "fd00:ec2::254" ||
    ip.startsWith("fd00:ec2:") ||
    ip.startsWith("fd00:0ec2:")
  ) {
    return true;
  }
  return false;
}

async function defaultLookup(hostname: string): Promise<readonly DnsLookupEntry[]> {
  const results = await lookup(hostname, { all: true, verbatim: true });
  return results.map((entry) => ({
    address: entry.address,
    family: entry.family,
  }));
}

async function raceWithAbort<T>(
  promise: Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  if (!signal) {
    return promise;
  }
  const createAbortError = () =>
    signal.reason instanceof Error
      ? signal.reason
      : new Error("Outbound DNS lookup aborted.");
  if (signal.aborted) {
    promise.catch(() => undefined);
    throw createAbortError();
  }

  let onAbort: (() => void) | undefined;
  const abortPromise = new Promise<never>((_resolve, reject) => {
    onAbort = () => {
      reject(createAbortError());
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });

  // Prevent unhandled rejection if the underlying DNS call settles after abort
  promise.catch(() => undefined);
  try {
    return await Promise.race([promise, abortPromise]);
  } finally {
    if (onAbort) {
      signal.removeEventListener("abort", onAbort);
    }
  }
}

/**
 * Validates an outbound LLM/provider endpoint URL against SSRF rules:
 * - Only allows http: and https: (or faux: when explicitly enabled).
 * - Unconditionally blocks cloud metadata endpoints (169.254.169.254, fd00:ec2::254, metadata.google.internal)
 *   both lexically and via pre-request DNS resolution. This does not perform connection-level IP pinning
 *   (or override proxy-side resolution), so DNS rebinding isolation relies on the localhost-only trust
 *   boundary and any explicitly configured upstream proxy.
 * - Explicitly allows user-configured localhost / LAN private endpoints (Ollama, LM Studio, vLLM).
 */
export async function assertSafeOutboundUrl(
  rawUrl: string,
  options: OutboundGuardOptions = {},
): Promise<URL> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new AppError(
      400,
      "OUTBOUND_URL_INVALID",
      "The provider endpoint URL is malformed.",
    );
  }

  if (options.allowFauxScheme && parsed.protocol === "faux:") {
    return parsed;
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new AppError(
      400,
      "OUTBOUND_URL_BLOCKED",
      `Unsupported protocol "${parsed.protocol}"; only http: and https: are allowed.`,
    );
  }

  if (parsed.username || parsed.password) {
    throw new AppError(
      400,
      "OUTBOUND_URL_BLOCKED",
      "Embedded credentials in provider URLs are not permitted.",
    );
  }

  const host = normalizeIpLiteral(parsed.hostname);
  if (!host || BLOCKED_METADATA_HOSTS.has(host) || isBlockedMetadataIp(host)) {
    throw new AppError(
      400,
      "OUTBOUND_URL_BLOCKED",
      "Requests to cloud instance metadata endpoints are blocked.",
    );
  }

  if (isIP(host) === 0 && options.lookupFn) {
    const resolved = await raceWithAbort(options.lookupFn(host), options.signal);
    for (const entry of resolved) {
      if (isBlockedMetadataIp(entry.address)) {
        throw new AppError(
          400,
          "OUTBOUND_URL_BLOCKED",
          "Target hostname resolved to a blocked cloud metadata IP address.",
        );
      }
    }
  } else if (isIP(host) === 0 && host !== "localhost") {
    try {
      const resolved = await raceWithAbort(defaultLookup(host), options.signal);
      for (const entry of resolved) {
        if (isBlockedMetadataIp(entry.address)) {
          throw new AppError(
            400,
            "OUTBOUND_URL_BLOCKED",
            "Target hostname resolved to a blocked cloud metadata IP address.",
          );
        }
      }
    } catch (err) {
      if (err instanceof AppError || options.signal?.aborted) {
        throw err;
      }
      // DNS lookup failure during static validation is allowed to propagate at connect time
    }
  }

  return parsed;
}

async function* webStreamToAsyncIterable(
  stream: ReadableStream<Uint8Array>,
): AsyncIterable<Uint8Array> {
  const reader = stream.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value) {
        yield value;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

async function normalizeBodyForUndici(
  rawBody: RequestInit["body"],
): Promise<{
  readonly body: UndiciBodyInit | undefined;
  readonly isStream: boolean;
}> {
  if (rawBody === null || rawBody === undefined) {
    return { body: undefined, isStream: false };
  }
  if (typeof rawBody === "string" || rawBody instanceof ArrayBuffer) {
    return { body: rawBody, isStream: false };
  }
  if (ArrayBuffer.isView(rawBody)) {
    return {
      body: new Uint8Array(
        rawBody.buffer,
        rawBody.byteOffset,
        rawBody.byteLength,
      ),
      isStream: false,
    };
  }
  if (rawBody instanceof URLSearchParams) {
    return { body: rawBody.toString(), isStream: false };
  }
  if (rawBody instanceof ReadableStream) {
    return {
      body: webStreamToAsyncIterable(rawBody as ReadableStream<Uint8Array>),
      isStream: true,
    };
  }
  if (rawBody instanceof Blob) {
    return { body: new Uint8Array(await rawBody.arrayBuffer()), isStream: false };
  }
  // Fallback for FormData or other BodyInit supported by global Response serialization
  const serialized = new Uint8Array(await new Response(rawBody).arrayBuffer());
  return { body: serialized, isStream: false };
}

function bridgeUndiciResponse(rawRes: UndiciResponse): Response {
  const headers = new Headers();
  rawRes.headers.forEach((value, key) => {
    headers.append(key, value);
  });

  if (NULL_BODY_STATUSES.has(rawRes.status) || rawRes.body === null) {
    return new Response(null, {
      status: rawRes.status,
      statusText: rawRes.statusText,
      headers,
    });
  }

  const reader = rawRes.body.getReader();
  const bridgedStream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      const { done, value } = await reader.read();
      if (done) {
        controller.close();
        return;
      }
      if (value instanceof Uint8Array) {
        controller.enqueue(value);
      } else if (ArrayBuffer.isView(value)) {
        controller.enqueue(
          new Uint8Array(value.buffer, value.byteOffset, value.byteLength),
        );
      } else if (value !== undefined) {
        controller.enqueue(new Uint8Array(value));
      }
    },
    async cancel(reason) {
      await reader.cancel(reason);
    },
  });

  return new Response(bridgedStream, {
    status: rawRes.status,
    statusText: rawRes.statusText,
    headers,
  });
}

export interface DispatchOutboundRequestOptions {
  readonly input: string | URL | Request;
  readonly init?: RequestInit;
  readonly fetchImpl?: FetchImpl;
  readonly useOutboundProxy?: boolean;
}

/**
 * Shared outbound HTTP dispatcher used by `outboundFetch` and `TurnRunner`'s `createSafePiFetch`.
 * - Honors injected `fetchImpl` stubs first.
 * - Routes through `undici.ProxyAgent` + `undici.fetch` when `useOutboundProxy === true` and
 *   `PARALLAX_OUTBOUND_PROXY` is a valid http/https proxy URL.
 * - Enforces `redirect: "manual"` and cancels/rejects any 3xx redirect with 502.
 */
export async function dispatchOutboundHttpRequest(
  options: DispatchOutboundRequestOptions,
): Promise<Response> {
  const { input, init, fetchImpl, useOutboundProxy } = options;

  if (fetchImpl) {
    let response: Response;
    if (input instanceof Request) {
      const body = init?.body !== undefined ? init.body : input.body;
      const requestInit: RequestInit & { duplex?: "half" } = {
        method: init?.method ?? input.method,
        headers: init?.headers ?? input.headers,
        body,
        signal: init?.signal !== undefined ? init.signal : input.signal,
        redirect: "manual",
      };
      if (body instanceof ReadableStream) {
        requestInit.duplex = "half";
      }
      response = await fetchImpl(input.url, requestInit);
    } else {
      response = await fetchImpl(input, { ...init, redirect: "manual" });
    }

    if (response.status >= 300 && response.status < 400) {
      await response.body?.cancel().catch(() => undefined);
      throw new AppError(
        502,
        "UPSTREAM_REDIRECT_BLOCKED",
        `Upstream endpoint attempted an HTTP ${String(response.status)} redirect, which is disabled for security.`,
      );
    }
    return response;
  }

  const proxyUrl = useOutboundProxy ? getConfiguredOutboundProxyUrl() : null;
  if (proxyUrl !== null) {
    const targetUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    const method =
      init?.method ?? (input instanceof Request ? input.method : "GET");
    const rawHeaders =
      init?.headers ?? (input instanceof Request ? input.headers : undefined);
    const headerEntries = rawHeaders
      ? Array.from(new Headers(rawHeaders).entries())
      : undefined;
    const rawBody =
      init?.body !== undefined
        ? init.body
        : input instanceof Request
          ? input.body
          : undefined;
    const signal =
      init?.signal !== undefined
        ? init.signal
        : input instanceof Request
          ? input.signal
          : undefined;
    const { body: undiciBody, isStream } =
      await normalizeBodyForUndici(rawBody);

    const undiciInit: UndiciRequestInit = {
      method,
      headers: headerEntries,
      body: undiciBody,
      signal: signal ?? undefined,
      redirect: "manual",
      dispatcher: getOrCreateProxyAgent(proxyUrl),
      ...(isStream ? { duplex: "half" as const } : {}),
    };

    const rawRes = await undiciFetch(targetUrl, undiciInit);
    if (rawRes.status >= 300 && rawRes.status < 400) {
      await rawRes.body?.cancel().catch(() => undefined);
      throw new AppError(
        502,
        "UPSTREAM_REDIRECT_BLOCKED",
        `Upstream endpoint attempted an HTTP ${String(rawRes.status)} redirect, which is disabled for security.`,
      );
    }

    return bridgeUndiciResponse(rawRes);
  }

  const directInit: RequestInit = {
    ...init,
    redirect: "manual",
  };
  const response = await globalThis.fetch(input, directInit);
  if (response.status >= 300 && response.status < 400) {
    await response.body?.cancel().catch(() => undefined);
    throw new AppError(
      502,
      "UPSTREAM_REDIRECT_BLOCKED",
      `Upstream endpoint attempted an HTTP ${String(response.status)} redirect, which is disabled for security.`,
    );
  }
  return response;
}

export async function outboundFetch(
  rawUrl: string,
  options: OutboundFetchOptions = {},
): Promise<Response> {
  const timeoutMs = options.timeoutMs ?? 8_000;
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  const combinedSignal = options.signal
    ? AbortSignal.any([options.signal, timeoutSignal])
    : timeoutSignal;
  const safeUrl = await assertSafeOutboundUrl(rawUrl, {
    ...options,
    signal: combinedSignal,
  });

  return dispatchOutboundHttpRequest({
    input: safeUrl,
    init: {
      method: options.method ?? "GET",
      headers: options.headers,
      body: options.body,
      signal: combinedSignal,
    },
    fetchImpl: options.fetchImpl,
    useOutboundProxy: options.useOutboundProxy,
  });
}
