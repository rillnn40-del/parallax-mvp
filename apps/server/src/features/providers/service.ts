import {
  type ArchivistSourceSlot,
  type CreateProviderInput,
  type EffectiveArchivistSlot,
  type ModelSlot,
  type ModelSlotBindingDto,
  type ProbeKind,
  type ProbeProviderInput,
  type ProbeProviderResponse,
  type ProviderKind,
  type ProviderProfileDto,
  type UpdateModelSlotInput,
  type UpdateProviderInput,
  getSlotUnsupportedReason,
} from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";
import {
  type FetchImpl,
  type LookupFn,
  assertSafeOutboundUrl,
  isClientPayloadError,
  outboundFetch,
} from "../../lib/outbound.ts";

const ALL_SLOTS: readonly ModelSlot[] = [
  "chat",
  "director",
  "memory",
  "embedding",
  "rerank",
  "image",
];

export const FAUX_PROVIDER_ID = "prov_faux_dev";
export const FAUX_CHAT_MODEL = "parallax-faux-v1";
export const FAUX_EMBED_MODEL = "parallax-faux-embed-v1";
export const FAUX_RERANK_MODEL = "parallax-faux-rerank-v1";
export const FAUX_IMAGE_MODEL = "parallax-faux-image-v1";
export const ARCHIVIST_DEDICATED_TIMEOUT_MS = 10_000;
export const ARCHIVIST_CHAT_FALLBACK_TIMEOUT_MS = 10_000;
const MAX_PROBE_RESPONSE_BYTES = 1_048_576;
const MAX_DISCOVERED_MODELS = 200;
const MODEL_LIST_UNSUPPORTED_STATUSES = new Set([404, 405, 501]);
const EMBEDDING_MODEL_NAME_RE =
  /(?:^|[/._-])(embed|embedding|embeddings|bge|e5|gte|m3e|nomic|mxbai)(?:$|[/._-])/i;

interface ProviderRow {
  id: string;
  name: string;
  kind: ProviderKind;
  base_url: string;
  api_key: string;
  default_model: string;
  use_outbound_proxy: number;
  extra_headers_json: string;
  is_builtin: number;
  version: number;
  created_at_ms: number;
  updated_at_ms: number;
}

interface SlotRow {
  slot: ModelSlot;
  provider_id: string | null;
  model_id: string;
  updated_at_ms: number;
}

export interface ProviderSecretRecord {
  readonly id: string;
  readonly name: string;
  readonly kind: ProviderKind;
  readonly baseUrl: string;
  readonly apiKey: string;
  readonly defaultModel: string;
  readonly useOutboundProxy: boolean;
  readonly isBuiltin: boolean;
}

export interface ProviderServiceDeps {
  readonly db: SqliteDb;
  readonly fetchImpl?: FetchImpl;
  readonly lookupFn?: LookupFn;
}

export function maskApiKey(rawKey: string): string {
  const trimmed = rawKey.trim();
  if (trimmed.length === 0) {
    return "";
  }
  if (trimmed.length <= 6) {
    return "******";
  }
  return `****${trimmed.slice(-4)}`;
}

function rowToDto(row: ProviderRow): ProviderProfileDto {
  const trimmedKey = row.api_key.trim();
  return {
    id: row.id,
    name: row.name,
    kind: row.kind,
    baseUrl: row.base_url,
    apiKeyMask: maskApiKey(trimmedKey),
    hasApiKey: trimmedKey.length > 0,
    defaultModel: row.default_model,
    useOutboundProxy: row.use_outbound_proxy === 1,
    isBuiltin: row.is_builtin === 1,
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

function slotRowToDto(row: SlotRow): ModelSlotBindingDto {
  return {
    slot: row.slot,
    providerId: row.provider_id,
    modelId: row.model_id,
    updatedAtMs: row.updated_at_ms,
  };
}

export function ensureProviderBaseline(db: SqliteDb, devMode: boolean): void {
  const now = Date.now();
  runImmediateTransaction(db, (conn) => {
    for (const slot of ALL_SLOTS) {
      conn
        .prepare(
          `INSERT OR IGNORE INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms)
           VALUES (?, NULL, '', ?)`,
        )
        .run(slot, now);
    }

    if (devMode) {
      conn
        .prepare(
          `INSERT OR IGNORE INTO provider_profiles
            (id, name, kind, base_url, api_key, default_model, use_outbound_proxy, extra_headers_json, is_builtin, version, created_at_ms, updated_at_ms)
           VALUES (?, ?, 'faux', 'faux://local', '', ?, 0, '{}', 1, 1, ?, ?)`,
        )
        .run(
          FAUX_PROVIDER_ID,
          "本地开发模拟引擎",
          FAUX_CHAT_MODEL,
          now,
          now,
        );

      const defaultModels: Partial<Record<ModelSlot, string>> = {
        chat: FAUX_CHAT_MODEL,
        director: FAUX_CHAT_MODEL,
        memory: FAUX_CHAT_MODEL,
        embedding: FAUX_EMBED_MODEL,
        image: FAUX_IMAGE_MODEL,
      };

      for (const slot of ALL_SLOTS) {
        const defaultModel = defaultModels[slot];
        if (!defaultModel) {
          // Keep optional rerank unbound in --dev so naive faux overlap never masks real hybrid ranking.
          continue;
        }
        conn
          .prepare(
            `UPDATE model_slot_bindings
             SET provider_id = ?, model_id = ?, updated_at_ms = ?
             WHERE slot = ? AND provider_id IS NULL`,
          )
          .run(FAUX_PROVIDER_ID, defaultModel, now, slot);
      }
    } else {
      conn
        .prepare(
          `UPDATE model_slot_bindings
           SET provider_id = NULL, model_id = '', updated_at_ms = ?
           WHERE provider_id = ?`,
        )
        .run(now, FAUX_PROVIDER_ID);
    }
  });
}

export function listProviders(db: SqliteDb): ProviderProfileDto[] {
  const rows = db
    .prepare(
      "SELECT * FROM provider_profiles ORDER BY is_builtin DESC, created_at_ms ASC",
    )
    .all() as ProviderRow[];
  return rows.map(rowToDto);
}

export function getProviderWithSecret(
  db: SqliteDb,
  providerId: string,
): ProviderSecretRecord | null {
  const row = db
    .prepare("SELECT * FROM provider_profiles WHERE id = ?")
    .get(providerId) as ProviderRow | undefined;
  if (!row) {
    return null;
  }
  return {
    id: row.id,
    name: row.name,
    kind: row.kind,
    baseUrl: row.base_url,
    apiKey: row.api_key,
    defaultModel: row.default_model,
    useOutboundProxy: row.use_outbound_proxy === 1,
    isBuiltin: row.is_builtin === 1,
  };
}

export interface ResolvedArchivistProvider {
  readonly provider: ProviderSecretRecord;
  readonly modelId: string;
  readonly sourceSlot: ArchivistSourceSlot;
  readonly timeoutMs: number;
  readonly isFallback: boolean;
}

export function listSlots(db: SqliteDb): ModelSlotBindingDto[] {
  const rows = db
    .prepare("SELECT slot, provider_id, model_id, updated_at_ms FROM model_slot_bindings")
    .all() as SlotRow[];
  const bySlot = new Map(rows.map((r) => [r.slot, slotRowToDto(r)]));
  const now = Date.now();
  const effectiveArchivistSlot = getEffectiveArchivistSlot(db);
  return ALL_SLOTS.map((slot) => {
    const base = bySlot.get(slot) ?? {
      slot,
      providerId: null,
      modelId: "",
      updatedAtMs: now,
    };
    return slot === "director" ? { ...base, effectiveArchivistSlot } : base;
  });
}

export function resolveSlotProvider(
  db: SqliteDb,
  slot: ModelSlot,
): { readonly provider: ProviderSecretRecord; readonly modelId: string } | null {
  const row = db
    .prepare(
      "SELECT slot, provider_id, model_id, updated_at_ms FROM model_slot_bindings WHERE slot = ?",
    )
    .get(slot) as SlotRow | undefined;
  if (!row || !row.provider_id) {
    return null;
  }
  const provider = getProviderWithSecret(db, row.provider_id);
  if (!provider) {
    return null;
  }
  return {
    provider,
    modelId: row.model_id.trim() || provider.defaultModel,
  };
}

/**
 * Resolves the auxiliary memory/index model slot using tiered fallback:
 * `director` (10s dedicated) -> `memory` (10s fallback) -> `chat` (10s fallback).
 */
export function resolveArchivistProvider(
  db: SqliteDb,
): ResolvedArchivistProvider | null {
  const director = resolveSlotProvider(db, "director");
  if (director) {
    return {
      ...director,
      sourceSlot: "director",
      timeoutMs: ARCHIVIST_DEDICATED_TIMEOUT_MS,
      isFallback: false,
    };
  }
  const memory = resolveSlotProvider(db, "memory");
  if (memory) {
    return {
      ...memory,
      sourceSlot: "memory",
      timeoutMs: ARCHIVIST_DEDICATED_TIMEOUT_MS,
      isFallback: true,
    };
  }
  const chat = resolveSlotProvider(db, "chat");
  if (chat) {
    return {
      ...chat,
      sourceSlot: "chat",
      timeoutMs: ARCHIVIST_CHAT_FALLBACK_TIMEOUT_MS,
      isFallback: true,
    };
  }
  return null;
}

export function getEffectiveArchivistSlot(
  db: SqliteDb,
): EffectiveArchivistSlot | null {
  const resolved = resolveArchivistProvider(db);
  if (!resolved) {
    return null;
  }
  return {
    sourceSlot: resolved.sourceSlot,
    providerId: resolved.provider.id,
    modelId: resolved.modelId,
    isFallback: resolved.isFallback,
  };
}

export function resolveDirectorProvider(
  db: SqliteDb,
): { readonly provider: ProviderSecretRecord; readonly modelId: string } | null {
  const resolved = resolveArchivistProvider(db);
  return resolved
    ? { provider: resolved.provider, modelId: resolved.modelId }
    : null;
}

export async function createProvider(
  deps: ProviderServiceDeps,
  input: CreateProviderInput,
): Promise<ProviderProfileDto> {
  await assertSafeOutboundUrl(input.baseUrl, {
    lookupFn: deps.lookupFn,
    allowFauxScheme: input.kind === "faux",
  });

  const id = createId("prov");
  const now = Date.now();
  const normalizedBaseUrl = input.baseUrl.trim().replace(/\/+$/, "");

  const created = runImmediateTransaction(deps.db, (conn) => {
    conn
      .prepare(
        `INSERT INTO provider_profiles
          (id, name, kind, base_url, api_key, default_model, use_outbound_proxy, extra_headers_json, is_builtin, version, created_at_ms, updated_at_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?, '{}', 0, 1, ?, ?)`,
      )
      .run(
        id,
        input.name,
        input.kind,
        normalizedBaseUrl,
        input.apiKey.trim(),
        input.defaultModel,
        input.useOutboundProxy ? 1 : 0,
        now,
        now,
      );

    return conn
      .prepare("SELECT * FROM provider_profiles WHERE id = ?")
      .get(id) as ProviderRow;
  });

  return rowToDto(created);
}

export async function updateProvider(
  deps: ProviderServiceDeps,
  providerId: string,
  input: UpdateProviderInput,
): Promise<ProviderProfileDto> {
  const existing = deps.db
    .prepare("SELECT * FROM provider_profiles WHERE id = ?")
    .get(providerId) as ProviderRow | undefined;

  if (!existing) {
    throw new AppError(404, "PROVIDER_NOT_FOUND", "Provider profile not found.");
  }

  const nextKind = input.kind ?? existing.kind;
  const nextBaseUrl =
    input.baseUrl !== undefined
      ? input.baseUrl.trim().replace(/\/+$/, "")
      : existing.base_url;

  if (input.baseUrl !== undefined || input.kind !== undefined) {
    await assertSafeOutboundUrl(nextBaseUrl, {
      lookupFn: deps.lookupFn,
      allowFauxScheme: nextKind === "faux",
    });
  }

  const now = Date.now();
  const nextName = input.name ?? existing.name;
  const nextApiKey =
    input.apiKey !== undefined ? input.apiKey.trim() : existing.api_key;
  const nextDefaultModel = input.defaultModel ?? existing.default_model;
  const nextUseProxy =
    input.useOutboundProxy !== undefined
      ? input.useOutboundProxy
        ? 1
        : 0
      : existing.use_outbound_proxy;

  const updated = runImmediateTransaction(deps.db, (conn) => {
    if (input.expectedVersion !== undefined) {
      const result = conn
        .prepare(
          `UPDATE provider_profiles
           SET name = ?, kind = ?, base_url = ?, api_key = ?, default_model = ?, use_outbound_proxy = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextName,
          nextKind,
          nextBaseUrl,
          nextApiKey,
          nextDefaultModel,
          nextUseProxy,
          now,
          providerId,
          input.expectedVersion,
        );
      if (result.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Provider profile was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE provider_profiles
           SET name = ?, kind = ?, base_url = ?, api_key = ?, default_model = ?, use_outbound_proxy = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(
          nextName,
          nextKind,
          nextBaseUrl,
          nextApiKey,
          nextDefaultModel,
          nextUseProxy,
          now,
          providerId,
        );
    }

    return conn
      .prepare("SELECT * FROM provider_profiles WHERE id = ?")
      .get(providerId) as ProviderRow;
  });

  return rowToDto(updated);
}

export function deleteProvider(db: SqliteDb, providerId: string): void {
  const deleted = runImmediateTransaction(db, (conn) => {
    const res = conn
      .prepare("DELETE FROM provider_profiles WHERE id = ?")
      .run(providerId);
    return res.changes;
  });

  if (deleted === 0) {
    throw new AppError(404, "PROVIDER_NOT_FOUND", "Provider profile not found.");
  }
}

export function bindSlot(
  db: SqliteDb,
  slot: ModelSlot,
  input: UpdateModelSlotInput,
): ModelSlotBindingDto {
  const now = Date.now();
  return runImmediateTransaction(db, (conn) => {
    if (input.providerId !== null) {
      const existing = conn
        .prepare("SELECT id, kind FROM provider_profiles WHERE id = ?")
        .get(input.providerId) as
        | { id: string; kind: ProviderKind }
        | undefined;
      if (!existing) {
        throw new AppError(
          404,
          "PROVIDER_NOT_FOUND",
          "Cannot bind slot to an unknown provider.",
        );
      }
      const unsupportedReason = getSlotUnsupportedReason(existing.kind, slot);
      if (unsupportedReason !== null) {
        throw new AppError(
          400,
          "UNSUPPORTED_PROVIDER_SLOT",
          unsupportedReason,
        );
      }
    }

    const effectiveModelId = input.providerId === null ? "" : input.modelId;

    conn
      .prepare(
        `INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms)
         VALUES (?, ?, ?, ?)
         ON CONFLICT(slot) DO UPDATE SET
           provider_id = excluded.provider_id,
           model_id = excluded.model_id,
           updated_at_ms = excluded.updated_at_ms`,
      )
      .run(slot, input.providerId, effectiveModelId, now);

    const row = conn
      .prepare(
        "SELECT slot, provider_id, model_id, updated_at_ms FROM model_slot_bindings WHERE slot = ?",
      )
      .get(slot) as SlotRow;
    const dto = slotRowToDto(row);
    return slot === "director"
      ? { ...dto, effectiveArchivistSlot: getEffectiveArchivistSlot(conn) }
      : dto;
  });
}

function extractModelsFromPayload(kind: ProviderKind, json: unknown): string[] {
  if (!json || typeof json !== "object") {
    return [];
  }
  const obj = json as Record<string, unknown>;
  if (kind === "google" && Array.isArray(obj["models"])) {
    return obj["models"]
      .map((item) => {
        if (item && typeof item === "object" && "name" in item) {
          const name = String((item as Record<string, unknown>)["name"] ?? "");
          return name.replace(/^models\//, "");
        }
        return "";
      })
      .filter((name) => name.length > 0)
      .slice(0, MAX_DISCOVERED_MODELS);
  }

  if (Array.isArray(obj["data"])) {
    return obj["data"]
      .map((item) => {
        if (item && typeof item === "object" && "id" in item) {
          return String((item as Record<string, unknown>)["id"] ?? "");
        }
        return "";
      })
      .filter((id) => id.length > 0)
      .slice(0, MAX_DISCOVERED_MODELS);
  }

  return [];
}

function buildProbeTarget(
  kind: ProviderKind,
  baseUrl: string,
  apiKey: string,
): { readonly url: string; readonly headers: Record<string, string> } {
  const cleanBase = baseUrl.trim().replace(/\/+$/, "");
  const headers: Record<string, string> = {
    Accept: "application/json",
  };

  if (kind === "anthropic") {
    if (apiKey) {
      headers["x-api-key"] = apiKey;
    }
    headers["anthropic-version"] = "2023-06-01";
    const url = cleanBase.endsWith("/v1")
      ? `${cleanBase}/models`
      : `${cleanBase}/v1/models`;
    return { url, headers };
  }

  if (kind === "google") {
    if (apiKey) {
      headers["x-goog-api-key"] = apiKey;
    }
    const url = `${cleanBase}/models?pageSize=100`;
    return { url, headers };
  }

  // OpenAI-compatible (DeepSeek, OpenAI, Ollama /v1, LM Studio, OpenRouter, vLLM)
  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }
  const url = `${cleanBase}/models`;
  return { url, headers };
}

async function readBoundedProbeJson(
  res: Response,
  maxBytes: number,
): Promise<
  | { readonly status: "ok"; readonly data: unknown }
  | { readonly status: "too_large" }
  | { readonly status: "invalid_json" }
> {
  const contentLengthHeader = res.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const declaredBytes = Number.parseInt(contentLengthHeader, 10);
    if (Number.isFinite(declaredBytes) && declaredBytes > maxBytes) {
      await res.body?.cancel().catch(() => undefined);
      return { status: "too_large" };
    }
  }

  if (res.body === null) {
    return { status: "invalid_json" };
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value || value.byteLength === 0) {
        continue;
      }
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return { status: "too_large" };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  try {
    const text = new TextDecoder().decode(merged);
    return { status: "ok", data: JSON.parse(text) as unknown };
  } catch {
    return { status: "invalid_json" };
  }
}

function resolveFallbackProbeKind(
  db: SqliteDb,
  requestedKind: ProbeKind | undefined,
  modelId: string,
  providerId: string | undefined,
): "chat" | "embedding" {
  if (requestedKind === "embedding" || requestedKind === "chat") {
    return requestedKind;
  }
  if (EMBEDDING_MODEL_NAME_RE.test(modelId)) {
    return "embedding";
  }
  if (providerId) {
    const boundRows = db
      .prepare("SELECT slot FROM model_slot_bindings WHERE provider_id = ?")
      .all(providerId) as Array<{ slot: ModelSlot }>;
    const hasEmbedding = boundRows.some((r) => r.slot === "embedding");
    const hasText = boundRows.some(
      (r) =>
        r.slot === "chat" || r.slot === "director" || r.slot === "memory",
    );
    if (hasEmbedding && !hasText) {
      return "embedding";
    }
  }
  return "chat";
}

function buildFallbackProbeRequest(
  kind: ProviderKind,
  fallbackKind: "chat" | "embedding",
  baseUrl: string,
  apiKey: string,
  modelId: string,
): {
  readonly url: string;
  readonly headers: Record<string, string>;
  readonly body: string;
} | null {
  const cleanBase = baseUrl.trim().replace(/\/+$/, "");
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };

  if (kind === "anthropic") {
    if (fallbackKind === "embedding") {
      return null;
    }
    if (apiKey) {
      headers["x-api-key"] = apiKey;
    }
    headers["anthropic-version"] = "2023-06-01";
    const url = cleanBase.endsWith("/v1")
      ? `${cleanBase}/messages`
      : `${cleanBase}/v1/messages`;
    return {
      url,
      headers,
      body: JSON.stringify({
        model: modelId,
        max_tokens: 1,
        messages: [{ role: "user", content: "ping" }],
      }),
    };
  }

  if (kind === "google") {
    if (apiKey) {
      headers["x-goog-api-key"] = apiKey;
    }
    const normalizedModel = modelId.replace(/^models\//, "");
    if (fallbackKind === "embedding") {
      return {
        url: `${cleanBase}/models/${encodeURIComponent(normalizedModel)}:embedContent`,
        headers,
        body: JSON.stringify({
          model: `models/${normalizedModel}`,
          content: { parts: [{ text: "ping" }] },
          taskType: "RETRIEVAL_QUERY",
        }),
      };
    }
    return {
      url: `${cleanBase}/models/${encodeURIComponent(normalizedModel)}:generateContent`,
      headers,
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: "ping" }] }],
        generationConfig: { maxOutputTokens: 1 },
      }),
    };
  }

  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }
  if (fallbackKind === "embedding") {
    return {
      url: `${cleanBase}/embeddings`,
      headers,
      body: JSON.stringify({
        model: modelId,
        input: "ping",
      }),
    };
  }
  return {
    url: `${cleanBase}/chat/completions`,
    headers,
    body: JSON.stringify({
      model: modelId,
      messages: [{ role: "user", content: "ping" }],
      max_tokens: 1,
      stream: false,
    }),
  };
}

export async function probeProvider(
  deps: ProviderServiceDeps,
  input: ProbeProviderInput,
  signal?: AbortSignal,
): Promise<ProbeProviderResponse> {
  const startedAt = Date.now();
  let kind: ProviderKind;
  let baseUrl: string;
  let apiKey: string;
  let useOutboundProxy = false;
  let fallbackModelId = input.modelId?.trim() ?? "";

  if (input.providerId) {
    const saved = getProviderWithSecret(deps.db, input.providerId);
    if (!saved) {
      throw new AppError(404, "PROVIDER_NOT_FOUND", "Provider profile not found.");
    }
    const reusingSavedKey =
      input.apiKey === undefined && saved.apiKey.length > 0;
    if (reusingSavedKey) {
      if (input.kind !== undefined && input.kind !== saved.kind) {
        throw new AppError(
          400,
          "VALIDATION_FAILED",
          "Changing provider protocol requires providing an API key explicitly or saving the profile first.",
        );
      }
      if (input.baseUrl !== undefined) {
        let sameOrigin = false;
        try {
          const nextUrl = new URL(input.baseUrl);
          const savedUrl = new URL(saved.baseUrl);
          sameOrigin = nextUrl.origin === savedUrl.origin;
        } catch {
          sameOrigin = false;
        }
        if (!sameOrigin) {
          throw new AppError(
            400,
            "VALIDATION_FAILED",
            "Changing provider endpoint origin requires providing an API key explicitly or saving the profile first.",
          );
        }
      }
    }
    kind = input.kind ?? saved.kind;
    baseUrl = input.baseUrl ?? saved.baseUrl;
    apiKey = input.apiKey !== undefined ? input.apiKey.trim() : saved.apiKey;
    useOutboundProxy = input.useOutboundProxy ?? saved.useOutboundProxy;
    if (fallbackModelId.length === 0) {
      fallbackModelId = saved.defaultModel.trim();
    }
  } else {
    if (!input.kind || !input.baseUrl) {
      throw new AppError(
        400,
        "VALIDATION_FAILED",
        "Either providerId or both kind and baseUrl must be provided.",
      );
    }
    kind = input.kind;
    baseUrl = input.baseUrl;
    apiKey = (input.apiKey ?? "").trim();
    useOutboundProxy = input.useOutboundProxy ?? false;
  }

  if (kind === "faux") {
    return {
      ok: true,
      latencyMs: Math.max(1, Date.now() - startedAt),
      statusCode: 200,
      models: [FAUX_CHAT_MODEL, FAUX_EMBED_MODEL, FAUX_IMAGE_MODEL],
      detail: "本地开发模拟引擎连接正常",
      serverNowMs: Date.now(),
    };
  }

  const target = buildProbeTarget(kind, baseUrl, apiKey);
  // Pre-validate URL so blocked metadata URLs return 400 immediately
  await assertSafeOutboundUrl(target.url, { lookupFn: deps.lookupFn });

  try {
    const res = await outboundFetch(target.url, {
      method: "GET",
      headers: target.headers,
      signal,
      timeoutMs: 8_000,
      fetchImpl: deps.fetchImpl,
      lookupFn: deps.lookupFn,
      useOutboundProxy,
    });

    const latencyMs = Math.max(1, Date.now() - startedAt);
    if (res.ok) {
      const bounded = await readBoundedProbeJson(res, MAX_PROBE_RESPONSE_BYTES);
      if (bounded.status === "too_large") {
        return {
          ok: false,
          latencyMs,
          statusCode: res.status,
          models: [],
          detail: "上游响应体超过 1 MiB 安全大小上限",
          serverNowMs: Date.now(),
        };
      }
      const models =
        bounded.status === "ok"
          ? extractModelsFromPayload(kind, bounded.data)
          : [];
      return {
        ok: true,
        latencyMs,
        statusCode: res.status,
        models,
        detail:
          models.length > 0
            ? `连接成功，发现 ${String(models.length)} 个可用模型`
            : "连接成功，接口响应正常",
        serverNowMs: Date.now(),
      };
    }

    await res.body?.cancel().catch(() => undefined);

    if (MODEL_LIST_UNSUPPORTED_STATUSES.has(res.status)) {
      if (fallbackModelId.length === 0) {
        return {
          ok: false,
          latencyMs,
          statusCode: res.status,
          models: [],
          detail: `上游不支持模型列表查询（HTTP ${String(res.status)}），请先填写默认模型标识后再测试连接`,
          serverNowMs: Date.now(),
        };
      }

      const fallbackKind = resolveFallbackProbeKind(
        deps.db,
        input.probeKind,
        fallbackModelId,
        input.providerId,
      );
      const stage2Req = buildFallbackProbeRequest(
        kind,
        fallbackKind,
        baseUrl,
        apiKey,
        fallbackModelId,
      );
      if (stage2Req === null) {
        return {
          ok: false,
          latencyMs,
          statusCode: res.status,
          models: [],
          detail:
            getSlotUnsupportedReason(kind, "embedding") ??
            "当前协议暂不支持该探测类型",
          serverNowMs: Date.now(),
        };
      }

      const stage2Res = await outboundFetch(stage2Req.url, {
        method: "POST",
        headers: stage2Req.headers,
        body: stage2Req.body,
        signal,
        timeoutMs: 8_000,
        fetchImpl: deps.fetchImpl,
        lookupFn: deps.lookupFn,
        useOutboundProxy,
      });
      const stage2LatencyMs = Math.max(1, Date.now() - startedAt);
      await stage2Res.body?.cancel().catch(() => undefined);

      if (stage2Res.ok) {
        return {
          ok: true,
          latencyMs: stage2LatencyMs,
          statusCode: stage2Res.status,
          models: [fallbackModelId],
          detail:
            fallbackKind === "embedding"
              ? `该端点不支持模型列表（HTTP ${String(res.status)}），已通过最小向量探测验证模型「${fallbackModelId}」可用`
              : `该端点不支持模型列表（HTTP ${String(res.status)}），已通过最小对话探测验证模型「${fallbackModelId}」可用`,
          serverNowMs: Date.now(),
        };
      }

      const stage2Detail =
        stage2Res.status === 401 || stage2Res.status === 403
          ? `鉴权失败（HTTP ${String(stage2Res.status)}），请检查密钥与权限`
          : isClientPayloadError(stage2Res.status)
            ? `降级探测失败：上游返回请求参数错误（HTTP ${String(stage2Res.status)}），请检查模型标识与协议类型`
            : `降级探测失败：上游服务响应异常（HTTP ${String(stage2Res.status)}）`;

      return {
        ok: false,
        latencyMs: stage2LatencyMs,
        statusCode: stage2Res.status,
        models: [],
        detail: stage2Detail,
        serverNowMs: Date.now(),
      };
    }

    const detail = isClientPayloadError(res.status)
      ? `上游返回请求参数错误（HTTP ${String(res.status)}），未触发线路冷却`
      : res.status === 401 || res.status === 403
        ? `鉴权失败（HTTP ${String(res.status)}），请检查密钥与权限`
        : `上游服务响应异常（HTTP ${String(res.status)}）`;

    return {
      ok: false,
      latencyMs,
      statusCode: res.status,
      models: [],
      detail,
      serverNowMs: Date.now(),
    };
  } catch (err) {
    if (err instanceof AppError) {
      throw err;
    }
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const reason =
      err instanceof Error ? err.message : "网络连接失败或已超时";
    return {
      ok: false,
      latencyMs,
      statusCode: null,
      models: [],
      detail: `探测失败：${reason}`,
      serverNowMs: Date.now(),
    };
  }
}
