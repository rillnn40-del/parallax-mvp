import type { AppType } from "@parallax/server/app";
import type {
  ApiErrorEnvelope,
  CharacterDto,
  CreatePromptPresetInput,
  LoopForkSessionInput,
  LorebookDto,
  PromptPresetDto,
  PromptPresetsResponse,
  ReplacePromptBlocksInput,
  SessionDetailDto,
  SessionExportFormat,
  UpdatePromptPresetInput,
} from "@parallax/shared";
import { hc } from "hono/client";

export const apiClient = hc<AppType>("/", {
  init: {
    credentials: "same-origin",
  },
});

export function withQueryParams(
  params: Readonly<Record<string, string | undefined>>,
  fetchImpl: typeof fetch = fetch,
): typeof fetch {
  return (input, init) => {
    const search = new URLSearchParams();
    for (const [key, value] of Object.entries(params)) {
      if (value !== undefined && value.length > 0) {
        search.set(key, value);
      }
    }
    const qs = search.toString();
    if (!qs) {
      return fetchImpl(input, init);
    }
    if (typeof input === "string") {
      const sep = input.includes("?") ? "&" : "?";
      return fetchImpl(`${input}${sep}${qs}`, init);
    }
    if (input instanceof URL) {
      const next = new URL(input.toString());
      search.forEach((v, k) => next.searchParams.set(k, v));
      return fetchImpl(next, init);
    }
    return fetchImpl(input, init);
  };
}

export class ApiHttpError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(message: string, status: number, code: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
    this.code = code;
  }
}

export function isConflictError(err: unknown): boolean {
  return (
    err instanceof ApiHttpError &&
    (err.status === 412 || err.code === "CONFLICT_STALE_VERSION")
  );
}

export async function readApiError(
  res: Response,
): Promise<{ readonly code: string; readonly message: string }> {
  try {
    const data = (await res.json()) as Partial<ApiErrorEnvelope>;
    if (data.error && typeof data.error.message === "string") {
      return {
        code: data.error.code || `HTTP_${String(res.status)}`,
        message: data.error.message,
      };
    }
  } catch {
    // Fallback when body is empty or non-JSON
  }
  return {
    code: `HTTP_${String(res.status)}`,
    message: `请求失败（HTTP ${String(res.status)}）`,
  };
}

export async function readApiJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const err = await readApiError(res);
    throw new ApiHttpError(err.message, res.status, err.code);
  }
  return (await res.json()) as T;
}

export async function assertApiOk(res: Response): Promise<void> {
  if (!res.ok) {
    const err = await readApiError(res);
    throw new ApiHttpError(err.message, res.status, err.code);
  }
}

export function parseDownloadFilename(
  contentDisposition: string | null,
  fallbackBase: string,
  format: "png" | "json" | "jsonl",
): string {
  if (contentDisposition) {
    const utf8Match = /filename\*\s*=\s*UTF-8''([^;\r\n]+)/i.exec(
      contentDisposition,
    );
    if (utf8Match?.[1]) {
      try {
        const decoded = decodeURIComponent(utf8Match[1]).replace(
          /[/\\?%*:|"<>]/g,
          "_",
        );
        if (decoded.trim().length > 0) {
          return decoded;
        }
      } catch {
        // Fallback to plain filename header or character name
      }
    }
    const plainMatch = /filename\s*=\s*"?([^";\r\n]+)"?/i.exec(
      contentDisposition,
    );
    if (plainMatch?.[1]) {
      const cleaned = plainMatch[1].replace(/[/\\?%*:|"<>]/g, "_").trim();
      if (cleaned.length > 0) {
        return cleaned;
      }
    }
  }
  const safeBase =
    fallbackBase.trim().replace(/[/\\?%*:|"<>]/g, "_") || "character";
  return `${safeBase}.${format}`;
}

export async function uploadCharacterCardFile(
  file: File,
): Promise<CharacterDto> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch("/api/characters/import", {
    method: "POST",
    credentials: "same-origin",
    body: formData,
  });
  return readApiJson<CharacterDto>(res);
}

export async function downloadCharacterCardExport(
  characterId: string,
  format: "json" | "png",
  fallbackName = "character",
): Promise<{ readonly blob: Blob; readonly filename: string }> {
  const res = await fetch(
    `/api/characters/${encodeURIComponent(characterId)}/export?format=${format}`,
    {
      credentials: "same-origin",
    },
  );
  await assertApiOk(res);
  const blob = await res.blob();
  const filename = parseDownloadFilename(
    res.headers.get("Content-Disposition"),
    fallbackName,
    format,
  );
  return { blob, filename };
}

export interface LorebookImportRequestOptions {
  readonly characterId?: string | null;
  readonly name?: string;
  readonly fetchImpl?: typeof fetch;
}

export async function uploadLorebookJsonFile(
  file: File,
  options?: LorebookImportRequestOptions,
): Promise<LorebookDto> {
  const formData = new FormData();
  formData.append("file", file);
  const charId = options?.characterId?.trim();
  if (charId) {
    formData.append("characterId", charId);
  }
  const explicitName = options?.name?.trim();
  if (explicitName) {
    formData.append("name", explicitName);
  }
  const fetchFn = options?.fetchImpl ?? fetch;
  const res = await fetchFn("/api/lorebooks/import", {
    method: "POST",
    credentials: "same-origin",
    body: formData,
  });
  return readApiJson<LorebookDto>(res);
}

export async function importLorebookJsonPayload(
  payload: unknown,
  options?: LorebookImportRequestOptions,
): Promise<LorebookDto> {
  const search = new URLSearchParams();
  const charId = options?.characterId?.trim();
  if (charId) {
    search.set("characterId", charId);
  }
  const explicitName = options?.name?.trim();
  if (explicitName) {
    search.set("name", explicitName);
  }
  const qs = search.toString();
  const url = qs ? `/api/lorebooks/import?${qs}` : "/api/lorebooks/import";
  const fetchFn = options?.fetchImpl ?? fetch;
  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return readApiJson<LorebookDto>(res);
}

export async function downloadLorebookExport(
  lorebookId: string,
  fallbackName = "lorebook",
  fetchImpl: typeof fetch = fetch,
): Promise<{ readonly blob: Blob; readonly filename: string }> {
  const res = await fetchImpl(
    `/api/lorebooks/${encodeURIComponent(lorebookId)}/export`,
    {
      credentials: "same-origin",
    },
  );
  await assertApiOk(res);
  const blob = await res.blob();
  const filename = parseDownloadFilename(
    res.headers.get("Content-Disposition"),
    fallbackName,
    "json",
  );
  return { blob, filename };
}

export async function downloadSessionExport(
  sessionId: string,
  format: SessionExportFormat,
  fallbackName = "session",
  fetchImpl: typeof fetch = fetch,
): Promise<{ readonly blob: Blob; readonly filename: string }> {
  const res = await fetchImpl(
    `/api/sessions/${encodeURIComponent(sessionId)}/export?format=${format}`,
    {
      credentials: "same-origin",
    },
  );
  await assertApiOk(res);
  const blob = await res.blob();
  const filename = parseDownloadFilename(
    res.headers.get("Content-Disposition"),
    fallbackName,
    format,
  );
  return { blob, filename };
}

export async function fetchPromptPresets(): Promise<PromptPresetsResponse> {
  const res = await apiClient.api.presets.$get();
  return readApiJson<PromptPresetsResponse>(res);
}

export async function fetchPromptPresetById(
  presetId: string,
): Promise<PromptPresetDto> {
  const res = await apiClient.api.presets[":id"].$get({
    param: { id: presetId },
  });
  return readApiJson<PromptPresetDto>(res);
}

export async function createPromptPreset(
  input: CreatePromptPresetInput,
): Promise<PromptPresetDto> {
  const res = await apiClient.api.presets.$post({
    json: input,
  });
  return readApiJson<PromptPresetDto>(res);
}

export async function updatePromptPreset(
  presetId: string,
  input: UpdatePromptPresetInput,
): Promise<PromptPresetDto> {
  const res = await apiClient.api.presets[":id"].$patch({
    param: { id: presetId },
    json: input,
  });
  return readApiJson<PromptPresetDto>(res);
}

export async function replacePromptPresetBlocks(
  presetId: string,
  input: ReplacePromptBlocksInput,
): Promise<PromptPresetDto> {
  const res = await apiClient.api.presets[":id"].blocks.$put({
    param: { id: presetId },
    json: input,
  });
  return readApiJson<PromptPresetDto>(res);
}

export async function deletePromptPreset(presetId: string): Promise<void> {
  const res = await apiClient.api.presets[":id"].$delete({
    param: { id: presetId },
  });
  await assertApiOk(res);
}

export async function loopForkSession(
  sessionId: string,
  input: LoopForkSessionInput,
): Promise<SessionDetailDto> {
  const res = await apiClient.api.sessions[":id"]["loop-fork"].$post({
    param: { id: sessionId },
    json: input,
  });
  return readApiJson<SessionDetailDto>(res);
}

export function formatCalibratedRelativeTime(
  targetMs: number | null | undefined,
  clientNowMs: number,
  serverOffsetMs = 0,
): string {
  if (
    targetMs === null ||
    targetMs === undefined ||
    !Number.isFinite(targetMs)
  ) {
    return "—";
  }

  const calibratedNowMs = clientNowMs + serverOffsetMs;
  const elapsedSeconds = Math.max(
    0,
    Math.floor((calibratedNowMs - targetMs) / 1000),
  );

  if (elapsedSeconds < 5) {
    return "刚刚";
  }
  if (elapsedSeconds < 60) {
    return `${String(elapsedSeconds)} 秒前`;
  }
  const minutes = Math.floor(elapsedSeconds / 60);
  if (minutes < 60) {
    return `${String(minutes)} 分钟前`;
  }
  const hours = Math.floor(minutes / 60);
  if (hours < 24) {
    return `${String(hours)} 小时前`;
  }
  const days = Math.floor(hours / 24);
  if (days === 1) {
    return "昨天";
  }
  return `${String(days)} 天前`;
}
