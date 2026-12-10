import { randomUUID } from "node:crypto";
import { type ApiErrorEnvelope, ApiErrorEnvelopeSchema } from "@parallax/shared";
import type { Context, MiddlewareHandler } from "hono";
import { bodyLimit } from "hono/body-limit";
import { HTTPException } from "hono/http-exception";
import type { ContentfulStatusCode } from "hono/utils/http-status";
import * as v from "valibot";
import { AppError } from "./errors.ts";

export type AppEnv = {
  Variables: {
    requestId: string;
  };
};

export const MAX_JSON_BODY_BYTES = 2 * 1024 * 1024;

const MUTATING_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const FORBIDDEN_HOST_CHAR_RE = /[\s,/?#@\\]/;
const WILDCARD_HOSTS = new Set(["*", "0.0.0.0", "::"]);

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) {
      return true;
    }
  }
  return false;
}

export function parseHostHeaderHostname(rawHost: string): string | null {
  if (
    rawHost.length === 0 ||
    FORBIDDEN_HOST_CHAR_RE.test(rawHost) ||
    hasControlChar(rawHost)
  ) {
    return null;
  }

  if (rawHost.startsWith("[")) {
    const bracketMatch = /^\[([^\]]+)\](?::(\d+))?$/.exec(rawHost);
    if (!bracketMatch) {
      return null;
    }
    const portStr = bracketMatch[2];
    if (portStr !== undefined) {
      const portNum = Number.parseInt(portStr, 10);
      if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
        return null;
      }
    }
  } else {
    if (rawHost.includes("[") || rawHost.includes("]")) {
      return null;
    }
    const colonIdx = rawHost.indexOf(":");
    if (colonIdx !== -1) {
      if (rawHost.indexOf(":", colonIdx + 1) !== -1) {
        return null;
      }
      const portStr = rawHost.slice(colonIdx + 1);
      if (!/^\d+$/.test(portStr)) {
        return null;
      }
      const portNum = Number.parseInt(portStr, 10);
      if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
        return null;
      }
    }
  }

  try {
    const parsed = new URL(`http://${rawHost}`);
    if (
      parsed.username !== "" ||
      parsed.password !== "" ||
      parsed.pathname !== "/"
    ) {
      return null;
    }
    const host = parsed.hostname.toLowerCase();
    return host.startsWith("[") && host.endsWith("]")
      ? host.slice(1, -1)
      : host;
  } catch {
    return null;
  }
}

function normalizeAllowedHostEntry(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0 || WILDCARD_HOSTS.has(trimmed)) {
    return null;
  }
  const candidate =
    !trimmed.startsWith("[") &&
    trimmed.includes(":") &&
    trimmed.indexOf(":") !== trimmed.lastIndexOf(":")
      ? `[${trimmed}]`
      : trimmed;
  const hostname = parseHostHeaderHostname(candidate);
  if (hostname === null || WILDCARD_HOSTS.has(hostname)) {
    return null;
  }
  return hostname;
}

export function buildAllowedHostnames(
  explicitHosts?: readonly string[],
): ReadonlySet<string> {
  const allowed = new Set<string>(["127.0.0.1", "localhost", "::1"]);

  const envHost = process.env["PARALLAX_HOST"];
  if (envHost) {
    const normalized = normalizeAllowedHostEntry(envHost);
    if (normalized) {
      allowed.add(normalized);
    }
  }

  const envAllowedHosts = process.env["PARALLAX_ALLOWED_HOSTS"];
  if (envAllowedHosts) {
    for (const part of envAllowedHosts.split(",")) {
      const normalized = normalizeAllowedHostEntry(part);
      if (normalized) {
        allowed.add(normalized);
      }
    }
  }

  if (explicitHosts) {
    for (const entry of explicitHosts) {
      const normalized = normalizeAllowedHostEntry(entry);
      if (normalized) {
        allowed.add(normalized);
      }
    }
  }

  return allowed;
}

export function isHostAllowed(
  req: Request,
  allowedHostnames: ReadonlySet<string>,
  requireHostHeader: boolean,
): boolean {
  const rawHostHeader = req.headers.get("host");
  if (rawHostHeader !== null) {
    const hostname = parseHostHeaderHostname(rawHostHeader);
    return hostname !== null && allowedHostnames.has(hostname);
  }

  if (requireHostHeader) {
    return false;
  }

  try {
    const fallbackHost = new URL(req.url).host;
    const hostname = parseHostHeaderHostname(fallbackHost);
    return hostname !== null && allowedHostnames.has(hostname);
  } catch {
    return false;
  }
}

export function buildErrorEnvelope(
  code: string,
  message: string,
  requestId: string,
): ApiErrorEnvelope {
  return v.parse(ApiErrorEnvelopeSchema, {
    error: { code, message, requestId },
    serverNowMs: Date.now(),
  });
}

export function isCrossOriginBlocked(req: Request): boolean {
  if (!MUTATING_METHODS.has(req.method.toUpperCase())) {
    return false;
  }

  const secFetchSite = req.headers.get("sec-fetch-site");
  if (secFetchSite === "cross-site") {
    return true;
  }

  const origin = req.headers.get("origin");
  if (origin !== null && origin.trim().length === 0) {
    return true;
  }
  const sourceHeader = origin !== null ? origin : req.headers.get("referer");
  if (!sourceHeader) {
    return false;
  }

  const host = req.headers.get("host");
  if (!host) {
    return true;
  }

  try {
    const parsedSource = new URL(sourceHeader);
    return parsedSource.host.toLowerCase() !== host.toLowerCase();
  } catch {
    return true;
  }
}

export function createRequestSecurityMiddleware(options: {
  readonly allowedHostnames: ReadonlySet<string>;
  readonly requireHostHeader: boolean;
  readonly isDraining: () => boolean;
}): MiddlewareHandler<AppEnv> {
  return async (c, next) => {
    const requestId = randomUUID();
    c.set("requestId", requestId);
    c.header("X-Request-Id", requestId);
    c.header("X-Content-Type-Options", "nosniff");

    if (options.isDraining()) {
      return c.json(
        buildErrorEnvelope(
          "SERVER_DRAINING",
          "Server is shutting down and not accepting new requests.",
          requestId,
        ),
        503,
      );
    }

    if (
      !isHostAllowed(
        c.req.raw,
        options.allowedHostnames,
        options.requireHostHeader,
      )
    ) {
      return c.json(
        buildErrorEnvelope(
          "FORBIDDEN_HOST",
          "Request Host header is not in the server allowlist.",
          requestId,
        ),
        403,
      );
    }

    if (isCrossOriginBlocked(c.req.raw)) {
      return c.json(
        buildErrorEnvelope(
          "FORBIDDEN_CROSS_ORIGIN",
          "Cross-origin state-changing requests are not permitted.",
          requestId,
        ),
        403,
      );
    }

    await next();
  };
}

// Node 22 / undici drops derived Request.signal abort forwarding once the parent
// Request is GC'd. Retain the drained pre-clone Request keyed weakly by the cloned
// Request whenever hono/body-limit replaces `c.req.raw` on chunked/no-CL POSTs.
const retainedBodyLimitParentRequests = new WeakMap<Request, Request>();

export function createApiBodyLimitMiddleware(): MiddlewareHandler<AppEnv> {
  const apiBodyLimit = bodyLimit({
    maxSize: MAX_JSON_BODY_BYTES,
    onError: () => {
      throw new AppError(
        413,
        "PAYLOAD_TOO_LARGE",
        "Request body exceeds the 2 MiB maximum size limit.",
      );
    },
  });

  return async (c, next) => {
    if (
      c.req.path === "/api/characters/import" ||
      c.req.path === "/api/lorebooks/import"
    ) {
      return next();
    }
    const originalRequest = c.req.raw;
    return apiBodyLimit(c, () => {
      if (c.req.raw !== originalRequest) {
        retainedBodyLimitParentRequests.set(c.req.raw, originalRequest);
      }
      return next();
    });
  };
}

export function createNotFoundResponse(c: Context<AppEnv>): Response {
  const requestId = c.get("requestId") ?? randomUUID();
  return c.json(
    buildErrorEnvelope(
      "NOT_FOUND",
      `Route ${c.req.method} ${c.req.path} was not found.`,
      requestId,
    ),
    404,
  );
}

export function createAppErrorResponse(
  err: Error,
  c: Context<AppEnv>,
  devMode: boolean,
): Response {
  const requestId = c.get("requestId") ?? randomUUID();
  if (err instanceof AppError) {
    return c.json(
      buildErrorEnvelope(err.code, err.message, requestId),
      err.status,
    );
  }
  if (err instanceof HTTPException && err.status >= 400 && err.status < 500) {
    const code =
      err.status === 400
        ? "VALIDATION_FAILED"
        : err.status === 413
          ? "PAYLOAD_TOO_LARGE"
          : "BAD_REQUEST";
    const message =
      err.status === 400
        ? "Malformed JSON request body."
        : err.message || "Invalid request.";
    return c.json(
      buildErrorEnvelope(code, message, requestId),
      err.status as ContentfulStatusCode,
    );
  }
  const status: ContentfulStatusCode = 500;
  const message = devMode
    ? err.message || "Unexpected server error"
    : "Internal server error";
  return c.json(
    buildErrorEnvelope("INTERNAL_ERROR", message, requestId),
    status,
  );
}
