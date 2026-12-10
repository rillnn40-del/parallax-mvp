import { randomUUID } from "node:crypto";
import { readFileSync, realpathSync, statSync } from "node:fs";
import { extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { Context, Hono, Schema } from "hono";
import { type AppEnv, buildErrorEnvelope } from "./security-middleware.ts";

export const EMBEDDED_CSP_HEADER =
  "default-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

const IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable";
const HTML_CACHE_CONTROL = "no-cache";

const MIME_BY_EXT: Readonly<Record<string, string>> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".gif": "image/gif",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
  ".wasm": "application/wasm",
  ".txt": "text/plain; charset=utf-8",
  ".map": "application/json; charset=utf-8",
};

function isPathWithinRoot(rootDir: string, candidatePath: string): boolean {
  const rel = relative(rootDir, candidatePath);
  if (rel === "") {
    return true;
  }
  return rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

function extractRawPathname(rawUrl: string): string | null {
  const schemeIdx = rawUrl.indexOf("://");
  let pathStart: number;
  if (schemeIdx !== -1) {
    pathStart = rawUrl.indexOf("/", schemeIdx + 3);
    if (pathStart === -1) {
      return "/";
    }
  } else if (rawUrl.startsWith("/")) {
    pathStart = 0;
  } else {
    return null;
  }

  let pathEnd = rawUrl.length;
  const queryIdx = rawUrl.indexOf("?", pathStart);
  if (queryIdx !== -1 && queryIdx < pathEnd) {
    pathEnd = queryIdx;
  }
  const hashIdx = rawUrl.indexOf("#", pathStart);
  if (hashIdx !== -1 && hashIdx < pathEnd) {
    pathEnd = hashIdx;
  }
  return rawUrl.slice(pathStart, pathEnd);
}

function parseSafePathSegments(rawUrl: string): readonly string[] | null {
  const rawPathname = extractRawPathname(rawUrl);
  if (rawPathname === null) {
    return null;
  }

  if (rawPathname.includes("\\") || rawPathname.includes("\0")) {
    return null;
  }

  const segments: string[] = [];
  for (const rawSegment of rawPathname.split("/")) {
    if (rawSegment.length === 0) {
      continue;
    }
    let decoded: string;
    try {
      decoded = decodeURIComponent(rawSegment);
    } catch {
      return null;
    }
    if (
      decoded.length === 0 ||
      decoded === "." ||
      decoded === ".." ||
      decoded.startsWith(".") ||
      decoded.includes("/") ||
      decoded.includes("\\") ||
      decoded.includes("\0")
    ) {
      return null;
    }
    segments.push(decoded);
  }

  return segments;
}

function readConfinedFile(
  realRootDir: string,
  candidatePath: string,
): Buffer | null {
  if (!isPathWithinRoot(realRootDir, candidatePath)) {
    return null;
  }
  try {
    const realTarget = realpathSync(candidatePath);
    if (!isPathWithinRoot(realRootDir, realTarget)) {
      return null;
    }
    const stat = statSync(realTarget);
    if (!stat.isFile()) {
      return null;
    }
    return readFileSync(realTarget);
  } catch {
    return null;
  }
}

export function hasStaticDistIndex(distDir: string): boolean {
  try {
    const indexPath = join(resolve(distDir), "index.html");
    return statSync(indexPath).isFile();
  } catch {
    return false;
  }
}

function sendNotFound<E extends AppEnv>(c: Context<E, "*">): Response {
  if (c.req.method === "HEAD") {
    return c.body(null, 404);
  }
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

function sendStaticFile<E extends AppEnv>(
  c: Context<E, "*">,
  bytes: Buffer,
  contentType: string,
  cacheControl: string,
): Response {
  c.header("Content-Type", contentType);
  c.header("Content-Length", String(bytes.byteLength));
  c.header("Cache-Control", cacheControl);
  c.header("Content-Security-Policy", EMBEDDED_CSP_HEADER);
  c.header("X-Content-Type-Options", "nosniff");
  c.header("Referrer-Policy", "no-referrer");
  if (c.req.method === "HEAD") {
    return c.body(null, 200);
  }
  return c.body(new Uint8Array(bytes), 200);
}

/**
 * Registers embedded single-port static asset & SPA fallback hosting onto an existing Hono
 * instance without widening its static `AppType` RPC schema.
 */
export function registerStaticHosting<
  E extends AppEnv,
  S extends Schema,
  BasePath extends string,
>(app: Hono<E, S, BasePath>, staticDistDir: string): void {
  const resolvedDistDir = resolve(staticDistDir);
  let realDistDir = resolvedDistDir;
  try {
    realDistDir = realpathSync(resolvedDistDir);
  } catch {
    // Missing dist directory degrades cleanly to 404 per request.
  }

  const indexPath = resolve(realDistDir, "index.html");

  app.on(["GET", "HEAD"], "*", (c) => {
    const segments = parseSafePathSegments(c.req.raw.url);
    if (segments === null) {
      return sendNotFound(c);
    }

    // Never fall back unmatched /api or /api/* routes to SPA index.html
    if (
      segments[0] === "api" ||
      c.req.path === "/api" ||
      c.req.path.startsWith("/api/")
    ) {
      return sendNotFound(c);
    }

    if (segments.length === 0) {
      const indexBytes = readConfinedFile(realDistDir, indexPath);
      if (!indexBytes) {
        return sendNotFound(c);
      }
      return sendStaticFile(
        c,
        indexBytes,
        "text/html; charset=utf-8",
        HTML_CACHE_CONTROL,
      );
    }

    const candidatePath = resolve(realDistDir, ...segments);
    const fileBytes = readConfinedFile(realDistDir, candidatePath);
    const lastSegment = segments[segments.length - 1] ?? "";
    const ext = extname(lastSegment).toLowerCase();

    if (fileBytes !== null) {
      const contentType = MIME_BY_EXT[ext] ?? "application/octet-stream";
      const cacheControl =
        segments[0] === "assets" ? IMMUTABLE_CACHE_CONTROL : HTML_CACHE_CONTROL;
      return sendStaticFile(c, fileBytes, contentType, cacheControl);
    }

    // Missing static assets (anything under /assets/* or any path with an extension) must 404
    if (segments[0] === "assets" || ext.length > 0) {
      return sendNotFound(c);
    }

    // Extensionless client SPA paths (e.g. /app) fall back to index.html with strict CSP
    const indexBytes = readConfinedFile(realDistDir, indexPath);
    if (!indexBytes) {
      return sendNotFound(c);
    }
    return sendStaticFile(
      c,
      indexBytes,
      "text/html; charset=utf-8",
      HTML_CACHE_CONTROL,
    );
  });
}
