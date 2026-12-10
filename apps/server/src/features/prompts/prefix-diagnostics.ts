import { createHash } from "node:crypto";
import type {
  WirePrefixDiagnostics,
  WirePrefixSnapshotSummary,
} from "@parallax/shared";

export const MAX_TRACKED_SESSIONS = 64;
export const MAX_STORED_PREFIX_CHARS = 65_536;
const DIFF_EXCERPT_BEFORE_CHARS = 24;
const DIFF_EXCERPT_AFTER_CHARS = 56;
const DIFF_EXCERPT_MAX_CHARS = 120;

export type WirePrefixRecordMode = "turn" | "swipe" | "continue" | "impersonate";

export interface RecordWirePrefixInput {
  readonly prefixText: string;
  readonly mode: WirePrefixRecordMode;
  readonly providerId: string;
  readonly modelId: string;
  readonly recordedAtMs?: number;
  readonly redactSecret?: string;
}

interface StoredWirePrefixEntry {
  readonly summary: WirePrefixSnapshotSummary;
  readonly storedText: string;
}

interface SessionPrefixRing2 {
  previous: StoredWirePrefixEntry | null;
  latest: StoredWirePrefixEntry;
}

export interface WirePrefixDiagnosticsStore {
  record(sessionId: string, input: RecordWirePrefixInput): WirePrefixDiagnostics;
  inspect(sessionId: string): WirePrefixDiagnostics | null;
  delete(sessionId: string): void;
  size(): number;
}

export interface WirePrefixDiagnosticsStoreOptions {
  readonly maxSessions?: number;
  readonly maxStoredChars?: number;
}

export function computeWirePrefixHash(prefixText: string): string {
  return createHash("sha256").update(prefixText, "utf8").digest("hex");
}

function readMessageText(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const part of content) {
    if (
      part &&
      typeof part === "object" &&
      "type" in part &&
      (part as { type?: unknown }).type === "text" &&
      "text" in part &&
      typeof (part as { text?: unknown }).text === "string"
    ) {
      parts.push((part as { text: string }).text);
    }
  }
  return parts.join("");
}

/**
 * Extracts the leading cache-anchored system prefix emitted onto the wire by
 * `buildAgentInput`. Returns an empty string when no leading system message exists.
 */
export function extractWireStaticPrefix(
  messages: ReadonlyArray<{ readonly role: string; readonly content: unknown }>,
): string {
  const parts: string[] = [];
  for (const message of messages) {
    if (message.role !== "system") {
      break;
    }
    const text = readMessageText(message.content);
    if (text.length > 0) {
      parts.push(text);
    }
  }
  return parts.join("\n\n");
}

function redactDiagnosticSecrets(raw: string, extraSecret?: string): string {
  let text = raw;
  const trimmedSecret = extraSecret?.trim() ?? "";
  if (trimmedSecret.length >= 4) {
    text = text.split(trimmedSecret).join("[REDACTED]");
    const encoded = encodeURIComponent(trimmedSecret);
    if (encoded !== trimmedSecret) {
      text = text.split(encoded).join("[REDACTED]");
    }
  }
  return text
    .replace(/(https?:\/\/)[^/\s@]+:[^/\s@]+@/gi, "$1[REDACTED]@")
    .replace(
      /\b((?:Proxy-)?Authorization)\s*[:=]\s*(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]+/gi,
      "$1: $2 [REDACTED]",
    )
    .replace(
      /\b(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{8,}/gi,
      "$1 [REDACTED]",
    )
    .replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]")
    .replace(/\bAIza[A-Za-z0-9_-]{12,}\b/g, "[REDACTED]")
    .replace(
      /([?&](?:api[_-]?key|key|access[_-]?token|token|client[_-]?secret|secret)=)[^&\s]+/gi,
      "$1[REDACTED]",
    )
    .replace(
      /(["']?(?:x-(?:goog-)?api-key|api[_-]?key|apikey|(?:proxy-)?authorization|access[_-]?token|client[_-]?secret)["']?\s*[:=]\s*["']?)[^\s,;}"']+/gi,
      "$1[REDACTED]",
    );
}

export function redactDiagnosticText(
  raw: string,
  extraSecret?: string,
): string {
  return redactDiagnosticSecrets(raw, extraSecret).replace(/[\r\n\t]+/g, " ");
}

function sliceDiffExcerpt(text: string, offset: number): string {
  const safeOffset = Math.max(0, Math.min(text.length, offset));
  const start = Math.max(0, safeOffset - DIFF_EXCERPT_BEFORE_CHARS);
  const end = Math.min(text.length, safeOffset + DIFF_EXCERPT_AFTER_CHARS);
  const prefix = start > 0 ? "…" : "";
  const suffix = end < text.length ? "…" : "";
  const snippet = text.slice(start, end).replace(/[\r\n\t]+/g, " ");
  const combined = `${prefix}${snippet}${suffix}`;
  if (combined.length > DIFF_EXCERPT_MAX_CHARS) {
    return `${combined.slice(0, DIFF_EXCERPT_MAX_CHARS - 1)}…`;
  }
  return combined;
}

function buildDiagnostics(ring: SessionPrefixRing2): WirePrefixDiagnostics {
  const { previous, latest } = ring;
  if (!previous) {
    return {
      latest: latest.summary,
      previous: null,
      matched: null,
      firstDiffOffset: null,
      previousExcerpt: null,
      latestExcerpt: null,
      comparisonTruncated: false,
    };
  }
  if (previous.summary.hash === latest.summary.hash) {
    return {
      latest: latest.summary,
      previous: previous.summary,
      matched: true,
      firstDiffOffset: null,
      previousExcerpt: null,
      latestExcerpt: null,
      comparisonTruncated: false,
    };
  }

  const prevText = previous.storedText;
  const nextText = latest.storedText;
  const minLen = Math.min(prevText.length, nextText.length);
  let diffOffset = minLen;
  for (let i = 0; i < minLen; i += 1) {
    if (prevText.charCodeAt(i) !== nextText.charCodeAt(i)) {
      diffOffset = i;
      break;
    }
  }
  const identicalAfterRedaction =
    diffOffset === minLen && prevText.length === nextText.length;
  const comparisonTruncated =
    identicalAfterRedaction &&
    (previous.summary.truncated || latest.summary.truncated);

  return {
    latest: latest.summary,
    previous: previous.summary,
    matched: false,
    firstDiffOffset: identicalAfterRedaction ? null : diffOffset,
    previousExcerpt: identicalAfterRedaction
      ? null
      : sliceDiffExcerpt(prevText, diffOffset),
    latestExcerpt: identicalAfterRedaction
      ? null
      : sliceDiffExcerpt(nextText, diffOffset),
    comparisonTruncated,
  };
}

/**
 * Bounded process-local LRU ring buffer (`maxSessions = 64`, 2 turns/session)
 * tracking wire static system prefix hashes and sanitized first-divergence diffs.
 * Plaintext prefixes live strictly in memory and are never persisted to SQLite.
 */
export function createWirePrefixDiagnosticsStore(
  options: WirePrefixDiagnosticsStoreOptions = {},
): WirePrefixDiagnosticsStore {
  const maxSessions = Math.max(
    1,
    Math.floor(options.maxSessions ?? MAX_TRACKED_SESSIONS),
  );
  const maxStoredChars = Math.max(
    128,
    Math.floor(options.maxStoredChars ?? MAX_STORED_PREFIX_CHARS),
  );
  const bySession = new Map<string, SessionPrefixRing2>();

  return {
    record(sessionId, input) {
      const hash = computeWirePrefixHash(input.prefixText);
      const redacted = redactDiagnosticSecrets(
        input.prefixText,
        input.redactSecret,
      );
      const truncated = redacted.length > maxStoredChars;
      const entry: StoredWirePrefixEntry = {
        summary: {
          hash,
          charLength: input.prefixText.length,
          truncated,
          recordedAtMs: input.recordedAtMs ?? Date.now(),
          mode: input.mode,
          modelId: input.modelId,
          providerId: input.providerId,
        },
        storedText: truncated ? redacted.slice(0, maxStoredChars) : redacted,
      };
      const existing = bySession.get(sessionId);
      const nextRing: SessionPrefixRing2 = existing
        ? { previous: existing.latest, latest: entry }
        : { previous: null, latest: entry };
      bySession.delete(sessionId);
      bySession.set(sessionId, nextRing);
      while (bySession.size > maxSessions) {
        const oldestKey = bySession.keys().next().value;
        if (oldestKey === undefined) {
          break;
        }
        bySession.delete(oldestKey);
      }
      return buildDiagnostics(nextRing);
    },

    inspect(sessionId) {
      const existing = bySession.get(sessionId);
      return existing ? buildDiagnostics(existing) : null;
    },

    delete(sessionId) {
      bySession.delete(sessionId);
    },

    size() {
      return bySession.size;
    },
  };
}
