import { jsonrepair } from "jsonrepair";
import * as v from "valibot";
import { stripThinkTags } from "./think-splitter.ts";

export type JsonDecodeFailureReason =
  | "truncated_length"
  | "unbalanced_json"
  | "empty_output"
  | "missing_json_object"
  | "invalid_json"
  | "schema_mismatch";

export type JsonDecodeResult<T> =
  | {
      readonly ok: true;
      readonly value: T;
      readonly repaired: boolean;
    }
  | {
      readonly ok: false;
      readonly reason: JsonDecodeFailureReason;
      readonly repaired: boolean;
      readonly validationPath?: string;
    };

export interface DecodeStructuredJsonOptions<
  TSchema extends v.BaseSchema<unknown, unknown, v.BaseIssue<unknown>>,
> {
  readonly raw: string;
  readonly stopReason?: string;
  readonly schema: TSchema;
  readonly repairJson?: (text: string) => string;
}

const MAX_JSON_CANDIDATES = 16;
const SAFE_VALIDATION_KEY_RE = /^[a-zA-Z0-9_-]{1,64}$/;

/**
 * Checks whether an unclosed `{` begins like a JSON/JSON5 object literal whose
 * first key is quoted (`"` or `'`), skipping leading whitespace and JS comments.
 * Leaves stray prose braces such as `Note { draft: {"k": 1}` untouched.
 */
function startsLikeDirectJsonObject(text: string): boolean {
  if (!text.startsWith("{")) {
    return false;
  }
  let i = 1;
  while (i < text.length) {
    const ch = text[i]!;
    const next = i + 1 < text.length ? text[i + 1] : "";
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      i += 1;
      continue;
    }
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < text.length && text[i] !== "\n" && text[i] !== "\r") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i + 1 < text.length && !(text[i] === "*" && text[i + 1] === "/")) {
        i += 1;
      }
      i += 2;
      continue;
    }
    return ch === '"' || ch === "'";
  }
  return false;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function scanBalancedObjectFrom(
  text: string,
  start: number,
): { readonly slice: string; readonly endIndex: number } | null {
  if (start < 0 || start >= text.length || text[start] !== "{") {
    return null;
  }

  let depth = 0;
  let inString = false;
  let escaped = false;
  let inLineComment = false;
  let inBlockComment = false;

  for (let i = start; i < text.length; i += 1) {
    const ch = text[i]!;
    const next = i + 1 < text.length ? text[i + 1] : "";

    if (inLineComment) {
      if (ch === "\n" || ch === "\r") {
        inLineComment = false;
      }
      continue;
    }

    if (inBlockComment) {
      if (ch === "*" && next === "/") {
        inBlockComment = false;
        i += 1;
      }
      continue;
    }

    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }

    if (ch === "/" && next === "/") {
      inLineComment = true;
      i += 1;
      continue;
    }

    if (ch === "/" && next === "*") {
      inBlockComment = true;
      i += 1;
      continue;
    }

    if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return { slice: text.slice(start, i + 1), endIndex: i };
      }
    }
  }

  return null;
}

/**
 * Extracts the first structurally balanced `{...}` object using raw `{`/`}` and
 * `[`/`]` parity (ignoring JS-style comments while preserving `://` URLs) when
 * string scanning drifted (e.g. an odd unescaped `"` inside a complete value).
 * Rejects truncated outputs and trims trailing prose after the outer `}`.
 */
function extractClosedStructuralObject(candidate: string): string | null {
  const trimmed = candidate.trimStart();
  if (!trimmed.startsWith("{")) {
    return null;
  }

  let braceDepth = 0;
  let bracketDepth = 0;
  let inLineComment = false;
  let inBlockComment = false;
  let escaped = false;

  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i]!;
    const prev = i > 0 ? trimmed[i - 1] : "";
    const next = i + 1 < trimmed.length ? trimmed[i + 1] : "";

    if (inLineComment) {
      if (ch === "\n" || ch === "\r") {
        inLineComment = false;
      }
      continue;
    }
    if (inBlockComment) {
      if (ch === "*" && next === "/") {
        inBlockComment = false;
        i += 1;
      }
      continue;
    }
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === "\\") {
      escaped = true;
      continue;
    }
    if (ch === "/" && next === "/" && prev !== ":" && prev !== "/") {
      inLineComment = true;
      i += 1;
      continue;
    }
    if (ch === "/" && next === "*") {
      inBlockComment = true;
      i += 1;
      continue;
    }
    if (ch === "{") {
      braceDepth += 1;
    } else if (ch === "}") {
      braceDepth -= 1;
      if (braceDepth < 0) {
        return null;
      }
      if (braceDepth === 0) {
        return bracketDepth === 0 ? trimmed.slice(0, i + 1) : null;
      }
    } else if (ch === "[") {
      bracketDepth += 1;
    } else if (ch === "]") {
      bracketDepth -= 1;
      if (bracketDepth < 0) {
        return null;
      }
    }
  }

  return null;
}

function collectFenceBodies(cleaned: string): string[] {
  const bodies: string[] = [];
  const fenceRe = /```(?:json)?\s*([\s\S]*?)```/gi;
  let match: RegExpExecArray | null = fenceRe.exec(cleaned);
  while (match !== null) {
    const body = match[1]?.trim();
    if (body && body.length > 0) {
      bodies.push(body);
    }
    match = fenceRe.exec(cleaned);
  }
  return bodies;
}

function stripLeadingUnclosedFence(cleaned: string): string {
  return cleaned.replace(/^```(?:json)?\s*/i, "").replace(/```\s*$/, "").trim();
}

interface CandidateScanStats {
  readonly sawAnyOpenBrace: boolean;
  readonly sawUnclosedDirectObject: boolean;
}

function collectObjectCandidates(
  source: string,
  out: string[],
): CandidateScanStats {
  let sawAnyOpenBrace = false;
  let sawUnclosedDirectObject = false;
  let pos = 0;

  while (pos < source.length && out.length < MAX_JSON_CANDIDATES) {
    const open = source.indexOf("{", pos);
    if (open === -1) {
      break;
    }
    sawAnyOpenBrace = true;

    const balanced = scanBalancedObjectFrom(source, open);
    if (balanced !== null) {
      out.push(balanced.slice);
      pos = balanced.endIndex + 1;
      continue;
    }

    const tail = source.slice(open);
    const closed = extractClosedStructuralObject(tail);
    if (closed !== null) {
      out.push(closed);
      break;
    }

    // If this unclosed `{` already looks like a JSON object literal (e.g. truncated
    // output whose finish_reason was still "stop"), stop immediately instead of
    // descending into nested child `{...}` entries inside a truncated array.
    if (startsLikeDirectJsonObject(tail)) {
      sawUnclosedDirectObject = true;
      break;
    }

    // Otherwise skip stray prose brace (e.g. `Note { draft: {"worldTick": ...}`)
    pos = open + 1;
  }

  return { sawAnyOpenBrace, sawUnclosedDirectObject };
}

/**
 * Strips `<think>`/`<thought>` blocks, inspects fenced code blocks first,
 * and returns the first string/comment-aware balanced `{ ... }` slice.
 */
export function extractBalancedJsonObject(raw: string): string | null {
  const cleaned = stripThinkTags(raw).trim();
  if (cleaned.length === 0) {
    return null;
  }

  for (const body of collectFenceBodies(cleaned)) {
    const open = body.indexOf("{");
    if (open !== -1) {
      const balanced = scanBalancedObjectFrom(body, open);
      if (balanced !== null) {
        return balanced.slice;
      }
    }
  }

  const unfenced = stripLeadingUnclosedFence(cleaned);
  const open = unfenced.indexOf("{");
  if (open === -1) {
    return null;
  }
  return scanBalancedObjectFrom(unfenced, open)?.slice ?? null;
}

function formatFirstValidationPath(
  issues: readonly [v.BaseIssue<unknown>, ...v.BaseIssue<unknown>[]],
): string | undefined {
  const first = issues[0];
  if (!first.path || first.path.length === 0) {
    return undefined;
  }
  const segments: string[] = [];
  for (const item of first.path) {
    if (typeof item.key === "number" && Number.isFinite(item.key)) {
      segments.push(String(item.key));
    } else if (typeof item.key === "string") {
      segments.push(
        SAFE_VALIDATION_KEY_RE.test(item.key) ? item.key : "[key]",
      );
    }
  }
  return segments.length > 0 ? segments.join(".") : undefined;
}

/**
 * Decodes and validates a structured JSON object returned by an auxiliary LLM call.
 * - Never attempts `jsonrepair` when `stopReason === "length"`.
 * - Never repairs unclosed/truncated JSON objects even when an upstream falsely
 *   reports `stopReason === "stop"` (prevents silently persisting partial state).
 * - Never includes raw prose, secrets, or unvalidated record keys in metadata.
 */
export function decodeStructuredJsonObject<
  TSchema extends v.BaseSchema<unknown, unknown, v.BaseIssue<unknown>>,
>(
  options: DecodeStructuredJsonOptions<TSchema>,
): JsonDecodeResult<v.InferOutput<TSchema>> {
  if (options.stopReason === "length") {
    return { ok: false, reason: "truncated_length", repaired: false };
  }

  const cleaned = stripThinkTags(options.raw).trim();
  if (cleaned.length === 0) {
    return { ok: false, reason: "empty_output", repaired: false };
  }

  const candidates: string[] = [];
  const seen = new Set<string>();
  let sawAnyOpenBrace = false;

  const pushFromSource = (source: string): CandidateScanStats => {
    const batch: string[] = [];
    const stats = collectObjectCandidates(source, batch);
    if (stats.sawAnyOpenBrace) {
      sawAnyOpenBrace = true;
    }
    for (const item of batch) {
      if (!seen.has(item) && candidates.length < MAX_JSON_CANDIDATES) {
        seen.add(item);
        candidates.push(item);
      }
    }
    return stats;
  };

  let sawFenceUnclosedDirect = false;
  for (const body of collectFenceBodies(cleaned)) {
    if (pushFromSource(body).sawUnclosedDirectObject) {
      sawFenceUnclosedDirect = true;
    }
  }
  if (candidates.length === 0 && sawFenceUnclosedDirect) {
    return { ok: false, reason: "unbalanced_json", repaired: false };
  }
  pushFromSource(stripLeadingUnclosedFence(cleaned));

  if (!sawAnyOpenBrace) {
    return { ok: false, reason: "missing_json_object", repaired: false };
  }
  if (candidates.length === 0) {
    return { ok: false, reason: "unbalanced_json", repaired: false };
  }

  const repairFn = options.repairJson ?? jsonrepair;
  let firstRepairedSuccess:
    | { readonly value: v.InferOutput<TSchema>; readonly repaired: true }
    | null = null;
  let firstSchemaMismatch: {
    readonly repaired: boolean;
    readonly validationPath?: string;
  } | null = null;

  for (const candidate of candidates) {
    let parsedUnknown: unknown;
    let repaired = false;
    try {
      parsedUnknown = JSON.parse(candidate);
    } catch {
      try {
        const repairedText = repairFn(candidate);
        parsedUnknown = JSON.parse(repairedText);
        repaired = true;
      } catch {
        continue;
      }
    }

    if (!isPlainRecord(parsedUnknown)) {
      continue;
    }

    const validated = v.safeParse(options.schema, parsedUnknown);
    if (!validated.success) {
      if (firstSchemaMismatch === null) {
        const validationPath = formatFirstValidationPath(validated.issues);
        firstSchemaMismatch = {
          repaired,
          ...(validationPath !== undefined ? { validationPath } : {}),
        };
      }
      continue;
    }

    if (!repaired) {
      return {
        ok: true,
        value: validated.output,
        repaired: false,
      };
    }
    firstRepairedSuccess ??= {
      value: validated.output,
      repaired: true,
    };
  }

  if (firstRepairedSuccess !== null) {
    return {
      ok: true,
      value: firstRepairedSuccess.value,
      repaired: true,
    };
  }

  if (firstSchemaMismatch !== null) {
    return {
      ok: false,
      reason: "schema_mismatch",
      repaired: firstSchemaMismatch.repaired,
      ...(firstSchemaMismatch.validationPath !== undefined
        ? { validationPath: firstSchemaMismatch.validationPath }
        : {}),
    };
  }

  return { ok: false, reason: "invalid_json", repaired: false };
}
