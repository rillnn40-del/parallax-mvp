export interface NumericDraftResult {
  readonly valid: boolean;
  readonly halfInput: boolean;
  readonly value: number;
}

export interface OptionalNumericDraftResult {
  readonly valid: boolean;
  readonly halfInput: boolean;
  readonly value: number | undefined;
}

export interface NullableNumericPatchResult {
  readonly valid: boolean;
  readonly halfInput: boolean;
  readonly value: number | null | undefined;
}

export interface FiniteNumberDraftOptions {
  readonly min?: number;
  readonly max?: number;
  readonly decimals?: number;
}

const HALF_INT_RE = /^[+-]?$/;
const HALF_FLOAT_RE = /^[+-]?(?:\d+\.|\.?)$/;

export function clampInteger(raw: number, min: number, max: number): number {
  const clamped = Math.min(max, Math.max(min, Math.round(raw)));
  return clamped === 0 ? 0 : clamped;
}

export function clampFiniteNumber(
  raw: number,
  min?: number,
  max?: number,
  decimals?: number,
): number {
  let next = raw;
  if (min !== undefined) {
    next = Math.max(min, next);
  }
  if (max !== undefined) {
    next = Math.min(max, next);
  }
  if (decimals !== undefined) {
    const factor = 10 ** decimals;
    next = Math.round(next * factor) / factor;
  }
  return next === 0 ? 0 : next;
}

export function parseIntegerDraft(
  draft: string,
  min: number,
  max: number,
  fallback: number,
): NumericDraftResult {
  const trimmed = draft.trim();
  if (trimmed.length === 0 || HALF_INT_RE.test(trimmed)) {
    return { valid: false, halfInput: true, value: fallback };
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return { valid: false, halfInput: false, value: fallback };
  }
  return {
    valid: true,
    halfInput: false,
    value: clampInteger(num, min, max),
  };
}

export function parseFiniteNumberDraft(
  draft: string,
  fallback: number,
  options?: FiniteNumberDraftOptions,
): NumericDraftResult {
  const trimmed = draft.trim();
  if (trimmed.length === 0 || HALF_FLOAT_RE.test(trimmed)) {
    return { valid: false, halfInput: true, value: fallback };
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return { valid: false, halfInput: false, value: fallback };
  }
  return {
    valid: true,
    halfInput: false,
    value: clampFiniteNumber(
      num,
      options?.min,
      options?.max,
      options?.decimals,
    ),
  };
}

export function parseOptionalNumberDraft(
  draft: string,
  options: {
    readonly min: number;
    readonly max: number;
    readonly integer: boolean;
    readonly decimals?: number;
  },
): OptionalNumericDraftResult {
  const trimmed = draft.trim();
  if (trimmed.length === 0) {
    return { valid: true, halfInput: false, value: undefined };
  }
  if (options.integer ? HALF_INT_RE.test(trimmed) : HALF_FLOAT_RE.test(trimmed)) {
    return { valid: false, halfInput: true, value: undefined };
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    return { valid: false, halfInput: false, value: undefined };
  }
  const value = options.integer
    ? clampInteger(parsed, options.min, options.max)
    : clampFiniteNumber(parsed, options.min, options.max, options.decimals);
  return { valid: true, halfInput: false, value };
}

/**
 * Converts a numeric draft string into a nullable PATCH payload value:
 * empty string maps to `null` so persisted sampling overrides can be cleared cleanly.
 */
export function parseNullableNumberPatch(
  draft: string,
  options: {
    readonly min: number;
    readonly max: number;
    readonly integer: boolean;
    readonly decimals?: number;
  },
): NullableNumericPatchResult {
  const trimmed = draft.trim();
  if (trimmed.length === 0) {
    return { valid: true, halfInput: false, value: null };
  }
  const res = parseOptionalNumberDraft(trimmed, options);
  if (!res.valid) {
    return { valid: false, halfInput: res.halfInput, value: undefined };
  }
  return { valid: true, halfInput: false, value: res.value ?? null };
}

export function parseCommaList(raw: string): string[] {
  const seen = new Set<string>();
  const items: string[] = [];
  for (const part of raw.split(/[,，]/)) {
    const cleaned = part.trim();
    if (cleaned.length > 0 && !seen.has(cleaned)) {
      seen.add(cleaned);
      items.push(cleaned);
    }
  }
  return items;
}
