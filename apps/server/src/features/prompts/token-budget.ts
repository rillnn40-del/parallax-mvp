import { type MessageNodeDto, estimateTokens } from "@parallax/shared";

export { estimateTokens };

const EMA_SAMPLE_WEIGHTS = [0.55, 0.3, 0.15] as const;
const MAX_CALIBRATION_CONFIDENCE = 0.85;
const CALIBRATION_MIN = 0.45;
const CALIBRATION_MAX = 1.8;
const SAMPLE_RATIO_MIN = 0.35;
const SAMPLE_RATIO_MAX = 2.2;

function normalizeModelId(raw: unknown): string | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Fixed tile budget helper for Vision image attachments.
 */
export function estimateImageTokens(
  imageCount: number,
  tokensPerImage = 768,
): number {
  if (!Number.isFinite(imageCount) || imageCount <= 0) {
    return 0;
  }
  const perImage =
    Number.isFinite(tokensPerImage) && tokensPerImage > 0
      ? Math.ceil(tokensPerImage)
      : 768;
  return Math.floor(imageCount) * perImage;
}

/**
 * Inspects up to the 3 most recent same-model assistant nodes in `ancestry` that
 * carry both a positive actual `metadata.promptTokens` and a same-basis positive
 * `metadata.estimatedPromptTokens`, computing a weighted EMA (`0.55 / 0.30 / 0.15`,
 * max confidence `0.85`) clamped to `[0.45, 1.8]`.
 *
 * - When `targetModelId` is provided, only assistant nodes with matching `modelId`
 *   are sampled (returns `1.0` immediately after switching to a new model).
 * - When `targetModelId` is omitted, anchors onto the newest valid assistant node's
 *   `modelId` (or `undefined` for legacy untagged rows) so cross-model turns never mix.
 */
export function computeCalibrationFactor(
  ancestry: readonly MessageNodeDto[],
  targetModelId?: string,
): number {
  const explicitTarget = normalizeModelId(targetModelId);
  let hasAnchoredTarget = explicitTarget !== undefined;
  let effectiveTarget = explicitTarget;

  const samples: Array<{ readonly ratio: number; readonly estimated: number }> = [];

  for (let i = ancestry.length - 1; i >= 0 && samples.length < EMA_SAMPLE_WEIGHTS.length; i -= 1) {
    const node = ancestry[i];
    if (!node || node.role !== "assistant") {
      continue;
    }
    const promptTokens = node.metadata.promptTokens;
    const estimated = node.metadata.estimatedPromptTokens;
    if (
      typeof promptTokens !== "number" ||
      !Number.isFinite(promptTokens) ||
      promptTokens <= 0 ||
      typeof estimated !== "number" ||
      !Number.isFinite(estimated) ||
      estimated <= 0
    ) {
      continue;
    }

    const nodeModelId = normalizeModelId(node.metadata.modelId);
    if (!hasAnchoredTarget) {
      effectiveTarget = nodeModelId;
      hasAnchoredTarget = true;
    } else if (nodeModelId !== effectiveTarget) {
      continue;
    }

    samples.push({
      ratio: clamp(promptTokens / estimated, SAMPLE_RATIO_MIN, SAMPLE_RATIO_MAX),
      estimated,
    });
  }

  if (samples.length === 0) {
    return 1.0;
  }

  let weightSum = 0;
  let ratioWeightedSum = 0;
  let estimatedWeightedSum = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const weight = EMA_SAMPLE_WEIGHTS[i]!;
    const sample = samples[i]!;
    weightSum += weight;
    ratioWeightedSum += sample.ratio * weight;
    estimatedWeightedSum += sample.estimated * weight;
  }

  const weightedRatio = ratioWeightedSum / weightSum;
  const weightedEstimated = estimatedWeightedSum / weightSum;
  const confidence = Math.min(
    MAX_CALIBRATION_CONFIDENCE,
    weightedEstimated / (weightedEstimated + 400),
  );
  const calibrated = clamp(
    1.0 + (weightedRatio - 1.0) * confidence,
    CALIBRATION_MIN,
    CALIBRATION_MAX,
  );
  return Math.round(calibrated * 1000) / 1000;
}

export interface TruncatedTextResult {
  readonly text: string;
  readonly tokens: number;
  readonly truncated: boolean;
}

function adjustSurrogateBoundary(text: string, index: number): number {
  if (index <= 0 || index >= text.length) {
    return index;
  }
  const prevCode = text.charCodeAt(index - 1);
  if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
    return index - 1;
  }
  return index;
}

/**
 * Deterministically truncates `text` via binary search on UTF-16 code-point
 * boundaries so `estimateTokens(result.text, calibrationFactor) <= maxTokens`.
 */
export function truncateTextToTokenBudget(
  text: string,
  maxTokens: number,
  calibrationFactor = 1.0,
): TruncatedTextResult {
  if (text.length === 0) {
    return { text: "", tokens: 0, truncated: false };
  }
  if (maxTokens <= 0) {
    return { text: "", tokens: 0, truncated: true };
  }

  const fullTokens = estimateTokens(text, calibrationFactor);
  if (fullTokens <= maxTokens) {
    return { text, tokens: fullTokens, truncated: false };
  }

  const ellipsis = "…";
  const useEllipsis = estimateTokens(ellipsis, calibrationFactor) < maxTokens;

  let lo = 0;
  let hi = text.length;
  let bestText = "";
  let bestTokens = 0;

  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    const safeEnd = adjustSurrogateBoundary(text, mid);
    const slice = text.slice(0, safeEnd).trimEnd();
    const candidate =
      slice.length > 0 && useEllipsis ? `${slice}${ellipsis}` : slice;
    const candidateTokens = estimateTokens(candidate, calibrationFactor);

    if (candidateTokens <= maxTokens) {
      if (candidate.length >= bestText.length) {
        bestText = candidate;
        bestTokens = candidateTokens;
      }
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  return { text: bestText, tokens: bestTokens, truncated: true };
}
