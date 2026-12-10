const CJK_WEIGHT = 0.8;
const ASCII_WEIGHT = 0.28;
const OTHER_UNICODE_WEIGHT = 0.65;
const SAFETY_MARGIN = 1.08;

const ESTIMATE_FACTOR_MIN = 0.4;
const ESTIMATE_FACTOR_MAX = 2.5;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function isCjkOrEastAsian(codePoint: number): boolean {
  return (
    (codePoint >= 0x4e00 && codePoint <= 0x9fff) || // CJK Unified Ideographs
    (codePoint >= 0x3400 && codePoint <= 0x4dbf) || // CJK Unified Ideographs Ext A
    (codePoint >= 0x3000 && codePoint <= 0x303f) || // CJK Symbols and Punctuation
    (codePoint >= 0xff00 && codePoint <= 0xffef) || // Halfwidth and Fullwidth Forms
    (codePoint >= 0x3040 && codePoint <= 0x30ff) || // Hiragana and Katakana
    (codePoint >= 0xac00 && codePoint <= 0xd7af) || // Hangul Syllables
    (codePoint >= 0x20000 && codePoint <= 0x2fa1f) // CJK Extensions B+ & Compatibility
  );
}

/**
 * Zero-WASM Unicode-script CJK-aware token estimator with an 8% safety margin.
 */
export function estimateTokens(text: string, calibrationFactor = 1.0): number {
  if (text.length === 0) {
    return 0;
  }

  const safeFactor = Number.isFinite(calibrationFactor)
    ? clamp(calibrationFactor, ESTIMATE_FACTOR_MIN, ESTIMATE_FACTOR_MAX)
    : 1.0;

  let rawSum = 0;
  for (let i = 0; i < text.length; ) {
    const codePoint = text.codePointAt(i);
    if (codePoint === undefined) {
      break;
    }
    i += codePoint > 0xffff ? 2 : 1;

    if (codePoint <= 0x7f) {
      rawSum += ASCII_WEIGHT;
    } else if (isCjkOrEastAsian(codePoint)) {
      rawSum += CJK_WEIGHT;
    } else {
      rawSum += OTHER_UNICODE_WEIGHT;
    }
  }

  const scaled = Number((rawSum * SAFETY_MARGIN * safeFactor).toFixed(9));
  return Math.ceil(scaled);
}
