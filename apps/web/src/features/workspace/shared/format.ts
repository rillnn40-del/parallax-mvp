/**
 * Shared integer and token display formatters (single source of truth).
 * Uses `en-US` thousands separators (`12,288`) paired with `tabular-nums`.
 */
export function formatInteger(value: number): string {
  if (!Number.isFinite(value)) {
    return "0";
  }
  return Math.round(value).toLocaleString("en-US");
}

export function formatTokenCount(value: number): string {
  return `${formatInteger(value)} Token`;
}
