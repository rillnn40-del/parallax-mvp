import { randomBytes } from "node:crypto";

let lastTimestampMs = 0;
let sequenceCounter = 0;

/**
 * Generates a monotonically increasing, time-ordered entity identifier
 * (similar to ULID/UUIDv7 layout) suitable for keyset pagination and sorting.
 */
export function createId(prefix: string): string {
  const now = Date.now();
  if (now === lastTimestampMs) {
    sequenceCounter = (sequenceCounter + 1) & 0xffff;
  } else {
    lastTimestampMs = now;
    sequenceCounter = 0;
  }

  const timeHex = now.toString(16).padStart(12, "0");
  const seqHex = sequenceCounter.toString(16).padStart(4, "0");
  const randHex = randomBytes(6).toString("hex");
  return `${prefix}_${timeHex}${seqHex}${randHex}`;
}
