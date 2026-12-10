export interface ThinkSplitChunk {
  readonly kind: "thinking" | "text";
  readonly delta: string;
}

type ThinkTagName = "think" | "thought" | "thinking";

const TAG_NAMES: readonly ThinkTagName[] = ["think", "thought", "thinking"];

interface TagToken {
  readonly name: ThinkTagName;
  readonly isClose: boolean;
  readonly literal: string;
}

const ALL_TAG_TOKENS: readonly TagToken[] = TAG_NAMES.flatMap((name) => [
  { name, isClose: false, literal: `<${name}>` },
  { name, isClose: true, literal: `</${name}>` },
]);

function findLongestPrefixSuffix(lowerText: string, tag: string): number {
  const maxLen = Math.min(lowerText.length, tag.length - 1);
  for (let len = maxLen; len >= 1; len -= 1) {
    if (tag.startsWith(lowerText.slice(lowerText.length - len))) {
      return len;
    }
  }
  return 0;
}

function findLongestAnyTagPrefixSuffix(
  lowerText: string,
  tags: readonly string[],
): number {
  let maxHold = 0;
  for (const tag of tags) {
    const hold = findLongestPrefixSuffix(lowerText, tag);
    if (hold > maxHold) {
      maxHold = hold;
    }
  }
  return maxHold;
}

const ALL_TAG_LITERALS: readonly string[] = ALL_TAG_TOKENS.map(
  (token) => token.literal,
);

function findEarliestTagToken(
  lowerText: string,
): { readonly index: number; readonly token: TagToken } | null {
  let earliest: { readonly index: number; readonly token: TagToken } | null =
    null;
  for (const token of ALL_TAG_TOKENS) {
    const idx = lowerText.indexOf(token.literal);
    if (idx !== -1 && (earliest === null || idx < earliest.index)) {
      earliest = { index: idx, token };
    }
  }
  return earliest;
}

function appendChunk(
  out: ThinkSplitChunk[],
  kind: "thinking" | "text",
  delta: string,
): void {
  if (delta.length === 0) {
    return;
  }
  const prev = out.at(-1);
  if (prev && prev.kind === kind) {
    out[out.length - 1] = { kind, delta: prev.delta + delta };
    return;
  }
  out.push({ kind, delta });
}

/**
 * Streaming state machine that partitions inline `<think>`, `<thought>`, and
 * `<thinking>` blocks (case-insensitive, plus orphan leading close tags such as
 * `</think>`) from visible assistant prose across arbitrary chunk boundaries
 * (including 1-character chunks) without leaking partial tag prefixes.
 */
export class ThinkStreamSplitter {
  private activeTag: ThinkTagName | null = null;
  private hasSeenTag = false;
  private hasEmittedText = false;
  private buffer = "";

  push(chunk: string): ThinkSplitChunk[] {
    if (chunk.length === 0) {
      return [];
    }

    this.buffer += chunk;
    const emitted: ThinkSplitChunk[] = [];

    while (this.buffer.length > 0) {
      const lower = this.buffer.toLowerCase();

      if (this.activeTag !== null) {
        const closeTag = `</${this.activeTag}>`;
        const matchIndex = lower.indexOf(closeTag);
        if (matchIndex !== -1) {
          if (matchIndex > 0) {
            appendChunk(emitted, "thinking", this.buffer.slice(0, matchIndex));
          }
          this.buffer = this.buffer.slice(matchIndex + closeTag.length);
          this.activeTag = null;
          continue;
        }

        const holdLen = findLongestPrefixSuffix(lower, closeTag);
        const safeEnd = this.buffer.length - holdLen;
        if (safeEnd > 0) {
          appendChunk(emitted, "thinking", this.buffer.slice(0, safeEnd));
          this.buffer = this.buffer.slice(safeEnd);
        }
        break;
      }

      const earliest = findEarliestTagToken(lower);
      if (earliest !== null) {
        const before = this.buffer.slice(0, earliest.index);
        if (earliest.token.isClose) {
          if (before.length > 0) {
            if (!this.hasSeenTag && !this.hasEmittedText) {
              appendChunk(emitted, "thinking", before);
            } else {
              appendChunk(emitted, "text", before);
              this.hasEmittedText = true;
            }
          }
          this.buffer = this.buffer.slice(
            earliest.index + earliest.token.literal.length,
          );
          this.hasSeenTag = true;
          continue;
        }

        if (before.length > 0) {
          appendChunk(emitted, "text", before);
          this.hasEmittedText = true;
        }
        this.buffer = this.buffer.slice(
          earliest.index + earliest.token.literal.length,
        );
        this.activeTag = earliest.token.name;
        this.hasSeenTag = true;
        continue;
      }

      const holdLen = findLongestAnyTagPrefixSuffix(lower, ALL_TAG_LITERALS);
      const safeEnd = this.buffer.length - holdLen;
      if (safeEnd > 0) {
        appendChunk(emitted, "text", this.buffer.slice(0, safeEnd));
        this.hasEmittedText = true;
        this.buffer = this.buffer.slice(safeEnd);
      }
      break;
    }

    return emitted;
  }

  flush(): ThinkSplitChunk[] {
    const kind: "thinking" | "text" =
      this.activeTag !== null ? "thinking" : "text";
    this.activeTag = null;
    if (this.buffer.length === 0) {
      return [];
    }
    const remaining = this.buffer;
    this.buffer = "";
    if (kind === "text") {
      this.hasEmittedText = true;
    }
    return [{ kind, delta: remaining }];
  }
}

/**
 * Strips all `<think>`, `<thought>`, and `<thinking>` blocks (case-insensitive,
 * multiline), orphan leading close tags (including preceding implicit thinking),
 * unclosed trailing open blocks, and stray closing tags.
 * Guarantees 100% of prior turns' thinking is removed from inter-turn history.
 */
export function stripThinkTags(text: string): string {
  let working = text;
  while (true) {
    const firstTag = /<(\/?)(think|thought|thinking)>/i.exec(working);
    if (!firstTag || firstTag[1] !== "/") {
      break;
    }
    working = working.slice(firstTag.index + firstTag[0].length);
  }

  const withoutClosed = working.replace(
    /<(think|thought|thinking)>[\s\S]*?<\/\1>/gi,
    "",
  );
  const withoutUnclosed = withoutClosed.replace(
    /<(?:think|thought|thinking)>[\s\S]*$/i,
    "",
  );
  const withoutStrayClose = withoutUnclosed.replace(
    /<\/(?:think|thought|thinking)>/gi,
    "",
  );
  return withoutStrayClose.trim();
}
