import {
  type LorebookDto,
  type LorebookEntryDto,
  expandNameMacros,
} from "@parallax/shared";
import { expandMacros } from "../prompts/macros.ts";
import { truncateTextToTokenBudget } from "../prompts/token-budget.ts";

export const MAX_LOREBOOK_CATALOG_ENTRIES = 60;
export const MAX_LOREBOOK_ENTRY_TOKENS = 600;
export const MAX_LOREBOOK_FULL_ENTRY_TOKENS = 2_800;
export const LOREBOOK_SNIPPET_MAX_CHARS = 120;
export const MAX_CATALOG_KEYS_PER_ENTRY = 8;
export const MAX_CATALOG_LINE_CHARS = 140;

const RESERVED_ALIAS_KEY_SLOTS = 2;
const ASCII_KEY_RE = /^[\x20-\x7e]+$/;
const KANA_KEY_RE = /[\p{Script=Hiragana}\p{Script=Katakana}]/u;
const ASCII_TOKEN_RE = /[a-z0-9]{2,}/g;
const CJK_RUN_RE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2,}/gu;

export interface LorebookCatalogRow {
  readonly id: string;
  readonly lorebookId: string;
  readonly bookName: string;
  readonly title: string;
  readonly keys: readonly string[];
}

export interface BuildLorebookCatalogOptions {
  readonly excludeIds?: ReadonlySet<string> | readonly string[];
  readonly mutedIds?: ReadonlySet<string> | readonly string[];
  readonly maxEntries?: number;
  readonly focusQuery?: string;
  readonly charName?: string;
  readonly userName?: string;
}

export interface LorebookIndexCatalog {
  readonly entries: readonly LorebookCatalogRow[];
  readonly totalEligibleCount: number;
  readonly text: string;
}

export interface GetLorebookEntryOptions {
  readonly mutedIds?: ReadonlySet<string> | readonly string[];
  readonly maxEntryTokens?: number;
  readonly charOffset?: number;
  readonly charName?: string;
  readonly userName?: string;
  readonly seedPrefix?: string;
  readonly calibrationFactor?: number;
}

export interface LorebookEntryDetail {
  readonly id: string;
  readonly lorebookId: string;
  readonly bookName: string;
  readonly title: string;
  readonly keys: readonly string[];
  readonly content: string;
  readonly snippet120: string;
  readonly truncated: boolean;
  readonly tokens: number;
  readonly totalChars?: number;
  readonly sliceStart?: number;
  readonly sliceEnd?: number;
  readonly nextCharOffset?: number | null;
}

function toIdSet(
  input: ReadonlySet<string> | readonly string[] | undefined,
): ReadonlySet<string> {
  if (!input) {
    return new Set();
  }
  return input instanceof Set ? input : new Set(input);
}

function collapseInline(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

export function truncateCodePoints(text: string, maxChars: number): string {
  const trimmed = text.trim();
  if (maxChars <= 0 || trimmed.length === 0) {
    return "";
  }
  const chars = Array.from(trimmed);
  if (chars.length <= maxChars) {
    return trimmed;
  }
  if (maxChars === 1) {
    return "…";
  }
  return `${chars.slice(0, maxChars - 1).join("").trimEnd()}…`;
}

function selectCatalogKeys(
  rawKeys: readonly string[],
  charName: string,
  userName: string,
  maxKeys = MAX_CATALOG_KEYS_PER_ENTRY,
): string[] {
  const deduped: string[] = [];
  const seen = new Set<string>();
  for (const raw of rawKeys) {
    const clean = collapseInline(expandNameMacros(raw, charName, userName));
    if (clean.length === 0) {
      continue;
    }
    const norm = clean.normalize("NFKC").toLowerCase();
    if (seen.has(norm)) {
      continue;
    }
    seen.add(norm);
    deduped.push(clean);
  }
  if (deduped.length <= maxKeys) {
    return deduped;
  }
  const primaryCount = Math.max(0, maxKeys - RESERVED_ALIAS_KEY_SLOTS);
  const chosen = deduped.slice(0, primaryCount);
  const chosenSet = new Set(chosen);
  for (const key of deduped.slice(primaryCount)) {
    if (chosen.length >= maxKeys) {
      break;
    }
    if (ASCII_KEY_RE.test(key) || KANA_KEY_RE.test(key)) {
      chosen.push(key);
      chosenSet.add(key);
    }
  }
  for (const key of deduped) {
    if (chosen.length >= maxKeys) {
      break;
    }
    if (!chosenSet.has(key)) {
      chosen.push(key);
    }
  }
  return chosen;
}

/**
 * Lightweight deterministic lexical relevance score for out-of-window past-turn
 * search and overflowing catalog ordering.
 */
export function scorePlainTextRelevance(text: string, query: string): number {
  const normText = collapseInline(text.normalize("NFKC").toLowerCase());
  const normQuery = collapseInline(query.normalize("NFKC").toLowerCase());
  if (normText.length === 0 || normQuery.length === 0) {
    return 0;
  }
  let score = normText.includes(normQuery) ? 10 : 0;
  const asciiTerms = new Set(normQuery.match(ASCII_TOKEN_RE) ?? []);
  for (const term of asciiTerms) {
    if (normText.includes(term)) {
      score += 3;
    }
  }
  const cjkRuns = new Set(normQuery.match(CJK_RUN_RE) ?? []);
  const bigrams = new Set<string>();
  for (const run of cjkRuns) {
    if (normText.includes(run)) {
      score += 3;
    }
    const chars = Array.from(run);
    for (let i = 0; i < chars.length - 1; i += 1) {
      bigrams.add(`${chars[i]!}${chars[i + 1]!}`);
    }
  }
  if (bigrams.size > 0) {
    let matched = 0;
    for (const bg of bigrams) {
      if (normText.includes(bg)) {
        matched += 1;
      }
    }
    score += (matched / bigrams.size) * 2;
  }
  return score;
}

/** Expands ST macros deterministically and fits a single lorebook entry to a token ceiling. */
export function expandLorebookEntryDetail(
  book: LorebookDto,
  entry: LorebookEntryDto,
  options: GetLorebookEntryOptions = {},
): LorebookEntryDetail {
  const charName = options.charName?.trim() || "Assistant";
  const userName = options.userName?.trim() || "User";
  const seedPrefix = options.seedPrefix ?? "archivist";
  const calibrationFactor = options.calibrationFactor ?? 1.0;
  const maxEntryTokens = options.maxEntryTokens ?? MAX_LOREBOOK_ENTRY_TOKENS;

  const rawTitle = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
  const title = collapseInline(
    expandMacros(rawTitle, {
      charName,
      userName,
      seed: `${seedPrefix}:lore:${entry.id}:name`,
    }),
  );
  const expandedBody = expandMacros(entry.content.trim(), {
    charName,
    userName,
    seed: `${seedPrefix}:lore:${entry.id}:body`,
  }).trim();
  const bodyChars = Array.from(expandedBody);
  const totalChars = bodyChars.length;
  const rawOffset = options.charOffset ?? 0;
  const sliceStart =
    Number.isFinite(rawOffset) && rawOffset > 0
      ? Math.min(totalChars, Math.floor(rawOffset))
      : 0;
  const remainingBody =
    sliceStart === 0
      ? expandedBody
      : sliceStart >= totalChars
        ? ""
        : bodyChars.slice(sliceStart).join("");
  const fitted = truncateTextToTokenBudget(
    remainingBody,
    maxEntryTokens,
    calibrationFactor,
  );
  const emittedBaseText =
    fitted.truncated && fitted.text.endsWith("…")
      ? fitted.text.slice(0, -1)
      : fitted.text;
  const emittedChars = Array.from(emittedBaseText).length;
  const sliceEnd = fitted.truncated
    ? Math.min(totalChars, sliceStart + Math.max(1, emittedChars))
    : totalChars;
  const nextCharOffset = fitted.truncated && sliceEnd < totalChars ? sliceEnd : null;
  const keys = selectCatalogKeys(
    entry.keys,
    charName,
    userName,
    MAX_CATALOG_KEYS_PER_ENTRY,
  );
  return {
    id: entry.id,
    lorebookId: book.id,
    bookName: book.name,
    title: title || entry.id,
    keys,
    content: fitted.text,
    snippet120: truncateCodePoints(
      collapseInline(fitted.text),
      LOREBOOK_SNIPPET_MAX_CHARS,
    ),
    truncated: fitted.truncated,
    tokens: fitted.tokens,
    totalChars,
    sliceStart,
    sliceEnd,
    nextCharOffset,
  };
}

/** Builds the compact unshown lorebook directory (`<= 60` rows) for deep lookup. */
export function buildLorebookIndexCatalog(
  books: readonly LorebookDto[],
  options: BuildLorebookCatalogOptions = {},
): LorebookIndexCatalog {
  const excludeSet = toIdSet(options.excludeIds);
  const mutedSet = toIdSet(options.mutedIds);
  const maxEntries = Math.max(
    1,
    Math.floor(options.maxEntries ?? MAX_LOREBOOK_CATALOG_ENTRIES),
  );
  const charName = options.charName?.trim() || "Assistant";
  const userName = options.userName?.trim() || "User";
  const focusQuery = options.focusQuery?.trim() ?? "";

  const eligible: Array<{
    readonly row: LorebookCatalogRow;
    readonly order: number;
    readonly relevance: number;
  }> = [];

  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    for (const entry of book.entries) {
      if (
        !entry.enabled ||
        entry.content.trim().length === 0 ||
        excludeSet.has(entry.id) ||
        mutedSet.has(entry.id)
      ) {
        continue;
      }
      const rawTitle = entry.name.trim() || entry.keys[0]?.trim() || entry.id;
      const title =
        collapseInline(expandNameMacros(rawTitle, charName, userName)) ||
        entry.id;
      const keys = selectCatalogKeys(
        [...entry.keys, ...entry.secondaryKeys],
        charName,
        userName,
      );
      const searchable = `${title} ${keys.join(" ")} ${book.name}`;
      eligible.push({
        row: { id: entry.id, lorebookId: book.id, bookName: book.name, title, keys },
        order: entry.insertionOrder,
        relevance:
          focusQuery.length > 0 ? scorePlainTextRelevance(searchable, focusQuery) : 0,
      });
    }
  }

  const useRelevance = eligible.length > maxEntries && focusQuery.length > 0;
  eligible.sort((a, b) => {
    if (useRelevance && b.relevance !== a.relevance) {
      return b.relevance - a.relevance;
    }
    if (a.order !== b.order) {
      return a.order - b.order;
    }
    const byBook = a.row.bookName.localeCompare(b.row.bookName);
    if (byBook !== 0) {
      return byBook;
    }
    const byTitle = a.row.title.localeCompare(b.row.title);
    return byTitle !== 0 ? byTitle : a.row.id.localeCompare(b.row.id);
  });

  const shown = eligible.slice(0, maxEntries).map((item) => item.row);
  const lines = shown.map((row) => {
    const keyPart = row.keys.length > 0 ? ` | ${row.keys.join(", ")}` : "";
    return truncateCodePoints(
      `- ${row.id} | ${row.title}${keyPart}`,
      MAX_CATALOG_LINE_CHARS,
    );
  });
  const overflow = eligible.length - shown.length;
  if (overflow > 0) {
    lines.push(
      `…另有 ${String(overflow)} 条未列出，请用 search_archive 检索。`,
    );
  }
  return {
    entries: shown,
    totalEligibleCount: eligible.length,
    text: lines.join("\n"),
  };
}

/** Reads a single enabled, non-empty, unmuted entry strictly within the scoped enabled books. */
export function getLorebookEntryById(
  books: readonly LorebookDto[],
  entryId: string,
  options: GetLorebookEntryOptions = {},
): LorebookEntryDetail | null {
  const mutedSet = toIdSet(options.mutedIds);
  if (entryId.length === 0 || mutedSet.has(entryId)) {
    return null;
  }
  for (const book of books) {
    if (!book.enabled) {
      continue;
    }
    const entry = book.entries.find((item) => item.id === entryId);
    if (!entry || !entry.enabled || entry.content.trim().length === 0) {
      continue;
    }
    return expandLorebookEntryDetail(book, entry, options);
  }
  return null;
}
