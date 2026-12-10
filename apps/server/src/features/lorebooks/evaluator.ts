import type {
  LorebookDto,
  LorebookEntryDto,
  SelectiveLogic,
} from "@parallax/shared";
import { RE2JS } from "re2js";

export type LorebookTriggerReason =
  | "constant"
  | "pinned"
  | "keyword"
  | "regex"
  | "recursive"
  | "sticky";

export type LoreHitRecencyTier = 0 | 1 | 2;

/** Trailing message count (2 user+assistant turns) eligible for evicted-lore cooldown bypass. */
export const RECENT_DIRECT_LORE_WINDOW_MESSAGES = 4;

export interface TriggeredLorebookEntry {
  readonly entry: LorebookEntryDto;
  readonly triggerReason: LorebookTriggerReason;
  readonly tokens: number;
  /** True when a `constant` entry also matched its own keys in the current scan window. */
  readonly matchedInWindow?: boolean;
  /** Direct-hit recency tier (`0` = latest user turn, `1` = last 2 messages in window, `2` = older window). */
  readonly hitRecencyTier?: LoreHitRecencyTier;
  /** True when a direct (`keyword` / `regex`) entry's primary key matched within the last 4 messages. */
  readonly matchedInRecentMessages?: boolean;
}

export interface EvaluateLorebooksInput {
  readonly books: readonly LorebookDto[];
  readonly ancestryContents: readonly string[];
  readonly tokenEstimator: (text: string) => number;
  /** Optional entry-level token estimator (e.g. calibrated formatted wrapper + separator). */
  readonly entryTokenEstimator?: (entry: LorebookEntryDto) => number;
  readonly globalTokenBudget?: number;
  readonly pinnedEntryIds?: ReadonlySet<string> | readonly string[];
  readonly mutedEntryIds?: ReadonlySet<string> | readonly string[];
  /** Optional index of the latest user message in `ancestryContents`; enables `hitRecencyTier` ranking for direct hits. */
  readonly latestUserIndex?: number;
  readonly charName?: string;
  readonly userName?: string;
}

export interface EvaluateLorebooksResult {
  readonly triggered: readonly TriggeredLorebookEntry[];
  readonly totalTokens: number;
  readonly droppedCount: number;
  /** Unique IDs of direct (`keyword` / `regex`) Hop-0 entries evicted by book or global token budgets. */
  readonly droppedDirectMatchedIds: readonly string[];
  /** Subset of `droppedDirectMatchedIds` whose primary key matched within the last 4 messages. */
  readonly droppedRecentDirectMatchedIds: readonly string[];
}

interface CompiledKeyMatcher {
  readonly isRegex: boolean;
  readonly test: (haystack: string, lowerHaystack: string) => boolean;
}

interface CompiledEntryMatchers {
  readonly primary: readonly CompiledKeyMatcher[];
  /** `null` preserves slots for invalid/disallowed regex keys so all 4 selectiveLogic modes fail closed. */
  readonly secondary: ReadonlyArray<CompiledKeyMatcher | null>;
  readonly hasSecondaryConstraint: boolean;
  readonly selectiveLogic: SelectiveLogic;
  readonly canUsePerMessageDp: boolean;
}

interface CandidateTrigger {
  readonly entry: LorebookEntryDto;
  readonly triggerReason: LorebookTriggerReason;
  readonly matchedInWindow?: boolean;
  readonly hitRecencyTier?: LoreHitRecencyTier;
  readonly matchedInRecentMessages?: boolean;
}

interface KeyMacroContext {
  readonly charName?: string;
  readonly userName?: string;
}

const MAX_REGEX_PATTERN_LENGTH = 200;
const MAX_REGEX_HAYSTACK_CHARS = 8_192;
const MAX_REGEX_REPEAT_BOUND = 100;
const MAX_REGEX_TOTAL_REPEAT_BUDGET = 200;
const MAX_REGEX_PROGRAM_SIZE = 2_048;
const ALLOWED_REGEX_FLAGS = new Set(["i", "m", "s", "u", "v"]);
const RECURSIVE_BUDGET_SHARE = 0.35;
const LATIN_WORD_CHAR_RE = /[\p{Script=Latin}\p{Nd}_]/u;
const SHORT_ASCII_KEY_RE = /^[A-Za-z0-9]{1,3}$/;
const SHORT_ASCII_DIGITS_RE = /^[0-9]{1,3}$/;
const NUMERIC_JOINER_RE = /^[:：.,/-]$/;
const ASCII_DIGIT_RE = /^[0-9]$/;

function parseSlashRegexKey(
  rawKey: string,
): { readonly pattern: string; readonly explicitFlags: string } | null {
  if (rawKey.length < 2 || !rawKey.startsWith("/")) {
    return null;
  }
  const lastSlash = rawKey.lastIndexOf("/");
  if (lastSlash <= 0) {
    return null;
  }
  const trailing = rawKey.slice(lastSlash + 1);
  if (trailing.length > 8 || !/^[dgimsuvy]*$/.test(trailing)) {
    return null;
  }
  return {
    pattern: rawKey.slice(1, lastSlash),
    explicitFlags: trailing,
  };
}

function escapeRegexLiteral(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function expandKeyMacros(
  rawKey: string,
  macros: KeyMacroContext,
  escapeForRegex: boolean,
): string {
  if (
    (macros.charName === undefined && macros.userName === undefined) ||
    (!rawKey.includes("{{") && !rawKey.includes("<"))
  ) {
    return rawKey;
  }
  return rawKey.replace(
    /\{\{(char|user)\}\}|<(char|user)>/gi,
    (
      match,
      braceToken: string | undefined,
      angleToken: string | undefined,
    ) => {
      const isChar = (braceToken ?? angleToken ?? "").toLowerCase() === "char";
      const replacement = isChar ? macros.charName : macros.userName;
      if (replacement === undefined) {
        return match;
      }
      return escapeForRegex ? escapeRegexLiteral(replacement) : replacement;
    },
  );
}

function prevCodePointChar(text: string, index: number): string {
  const prev = text.charCodeAt(index - 1);
  if (index >= 2 && prev >= 0xdc00 && prev <= 0xdfff) {
    const high = text.charCodeAt(index - 2);
    if (high >= 0xd800 && high <= 0xdbff) {
      return text.slice(index - 2, index);
    }
  }
  return text.charAt(index - 1);
}

function nextCodePointChar(text: string, index: number): string {
  const code = text.codePointAt(index);
  if (code === undefined) {
    return "";
  }
  return String.fromCodePoint(code);
}

/**
 * Linear-time whole-word substring check scoped strictly to Latin/digit/underscore
 * edges so English tokens (`cat` vs `category`/`bobcat`) honor word boundaries
 * without breaking space-less CJK keyword matching (`虾饺` in `吃虾饺和烧卖`).
 * When `guardNumericJoiners` is enabled (for imported `<= 3`-digit keys like `27`/`486`),
 * also rejects digits embedded in timestamps/dates/decimals/grouped numbers (`20:27`, `3.27`, `1,486`, `2020-04-27`).
 */
function includesWholeWord(
  haystack: string,
  needle: string,
  guardNumericJoiners = false,
): boolean {
  const chars = Array.from(needle);
  const firstChar = chars[0];
  const lastChar = chars[chars.length - 1];
  const checkLeft = firstChar !== undefined && LATIN_WORD_CHAR_RE.test(firstChar);
  const checkRight = lastChar !== undefined && LATIN_WORD_CHAR_RE.test(lastChar);

  if (!checkLeft && !checkRight) {
    return haystack.includes(needle);
  }

  let fromIndex = 0;
  const maxStart = haystack.length - needle.length;
  while (fromIndex <= maxStart) {
    const idx = haystack.indexOf(needle, fromIndex);
    if (idx < 0) {
      return false;
    }
    const prevChar = idx > 0 ? prevCodePointChar(haystack, idx) : "";
    let leftOk = !checkLeft || idx === 0 || !LATIN_WORD_CHAR_RE.test(prevChar);
    if (
      leftOk &&
      guardNumericJoiners &&
      idx > prevChar.length &&
      NUMERIC_JOINER_RE.test(prevChar)
    ) {
      const beforeJoiner = prevCodePointChar(haystack, idx - prevChar.length);
      if (ASCII_DIGIT_RE.test(beforeJoiner)) {
        leftOk = false;
      }
    }
    const afterIdx = idx + needle.length;
    const nextChar =
      afterIdx < haystack.length ? nextCodePointChar(haystack, afterIdx) : "";
    let rightOk =
      !checkRight ||
      afterIdx >= haystack.length ||
      !LATIN_WORD_CHAR_RE.test(nextChar);
    if (
      rightOk &&
      guardNumericJoiners &&
      afterIdx + nextChar.length < haystack.length &&
      NUMERIC_JOINER_RE.test(nextChar)
    ) {
      const afterJoiner = nextCodePointChar(haystack, afterIdx + nextChar.length);
      if (ASCII_DIGIT_RE.test(afterJoiner)) {
        rightOk = false;
      }
    }
    if (leftOk && rightOk) {
      return true;
    }
    fromIndex = idx + 1;
  }
  return false;
}

/**
 * Fast linear pre-scan before handing a pattern to pure-JS RE2 (`re2js`).
 * RE2 guarantees linear-time O(n) matching (no backtracking ReDoS), while this
 * pre-scan prevents compile-time NFA state blowup from huge `{m,n}` repeat counts
 * and rejects named/numbered backreferences before `RE2JS.translateRegExp` can
 * normalize unrecognized `\k<...>` escapes into literals.
 */
function hasDisallowedRegexConstruct(pattern: string): boolean {
  let inCharClass = false;
  let charClassStart = -1;
  let totalRepeatBudget = 0;

  for (let i = 0; i < pattern.length; i++) {
    const ch = pattern[i];
    if (ch === undefined) {
      break;
    }

    if (ch === "\\") {
      const next = pattern[i + 1];
      if (next === undefined) {
        break;
      }
      if (!inCharClass) {
        if (next >= "1" && next <= "9") {
          return true;
        }
        if (next === "k" && pattern[i + 2] === "<") {
          return true;
        }
      }
      i += 1;
      continue;
    }

    if (inCharClass) {
      if (ch === "]" && i > charClassStart) {
        inCharClass = false;
      }
      continue;
    }

    if (ch === "[") {
      inCharClass = true;
      charClassStart = pattern[i + 1] === "^" ? i + 2 : i + 1;
      continue;
    }

    if (ch === "{") {
      const match = /^\{(\d+)(?:,(\d*))?\}/.exec(pattern.slice(i));
      if (match) {
        const min = Number(match[1]);
        const maxStr = match[2];
        const max =
          maxStr !== undefined && maxStr.length > 0 ? Number(maxStr) : undefined;
        if (
          min > MAX_REGEX_REPEAT_BOUND ||
          (max !== undefined && max > MAX_REGEX_REPEAT_BOUND)
        ) {
          return true;
        }
        totalRepeatBudget += max ?? min;
        if (totalRepeatBudget > MAX_REGEX_TOTAL_REPEAT_BUDGET) {
          return true;
        }
        i += match[0].length - 1;
      }
    }
  }

  return false;
}

function compileSafeRegex(rawKey: string, caseSensitive: boolean): RE2JS | null {
  const slashParsed = parseSlashRegexKey(rawKey);
  const pattern = slashParsed ? slashParsed.pattern : rawKey;
  const explicitFlags = slashParsed ? slashParsed.explicitFlags : "";

  if (pattern.length === 0 || pattern.length > MAX_REGEX_PATTERN_LENGTH) {
    return null;
  }

  if (hasDisallowedRegexConstruct(pattern)) {
    return null;
  }

  const flagSet = new Set<string>();
  for (const ch of explicitFlags) {
    if (ALLOWED_REGEX_FLAGS.has(ch)) {
      flagSet.add(ch);
    }
  }
  if (!caseSensitive) {
    flagSet.add("i");
  }

  let re2Flags = 0;
  if (flagSet.has("i")) {
    re2Flags |= RE2JS.CASE_INSENSITIVE;
  }
  if (flagSet.has("m")) {
    re2Flags |= RE2JS.MULTILINE;
  }
  if (flagSet.has("s")) {
    re2Flags |= RE2JS.DOTALL;
  }

  try {
    const translated = RE2JS.translateRegExp(pattern);
    const compiled = RE2JS.compile(translated, re2Flags);
    if (compiled.programSize() > MAX_REGEX_PROGRAM_SIZE) {
      return null;
    }
    return compiled;
  } catch {
    return null;
  }
}

function compileSingleKey(
  expandedKey: string,
  useRegex: boolean,
  caseSensitive: boolean,
  matchWholeWords: boolean,
  guardNumericJoiners = false,
): CompiledKeyMatcher | null {
  if (useRegex) {
    const regex = compileSafeRegex(expandedKey, caseSensitive);
    if (!regex) {
      return null;
    }
    return {
      isRegex: true,
      test: (haystack) => {
        const boundedHaystack =
          haystack.length > MAX_REGEX_HAYSTACK_CHARS
            ? haystack.slice(-MAX_REGEX_HAYSTACK_CHARS)
            : haystack;
        return regex.test(boundedHaystack);
      },
    };
  }

  if (caseSensitive) {
    return matchWholeWords
      ? {
          isRegex: false,
          test: (haystack) =>
            includesWholeWord(haystack, expandedKey, guardNumericJoiners),
        }
      : { isRegex: false, test: (haystack) => haystack.includes(expandedKey) };
  }

  const lowerKey = expandedKey.toLowerCase();
  return matchWholeWords
    ? {
        isRegex: false,
        test: (_haystack, lowerHaystack) =>
          includesWholeWord(lowerHaystack, lowerKey, guardNumericJoiners),
      }
    : {
        isRegex: false,
        test: (_haystack, lowerHaystack) => lowerHaystack.includes(lowerKey),
      };
}

function compileEntryMatchers(
  entry: LorebookEntryDto,
  macros: KeyMacroContext,
  isImportedBook: boolean,
): CompiledEntryMatchers {
  const prepareKey = (rawKey: string) => {
    const slashParsed = isImportedBook ? parseSlashRegexKey(rawKey) : null;
    const keyIsRegex =
      entry.useRegex &&
      (!isImportedBook ||
        (slashParsed !== null && slashParsed.pattern.length > 0));
    const expanded = expandKeyMacros(rawKey, macros, keyIsRegex);
    return { keyIsRegex, expanded };
  };

  const expandedPrimary = entry.keys
    .map(prepareKey)
    .filter((item) => item.expanded.trim().length > 0);
  const expandedSecondary = entry.selective
    ? entry.secondaryKeys
        .map(prepareKey)
        .filter((item) => item.expanded.trim().length > 0)
    : [];

  let anyKeyIsRegex = false;
  let hasNewlineKeyword = false;

  const compilePrepared = (item: {
    readonly keyIsRegex: boolean;
    readonly expanded: string;
  }): CompiledKeyMatcher | null => {
    if (item.keyIsRegex) {
      anyKeyIsRegex = true;
      return compileSingleKey(item.expanded, true, entry.caseSensitive, false);
    }
    if (item.expanded.includes("\n")) {
      hasNewlineKeyword = true;
    }
    const isShortAscii =
      isImportedBook && SHORT_ASCII_KEY_RE.test(item.expanded);
    const guardNumericJoiners =
      isImportedBook && SHORT_ASCII_DIGITS_RE.test(item.expanded);
    return compileSingleKey(
      item.expanded,
      false,
      entry.caseSensitive,
      entry.matchWholeWords || isShortAscii,
      guardNumericJoiners,
    );
  };

  const primary: CompiledKeyMatcher[] = [];
  for (const item of expandedPrimary) {
    const matcher = compilePrepared(item);
    if (matcher) {
      primary.push(matcher);
    }
  }

  const secondary: Array<CompiledKeyMatcher | null> =
    expandedSecondary.map(compilePrepared);

  return {
    primary,
    secondary,
    hasSecondaryConstraint: entry.selective && secondary.length > 0,
    selectiveLogic: entry.selectiveLogic ?? 0,
    canUsePerMessageDp: !anyKeyIsRegex && !hasNewlineKeyword,
  };
}

function evaluateSecondaryLogic(
  logic: SelectiveLogic,
  secondary: ReadonlyArray<CompiledKeyMatcher | null>,
  didMatch: (matcher: CompiledKeyMatcher, index: number) => boolean,
): boolean {
  switch (logic) {
    case 0: // AND_ANY
      return secondary.some((m, idx) => m !== null && didMatch(m, idx));
    case 1: // NOT_ALL
      return secondary.some((m, idx) => m !== null && !didMatch(m, idx));
    case 2: // NOT_ANY
      return secondary.every((m, idx) => m !== null && !didMatch(m, idx));
    case 3: // AND_ALL
      return (
        secondary.length > 0 &&
        secondary.every((m, idx) => m !== null && didMatch(m, idx))
      );
  }
}

function matchesCompiledEntry(
  compiled: CompiledEntryMatchers,
  haystack: string,
  lowerHaystack: string,
): boolean {
  if (compiled.primary.length === 0) {
    return false;
  }

  const primaryMatched = compiled.primary.some((matcher) =>
    matcher.test(haystack, lowerHaystack),
  );
  if (!primaryMatched) {
    return false;
  }

  if (compiled.hasSecondaryConstraint) {
    return evaluateSecondaryLogic(
      compiled.selectiveLogic,
      compiled.secondary,
      (matcher) => matcher.test(haystack, lowerHaystack),
    );
  }

  return true;
}

/**
 * Stateless, branch-safe O(N) deterministic non-refreshing DP replay for `sticky`
 * persistence across `ancestry` (SillyTavern timed-effect semantics).
 *
 * Caller invokes this only when `maxSticky > 0` and the current turn `N - 1` did not
 * directly match. Replaying `t = 0 .. N - 2` tracks per-key last-hit indices so
 * cross-message `selective` windows stay accurate without quadratic string joins.
 */
function isStickyActiveViaDp(
  compiled: CompiledEntryMatchers,
  ancestry: readonly string[],
  getLowerAt: (index: number) => string,
  scanDepth: number,
  maxSticky: number,
): boolean {
  const currentIdx = ancestry.length - 1;
  if (currentIdx <= 0 || compiled.primary.length === 0 || maxSticky <= 0) {
    return false;
  }

  let stickyUntil = -1;

  if (compiled.canUsePerMessageDp) {
    let lastPrimaryHit = -1;
    const lastSecondaryHits = compiled.hasSecondaryConstraint
      ? Array.from({ length: compiled.secondary.length }, () => -1)
      : [];

    for (let t = 0; t < currentIdx; t += 1) {
      const msg = ancestry[t]!;
      const lowerMsg = getLowerAt(t);

      if (compiled.primary.some((m) => m.test(msg, lowerMsg))) {
        lastPrimaryHit = t;
      }
      if (compiled.hasSecondaryConstraint) {
        for (let q = 0; q < compiled.secondary.length; q += 1) {
          const secMatcher = compiled.secondary[q];
          if (secMatcher && secMatcher.test(msg, lowerMsg)) {
            lastSecondaryHits[q] = t;
          }
        }
      }

      if (t <= stickyUntil) {
        // Active sticky window holds without refreshing.
        continue;
      }

      const winStart = Math.max(0, t - scanDepth + 1);
      if (lastPrimaryHit < winStart) {
        continue;
      }

      const secondaryOk =
        !compiled.hasSecondaryConstraint ||
        evaluateSecondaryLogic(
          compiled.selectiveLogic,
          compiled.secondary,
          (_matcher, idx) => (lastSecondaryHits[idx] ?? -1) >= winStart,
        );

      if (secondaryOk) {
        stickyUntil = t + maxSticky;
      }
    }

    return stickyUntil >= currentIdx;
  }

  // Regex or multiline keyword keys may match across adjacent message newlines.
  for (let t = 0; t < currentIdx; t += 1) {
    if (t <= stickyUntil) {
      continue;
    }
    const winStart = Math.max(0, t - scanDepth + 1);
    const windowText = ancestry.slice(winStart, t + 1).join("\n");
    const windowLower = windowText.toLowerCase();
    if (matchesCompiledEntry(compiled, windowText, windowLower)) {
      stickyUntil = t + maxSticky;
    }
  }

  return stickyUntil >= currentIdx;
}

function safeEstimateEntryTokens(
  entry: LorebookEntryDto,
  input: EvaluateLorebooksInput,
): number {
  const estimated = input.entryTokenEstimator
    ? input.entryTokenEstimator(entry)
    : input.tokenEstimator(entry.content);
  if (!Number.isFinite(estimated) || estimated <= 0) {
    return 0;
  }
  return Math.ceil(estimated);
}

export function selectionTierRank(reason: LorebookTriggerReason): number {
  switch (reason) {
    case "constant":
      return 0;
    case "pinned":
      return 1;
    case "keyword":
    case "regex":
      return 2;
    case "sticky":
      return 3;
    case "recursive":
      return 4;
  }
}

function computeDirectHitRecencyTier(
  compiled: CompiledEntryMatchers,
  latestUserSlice: { readonly text: string; readonly lower: string } | null,
  recent2Slice: { readonly text: string; readonly lower: string } | null,
): LoreHitRecencyTier {
  if (
    latestUserSlice &&
    compiled.primary.some((m) =>
      m.test(latestUserSlice.text, latestUserSlice.lower),
    )
  ) {
    return 0;
  }
  if (
    recent2Slice &&
    compiled.primary.some((m) => m.test(recent2Slice.text, recent2Slice.lower))
  ) {
    return 1;
  }
  return 2;
}

/**
 * Selection/eviction order: `constant > pinned > direct(keyword/regex) > sticky > recursive`.
 * Direct hits prefer more recent primary-key mentions (`hitRecencyTier` ASC when enabled)
 * before falling back to higher `insertionOrder` DESC (SillyTavern compat).
 */
function compareForSelection(a: CandidateTrigger, b: CandidateTrigger): number {
  const tierDiff =
    selectionTierRank(a.triggerReason) - selectionTierRank(b.triggerReason);
  if (tierDiff !== 0) {
    return tierDiff;
  }
  if (
    a.triggerReason === "constant" &&
    b.triggerReason === "constant" &&
    Boolean(a.matchedInWindow) !== Boolean(b.matchedInWindow)
  ) {
    return a.matchedInWindow ? -1 : 1;
  }
  if (
    (a.triggerReason === "keyword" || a.triggerReason === "regex") &&
    (b.triggerReason === "keyword" || b.triggerReason === "regex")
  ) {
    const recencyDiff = (a.hitRecencyTier ?? 2) - (b.hitRecencyTier ?? 2);
    if (recencyDiff !== 0) {
      return recencyDiff;
    }
  }
  if (a.entry.insertionOrder !== b.entry.insertionOrder) {
    return b.entry.insertionOrder - a.entry.insertionOrder;
  }
  if (a.entry.createdAtMs !== b.entry.createdAtMs) {
    return a.entry.createdAtMs - b.entry.createdAtMs;
  }
  return a.entry.id < b.entry.id ? -1 : a.entry.id > b.entry.id ? 1 : 0;
}

/**
 * Render/injection order: `insertionOrder` ascending so higher-weight entries
 * sit closer to the end of the context window.
 */
function compareForRender(
  a: TriggeredLorebookEntry,
  b: TriggeredLorebookEntry,
): number {
  if (a.entry.insertionOrder !== b.entry.insertionOrder) {
    return a.entry.insertionOrder - b.entry.insertionOrder;
  }
  if (a.entry.createdAtMs !== b.entry.createdAtMs) {
    return a.entry.createdAtMs - b.entry.createdAtMs;
  }
  return a.entry.id < b.entry.id ? -1 : a.entry.id > b.entry.id ? 1 : 0;
}

/**
 * Pure, deterministic lorebook evaluator supporting:
 * 1. `constant` entries
 * 2. keyword & safe RE2 regex matching (`caseSensitive`, `matchWholeWords`,
 *    `{{char}}`/`{{user}}` key macros, and SillyTavern `selectiveLogic` 0..3)
 * 3. branch-safe stateless O(N) non-refreshing DP `sticky` persistence over `ancestryContents`
 * 4. strictly 1-hop safe recursive scanning against budget-surviving Hop-0 entries
 *    (`preventRecursion`, `excludeRecursion`, and `<= 35%` recursive token sub-cap)
 * 5. separated selection order (`insertionOrder` DESC) vs render order (`insertionOrder` ASC)
 */
export function evaluateLorebooks(
  input: EvaluateLorebooksInput,
): EvaluateLorebooksResult {
  const enabledBooks = input.books.filter((book) => book.enabled);
  const bookBudgetById = new Map<string, number>();
  for (const book of enabledBooks) {
    bookBudgetById.set(book.id, Math.max(0, Math.floor(book.tokenBudget)));
  }

  const ancestry = input.ancestryContents;
  const hasAncestry = ancestry.length > 0;
  const lowerAncestryCache = new Map<number, string>();
  const getLowerAt = (index: number): string => {
    const cached = lowerAncestryCache.get(index);
    if (cached !== undefined) {
      return cached;
    }
    const lower = (ancestry[index] ?? "").toLowerCase();
    lowerAncestryCache.set(index, lower);
    return lower;
  };

  const macros: KeyMacroContext = {
    charName: input.charName,
    userName: input.userName,
  };

  const hop0Candidates: CandidateTrigger[] = [];
  const triggeredIds = new Set<string>();
  const pinnedSet =
    input.pinnedEntryIds instanceof Set
      ? input.pinnedEntryIds
      : new Set(input.pinnedEntryIds ?? []);
  const mutedSet =
    input.mutedEntryIds instanceof Set
      ? input.mutedEntryIds
      : new Set(input.mutedEntryIds ?? []);
  const untriggeredRecursive: Array<{
    readonly entry: LorebookEntryDto;
    readonly compiled: CompiledEntryMatchers;
  }> = [];

  const hasValidLatestUserIndex =
    hasAncestry &&
    typeof input.latestUserIndex === "number" &&
    Number.isInteger(input.latestUserIndex) &&
    input.latestUserIndex >= 0 &&
    input.latestUserIndex < ancestry.length;

  // Hop 0: constant + session-pinned + direct keyword/regex + stateless DP sticky replay
  for (const book of enabledBooks) {
    const scanDepth = Math.max(1, Math.floor(book.scanDepth));
    const winStart = hasAncestry ? Math.max(0, ancestry.length - scanDepth) : 0;
    const currentHaystack = hasAncestry ? ancestry.slice(winStart).join("\n") : "";
    const currentLower = currentHaystack.toLowerCase();
    const latestUserSlice =
      hasValidLatestUserIndex && input.latestUserIndex! >= winStart
        ? {
            text: ancestry[input.latestUserIndex!]!,
            lower: getLowerAt(input.latestUserIndex!),
          }
        : null;
    const recent2Start = hasAncestry
      ? Math.max(winStart, ancestry.length - 2)
      : 0;
    const recent2Slice = hasValidLatestUserIndex
      ? recent2Start === ancestry.length - 1
        ? {
            text: ancestry[recent2Start]!,
            lower: getLowerAt(recent2Start),
          }
        : (() => {
            const text = ancestry.slice(recent2Start).join("\n");
            return { text, lower: text.toLowerCase() };
          })()
      : null;
    const recent4Start = hasAncestry
      ? Math.max(winStart, ancestry.length - RECENT_DIRECT_LORE_WINDOW_MESSAGES)
      : 0;
    const recent4Slice = hasAncestry
      ? recent4Start === winStart
        ? { text: currentHaystack, lower: currentLower }
        : (() => {
            const text = ancestry.slice(recent4Start).join("\n");
            return { text, lower: text.toLowerCase() };
          })()
      : null;

    const isImportedBook =
      book.sourceKind === "embedded" || book.sourceKind === "imported";

    for (const entry of book.entries) {
      if (!entry.enabled || mutedSet.has(entry.id) || triggeredIds.has(entry.id)) {
        continue;
      }

      if (entry.constant) {
        const matchedInWindow =
          hasAncestry && entry.keys.length > 0
            ? matchesCompiledEntry(
                compileEntryMatchers(entry, macros, isImportedBook),
                currentHaystack,
                currentLower,
              )
            : false;
        hop0Candidates.push({
          entry,
          triggerReason: "constant",
          matchedInWindow,
        });
        triggeredIds.add(entry.id);
        continue;
      }

      if (pinnedSet.has(entry.id)) {
        hop0Candidates.push({ entry, triggerReason: "pinned" });
        triggeredIds.add(entry.id);
        continue;
      }

      const compiled = compileEntryMatchers(entry, macros, isImportedBook);

      if (
        hasAncestry &&
        matchesCompiledEntry(compiled, currentHaystack, currentLower)
      ) {
        const hitRecencyTier = hasValidLatestUserIndex
          ? computeDirectHitRecencyTier(compiled, latestUserSlice, recent2Slice)
          : undefined;
        const matchedInRecentMessages =
          recent4Slice !== null &&
          compiled.primary.some((matcher) =>
            matcher.test(recent4Slice.text, recent4Slice.lower),
          );
        const matchedViaRegex = compiled.primary.some(
          (matcher) =>
            matcher.isRegex && matcher.test(currentHaystack, currentLower),
        );
        hop0Candidates.push({
          entry,
          triggerReason: matchedViaRegex ? "regex" : "keyword",
          ...(hitRecencyTier !== undefined ? { hitRecencyTier } : {}),
          matchedInRecentMessages,
        });
        triggeredIds.add(entry.id);
        continue;
      }

      const maxSticky = Math.max(0, Math.floor(entry.sticky));
      if (
        hasAncestry &&
        maxSticky > 0 &&
        isStickyActiveViaDp(compiled, ancestry, getLowerAt, scanDepth, maxSticky)
      ) {
        hop0Candidates.push({ entry, triggerReason: "sticky" });
        triggeredIds.add(entry.id);
        continue;
      }

      if (book.recursiveScanning && !entry.excludeRecursion) {
        untriggeredRecursive.push({ entry, compiled });
      }
    }
  }

  hop0Candidates.sort(compareForSelection);

  const globalBudget =
    input.globalTokenBudget !== undefined &&
    Number.isFinite(input.globalTokenBudget)
      ? Math.max(0, Math.floor(input.globalTokenBudget))
      : undefined;
  const globalRecursiveCap =
    globalBudget !== undefined
      ? Math.floor(globalBudget * RECURSIVE_BUDGET_SHARE)
      : undefined;

  const usedByBook = new Map<string, number>();
  const recursiveUsedByBook = new Map<string, number>();
  const survivingHop0: TriggeredLorebookEntry[] = [];
  const triggered: TriggeredLorebookEntry[] = [];
  const droppedDirectMatchedIds: string[] = [];
  const droppedRecentDirectMatchedIds: string[] = [];
  let totalTokens = 0;
  let globalRecursiveUsed = 0;
  let droppedCount = 0;

  for (const candidate of hop0Candidates) {
    const tokens = safeEstimateEntryTokens(candidate.entry, input);
    const bookId = candidate.entry.lorebookId;
    const bookBudget = bookBudgetById.get(bookId);
    const bookUsed = usedByBook.get(bookId) ?? 0;

    const exceedsBookBudget =
      bookBudget !== undefined && bookUsed + tokens > bookBudget;
    const exceedsGlobalBudget =
      globalBudget !== undefined && totalTokens + tokens > globalBudget;

    if (exceedsBookBudget || exceedsGlobalBudget) {
      droppedCount += 1;
      if (
        candidate.triggerReason === "keyword" ||
        candidate.triggerReason === "regex"
      ) {
        droppedDirectMatchedIds.push(candidate.entry.id);
        if (candidate.matchedInRecentMessages) {
          droppedRecentDirectMatchedIds.push(candidate.entry.id);
        }
      }
      continue;
    }

    usedByBook.set(bookId, bookUsed + tokens);
    totalTokens += tokens;
    const item: TriggeredLorebookEntry = {
      entry: candidate.entry,
      triggerReason: candidate.triggerReason,
      tokens,
      ...(candidate.matchedInWindow ? { matchedInWindow: true } : {}),
      ...(candidate.hitRecencyTier !== undefined
        ? { hitRecencyTier: candidate.hitRecencyTier }
        : {}),
      ...(candidate.matchedInRecentMessages !== undefined
        ? { matchedInRecentMessages: candidate.matchedInRecentMessages }
        : {}),
    };
    survivingHop0.push(item);
    triggered.push(item);
  }

  // Hop 1: strictly 1-hop safe recursive pass against ONLY budget-surviving Hop-0
  // entries that do not set `preventRecursion`, bounded by <= 35% recursive sub-cap.
  if (survivingHop0.length > 0 && untriggeredRecursive.length > 0) {
    const hop0Corpus = survivingHop0
      .filter((item) => !item.entry.preventRecursion)
      .map((item) => item.entry.content)
      .join("\n");

    if (hop0Corpus.length > 0) {
      const hop0Lower = hop0Corpus.toLowerCase();
      const hop1Candidates: CandidateTrigger[] = [];

      for (const { entry, compiled } of untriggeredRecursive) {
        if (triggeredIds.has(entry.id) || entry.excludeRecursion) {
          continue;
        }
        if (matchesCompiledEntry(compiled, hop0Corpus, hop0Lower)) {
          hop1Candidates.push({ entry, triggerReason: "recursive" });
          triggeredIds.add(entry.id);
        }
      }

      hop1Candidates.sort(compareForSelection);

      for (const candidate of hop1Candidates) {
        const tokens = safeEstimateEntryTokens(candidate.entry, input);
        const bookId = candidate.entry.lorebookId;
        const bookBudget = bookBudgetById.get(bookId);
        const bookUsed = usedByBook.get(bookId) ?? 0;
        const bookRecUsed = recursiveUsedByBook.get(bookId) ?? 0;
        const bookRecCap =
          bookBudget !== undefined
            ? Math.floor(bookBudget * RECURSIVE_BUDGET_SHARE)
            : undefined;

        const exceedsBookBudget =
          bookBudget !== undefined && bookUsed + tokens > bookBudget;
        const exceedsBookRecCap =
          bookRecCap !== undefined && bookRecUsed + tokens > bookRecCap;
        const exceedsGlobalBudget =
          globalBudget !== undefined && totalTokens + tokens > globalBudget;
        const exceedsGlobalRecCap =
          globalRecursiveCap !== undefined &&
          globalRecursiveUsed + tokens > globalRecursiveCap;

        if (
          exceedsBookBudget ||
          exceedsBookRecCap ||
          exceedsGlobalBudget ||
          exceedsGlobalRecCap
        ) {
          droppedCount += 1;
          continue;
        }

        usedByBook.set(bookId, bookUsed + tokens);
        recursiveUsedByBook.set(bookId, bookRecUsed + tokens);
        totalTokens += tokens;
        globalRecursiveUsed += tokens;
        triggered.push({
          entry: candidate.entry,
          triggerReason: "recursive",
          tokens,
        });
      }
    }
  }

  triggered.sort(compareForRender);

  return {
    triggered,
    totalTokens,
    droppedCount,
    droppedDirectMatchedIds,
    droppedRecentDirectMatchedIds,
  };
}
