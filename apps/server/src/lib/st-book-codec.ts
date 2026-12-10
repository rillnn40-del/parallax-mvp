import {
  type CharacterSpecVersion,
  type EmbeddedBookEntry,
  type EmbeddedCharacterBook,
  EmbeddedCharacterBookSchema,
  type LorebookDto,
  type SelectiveLogic,
} from "@parallax/shared";
import * as v from "valibot";
import { AppError } from "./errors.ts";

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readFiniteNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  return null;
}

function readBoolean(value: unknown, fallback: boolean): boolean {
  if (typeof value === "boolean") {
    return value;
  }
  return fallback;
}

function normalizeStringList(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.filter((item): item is string => typeof item === "string");
  }
  if (typeof value === "string" && value.trim().length > 0) {
    return value
      .split(",")
      .map((part) => part.trim())
      .filter((part) => part.length > 0);
  }
  return [];
}

function normalizeBookPosition(
  value: unknown,
  extensions: Record<string, unknown> | null,
): string {
  const extPos = extensions?.["position"];
  if (
    extPos === 4 ||
    extPos === "4" ||
    extPos === "at_depth" ||
    extPos === "in_chat"
  ) {
    return "at_depth";
  }
  const candidate =
    value !== undefined && value !== null && value !== "" ? value : extPos;
  if (typeof candidate === "string" && candidate.length > 0) {
    if (candidate === "0") {
      return "before_char";
    }
    if (candidate === "1") {
      return "after_char";
    }
    if (
      candidate === "4" ||
      candidate === "in_chat" ||
      candidate === "at_depth"
    ) {
      return "at_depth";
    }
    return candidate;
  }
  if (typeof candidate === "number" && Number.isFinite(candidate)) {
    if (candidate === 0) {
      return "before_char";
    }
    if (candidate === 1) {
      return "after_char";
    }
    if (candidate === 4) {
      return "at_depth";
    }
    return String(candidate);
  }
  return "before_char";
}

function toStPositionCode(position: string): number | string {
  const lower = position.trim().toLowerCase();
  if (lower === "before_char" || lower === "0") {
    return 0;
  }
  if (lower === "after_char" || lower === "1") {
    return 1;
  }
  if (lower === "at_depth" || lower === "in_chat" || lower === "4") {
    return 4;
  }
  const parsed = Number(position);
  if (position.trim().length > 0 && Number.isInteger(parsed)) {
    return parsed;
  }
  return position || 0;
}

function normalizeSelectiveLogic(value: unknown): SelectiveLogic {
  if (value === 0 || value === 1 || value === 2 || value === 3) {
    return value;
  }
  if (typeof value === "string") {
    const upper = value.trim().toUpperCase();
    if (upper === "AND_ANY" || upper === "0") {
      return 0;
    }
    if (upper === "NOT_ALL" || upper === "1") {
      return 1;
    }
    if (upper === "NOT_ANY" || upper === "2") {
      return 2;
    }
    if (upper === "AND_ALL" || upper === "3") {
      return 3;
    }
  }
  return 0;
}

function normalizeEntryDepth(value: unknown): number | null {
  const num = readFiniteNumber(value);
  if (num === null) {
    return null;
  }
  const rounded = Math.round(num);
  if (rounded < 0) {
    return 0;
  }
  if (rounded > 999) {
    return 999;
  }
  return rounded;
}

function normalizeBookEntry(
  rawEntry: Record<string, unknown>,
  fallbackUid: string,
): EmbeddedBookEntry {
  const uidRaw = rawEntry["uid"] ?? rawEntry["id"];
  const uid =
    typeof uidRaw === "string" && uidRaw.length > 0
      ? uidRaw
      : typeof uidRaw === "number" && Number.isFinite(uidRaw)
        ? String(uidRaw)
        : fallbackUid;

  const nameRaw = rawEntry["name"] ?? rawEntry["comment"];
  const name = typeof nameRaw === "string" ? nameRaw : "";

  const keys = normalizeStringList(rawEntry["keys"] ?? rawEntry["key"]);
  const secondaryKeys = normalizeStringList(
    rawEntry["secondary_keys"] ??
      rawEntry["keysecondary"] ??
      rawEntry["secondaryKeys"],
  );
  const content =
    typeof rawEntry["content"] === "string" ? rawEntry["content"] : "";

  let enabled = true;
  if (typeof rawEntry["enabled"] === "boolean") {
    enabled = rawEntry["enabled"];
  } else if (typeof rawEntry["disable"] === "boolean") {
    enabled = !rawEntry["disable"];
  }

  const extensions = isPlainObject(rawEntry["extensions"])
    ? rawEntry["extensions"]
    : null;

  const constant = readBoolean(rawEntry["constant"], false);
  const selective = readBoolean(rawEntry["selective"], false);
  const selectiveLogic = normalizeSelectiveLogic(
    rawEntry["selectiveLogic"] ??
      rawEntry["selective_logic"] ??
      extensions?.["selectiveLogic"] ??
      extensions?.["selective_logic"],
  );
  const useRegex = readBoolean(
    rawEntry["use_regex"] ?? rawEntry["useRegex"],
    false,
  );
  const caseSensitive = readBoolean(
    rawEntry["case_sensitive"] ??
      rawEntry["caseSensitive"] ??
      extensions?.["case_sensitive"],
    false,
  );
  const matchWholeWords = readBoolean(
    rawEntry["match_whole_words"] ??
      rawEntry["matchWholeWords"] ??
      extensions?.["match_whole_words"] ??
      extensions?.["matchWholeWords"],
    false,
  );
  const preventRecursion = readBoolean(
    rawEntry["prevent_recursion"] ??
      rawEntry["preventRecursion"] ??
      extensions?.["prevent_recursion"] ??
      extensions?.["preventRecursion"],
    false,
  );
  const excludeRecursion = readBoolean(
    rawEntry["exclude_recursion"] ??
      rawEntry["excludeRecursion"] ??
      extensions?.["exclude_recursion"] ??
      extensions?.["excludeRecursion"],
    false,
  );

  const insertionOrder =
    readFiniteNumber(
      rawEntry["insertion_order"] ??
        rawEntry["order"] ??
        rawEntry["insertionOrder"],
    ) ?? 100;

  const position = normalizeBookPosition(rawEntry["position"], extensions);
  const depth = normalizeEntryDepth(rawEntry["depth"] ?? extensions?.["depth"]);

  const sticky =
    readFiniteNumber(rawEntry["sticky"]) ??
    readFiniteNumber(extensions?.["sticky"]) ??
    0;

  return {
    uid,
    name,
    keys,
    secondaryKeys,
    content,
    enabled,
    constant,
    selective,
    selectiveLogic,
    useRegex,
    caseSensitive,
    matchWholeWords,
    preventRecursion,
    excludeRecursion,
    insertionOrder,
    position,
    depth,
    sticky,
  };
}

/**
 * Shared SillyTavern World Info / `character_book` normalizer supporting both
 * numeric/string-keyed `{ entries: { ... } }` object maps and `{ entries: [...] }` arrays.
 */
export function normalizeCharacterBook(
  rawBook: unknown,
): EmbeddedCharacterBook | null {
  if (!isPlainObject(rawBook)) {
    return null;
  }

  const normalizedEntries: EmbeddedBookEntry[] = [];
  const rawEntries = rawBook["entries"];

  if (Array.isArray(rawEntries)) {
    for (let i = 0; i < rawEntries.length; i += 1) {
      const item = rawEntries[i];
      if (isPlainObject(item)) {
        normalizedEntries.push(normalizeBookEntry(item, String(i)));
      }
    }
  } else if (isPlainObject(rawEntries)) {
    const pairs = Object.entries(rawEntries).sort(([keyA], [keyB]) => {
      const numA = Number(keyA);
      const numB = Number(keyB);
      if (Number.isFinite(numA) && Number.isFinite(numB)) {
        return numA - numB;
      }
      return keyA.localeCompare(keyB);
    });
    for (const [key, item] of pairs) {
      if (isPlainObject(item)) {
        normalizedEntries.push(normalizeBookEntry(item, key));
      }
    }
  }

  const normalized = {
    name: typeof rawBook["name"] === "string" ? rawBook["name"] : "",
    description:
      typeof rawBook["description"] === "string" ? rawBook["description"] : "",
    scanDepth: readFiniteNumber(rawBook["scan_depth"] ?? rawBook["scanDepth"]),
    tokenBudget: readFiniteNumber(
      rawBook["token_budget"] ?? rawBook["tokenBudget"],
    ),
    recursiveScanning: readBoolean(
      rawBook["recursive_scanning"] ?? rawBook["recursiveScanning"],
      false,
    ),
    entries: normalizedEntries,
  };

  return v.parse(EmbeddedCharacterBookSchema, normalized);
}

/**
 * Parses standalone SillyTavern World Info JSON payloads:
 * - `{ entries: { "0": {...}, ... }, name?, ... }`
 * - `{ entries: [ {...}, ... ], name?, ... }`
 * - `[ {...}, ... ]` (bare entry array)
 */
export function parseStandaloneLorebookJson(
  rawObj: unknown,
): EmbeddedCharacterBook {
  if (Array.isArray(rawObj)) {
    if (rawObj.some((item) => !isPlainObject(item))) {
      throw new AppError(
        400,
        "INVALID_LOREBOOK_JSON",
        "Lorebook entry array must contain only JSON objects.",
      );
    }
    const normalized = normalizeCharacterBook({ entries: rawObj });
    if (!normalized) {
      throw new AppError(
        400,
        "INVALID_LOREBOOK_JSON",
        "Unable to parse lorebook JSON payload.",
      );
    }
    return normalized;
  }

  if (!isPlainObject(rawObj)) {
    throw new AppError(
      400,
      "INVALID_LOREBOOK_JSON",
      "Lorebook JSON must be an object with 'entries' or an array of entry objects.",
    );
  }

  const rawEntries = rawObj["entries"];
  if (!Array.isArray(rawEntries) && !isPlainObject(rawEntries)) {
    throw new AppError(
      400,
      "INVALID_LOREBOOK_JSON",
      "Lorebook JSON must include an 'entries' object or array.",
    );
  }

  const normalized = normalizeCharacterBook(rawObj);
  if (!normalized) {
    throw new AppError(
      400,
      "INVALID_LOREBOOK_JSON",
      "Unable to parse lorebook JSON payload.",
    );
  }
  return normalized;
}

function toSerializedUid(uid: string, fallbackIndex: number): number | string {
  const trimmed = uid.trim();
  if (trimmed.length === 0) {
    return fallbackIndex;
  }
  if (/^\d+$/.test(trimmed)) {
    const parsed = Number(trimmed);
    if (Number.isSafeInteger(parsed)) {
      return parsed;
    }
  }
  return trimmed;
}

/**
 * Serializes a `LorebookDto` to standard SillyTavern World Info JSON (`{ entries: { "0": ... } }`).
 */
export function serializeStWorldInfoJson(
  book: LorebookDto,
): Record<string, unknown> {
  const entriesObj: Record<string, Record<string, unknown>> = {};

  for (let i = 0; i < book.entries.length; i += 1) {
    const entry = book.entries[i]!;
    const positionCode = toStPositionCode(entry.position);
    entriesObj[String(i)] = {
      uid: toSerializedUid(entry.uid, i),
      key: [...entry.keys],
      keysecondary: [...entry.secondaryKeys],
      comment: entry.name,
      content: entry.content,
      constant: entry.constant,
      vectorized: false,
      selective: entry.selective,
      selectiveLogic: entry.selectiveLogic,
      addMemo: true,
      order: entry.insertionOrder,
      position: positionCode,
      disable: !entry.enabled,
      ignoreBudget: false,
      excludeRecursion: entry.excludeRecursion,
      preventRecursion: entry.preventRecursion,
      delayUntilRecursion: false,
      probability: 100,
      useProbability: true,
      depth: entry.depth,
      group: "",
      groupOverride: false,
      groupWeight: 100,
      scanDepth: null,
      caseSensitive: entry.caseSensitive,
      matchWholeWords: entry.matchWholeWords,
      useGroupScoring: null,
      automationId: "",
      role: 0,
      sticky: entry.sticky,
      cooldown: 0,
      delay: 0,
      use_regex: entry.useRegex,
      extensions: {
        position: positionCode,
        exclude_recursion: entry.excludeRecursion,
        prevent_recursion: entry.preventRecursion,
        selectiveLogic: entry.selectiveLogic,
        match_whole_words: entry.matchWholeWords,
        case_sensitive: entry.caseSensitive,
        depth: entry.depth,
        sticky: entry.sticky,
      },
    };
  }

  return {
    name: book.name,
    description: book.description,
    scan_depth: book.scanDepth,
    token_budget: book.tokenBudget,
    recursive_scanning: book.recursiveScanning,
    extensions: {},
    entries: entriesObj,
  };
}

function collectExistingEntryExtensions(
  existingRawBook: unknown,
): Map<string, Record<string, unknown>> {
  const map = new Map<string, Record<string, unknown>>();
  if (!isPlainObject(existingRawBook)) {
    return map;
  }
  const rawEntries = existingRawBook["entries"];
  const recordEntry = (item: unknown, fallbackKey: string) => {
    if (!isPlainObject(item) || !isPlainObject(item["extensions"])) {
      return;
    }
    const uidRaw = item["uid"] ?? item["id"];
    const uid =
      typeof uidRaw === "string" && uidRaw.length > 0
        ? uidRaw
        : typeof uidRaw === "number" && Number.isFinite(uidRaw)
          ? String(uidRaw)
          : fallbackKey;
    if (!map.has(uid)) {
      map.set(uid, item["extensions"]);
    }
  };

  if (Array.isArray(rawEntries)) {
    for (let i = 0; i < rawEntries.length; i += 1) {
      recordEntry(rawEntries[i], String(i));
    }
  } else if (isPlainObject(rawEntries)) {
    for (const [key, item] of Object.entries(rawEntries)) {
      recordEntry(item, key);
    }
  }
  return map;
}

/**
 * Serializes a `LorebookDto` into SillyTavern Character Card V2/V3 `character_book`
 * structure while preserving existing book-level and per-entry `extensions` metadata.
 */
export function serializeCharacterBookV2(
  book: LorebookDto,
  existingRawBook?: unknown,
): Record<string, unknown> {
  const baseBookExt =
    isPlainObject(existingRawBook) && isPlainObject(existingRawBook["extensions"])
      ? { ...existingRawBook["extensions"] }
      : {};
  const existingEntryExts = collectExistingEntryExtensions(existingRawBook);

  const entries = book.entries.map((entry, index) => {
    const positionCode = toStPositionCode(entry.position);
    const prevExt = existingEntryExts.get(entry.uid) ?? {};
    return {
      id: toSerializedUid(entry.uid, index),
      keys: [...entry.keys],
      secondary_keys: [...entry.secondaryKeys],
      comment: entry.name,
      content: entry.content,
      constant: entry.constant,
      selective: entry.selective,
      insertion_order: entry.insertionOrder,
      enabled: entry.enabled,
      position: entry.position || "before_char",
      use_regex: entry.useRegex,
      name: entry.name,
      case_sensitive: entry.caseSensitive,
      extensions: {
        ...prevExt,
        position: positionCode,
        selectiveLogic: entry.selectiveLogic,
        match_whole_words: entry.matchWholeWords,
        prevent_recursion: entry.preventRecursion,
        exclude_recursion: entry.excludeRecursion,
        case_sensitive: entry.caseSensitive,
        depth: entry.depth,
        sticky: entry.sticky,
      },
    };
  });

  return {
    name: book.name,
    description: book.description,
    scan_depth: book.scanDepth,
    token_budget: book.tokenBudget,
    recursive_scanning: book.recursiveScanning,
    extensions: baseBookExt,
    entries,
  };
}

/**
 * Updates or removes `character_book` inside stored `raw_card_json` at export time
 * without altering unrelated card fields or `extensions`.
 */
export function syncRawCardCharacterBook(
  rawCardJson: string,
  specVersion: CharacterSpecVersion,
  liveBook: LorebookDto | null,
  removeWhenNull: boolean,
): string {
  let root: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(rawCardJson);
    if (!isPlainObject(parsed)) {
      return rawCardJson;
    }
    root = parsed;
  } catch {
    return rawCardJson;
  }

  if (specVersion === "v1") {
    if (liveBook) {
      root["character_book"] = serializeCharacterBookV2(
        liveBook,
        root["character_book"],
      );
      return JSON.stringify(root);
    }
    if (removeWhenNull && Object.prototype.hasOwnProperty.call(root, "character_book")) {
      delete root["character_book"];
      return JSON.stringify(root);
    }
    return rawCardJson;
  }

  const data = isPlainObject(root["data"]) ? root["data"] : null;
  if (!data) {
    return rawCardJson;
  }

  if (liveBook) {
    const existingBook =
      data["character_book"] !== undefined
        ? data["character_book"]
        : root["character_book"];
    const serialized = serializeCharacterBookV2(liveBook, existingBook);
    data["character_book"] = serialized;
    if (Object.prototype.hasOwnProperty.call(root, "character_book")) {
      root["character_book"] = serialized;
    }
    return JSON.stringify(root);
  }

  if (removeWhenNull) {
    let changed = false;
    if (Object.prototype.hasOwnProperty.call(data, "character_book")) {
      delete data["character_book"];
      changed = true;
    }
    if (Object.prototype.hasOwnProperty.call(root, "character_book")) {
      delete root["character_book"];
      changed = true;
    }
    if (changed) {
      return JSON.stringify(root);
    }
  }

  return rawCardJson;
}
