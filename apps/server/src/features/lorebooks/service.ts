import type {
  CreateLorebookEntryInput,
  CreateLorebookInput,
  EmbeddedCharacterBook,
  LorebookDto,
  LorebookEntryDto,
  LorebookSourceKind,
  LorebookStaticPrefixMode,
  SelectiveLogic,
  UpdateLorebookEntryInput,
  UpdateLorebookInput,
} from "@parallax/shared";
import type { SqliteDb } from "../../db/database.ts";
import { runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { sanitizeExportFilename } from "../../lib/http-transfer.ts";
import { createId } from "../../lib/ids.ts";
import {
  parseStandaloneLorebookJson,
  serializeStWorldInfoJson,
} from "../../lib/st-book-codec.ts";
import { getCharacterById } from "../characters/service.ts";

export const MAX_LOREBOOK_IMPORT_BYTES = 5 * 1024 * 1024;
/**
 * Default per-book token budget used when imported SillyTavern embedded
 * `character_book` or standalone World Info JSON omits `token_budget`.
 * Actual prompt injection remains bounded by Tier 2's 35% session cap.
 */
export const DEFAULT_IMPORTED_LOREBOOK_TOKEN_BUDGET = 8_192;

export interface ImportLorebookOptions {
  readonly buffer: Uint8Array;
  readonly filename?: string;
  readonly nameOverride?: string;
  readonly characterId?: string | null;
}

export interface ExportedLorebookJson {
  readonly filename: string;
  readonly json: string;
}

interface LorebookRow {
  id: string;
  name: string;
  description: string;
  character_id: string | null;
  source_kind: string;
  scan_depth: number;
  token_budget: number;
  recursive_scanning: number;
  enabled: number;
  static_prefix_mode?: string;
  version: number;
  created_at_ms: number;
  updated_at_ms: number;
}

interface LorebookEntryRow {
  id: string;
  lorebook_id: string;
  uid: string;
  name: string;
  keys_json: string;
  secondary_keys_json: string;
  content: string;
  enabled: number;
  constant: number;
  selective: number;
  selective_logic: number;
  use_regex: number;
  case_sensitive: number;
  match_whole_words: number;
  prevent_recursion: number;
  exclude_recursion: number;
  insertion_order: number;
  position: string;
  depth: number | null;
  sticky: number;
  created_at_ms: number;
  updated_at_ms: number;
}

let lastWriteTimestampMs = 0;

function nextWriteTimestampMs(): number {
  const now = Date.now();
  lastWriteTimestampMs =
    now > lastWriteTimestampMs ? now : lastWriteTimestampMs + 1;
  return lastWriteTimestampMs;
}

function clampInt(
  value: number | null | undefined,
  fallback: number,
  min: number,
  max: number,
): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return fallback;
  }
  const rounded = Math.round(value);
  if (rounded < min) {
    return min;
  }
  if (rounded > max) {
    return max;
  }
  return rounded;
}

function normalizeInsertionOrder(value: number | undefined, fallback: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.round(value);
}

function parseStringArrayJson(raw: string): string[] {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((item): item is string => typeof item === "string");
    }
  } catch {
    // Fall back to empty array on corrupt historical rows
  }
  return [];
}

function normalizeSelectiveLogic(value: number | undefined): SelectiveLogic {
  if (value === 0 || value === 1 || value === 2 || value === 3) {
    return value;
  }
  return 0;
}

function normalizeDepth(value: number | null | undefined): number | null {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return null;
  }
  return clampInt(value, 0, 0, 999);
}

function entryRowToDto(row: LorebookEntryRow): LorebookEntryDto {
  return {
    id: row.id,
    lorebookId: row.lorebook_id,
    uid: row.uid,
    name: row.name,
    keys: parseStringArrayJson(row.keys_json),
    secondaryKeys: parseStringArrayJson(row.secondary_keys_json),
    content: row.content,
    enabled: row.enabled === 1,
    constant: row.constant === 1,
    selective: row.selective === 1,
    selectiveLogic: normalizeSelectiveLogic(row.selective_logic),
    useRegex: row.use_regex === 1,
    caseSensitive: row.case_sensitive === 1,
    matchWholeWords: row.match_whole_words === 1,
    preventRecursion: row.prevent_recursion === 1,
    excludeRecursion: row.exclude_recursion === 1,
    insertionOrder: row.insertion_order,
    position: row.position,
    depth: normalizeDepth(row.depth),
    sticky: row.sticky,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

function normalizeSourceKind(value: string | undefined): LorebookSourceKind {
  if (value === "embedded" || value === "imported") {
    return value;
  }
  return "manual";
}

function normalizeStaticPrefixMode(
  value: string | undefined,
): LorebookStaticPrefixMode {
  if (value === "always" || value === "never") {
    return value;
  }
  return "auto";
}

export type CreateLorebookServiceInput = Omit<
  CreateLorebookInput,
  "staticPrefixMode"
> & {
  readonly staticPrefixMode?: LorebookStaticPrefixMode;
};

function bookRowToDto(
  row: LorebookRow,
  entries: readonly LorebookEntryDto[],
): LorebookDto {
  return {
    id: row.id,
    name: row.name,
    description: row.description,
    characterId: row.character_id,
    sourceKind: normalizeSourceKind(row.source_kind),
    scanDepth: row.scan_depth,
    tokenBudget: row.token_budget,
    recursiveScanning: row.recursive_scanning === 1,
    enabled: row.enabled === 1,
    staticPrefixMode: normalizeStaticPrefixMode(row.static_prefix_mode),
    entries: [...entries],
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

function loadEntriesForBook(db: SqliteDb, lorebookId: string): LorebookEntryDto[] {
  const rows = db
    .prepare(
      `SELECT * FROM lorebook_entries
       WHERE lorebook_id = ?
       ORDER BY insertion_order ASC, created_at_ms ASC, id ASC`,
    )
    .all(lorebookId) as LorebookEntryRow[];
  return rows.map(entryRowToDto);
}

function loadEntriesByBookIds(
  db: SqliteDb,
  bookIds: readonly string[],
): Map<string, LorebookEntryDto[]> {
  const grouped = new Map<string, LorebookEntryDto[]>();
  if (bookIds.length === 0) {
    return grouped;
  }

  const chunkSize = 500;
  for (let offset = 0; offset < bookIds.length; offset += chunkSize) {
    const chunk = bookIds.slice(offset, offset + chunkSize);
    const placeholders = chunk.map(() => "?").join(", ");
    const rows = db
      .prepare(
        `SELECT * FROM lorebook_entries
         WHERE lorebook_id IN (${placeholders})
         ORDER BY insertion_order ASC, created_at_ms ASC, id ASC`,
      )
      .all(...chunk) as LorebookEntryRow[];

    for (const row of rows) {
      const dto = entryRowToDto(row);
      const list = grouped.get(row.lorebook_id);
      if (list) {
        list.push(dto);
      } else {
        grouped.set(row.lorebook_id, [dto]);
      }
    }
  }

  return grouped;
}

export function listLorebooks(
  db: SqliteDb,
  characterId?: string,
): LorebookDto[] {
  const rows =
    characterId !== undefined && characterId.length > 0
      ? (db
          .prepare(
            `SELECT * FROM lorebooks
             WHERE character_id = ? OR character_id IS NULL
             ORDER BY CASE WHEN character_id IS NULL THEN 1 ELSE 0 END ASC,
                      updated_at_ms DESC, created_at_ms DESC, id ASC`,
          )
          .all(characterId) as LorebookRow[])
      : (db
          .prepare(
            `SELECT * FROM lorebooks
             ORDER BY updated_at_ms DESC, created_at_ms DESC, id ASC`,
          )
          .all() as LorebookRow[]);

  const entriesByBook = loadEntriesByBookIds(
    db,
    rows.map((row) => row.id),
  );
  return rows.map((row) => bookRowToDto(row, entriesByBook.get(row.id) ?? []));
}

export function getLorebookById(db: SqliteDb, id: string): LorebookDto | null {
  const row = db
    .prepare("SELECT * FROM lorebooks WHERE id = ?")
    .get(id) as LorebookRow | undefined;
  if (!row) {
    return null;
  }
  return bookRowToDto(row, loadEntriesForBook(db, row.id));
}

export function createLorebook(
  db: SqliteDb,
  input: CreateLorebookServiceInput,
): LorebookDto {
  const id = createId("lbk");
  const now = nextWriteTimestampMs();
  const staticPrefixMode = normalizeStaticPrefixMode(input.staticPrefixMode);

  const created = runImmediateTransaction(db, (conn) => {
    if (input.characterId !== null) {
      const character = getCharacterById(conn, input.characterId);
      if (!character) {
        throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
      }
    }

    conn
      .prepare(
        `INSERT INTO lorebooks (
          id, name, description, character_id, source_kind, scan_depth, token_budget,
          recursive_scanning, enabled, static_prefix_mode, version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, 'manual', ?, ?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(
        id,
        input.name,
        input.description,
        input.characterId,
        input.scanDepth,
        input.tokenBudget,
        input.recursiveScanning ? 1 : 0,
        input.enabled ? 1 : 0,
        staticPrefixMode,
        now,
        now,
      );

    return conn
      .prepare("SELECT * FROM lorebooks WHERE id = ?")
      .get(id) as LorebookRow;
  });

  return bookRowToDto(created, []);
}

export function updateLorebook(
  db: SqliteDb,
  id: string,
  input: UpdateLorebookInput,
): LorebookDto {
  const now = nextWriteTimestampMs();

  return runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT * FROM lorebooks WHERE id = ?")
      .get(id) as LorebookRow | undefined;

    if (!existing) {
      throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
    }

    if (
      input.expectedVersion !== undefined &&
      existing.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "Lorebook was updated elsewhere; reload before saving.",
      );
    }

    let nextCharacterId = existing.character_id;
    if (input.characterId !== undefined) {
      if (input.characterId !== null) {
        const targetChar = getCharacterById(conn, input.characterId);
        if (!targetChar) {
          throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
        }
      }
      nextCharacterId = input.characterId;
    }

    const nextName = input.name ?? existing.name;
    const nextDescription = input.description ?? existing.description;
    const nextScanDepth = input.scanDepth ?? existing.scan_depth;
    const nextTokenBudget = input.tokenBudget ?? existing.token_budget;
    const nextRecursiveScanning =
      input.recursiveScanning !== undefined
        ? input.recursiveScanning
          ? 1
          : 0
        : existing.recursive_scanning;
    const nextEnabled =
      input.enabled !== undefined ? (input.enabled ? 1 : 0) : existing.enabled;
    const nextStaticPrefixMode =
      input.staticPrefixMode !== undefined
        ? normalizeStaticPrefixMode(input.staticPrefixMode)
        : normalizeStaticPrefixMode(existing.static_prefix_mode);

    if (input.expectedVersion !== undefined) {
      const result = conn
        .prepare(
          `UPDATE lorebooks
           SET name = ?, description = ?, character_id = ?, scan_depth = ?, token_budget = ?,
               recursive_scanning = ?, enabled = ?, static_prefix_mode = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextName,
          nextDescription,
          nextCharacterId,
          nextScanDepth,
          nextTokenBudget,
          nextRecursiveScanning,
          nextEnabled,
          nextStaticPrefixMode,
          now,
          id,
          input.expectedVersion,
        );
      if (result.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Lorebook was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE lorebooks
           SET name = ?, description = ?, character_id = ?, scan_depth = ?, token_budget = ?,
               recursive_scanning = ?, enabled = ?, static_prefix_mode = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(
          nextName,
          nextDescription,
          nextCharacterId,
          nextScanDepth,
          nextTokenBudget,
          nextRecursiveScanning,
          nextEnabled,
          nextStaticPrefixMode,
          now,
          id,
        );
    }

    if (nextName !== existing.name || nextCharacterId !== existing.character_id) {
      conn
        .prepare("DELETE FROM lorebook_entry_embeddings WHERE lorebook_id = ?")
        .run(id);
    }

    const updated = conn
      .prepare("SELECT * FROM lorebooks WHERE id = ?")
      .get(id) as LorebookRow;
    return bookRowToDto(updated, loadEntriesForBook(conn, id));
  });
}

export function invalidateCharacterLorebookEmbeddingsInTx(
  conn: SqliteDb,
  characterId: string,
): void {
  conn
    .prepare(
      `DELETE FROM lorebook_entry_embeddings
       WHERE lorebook_id IN (SELECT id FROM lorebooks WHERE character_id = ?)`,
    )
    .run(characterId);
}

export function deleteLorebook(db: SqliteDb, id: string): void {
  const deleted = runImmediateTransaction(db, (conn) => {
    const result = conn.prepare("DELETE FROM lorebooks WHERE id = ?").run(id);
    return result.changes;
  });

  if (deleted === 0) {
    throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
  }
}

export function createLorebookEntry(
  db: SqliteDb,
  lorebookId: string,
  input: CreateLorebookEntryInput,
): LorebookEntryDto {
  const id = createId("lbe");
  const now = nextWriteTimestampMs();

  const created = runImmediateTransaction(db, (conn) => {
    const parent = conn
      .prepare("SELECT id FROM lorebooks WHERE id = ?")
      .get(lorebookId) as { id: string } | undefined;

    if (!parent) {
      throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
    }

    conn
      .prepare(
        `INSERT INTO lorebook_entries (
          id, lorebook_id, uid, name, keys_json, secondary_keys_json, content,
          enabled, constant, selective, selective_logic, use_regex, case_sensitive,
          match_whole_words, prevent_recursion, exclude_recursion,
          insertion_order, position, depth, sticky, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        lorebookId,
        id,
        input.name,
        JSON.stringify(input.keys),
        JSON.stringify(input.secondaryKeys),
        input.content,
        input.enabled ? 1 : 0,
        input.constant ? 1 : 0,
        input.selective ? 1 : 0,
        normalizeSelectiveLogic(input.selectiveLogic),
        input.useRegex ? 1 : 0,
        input.caseSensitive ? 1 : 0,
        input.matchWholeWords ? 1 : 0,
        input.preventRecursion ? 1 : 0,
        input.excludeRecursion ? 1 : 0,
        normalizeInsertionOrder(input.insertionOrder, 100),
        input.position,
        normalizeDepth(input.depth),
        input.sticky,
        now,
        now,
      );

    conn
      .prepare("UPDATE lorebooks SET updated_at_ms = ? WHERE id = ?")
      .run(now, lorebookId);

    return conn
      .prepare("SELECT * FROM lorebook_entries WHERE id = ?")
      .get(id) as LorebookEntryRow;
  });

  return entryRowToDto(created);
}

export function updateLorebookEntry(
  db: SqliteDb,
  entryId: string,
  input: UpdateLorebookEntryInput,
): LorebookEntryDto {
  const now = nextWriteTimestampMs();

  const updated = runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT * FROM lorebook_entries WHERE id = ?")
      .get(entryId) as LorebookEntryRow | undefined;

    if (!existing) {
      throw new AppError(
        404,
        "LOREBOOK_ENTRY_NOT_FOUND",
        "Lorebook entry not found.",
      );
    }

    const nextName = input.name ?? existing.name;
    const nextKeysJson =
      input.keys !== undefined ? JSON.stringify(input.keys) : existing.keys_json;
    const nextSecondaryKeysJson =
      input.secondaryKeys !== undefined
        ? JSON.stringify(input.secondaryKeys)
        : existing.secondary_keys_json;
    const nextContent = input.content ?? existing.content;
    const nextEnabled =
      input.enabled !== undefined ? (input.enabled ? 1 : 0) : existing.enabled;
    const nextConstant =
      input.constant !== undefined
        ? input.constant
          ? 1
          : 0
        : existing.constant;
    const nextSelective =
      input.selective !== undefined
        ? input.selective
          ? 1
          : 0
        : existing.selective;
    const nextSelectiveLogic =
      input.selectiveLogic !== undefined
        ? normalizeSelectiveLogic(input.selectiveLogic)
        : existing.selective_logic;
    const nextUseRegex =
      input.useRegex !== undefined
        ? input.useRegex
          ? 1
          : 0
        : existing.use_regex;
    const nextCaseSensitive =
      input.caseSensitive !== undefined
        ? input.caseSensitive
          ? 1
          : 0
        : existing.case_sensitive;
    const nextMatchWholeWords =
      input.matchWholeWords !== undefined
        ? input.matchWholeWords
          ? 1
          : 0
        : existing.match_whole_words;
    const nextPreventRecursion =
      input.preventRecursion !== undefined
        ? input.preventRecursion
          ? 1
          : 0
        : existing.prevent_recursion;
    const nextExcludeRecursion =
      input.excludeRecursion !== undefined
        ? input.excludeRecursion
          ? 1
          : 0
        : existing.exclude_recursion;
    const nextInsertionOrder = normalizeInsertionOrder(
      input.insertionOrder,
      existing.insertion_order,
    );
    const nextPosition = input.position ?? existing.position;
    const nextDepth =
      input.depth !== undefined ? normalizeDepth(input.depth) : existing.depth;
    const nextSticky = input.sticky ?? existing.sticky;

    conn
      .prepare(
        `UPDATE lorebook_entries
         SET name = ?, keys_json = ?, secondary_keys_json = ?, content = ?,
             enabled = ?, constant = ?, selective = ?, selective_logic = ?,
             use_regex = ?, case_sensitive = ?, match_whole_words = ?,
             prevent_recursion = ?, exclude_recursion = ?,
             insertion_order = ?, position = ?, depth = ?, sticky = ?,
             updated_at_ms = ?
         WHERE id = ?`,
      )
      .run(
        nextName,
        nextKeysJson,
        nextSecondaryKeysJson,
        nextContent,
        nextEnabled,
        nextConstant,
        nextSelective,
        nextSelectiveLogic,
        nextUseRegex,
        nextCaseSensitive,
        nextMatchWholeWords,
        nextPreventRecursion,
        nextExcludeRecursion,
        nextInsertionOrder,
        nextPosition,
        nextDepth,
        nextSticky,
        now,
        entryId,
      );

    if (
      nextName !== existing.name ||
      nextKeysJson !== existing.keys_json ||
      nextContent !== existing.content ||
      nextEnabled !== 1 ||
      nextContent.trim().length === 0
    ) {
      conn
        .prepare("DELETE FROM lorebook_entry_embeddings WHERE entry_id = ?")
        .run(entryId);
    }

    conn
      .prepare("UPDATE lorebooks SET updated_at_ms = ? WHERE id = ?")
      .run(now, existing.lorebook_id);

    return conn
      .prepare("SELECT * FROM lorebook_entries WHERE id = ?")
      .get(entryId) as LorebookEntryRow;
  });

  return entryRowToDto(updated);
}

export function deleteLorebookEntry(db: SqliteDb, entryId: string): void {
  const now = nextWriteTimestampMs();

  const deleted = runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT lorebook_id FROM lorebook_entries WHERE id = ?")
      .get(entryId) as { lorebook_id: string } | undefined;

    if (!existing) {
      return 0;
    }

    const result = conn
      .prepare("DELETE FROM lorebook_entries WHERE id = ?")
      .run(entryId);

    if (result.changes > 0) {
      conn
        .prepare("UPDATE lorebooks SET updated_at_ms = ? WHERE id = ?")
        .run(now, existing.lorebook_id);
    }

    return result.changes;
  });

  if (deleted === 0) {
    throw new AppError(
      404,
      "LOREBOOK_ENTRY_NOT_FOUND",
      "Lorebook entry not found.",
    );
  }
}

/**
 * Single-writer in-transaction helper: idempotently creates or updates the
 * character-linked lorebook extracted from an imported SillyTavern card's
 * `character_book` using the caller's active `BEGIN IMMEDIATE` connection.
 */
export function syncEmbeddedCharacterBookInTx(
  conn: SqliteDb,
  characterId: string,
  book: EmbeddedCharacterBook,
): LorebookDto {
  const now = nextWriteTimestampMs();
  const character = getCharacterById(conn, characterId);
  if (!character) {
    throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
  }

    const trimmedName = book.name.trim();
    const normalizedName = (
      trimmedName.length > 0 ? trimmedName : `${character.name} Lorebook`
    ).slice(0, 120);
    const normalizedDescription = book.description;
    const normalizedScanDepth = clampInt(book.scanDepth, 8, 1, 100);
    const normalizedTokenBudget = clampInt(
      book.tokenBudget,
      DEFAULT_IMPORTED_LOREBOOK_TOKEN_BUDGET,
      64,
      32_768,
    );
    const normalizedRecursive = book.recursiveScanning ? 1 : 0;

    const existingBook = conn
      .prepare(
        `SELECT * FROM lorebooks
         WHERE character_id = ? AND source_kind = 'embedded'
         ORDER BY created_at_ms ASC, id ASC
         LIMIT 1`,
      )
      .get(characterId) as LorebookRow | undefined;

    let lorebookId: string;
    let bookCreatedNow = false;
    let metadataChanged = false;

    if (!existingBook) {
      lorebookId = createId("lbk");
      bookCreatedNow = true;
      conn
        .prepare(
          `INSERT INTO lorebooks (
            id, name, description, character_id, source_kind, scan_depth, token_budget,
            recursive_scanning, enabled, version, created_at_ms, updated_at_ms
          ) VALUES (?, ?, ?, ?, 'embedded', ?, ?, ?, 1, 1, ?, ?)`,
        )
        .run(
          lorebookId,
          normalizedName,
          normalizedDescription,
          characterId,
          normalizedScanDepth,
          normalizedTokenBudget,
          normalizedRecursive,
          now,
          now,
        );
    } else {
      lorebookId = existingBook.id;
      if (existingBook.name !== normalizedName) {
        conn
          .prepare("DELETE FROM lorebook_entry_embeddings WHERE lorebook_id = ?")
          .run(lorebookId);
      }
      metadataChanged =
        existingBook.name !== normalizedName ||
        existingBook.description !== normalizedDescription ||
        existingBook.scan_depth !== normalizedScanDepth ||
        existingBook.token_budget !== normalizedTokenBudget ||
        existingBook.recursive_scanning !== normalizedRecursive;
    }

    const existingRows = conn
      .prepare(
        `SELECT * FROM lorebook_entries
         WHERE lorebook_id = ?
         ORDER BY created_at_ms ASC, id ASC`,
      )
      .all(lorebookId) as LorebookEntryRow[];

    const existingByUid = new Map<string, LorebookEntryRow>();
    const duplicateIdsToDelete: string[] = [];
    for (const row of existingRows) {
      if (row.uid.length > 0 && !existingByUid.has(row.uid)) {
        existingByUid.set(row.uid, row);
      } else {
        duplicateIdsToDelete.push(row.id);
      }
    }

    const seenUids = new Set<string>();
    let entriesMutated = false;

    const insertEntryStmt = conn.prepare(
      `INSERT INTO lorebook_entries (
        id, lorebook_id, uid, name, keys_json, secondary_keys_json, content,
        enabled, constant, selective, selective_logic, use_regex, case_sensitive,
        match_whole_words, prevent_recursion, exclude_recursion,
        insertion_order, position, depth, sticky, created_at_ms, updated_at_ms
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );

    const updateEntryStmt = conn.prepare(
      `UPDATE lorebook_entries
       SET name = ?, keys_json = ?, secondary_keys_json = ?, content = ?,
           enabled = ?, constant = ?, selective = ?, selective_logic = ?,
           use_regex = ?, case_sensitive = ?, match_whole_words = ?,
           prevent_recursion = ?, exclude_recursion = ?,
           insertion_order = ?, position = ?, depth = ?, sticky = ?,
           updated_at_ms = ?
       WHERE id = ?`,
    );

    for (let index = 0; index < book.entries.length; index++) {
      const incoming = book.entries[index];
      if (!incoming) {
        continue;
      }

      const rawUid = incoming.uid.trim();
      let uid = rawUid.length > 0 ? rawUid : `entry_${index}`;
      if (seenUids.has(uid)) {
        let suffix = index;
        while (seenUids.has(`${uid}#${suffix}`)) {
          suffix += 1;
        }
        uid = `${uid}#${suffix}`;
      }
      seenUids.add(uid);

      const keysJson = JSON.stringify(incoming.keys);
      const secondaryKeysJson = JSON.stringify(incoming.secondaryKeys);
      const enabledInt = incoming.enabled ? 1 : 0;
      const constantInt = incoming.constant ? 1 : 0;
      const selectiveInt = incoming.selective ? 1 : 0;
      const selectiveLogicInt = normalizeSelectiveLogic(incoming.selectiveLogic);
      const useRegexInt = incoming.useRegex ? 1 : 0;
      const caseSensitiveInt = incoming.caseSensitive ? 1 : 0;
      const matchWholeWordsInt = incoming.matchWholeWords ? 1 : 0;
      const preventRecursionInt = incoming.preventRecursion ? 1 : 0;
      const excludeRecursionInt = incoming.excludeRecursion ? 1 : 0;
      const insertionOrder = normalizeInsertionOrder(
        incoming.insertionOrder,
        100,
      );
      const position =
        incoming.position.trim().length > 0 ? incoming.position : "before_char";
      const depthVal = normalizeDepth(incoming.depth);
      const sticky = clampInt(incoming.sticky, 0, 0, 100);

      const existingEntry = existingByUid.get(uid);
      if (existingEntry) {
        const entryChanged =
          existingEntry.name !== incoming.name ||
          existingEntry.keys_json !== keysJson ||
          existingEntry.secondary_keys_json !== secondaryKeysJson ||
          existingEntry.content !== incoming.content ||
          existingEntry.enabled !== enabledInt ||
          existingEntry.constant !== constantInt ||
          existingEntry.selective !== selectiveInt ||
          existingEntry.selective_logic !== selectiveLogicInt ||
          existingEntry.use_regex !== useRegexInt ||
          existingEntry.case_sensitive !== caseSensitiveInt ||
          existingEntry.match_whole_words !== matchWholeWordsInt ||
          existingEntry.prevent_recursion !== preventRecursionInt ||
          existingEntry.exclude_recursion !== excludeRecursionInt ||
          existingEntry.insertion_order !== insertionOrder ||
          existingEntry.position !== position ||
          existingEntry.depth !== depthVal ||
          existingEntry.sticky !== sticky;

        if (entryChanged) {
          updateEntryStmt.run(
            incoming.name,
            keysJson,
            secondaryKeysJson,
            incoming.content,
            enabledInt,
            constantInt,
            selectiveInt,
            selectiveLogicInt,
            useRegexInt,
            caseSensitiveInt,
            matchWholeWordsInt,
            preventRecursionInt,
            excludeRecursionInt,
            insertionOrder,
            position,
            depthVal,
            sticky,
            now,
            existingEntry.id,
          );
          if (
            existingEntry.name !== incoming.name ||
            existingEntry.keys_json !== keysJson ||
            existingEntry.content !== incoming.content ||
            enabledInt !== 1 ||
            incoming.content.trim().length === 0
          ) {
            conn
              .prepare("DELETE FROM lorebook_entry_embeddings WHERE entry_id = ?")
              .run(existingEntry.id);
          }
          entriesMutated = true;
        }
      } else {
        const entryTs = nextWriteTimestampMs();
        insertEntryStmt.run(
          createId("lbe"),
          lorebookId,
          uid,
          incoming.name,
          keysJson,
          secondaryKeysJson,
          incoming.content,
          enabledInt,
          constantInt,
          selectiveInt,
          selectiveLogicInt,
          useRegexInt,
          caseSensitiveInt,
          matchWholeWordsInt,
          preventRecursionInt,
          excludeRecursionInt,
          insertionOrder,
          position,
          depthVal,
          sticky,
          entryTs,
          entryTs,
        );
        entriesMutated = true;
      }
    }

    const deleteEntryStmt = conn.prepare(
      "DELETE FROM lorebook_entries WHERE id = ?",
    );
    for (const [uid, existingEntry] of existingByUid.entries()) {
      if (!seenUids.has(uid)) {
        deleteEntryStmt.run(existingEntry.id);
        entriesMutated = true;
      }
    }
    for (const duplicateId of duplicateIdsToDelete) {
      deleteEntryStmt.run(duplicateId);
      entriesMutated = true;
    }

    if (!bookCreatedNow && (metadataChanged || entriesMutated)) {
      conn
        .prepare(
          `UPDATE lorebooks
           SET name = ?, description = ?, scan_depth = ?, token_budget = ?,
               recursive_scanning = ?, version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(
          normalizedName,
          normalizedDescription,
          normalizedScanDepth,
          normalizedTokenBudget,
          normalizedRecursive,
          now,
          lorebookId,
        );
    }

    const finalBook = conn
      .prepare("SELECT * FROM lorebooks WHERE id = ?")
      .get(lorebookId) as LorebookRow;
    return bookRowToDto(finalBook, loadEntriesForBook(conn, lorebookId));
}

/**
 * Idempotently creates or updates the character-linked lorebook extracted from
 * an imported SillyTavern card's `character_book`. Preserves lorebook and entry
 * IDs across identical or incremental re-syncs without creating duplicates.
 */
export function syncEmbeddedCharacterBook(
  db: SqliteDb,
  characterId: string,
  book: EmbeddedCharacterBook,
): LorebookDto {
  return runImmediateTransaction(db, (conn) =>
    syncEmbeddedCharacterBookInTx(conn, characterId, book),
  );
}

function deriveImportedBookName(
  parsedName: string,
  nameOverride?: string,
  filename?: string,
): string {
  const explicit = nameOverride?.trim() ?? "";
  if (explicit.length > 0) {
    return explicit.slice(0, 120);
  }
  const fromBook = parsedName.trim();
  if (fromBook.length > 0) {
    return fromBook.slice(0, 120);
  }
  const rawFilename = filename?.trim() ?? "";
  if (rawFilename.length > 0) {
    const baseName = rawFilename.split(/[/\\]/).pop() ?? rawFilename;
    const stem = baseName.replace(/\.json$/i, "").trim();
    if (stem.length > 0) {
      return stem.slice(0, 120);
    }
  }
  return "导入的世界书";
}

/**
 * Imports a standalone SillyTavern World Info JSON buffer (`{ entries: {...} }`,
 * `{ entries: [...] }`, or bare `[...]`) atomically inside a single `BEGIN IMMEDIATE`
 * transaction, capped at 5 MiB.
 */
export function importLorebookBuffer(
  db: SqliteDb,
  opts: ImportLorebookOptions,
): LorebookDto {
  if (opts.buffer.byteLength > MAX_LOREBOOK_IMPORT_BYTES) {
    throw new AppError(
      413,
      "PAYLOAD_TOO_LARGE",
      "Lorebook file exceeds the 5 MiB maximum size limit.",
    );
  }
  if (opts.buffer.byteLength === 0) {
    throw new AppError(
      400,
      "INVALID_LOREBOOK_JSON",
      "Uploaded lorebook JSON payload is empty.",
    );
  }

  let rawObj: unknown;
  try {
    const text = Buffer.from(
      opts.buffer.buffer,
      opts.buffer.byteOffset,
      opts.buffer.byteLength,
    ).toString("utf8");
    rawObj = JSON.parse(text);
  } catch {
    throw new AppError(
      400,
      "INVALID_LOREBOOK_JSON",
      "Uploaded lorebook payload is not valid UTF-8 JSON.",
    );
  }

  const parsed = parseStandaloneLorebookJson(rawObj);
  const resolvedName = deriveImportedBookName(
    parsed.name,
    opts.nameOverride,
    opts.filename,
  );
  const scanDepth = clampInt(parsed.scanDepth, 8, 1, 100);
  const tokenBudget = clampInt(
    parsed.tokenBudget,
    DEFAULT_IMPORTED_LOREBOOK_TOKEN_BUDGET,
    64,
    32_768,
  );
  const recursiveScanning = parsed.recursiveScanning ? 1 : 0;
  const rawCharId = opts.characterId?.trim() ?? "";
  const resolvedCharacterId = rawCharId.length > 0 ? rawCharId : null;

  return runImmediateTransaction(db, (conn) => {
    if (resolvedCharacterId !== null) {
      const character = getCharacterById(conn, resolvedCharacterId);
      if (!character) {
        throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
      }
    }

    const lorebookId = createId("lbk");
    const now = nextWriteTimestampMs();

    conn
      .prepare(
        `INSERT INTO lorebooks (
          id, name, description, character_id, source_kind, scan_depth, token_budget,
          recursive_scanning, enabled, version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, 'imported', ?, ?, ?, 1, 1, ?, ?)`,
      )
      .run(
        lorebookId,
        resolvedName,
        parsed.description,
        resolvedCharacterId,
        scanDepth,
        tokenBudget,
        recursiveScanning,
        now,
        now,
      );

    const insertEntryStmt = conn.prepare(
      `INSERT INTO lorebook_entries (
        id, lorebook_id, uid, name, keys_json, secondary_keys_json, content,
        enabled, constant, selective, selective_logic, use_regex, case_sensitive,
        match_whole_words, prevent_recursion, exclude_recursion,
        insertion_order, position, depth, sticky, created_at_ms, updated_at_ms
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );

    const seenUids = new Set<string>();
    for (let index = 0; index < parsed.entries.length; index += 1) {
      const incoming = parsed.entries[index];
      if (!incoming) {
        continue;
      }
      const rawUid = incoming.uid.trim();
      let uid = rawUid.length > 0 ? rawUid : String(index);
      if (seenUids.has(uid)) {
        let suffix = index;
        while (seenUids.has(`${uid}#${String(suffix)}`)) {
          suffix += 1;
        }
        uid = `${uid}#${String(suffix)}`;
      }
      seenUids.add(uid);

      const entryTs = nextWriteTimestampMs();
      insertEntryStmt.run(
        createId("lbe"),
        lorebookId,
        uid,
        incoming.name.slice(0, 200),
        JSON.stringify(incoming.keys),
        JSON.stringify(incoming.secondaryKeys),
        incoming.content,
        incoming.enabled ? 1 : 0,
        incoming.constant ? 1 : 0,
        incoming.selective ? 1 : 0,
        normalizeSelectiveLogic(incoming.selectiveLogic),
        incoming.useRegex ? 1 : 0,
        incoming.caseSensitive ? 1 : 0,
        incoming.matchWholeWords ? 1 : 0,
        incoming.preventRecursion ? 1 : 0,
        incoming.excludeRecursion ? 1 : 0,
        normalizeInsertionOrder(incoming.insertionOrder, 100),
        incoming.position.trim().length > 0 ? incoming.position : "before_char",
        normalizeDepth(incoming.depth),
        clampInt(incoming.sticky, 0, 0, 100),
        entryTs,
        entryTs,
      );
    }

    const createdBook = conn
      .prepare("SELECT * FROM lorebooks WHERE id = ?")
      .get(lorebookId) as LorebookRow;
    return bookRowToDto(createdBook, loadEntriesForBook(conn, lorebookId));
  });
}

export function exportLorebookJson(
  db: SqliteDb,
  id: string,
): ExportedLorebookJson {
  const book = getLorebookById(db, id);
  if (!book) {
    throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
  }
  return {
    filename: sanitizeExportFilename(book.name, "json", "lorebook"),
    json: JSON.stringify(serializeStWorldInfoJson(book), null, 2),
  };
}

/**
 * Read-only query facade for character card export sync: prefers the character's
 * `embedded` lorebook, falling back to the earliest linked `imported`/`manual` book.
 */
export function getPrimaryCharacterLorebook(
  db: SqliteDb,
  characterId: string,
): LorebookDto | null {
  const row = db
    .prepare(
      `SELECT * FROM lorebooks
       WHERE character_id = ?
       ORDER BY CASE source_kind WHEN 'embedded' THEN 0 WHEN 'imported' THEN 1 ELSE 2 END ASC,
                created_at_ms ASC, id ASC
       LIMIT 1`,
    )
    .get(characterId) as LorebookRow | undefined;
  if (!row) {
    return null;
  }
  return bookRowToDto(row, loadEntriesForBook(db, row.id));
}
