import {
  type CharacterDto,
  type CharacterSpecVersion,
  type CreateCharacterInput,
  type CreatePersonaInput,
  type EmbeddedCharacterBook,
  EmbeddedCharacterBookSchema,
  type LorebookDto,
  type UpdateCharacterInput,
  type UpdatePersonaInput,
  type UserPersonaDto,
} from "@parallax/shared";
import * as v from "valibot";
import type { SqliteDb } from "../../db/database.ts";
import { runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { sanitizeExportFilename as sanitizeSharedExportFilename } from "../../lib/http-transfer.ts";
import { createId } from "../../lib/ids.ts";
import { syncRawCardCharacterBook } from "../../lib/st-book-codec.ts";
import {
  MAX_CHARACTER_CARD_BYTES,
  type ParsedCharacterCard,
  buildDefaultRawCardJson,
  encodeCharacterPng,
  isPngBuffer,
  parseCharacterCardJson,
  parseCharacterPng,
  patchRawCardJson,
} from "./card-codec.ts";

export interface CharacterServiceDeps {
  readonly db: SqliteDb;
  readonly onCharacterBookExtractedInTx?: (
    conn: SqliteDb,
    characterId: string,
    book: EmbeddedCharacterBook,
  ) => void;
  readonly onCharacterBookExtracted?: (
    characterId: string,
    book: EmbeddedCharacterBook,
  ) => void;
  readonly onCharacterRenamedInTx?: (
    conn: SqliteDb,
    characterId: string,
  ) => void;
  readonly onCharacterRenamed?: (characterId: string) => void;
  readonly onBeforeDeleteCharacterInTx?: (
    conn: SqliteDb,
    characterId: string,
  ) => void;
  readonly getCharacterExportBook?: (
    db: SqliteDb,
    characterId: string,
  ) => LorebookDto | null;
  readonly isCharacterStreaming?: (characterId: string) => boolean;
}

export interface ImportCharacterOptions {
  readonly buffer: Uint8Array;
  readonly filename?: string;
  readonly contentType?: string;
}

export interface ExportedCharacterJson {
  readonly filename: string;
  readonly rawCardJson: string;
}

export interface ExportedCharacterPng {
  readonly filename: string;
  readonly buffer: Uint8Array;
}

interface CharacterSummaryRow {
  id: string;
  name: string;
  description: string;
  personality: string;
  scenario: string;
  first_mes: string;
  alternate_greetings_json: string;
  mes_example: string;
  creator_notes: string;
  system_prompt: string;
  post_history_instructions: string;
  tags_json: string;
  creator: string;
  character_version: string;
  spec_version: CharacterSpecVersion;
  embedded_book_json: string | null;
  has_avatar: number;
  version: number;
  created_at_ms: number;
  updated_at_ms: number;
}

interface CharacterWriteRow extends CharacterSummaryRow {
  raw_card_json: string;
}

interface PersonaRow {
  id: string;
  name: string;
  description: string;
  is_default: number;
  version: number;
  created_at_ms: number;
  updated_at_ms: number;
}

const CHARACTER_SUMMARY_SELECT = `
  SELECT
    id,
    name,
    description,
    personality,
    scenario,
    first_mes,
    alternate_greetings_json,
    mes_example,
    creator_notes,
    system_prompt,
    post_history_instructions,
    tags_json,
    creator,
    character_version,
    spec_version,
    embedded_book_json,
    CASE WHEN avatar_png IS NOT NULL AND length(avatar_png) > 0 THEN 1 ELSE 0 END AS has_avatar,
    version,
    created_at_ms,
    updated_at_ms
  FROM characters
`;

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

function parseEmbeddedBookJson(raw: string | null): EmbeddedCharacterBook | null {
  if (!raw) {
    return null;
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    const result = v.safeParse(EmbeddedCharacterBookSchema, parsed);
    return result.success ? result.output : null;
  } catch {
    return null;
  }
}

function characterRowToDto(row: CharacterSummaryRow): CharacterDto {
  const hasAvatar = row.has_avatar === 1;
  const embeddedBook = parseEmbeddedBookJson(row.embedded_book_json);

  return {
    id: row.id,
    name: row.name,
    description: row.description,
    personality: row.personality,
    scenario: row.scenario,
    firstMes: row.first_mes,
    alternateGreetings: parseStringArrayJson(row.alternate_greetings_json),
    mesExample: row.mes_example,
    creatorNotes: row.creator_notes,
    systemPrompt: row.system_prompt,
    postHistoryInstructions: row.post_history_instructions,
    tags: parseStringArrayJson(row.tags_json),
    creator: row.creator,
    characterVersion: row.character_version,
    specVersion: row.spec_version,
    hasAvatar,
    avatarUrl: hasAvatar ? `/api/characters/${row.id}/avatar` : null,
    embeddedBookEntryCount: embeddedBook ? embeddedBook.entries.length : 0,
    embeddedBook,
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

function personaRowToDto(row: PersonaRow): UserPersonaDto {
  return {
    id: row.id,
    name: row.name,
    description: row.description,
    isDefault: row.is_default === 1,
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
  };
}

export function sanitizeExportFilename(name: string, ext: "json" | "png"): string {
  return sanitizeSharedExportFilename(name, ext, "character");
}

export function ensureDefaultPersona(db: SqliteDb): void {
  const now = Date.now();
  runImmediateTransaction(db, (conn) => {
    const countRow = conn
      .prepare("SELECT COUNT(*) AS count FROM user_personas")
      .get() as { count: number };
    if (countRow.count > 0) {
      return;
    }

    conn
      .prepare(
        `INSERT INTO user_personas
          (id, name, description, is_default, version, created_at_ms, updated_at_ms)
         VALUES (?, ?, '', 1, 1, ?, ?)`,
      )
      .run(createId("pers"), "旅人", now, now);
  });
}

export function listCharacters(db: SqliteDb): CharacterDto[] {
  const rows = db
    .prepare(
      `${CHARACTER_SUMMARY_SELECT} ORDER BY updated_at_ms DESC, created_at_ms DESC`,
    )
    .all() as CharacterSummaryRow[];
  return rows.map(characterRowToDto);
}

export function getCharacterById(db: SqliteDb, id: string): CharacterDto | null {
  const row = db
    .prepare(`${CHARACTER_SUMMARY_SELECT} WHERE id = ?`)
    .get(id) as CharacterSummaryRow | undefined;
  return row ? characterRowToDto(row) : null;
}

export function getCharacterRawCard(db: SqliteDb, id: string): string | null {
  const row = db
    .prepare("SELECT raw_card_json FROM characters WHERE id = ?")
    .get(id) as { raw_card_json: string } | undefined;
  return row ? row.raw_card_json : null;
}

export function getCharacterAvatarPng(
  db: SqliteDb,
  id: string,
): Uint8Array | null {
  const row = db
    .prepare("SELECT avatar_png FROM characters WHERE id = ?")
    .get(id) as { avatar_png: Buffer | null } | undefined;
  if (!row || !row.avatar_png || row.avatar_png.byteLength === 0) {
    return null;
  }
  return new Uint8Array(row.avatar_png);
}

export function createCharacter(
  deps: CharacterServiceDeps,
  input: CreateCharacterInput,
): CharacterDto {
  const id = createId("char");
  const now = Date.now();
  const rawCardJson = buildDefaultRawCardJson(input);

  const created = runImmediateTransaction(deps.db, (conn) => {
    conn
      .prepare(
        `INSERT INTO characters (
          id, name, description, personality, scenario, first_mes,
          alternate_greetings_json, mes_example, creator_notes, system_prompt,
          post_history_instructions, tags_json, creator, character_version,
          spec_version, embedded_book_json, raw_card_json, avatar_png,
          version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'v2', NULL, ?, NULL, 1, ?, ?)`,
      )
      .run(
        id,
        input.name,
        input.description,
        input.personality,
        input.scenario,
        input.firstMes,
        JSON.stringify(input.alternateGreetings),
        input.mesExample,
        input.creatorNotes,
        input.systemPrompt,
        input.postHistoryInstructions,
        JSON.stringify(input.tags),
        input.creator,
        input.characterVersion,
        rawCardJson,
        now,
        now,
      );

    return conn
      .prepare(`${CHARACTER_SUMMARY_SELECT} WHERE id = ?`)
      .get(id) as CharacterSummaryRow;
  });

  return characterRowToDto(created);
}

function isDeclaredPng(filename?: string, contentType?: string): boolean {
  const lowerType = (contentType ?? "").toLowerCase();
  const lowerName = (filename ?? "").toLowerCase();
  return lowerType.includes("image/png") || lowerName.endsWith(".png");
}

function isDeclaredOtherImage(contentType?: string): boolean {
  const lowerType = (contentType ?? "").toLowerCase();
  return lowerType.startsWith("image/") && !lowerType.includes("image/png");
}

export function importCharacterBuffer(
  deps: CharacterServiceDeps,
  opts: ImportCharacterOptions,
): CharacterDto {
  const { buffer, filename, contentType } = opts;

  if (buffer.byteLength > MAX_CHARACTER_CARD_BYTES) {
    throw new AppError(
      413,
      "PAYLOAD_TOO_LARGE",
      "Character card file exceeds the 20 MB maximum size limit.",
    );
  }

  if (buffer.byteLength === 0) {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "Uploaded character card payload is empty.",
    );
  }

  let parsed: ParsedCharacterCard;
  let avatarBlob: Buffer | null = null;

  if (isPngBuffer(buffer)) {
    parsed = parseCharacterPng(buffer);
    avatarBlob = Buffer.from(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  } else if (
    isDeclaredPng(filename, contentType) ||
    isDeclaredOtherImage(contentType)
  ) {
    throw new AppError(
      400,
      "INVALID_PNG",
      "Uploaded file does not have a valid PNG magic signature.",
    );
  } else {
    let rawObj: unknown;
    try {
      const jsonText = Buffer.from(
        buffer.buffer,
        buffer.byteOffset,
        buffer.byteLength,
      ).toString("utf8");
      rawObj = JSON.parse(jsonText);
    } catch {
      throw new AppError(
        400,
        "INVALID_CHARACTER_CARD",
        "Uploaded payload is neither a valid PNG character card nor valid JSON.",
      );
    }
    parsed = parseCharacterCardJson(rawObj);
  }

  const id = createId("char");
  const now = Date.now();
  const embeddedBookJson = parsed.embeddedBook
    ? JSON.stringify(parsed.embeddedBook)
    : null;

  const created = runImmediateTransaction(deps.db, (conn) => {
    conn
      .prepare(
        `INSERT INTO characters (
          id, name, description, personality, scenario, first_mes,
          alternate_greetings_json, mes_example, creator_notes, system_prompt,
          post_history_instructions, tags_json, creator, character_version,
          spec_version, embedded_book_json, raw_card_json, avatar_png,
          version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(
        id,
        parsed.name,
        parsed.description,
        parsed.personality,
        parsed.scenario,
        parsed.firstMes,
        JSON.stringify(parsed.alternateGreetings),
        parsed.mesExample,
        parsed.creatorNotes,
        parsed.systemPrompt,
        parsed.postHistoryInstructions,
        JSON.stringify(parsed.tags),
        parsed.creator,
        parsed.characterVersion,
        parsed.specVersion,
        embeddedBookJson,
        parsed.rawCardJson,
        avatarBlob,
        now,
        now,
      );

    if (parsed.embeddedBook && deps.onCharacterBookExtractedInTx) {
      deps.onCharacterBookExtractedInTx(conn, id, parsed.embeddedBook);
    }

    return conn
      .prepare(`${CHARACTER_SUMMARY_SELECT} WHERE id = ?`)
      .get(id) as CharacterSummaryRow;
  });

  if (parsed.embeddedBook && deps.onCharacterBookExtracted) {
    deps.onCharacterBookExtracted(created.id, parsed.embeddedBook);
  }

  return characterRowToDto(created);
}

export function updateCharacter(
  deps: CharacterServiceDeps,
  id: string,
  input: UpdateCharacterInput,
): CharacterDto {
  const now = Date.now();

  const updated = runImmediateTransaction(deps.db, (conn) => {
    const existing = conn
      .prepare(
        `SELECT
          id, name, description, personality, scenario, first_mes,
          alternate_greetings_json, mes_example, creator_notes, system_prompt,
          post_history_instructions, tags_json, creator, character_version,
          spec_version, embedded_book_json, raw_card_json,
          CASE WHEN avatar_png IS NOT NULL AND length(avatar_png) > 0 THEN 1 ELSE 0 END AS has_avatar,
          version, created_at_ms, updated_at_ms
         FROM characters WHERE id = ?`,
      )
      .get(id) as CharacterWriteRow | undefined;

    if (!existing) {
      throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
    }

    if (
      input.expectedVersion !== undefined &&
      existing.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "Character was updated elsewhere; reload before saving.",
      );
    }

    const nextName = input.name ?? existing.name;
    const nextDescription = input.description ?? existing.description;
    const nextPersonality = input.personality ?? existing.personality;
    const nextScenario = input.scenario ?? existing.scenario;
    const nextFirstMes = input.firstMes ?? existing.first_mes;
    const nextAltGreetingsJson =
      input.alternateGreetings !== undefined
        ? JSON.stringify(input.alternateGreetings)
        : existing.alternate_greetings_json;
    const nextMesExample = input.mesExample ?? existing.mes_example;
    const nextCreatorNotes = input.creatorNotes ?? existing.creator_notes;
    const nextSystemPrompt = input.systemPrompt ?? existing.system_prompt;
    const nextPostHistory =
      input.postHistoryInstructions ?? existing.post_history_instructions;
    const nextTagsJson =
      input.tags !== undefined ? JSON.stringify(input.tags) : existing.tags_json;
    const nextCreator = input.creator ?? existing.creator;
    const nextCharVersion = input.characterVersion ?? existing.character_version;

    const nextRawCardJson = patchRawCardJson(
      existing.raw_card_json,
      existing.spec_version,
      {
        name: input.name,
        description: input.description,
        personality: input.personality,
        scenario: input.scenario,
        firstMes: input.firstMes,
        alternateGreetings: input.alternateGreetings,
        mesExample: input.mesExample,
        creatorNotes: input.creatorNotes,
        systemPrompt: input.systemPrompt,
        postHistoryInstructions: input.postHistoryInstructions,
        tags: input.tags,
        creator: input.creator,
        characterVersion: input.characterVersion,
      },
    );

    if (input.expectedVersion !== undefined) {
      const result = conn
        .prepare(
          `UPDATE characters
           SET name = ?, description = ?, personality = ?, scenario = ?,
               first_mes = ?, alternate_greetings_json = ?, mes_example = ?,
               creator_notes = ?, system_prompt = ?, post_history_instructions = ?,
               tags_json = ?, creator = ?, character_version = ?,
               raw_card_json = ?, version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextName,
          nextDescription,
          nextPersonality,
          nextScenario,
          nextFirstMes,
          nextAltGreetingsJson,
          nextMesExample,
          nextCreatorNotes,
          nextSystemPrompt,
          nextPostHistory,
          nextTagsJson,
          nextCreator,
          nextCharVersion,
          nextRawCardJson,
          now,
          id,
          input.expectedVersion,
        );
      if (result.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Character was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE characters
           SET name = ?, description = ?, personality = ?, scenario = ?,
               first_mes = ?, alternate_greetings_json = ?, mes_example = ?,
               creator_notes = ?, system_prompt = ?, post_history_instructions = ?,
               tags_json = ?, creator = ?, character_version = ?,
               raw_card_json = ?, version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(
          nextName,
          nextDescription,
          nextPersonality,
          nextScenario,
          nextFirstMes,
          nextAltGreetingsJson,
          nextMesExample,
          nextCreatorNotes,
          nextSystemPrompt,
          nextPostHistory,
          nextTagsJson,
          nextCreator,
          nextCharVersion,
          nextRawCardJson,
          now,
          id,
        );
    }

    if (nextName !== existing.name && deps.onCharacterRenamedInTx) {
      deps.onCharacterRenamedInTx(conn, id);
    }

    const row = conn
      .prepare(`${CHARACTER_SUMMARY_SELECT} WHERE id = ?`)
      .get(id) as CharacterSummaryRow;
    return { row, renamed: nextName !== existing.name };
  });

  if (updated.renamed && deps.onCharacterRenamed) {
    deps.onCharacterRenamed(id);
  }

  return characterRowToDto(updated.row);
}

export function deleteCharacter(
  db: SqliteDb,
  id: string,
  hooks?: {
    readonly onBeforeDeleteCharacterInTx?: (
      conn: SqliteDb,
      characterId: string,
    ) => void;
  },
): void {
  const deleted = runImmediateTransaction(db, (conn) => {
    hooks?.onBeforeDeleteCharacterInTx?.(conn, id);
    const res = conn.prepare("DELETE FROM characters WHERE id = ?").run(id);
    return res.changes;
  });

  if (deleted === 0) {
    throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
  }
}

export interface ExportCharacterHooks {
  readonly getCharacterExportBook?: (
    db: SqliteDb,
    characterId: string,
  ) => LorebookDto | null;
}

function resolveSyncedRawCardJson(
  db: SqliteDb,
  characterId: string,
  specVersion: CharacterSpecVersion,
  rawCardJson: string,
  embeddedBookJson: string | null,
  hooks?: ExportCharacterHooks,
): string {
  if (!hooks?.getCharacterExportBook) {
    return rawCardJson;
  }
  const liveBook = hooks.getCharacterExportBook(db, characterId);
  return syncRawCardCharacterBook(
    rawCardJson,
    specVersion,
    liveBook,
    embeddedBookJson !== null,
  );
}

export function exportCharacterJson(
  db: SqliteDb,
  id: string,
  hooks?: ExportCharacterHooks,
): ExportedCharacterJson {
  const row = db
    .prepare(
      "SELECT name, spec_version, raw_card_json, embedded_book_json FROM characters WHERE id = ?",
    )
    .get(id) as
    | {
        name: string;
        spec_version: CharacterSpecVersion;
        raw_card_json: string;
        embedded_book_json: string | null;
      }
    | undefined;

  if (!row) {
    throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
  }

  return {
    filename: sanitizeExportFilename(row.name, "json"),
    rawCardJson: resolveSyncedRawCardJson(
      db,
      id,
      row.spec_version,
      row.raw_card_json,
      row.embedded_book_json,
      hooks,
    ),
  };
}

export function exportCharacterPng(
  db: SqliteDb,
  id: string,
  hooks?: ExportCharacterHooks,
): ExportedCharacterPng {
  const row = db
    .prepare(
      "SELECT name, spec_version, raw_card_json, embedded_book_json, avatar_png FROM characters WHERE id = ?",
    )
    .get(id) as
    | {
        name: string;
        spec_version: CharacterSpecVersion;
        raw_card_json: string;
        embedded_book_json: string | null;
        avatar_png: Buffer | null;
      }
    | undefined;

  if (!row) {
    throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
  }

  const basePng =
    row.avatar_png && row.avatar_png.byteLength > 0
      ? new Uint8Array(row.avatar_png)
      : null;

  const syncedRawCardJson = resolveSyncedRawCardJson(
    db,
    id,
    row.spec_version,
    row.raw_card_json,
    row.embedded_book_json,
    hooks,
  );

  const buffer = encodeCharacterPng(
    basePng,
    syncedRawCardJson,
    row.spec_version,
  );

  return {
    filename: sanitizeExportFilename(row.name, "png"),
    buffer,
  };
}

export function listPersonas(db: SqliteDb): UserPersonaDto[] {
  const rows = db
    .prepare(
      "SELECT * FROM user_personas ORDER BY is_default DESC, created_at_ms ASC",
    )
    .all() as PersonaRow[];
  return rows.map(personaRowToDto);
}

export function getDefaultPersona(db: SqliteDb): UserPersonaDto | null {
  const row = db
    .prepare(
      "SELECT * FROM user_personas ORDER BY is_default DESC, updated_at_ms DESC LIMIT 1",
    )
    .get() as PersonaRow | undefined;
  return row ? personaRowToDto(row) : null;
}

export function createPersona(
  db: SqliteDb,
  input: CreatePersonaInput,
): UserPersonaDto {
  const id = createId("pers");
  const now = Date.now();

  const created = runImmediateTransaction(db, (conn) => {
    if (input.isDefault) {
      conn
        .prepare(
          "UPDATE user_personas SET is_default = 0 WHERE is_default = 1",
        )
        .run();
    }

    conn
      .prepare(
        `INSERT INTO user_personas
          (id, name, description, is_default, version, created_at_ms, updated_at_ms)
         VALUES (?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(id, input.name, input.description, input.isDefault ? 1 : 0, now, now);

    return conn
      .prepare("SELECT * FROM user_personas WHERE id = ?")
      .get(id) as PersonaRow;
  });

  return personaRowToDto(created);
}

export function updatePersona(
  db: SqliteDb,
  id: string,
  input: UpdatePersonaInput,
): UserPersonaDto {
  const now = Date.now();

  const updated = runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT * FROM user_personas WHERE id = ?")
      .get(id) as PersonaRow | undefined;

    if (!existing) {
      throw new AppError(404, "PERSONA_NOT_FOUND", "User persona not found.");
    }

    if (
      input.expectedVersion !== undefined &&
      existing.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "User persona was updated elsewhere; reload before saving.",
      );
    }

    if (input.isDefault === true) {
      conn
        .prepare(
          "UPDATE user_personas SET is_default = 0 WHERE id != ? AND is_default = 1",
        )
        .run(id);
    }

    const nextName = input.name ?? existing.name;
    const nextDescription = input.description ?? existing.description;
    const nextIsDefault =
      input.isDefault !== undefined
        ? input.isDefault
          ? 1
          : 0
        : existing.is_default;

    if (input.expectedVersion !== undefined) {
      const result = conn
        .prepare(
          `UPDATE user_personas
           SET name = ?, description = ?, is_default = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextName,
          nextDescription,
          nextIsDefault,
          now,
          id,
          input.expectedVersion,
        );
      if (result.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "User persona was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE user_personas
           SET name = ?, description = ?, is_default = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(nextName, nextDescription, nextIsDefault, now, id);
    }

    return conn
      .prepare("SELECT * FROM user_personas WHERE id = ?")
      .get(id) as PersonaRow;
  });

  return personaRowToDto(updated);
}

export function deletePersona(db: SqliteDb, id: string): void {
  const now = Date.now();

  runImmediateTransaction(db, (conn) => {
    const existing = conn
      .prepare("SELECT id, is_default FROM user_personas WHERE id = ?")
      .get(id) as { id: string; is_default: number } | undefined;

    if (!existing) {
      throw new AppError(404, "PERSONA_NOT_FOUND", "User persona not found.");
    }

    conn.prepare("DELETE FROM user_personas WHERE id = ?").run(id);

    if (existing.is_default === 1) {
      const newest = conn
        .prepare(
          "SELECT id FROM user_personas ORDER BY created_at_ms DESC, id DESC LIMIT 1",
        )
        .get() as { id: string } | undefined;
      if (newest) {
        conn
          .prepare(
            `UPDATE user_personas
             SET is_default = 1, version = version + 1, updated_at_ms = ?
             WHERE id = ?`,
          )
          .run(now, newest.id);
      }
    }
  });
}
