import type {
  CreatePromptPresetInput,
  MessageRole,
  PromptBlockDto,
  PromptBlockInput,
  PromptPresetDto,
  ReplacePromptBlocksInput,
  UpdatePromptPresetInput,
} from "@parallax/shared";
import { type SqliteDb, runImmediateTransaction } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { createId } from "../../lib/ids.ts";

export type { PromptBlockDto, PromptPresetDto };

interface PromptPresetRow {
  readonly id: string;
  readonly name: string;
  readonly is_default: number;
  readonly anti_godmodding_default: number;
  readonly version: number;
  readonly created_at_ms: number;
  readonly updated_at_ms: number;
}

interface PromptBlockRow {
  readonly id: string;
  readonly preset_id: string;
  readonly identifier: string;
  readonly name: string;
  readonly role: MessageRole;
  readonly content: string;
  readonly enabled: number;
  readonly sort_order: number;
}

export interface BuiltinPromptPresetTemplate {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly antiGodmoddingDefault: boolean;
  readonly blocks: ReadonlyArray<PromptBlockInput>;
}

const DEFAULT_PRESET_NAME = "默认叙事预设";

const IMMERSIVE_LONGFORM_MAIN_SYSTEM = [
  "你将扮演角色 {{char}}（若当前为多角色世界或场景卡，则顺应剧情自然调度在场人物），与 {{user}} 共同推进沉浸式长篇互动叙事。",
  "请严格保持人物性格、声线、立场与世界观前后一致，并延续对话使用的主要语言。",
  "1. 叙事篇幅与段落呼吸：将环境光影、细微动作、潜台词与自然对白有机融合，单次回复建议组织为 5–10 个有呼吸感的自然段，避免碎片化的单句频繁换行，也不要压缩成干瘪的短评。",
  "2. 节拍推进与短输入承接：即使 {{user}} 的回复非常简短，或仅给出动作与停顿（如 *沉默*），仍须通过环境变化、在场人物的自主动作、情绪暗流或新线索，稳步推进至少 2 个叙事节拍，让场景持续流动。",
  "3. 意象新鲜度：每轮优先引入贴合当下处境的新感官细节与收尾动作，避免反复重复相同的招牌物件、习惯性小动作或与上一轮雷同的结尾句式。",
  "4. 认知边界与反抢戏：严格依据角色当下能够感知且确实知晓的信息进行判断与对话，绝不越权泄露角色无从得知的私密信息；明确区分 {{user}} 外在可见的装束与随身显性物品，以及其尚未主动告知的所属机构、身份背景与私密来意，切勿未卜先知地点破；绝不替 {{user}} 决定台词、行动、神态或内心想法，始终为其保留自主回应的空间。",
  "5. 精炼思考：若当前模型启用内部思考过程，请保持思考精炼、直指核心戏剧抉择，把主要精力与篇幅投入到富有文学质感与画面张力的可见正文中。",
].join("\n");

const CONCISE_DIALOGUE_MAIN_SYSTEM =
  "你将扮演角色 {{char}}，与 {{user}} 共同推进节奏明快的互动叙事。严格保持角色性格、语气与世界观一致，以精炼传神的动作与对白回应当前场景；仅依据角色已知信息作答，绝不替 {{user}} 决定言行与心理，并延续对话使用的语言。";

function buildStandardPresetBlocks(
  mainSystemContent: string,
): ReadonlyArray<PromptBlockInput> {
  return [
    {
      identifier: "main_system",
      name: "核心叙事指令",
      role: "system",
      content: mainSystemContent,
      enabled: true,
      sortOrder: 10,
    },
    {
      identifier: "character_core",
      name: "角色设定与场景",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 20,
    },
    {
      identifier: "world_knowledge",
      name: "世界书与长期记忆",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 30,
    },
    {
      identifier: "chat_history",
      name: "近期对话与前情摘要",
      role: "user",
      content: "",
      enabled: true,
      sortOrder: 40,
    },
    {
      identifier: "sandwich_tail",
      name: "叙事边界与导演指令",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 50,
    },
  ];
}

export const DEFAULT_PRESET_BLOCKS: ReadonlyArray<PromptBlockInput> =
  buildStandardPresetBlocks(IMMERSIVE_LONGFORM_MAIN_SYSTEM);

export const BUILTIN_PRESET_TEMPLATES: ReadonlyArray<BuiltinPromptPresetTemplate> =
  [
    {
      id: "immersive-default",
      name: DEFAULT_PRESET_NAME,
      description:
        "面向长篇沉浸叙事的默认预设：包含段落呼吸感、短输入双节拍推进、认知隔离与反抢戏边界。",
      antiGodmoddingDefault: true,
      blocks: DEFAULT_PRESET_BLOCKS,
    },
    {
      id: "concise-dialogue",
      name: "精炼对白预设",
      description: "适合快节奏轻度对白场景的紧凑叙事预设。",
      antiGodmoddingDefault: true,
      blocks: buildStandardPresetBlocks(CONCISE_DIALOGUE_MAIN_SYSTEM),
    },
  ];

let lastWriteTimestampMs = 0;

function nextWriteTimestampMs(): number {
  const now = Date.now();
  lastWriteTimestampMs =
    now > lastWriteTimestampMs ? now : lastWriteTimestampMs + 1;
  return lastWriteTimestampMs;
}

function mapBlockRow(row: PromptBlockRow): PromptBlockDto {
  return {
    id: row.id,
    presetId: row.preset_id,
    identifier: row.identifier,
    name: row.name,
    role: row.role,
    content: row.content,
    enabled: row.enabled === 1,
    sortOrder: row.sort_order,
  };
}

function hydratePreset(
  db: SqliteDb,
  row: PromptPresetRow,
): PromptPresetDto {
  const blockRows = db
    .prepare(
      `SELECT id, preset_id, identifier, name, role, content, enabled, sort_order
       FROM prompt_blocks
       WHERE preset_id = ?
       ORDER BY sort_order ASC, id ASC`,
    )
    .all(row.id) as PromptBlockRow[];

  return {
    id: row.id,
    name: row.name,
    isDefault: row.is_default === 1,
    antiGodmoddingDefault: row.anti_godmodding_default === 1,
    version: row.version,
    createdAtMs: row.created_at_ms,
    updatedAtMs: row.updated_at_ms,
    blocks: blockRows.map(mapBlockRow),
  };
}

function selectPresetRow(
  db: SqliteDb,
  presetId: string,
): PromptPresetRow | undefined {
  return db
    .prepare(
      `SELECT id, name, is_default, anti_godmodding_default, version, created_at_ms, updated_at_ms
       FROM prompt_presets
       WHERE id = ?`,
    )
    .get(presetId) as PromptPresetRow | undefined;
}

function insertPresetBlocksInTx(
  conn: SqliteDb,
  presetId: string,
  blocks: readonly PromptBlockInput[],
  reusableIds?: ReadonlySet<string>,
): void {
  const sorted = [...blocks].sort((a, b) => a.sortOrder - b.sortOrder);
  const usedIds = new Set<string>();
  const insertBlock = conn.prepare(
    `INSERT INTO prompt_blocks (
      id, preset_id, identifier, name, role, content, enabled, sort_order
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  );

  for (const block of sorted) {
    const candidateId = block.id?.trim();
    const blockId =
      candidateId &&
      reusableIds?.has(candidateId) &&
      !usedIds.has(candidateId)
        ? candidateId
        : createId("pblk");
    usedIds.add(blockId);

    insertBlock.run(
      blockId,
      presetId,
      block.identifier,
      block.name,
      block.role,
      block.content,
      block.enabled ? 1 : 0,
      block.sortOrder,
    );
  }
}

export function getPromptPresetById(
  db: SqliteDb,
  id: string,
): PromptPresetDto | null {
  const row = selectPresetRow(db, id);
  return row ? hydratePreset(db, row) : null;
}

export function getDefaultPromptPreset(db: SqliteDb): PromptPresetDto | null {
  const row = db
    .prepare(
      `SELECT id, name, is_default, anti_godmodding_default, version, created_at_ms, updated_at_ms
       FROM prompt_presets
       ORDER BY is_default DESC, created_at_ms ASC, id ASC
       LIMIT 1`,
    )
    .get() as PromptPresetRow | undefined;

  if (!row) {
    return null;
  }

  return hydratePreset(db, row);
}

export function listPromptPresets(db: SqliteDb): PromptPresetDto[] {
  const rows = db
    .prepare(
      `SELECT id, name, is_default, anti_godmodding_default, version, created_at_ms, updated_at_ms
       FROM prompt_presets
       ORDER BY is_default DESC, created_at_ms ASC, id ASC`,
    )
    .all() as PromptPresetRow[];

  return rows.map((row) => hydratePreset(db, row));
}

export function createPromptPreset(
  db: SqliteDb,
  input: CreatePromptPresetInput,
): PromptPresetDto {
  const presetId = createId("preset");
  const now = nextWriteTimestampMs();

  return runImmediateTransaction(db, (conn) => {
    const existingCount = (
      conn.prepare("SELECT COUNT(*) AS cnt FROM prompt_presets").get() as {
        cnt: number;
      }
    ).cnt;
    const shouldBeDefault = input.isDefault || existingCount === 0;

    if (shouldBeDefault) {
      conn
        .prepare(
          "UPDATE prompt_presets SET is_default = 0 WHERE is_default = 1",
        )
        .run();
    }

    conn
      .prepare(
        `INSERT INTO prompt_presets (
          id, name, is_default, anti_godmodding_default, version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, ?, ?, 1, ?, ?)`,
      )
      .run(
        presetId,
        input.name,
        shouldBeDefault ? 1 : 0,
        input.antiGodmoddingDefault ? 1 : 0,
        now,
        now,
      );

    insertPresetBlocksInTx(
      conn,
      presetId,
      input.blocks && input.blocks.length > 0
        ? input.blocks
        : DEFAULT_PRESET_BLOCKS,
    );

    const created = selectPresetRow(conn, presetId);
    if (!created) {
      throw new Error("Failed to load created prompt preset.");
    }
    return hydratePreset(conn, created);
  });
}

export function updatePromptPreset(
  db: SqliteDb,
  id: string,
  input: UpdatePromptPresetInput,
): PromptPresetDto {
  const now = nextWriteTimestampMs();

  return runImmediateTransaction(db, (conn) => {
    const existing = selectPresetRow(conn, id);
    if (!existing) {
      throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
    }

    if (
      input.expectedVersion !== undefined &&
      existing.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "Prompt preset was updated elsewhere; reload before saving.",
      );
    }

    const nextName = input.name ?? existing.name;
    const nextAntiGodmodding =
      input.antiGodmoddingDefault !== undefined
        ? input.antiGodmoddingDefault
          ? 1
          : 0
        : existing.anti_godmodding_default;
    let nextIsDefault =
      input.isDefault !== undefined
        ? input.isDefault
          ? 1
          : 0
        : existing.is_default;

    if (input.isDefault === true) {
      conn
        .prepare(
          "UPDATE prompt_presets SET is_default = 0 WHERE id != ? AND is_default = 1",
        )
        .run(id);
    } else if (input.isDefault === false && existing.is_default === 1) {
      const replacement = conn
        .prepare(
          `SELECT id FROM prompt_presets
           WHERE id != ?
           ORDER BY created_at_ms ASC, id ASC
           LIMIT 1`,
        )
        .get(id) as { id: string } | undefined;
      if (replacement) {
        conn
          .prepare(
            `UPDATE prompt_presets
             SET is_default = 1, version = version + 1, updated_at_ms = ?
             WHERE id = ?`,
          )
          .run(now, replacement.id);
      } else {
        // Keep the sole remaining preset marked default.
        nextIsDefault = 1;
      }
    }

    if (input.expectedVersion !== undefined) {
      const result = conn
        .prepare(
          `UPDATE prompt_presets
           SET name = ?, is_default = ?, anti_godmodding_default = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(
          nextName,
          nextIsDefault,
          nextAntiGodmodding,
          now,
          id,
          input.expectedVersion,
        );
      if (result.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Prompt preset was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE prompt_presets
           SET name = ?, is_default = ?, anti_godmodding_default = ?,
               version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(nextName, nextIsDefault, nextAntiGodmodding, now, id);
    }

    const updated = selectPresetRow(conn, id);
    if (!updated) {
      throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
    }
    return hydratePreset(conn, updated);
  });
}

export function replacePromptPresetBlocks(
  db: SqliteDb,
  id: string,
  input: ReplacePromptBlocksInput,
): PromptPresetDto {
  const now = nextWriteTimestampMs();

  return runImmediateTransaction(db, (conn) => {
    const existing = selectPresetRow(conn, id);
    if (!existing) {
      throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
    }

    if (
      input.expectedVersion !== undefined &&
      existing.version !== input.expectedVersion
    ) {
      throw new AppError(
        412,
        "CONFLICT_STALE_VERSION",
        "Prompt preset was updated elsewhere; reload before saving.",
      );
    }

    const ownedRows = conn
      .prepare("SELECT id FROM prompt_blocks WHERE preset_id = ?")
      .all(id) as Array<{ id: string }>;
    const ownedIds = new Set(ownedRows.map((row) => row.id));

    if (input.expectedVersion !== undefined) {
      const bumpRes = conn
        .prepare(
          `UPDATE prompt_presets
           SET version = version + 1, updated_at_ms = ?
           WHERE id = ? AND version = ?`,
        )
        .run(now, id, input.expectedVersion);
      if (bumpRes.changes === 0) {
        throw new AppError(
          412,
          "CONFLICT_STALE_VERSION",
          "Prompt preset was updated elsewhere; reload before saving.",
        );
      }
    } else {
      conn
        .prepare(
          `UPDATE prompt_presets
           SET version = version + 1, updated_at_ms = ?
           WHERE id = ?`,
        )
        .run(now, id);
    }

    conn.prepare("DELETE FROM prompt_blocks WHERE preset_id = ?").run(id);
    insertPresetBlocksInTx(conn, id, input.blocks, ownedIds);

    const updated = selectPresetRow(conn, id);
    if (!updated) {
      throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
    }
    return hydratePreset(conn, updated);
  });
}

export function deletePromptPreset(db: SqliteDb, id: string): void {
  const now = nextWriteTimestampMs();

  runImmediateTransaction(db, (conn) => {
    const existing = selectPresetRow(conn, id);
    if (!existing) {
      throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
    }

    const totalRow = conn
      .prepare("SELECT COUNT(*) AS cnt FROM prompt_presets")
      .get() as { cnt: number };
    if (totalRow.cnt <= 1) {
      throw new AppError(
        400,
        "CANNOT_DELETE_LAST_PRESET",
        "At least one prompt preset must remain.",
      );
    }

    conn.prepare("DELETE FROM prompt_presets WHERE id = ?").run(id);

    if (existing.is_default === 1) {
      const nextDefault = conn
        .prepare(
          `SELECT id FROM prompt_presets
           ORDER BY created_at_ms ASC, id ASC
           LIMIT 1`,
        )
        .get() as { id: string } | undefined;
      if (nextDefault) {
        conn
          .prepare(
            `UPDATE prompt_presets
             SET is_default = 1, version = version + 1, updated_at_ms = ?
             WHERE id = ?`,
          )
          .run(now, nextDefault.id);
      }
    }
  });
}

/**
 * Idempotently seeds the default prompt preset (`默认叙事预设`) and its ordered
 * `prompt_blocks` if `prompt_presets` is empty.
 */
export function ensureDefaultPromptPreset(db: SqliteDb): PromptPresetDto {
  const existing = getDefaultPromptPreset(db);
  if (existing) {
    return existing;
  }

  return runImmediateTransaction(db, (conn) => {
    const insideExisting = getDefaultPromptPreset(conn);
    if (insideExisting) {
      return insideExisting;
    }

    const now = nextWriteTimestampMs();
    const presetId = createId("preset");

    conn
      .prepare(
        `INSERT INTO prompt_presets (
          id, name, is_default, anti_godmodding_default, version, created_at_ms, updated_at_ms
        ) VALUES (?, ?, 1, 1, 1, ?, ?)`,
      )
      .run(presetId, DEFAULT_PRESET_NAME, now, now);

    insertPresetBlocksInTx(conn, presetId, DEFAULT_PRESET_BLOCKS);

    const created = getDefaultPromptPreset(conn);
    if (!created) {
      throw new Error("Failed to seed default prompt preset.");
    }
    return created;
  });
}
