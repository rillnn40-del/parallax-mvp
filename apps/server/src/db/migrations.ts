import {
  existsSync,
  readdirSync,
  statSync,
  unlinkSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";
import type { SqliteDb } from "./database.ts";
import { runImmediateTransaction } from "./database.ts";

const MAX_PRE_MIGRATION_BACKUPS = 3;
const PRE_MIGRATION_BACKUP_RE = /\.pre-m\d+-(\d+)(?:-\d+)?\.bak$/;

function createPreMigrationBackup(db: SqliteDb, nextVersion: number): void {
  const dbPath = db.name;
  if (!dbPath || dbPath === ":memory:" || !existsSync(dbPath)) {
    return;
  }
  const dir = dirname(dbPath);
  const base = basename(dbPath);
  const prefix = `${base}.pre-m${String(nextVersion)}-${String(Date.now())}`;
  let backupPath = join(dir, `${prefix}.bak`);
  let suffix = 1;
  while (existsSync(backupPath)) {
    backupPath = join(dir, `${prefix}-${String(suffix)}.bak`);
    suffix += 1;
  }
  try {
    db.prepare("VACUUM INTO ?").run(backupPath);
  } catch (err) {
    if (existsSync(backupPath)) {
      try {
        unlinkSync(backupPath);
      } catch {
        // Ignore cleanup failure and surface the original backup error.
      }
    }
    throw err;
  }

  const backups = readdirSync(dir)
    .filter((name) => name.startsWith(`${base}.pre-m`) && name.endsWith(".bak"))
    .map((name) => {
      const match = PRE_MIGRATION_BACKUP_RE.exec(name);
      const ts = match ? Number(match[1]) : 0;
      let mtimeMs = 0;
      try {
        mtimeMs = statSync(join(dir, name)).mtimeMs;
      } catch {
        mtimeMs = 0;
      }
      return { name, ts, mtimeMs };
    })
    .sort(
      (a, b) => b.ts - a.ts || b.mtimeMs - a.mtimeMs || b.name.localeCompare(a.name),
    );

  for (const stale of backups.slice(MAX_PRE_MIGRATION_BACKUPS)) {
    try {
      unlinkSync(join(dir, stale.name));
    } catch {
      // Best-effort retention pruning after writing the fresh snapshot.
    }
  }
}

export interface Migration {
  readonly version: number;
  readonly name: string;
  /**
   * Set true only for 12-step table-rebuild migrations that must toggle
   * PRAGMA foreign_keys = OFF outside the transaction boundary.
   */
  readonly requiresForeignKeysOff?: boolean;
  readonly up: (db: SqliteDb) => void;
}

export const MIGRATIONS: readonly Migration[] = [
  {
    version: 1,
    name: "0001_initial_providers",
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS provider_profiles (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          kind TEXT NOT NULL CHECK (kind IN ('openai-compatible', 'anthropic', 'google', 'faux')),
          base_url TEXT NOT NULL,
          api_key TEXT NOT NULL DEFAULT '',
          default_model TEXT NOT NULL DEFAULT '',
          use_outbound_proxy INTEGER NOT NULL DEFAULT 0 CHECK (use_outbound_proxy IN (0, 1)),
          extra_headers_json TEXT NOT NULL DEFAULT '{}',
          is_builtin INTEGER NOT NULL DEFAULT 0 CHECK (is_builtin IN (0, 1)),
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS model_slot_bindings (
          slot TEXT PRIMARY KEY CHECK (slot IN ('chat', 'memory', 'embedding', 'image')),
          provider_id TEXT REFERENCES provider_profiles(id) ON DELETE SET NULL,
          model_id TEXT NOT NULL DEFAULT '',
          updated_at_ms INTEGER NOT NULL
        );
      `);
    },
  },
  {
    version: 2,
    name: "0002_characters_and_personas",
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS characters (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '',
          personality TEXT NOT NULL DEFAULT '',
          scenario TEXT NOT NULL DEFAULT '',
          first_mes TEXT NOT NULL DEFAULT '',
          alternate_greetings_json TEXT NOT NULL DEFAULT '[]',
          mes_example TEXT NOT NULL DEFAULT '',
          creator_notes TEXT NOT NULL DEFAULT '',
          system_prompt TEXT NOT NULL DEFAULT '',
          post_history_instructions TEXT NOT NULL DEFAULT '',
          tags_json TEXT NOT NULL DEFAULT '[]',
          creator TEXT NOT NULL DEFAULT '',
          character_version TEXT NOT NULL DEFAULT '',
          spec_version TEXT NOT NULL DEFAULT 'v2' CHECK (spec_version IN ('v1', 'v2', 'v3')),
          embedded_book_json TEXT,
          raw_card_json TEXT NOT NULL,
          avatar_png BLOB,
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_characters_updated
          ON characters (updated_at_ms DESC);

        CREATE TABLE IF NOT EXISTS user_personas (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '',
          is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );
      `);
    },
  },
  {
    version: 3,
    name: "0003_sessions_and_message_nodes",
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS sessions (
          id TEXT PRIMARY KEY,
          character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
          persona_id TEXT REFERENCES user_personas(id) ON DELETE SET NULL,
          title TEXT NOT NULL DEFAULT '',
          active_leaf_id TEXT,
          sampling_params_json TEXT NOT NULL DEFAULT '{}',
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_sessions_character
          ON sessions (character_id, updated_at_ms DESC);

        CREATE INDEX IF NOT EXISTS idx_sessions_updated
          ON sessions (updated_at_ms DESC);

        CREATE TABLE IF NOT EXISTS message_nodes (
          id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
          parent_id TEXT REFERENCES message_nodes(id) ON DELETE CASCADE,
          role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
          content TEXT NOT NULL DEFAULT '',
          sibling_index INTEGER NOT NULL DEFAULT 0,
          greeting_index INTEGER,
          starred INTEGER NOT NULL DEFAULT 0 CHECK (starred IN (0, 1)),
          metadata_json TEXT NOT NULL DEFAULT '{}',
          state_snapshot_json TEXT,
          episode_summary TEXT,
          memory_extracted_at INTEGER,
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_message_nodes_session_parent
          ON message_nodes (session_id, parent_id, sibling_index ASC);

        CREATE INDEX IF NOT EXISTS idx_message_nodes_session_created
          ON message_nodes (session_id, created_at_ms ASC);
      `);
    },
  },
  {
    version: 4,
    name: "0004_lorebooks_prompts_and_memory",
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS lorebooks (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '',
          character_id TEXT REFERENCES characters(id) ON DELETE CASCADE,
          scan_depth INTEGER NOT NULL DEFAULT 8,
          token_budget INTEGER NOT NULL DEFAULT 1024,
          recursive_scanning INTEGER NOT NULL DEFAULT 1 CHECK (recursive_scanning IN (0, 1)),
          enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_lorebooks_character
          ON lorebooks (character_id);

        CREATE TABLE IF NOT EXISTS lorebook_entries (
          id TEXT PRIMARY KEY,
          lorebook_id TEXT NOT NULL REFERENCES lorebooks(id) ON DELETE CASCADE,
          uid TEXT NOT NULL DEFAULT '',
          name TEXT NOT NULL DEFAULT '',
          keys_json TEXT NOT NULL DEFAULT '[]',
          secondary_keys_json TEXT NOT NULL DEFAULT '[]',
          content TEXT NOT NULL DEFAULT '',
          enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
          constant INTEGER NOT NULL DEFAULT 0 CHECK (constant IN (0, 1)),
          selective INTEGER NOT NULL DEFAULT 0 CHECK (selective IN (0, 1)),
          use_regex INTEGER NOT NULL DEFAULT 0 CHECK (use_regex IN (0, 1)),
          case_sensitive INTEGER NOT NULL DEFAULT 0 CHECK (case_sensitive IN (0, 1)),
          insertion_order INTEGER NOT NULL DEFAULT 100,
          position TEXT NOT NULL DEFAULT 'before_char',
          sticky INTEGER NOT NULL DEFAULT 0,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_lorebook_entries_book_order
          ON lorebook_entries (lorebook_id, insertion_order ASC, created_at_ms ASC);

        CREATE TABLE IF NOT EXISTS prompt_presets (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
          anti_godmodding_default INTEGER NOT NULL DEFAULT 1 CHECK (anti_godmodding_default IN (0, 1)),
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS prompt_blocks (
          id TEXT PRIMARY KEY,
          preset_id TEXT NOT NULL REFERENCES prompt_presets(id) ON DELETE CASCADE,
          identifier TEXT NOT NULL,
          name TEXT NOT NULL,
          role TEXT NOT NULL DEFAULT 'system' CHECK (role IN ('system', 'user', 'assistant')),
          content TEXT NOT NULL DEFAULT '',
          enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
          sort_order INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_prompt_blocks_preset_order
          ON prompt_blocks (preset_id, sort_order ASC);

        CREATE TABLE IF NOT EXISTS memories (
          id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
          character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
          source_node_id TEXT REFERENCES message_nodes(id) ON DELETE CASCADE,
          is_global INTEGER NOT NULL DEFAULT 0 CHECK (is_global IN (0, 1)),
          category TEXT NOT NULL CHECK (category IN ('episodic', 'fact', 'relationship', 'world_state')),
          content TEXT NOT NULL,
          salience REAL NOT NULL DEFAULT 0.6 CHECK (salience >= 0.0 AND salience <= 1.0),
          embedding_model TEXT,
          embedding_dim INTEGER,
          embedding_blob BLOB,
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_memories_session_source
          ON memories (session_id, source_node_id);

        CREATE INDEX IF NOT EXISTS idx_memories_character_global
          ON memories (character_id, is_global, salience DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
          content,
          memory_id UNINDEXED,
          session_id UNINDEXED,
          tokenize = 'trigram'
        );

        CREATE TABLE IF NOT EXISTS memory_edges (
          id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
          source_memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
          target_memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
          relation TEXT NOT NULL,
          weight REAL NOT NULL DEFAULT 0.5 CHECK (weight >= 0.0 AND weight <= 1.0),
          created_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_memory_edges_session
          ON memory_edges (session_id);
      `);
    },
  },
  {
    version: 5,
    name: "0005_memories_fts_delete_trigger",
    up(db) {
      db.exec(`
        CREATE TRIGGER IF NOT EXISTS trg_memories_after_delete
        AFTER DELETE ON memories
        BEGIN
          DELETE FROM memories_fts WHERE memory_id = OLD.id;
        END;

        DELETE FROM memories_fts
        WHERE memory_id NOT IN (SELECT id FROM memories);
      `);
    },
  },
  {
    version: 6,
    name: "0006_global_memories_nullable_session",
    requiresForeignKeysOff: true,
    up(db) {
      db.exec(`
        CREATE TABLE memories_new (
          id TEXT PRIMARY KEY,
          session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
          character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
          source_node_id TEXT REFERENCES message_nodes(id) ON DELETE CASCADE,
          is_global INTEGER NOT NULL DEFAULT 0 CHECK (is_global IN (0, 1)),
          category TEXT NOT NULL CHECK (category IN ('episodic', 'fact', 'relationship', 'world_state')),
          content TEXT NOT NULL,
          salience REAL NOT NULL DEFAULT 0.6 CHECK (salience >= 0.0 AND salience <= 1.0),
          embedding_model TEXT,
          embedding_dim INTEGER,
          embedding_blob BLOB,
          version INTEGER NOT NULL DEFAULT 1,
          created_at_ms INTEGER NOT NULL,
          updated_at_ms INTEGER NOT NULL,
          CHECK (is_global = 1 OR session_id IS NOT NULL)
        );

        INSERT INTO memories_new (
          id, session_id, character_id, source_node_id, is_global, category,
          content, salience, embedding_model, embedding_dim, embedding_blob,
          version, created_at_ms, updated_at_ms
        )
        SELECT
          id,
          session_id,
          character_id,
          CASE WHEN is_global = 1 THEN NULL ELSE source_node_id END,
          is_global,
          category,
          content,
          salience,
          embedding_model,
          embedding_dim,
          embedding_blob,
          version,
          created_at_ms,
          updated_at_ms
        FROM memories;

        DROP TABLE memories;
        ALTER TABLE memories_new RENAME TO memories;

        CREATE INDEX IF NOT EXISTS idx_memories_session_source
          ON memories (session_id, source_node_id);

        CREATE INDEX IF NOT EXISTS idx_memories_character_global
          ON memories (character_id, is_global, salience DESC);

        CREATE TRIGGER IF NOT EXISTS trg_memories_after_delete
        AFTER DELETE ON memories
        BEGIN
          DELETE FROM memories_fts WHERE memory_id = OLD.id;
        END;

        CREATE TRIGGER IF NOT EXISTS trg_sessions_before_delete_preserve_global_memories
        BEFORE DELETE ON sessions
        BEGIN
          UPDATE memories
          SET session_id = NULL, source_node_id = NULL
          WHERE session_id = OLD.id AND is_global = 1;
        END;
      `);
    },
  },
  {
    version: 7,
    name: "0007_lorebook_st_compat",
    up(db) {
      db.exec(`
        ALTER TABLE lorebook_entries
          ADD COLUMN selective_logic INTEGER NOT NULL DEFAULT 0 CHECK (selective_logic IN (0, 1, 2, 3));
        ALTER TABLE lorebook_entries
          ADD COLUMN prevent_recursion INTEGER NOT NULL DEFAULT 0 CHECK (prevent_recursion IN (0, 1));
        ALTER TABLE lorebook_entries
          ADD COLUMN exclude_recursion INTEGER NOT NULL DEFAULT 0 CHECK (exclude_recursion IN (0, 1));
        ALTER TABLE lorebook_entries
          ADD COLUMN match_whole_words INTEGER NOT NULL DEFAULT 0 CHECK (match_whole_words IN (0, 1));
        ALTER TABLE lorebook_entries
          ADD COLUMN depth INTEGER CHECK (depth IS NULL OR (depth >= 0 AND depth <= 999));
      `);
    },
  },
  {
    version: 8,
    name: "0008_lorebook_source_kind",
    up(db) {
      db.exec(`
        ALTER TABLE lorebooks
          ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'manual'
          CHECK (source_kind IN ('manual', 'embedded', 'imported'));

        UPDATE lorebooks
        SET source_kind = 'embedded'
        WHERE id IN (
          SELECT (
            SELECT l2.id
            FROM lorebooks l2
            WHERE l2.character_id = c.id
            ORDER BY l2.created_at_ms ASC, l2.id ASC
            LIMIT 1
          )
          FROM characters c
          WHERE c.embedded_book_json IS NOT NULL
            AND EXISTS (
              SELECT 1 FROM lorebooks l3 WHERE l3.character_id = c.id
            )
        );
      `);
    },
  },
  {
    version: 9,
    name: "0009_singularity_epistemic_and_director",
    requiresForeignKeysOff: true,
    up(db) {
      db.exec(`
        CREATE TABLE model_slot_bindings_new (
          slot TEXT PRIMARY KEY CHECK (slot IN ('chat', 'director', 'memory', 'embedding', 'image')),
          provider_id TEXT REFERENCES provider_profiles(id) ON DELETE SET NULL,
          model_id TEXT NOT NULL DEFAULT '',
          updated_at_ms INTEGER NOT NULL
        );

        INSERT INTO model_slot_bindings_new (slot, provider_id, model_id, updated_at_ms)
        SELECT slot, provider_id, model_id, updated_at_ms
        FROM model_slot_bindings;

        DROP TABLE model_slot_bindings;
        ALTER TABLE model_slot_bindings_new RENAME TO model_slot_bindings;

        ALTER TABLE memories
          ADD COLUMN epistemic_type TEXT NOT NULL DEFAULT 'fact'
          CHECK (epistemic_type IN ('fact', 'belief', 'lie'));

        ALTER TABLE memories
          ADD COLUMN holders_json TEXT NOT NULL DEFAULT '["*"]';

        ALTER TABLE memories
          ADD COLUMN is_loop_carryover INTEGER NOT NULL DEFAULT 0
          CHECK (is_loop_carryover IN (0, 1));

        ALTER TABLE memory_edges
          ADD COLUMN created_at_node_id TEXT REFERENCES message_nodes(id) ON DELETE CASCADE;

        ALTER TABLE sessions
          ADD COLUMN loop_count INTEGER NOT NULL DEFAULT 0;
      `);
    },
  },
  {
    version: 10,
    name: "0010_lorebook_hybrid_index",
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS lorebook_entry_embeddings (
          entry_id TEXT PRIMARY KEY REFERENCES lorebook_entries(id) ON DELETE CASCADE,
          lorebook_id TEXT NOT NULL REFERENCES lorebooks(id) ON DELETE CASCADE,
          content_hash TEXT NOT NULL,
          embedding_model TEXT NOT NULL,
          embedding_dim INTEGER NOT NULL CHECK (embedding_dim >= 1 AND embedding_dim <= 8192),
          embedding_blob BLOB NOT NULL,
          updated_at_ms INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_lorebook_entry_embeddings_book
          ON lorebook_entry_embeddings (lorebook_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS lorebook_entries_fts USING fts5(
          title,
          keys_text,
          content,
          entry_id UNINDEXED,
          lorebook_id UNINDEXED,
          tokenize = 'trigram'
        );

        CREATE TRIGGER IF NOT EXISTS trg_lorebook_entries_after_insert
        AFTER INSERT ON lorebook_entries
        BEGIN
          INSERT INTO lorebook_entries_fts (title, keys_text, content, entry_id, lorebook_id)
          VALUES (
            NEW.name,
            trim(
              CASE
                WHEN json_valid(NEW.keys_json) AND json_type(NEW.keys_json) = 'array'
                  THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(NEW.keys_json)), '')
                ELSE ''
              END
              || ' ' ||
              CASE
                WHEN json_valid(NEW.secondary_keys_json) AND json_type(NEW.secondary_keys_json) = 'array'
                  THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(NEW.secondary_keys_json)), '')
                ELSE ''
              END
            ),
            NEW.content,
            NEW.id,
            NEW.lorebook_id
          );
        END;

        CREATE TRIGGER IF NOT EXISTS trg_lorebook_entries_after_update
        AFTER UPDATE OF lorebook_id, name, keys_json, secondary_keys_json, content ON lorebook_entries
        BEGIN
          DELETE FROM lorebook_entries_fts WHERE entry_id = OLD.id;
          INSERT INTO lorebook_entries_fts (title, keys_text, content, entry_id, lorebook_id)
          VALUES (
            NEW.name,
            trim(
              CASE
                WHEN json_valid(NEW.keys_json) AND json_type(NEW.keys_json) = 'array'
                  THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(NEW.keys_json)), '')
                ELSE ''
              END
              || ' ' ||
              CASE
                WHEN json_valid(NEW.secondary_keys_json) AND json_type(NEW.secondary_keys_json) = 'array'
                  THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(NEW.secondary_keys_json)), '')
                ELSE ''
              END
            ),
            NEW.content,
            NEW.id,
            NEW.lorebook_id
          );
        END;

        CREATE TRIGGER IF NOT EXISTS trg_lorebook_entries_after_delete
        AFTER DELETE ON lorebook_entries
        BEGIN
          DELETE FROM lorebook_entries_fts WHERE entry_id = OLD.id;
        END;

        CREATE TRIGGER IF NOT EXISTS trg_lorebooks_after_delete_fts
        AFTER DELETE ON lorebooks
        BEGIN
          DELETE FROM lorebook_entries_fts WHERE lorebook_id = OLD.id;
        END;

        CREATE TRIGGER IF NOT EXISTS trg_characters_before_delete_lore_fts
        BEFORE DELETE ON characters
        BEGIN
          DELETE FROM lorebook_entries_fts
          WHERE lorebook_id IN (SELECT id FROM lorebooks WHERE character_id = OLD.id);
        END;

        DELETE FROM lorebook_entries_fts;
        INSERT INTO lorebook_entries_fts (title, keys_text, content, entry_id, lorebook_id)
        SELECT
          name,
          trim(
            CASE
              WHEN json_valid(keys_json) AND json_type(keys_json) = 'array'
                THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(keys_json)), '')
              ELSE ''
            END
            || ' ' ||
            CASE
              WHEN json_valid(secondary_keys_json) AND json_type(secondary_keys_json) = 'array'
                THEN COALESCE((SELECT group_concat(value, ' ') FROM json_each(secondary_keys_json)), '')
              ELSE ''
            END
          ),
          content,
          id,
          lorebook_id
        FROM lorebook_entries;

        ALTER TABLE lorebooks
          ADD COLUMN static_prefix_mode TEXT NOT NULL DEFAULT 'auto'
          CHECK (static_prefix_mode IN ('auto', 'always', 'never'));
      `);
    },
  },
  {
    version: 11,
    name: "0011_unify_lorebook_enriched_index",
    requiresForeignKeysOff: true,
    up(db) {
      db.exec(`
        CREATE TABLE lorebook_entry_embeddings_new (
          entry_id TEXT PRIMARY KEY REFERENCES lorebook_entries(id) ON DELETE CASCADE,
          lorebook_id TEXT NOT NULL REFERENCES lorebooks(id) ON DELETE CASCADE,
          content_hash TEXT NOT NULL,
          embedding_source TEXT NOT NULL DEFAULT 'raw'
            CHECK (embedding_source IN ('raw', 'enriched')),
          embedding_model TEXT,
          embedding_dim INTEGER
            CHECK (embedding_dim IS NULL OR (embedding_dim >= 1 AND embedding_dim <= 8192)),
          embedding_blob BLOB,
          enriched_content_hash TEXT,
          enriched_title TEXT,
          aliases_json TEXT,
          summary TEXT,
          search_text TEXT,
          index_model TEXT,
          enriched_updated_at_ms INTEGER,
          updated_at_ms INTEGER NOT NULL,
          CHECK (
            (embedding_model IS NULL AND embedding_dim IS NULL AND embedding_blob IS NULL)
            OR (embedding_model IS NOT NULL AND embedding_dim IS NOT NULL AND embedding_blob IS NOT NULL)
          ),
          CHECK (
            (
              enriched_content_hash IS NULL
              AND enriched_title IS NULL
              AND aliases_json IS NULL
              AND summary IS NULL
              AND search_text IS NULL
              AND index_model IS NULL
              AND enriched_updated_at_ms IS NULL
            )
            OR (
              enriched_content_hash IS NOT NULL
              AND enriched_title IS NOT NULL
              AND aliases_json IS NOT NULL
              AND summary IS NOT NULL
              AND search_text IS NOT NULL
              AND index_model IS NOT NULL
              AND enriched_updated_at_ms IS NOT NULL
            )
          )
        );

        INSERT INTO lorebook_entry_embeddings_new (
          entry_id,
          lorebook_id,
          content_hash,
          embedding_source,
          embedding_model,
          embedding_dim,
          embedding_blob,
          enriched_content_hash,
          enriched_title,
          aliases_json,
          summary,
          search_text,
          index_model,
          enriched_updated_at_ms,
          updated_at_ms
        )
        SELECT
          entry_id,
          lorebook_id,
          content_hash,
          'raw',
          embedding_model,
          embedding_dim,
          embedding_blob,
          NULL,
          NULL,
          NULL,
          NULL,
          NULL,
          NULL,
          NULL,
          updated_at_ms
        FROM lorebook_entry_embeddings;

        DROP TABLE lorebook_entry_embeddings;
        ALTER TABLE lorebook_entry_embeddings_new RENAME TO lorebook_entry_embeddings;

        CREATE INDEX IF NOT EXISTS idx_lorebook_entry_embeddings_book
          ON lorebook_entry_embeddings (lorebook_id);
      `);
    },
  },
  {
    version: 12,
    name: "0012_add_rerank_model_slot",
    requiresForeignKeysOff: true,
    up(db) {
      db.exec(`
        CREATE TABLE model_slot_bindings_new (
          slot TEXT PRIMARY KEY CHECK (slot IN ('chat', 'director', 'memory', 'embedding', 'rerank', 'image')),
          provider_id TEXT REFERENCES provider_profiles(id) ON DELETE SET NULL,
          model_id TEXT NOT NULL DEFAULT '',
          updated_at_ms INTEGER NOT NULL
        );

        INSERT INTO model_slot_bindings_new (slot, provider_id, model_id, updated_at_ms)
        SELECT slot, provider_id, model_id, updated_at_ms
        FROM model_slot_bindings;

        DROP TABLE model_slot_bindings;
        ALTER TABLE model_slot_bindings_new RENAME TO model_slot_bindings;
      `);
    },
  },
];

export function runMigrations(
  db: SqliteDb,
  migrations: readonly Migration[] = MIGRATIONS,
): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS schema_migrations (
      version INTEGER PRIMARY KEY,
      name TEXT NOT NULL,
      applied_at_ms INTEGER NOT NULL
    );
  `);

  const appliedRows = db
    .prepare("SELECT version FROM schema_migrations")
    .all() as Array<{ version: number }>;
  const appliedVersions = new Set(appliedRows.map((r) => r.version));

  const sorted = [...migrations].sort((a, b) => a.version - b.version);
  const firstPending = sorted.find((m) => !appliedVersions.has(m.version));
  if (firstPending && appliedVersions.size > 0) {
    createPreMigrationBackup(db, firstPending.version);
  }
  for (const migration of sorted) {
    if (appliedVersions.has(migration.version)) {
      continue;
    }

    if (migration.requiresForeignKeysOff) {
      // 12-step SQLite rebuild rule: toggle foreign_keys OUTSIDE transaction
      db.pragma("foreign_keys = OFF");
      try {
        runImmediateTransaction(db, (conn) => {
          migration.up(conn);
          const violations = conn.pragma("foreign_key_check") as unknown[];
          if (violations.length > 0) {
            throw new Error(
              `Foreign key violation after migration ${migration.name}: ${JSON.stringify(violations)}`,
            );
          }
          conn
            .prepare(
              "INSERT INTO schema_migrations (version, name, applied_at_ms) VALUES (?, ?, ?)",
            )
            .run(migration.version, migration.name, Date.now());
        });
      } finally {
        db.pragma("foreign_keys = ON");
      }
    } else {
      runImmediateTransaction(db, (conn) => {
        migration.up(conn);
        conn
          .prepare(
            "INSERT INTO schema_migrations (version, name, applied_at_ms) VALUES (?, ?, ?)",
          )
          .run(migration.version, migration.name, Date.now());
      });
    }
  }
}
