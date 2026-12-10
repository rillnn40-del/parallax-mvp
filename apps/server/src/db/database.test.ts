import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { TaskTracker } from "../lib/task-tracker.ts";
import {
  closeDatabase,
  openDatabase,
  runImmediateTransaction,
} from "./database.ts";
import { MIGRATIONS, runMigrations } from "./migrations.ts";

describe("SQLite WAL connection manager, migrations & TaskTracker", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    for (const dir of tempDirs.splice(0)) {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("initializes all four mandatory PRAGMAs on file-backed SQLite and closes cleanly with WAL truncate", () => {
    const dir = mkdtempSync(join(tmpdir(), "parallax-db-"));
    tempDirs.push(dir);
    const dbPath = join(dir, "parallax.db");

    const db = openDatabase(dbPath);
    try {
      const journalMode = db.pragma("journal_mode", { simple: true });
      const busyTimeout = db.pragma("busy_timeout", { simple: true });
      const synchronous = db.pragma("synchronous", { simple: true });
      const foreignKeys = db.pragma("foreign_keys", { simple: true });

      expect(String(journalMode).toLowerCase()).toBe("wal");
      expect(busyTimeout).toBe(5000);
      expect(synchronous).toBe(1); // NORMAL
      expect(foreignKeys).toBe(1);
    } finally {
      closeDatabase(db);
    }
    expect(db.open).toBe(false);
  });

  it("runs migrations idempotently and enforces BEGIN IMMEDIATE rollback & foreign keys", () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(db);
      // Re-running migrations must be a safe no-op
      runMigrations(db);

      const applied = db
        .prepare("SELECT version, name FROM schema_migrations ORDER BY version ASC")
        .all() as Array<{ version: number; name: string }>;
      expect(applied.length).toBeGreaterThanOrEqual(1);
      expect(applied[0]?.version).toBe(1);

      // Foreign key constraint rejects referencing missing provider_id
      expect(() =>
        runImmediateTransaction(db, (conn) => {
          conn
            .prepare(
              "INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms) VALUES (?, ?, ?, ?)",
            )
            .run("chat", "nonexistent-provider", "test-model", Date.now());
        }),
      ).toThrow();

      // Atomic rollback on exception inside BEGIN IMMEDIATE
      expect(() =>
        runImmediateTransaction(db, (conn) => {
          conn
            .prepare(
              `INSERT INTO provider_profiles
                (id, name, kind, base_url, api_key, default_model, use_outbound_proxy, extra_headers_json, is_builtin, version, created_at_ms, updated_at_ms)
               VALUES (?, ?, ?, ?, ?, ?, 0, '{}', 0, 1, ?, ?)`,
            )
            .run(
              "prov_rollback",
              "Rollback Test",
              "openai-compatible",
              "http://127.0.0.1:11434/v1",
              "",
              "llama3",
              Date.now(),
              Date.now(),
            );
          throw new Error("boom");
        }),
      ).toThrow("boom");

      const countRow = db
        .prepare("SELECT COUNT(*) AS cnt FROM provider_profiles WHERE id = ?")
        .get("prov_rollback") as { cnt: number };
      expect(countRow.cnt).toBe(0);
    } finally {
      closeDatabase(db);
    }
  });

  it("drains detached tasks cleanly via TaskTracker and reports timeouts accurately", async () => {
    const tracker = new TaskTracker();
    let settled = false;

    const p = new Promise<void>((resolve) => {
      setTimeout(() => {
        settled = true;
        resolve();
      }, 25);
    });
    void tracker.track("background-save", p);
    expect(tracker.inFlightCount()).toBe(1);

    const drainRes = await tracker.drain(500);
    expect(drainRes.drained).toBe(true);
    expect(drainRes.remaining).toBe(0);
    expect(settled).toBe(true);
    expect(tracker.inFlightCount()).toBe(0);

    // Timeout case when a task hangs past budget
    let releaseHung: (() => void) | undefined;
    const hung = new Promise<void>((resolve) => {
      releaseHung = resolve;
    });
    void tracker.track("hung-task", hung);
    const timedOut = await tracker.drain(20);
    expect(timedOut.drained).toBe(false);
    expect(timedOut.remaining).toBe(1);
    releaseHung?.();
    await tracker.drain(200);
  });

  it("drains tasks dynamically scheduled while drain() is already waiting (FIX-10)", async () => {
    const tracker = new TaskTracker();
    let taskBCompleted = false;

    const taskA = new Promise<void>((resolve) => {
      setTimeout(() => {
        const taskB = new Promise<void>((resolveB) => {
          setTimeout(() => {
            taskBCompleted = true;
            resolveB();
          }, 40);
        });
        void tracker.track("dynamic-child-task-b", taskB);
        resolve();
      }, 20);
    });
    void tracker.track("parent-task-a", taskA);

    const drainRes = await tracker.drain(500);
    expect(drainRes.drained).toBe(true);
    expect(drainRes.remaining).toBe(0);
    expect(taskBCompleted).toBe(true);
    expect(tracker.inFlightCount()).toBe(0);
  });

  it("upgrades v5 memories table via 12-step Migration 0006, preserves global memories on session delete, rebuilds FTS trigger, and enforces CHECK constraint (R3-B1)", () => {
    const db = openDatabase(":memory:");
    try {
      // Seed a v5 database with existing parent/child data including an is_global=1 memory referencing a source_node_id
      runMigrations(
        db,
        MIGRATIONS.filter((m) => m.version <= 5),
      );
      const now = Date.now();
      db.prepare(
        `INSERT INTO characters (id, name, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_m6', '测试角色', '{}', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO sessions (id, character_id, title, created_at_ms, updated_at_ms)
         VALUES ('sess_m6', 'char_m6', '会话1', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO message_nodes (id, session_id, parent_id, role, content, created_at_ms, updated_at_ms)
         VALUES ('msg_m6', 'sess_m6', NULL, 'assistant', '开场白', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, created_at_ms, updated_at_ms)
         VALUES ('mem_global', 'sess_m6', 'char_m6', 'msg_m6', 1, 'fact', '全局核心记忆', ?, ?)`,
      ).run(now, now);
      db.prepare(
        "INSERT INTO memories_fts (content, memory_id, session_id) VALUES ('全局核心记忆', 'mem_global', 'sess_m6')",
      ).run();
      db.prepare(
        `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, created_at_ms, updated_at_ms)
         VALUES ('mem_local', 'sess_m6', 'char_m6', 'msg_m6', 0, 'fact', '会话局部记忆', ?, ?)`,
      ).run(now, now);
      db.prepare(
        "INSERT INTO memories_fts (content, memory_id, session_id) VALUES ('会话局部记忆', 'mem_local', 'sess_m6')",
      ).run();

      // Upgrade from v5 to v6 via 12-step table rebuild
      runMigrations(db);
      expect(db.pragma("foreign_keys", { simple: true })).toBe(1);

      const migration6 = db
        .prepare("SELECT version, name FROM schema_migrations WHERE version = 6")
        .get() as { version: number; name: string } | undefined;
      expect(migration6).toEqual({
        version: 6,
        name: "0006_global_memories_nullable_session",
      });

      // Legacy is_global=1 memory had its source_node_id cleared to NULL during migration
      const globalAfterUpgrade = db
        .prepare(
          "SELECT session_id, source_node_id, is_global FROM memories WHERE id = 'mem_global'",
        )
        .get() as
        | { session_id: string | null; source_node_id: string | null; is_global: number }
        | undefined;
      expect(globalAfterUpgrade).toEqual({
        session_id: "sess_m6",
        source_node_id: null,
        is_global: 1,
      });

      // Verify both triggers exist after table rebuild
      const triggers = (
        db
          .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name ASC",
          )
          .all() as Array<{ name: string }>
      ).map((r) => r.name);
      expect(triggers).toContain("trg_memories_after_delete");
      expect(triggers).toContain(
        "trg_sessions_before_delete_preserve_global_memories",
      );

      // CHECK constraint rejects non-global memory with NULL session_id
      expect(() =>
        db
          .prepare(
            `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, created_at_ms, updated_at_ms)
             VALUES ('mem_bad', NULL, 'char_m6', NULL, 0, 'fact', '非法孤立非全局记忆', ?, ?)`,
          )
          .run(now, now),
      ).toThrow();

      // Deleting session preserves global memory (detaching session_id to NULL) while cascading local memory + its FTS row
      db.prepare("DELETE FROM sessions WHERE id = 'sess_m6'").run();

      const globalAfterSessDel = db
        .prepare(
          "SELECT session_id, source_node_id, is_global FROM memories WHERE id = 'mem_global'",
        )
        .get() as
        | { session_id: string | null; source_node_id: string | null; is_global: number }
        | undefined;
      expect(globalAfterSessDel).toEqual({
        session_id: null,
        source_node_id: null,
        is_global: 1,
      });

      const localAfterSessDel = db
        .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = 'mem_local'")
        .get() as { cnt: number };
      expect(localAfterSessDel.cnt).toBe(0);

      const localFtsAfterSessDel = db
        .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = 'mem_local'")
        .get() as { cnt: number };
      expect(localFtsAfterSessDel.cnt).toBe(0);

      const globalFtsAfterSessDel = db
        .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = 'mem_global'")
        .get() as { cnt: number };
      expect(globalFtsAfterSessDel.cnt).toBe(1);

      // Deleting character cascades even detached (session_id IS NULL) global memory & cleans its FTS row
      db.prepare("DELETE FROM characters WHERE id = 'char_m6'").run();
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memories WHERE id = 'mem_global'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(0);
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memories_fts WHERE memory_id = 'mem_global'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(0);
    } finally {
      closeDatabase(db);
    }
  });

  it("upgrades v6 lorebook_entries via Migration 0007_lorebook_st_compat preserving parent-child rows, defaults, CHECK constraints, and FK cascade", () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(
        db,
        MIGRATIONS.filter((m) => m.version <= 6),
      );
      const now = Date.now();
      db.prepare(
        `INSERT INTO characters (id, name, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_m7', '粤式茶楼掌柜', '{}', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, created_at_ms, updated_at_ms)
         VALUES ('lbk_m7', '老字号设定集', 'char_m7', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO lorebook_entries (
           id, lorebook_id, uid, name, keys_json, secondary_keys_json, content,
           enabled, constant, selective, use_regex, case_sensitive,
           insertion_order, position, sticky, created_at_ms, updated_at_ms
         ) VALUES ('lbe_legacy', 'lbk_m7', 'u1', '虾饺', '["虾饺"]', '[]', '晶莹剔透的虾饺。',
                   1, 0, 0, 0, 0, 120, 'before_char', 2, ?, ?)`,
      ).run(now, now);

      // Apply Migration 0007 and confirm idempotency
      runMigrations(db);
      runMigrations(db);
      expect(db.pragma("foreign_keys", { simple: true })).toBe(1);

      const m7 = db
        .prepare("SELECT version, name FROM schema_migrations WHERE version = 7")
        .get() as { version: number; name: string } | undefined;
      expect(m7).toEqual({ version: 7, name: "0007_lorebook_st_compat" });

      const legacyRow = db
        .prepare(
          `SELECT name, selective_logic, prevent_recursion, exclude_recursion, match_whole_words, depth
           FROM lorebook_entries WHERE id = 'lbe_legacy'`,
        )
        .get() as {
        name: string;
        selective_logic: number;
        prevent_recursion: number;
        exclude_recursion: number;
        match_whole_words: number;
        depth: number | null;
      };
      expect(legacyRow).toEqual({
        name: "虾饺",
        selective_logic: 0,
        prevent_recursion: 0,
        exclude_recursion: 0,
        match_whole_words: 0,
        depth: null,
      });

      // Valid ST fields succeed
      db.prepare(
        `INSERT INTO lorebook_entries (
           id, lorebook_id, uid, name, content,
           selective_logic, prevent_recursion, exclude_recursion, match_whole_words, depth,
           created_at_ms, updated_at_ms
         ) VALUES ('lbe_st', 'lbk_m7', 'u2', '叉烧包', '松软开口笑。', 3, 1, 1, 1, 4, ?, ?)`,
      ).run(now, now);

      // CHECK constraints reject out-of-range values
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebook_entries (id, lorebook_id, content, selective_logic, created_at_ms, updated_at_ms)
             VALUES ('lbe_bad_logic', 'lbk_m7', 'bad', 4, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebook_entries (id, lorebook_id, content, prevent_recursion, created_at_ms, updated_at_ms)
             VALUES ('lbe_bad_prev', 'lbk_m7', 'bad', 2, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebook_entries (id, lorebook_id, content, exclude_recursion, created_at_ms, updated_at_ms)
             VALUES ('lbe_bad_excl', 'lbk_m7', 'bad', -1, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebook_entries (id, lorebook_id, content, match_whole_words, created_at_ms, updated_at_ms)
             VALUES ('lbe_bad_mww', 'lbk_m7', 'bad', 2, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebook_entries (id, lorebook_id, content, depth, created_at_ms, updated_at_ms)
             VALUES ('lbe_bad_depth', 'lbk_m7', 'bad', -1, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();

      // Parent delete cascades child rows
      db.prepare("DELETE FROM lorebooks WHERE id = 'lbk_m7'").run();
      const remaining = db
        .prepare("SELECT COUNT(*) AS cnt FROM lorebook_entries WHERE lorebook_id = 'lbk_m7'")
        .get() as { cnt: number };
      expect(remaining.cnt).toBe(0);
    } finally {
      closeDatabase(db);
    }
  });

  it("upgrades v7 lorebooks via Migration 0008_lorebook_source_kind preserving defaults, backfilling earliest embedded book, and enforcing CHECK constraint", () => {
    const db = openDatabase(":memory:");
    try {
      runMigrations(
        db,
        MIGRATIONS.filter((m) => m.version <= 7),
      );
      const now = Date.now();
      db.prepare(
        `INSERT INTO characters (id, name, embedded_book_json, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_plain', '无内嵌书角色', NULL, '{}', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO characters (id, name, embedded_book_json, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_emb', '带内嵌书角色', '{"name":"内嵌典籍","entries":[]}', '{}', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO characters (id, name, embedded_book_json, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_emb_nobook', '有JSON无行角色', '{"name":"空","entries":[]}', '{}', ?, ?)`,
      ).run(now, now);

      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, created_at_ms, updated_at_ms)
         VALUES ('lbk_global', '全局手动书', NULL, ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, created_at_ms, updated_at_ms)
         VALUES ('lbk_plain_manual', '角色手动书', 'char_plain', ?, ?)`,
      ).run(now + 1, now + 1);
      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, created_at_ms, updated_at_ms)
         VALUES ('lbk_emb_first', '内嵌原书', 'char_emb', ?, ?)`,
      ).run(now + 2, now + 2);
      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, created_at_ms, updated_at_ms)
         VALUES ('lbk_emb_second', '后挂手动书', 'char_emb', ?, ?)`,
      ).run(now + 3, now + 3);
      db.prepare(
        `INSERT INTO lorebook_entries (id, lorebook_id, uid, name, content, created_at_ms, updated_at_ms)
         VALUES ('lbe_m8', 'lbk_emb_first', 'u1', '港湾', '雾港设定', ?, ?)`,
      ).run(now + 4, now + 4);

      runMigrations(db);
      runMigrations(db);
      expect(db.pragma("foreign_keys", { simple: true })).toBe(1);

      const m8 = db
        .prepare("SELECT version, name FROM schema_migrations WHERE version = 8")
        .get() as { version: number; name: string } | undefined;
      expect(m8).toEqual({ version: 8, name: "0008_lorebook_source_kind" });

      const rows = db
        .prepare("SELECT id, source_kind FROM lorebooks ORDER BY created_at_ms ASC")
        .all() as Array<{ id: string; source_kind: string }>;
      expect(rows).toEqual([
        { id: "lbk_global", source_kind: "manual" },
        { id: "lbk_plain_manual", source_kind: "manual" },
        { id: "lbk_emb_first", source_kind: "embedded" },
        { id: "lbk_emb_second", source_kind: "manual" },
      ]);

      // Valid imported source_kind succeeds; invalid value is rejected by CHECK constraint
      db.prepare(
        `INSERT INTO lorebooks (id, name, character_id, source_kind, created_at_ms, updated_at_ms)
         VALUES ('lbk_imp', '导入书', NULL, 'imported', ?, ?)`,
      ).run(now + 5, now + 5);
      expect(() =>
        db
          .prepare(
            `INSERT INTO lorebooks (id, name, character_id, source_kind, created_at_ms, updated_at_ms)
             VALUES ('lbk_bad', '非法来源', NULL, 'remote_unknown', ?, ?)`,
          )
          .run(now + 6, now + 6),
      ).toThrow();

      // Existing child entry survives and cascades on parent delete
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM lorebook_entries WHERE id = 'lbe_m8'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(1);
      db.prepare("DELETE FROM lorebooks WHERE id = 'lbk_emb_first'").run();
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM lorebook_entries WHERE id = 'lbe_m8'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(0);
    } finally {
      closeDatabase(db);
    }
  });

  it("upgrades v8 database via 12-step Migration 0009_singularity_epistemic_and_director with zero data loss, empty foreign_key_check, rebuilt director slot, and epistemic/edge FK constraints", () => {
    const db = openDatabase(":memory:");
    try {
      const m9Def = MIGRATIONS.find((m) => m.version === 9);
      expect(m9Def?.name).toBe("0009_singularity_epistemic_and_director");
      expect(m9Def?.requiresForeignKeysOff).toBe(true);

      // Seed v8 database with live parent/child FK rows across providers, slots, characters, sessions, nodes, memories, edges, and FTS
      runMigrations(
        db,
        MIGRATIONS.filter((m) => m.version <= 8),
      );
      const now = Date.now();

      db.prepare(
        `INSERT INTO provider_profiles (id, name, kind, base_url, api_key, default_model, created_at_ms, updated_at_ms)
         VALUES ('prov_chat', '主模型', 'openai-compatible', 'http://127.0.0.1:11434/v1', 'k1', 'm-chat', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO provider_profiles (id, name, kind, base_url, api_key, default_model, created_at_ms, updated_at_ms)
         VALUES ('prov_dir', '导演模型', 'anthropic', 'https://api.anthropic.com', 'k2', 'claude-haiku', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms)
         VALUES ('chat', 'prov_chat', 'm-chat', ?), ('memory', 'prov_chat', 'm-mem', ?), ('embedding', NULL, '', ?), ('image', NULL, '', ?)`,
      ).run(now, now, now, now);

      // Before Migration 0009, 'director' slot violates CHECK constraint
      expect(() =>
        db
          .prepare(
            "INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms) VALUES ('director', 'prov_dir', 'claude-haiku', ?)",
          )
          .run(now),
      ).toThrow();

      db.prepare(
        `INSERT INTO characters (id, name, raw_card_json, created_at_ms, updated_at_ms)
         VALUES ('char_m9', '林雾', '{}', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO sessions (id, character_id, title, active_leaf_id, created_at_ms, updated_at_ms)
         VALUES ('sess_m9', 'char_m9', '雾港遗案', 'msg_child', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO message_nodes (id, session_id, parent_id, role, content, created_at_ms, updated_at_ms)
         VALUES ('msg_root', 'sess_m9', NULL, 'assistant', '雨夜开场', ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO message_nodes (id, session_id, parent_id, role, content, created_at_ms, updated_at_ms)
         VALUES ('msg_child', 'sess_m9', 'msg_root', 'user', '检查钟楼', ?, ?)`,
      ).run(now + 1, now + 1);
      db.prepare(
        `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, salience, created_at_ms, updated_at_ms)
         VALUES ('mem_1', 'sess_m9', 'char_m9', 'msg_root', 0, 'fact', '钟楼停在十二点', 0.8, ?, ?)`,
      ).run(now, now);
      db.prepare(
        `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, salience, created_at_ms, updated_at_ms)
         VALUES ('mem_2', 'sess_m9', 'char_m9', 'msg_child', 0, 'fact', '钥匙孔有划痕', 0.7, ?, ?)`,
      ).run(now + 1, now + 1);
      db.prepare(
        `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_ms)
         VALUES ('edge_legacy', 'sess_m9', 'mem_1', 'mem_2', 'related_to', 0.6, ?)`,
      ).run(now + 2);

      // Apply Migration 0009 (and verify idempotency)
      runMigrations(db);
      runMigrations(db);

      expect(db.pragma("foreign_keys", { simple: true })).toBe(1);
      expect(db.pragma("foreign_key_check")).toEqual([]);

      const m9Row = db
        .prepare("SELECT version, name FROM schema_migrations WHERE version = 9")
        .get() as { version: number; name: string } | undefined;
      expect(m9Row).toEqual({
        version: 9,
        name: "0009_singularity_epistemic_and_director",
      });

      // No leftover temporary rebuild table
      const tempTable = db
        .prepare(
          "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'model_slot_bindings_new'",
        )
        .get();
      expect(tempTable).toBeUndefined();

      // Existing slot bindings preserved verbatim
      const slotsBeforeDirector = db
        .prepare(
          "SELECT slot, provider_id, model_id FROM model_slot_bindings ORDER BY slot ASC",
        )
        .all();
      expect(slotsBeforeDirector).toEqual([
        { slot: "chat", provider_id: "prov_chat", model_id: "m-chat" },
        { slot: "embedding", provider_id: null, model_id: "" },
        { slot: "image", provider_id: null, model_id: "" },
        { slot: "memory", provider_id: "prov_chat", model_id: "m-mem" },
      ]);

      // 'director' slot now allowed; invalid slot rejected; FK ON DELETE SET NULL intact
      db.prepare(
        "INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms) VALUES ('director', 'prov_dir', 'claude-haiku', ?)",
      ).run(now + 3);
      expect(() =>
        db
          .prepare(
            "INSERT INTO model_slot_bindings (slot, provider_id, model_id, updated_at_ms) VALUES ('oracle', NULL, '', ?)",
          )
          .run(now + 3),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            "UPDATE model_slot_bindings SET provider_id = 'prov_missing' WHERE slot = 'director'",
          )
          .run(),
      ).toThrow();
      db.prepare("DELETE FROM provider_profiles WHERE id = 'prov_dir'").run();
      expect(
        db
          .prepare("SELECT provider_id FROM model_slot_bindings WHERE slot = 'director'")
          .get(),
      ).toEqual({ provider_id: null });

      // Existing memories, edges, and sessions received required defaults with zero loss
      const memRow = db
        .prepare(
          "SELECT epistemic_type, holders_json, is_loop_carryover, content FROM memories WHERE id = 'mem_1'",
        )
        .get();
      expect(memRow).toEqual({
        epistemic_type: "fact",
        holders_json: '["*"]',
        is_loop_carryover: 0,
        content: "钟楼停在十二点",
      });
      expect(
        db
          .prepare("SELECT loop_count, title FROM sessions WHERE id = 'sess_m9'")
          .get(),
      ).toEqual({ loop_count: 0, title: "雾港遗案" });
      expect(
        db
          .prepare("SELECT created_at_node_id, relation FROM memory_edges WHERE id = 'edge_legacy'")
          .get(),
      ).toEqual({ created_at_node_id: null, relation: "related_to" });

      // CHECK constraints on memories epistemic_type & is_loop_carryover
      expect(() =>
        db
          .prepare(
            `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, epistemic_type, created_at_ms, updated_at_ms)
             VALUES ('mem_bad_ep', 'sess_m9', 'char_m9', 'msg_root', 0, 'fact', '非法类型', 'rumor', ?, ?)`,
          )
          .run(now, now),
      ).toThrow();
      expect(() =>
        db
          .prepare(
            `INSERT INTO memories (id, session_id, character_id, source_node_id, is_global, category, content, is_loop_carryover, created_at_ms, updated_at_ms)
             VALUES ('mem_bad_lc', 'sess_m9', 'char_m9', 'msg_root', 0, 'fact', '非法标记', 2, ?, ?)`,
          )
          .run(now, now),
      ).toThrow();

      // memory_edges.created_at_node_id FK validation and ON DELETE CASCADE
      expect(() =>
        db
          .prepare(
            `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
             VALUES ('edge_bad_fk', 'sess_m9', 'mem_1', 'mem_2', 'supersedes', 1.0, 'msg_missing', ?)`,
          )
          .run(now + 4),
      ).toThrow();

      db.prepare(
        `INSERT INTO message_nodes (id, session_id, parent_id, role, content, created_at_ms, updated_at_ms)
         VALUES ('msg_refute', 'sess_m9', 'msg_child', 'assistant', '发现其实是故障', ?, ?)`,
      ).run(now + 5, now + 5);
      db.prepare(
        `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
         VALUES ('edge_supersede', 'sess_m9', 'mem_2', 'mem_1', 'supersedes', 1.0, 'msg_refute', ?)`,
      ).run(now + 6);
      expect(db.pragma("foreign_key_check")).toEqual([]);

      // Deleting msg_refute cascades edge_supersede without deleting legacy edge_legacy
      db.prepare("DELETE FROM message_nodes WHERE id = 'msg_refute'").run();
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memory_edges WHERE id = 'edge_supersede'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(0);
      expect(
        (
          db
            .prepare("SELECT COUNT(*) AS cnt FROM memory_edges WHERE id = 'edge_legacy'")
            .get() as { cnt: number }
        ).cnt,
      ).toBe(1);
      expect(db.pragma("foreign_key_check")).toEqual([]);
    } finally {
      closeDatabase(db);
    }
  });
});
