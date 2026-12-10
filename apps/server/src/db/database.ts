import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import Database from "better-sqlite3";

export type SqliteDb = Database.Database;

/**
 * Opens a SQLite database connection and initializes the four mandatory PRAGMAs
 * plus performance safeguards outside any transaction.
 */
export function openDatabase(dbPath: string): SqliteDb {
  if (dbPath !== ":memory:") {
    mkdirSync(dirname(dbPath), { recursive: true });
  }

  const db = new Database(dbPath);
  db.pragma("journal_mode = WAL");
  db.pragma("busy_timeout = 5000");
  db.pragma("synchronous = NORMAL");
  db.pragma("foreign_keys = ON");
  db.pragma("temp_store = MEMORY");
  db.pragma("wal_autocheckpoint = 1000");

  return db;
}

/**
 * Runs a synchronous write transaction starting with `BEGIN IMMEDIATE` to eliminate
 * SQLite WAL deferred-upgrade `SQLITE_BUSY` deadlocks. Never perform network I/O
 * inside the callback; keep write transactions under 5ms.
 */
export function runImmediateTransaction<T>(
  db: SqliteDb,
  work: (conn: SqliteDb) => T,
): T {
  const tx = db.transaction((conn: SqliteDb) => work(conn));
  return tx.immediate(db);
}

/**
 * Optimizes statistics, truncates the WAL journal cleanly, and closes SQLite.
 */
export function closeDatabase(db: SqliteDb): void {
  if (!db.open) {
    return;
  }
  try {
    db.pragma("optimize");
    db.pragma("wal_checkpoint(TRUNCATE)");
  } finally {
    db.close();
  }
}
